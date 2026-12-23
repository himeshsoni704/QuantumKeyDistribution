"""Run from the repository root. Each completed task is an atomic directory."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from itertools import combinations
import numpy as np
import pandas as pd
import torch
import sklearn
from qkd_transfer.data import sha256
from .data import PROTOCOLS, NAMES, public_views
from .study import run_sources, mechanism, heldout
from .evaluation import ledger


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    tmp.replace(path)


def source_hash():
    root = Path(__file__).resolve().parents[2]
    files = [
        root / "qkd_pipeline.py",
        root / "qkd_transfer/data.py",
        root / "qkd_physics/cohort.py",
        root / "qkd_physics/diagnostics.py",
        *sorted(Path(__file__).parent.glob("*.py")),
    ]
    return hashlib.sha256("".join(sha256(f) for f in files).encode()).hexdigest()


def task(dest, fn):
    if dest.exists():
        check = json.loads((dest / "complete.json").read_text())
        if any(
            sha256(dest / name) != digest for name, digest in check["sha256"].items()
        ):
            raise ValueError("Output checksum mismatch " + str(dest))
        return
    tmp = dest.with_name("." + dest.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    start = time.monotonic()
    result = pd.DataFrame(fn(tmp))
    if result.empty:
        raise ValueError("No observations")
    result.to_csv(tmp / "metrics.csv", index=False)
    write(
        tmp / "complete.json",
        dict(
            seconds=time.monotonic() - start,
            rows=len(result),
            sha256={f.name: sha256(f) for f in tmp.iterdir()},
        ),
    )
    tmp.rename(dest)
    print("Completed", dest, round(time.monotonic() - start, 2), "s", flush=True)


def load_views(path, cfg):
    return {p: dict(public_views(path, p, cfg["disclosures"])) for p in PROTOCOLS}


def check_views(views):
    configs = [v.audit["provenance"]["config"] for v in views.values()]
    for key in [
        "seed",
        "windows",
        "rounds",
        "segmented",
        "shift",
        "calibration",
        "per_class",
    ]:
        if len({c[key] for c in configs}) != 1:
            raise ValueError("Inconsistent acquisitions " + key)
    return configs[0]["seed"]


def run(out, roots, cfg):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if "xgboost" in cfg["models"]:
        import xgboost
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if (
        len(set(cfg["seeds"])) != len(cfg["seeds"])
        or cfg["primary_disclosure"] not in cfg["disclosures"]
    ):
        raise ValueError("Invalid sampling design")
    inputs = {}
    known = set()
    groups = set()
    designs = {}
    for path in roots:
        seeds = []
        for p in PROTOCOLS:
            base = path / p
            meta = json.loads((base / "config.json").read_text())
            seeds.append(meta.pop("seed"))
            if p in designs and designs[p] != meta:
                raise ValueError("Run different cohort designs in separate outputs")
            designs[p] = meta
            ids = pd.read_csv(base / "runs.csv").group_id.astype(str)
            keys = {(p, g) for g in ids}
            if groups & keys:
                raise ValueError("Repeated session across acquisitions")
            groups.update(keys)
            for fn in ["arrays.npz", "runs.csv", "config.json", "splits.json"]:
                inputs[str(base / fn)] = sha256(base / fn)
            for f in base.glob("honest_utility_*.csv"):
                inputs[str(f)] = sha256(f)
        inputs[str(path / "feature_schema.json")] = sha256(path / "feature_schema.json")
        if len(set(seeds)) != 1 or seeds[0] in known:
            raise ValueError("Duplicated or mixed acquisition seed")
        known.add(seeds[0])
    manifest = dict(
        config=cfg,
        source_hash=source_hash(),
        inputs=inputs,
        features=NAMES,
        versions=dict(
            torch=str(torch.__version__),
            numpy=np.__version__,
            pandas=pd.__version__,
            sklearn=sklearn.__version__,
            python=sys.version,
            xgboost=xgboost.__version__ if "xgboost" in cfg["models"] else None,
        ),
    )
    lock = out / "manifest.json"
    if lock.exists():
        if json.loads(lock.read_text()) != manifest:
            raise ValueError("Code, inputs or settings changed. Use a fresh output.")
    else:
        if any(p.name != ".lock" and p.name != "cohorts" for p in out.iterdir()):
            raise ValueError("Refusing nonempty output")
        write(lock, manifest)
    for root in roots:
        datasets = load_views(root, cfg)
        for f in cfg["disclosures"]:
            views = {p: datasets[p][f] for p in PROTOCOLS}
            acquisition = check_views(views)
            folder = out / f"acq_{acquisition}" / f"disclose_{f}"
            folder.mkdir(parents=True, exist_ok=True)
            write(folder / "audit.json", {p: v.audit for p, v in views.items()})
            utility = {
                p: ledger(root / p / f"honest_utility_{f}.csv", v)
                for p, v in views.items()
            }
            for seed in cfg["seeds"]:
                base = dict(acquisition=acquisition, seed=seed, disclosure=f)
                sub = folder / f"fit_{seed}"
                for p, v in views.items():
                    task(
                        sub / ("physics_" + p),
                        lambda _: mechanism(v, seed, cfg, base, utility),
                    )
                    if f == cfg["primary_disclosure"]:
                        task(
                            sub / ("heldout_" + p),
                            lambda _: heldout(v, seed, cfg, base, utility),
                        )
                for count in [1, 2, 3]:
                    for ps in combinations(PROTOCOLS, count):
                        for rich in ([False] if count == 2 else [False, True]):
                            dest = sub / (
                                ("_".join(ps)) + ("_native" if rich else "_common")
                            )
                            task(
                                dest,
                                lambda temp: run_sources(
                                    views, ps, rich, seed, cfg, base, temp, utility
                                ),
                            )
        del datasets
    from .report import report

    report(out, cfg)
    write(out / "status.json", dict(stage="complete", acquisitions=sorted(known)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/physics/reliability_v7.json")
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", nargs="+", type=Path)
    src.add_argument("--generate", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument(
        "--shift",
        action="store_true",
        help="Combined shifted test cohort during generation only",
    )
    args = parser.parse_args()
    if args.shift and not args.generate:
        parser.error("--shift requires --generate")
    cfg = json.loads(args.config.read_text())
    if args.quick:
        cfg.update(
            seeds=[0],
            epochs=2,
            disclosures=[cfg["primary_disclosure"]],
            budgets=[0.01, 0.1],
            models=["logistic", "mlp", "tcn"],
            acquisitions=[1801],
            generation=dict(windows=6, rounds=2000, calibration=100, per_class=25),
        )
    if args.shift:
        cfg["generation"]["shift"] = True
    if args.device:
        cfg["device"] = args.device
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.generate:
            from qkd_physics.cohort import generate

            roots = []
            for acq in cfg["acquisitions"]:
                path = out / "cohorts" / f"data_{acq}"
                identity = dict(
                    source_hash=source_hash(), seed=acq, **cfg["generation"]
                )
                if path.exists():
                    if json.loads((path / "generation.json").read_text()) != identity:
                        raise ValueError("Incompatible generation manifest")
                else:
                    if (out / "manifest.json").exists():
                        raise ValueError("Missing existing cohort")
                    temp = path.with_name(".partial_" + path.name)
                    if temp.exists():
                        shutil.rmtree(temp)
                    generate(temp, seed=acq, progress=500, **cfg["generation"])
                    write(temp / "generation.json", identity)
                    temp.rename(path)
                roots.append(path)
        else:
            roots = [p.resolve() for p in args.data]
        run(out, roots, cfg)


if __name__ == "__main__":
    main()
