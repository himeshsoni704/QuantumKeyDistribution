"""Serial, resumable benchmark with explicit unsupported cases and run provenance."""

import argparse
import copy
import fcntl
import hashlib
import importlib.metadata
import sys
import itertools
import json
import os
from pathlib import Path
import shutil
import time
import traceback
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
from qkd_transfer.data import load_runs, sha256
from qkd_transfer.features import Preprocessor
from qkd_transfer.evaluation import save_json, metrics, bootstrap, honest_threshold
from .features import representation, nested_budget
from .models import NEURAL, CLASSICAL, OPTIONAL_PENDING
from .training import Fit, LEGACY, ANOMALY

PROTOCOLS = ("bb84", "bkm07", "e91")
DEFAULT = dict(
    seeds=[0, 1, 2, 3, 4],
    epochs=100,
    patience=10,
    batch_size=32,
    lr=0.001,
    width=32,
    device="cpu",
    threads=2,
    bootstrap=1000,
    pooling="mean",
    branches=["shared", "private", "local", "residual"],
    drop_features=[],
    loss="bce",
    honest_cost=2.0,
    domain_weight=0.1,
    orth_weight=0.0,
    fractions=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0],
    alphas=[0.01, 0.05],
    schemas=["common", "specific", "full", "physics_v1", "common_physics_v1"],
    models=list(CLASSICAL)
    + list(NEURAL)
    + list(LEGACY)
    + list(ANOMALY)
    + list(OPTIONAL_PENDING),
    regimes=["within", "zero_shot", "few_shot", "lopo", "joint"],
    adaptations=["head_only", "full", "adapter"],
)


def configuration(path):
    c = copy.deepcopy(DEFAULT)
    c.update(json.loads(Path(path).read_text()))
    if not 1 <= c["epochs"] <= 100 or c["batch_size"] < 1 or c["patience"] < 1:
        raise ValueError("Invalid training budget")
    if any(not 0 < a < 1 for a in c["alphas"]):
        raise ValueError("Invalid false alarm target")
    if any(not 0 < f <= 1 for f in c["fractions"]):
        raise ValueError("Use zero_shot for fraction zero")
    unknown = set(c["models"]) - set(
        CLASSICAL + NEURAL + LEGACY + ANOMALY + OPTIONAL_PENDING
    )
    if unknown:
        raise ValueError("Unknown model(s): " + str(unknown))
    return c


def make_plan(c):
    jobs = []
    incompatible = []
    for schema, model, seed in itertools.product(c["schemas"], c["models"], c["seeds"]):
        base = dict(schema=schema, model=model, seed=seed)
        if model in OPTIONAL_PENDING:
            incompatible.append(
                dict(
                    **base,
                    reason="Official implementation integration pending; never substitute another architecture under this name",
                )
            )
            continue
        portable = (
            schema
            in ("common", "common_support", "qber", "common_physics_v1", "portable_v2")
            and model != "private"
        )
        for p in PROTOCOLS:
            if set(c["regimes"]) & {"within", "zero_shot", "few_shot"}:
                targets = [p] if "within" in c["regimes"] else []
                if portable and "zero_shot" in c["regimes"]:
                    targets += [q for q in PROTOCOLS if q != p]
                jobs.append(
                    dict(
                        **base,
                        sources=[p],
                        targets=targets,
                        regime="source",
                        fraction=1.0,
                        mode="scratch",
                    )
                )
        if "joint" in c["regimes"]:
            jobs.append(
                dict(
                    **base,
                    sources=list(PROTOCOLS),
                    targets=list(PROTOCOLS),
                    regime="joint",
                    fraction=1.0,
                    mode="scratch",
                )
            )
        if portable and "lopo" in c["regimes"]:
            for p in PROTOCOLS:
                jobs.append(
                    dict(
                        **base,
                        sources=[q for q in PROTOCOLS if q != p],
                        targets=[p],
                        regime="lopo",
                        fraction=1.0,
                        mode="scratch",
                    )
                )
        if not portable:
            incompatible.append(
                dict(
                    **base,
                    reason="Protocol-specific observables or private-only untrained target expert prevent strict transfer. Within and known-protocol joint retained.",
                )
            )
        if portable and "few_shot" in c["regimes"]:
            for target, fraction in itertools.product(PROTOCOLS, c["fractions"]):
                jobs.append(
                    dict(
                        **base,
                        sources=[target],
                        targets=[target],
                        regime="few_scratch",
                        fraction=fraction,
                        mode="scratch",
                    )
                )
                if model in NEURAL or model in LEGACY:
                    for source in PROTOCOLS:
                        if source == target:
                            continue
                        for mode in c["adaptations"]:
                            if model in LEGACY and mode != "head_only":
                                incompatible.append(
                                    dict(
                                        **base,
                                        source=source,
                                        target=target,
                                        mode=mode,
                                        reason="Legacy transfer contract preserved; full/adapter new model only",
                                    )
                                )
                                continue
                            jobs.append(
                                dict(
                                    **base,
                                    sources=[source],
                                    targets=[target],
                                    regime="few_transfer",
                                    fraction=fraction,
                                    mode=mode,
                                )
                            )
    for j in jobs:
        j["id"] = hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()[
            :20
        ]
    return jobs, incompatible


def collect(bundles, prepared, protocols, split, fraction=1.0, seed=0):
    arrays = []
    for p in protocols:
        d = bundles[p]
        x, m, _ = prepared[p]
        ids = (
            nested_budget(d, fraction, seed)
            if split == "train" and fraction < 1
            else d.splits[split]
        )
        arrays.append(
            (
                x[ids],
                m[ids],
                d.binary[ids],
                np.full(len(ids), PROTOCOLS.index(p)),
                d.groups[ids],
                d.labels[ids],
            )
        )
    return tuple(np.concatenate([a[i] for a in arrays]) for i in range(6))


def evaluate(fit, norm, cal, job, bundle, prepared, folder, c):
    resample = bootstrap
    if c.get("fast_intervals"):
        from .fast_intervals import bootstrap as resample
    ids = bundle.splits["test"]
    x, m, _ = prepared
    x = norm.transform(x[ids], m[ids])
    m = m[ids]
    y = bundle.binary[ids]
    start = time.monotonic()
    score = fit.score(x, m, np.full(len(ids), PROTOCOLS.index(bundle.protocol)))
    seconds = time.monotonic() - start
    results = []
    np.savez_compressed(
        folder / f"predictions_{bundle.protocol}.npz",
        score=score,
        labels=y,
        original_labels=bundle.labels[ids],
        groups=bundle.groups[ids],
    )
    for a in c["alphas"]:
        threshold = cal[str(a)]["threshold"]
        met = metrics(y, score, threshold)
        met.update(
            precision=float(precision_score(y, score > threshold, zero_division=0)),
            false_negative_rate=(
                1 - met["attack_recall"] if met["attack_recall"] is not None else None
            ),
            confusion_matrix=confusion_matrix(
                y, score > threshold, labels=[0, 1]
            ).tolist(),
            class_report=classification_report(
                y, score > threshold, labels=[0, 1], output_dict=True, zero_division=0
            ),
        )
        per_attack = {}
        for label in sorted(set(bundle.labels[ids])):
            selected = bundle.labels[ids] == label
            per_attack[str(label)] = dict(
                count=int(selected.sum()),
                alert_rate=float((score[selected] > threshold).mean()),
            )
        result = dict(
            job=job,
            target=bundle.protocol,
            alpha=a,
            calibration=cal[str(a)],
            metrics=met,
            per_attack=per_attack,
            bootstrap=resample(
                y, score, bundle.groups[ids], threshold, c["bootstrap"], job["seed"]
            ),
            inference_seconds=seconds,
            inference_seconds_per_session=seconds / len(ids),
            timing_note="Batched end-to-end score call including transfer to/from device; offline complete-session inference",
            probability_note="Raw model score. Anomaly scores are monotone residual/ranking scores, not posterior probabilities; Brier/ECE for those are descriptive only.",
        )
        save_json(folder / f"metrics_{bundle.protocol}_{a}.json", result)
        results.append(result)
    fpr, tpr, t = roc_curve(y, score)
    pd.DataFrame(dict(fpr=fpr, tpr=tpr, threshold=t)).to_csv(
        folder / f"roc_{bundle.protocol}.csv", index=False
    )
    precision, recall, _ = precision_recall_curve(y, score)
    pd.DataFrame(dict(precision=precision, recall=recall)).to_csv(
        folder / f"pr_{bundle.protocol}.csv", index=False
    )
    return results


def source_id(j, jobs):
    return next(
        v["id"]
        for v in jobs
        if v["regime"] == "source"
        and all(v[k] == j[k] for k in ("schema", "model", "seed", "sources"))
    )


def run(c, data_root, out, limit=0):
    out = Path(out).resolve()
    data_root = Path(data_root).resolve()
    if out == data_root or out in data_root.parents or data_root in out.parents:
        raise ValueError("Separate output and data directories required")
    if any(
        p in ("out_transfer_final", "out_full_20261113", "out_full_new", "out")
        for p in out.parts
    ):
        raise ValueError("Historical output path protected")
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / "RUN.lock", "a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    device_lock = None
    try:
        if c["device"].startswith("cuda"):
            token = hashlib.sha256(
                (
                    c["device"] + os.environ.get("CUDA_VISIBLE_DEVICES", "default")
                ).encode()
            ).hexdigest()[:12]
            device_lock = open(
                "/tmp/qkd_physics_gpu_" + str(os.getuid()) + "_" + token + ".lock", "a+"
            )
            fcntl.flock(device_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(c["threads"])
        if c["device"].startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA unavailable")
        bundles = {p: load_runs(data_root, p) for p in PROTOCOLS}
        code_files = list(Path(__file__).parent.glob("*.py")) + list(
            (Path(__file__).parent.parent / "qkd_transfer").glob("*.py")
        )
        versions = {}
        for package in (
            "numpy",
            "scipy",
            "pandas",
            "scikit-learn",
            "torch",
            "joblib",
            "aeon",
            "xgboost",
            "shap",
        ):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        manifest = dict(
            runtime=dict(python=sys.version, packages=versions),
            config=c,
            datasets={p: d.provenance for p, d in bundles.items()},
            code={
                str(p.relative_to(Path(__file__).parent.parent)): sha256(p)
                for p in code_files
            },
        )
        path = out / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError(
                "Configuration/code/data changed; use a new output directory"
            )
        save_json(path, manifest)
        jobs, skips = make_plan(c)
        save_json(out / "plan.json", dict(jobs=jobs, incompatible=skips))
        completed = 0
        prepared_cache = {}
        for j in jobs:
            folder = out / "jobs" / j["id"]
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "complete.json").exists():
                verify_complete(folder)
                continue
            if limit and completed >= limit:
                break
            if shutil.disk_usage(out).free < 512 * 2**20:
                raise OSError("Less than 512 MiB free; stopped before another fit")
            save_json(out / "status.json", dict(stage="running", job=j))
            try:
                job_started = time.monotonic()
                print(
                    "START",
                    j["id"],
                    j["model"],
                    j["schema"],
                    j["regime"],
                    j["sources"],
                    "->",
                    j["targets"],
                    "fraction",
                    j["fraction"],
                    flush=True,
                )
                cache_key = j["schema"]
                if cache_key not in prepared_cache:
                    prepared_cache[cache_key] = {
                        p: representation(d, j["schema"]) for p, d in bundles.items()
                    }
                prepared = prepared_cache[cache_key]
                if c.get("drop_features"):
                    prepared = dict(prepared)
                    for p, (x, m, names) in list(prepared.items()):
                        keep = [
                            i
                            for i, name in enumerate(names)
                            if not any(
                                name == f or name.startswith(f)
                                for f in c["drop_features"]
                            )
                        ]
                        if not keep:
                            raise ValueError("Feature ablation removed every input")
                        prepared[p] = (
                            x[:, :, keep],
                            m[:, :, keep],
                            [names[i] for i in keep],
                        )
                names = prepared[j["sources"][0]][2]
                if any(v[2] != names for v in prepared.values()):
                    raise ValueError("Feature schema mismatch")
                training_protocols = (
                    j["targets"] if j["regime"] == "few_transfer" else j["sources"]
                )
                train = collect(
                    bundles,
                    prepared,
                    training_protocols,
                    "train",
                    j["fraction"],
                    j["seed"],
                )
                val = collect(bundles, prepared, training_protocols, "val")
                checkpoint = folder / "fit.joblib"
                if checkpoint.exists() and (folder / "fit.sha256.json").exists():
                    if (
                        sha256(checkpoint)
                        != json.loads((folder / "fit.sha256.json").read_text())[
                            "sha256"
                        ]
                    ):
                        raise ValueError("Checkpoint checksum mismatch")
                    fit, norm, cal = joblib.load(
                        checkpoint
                    )  # Only this runner's trusted local checkpoints.
                else:
                    if j["regime"] == "few_transfer":
                        parent = out / "jobs" / source_id(j, jobs)
                        if not (parent / "complete.json").exists():
                            raise RuntimeError("Source dependency not complete")
                        source = parent / "fit.joblib"
                        if (
                            sha256(source)
                            != json.loads((parent / "fit.sha256.json").read_text())[
                                "sha256"
                            ]
                        ):
                            raise ValueError("Source checkpoint checksum mismatch")
                        fit, norm, _ = joblib.load(source)
                    else:
                        norm = Preprocessor.fit(
                            train[0], train[1], train[4], names, "standard"
                        )
                        fit = Fit(j["model"], len(names), c, j["seed"])
                    train_x = norm.transform(train[0], train[1])
                    val_x = norm.transform(val[0], val[1])
                    fit.fit((train_x, *train[1:4]), (val_x, *val[1:4]), j["mode"])
                    calibration = collect(
                        bundles, prepared, training_protocols, "cal_B"
                    )
                    honest = calibration[2] == 0
                    scores = fit.score(
                        norm.transform(calibration[0][honest], calibration[1][honest]),
                        calibration[1][honest],
                        calibration[3][honest],
                    )
                    cal = {str(a): honest_threshold(scores, a) for a in c["alphas"]}
                    for item in cal.values():
                        item["groups"] = calibration[4][honest].tolist()
                    temp = folder / "fit.tmp"
                    joblib.dump((fit, norm, cal), temp, compress=3)
                    os.replace(temp, checkpoint)
                    save_json(
                        folder / "fit.sha256.json", {"sha256": sha256(checkpoint)}
                    )
                save_json(
                    folder / "training.json",
                    dict(
                        job=j,
                        seconds=fit.seconds,
                        history=fit.history,
                        train_groups=train[4].tolist(),
                        validation_groups=val[4].tolist(),
                        preprocessor=vars(norm),
                        training_labels=len(train[2]),
                        validation_labels=len(val[2]),
                        threshold_honest_labels=len(next(iter(cal.values()))["groups"]),
                        parameter_count=(
                            sum(p.numel() for p in fit.net.parameters())
                            if fit.net
                            else None
                        ),
                        trainable_parameters=(
                            sum(
                                p.numel()
                                for p in fit.net.parameters()
                                if p.requires_grad
                            )
                            if fit.net
                            else None
                        ),
                        parameters_receiving_gradients=getattr(
                            fit, "parameters_receiving_gradients", None
                        ),
                    ),
                )
                for p in j["targets"]:
                    if j["regime"] == "lopo" or (
                        j["regime"] == "source" and p not in j["sources"]
                    ):
                        used = (
                            set(train[4])
                            | set(val[4])
                            | set(norm.fit_groups)
                            | set(next(iter(cal.values()))["groups"])
                        )
                        if used & set(bundles[p].groups):
                            raise ValueError("Strict transfer used target observations")
                    evaluate(fit, norm, cal, j, bundles[p], prepared[p], folder, c)
                (folder / "failed.json").unlink(missing_ok=True)
                artifacts = {
                    p.name: sha256(p)
                    for p in folder.iterdir()
                    if p.is_file() and not p.name.endswith(".tmp")
                }
                save_json(
                    folder / "complete.json",
                    dict(
                        job=j,
                        status="completed",
                        wall_seconds=time.monotonic() - job_started,
                        artifacts=artifacts,
                    ),
                )
                completed += 1
                print(
                    "COMPLETE",
                    j["id"],
                    "seconds",
                    round(time.monotonic() - job_started, 2),
                    flush=True,
                )
            except Exception as error:
                save_json(
                    folder / "failed.json",
                    dict(job=j, error=str(error), traceback=traceback.format_exc()),
                )
                print("FAILED", j["id"], str(error), flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        status = consolidate(out)
        save_json(out / "status.json", status)
        return status
    finally:
        if device_lock is not None:
            fcntl.flock(device_lock, fcntl.LOCK_UN)
            device_lock.close()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def verify_complete(folder):
    marker = json.loads((folder / "complete.json").read_text())
    if not marker.get("artifacts"):
        raise ValueError("Completion marker has no artifact manifest: " + str(folder))
    for name, digest in marker["artifacts"].items():
        path = folder / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError("Completed artifact missing or changed: " + str(path))


def consolidate(out):
    out = Path(out)
    plan = json.loads((out / "plan.json").read_text())
    rows = []
    completed = failed = 0
    for j in plan["jobs"]:
        d = out / "jobs" / j["id"]
        done = (d / "complete.json").exists()
        if done:
            verify_complete(d)
        completed += int(done)
        failed += int(not done and (d / "failed.json").exists())
        if not done:
            continue
        for p in d.glob("metrics_*.json"):
            a = json.loads(p.read_text())
            row = {**j, "target": a["target"], "alpha": a["alpha"]}
            row.update(
                {
                    k: v
                    for k, v in a["metrics"].items()
                    if isinstance(v, (float, int)) or v is None
                }
            )
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    return dict(
        stage="complete" if completed == len(plan["jobs"]) else "incomplete",
        completed=completed,
        failed=failed,
        pending=len(plan["jobs"]) - completed - failed,
        incompatible=len(plan["incompatible"]),
        note="Complete refers to executable jobs, not unsupported requested methods. Read incompatible cases in plan.json.",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["plan", "run", "summarize"])
    p.add_argument("--config", default="configs/physics/diagnostic.json")
    p.add_argument("--data-root")
    p.add_argument("--out", default="out_physics_v1")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    c = configuration(a.config)
    if a.command == "plan":
        jobs, skips = make_plan(c)
        print(
            json.dumps(
                dict(fits=len(jobs), incompatible=len(skips), config=c), indent=2
            )
        )
    elif a.command == "summarize":
        print(json.dumps(consolidate(a.out), indent=2))
    else:
        if not a.data_root:
            p.error("--data-root required")
        status = run(c, a.data_root, a.out, a.limit)
        print(json.dumps(status, indent=2))
        if status["failed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
