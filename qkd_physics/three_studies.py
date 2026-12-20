"""Linux workstation scheduler. Each study runs in its own process."""

import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

CONFIG = Path("configs/physics/three_studies.json")
NAMES = ["v2", "v3", "v4"]


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


@contextlib.contextmanager
def locked(path, wait=False):
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield f


def staged(dest, build):
    """Only publish a complete stage. Failed attempts stay outside the final path."""
    from qkd_transfer.data import sha256

    def digests(folder):
        return {
            str(p.relative_to(folder)): sha256(p)
            for p in folder.rglob("*")
            if p.is_file() and p.name != "verified.json"
        }

    marker = dest / "verified.json"
    if marker.is_file():
        if digests(dest) != read(marker)["artifacts"]:
            raise ValueError(f"Changed or missing results in {dest}")
        print("Reuse", dest, flush=True)
        return
    if dest.exists():
        raise RuntimeError(f"Unverified directory {dest}")
    if shutil.disk_usage(dest.parent).free < 512 * 2**20:
        raise OSError("Less than 512 MiB available")
    scratch = Path(tempfile.mkdtemp(prefix="." + dest.name + "-", dir=dest.parent))
    start = time.monotonic()
    print("Starting", dest, flush=True)
    build(scratch / "result")
    write(
        scratch / "result" / "verified.json",
        dict(seconds=time.monotonic() - start, artifacts=digests(scratch / "result")),
    )
    (scratch / "result").rename(dest)
    scratch.rmdir()
    print("Finished", dest, flush=True)


def cohort(root, c, part, seed):
    from .cohort import generate

    dest = root / f"data_{seed}"
    with locked(root / f"data_{seed}.lock", wait=True):
        staged(dest, lambda out: generate(out, seed=seed, progress=200, **c[part]))
    return dest


def losses(root, c):
    from .loss_pilot import run
    from .coverage import audit
    from .loss_summary import summarize

    for part in ("pilot", "full"):
        dest = root / "v3" / part
        dest.mkdir(parents=True, exist_ok=True)
        paths = []
        for seed in c[part + "_seeds"]:
            data = cohort(root, c, part, seed)
            target = dest / f"results_{seed}"

            def build(out):
                run(
                    argparse.Namespace(
                        data_root=str(data),
                        out=str(out),
                        epochs=c[part + "_epochs"],
                        seed=c["model_seed"],
                        device="cpu",
                        scan=part == "full" or seed >= 734,
                        intensities=None,
                    )
                )
                write(
                    out / "args.json", {**read(out / "args.json"), "out": str(target)}
                )
                audit(data).to_csv(out / "coverage.csv", index=False)

            staged(target, build)
            paths.append(target)
        staged(dest / "combined", lambda out: summarize(paths, out))
        if part == "pilot" and len(paths) == 6:
            staged(dest / "initial", lambda out: summarize(paths[:3], out))
            staged(dest / "followup", lambda out: summarize(paths[3:], out))


def gates(root, c):
    from .gate_study import run, aggregate

    dest = root / "v4"
    dest.mkdir(exist_ok=True)
    paths = []
    for seed in c["full_seeds"]:
        data = cohort(root, c, "full", seed)
        target = dest / f"results_{seed}"
        staged(target, lambda out: run(data, out, c["model_seed"], c["full_epochs"]))
        paths.append(target)
    staged(dest / "combined", lambda out: aggregate(paths, out))


def paired(root, c):
    import pandas as pd
    from .gate_study import compare

    def build(out):
        out.mkdir()
        rows = []
        for seed in c["full_seeds"]:
            name = f"results_{seed}"
            rows.extend(
                dict(data_seed=seed, **row)
                for row in compare(root / "v3" / "full" / name, root / "v4" / name)
            )
        if len(rows) != len(c["full_seeds"]) * 9 * 4 * 2 * 2:
            raise ValueError("Incomplete matched comparisons")
        df = pd.DataFrame(rows)
        df.to_csv(out / "gate_minus_v3.csv", index=False)
        df.groupby(["source", "protocol", "alpha", "baseline", "metric"]).delta.agg(
            ["mean", "std", "count"]
        ).to_csv(out / "mean_delta.csv")

    staged(root / "paired", build)


def evidence(root, c):
    from .benchmark import run, make_plan
    from .fast_intervals import bootstrap
    from .analysis import paired as contrasts

    out = root / "v2" / "benchmark"
    cfg = c["v2_config"]
    jobs, skips = make_plan(cfg)
    print("V2 fits", len(jobs), "unsupported", len(skips), flush=True)
    status = run(cfg, c["data"], out)
    print(status, flush=True)
    if status["stage"] != "complete":
        raise RuntimeError(f"V2 unfinished. Inspect {out}/jobs/*/failed.json")
    if not (out / "paired.complete.json").exists():
        print("Computing paired V2 gains", flush=True)
        rows = contrasts(out, cfg["bootstrap"], resample=bootstrap)
        expected = sum(j["regime"] == "few_transfer" for j in jobs) * len(cfg["alphas"])
        if len(rows) != expected:
            raise ValueError("Incomplete V2 comparisons")
        write(out / "paired.complete.json", dict(rows=len(rows)))


def preflight(root, data, smoke):
    import torch
    from qkd_transfer.data import load_runs
    from .benchmark import PROTOCOLS, configuration, make_plan
    from .features import representation

    if root == data or data in root.parents or root in data.parents:
        raise ValueError("Use separate input and output trees")
    if any(
        p in {"out_full_new", "out_transfer_final", "out_full_20261113", "out"}
        for p in root.parts
    ):
        raise ValueError("Historical directory protected")
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "plan.json").exists() and any(root.iterdir()):
        raise ValueError("Use an empty output folder or a previous suite root")
    c = read(CONFIG)
    if smoke:
        for part, seed in (("pilot", 734), ("full", 841)):
            c[part].update(per_class=4, windows=5, rounds=1000, calibration=100)
            c[part + "_seeds"] = [seed]
            c[part + "_epochs"] = 2
        c["evidence"] = "configs/physics/evidence_smoke.json"
    cfg = configuration(c["evidence"])
    cfg["fast_intervals"] = True
    if cfg["device"] == "cuda":
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            torch.ones(1, device="cuda").sum().item()
            print("V2 GPU", torch.cuda.get_device_name())
        except RuntimeError as exc:
            print("WARNING using CPU for V2, expect a longer run", exc)
            cfg["device"] = "cpu"
    print("V2 plan", len(make_plan(cfg)[0]), "fits", cfg["device"], flush=True)
    digests = {}
    for p in PROTOCOLS:
        d = load_runs(data, p)
        digests[p] = d.provenance
        for schema in cfg["schemas"]:
            x, mask, _ = representation(d, schema)
            if not mask.any():
                raise ValueError("No support for " + schema)
            del x, mask
        print(p, len(d.labels), "sessions", d.num.shape[1], "windows", flush=True)
        del d
    c.update(
        data=str(data),
        smoke=smoke,
        v2_config=cfg,
        inputs=digests,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    free = shutil.disk_usage(root).free / 2**30
    print("Free GiB", round(free, 1), flush=True)
    if free < (0.6 if smoke else 5):
        raise OSError("Insufficient working space")
    plan = root / "plan.json"
    if plan.exists() and read(plan) != c:
        raise ValueError(
            "Code, device, inputs or settings changed. Choose a new output root."
        )
    if not plan.exists():
        write(plan, c)
        (root / "packages.txt").write_text(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        )


def worker(name, root):
    import torch

    torch.set_num_threads(1)
    {"v2": evidence, "v3": losses, "v4": gates, "paired": paired}[name](
        root, read(root / "plan.json")
    )


def supervise(root):
    with locked(root / "suite.lock") as lock:
        (root / "suite.pid").write_text(str(os.getpid()))

        def launch(name):
            env = os.environ.copy()
            if name != "v2":
                env["CUDA_VISIBLE_DEVICES"] = ""
            status = root / f"{name}.json"
            with (root / f"{name}.log").open("a") as log:
                for i in (1, 2):
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            "qkd_physics.three_studies",
                            name,
                            str(root),
                        ],
                        pass_fds=(lock.fileno(),),
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    info = dict(pid=proc.pid, attempt=i, started=time.time())
                    write(status, dict(**info, state="running"))
                    rc = proc.wait()
                    write(
                        status,
                        dict(
                            **info,
                            state="failed" if rc else "complete",
                            exit=rc,
                            ended=time.time(),
                        ),
                    )
                    print(name, "exit", rc, flush=True)
                    if rc == 0:
                        return True
                    if i == 1:
                        time.sleep(5)
                return False

        write(root / "status.json", dict(stage="running", pid=os.getpid()))
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {name: pool.submit(launch, name) for name in NAMES}
            ok3, ok4 = jobs["v3"].result(), jobs["v4"].result()
            paired_ok = ok3 and ok4 and launch("paired")
            if not (ok3 and ok4):
                write(root / "paired.json", dict(state="blocked"))
            ok2 = jobs["v2"].result()
        passed = ok2 and paired_ok
        write(
            root / "status.json",
            dict(
                stage="complete" if passed else "incomplete",
                v2=ok2,
                v3=ok3,
                v4=ok4,
                paired=paired_ok,
            ),
        )
        if not passed:
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "supervise", "paired", *NAMES])
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "check":
        preflight(root, args.data.resolve(), args.smoke)
    elif args.command == "supervise":
        supervise(root)
    else:
        worker(args.command, root)
