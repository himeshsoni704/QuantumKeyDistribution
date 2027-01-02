"""Run every open experiment with one command.

usage: python -m roadmap.run_all --root runs [--workers N] [--device cuda] [--trial]
                                 [--only E1 E2 ...] [--skip L2 ...] [--list]

The run can be stopped and started again with the same command. Finished parts are skipped.
A failed part is recorded and the others go on. At the end, all tables and logs are packed
into ``send_back.zip`` in the output folder.
"""

import argparse
import importlib
import os
import platform
import re
import subprocess
import sys
import time
import traceback
import zipfile
from importlib.metadata import version
from pathlib import Path

from .common import REPOSITORY, Run, code_version, save_json

# In this order. E3, H3, H4, O1, O2, O3, L1, L2, L3 and G1 read the data of E1.
ROADMAP = dict(
    E1="transfer on ten new datasets, predictions fixed in advance",
    E2="limits of the error formula",
    E3="statistical baselines",
    H1="real link. SIMULATED stand-in data unless --real is given",
    H2="thresholds under slow drift",
    H3="shared error score and delivery score",
    H4="BB84 with an imperfect loss calibration",
    H5="key cost of a monitor",
    O1="unseen attack families and schedules",
    O2="alarms during the session",
    O3="attacker that adapts to a fixed monitor",
    L1="weight of a physics loss",
    L2="larger networks, pretraining and a GAN",
    L3="small game with a PROXY payoff",
    G1="game with monitors moved between protocols. PROXY payoff",
    B1="two ways to count the BKM07 key error, on new data",
)
# The runs behind the paper, by stage of ``experiments.run``.
PAPER = (
    "study2",
    "data",
    "short",
    "zero_shot",
    "qber",
    "repairs",
    "architectures",
    "replication",
    "label_budget",
)
PACKED = {".csv", ".json", ".log", ".md"}
LARGEST = 25_000_000
# Lists of simulated sessions are large and can be made again from the seeds.
LISTS = ("runs.csv", "splits.json")
# Details of single fits. They hold long lists of session names and stay in the output folder.
DETAILS = ("training.json", "preprocessing.json", "metadata.json", "calibration.json", "history.json")


def default_workers():
    """One process per 4 GB of memory, and one core left free."""
    cores = max(1, (os.cpu_count() or 2) - 1)
    try:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (AttributeError, ValueError, OSError):
        return min(cores, 4)
    return max(1, min(cores, int(memory // 4)))


def child(run, name, real):
    """Command of one part. Each part runs in its own process, so its memory is freed."""
    if name in ROADMAP:
        command = ["-m", "roadmap.run_all", "--root", run.root, "--part", name, "--workers", run.workers]
        command += ["--device", run.device, *(["--trial"] if run.smoke else [])]
        return [str(x) for x in command + (["--real", real] if real and name == "H1" else [])]
    command = ["-m", "experiments.run", name.removeprefix("paper_"), "--root", run.root / "paper"]
    command += ["--workers", run.workers, "--device", run.device, *(["--smoke"] if run.smoke else [])]
    return [str(x) for x in command]


def execute(run, name, real):
    """Run one part, copy its output to a log file, and return its status."""
    status = run.folder("status") / f"{name}.json"
    log = run.folder("logs") / f"{name}.log"
    started = time.time()
    print(f"\n=== {name} ===", flush=True)
    environment = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with open(log, "a", encoding="utf-8") as stream:
        process = subprocess.Popen(
            [sys.executable, *child(run, name, real)],
            cwd=REPOSITORY,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in process.stdout:
            stream.write(line)
            print(line, end="", flush=True)
        code = process.wait()
    record = dict(part=name, finished=code == 0, exit_code=code, seconds=round(time.time() - started, 1))
    record.update(code_version(), workers=run.workers, device=run.device, trial=run.smoke)
    save_json(status, record)
    return record


def scrub(text, root):
    """Remove the paths of this computer from a text."""
    places = {str(root): "OUTPUT", str(REPOSITORY): "REPOSITORY", str(Path.home()): "HOME"}
    for path, name in places.items():
        for form in (path, path.replace("\\", "\\\\"), path.replace("\\", "/")):
            text = text.replace(form, name)
    node = platform.node()
    if len(node) > 3:
        text = re.sub(rf"\b{re.escape(node)}\b", "COMPUTER", text)
    return re.sub(r"(/home/|/Users/|[A-Za-z]:\\+Users\\+)[^/\\\s\"']+", r"\1USER", text)


def pack(root):
    """Collect tables, settings and logs. Simulated data and model weights stay behind."""
    target = root / "send_back.zip"
    temporary = root / "send_back.tmp"
    skipped = []
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            name = path.relative_to(root).as_posix()
            if path.suffix not in PACKED or not path.is_file() or path.name in LISTS + DETAILS:
                continue
            if path.stat().st_size > LARGEST:
                skipped.append(name)
                continue
            archive.writestr(name, scrub(path.read_text(encoding="utf-8", errors="replace"), root))
        for path in sorted(root.glob("e1_scores/*/monitor_scores.npz")) + sorted(root.glob("e2/counts.npz")):
            archive.write(path, path.relative_to(root).as_posix())
        archive.writestr("left_out.txt", "\n".join(skipped) or "nothing")
    temporary.replace(target)
    return target


def names():
    return [*ROADMAP, *(f"paper_{s}" for s in PAPER)]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=Path("runs"), help="output folder, default: runs")
    parser.add_argument("--workers", type=int, default=default_workers(), help="parallel processes")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--trial", action="store_true", help="tiny run that only shows that the code works")
    parser.add_argument("--only", nargs="+", choices=names(), metavar="PART")
    parser.add_argument("--skip", nargs="+", choices=names(), default=[], metavar="PART")
    parser.add_argument("--real", type=Path, help="H1 only: CSV file with measured blocks")
    parser.add_argument("--list", action="store_true", help="show all parts and stop")
    parser.add_argument("--part", choices=[*ROADMAP], help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.list:
        for name in names():
            print(f"{name:20} {ROADMAP.get(name, 'run behind the paper')}")
        return 0
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    root = args.root.resolve()
    if args.trial and not args.part:
        root = root.with_name(root.name + "_trial")
    run = Run(root, args.workers, args.trial, args.device)
    real = args.real.resolve() if args.real else None
    if args.part:
        module = importlib.import_module(f"roadmap.{args.part.lower()}")
        module.run(run, real) if args.part == "H1" and real else module.run(run)
        return 0

    root.mkdir(parents=True, exist_ok=True)
    packages = ("numpy", "scipy", "pandas", "scikit-learn", "torch", "joblib")
    versions = {p: version(p) for p in packages}
    system = dict(system=platform.system(), machine=platform.machine(), cores=os.cpu_count())
    save_json(
        root / "environment.json",
        dict(python=platform.python_version(), **versions, **system, **code_version()),
    )
    print(f"output folder {root}, {args.workers} processes, {args.device}", flush=True)
    failed = []
    try:
        for name in names():
            if name in args.skip or (args.only and name not in args.only):
                continue
            status = root / "status" / f"{name}.json"
            fresh = name == "H1" and real
            if status.exists() and '"finished": true' in status.read_text() and not fresh:
                print(f"{name} is already done", flush=True)
                continue
            if not execute(run, name, real)["finished"]:
                failed.append(name)
                print(f"{name} FAILED, going on with the next part", flush=True)
    except KeyboardInterrupt:
        print("\nstopped. The same command continues from here.", flush=True)
    finally:
        try:
            print(f"\nsend this file back: {pack(root)}", flush=True)
        except OSError:
            traceback.print_exc()
    if failed:
        print("failed parts:", *failed, "\nThe logs are in the file as well.", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
