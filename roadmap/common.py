"""Settings, process pool, thresholds and output files shared by all experiments."""

import json
import multiprocessing
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from paper.common import ATTACKS, PROTOCOLS, auc, binomial_interval, holm, paired_t, threshold

__all__ = [
    *("ATTACKS", "PROTOCOLS", "auc", "binomial_interval", "holm", "paired_t", "threshold"),
    *("Run", "parallel", "alarm_row", "rate", "write_table", "ALPHAS", "PAIRS", "REPOSITORY"),
]

REPOSITORY = Path(__file__).resolve().parents[1]
ALPHAS = (0.01, 0.05)
PAIRS = [(a, b) for a in PROTOCOLS for b in PROTOCOLS]


@dataclass(frozen=True)
class Run:
    """Where to write, how many processes to use, and whether this is only a trial."""

    root: Path
    workers: int = 4
    smoke: bool = False
    device: str = "cpu"

    def size(self, full, smoke):
        return smoke if self.smoke else full

    def folder(self, name):
        path = Path(self.root) / name
        path.mkdir(parents=True, exist_ok=True)
        return path


def _limit_threads():
    import torch

    torch.set_num_threads(1)


def parallel(function, jobs, workers):
    """Apply a module-level function to all jobs, in order, in separate processes."""
    jobs = list(jobs)
    if workers <= 1 or len(jobs) <= 1:
        return [function(job) for job in jobs]
    # Child processes read these before they load numpy. One thread each avoids overload.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=context, initializer=_limit_threads) as pool:
        out = []
        for i, value in enumerate(pool.map(function, jobs), 1):
            out.append(value)
            if i % max(1, len(jobs) // 10) == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
        return out


def rate(alarms):
    """Alarm rate with its exact 95% interval."""
    alarms = np.asarray(alarms, bool)
    k, n = int(alarms.sum()), len(alarms)
    if n == 0:
        return dict(alarms=0, n=0, rate=np.nan, lo=np.nan, hi=np.nan)
    lo, hi = binomial_interval(k, n)
    return dict(alarms=k, n=n, rate=k / n, lo=lo, hi=hi)


def alarm_row(alarms, labels, names, pooled=None, **keys):
    """One result: false-alarm rate, pooled recall and recall per attack family.

    ``labels`` is 0 for honest sessions and i for ``names[i - 1]``. ``pooled`` lists the
    families that count towards the pooled recall. The default is all of them.
    """
    alarms, labels = np.asarray(alarms, bool), np.asarray(labels)
    far = rate(alarms[labels == 0])
    row = dict(keys, false_alarms=far["alarms"], n_honest=far["n"], far=far["rate"])
    row.update(far_lo=far["lo"], far_hi=far["hi"])
    keep = [i for i, n in enumerate(names, 1) if pooled is None or n in pooled]
    row["n_attack"] = int(np.isin(labels, keep).sum())
    row["recall"] = alarms[np.isin(labels, keep)].mean() if row["n_attack"] else np.nan
    for i, name in enumerate(names, 1):
        if (labels == i).any():
            row[f"recall_{name}"] = alarms[labels == i].mean()
    return row


def write_table(run, experiment, name, rows, note=None):
    """Write ``tables/EXPERIMENT_name.csv``. Trial runs are marked in the file name."""
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    prefix = "TRIAL_" if run.smoke else ""
    path = run.folder("tables") / f"{prefix}{experiment}_{name}.csv"
    if note:
        frame = frame.assign(data_origin=note)
    frame.to_csv(path, index=False)
    print(f"  wrote {path.name}, {len(frame)} rows", flush=True)
    return frame


def code_version():
    """Commit of this repository, and whether files were changed since."""
    try:
        git = lambda *a: subprocess.run(
            ["git", *a], cwd=REPOSITORY, capture_output=True, text=True, check=True
        ).stdout.strip()
        return dict(commit=git("rev-parse", "HEAD"), modified=bool(git("status", "--porcelain", "-uno")))
    except (OSError, subprocess.CalledProcessError):
        return dict(commit=None, modified=None)


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str))
    temporary.replace(path)
