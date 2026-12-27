"""Regenerate the Study 1 sessions, or a short-session dataset, in parallel.

``qkd_pipeline.generate`` simulates one session after another. Each session has its own
seed and its own cache file, so worker processes can fill the cache in any order and
``generate`` then only assembles the arrays. The result does not depend on the number
of workers.

usage: python -m experiments.generate_study1 --out DIR [--workers 4] [--protocols e91 ...]
       python -m experiments.generate_study1 --out DIR --short --data-seed 2026120103
"""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import qkd_pipeline as sim

ROOT = Path(__file__).resolve().parents[1]


def configuration(out, protocols, data_seed=20260913, short=False, smoke=False):
    """Archived settings of Study 1, or of the two sets with 64 key bits per session.

    ``smoke`` keeps 64 key bits and makes the set small enough for a quick trial.
    """
    extra = {}
    if short or smoke:
        extra = dict(
            key_events=64,
            runs_per_class=50,
            stress_per_class=50,
            calibration_extra_per_class=45,
            stress_suite="drift",
            device="cpu",
            smoke=True,
        )
    if smoke:
        extra.update(runs_per_class=20, stress_per_class=5, calibration_extra_per_class=20)
    return sim.Config(out=str(out), protocols=tuple(protocols), data_seed=data_seed, **extra)


def sessions(cfg):
    """(protocol, index, attack, seed, stress) in the order used by ``qkd_pipeline.generate``."""
    for protocol in cfg.protocols:
        index = 0
        for scenario, stress, count in (
            ("main", False, cfg.runs_per_class),
            ("stress", True, cfg.stress_per_class),
            ("cal_A", False, cfg.calibration_extra_per_class),
            ("cal_B", False, cfg.calibration_extra_per_class),
        ):
            for attack in cfg.classes[protocol]:
                for i in range(count):
                    seed = sim.SeedBook(cfg.data_seed).seed(f"{protocol}/{scenario}/{attack}", i)
                    yield protocol, index, attack, seed, stress
                    index += 1


def simulate(job):
    """Simulate one session and store it in the cache format that ``generate`` reads."""
    cfg, source, (protocol, index, attack, seed, stress) = job
    folder = Path(cfg.out) / "data" / protocol
    run_id = f"{protocol}_{index:06d}"
    feature_path = folder / "features" / f"{run_id}.npz"
    original_path = folder / "original_features" / f"{run_id}.json"
    if feature_path.exists() and original_path.exists():
        return
    record, meta, original = sim.simulate_observations(cfg, protocol, attack, seed, stress)
    num, den, edges = sim.window_features(protocol, record, cfg.windows)
    sim.save_json(original_path, original)
    sim._atomic_savez_compressed(
        feature_path,
        num=num,
        den=den,
        edges=edges,
        run_id=np.asarray(run_id),
        protocol=np.asarray(protocol),
        seed=np.asarray(seed, dtype=np.int64),
        windows=np.asarray(cfg.windows, dtype=np.int64),
        config_digest=np.asarray(cfg.digest),
        source_sha256=np.asarray(source),
        meta_json=np.asarray(json.dumps(sim.json_safe(meta), sort_keys=True)),
    )


def run(cfg, workers):
    source = hashlib.sha256(Path(sim.__file__).read_bytes()).hexdigest()
    for protocol in cfg.protocols:
        for name in ("features", "original_features"):
            (Path(cfg.out) / "data" / protocol / name).mkdir(parents=True, exist_ok=True)
    jobs = [(cfg, source, job) for job in sessions(cfg)]
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for done, _ in enumerate(pool.map(simulate, jobs, chunksize=4), 1):
            if done % 200 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} sessions, {time.monotonic() - start:.0f} s", flush=True)
    sim.generate(cfg)


def verify(cfg):
    """Compare the arrays with the hashes recorded when the paper's datasets were made."""
    known = json.loads((ROOT / "results" / "archived_hashes.json").read_text())["study1_arrays"]
    same = True
    for protocol in cfg.protocols:
        path = Path(cfg.out) / "data" / protocol / "arrays.npz"
        match = hashlib.sha256(path.read_bytes()).hexdigest() == known[protocol]
        print(protocol, "identical to the archived dataset" if match else "DIFFERS from the archived dataset")
        same &= match
    return same


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--protocols", nargs="+", default=["bb84", "bkm07", "e91"])
    parser.add_argument("--short", action="store_true", help="64 key bits per session")
    parser.add_argument("--smoke", action="store_true", help="small set for a quick trial")
    parser.add_argument("--data-seed", type=int, default=20260913)
    args = parser.parse_args()
    cfg = configuration(args.out, args.protocols, args.data_seed, args.short, args.smoke)
    run(cfg, args.workers)
    if not (args.short or args.smoke) and args.data_seed == 20260913 and not verify(cfg):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
