"""H1: does the formula predict false alarms on a real link?

The analysis needs only error counts per block of honest sessions. No such data came with the
project. Without ``--real`` this module therefore generates blocks with a simple drift model
and marks every file and table SIMULATED. That run tests the analysis code. It says nothing
about hardware. Neighbouring blocks are correlated under drift, so the exact intervals are too
narrow and the difference between links has more uncertainty than they show.

With measured data: python -m roadmap.h1 --root runs --real blocks.csv
Columns: link, period, block, n_bits, n_errors (one row per block, in time order).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import betabinom

from .common import Run, binomial_interval, threshold, write_table

SEED = 2027030100
COLUMNS = ["link", "period", "block", "n_bits", "n_errors"]
SIMULATED = "SIMULATED, not hardware data"
MEASURED = "supplied by the user as measured data"


def simulated_blocks(blocks, seed=SEED):
    """Two invented links in two periods. The error rate wanders slowly around its mean."""
    rng = np.random.default_rng(seed)
    rows = []
    for link, mean, spread, bits in (("SIM_link_A", 0.020, 0.003, 4000), ("SIM_link_B", 0.035, 0.006, 1500)):
        for period, shift in (("SIM_period_1", 0.0), ("SIM_period_2", 0.005)):
            wander = np.empty(blocks)
            wander[0] = rng.normal()
            for i in range(1, blocks):
                wander[i] = 0.98 * wander[i - 1] + np.sqrt(1 - 0.98**2) * rng.normal()
            rate = np.clip(mean + shift + spread * wander, 0.001, 0.5)
            n = rng.poisson(bits, blocks).clip(1)
            k = rng.binomial(n, rate)
            rows += [
                dict(zip(COLUMNS, x)) for x in zip([link] * blocks, [period] * blocks, range(blocks), n, k)
            ]
    return pd.DataFrame(rows).assign(data_origin=SIMULATED)


def read_blocks(path):
    """Read and check a file with measured blocks."""
    frame = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in frame]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if frame.get("data_origin", pd.Series(dtype=str)).astype(str).str.contains("SIMULATED").any():
        raise ValueError("this file is marked SIMULATED and cannot be used as measured data")
    if frame[COLUMNS].isna().any().any():
        raise ValueError("the file has empty cells")
    if (frame.n_bits <= 0).any() or (frame.n_errors < 0).any() or (frame.n_errors > frame.n_bits).any():
        raise ValueError("error counts must lie between 0 and the block size")
    if frame.groupby(["link", "period"]).ngroups < 2:
        raise ValueError("need at least two links or two periods")
    return frame[COLUMNS].assign(data_origin=MEASURED)


def beta_fit(k, n):
    """Beta distribution of the true error rate by moments, without the counting noise."""
    q = k.sum() / n.sum()
    noise = (q * (1 - q) / n).mean()
    spread = max(np.var(k / n, ddof=1) - noise, 1e-12)
    total = max(q * (1 - q) / spread - 1, 1.0)
    return q * total, (1 - q) * total


def predicted_far(n, tau, a, b):
    """Chance that an honest block with n bits exceeds the threshold, averaged over n."""
    return float(betabinom.sf(np.floor(np.round(np.asarray(n) * tau, 9)), n, a, b).mean())


def analyse(frame, alphas=(0.01, 0.05)):
    """First half of each period calibrates, second half tests. All ordered pairs are used."""
    groups = {}
    for key, g in frame.groupby(["link", "period"]):
        g = g.sort_values("block")
        half = len(g) // 2
        groups[" / ".join(map(str, key))] = (g[:half], g[half:])
    rows = []
    for source, (reference, _) in groups.items():
        for target, (known, test) in groups.items():
            a, b = beta_fit(known.n_errors.to_numpy(), known.n_bits.to_numpy())
            for alpha in alphas:
                tau = threshold(reference.n_errors / reference.n_bits, alpha)
                own = threshold(known.n_errors / known.n_bits, alpha)
                if tau is None or own is None:
                    continue
                rate = (test.n_errors / test.n_bits).to_numpy()
                k, n = int((rate > tau).sum()), len(rate)
                low, high = binomial_interval(k, n)
                row = dict(source=source, target=target, alpha=alpha, threshold=tau, blocks=n)
                row.update(observed_far=k / n, lo=low, hi=high)
                row["predicted_far"] = predicted_far(test.n_bits.to_numpy(), tau, a, b)
                row["difference"] = row["observed_far"] - row["predicted_far"]
                row["far_own_threshold"] = float((rate > own).mean())
                rows.append(row)
    return pd.DataFrame(rows)


def run(run, real=None):
    folder = run.folder("h1")
    if real is None:
        frame, prefix = simulated_blocks(run.size(4000, 400)), "SIMULATED_"
        frame.to_csv(folder / "SIMULATED_blocks.csv", index=False)
    else:
        frame, prefix = read_blocks(real), "MEASURED_"
    origin = frame.data_origin.iloc[0]
    write_table(run, "H1", prefix + "observed_and_predicted", analyse(frame), note=origin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--real", type=Path, help="CSV file with measured blocks")
    args = parser.parse_args()
    run(Run(args.root), args.real)
