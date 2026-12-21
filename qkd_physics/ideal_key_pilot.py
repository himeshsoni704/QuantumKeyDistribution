"""Honest-only BB84 planning example, separate from optical V3/V4 data.

Uses the fixed-length expression of Tomamichel et al. (2012), Eq. (2).
No keys are produced. This is a numerical utility study, not a QKD engine.
"""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from qkd_transfer.data import sha256
from .key_utility import accounting


def entropy(x):
    if not 0 <= x <= 1:
        raise ValueError("Invalid probability")
    if x == 0 or x == 1:
        return 0.0
    return -x * math.log2(x) - (1 - x) * math.log2(1 - x)


def fixed_budget(n, k, tolerance, leak_ec, eps_sec, eps_cor):
    """Gross whole-bit budget per accepted ideal qubit block, preparation quality 1."""
    if (
        not all(isinstance(x, int) for x in (n, k, leak_ec))
        or min(n, k) < 1
        or leak_ec < 0
    ):
        raise ValueError("Invalid block or leakage")
    if not (0 <= tolerance < 0.5 and 0 < eps_sec < 1 and 0 < eps_cor < 1):
        raise ValueError("Invalid tolerance or security parameters")
    mu = math.sqrt((n + k) / (n * k) * (k + 1) / k * (math.log(4) - math.log(eps_sec)))
    penalty = 1 - 2 * math.log2(eps_sec) - math.log2(eps_cor)
    # Never follow binary entropy down the far side of its maximum.
    uncertainty = entropy(min(0.5, tolerance + mu))
    return max(0, math.floor(n * (1 - uncertainty) - leak_ec - penalty))


def public_tests(rng, size, k, low, high):
    if k % 10:
        raise ValueError("Need ten equal public windows")
    # No hidden disturbance parameter enters the score or protocol decision.
    q = rng.uniform(low, high, size=(size, 1))
    counts = rng.binomial(k // 10, q, size=(size, 10))
    fractions = counts / (k // 10)
    return np.column_stack(
        [
            counts.sum(1) / k,
            fractions.std(1),
            fractions.max(1),
            abs(np.diff(fractions, axis=1)).mean(1),
        ]
    )


def limit(scores, alpha):
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if not 0 < alpha < 1 or rank > len(scores):
        raise ValueError("Insufficient independent calibration")
    return float(np.sort(scores)[rank - 1])


def experiment(seed, total, disclosure, settings):
    k = total * disclosure // 100
    n = total - k
    tolerance = settings["tolerance"]
    leak = math.ceil(n * settings["leak_factor"] * entropy(tolerance))
    length = fixed_budget(
        n, k, tolerance, leak, settings["eps_sec"], settings["eps_cor"]
    )
    streams = np.random.SeedSequence([seed, total, disclosure]).spawn(4)

    def block(i, size, bounds):
        return public_tests(np.random.default_rng(streams[i]), size, k, *bounds)

    train = block(0, settings["train"], settings["ordinary"])
    cal = block(1, settings["calibration"], settings["ordinary"])
    forest = IsolationForest(
        n_estimators=64, max_samples=256, random_state=seed, n_jobs=1
    ).fit(train)

    def scores(x):
        return {
            "qber": x[:, 0],
            "peak": x[:, 2],
            "isolation_forest": -forest.score_samples(x),
        }

    reference = scores(cal)
    for i, condition in enumerate(("ordinary", "shifted"), 2):
        tests = block(i, settings["test"], settings[condition])
        # Fixed pass rule and output length, independent of the secondary monitor.
        approved = np.where(tests[:, 0] <= tolerance, length, 0)
        for model, values in scores(tests).items():
            for alpha in (0.01, 0.05):
                t = limit(reference[model], alpha)
                keep = np.ones(len(values), bool)
                costs = accounting(keep, values > t, keep, approved)
                yield dict(
                    seed=seed,
                    total=total,
                    disclosure_percent=disclosure,
                    n=n,
                    k=k,
                    leak_ec=leak,
                    planned_bits_if_accepted=length,
                    condition=condition,
                    model=model,
                    alpha=alpha,
                    threshold=t,
                    pe_rejected=int((tests[:, 0] > tolerance).sum()),
                    **costs
                )


def run(out):
    settings = dict(
        seeds=list(range(31, 36)),
        sizes=[2000, 20000, 200000],
        disclosures=[5, 10, 20],
        tolerance=0.04,
        eps_sec=1e-10,
        eps_cor=1e-12,
        leak_factor=1.15,
        ordinary=[0.01, 0.035],
        shifted=[0.02, 0.05],
        train=1000,
        calibration=1000,
        test=2000,
        sklearn=sklearn.__version__,
        numpy=np.__version__,
        script=sha256(__file__),
        accounting=sha256(Path(__file__).with_name("key_utility.py")),
    )
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in settings["seeds"]:
        for total in settings["sizes"]:
            for fraction in settings["disclosures"]:
                rows.extend(experiment(seed, total, fraction, settings))
        print("Finished independent seed", seed, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "by_seed.csv", index=False)
    group = [
        "condition",
        "total",
        "disclosure_percent",
        "planned_bits_if_accepted",
        "model",
        "alpha",
    ]
    cols = [
        "honest_sessions",
        "pe_rejected",
        "honest_eligible",
        "honest_alerts",
        "honest_incremental_aborts",
        "honest_bits_before",
        "honest_bits_lost",
        "honest_bits_retained",
    ]
    pooled = df.groupby(group)[cols].sum()
    pooled["honest_far"] = pooled.honest_alerts / pooled.honest_sessions
    pooled["honest_bit_loss_fraction"] = (
        pooled.honest_bits_lost / pooled.honest_bits_before.replace(0, np.nan)
    )
    pooled["retained_per_attempt"] = (
        pooled.honest_bits_retained / pooled.honest_sessions
    )
    pooled.to_csv(out / "pooled.csv")
    (out / "complete.json").write_text(json.dumps(settings, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
