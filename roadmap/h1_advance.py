"""Thresholds set before any honest reading of the target exists, as fixed in ``docs/HARDWARE_PLAN_2.md``.

usage: python -m roadmap.h1_advance --known FOLDER --new FOLDER --out FOLDER
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import binom

from .common import threshold
from .h1_public import SOURCES, upper_bound

CONDITIONS = ("baseline", "20s_settling", "5s_settling", "2s_settling", "1s_settling", "continuous", "continuous_noisy", "random")
ALPHAS = (0.05, 0.01)
LEAST = 50
GRID = np.linspace(0.005, 0.3, 5901)


def law(level, constants):
    """Honest error rate of weak pulses at an attenuation in dB."""
    e, c = np.exp(constants)
    s = 10 ** (-np.asarray(level, float) / 10)
    return (0.5 * c + e * s) / (c + s)


def learn(table):
    """Honest law and effective number of bits of one known recording."""
    table = table.sort_values("level", kind="stable")
    v, q = table.level.to_numpy(), table.q.to_numpy()
    miss = lambda p: np.log(law(v, p)) - np.log(q)
    constants = least_squares(miss, np.log([0.02, 1e-4]), loss="soft_l1", f_scale=0.05).x
    near = np.diff(v) <= 0.3
    mean = (q[1:] + q[:-1]) / 2
    z = (np.diff(q) / np.sqrt(2 * mean * (1 - mean)))[near]
    return constants, max(1, round(1 / (1.4826 * np.median(np.abs(z))) ** 2))


def rate(known, levels, tau):
    """False-alarm rate averaged over the known recordings and the settings of the target."""
    return float(np.mean([binom.sf(np.floor(round(n * tau, 9)), n, law(levels, p)).mean() for p, n in known]))


def one_rate(known, levels, tau):
    q = np.mean([law(levels, p).mean() for p, _ in known])
    n = round(np.mean([n for _, n in known]))
    return float(binom.sf(np.floor(round(n * tau, 9)), n, q))


def advance(known, levels, alpha, rule=rate):
    """Smallest threshold of the grid with a predicted rate of at most alpha."""
    low, high = 0, len(GRID) - 1
    while low < high:
        middle = (low + high) // 2
        low, high = (low, middle) if rule(known, levels, GRID[middle]) <= alpha else (middle + 1, high)
    return float(GRID[low])


def load(path):
    raw = pd.read_csv(path)
    table = pd.DataFrame(dict(level=raw.VOA_dB, q=raw.QBER, key=raw.SecureKeyRate_bps))
    table["part"] = raw.Run.astype(str) if "Run" in raw else ""
    good = (table.q > 0) & (table.q < 0.5)
    table = table[good].reset_index(drop=True)
    steps = np.concatenate([np.diff(g.q) for _, g in table.groupby(["part", "level"])])
    return table, dict(file=path.name, rows=len(raw), left_out=int((~good).sum()), rising=(steps >= 0).mean() if len(steps) else np.nan)


def smallest_attack(q, tau, found=0.9):
    """Smallest share of attacked signals at which 90% of the measured readings would exceed tau."""
    shares = np.linspace(0, 1, 1001)
    seen = np.array([(q + f * (0.5 - q) / 2 > tau).mean() for f in shares])
    return float(shares[np.argmax(seen >= found)]) if seen.max() >= found else np.nan


def chance(flagged, readings, known, alpha, draws=200_000, seed=0):
    """Chance of at least this many flagged readings if target and calibration readings are exchangeable.

    The threshold is an order statistic of the calibration readings, so its true rate follows a beta law.
    """
    rng, total = np.random.default_rng(seed), np.zeros(draws)
    for n, m in zip(readings, known):
        k = int(np.ceil((m + 1) * (1 - alpha)))
        total += rng.binomial(n, rng.beta(m + 1 - k, k, draws))
    return float((1 + (total >= flagged).sum()) / (1 + draws))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("known", "new", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    notes = []

    def get(folder, name):
        table, note = load(folder / name)
        notes.append(note)
        return table

    runs = get(args.known, "characterisation_toshiba_research_3runs.csv")
    production = get(args.known, SOURCES["toshiba_production"])
    research = [learn(g) for _, g in runs.groupby("part")]
    sister = [learn(production)]
    files = {c: get(args.new, f"characterisation_perturbation_{c}.csv") for c in CONDITIONS}
    again = get(args.new, "characterisation_toshiba_production_25samples.csv")
    seen = set(zip(production.level.round(3), production.key.round(3)))
    shared = float(np.mean([k in seen for k in zip(again.level.round(3), again.key.round(3))]))

    cases = [(c, f"{v:g} dB", g, research) for c, t in files.items() for v, g in t.groupby("level")]
    cases += [("25_samples", f"{b:g} to {b + 5:g} dB", g, sister) for b, g in again.groupby(again.level // 5 * 5)]
    rows, attacks = [], []
    for name, where, g, known in cases:
        if len(g) < LEAST:
            notes.append(dict(file=f"{name} {where}: {len(g)} readings, not used", rows=len(g)))
            continue
        for alpha in ALPHAS:
            row = dict(recording=name, where=where, readings=len(g), alpha=alpha, mean_qber=g.q.mean())
            row["undisturbed"] = name == "baseline" or (name == "25_samples" and shared <= 0.05)
            row["predicted_mean_qber"] = np.mean([law(g.level, p).mean() for p, _ in known])
            taus = dict(advance=advance(known, g.level, alpha), one_rate=advance(known, g.level, alpha, one_rate))
            same = production[production.level.sub(g.level.iloc[0]).abs() < 0.01]
            taus["production"] = threshold(same.q, alpha) if name != "25_samples" else None
            base = files["baseline"]
            taus["baseline"] = threshold(base[base.level == g.level.iloc[0]].q, alpha) if name not in ("baseline", "25_samples") else None
            for rule, tau in taus.items():
                row[f"tau_{rule}"], row[f"far_{rule}"] = (np.nan, np.nan) if tau is None else (tau, (g.q > tau).mean())
            rows.append(row)
            attacks.append(dict(recording=name, where=where, alpha=alpha, smallest_share=smallest_attack(g.q.to_numpy(), taus["advance"])))
    table = pd.DataFrame(rows)

    decision = []
    for alpha in ALPHAS:
        for rule in ("advance", "one_rate", "production"):
            g = table[(table.alpha == alpha) & table.undisturbed & table[f"far_{rule}"].notna()]
            mean, upper = upper_bound((g[f"far_{rule}"] - alpha).abs())
            decision.append(dict(alpha=alpha, rule=rule, cases=len(g), mean_error=mean, upper=upper, mean_far=g[f"far_{rule}"].mean()))
    decision = pd.DataFrame(decision)
    decision["passed"] = [u < 0.05 if (a, r) == (0.05, "advance") else None for a, r, u in zip(decision.alpha, decision.rule, decision.upper)]

    jumps = []
    for name in CONDITIONS[1:]:
        g = table[(table.recording == name) & (table.alpha == 0.05)]
        flagged, readings = round((g.far_baseline * g.readings).sum()), int(g.readings.sum())
        base = files["baseline"].groupby("level").size()
        size = [int(base[float(w.split()[0])]) for w in g["where"]]
        jumps.append(dict(recording=name, readings=readings, far_baseline_threshold=flagged / readings, far_advance=(g.far_advance * g.readings).sum() / readings,
                          p=chance(flagged, g.readings, size, 0.05)))
    jumps = pd.DataFrame(jumps).sort_values("p")
    jumps["p_holm"] = np.minimum(1, np.maximum.accumulate(jumps.p * np.arange(len(jumps), 0, -1)))
    notes.append(dict(file="share of 25-sample rows also in the full sweep", rows=shared))
    for name, frame in dict(files=pd.DataFrame(notes), cases=table, decision=decision, jumps=jumps, added_attack=pd.DataFrame(attacks)).items():
        frame.to_csv(args.out / f"ADVANCE_{name}.csv", index=False)
        print(f"\n{name}\n", frame.round(4).to_string())


if __name__ == "__main__":
    main()
