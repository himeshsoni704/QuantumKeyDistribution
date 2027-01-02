"""Exploratory repeat of the hardware test with random halves. Written after the planned run.

The ten coexistence files are sorted by QBER within each attenuation, so the planned first and second
halves are the lowest and highest readings. Here the two halves are drawn at random, many times.

    A  nothing else changes
    B  a target recording is one range with all its attenuations, and 8 readings per attenuation are enough

"counted" is the share of the calibration readings above the threshold. It needs no formula, and it is
the fair competitor wherever honest readings of the target exist.

usage: python -m roadmap.h1_explore --files FOLDER --out FOLDER
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import h1_public as h1
from .common import threshold

SPLITS = 200
LEAST_B = 4


def whole(table):
    """The full recording as one range."""
    table = table.assign(order=table.groupby("level").cumcount(), size=table.groupby("level").q.transform("size"))
    table = table[table["size"] >= 2 * LEAST_B]
    first = table.order < table["size"] // 2
    if min(first.sum(), (~first).sum()) >= h1.LEAST_PER_RANGE:
        yield "all", table[first], table[~first]


def taus(sources):
    """Source thresholds exactly as in the planned run."""
    for source, table in sources.items():
        for band, known, _ in h1.ranges(table):
            for alpha in h1.ALPHAS:
                if (tau := threshold(known.q, alpha)) is not None:
                    yield source, band, alpha, tau


def explore(sources, targets, splits=SPLITS, seed=0):
    rng, limits, rows = np.random.default_rng(seed), list(taus(sources)), []
    for split in range(splits):
        for target, table in targets.items():
            mixed = table.iloc[rng.permutation(len(table))]
            for variant, cut in (("A", h1.ranges), ("B", whole)):
                for band, known, test in cut(mixed):
                    for source, source_band, alpha, tau in limits:
                        row = dict(variant=variant, split=split, source=source, source_range=source_band, alpha=alpha)
                        row.update(target=target, target_range=band, observed=(test.q > tau).mean())
                        row["counted"] = (known.q > tau).mean()
                        rows.append(dict(row, **h1.predictions(known, tau)))
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", type=int, default=SPLITS)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sources = {k: next(iter(h1.read(args.files / f)[0].values())) for k, f in h1.SOURCES.items()}
    targets = {k: v for f in h1.TARGETS for k, v in h1.read(args.files / f)[0].items()}
    rows = explore(sources, targets, args.splits)
    case = ["variant", "alpha", "target", "target_range", "source", "source_range"]
    rules = ["formula", "one_rate", "normal", "counted"]
    for rule in rules:
        rows[f"error_{rule}"] = (rows[rule] - rows.observed).abs()
    # The mean absolute error is taken per split first, so noise of a single split is not averaged away.
    table = rows.groupby(case)[["observed", *rules, *(f"error_{r}" for r in rules)]].mean().reset_index()
    low, high = h1.INFORMATIVE
    table["informative"] = table.formula.between(low, high) | table.observed.between(low, high)
    table["informative"] |= (table.formula - table.observed).abs() > low
    use = table[table.informative]
    grouped = use.groupby(["variant", "alpha", "target"])
    each = grouped[[f"error_{r}" for r in rules]].mean().join(grouped.size().rename("cases"))
    each = each.join(grouped.error_formula.max().rename("largest_error")).reset_index()
    decision = []
    for (variant, alpha), g in each.groupby(["variant", "alpha"]):
        for name, values in [(r, g[f"error_{r}"]) for r in rules] + [
            ("formula minus one_rate", g.error_formula - g.error_one_rate),
            ("formula minus counted", g.error_formula - g.error_counted),
        ]:
            mean, upper = h1.upper_bound(values)
            decision.append(dict(variant=variant, alpha=alpha, rule=name, recordings=len(g), mean_error=mean, upper=upper))
    decision = pd.DataFrame(decision)
    for name, frame in dict(cases=table, recordings=each, decision=decision).items():
        frame.to_csv(args.out / f"EXPLORATORY_{name}.csv", index=False)
    print(each.round(4).to_string(), decision.round(4).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
