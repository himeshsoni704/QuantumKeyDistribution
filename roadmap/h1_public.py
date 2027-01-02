"""Test of the false-alarm formula on public measurements, as fixed in ``docs/HARDWARE_PLAN.md``.

The files come from Zenodo record 21792844 (Trinity College Dublin, CC BY 4.0). They hold one QBER
value per reading but no number of compared bits. The number is therefore estimated from the
scatter of the calibration readings at one attenuation. Source thresholds come from two files
that were open when the plan was written. All other files are targets.

usage: python -m roadmap.h1_public --files FOLDER --out FOLDER [--development]
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, norm, t as student

from .common import threshold

SOURCES = dict(
    clavis_xgr="characterisation_clavisxgr_full_sweep.csv",
    toshiba_production="characterisation_toshiba_production_full_sweep.csv",
)
TARGETS = (
    "characterisation_clavis3_full_sweep.csv",
    "characterisation_toshiba_research_3runs.csv",
    *(
        f"{signal}_{fibre}_added_fibre_full_sweep.csv"
        for signal in ("baseline_no_signal", *(f"roadm_{p}dbm_injected_signal" for p in (3, 7, 9, 12)))
        for fibre in ("no", "50km")
    ),
)
ALPHAS = (0.01, 0.05)
WIDTH = 5.0  # dB of attenuation in one operating range
LEAST_PER_LEVEL, LEAST_PER_RANGE = 8, 100
INFORMATIVE = (0.03, 0.97)
MARGIN = 0.03


def find(columns, pattern):
    hits = [c for c in columns if re.search(pattern, c, re.IGNORECASE)]
    if len(hits) > 1:
        raise ValueError(f"more than one column fits {pattern}: {hits}")
    return hits[0] if hits else None


def read(path):
    """Recordings of one file: name -> table with attenuation and QBER in time order, and counts left out."""
    raw = pd.read_csv(path)
    qber, level, part = (find(raw, p) for p in ("qber", "voa|attenuation", r"^run|run_?(id|number|no)?$"))
    if qber is None or level is None:
        raise ValueError(f"{path.name}: no QBER or attenuation column in {list(raw)}")
    table = pd.DataFrame(
        dict(level=pd.to_numeric(raw[level], errors="coerce"), q=pd.to_numeric(raw[qber], errors="coerce"))
    )
    if table.q.median() > 0.5:  # given in percent
        table.q /= 100
    table["part"] = raw[part].astype(str) if part else ""
    good = table.level.notna() & (table.q > 0) & (table.q < 0.5)
    stem = path.stem.removeprefix("characterisation_").removesuffix("_full_sweep")
    out = {f"{stem} {k}".strip(): g[["level", "q"]] for k, g in table[good].groupby("part", sort=False)}
    return out, dict(file=path.name, rows=len(raw), left_out=int((~good).sum()), columns="|".join(raw))


def ranges(table):
    """Operating ranges. The first half of the readings at each level calibrates, the second half tests."""
    table = table.assign(order=table.groupby("level").cumcount(), size=table.groupby("level").q.transform("size"))
    table = table[table["size"] >= 2 * LEAST_PER_LEVEL]
    table = table.assign(known=table.order < table["size"] // 2, band=np.floor(table.level / WIDTH + 1e-9) * WIDTH)
    for band, g in table.groupby("band"):
        known, test = g[g.known], g[~g.known]
        if min(len(known), len(test)) >= LEAST_PER_RANGE:
            yield f"{band:g} to {band + WIDTH:g} dB", known, test


def settings(known):
    """Honest error rate and estimated bits per reading at every level."""
    levels = known.groupby("level").q.agg(["mean", "var", "size"])
    q = levels["mean"].to_numpy()
    # One scatter estimate is noisy, so bits follow a power law in the error rate.
    bits = (q * (1 - q) / levels["var"].clip(lower=1e-12)).to_numpy()
    x = np.log(q)
    slope, level = np.polyfit(x, np.log(bits), 1) if len(q) > 2 else (0.0, np.log(np.median(bits)))
    return q, np.exp(slope * x + level).round().clip(1), levels["size"].to_numpy() / levels["size"].sum()


def predictions(known, tau):
    """The formula, and two simpler rules with the same information or less."""
    q, n, weight = settings(known)
    tail = lambda k, q: binom.sf(np.floor(np.round(k * tau, 9)), k, q)
    mean, bits = float(weight @ q), max(1, round(float(weight @ n)))
    return dict(
        formula=float(weight @ tail(n, q)),
        one_rate=float(tail(bits, mean)),
        normal=float(norm.sf((tau - known.q.mean()) / known.q.std(ddof=1))),
    )


def compare(sources, targets):
    """Observed and predicted rate for every source range, target range and level."""
    rows = []
    for source, a in sources.items():
        for band_a, known_a, _ in ranges(a):
            for alpha in ALPHAS:
                tau = threshold(known_a.q, alpha)
                if tau is None:
                    continue
                for target, b in targets.items():
                    for band_b, known, test in ranges(b):
                        if (source, band_a) == (target, band_b):
                            continue
                        row = dict(source=source, source_range=band_a, target=target, target_range=band_b)
                        row.update(alpha=alpha, threshold=tau, readings=len(test), observed=(test.q > tau).mean())
                        own = threshold(known.q, alpha)
                        reset = np.nan if own is None else (test.q > own).mean()
                        rows.append(dict(row, **predictions(known, tau), after_reset=reset))
    return pd.DataFrame(rows)


def upper_bound(values):
    """Mean and one-sided 95% upper limit over recordings."""
    values = np.asarray(values, float)
    if len(values) < 2:
        return float(values.mean()), np.nan
    half = student.ppf(0.95, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(values.mean() + half)


def summary(table):
    """Mean absolute error per recording over the informative cases, and the decision."""
    table = table.assign(**{f"error_{m}": (table[m] - table.observed).abs() for m in ("formula", "one_rate", "normal")})
    names = [f"error_{m}" for m in ("formula", "one_rate", "normal")]
    # A case counts if prediction or observation is away from 0 and 1. This cannot hide a miss.
    low, high = INFORMATIVE
    table["informative"] = table.formula.between(low, high) | table.observed.between(low, high)
    table["informative"] |= (table.formula - table.observed).abs() > low
    use = table[table.informative]
    grouped = use.groupby(["alpha", "target"])
    each = grouped[names].mean().join(grouped.size().rename("cases")).join(
        grouped.error_formula.max().rename("largest_error")
    )
    rows = []
    for alpha, g in each.groupby("alpha"):
        for name in names:
            mean, upper = upper_bound(g[name])
            rows.append(dict(alpha=alpha, rule=name.removeprefix("error_"), recordings=len(g), mean_error=mean, upper=upper))
        mean, upper = upper_bound(g.error_formula - g.error_one_rate)
        rows.append(dict(alpha=alpha, rule="formula minus one_rate", recordings=len(g), mean_error=mean, upper=upper))
    rows = pd.DataFrame(rows)
    limit = rows.rule.map({"formula": MARGIN, "formula minus one_rate": 0.0})
    rows["passed"] = [None if np.isnan(a) else b < a for a, b in zip(limit, rows.upper)]
    return table, each.reset_index(), rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--development", action="store_true", help="use the two open files only")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    notes, sources, targets = [], {}, {}
    for name, file in SOURCES.items():
        found, note = read(args.files / file)
        sources[name] = next(iter(found.values()))
        notes.append(note)
    if args.development:
        targets = sources
    else:
        for file in TARGETS:
            found, note = read(args.files / file)
            targets.update(found)
            notes.append(note)
    table, each, rows = summary(compare(sources, targets))
    # Recordings without a usable range or an informative case stay visible here.
    used = pd.DataFrame([dict(target=k, readings=len(v), ranges=len(list(ranges(v)))) for k, v in targets.items()])
    each = pd.concat([used.assign(alpha=a).merge(each[each.alpha == a], how="left") for a in ALPHAS])
    prefix = "DEVELOPMENT_" if args.development else "MEASURED_"
    for name, frame in dict(files=pd.DataFrame(notes), cases=table, recordings=each, decision=rows).items():
        frame.to_csv(args.out / f"{prefix}{name}.csv", index=False)
    print(each.round(4).to_string(), rows.round(4).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
