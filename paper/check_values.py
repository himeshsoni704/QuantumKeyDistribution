"""Check every number quoted in the paper's text against the rebuilt data.

``results/reported_values.csv`` lists each quoted number as it is printed. This script
computes the same number from ``build/data`` and the exploratory analyses and accepts half
a unit in the last printed digit. Four numbers were printed from random
samples and carry their own tolerance. The exit status is 1 if a number differs.

usage: python -m paper.check_values [--data build/data] [--exploratory build/exploratory]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

from . import simulator_checks
from .common import DIRECTIONS, PROTOCOLS, RESULTS, ROOT, result


def smallest_calibration_set(target_percent):
    """Fewest honest sessions for which the order-statistic threshold exists."""
    return next(n for n in range(1, 1000) if -(-(n + 1) * (100 - target_percent) // 100) <= n)


def compute(data, exploratory):
    """Values by key. Rates are in percent, differences in percentage points."""
    read = lambda name, *keys: pd.read_csv(Path(data) / f"{name}.csv").set_index(list(keys))
    extra = lambda name: pd.read_csv(Path(exploratory) / f"{name}.csv")
    out = {}

    zero = read("fig2_zero_shot", "source", "target")
    for a in PROTOCOLS:
        for b in PROTOCOLS:
            r, key = zero.loc[(a, b)], f"study1.{a}.{b}"
            for stat in ("mean", "min", "max"):
                out[f"{key}.auc_{stat}"] = r[f"auroc_{stat}"]
                out[f"{key}.far_{stat}"] = 100 * r[f"honest_false_alarm_rate_{stat}"]
            out[f"{key}.recall_mean"] = 100 * r.attack_recall_mean
    lopo = pd.read_csv(Path(data) / "tab_lopo.csv").query("target == 'bkm07'").honest_false_alarm_rate * 100
    replicated = pd.read_csv(Path(data) / "tab_bkm07_e91_replication.csv")
    for stat in ("mean", "min", "max"):
        out[f"study1.two_sources.bkm07.far_{stat}"] = getattr(lopo, stat)()
        out[f"replication.far_{stat}"] = 100 * getattr(replicated.honest_false_alarm_rate, stat)()
        out[f"replication.auc_{stat}"] = getattr(replicated.auroc, stat)()

    qber = pd.read_csv(Path(data) / "fig3_honest_qber.csv").groupby("protocol").qber.agg(["mean", "std"])
    for p in PROTOCOLS:
        out[f"honest_qber.{p}.mean"] = 100 * qber["mean"][p]
    out["honest_qber.e91_to_bb84_sd_ratio"] = qber["std"].e91 / qber["std"].bb84

    for name, key in (("fig4_predicted_vs_observed", "model"), ("fig4_short_sessions", "short")):
        t = read(name, "source", "target")
        for (a, b), r in t.iterrows():
            out[f"{key}.{a}.{b}.predicted"] = 100 * r.predicted
            out[f"{key}.{a}.{b}.observed"] = 100 * r.observed
            out[f"{key}.{a}.{b}.flagged"] = r.flagged
            if key == "model":
                out[f"model.threshold.{a}"] = 100 * r.threshold
        out[f"{key}.mean_absolute_error"] = 100 * (t.predicted - t.observed).abs().mean()
        out[f"{key}.predictions_inside_interval"] = t.predicted.between(t.lo, t.hi).sum()
    limits = read("study2_thresholds", "source", "alpha").xs(0.01, level="alpha")
    for p in PROTOCOLS:
        out[f"study2.threshold.{p}.predicted"] = 100 * limits.predicted[p]
        out[f"study2.threshold.{p}.measured"] = 100 * limits.measured[p]
    out["study2.untested_prediction.bb84.bkm07.far"] = 100 * limits.pred_far_bkm07.bb84

    repairs = read("fig5_repairs", "procedure", "source", "target")
    for a, b in DIRECTIONS:
        out[f"reset.{a}.{b}.recall"] = 100 * repairs.recall[("reset", a, b)]
        out[f"renormalised.{a}.{b}.far"] = 100 * repairs.far[("renormalised", a, b)]
    out["reset.far_min"], out["reset.far_max"] = (100 * f(repairs.far["reset"]) for f in (min, max))
    out["session_scaling.far_max"] = 100 * extra("session_scaling").false_alarm_rate.max()

    monitors = read("tab_study2", "source", "protocol", "model")
    for (a, b, m), r in monitors.iterrows():
        out[f"study2.{m}.{a}.{b}.recall"] = 100 * r.recall_mean
    used = monitors.far_mean[monitors.index.isin(["qber", "static_errors", "static_scan"], level="model")]
    out["study2.far_min"], out["study2.far_max"] = 100 * used.min(), 100 * used.max()
    for (m, a, b), r in read("tab_study2_paired", "model", "source", "target").iterrows():
        out[f"study2.{m}.{a}.{b}.difference"] = r.delta
    contrasts = read("fig7_contrasts", "contrast", "protocol")
    for (name, p), r in contrasts.iterrows():
        out[f"contrast.{name}.{p}"] = r.delta_pp
    out["contrast.static_scan-qber.largest_holm_p"] = contrasts.holm["static_scan-qber"].max()

    stress = read("tab_stress", "stage", "regime", "target")
    for stage, key in (("individual_qber", "qber_rule"), ("pairwise_baselines_common", "detectors")):
        for p in PROTOCOLS:
            out[f"stress.{key}.{p}.far"] = 100 * stress.honest_false_alarm_rate[(stage, "within_stress", p)]
            out[f"study1.{key}.{p}.auc"] = stress.auroc[(stage, "within", p)]

    for r in extra("expected_gain").itertuples():
        key = f"expected_gain.{r.dataset}.{'with' if r.features == 'all' else 'without'}"
        out[key + ".auc"], out[key + ".blocking_recall"] = r.auc, 100 * r.recall_blocking
    for r in extra("gated_fusion").itertuples():
        out[f"gated_fusion.{r.protocol}"] = r.delta_points
    limit = Path(exploratory) / "information_limit.csv"
    if limit.exists():
        for r in pd.read_csv(limit).query("attack == 'all'").itertuples():
            out[f"information_limit.{r.protocol}"] = 100 * r.recall

    probe = result("protocol_probe.csv")
    for stat in ("mean", "min", "max"):
        out[f"protocol_probe.{stat}"] = getattr(probe.balanced_accuracy, stat)()
    out["protocol_probe.chance"] = probe.chance.mean()

    for study, name in ((1, "BOTH_LEGS"), (2, "TWO_WAY")):
        per_reflected = getattr(simulator_checks, f"RETURNED_{name}")
        out[f"bkm07_return.study{study}.per_reflected_round"] = per_reflected
        out[f"bkm07_return.study{study}.per_round"] = per_reflected / 2

    out["calibration.smallest_set_5_percent"] = smallest_calibration_set(5)
    out["calibration.smallest_set_1_percent"] = smallest_calibration_set(1)
    # With 100 sessions and a 1% target the threshold is the largest score.
    out["calibration.100_sessions.far_95_percent_limit"] = 100 * stats.beta.ppf(0.95, 1, 100)
    return out


def compare(values, reported):
    rows = []
    for r in reported.itertuples():
        if r.key not in values:
            rows.append((r.key, r.printed, None, "not computed"))
            continue
        digits = len(r.printed.partition(".")[2])
        allowed = float(r.tolerance) if r.tolerance else 0.5 * 10**-digits
        close = abs(values[r.key] - float(r.printed)) <= allowed + 1e-9
        rows.append((r.key, r.printed, round(values[r.key], digits + 3), "ok" if close else "DIFFERS"))
    return pd.DataFrame(rows, columns=["key", "printed", "computed", "status"])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", default=ROOT / "build" / "data")
    parser.add_argument("--exploratory", default=ROOT / "build" / "exploratory")
    args = parser.parse_args()
    reported = pd.read_csv(RESULTS / "reported_values.csv", dtype=str, keep_default_na=False)
    table = compare(compute(args.data, args.exploratory), reported)
    print(table[table.status != "ok"].to_string(index=False) if (table.status != "ok").any() else "")
    print(", ".join(f"{n} {s}" for s, n in table.status.value_counts().items()))
    sys.exit(int((table.status == "DIFFERS").any()))


if __name__ == "__main__":
    main()
