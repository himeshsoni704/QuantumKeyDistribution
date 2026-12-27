"""Derive the plotted and tabulated values from the archived tables in ``results/``.

usage: python -m paper.build_data [--out build/data]

No simulation or training happens here. ``results/reference`` holds the values used in
the manuscript; ``paper.check_values`` compares the two.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import error_model as model
from .common import (
    ATTACKS,
    DIRECTIONS,
    PROTOCOLS,
    QBER,
    ROOT,
    binomial_interval,
    holm,
    paired_t,
    result,
    threshold,
)

RATES = ["auroc", "attack_recall", "honest_false_alarm_rate"]


def session_qber(sessions, protocol):
    """QBER and honest flag of the sessions of one protocol."""
    s = sessions[sessions.protocol == protocol]
    return s.assign(qber=s[QBER[protocol]], honest=s.attack == "honest")


def study1_thresholds(alpha=0.05):
    """QBER thresholds from the 200 honest sessions of calibration set B."""
    sessions = result("study1_sessions.csv.gz")
    out = {}
    for p in PROTOCOLS:
        s = session_qber(sessions, p)
        out[p] = threshold(s[s.honest & (s.split == "cal_B")].qber, alpha)
    return out


def honest_qber():
    """Figure 3: QBER of the 670 honest sessions per protocol outside the stress set."""
    sessions = result("study1_sessions.csv.gz")
    parts = [session_qber(sessions, p) for p in PROTOCOLS]
    s = pd.concat(parts)
    return s[s.honest & (s.split != "stress")][["protocol", "qber"]]


def _flagged(target_qber, tau):
    k, n = int((target_qber > tau).sum()), len(target_qber)
    low, high = binomial_interval(k, n)
    return dict(flagged=k, n=n, observed=k / n, lo=low, hi=high)


def error_model_long():
    """Figure 4a: 470 honest sessions per protocol that did not set the threshold."""
    sessions, tau, settings = result("study1_sessions.csv.gz"), study1_thresholds(), model.study1()
    rows = []
    for a in PROTOCOLS:
        predicted_tau = model.predicted_threshold(*settings[a], 0.05)
        for b in PROTOCOLS:
            s = session_qber(sessions, b)
            q = s[s.honest & ~s.split.isin(["stress", "cal_B"])].qber
            rows.append(
                dict(
                    source=a,
                    target=b,
                    threshold=tau[a],
                    **_flagged(q, tau[a]),
                    predicted=model.far(*settings[b], tau[a]),
                    predicted_threshold=predicted_tau,
                    predicted_a_priori=model.far(*settings[b], predicted_tau),
                )
            )
    return pd.DataFrame(rows)


def error_model_short():
    """Figure 4b: the same thresholds on sessions with 64 key bits, two datasets pooled."""
    sessions, tau, settings = result("short_sessions.csv.gz"), study1_thresholds(), model.study1(n=64)
    rows = []
    for a in PROTOCOLS:
        for b in PROTOCOLS:
            s = session_qber(sessions, b)
            row = _flagged(s[s.honest & (s.split != "stress")].qber, tau[a])
            row["n_honest"] = row.pop("n")
            rows.append(dict(source=a, target=b, **row, predicted=model.far(*settings[b], tau[a])))
    return pd.DataFrame(rows)


def study2_thresholds():
    """Figure 4c: measured and predicted QBER thresholds of Study 2."""
    runs, settings = result("study2_runs.csv.gz"), model.study2()
    runs = runs[(runs.model == "qber") & (runs.regime == "within")]
    rows = []
    for p in PROTOCOLS:
        for alpha in (0.01, 0.05):
            t = runs[(runs.protocol == p) & (runs.alpha == alpha)].threshold
            row = dict(source=p, alpha=alpha, measured=t.mean(), sd=t.std(), lo=t.min(), hi=t.max())
            row["predicted"] = model.predicted_threshold(*settings[p], alpha)
            for target in PROTOCOLS:
                row["pred_far_" + target] = model.far(*settings[target], t.mean())
            rows.append(row)
    return pd.DataFrame(rows)


def _means(runs, keys):
    return runs.groupby(keys)[RATES].mean().reset_index()


def zero_shot():
    """Figure 2 and Tables S3 and S5: six detectors, five training seeds each."""
    runs = result("study1_runs.csv.gz")
    runs = runs[runs.study == "out_transfer_final"]
    by_model = _means(runs[runs.regime.isin(["within", "zero_shot"])], ["model", "source", "target"])
    pooled = by_model.groupby(["source", "target"])[RATES].agg(["mean", "min", "max"])
    pooled.columns = ["_".join(c) for c in pooled]
    lopo = _means(runs[runs.regime == "lopo"], ["model", "source", "target"])
    return pooled.reset_index(), by_model, lopo


def architectures():
    """Table S4: four further architectures, before and after resetting the threshold."""
    runs = result("study1_runs.csv.gz")
    return _means(runs[runs.study == "out_crossproto_full_paper"], ["model", "regime", "source", "target"])


def repairs():
    """Figure 5: nine detector configurations under the three procedures."""
    runs = result("study1_runs.csv.gz")
    stage = runs.stage
    sets = dict(
        source=runs[(stage == "pairwise_baselines_common") & (runs.regime == "zero_shot")],
        renormalised=runs[stage == "pairwise_baselines_common_norm_honest"],
        reset=runs[stage == "pairwise_baseline_target_honest_common"],
    )
    rows = []
    for name, part in sets.items():
        for a, b in DIRECTIONS:
            w = part[(part.source == a) & (part.target == b)]
            groups = w.groupby(["model", "representation"], dropna=False).honest_false_alarm_rate.mean()
            rows.append(
                dict(
                    procedure=name,
                    source=a,
                    target=b,
                    fits=len(w),
                    groups=len(groups),
                    far=w.honest_false_alarm_rate.mean(),
                    lo=groups.min(),
                    hi=groups.max(),
                    recall=w.attack_recall.mean(),
                    auc=w.auroc.mean(),
                )
            )
    return pd.DataFrame(rows)


def stress():
    """Table S7: detectors of the tested protocol, normal and stressed channel."""
    runs = result("study1_runs.csv.gz")
    runs = runs[
        runs.stage.isin(["individual_qber", "pairwise_baselines_common"])
        & runs.regime.isin(["within", "within_stress"])
    ]
    return _means(runs, ["stage", "regime", "target"])


def replication():
    """Table S6: BKM07 to E91 on six further datasets."""
    runs = result("study1_runs.csv.gz")
    runs = runs[runs.study.isin(["out_followup_20261121", "out_bkm07_e91_confirmation_20261124"])]
    return _means(runs, ["stage", "model"])


def evidence_transfer():
    """Figure 6 and Tables 2 and S8: evidence types of Study 2 at a 1% target."""
    runs = result("study2_runs.csv.gz")
    runs = runs[runs.alpha == 0.01]
    models = ["qber", "static_errors", "static_delivery", "static", "static_scan", "free_errors"]
    runs = runs[runs.model.isin(models)]
    table = runs.groupby(["source", "protocol", "model"])[["auroc", "far", "recall"]].agg(["mean", "std"])
    table.columns = ["_".join(c) for c in table]
    rows = []
    for name in ("static_scan", "static_errors"):
        recall = runs[runs.model == name].pivot(index="seed", columns=["source", "protocol"], values="recall")
        for a, b in DIRECTIONS:
            mean, low, high, p = paired_t(100 * (recall[(a, b)] - recall[(b, b)]))
            rows.append(
                dict(
                    model=name,
                    source=a,
                    target=b,
                    cross=100 * recall[(a, b)].mean(),
                    own=100 * recall[(b, b)].mean(),
                    delta=mean,
                    lo=low,
                    hi=high,
                    p=p,
                )
            )
    paired = pd.DataFrame(rows)
    paired["holm"] = holm(paired.p)
    columns = ["source", "protocol", "model", "seed", "auroc", "far", "recall"]
    return runs[columns], table.reset_index(), paired


def contrasts():
    """Figure 7: 21 paired contrasts within a protocol, Holm-corrected together."""
    pairs = [
        ("physics", "free"),
        ("physics_scan", "physics"),
        ("physics_scan", "free_scan"),
        ("static_scan", "qber"),
        ("static_scan", "physics_scan"),
        ("static", "qber"),
        ("free", "static"),
    ]
    runs = result("study2_runs.csv.gz")
    runs = runs[(runs.source == runs.protocol) & (runs.alpha == 0.01)]
    recall = runs.pivot(index=["protocol", "seed"], columns="model", values="recall")
    rows = []
    for new, old in pairs:
        for p in PROTOCOLS:
            delta = 100 * (recall.loc[p][new] - recall.loc[p][old])
            mean, low, high, pvalue = paired_t(delta)
            rows.append(
                dict(
                    contrast=f"{new}-{old}",
                    protocol=p,
                    delta_pp=mean,
                    lo=low,
                    hi=high,
                    p=pvalue,
                    wins=int((delta > 0).sum()),
                )
            )
    out = pd.DataFrame(rows)
    out["holm"] = holm(out.p)
    return out


def attack_families():
    """Figure S1: recall by attack family."""
    runs = result("study2_runs.csv.gz")
    runs = runs[(runs.source == runs.protocol) & (runs.alpha == 0.01)]
    rows = []
    for p in PROTOCOLS:
        for i, attack in enumerate(ATTACKS[p], 1):
            for name in ("qber", "static_scan"):
                r = 100 * runs[(runs.protocol == p) & (runs.model == name)][f"recall_{i}"]
                rows.append(dict(protocol=p, attack=attack, model=name, recall=r.mean(), sd=r.std()))
    return pd.DataFrame(rows)


def calibration_size():
    """Table 3: beta law of the false-alarm rate for a threshold set on n sessions."""
    rows = []
    for n in (50, 100, 200, 500, 1000):
        for alpha in (0.05, 0.01):
            rank = int(np.ceil(round((n + 1) * (1 - alpha), 9)))
            law = stats.beta(n + 1 - rank, rank) if rank <= n else None
            rows.append(
                dict(
                    n=n,
                    alpha=alpha,
                    mean=law.mean() if law else np.nan,
                    p95=law.ppf(0.95) if law else np.nan,
                )
            )
    return pd.DataFrame(rows)


def label_budget():
    """Figure S2 (exploratory): pretraining on another protocol against no pretraining."""
    gains = result("label_budget_gains.csv.gz").groupby("fraction").macro_f1_gain
    table = gains.agg(["mean", "std", "size"])
    table["negative_share"] = gains.apply(lambda g: (g < 0).mean())
    return table.reset_index()


def build(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pooled, by_model, lopo = zero_shot()
    runs, table, paired = evidence_transfer()
    tables = {
        "fig2_zero_shot": pooled,
        "fig2_by_model": by_model,
        "fig3_honest_qber": honest_qber(),
        "fig4_predicted_vs_observed": error_model_long(),
        "fig4_short_sessions": error_model_short(),
        "study2_thresholds": study2_thresholds(),
        "fig5_repairs": repairs(),
        "fig6_study2_runs": runs,
        "fig7_contrasts": contrasts(),
        "figS_attack_family": attack_families(),
        "figS_label_budget": label_budget(),
        "tab_study2": table,
        "tab_study2_paired": paired,
        "tab_calibration_size": calibration_size(),
        "tab_deep_transfer": architectures(),
        "tab_lopo": lopo,
        "tab_stress": stress(),
        "tab_bkm07_e91_replication": replication(),
    }
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    return tables


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default=ROOT / "build" / "data")
    args = parser.parse_args()
    print(f"wrote {len(build(args.out))} tables to {args.out}")


if __name__ == "__main__":
    main()
