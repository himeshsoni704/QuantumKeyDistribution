"""Write the LaTeX tables of the paper and the supplement.

usage: python -m paper.tables [--data build/data] [--out build/tables]
"""

import argparse
from pathlib import Path

import pandas as pd

from .common import LABEL, PROTOCOLS, ROOT

DETECTORS = dict(
    logistic="Logistic regression",
    rf="Random forest",
    boosting="Gradient boosting",
    mlp="Multilayer perceptron",
    ae_lstm="Autoencoder + LSTM",
    jepa_lstm="Latent predictor + LSTM",
)
MONITORS = dict(
    qber="QBER rule",
    static_errors="Errors only",
    static_delivery="Delivery only",
    static="Errors and delivery",
    static_scan="Scan monitor",
    free_errors="Free forecast, errors only",
)
ARCHITECTURES = dict(shared="Shared causal", shared_private="Shared-private", moe="Routed mixture")
BY_SOURCE = [(a, b) for a in PROTOCOLS for b in PROTOCOLS if a != b]
GAP = "\\addlinespace"


def percent(x, digits=1):
    return "none" if pd.isna(x) else f"{100 * x:.{digits}f}"


def points(x):
    return f"${x:+.1f}$".replace("+0.0", "0.0").replace("-0.0", "0.0")


def adjusted_p(p):
    if p < 0.001:
        return "$<0.001$"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def arrow(a, b):
    return f"{LABEL[a]} $\\to$ {LABEL[b]}"


def tabular(columns, header, rows):
    lines = [r if r == GAP else " & ".join(r) + "\\\\" for r in rows]
    head = " & ".join(header) + "\\\\\\midrule"
    return "\n".join(
        [f"\\begin{{tabular}}{{@{{}}{columns}@{{}}}}\\toprule", head, *lines, "\\bottomrule\\end{tabular}"]
    )


def per_protocol(first):
    return [""] + [f"\\multicolumn{{3}}{{c}}{{{first}{LABEL[p]}}}" for p in PROTOCOLS]


def paired(data):
    table, rows = data("tab_study2_paired"), []
    for name, label in (("static_errors", "Errors only"), ("static_scan", "Scan monitor")):
        for i, r in enumerate(table[table.model == name].itertuples()):
            difference = f"{points(r.delta)} [{points(r.lo)}, {points(r.hi)}]"
            cells = [label if i == 0 else "", arrow(r.source, r.target), f"{r.cross:.1f}", f"{r.own:.1f}"]
            rows.append(cells + [difference, adjusted_p(r.holm)])
        rows.append(GAP)
    header = ["Evidence", "Labels $\\to$ tested", "Other labels", "Own labels"]
    header += ["Difference [95\\% interval]", "Holm $p$"]
    return tabular("llrrrr", header, rows[:-1])


def calibration(data):
    table = data("tab_calibration_size").pivot(index="n", columns="alpha")
    rows = []
    for n, r in table.iterrows():
        cells = [r[(key, alpha)] for key in ("mean", "p95") for alpha in (0.05, 0.01)]
        rows.append([f"{n:,}"] + [percent(c) + ("" if pd.isna(c) else "\\%") for c in cells])
    header = ["$m$", "Mean, 5\\% target", "Mean, 1\\% target"]
    header += ["95\\% limit, 5\\% target", "95\\% limit, 1\\% target"]
    return tabular("rrrrr", header, rows)


def error_model(data):
    rows = [
        [
            arrow(r.source, r.target),
            f"{r.threshold:.4f}",
            f"{r.flagged}/{r.n}",
            f"{percent(r.observed)} [{percent(r.lo)}, {percent(r.hi)}]",
            percent(r.predicted),
            percent(r.predicted_a_priori),
        ]
        for r in data("fig4_predicted_vs_observed").itertuples()
    ]
    header = ["Threshold $\\to$ tested", "$\\tau$", "Flagged", "Observed [95\\% interval]"]
    return tabular("lrrrrr", header + ["Predicted", "Predicted, $\\tau$ also predicted"], rows)


def short_sessions(data):
    rows = [
        [
            arrow(r.source, r.target),
            f"{r.flagged}/{r.n_honest}",
            f"{percent(r.observed)} [{percent(r.lo)}, {percent(r.hi)}]",
            percent(r.predicted),
        ]
        for r in data("fig4_short_sessions").itertuples()
    ]
    header = ["Threshold $\\to$ tested", "Flagged", "Observed [95\\% interval]", "Predicted"]
    return tabular("lrrr", header, rows)


def zero_shot(data):
    table = data("fig2_by_model").set_index(["model", "source", "target"])

    def cell(*key):
        r = table.loc[key]
        return f"{r.auroc:.2f} / {percent(r.honest_false_alarm_rate, 0)} / {percent(r.attack_recall, 0)}"

    rows = [[label] + [cell(m, a, b) for a, b in BY_SOURCE] for m, label in DETECTORS.items()]
    return tabular("lllllll", ["Model"] + [arrow(*d) for d in BY_SOURCE], rows)


def architectures(data):
    table, rows = data("tab_deep_transfer").set_index(["model", "regime", "source", "target"]), []
    for name, label in ARCHITECTURES.items():
        for i, (a, b) in enumerate(BY_SOURCE):
            before, after = (table.loc[(name, regime, a, b)] for regime in ("zero_shot", "honest_reference"))
            cells = [label if i == 0 else "", arrow(a, b), f"{before.auroc:.3f}"]
            for r in (before, after):
                cells += [percent(r.honest_false_alarm_rate), percent(r.attack_recall)]
            rows.append(cells)
        rows.append(GAP)
    header = ["Model", "Direction", "AUC", "FAR, source $\\tau$", "Recall", "FAR, reset $\\tau$", "Recall"]
    return tabular("llrrrrr", header, rows[:-1])


def two_sources(data):
    table = data("tab_lopo").set_index(["model", "target"])
    rows = [["Model"] + ["AUC", "FAR", "Recall"] * 3]
    for name, label in DETECTORS.items():
        cells = [label]
        for p in PROTOCOLS:
            r = table.loc[(name, p)]
            cells += [f"{r.auroc:.3f}", percent(r.honest_false_alarm_rate), percent(r.attack_recall)]
        rows.append(cells)
    return tabular("lrrrrrrrrr", per_protocol("Tested on "), rows)


def replication(data):
    rows = [
        [
            r.stage.split("_")[-1],
            DETECTORS[r.model],
            f"{r.auroc:.3f}",
            percent(r.honest_false_alarm_rate),
            percent(r.attack_recall),
        ]
        for r in data("tab_bkm07_e91_replication").itertuples()
    ]
    return tabular("llrrr", ["Dataset seed", "Model", "AUC", "FAR", "Recall"], rows)


def stress(data):
    table, rows = data("tab_stress").set_index(["stage", "target", "regime"]), []
    for stage, label in (
        ("individual_qber", "QBER rule"),
        ("pairwise_baselines_common", "Mean of nine configurations"),
    ):
        for i, p in enumerate(PROTOCOLS):
            normal, stressed = (table.loc[(stage, p, r)] for r in ("within", "within_stress"))
            rows.append(
                [
                    label if i == 0 else "",
                    LABEL[p],
                    percent(normal.honest_false_alarm_rate),
                    percent(stressed.honest_false_alarm_rate),
                    f"{normal.auroc:.2f}",
                    f"{stressed.auroc:.2f}",
                ]
            )
    header = ["Detector", "Protocol", "FAR, normal", "FAR, stress", "AUC, normal", "AUC, stress"]
    return tabular("llrrrr", header, rows)


def study2(data):
    table = data("tab_study2").set_index(["model", "source", "protocol"])
    rows = [["Monitor"] + ["AUC", "FAR", "Recall (SD)"] * 3]
    for name, label in MONITORS.items():
        cells = [label]
        for p in PROTOCOLS:
            r = table.loc[(name, p, p)]
            cells += [f"{r.auroc_mean:.3f}", percent(r.far_mean)]
            cells.append(f"{percent(r.recall_mean)} ({percent(r.recall_std)})")
        rows.append(cells)
    return tabular("lrrrrrrrrr", per_protocol(""), rows)


# File names match the \input lines of the manuscript.
TABLES = dict(
    tab_paired=paired,
    tab_cal=calibration,
    s_model=error_model,
    s_short=short_sessions,
    s_zero=zero_shot,
    s_deep=architectures,
    s_lopo=two_sources,
    s_rep=replication,
    s_stress=stress,
    s_study2=study2,
)


def write(data_dir, out):
    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, function in TABLES.items():
        (out / f"{name}.tex").write_text(function(lambda n: pd.read_csv(data_dir / f"{n}.csv")))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", default=ROOT / "build" / "data")
    parser.add_argument("--out", default=ROOT / "build" / "tables")
    args = parser.parse_args()
    write(args.data, args.out)
    print(f"wrote {len(TABLES)} tables to {args.out}")


if __name__ == "__main__":
    main()
