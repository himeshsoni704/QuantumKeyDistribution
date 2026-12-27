"""Draw the data figures of the paper and the supplement.

usage: python -m paper.figures [--data build/data] [--out build/figures]

Figure 1 is a TikZ drawing without data: pdflatex paper/fig1_design.tex
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .common import DIRECTIONS, LABEL, PROTOCOLS, ROOT

INK, GREY, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
COLOUR = dict(bb84=BLUE, bkm07=ORANGE, e91=GREEN)
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": GREY,
    "ytick.color": INK,
    "axes.edgecolor": "#bbbbbb",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
}


def arrow(a, b):
    return f"{LABEL[a]} → {LABEL[b]}"


def value_axis(ax, axis="x"):
    getattr(ax, axis + "axis").grid(True, color=GRID)
    ax.set_axisbelow(True)


def fig2_zero_shot(data):
    table = data("fig2_zero_shot").set_index(["source", "target"])
    blues = LinearSegmentedColormap.from_list("b", ["#f3f8fe", BLUE, "#0b3a70"])
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.65), gridspec_kw=dict(wspace=0.3))
    panels = (("auroc", "(a) AUC", 0.5), ("honest_false_alarm_rate", "(b) False-alarm rate", 0))
    for ax, (key, title, low) in zip(axes, panels):
        mean = np.array([[table.loc[(s, t), key + "_mean"] for t in PROTOCOLS] for s in PROTOCOLS])
        ax.imshow(mean, cmap=blues, vmin=low, vmax=1)
        for i, s in enumerate(PROTOCOLS):
            for j, t in enumerate(PROTOCOLS):
                row = table.loc[(s, t)]
                colour = "white" if (mean[i, j] - low) / (1 - low) > 0.42 else INK
                text = dict(ha="center", va="center", color=colour)
                ax.text(j, i - 0.07, f"{mean[i, j]:.2f}", fontsize=10, **text)
                span = f"{row[key + '_min']:.2f} to {row[key + '_max']:.2f}"
                ax.text(j, i + 0.27, span, fontsize=6.3, **text)
        ax.set_xticks(range(3), LABEL.values())
        ax.set_yticks(range(3), LABEL.values())
        ax.tick_params(length=0, colors=INK)
        ax.set_xlabel("Tested on")
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xticks([0.5, 1.5], minor=True)
        ax.set_yticks([0.5, 1.5], minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Trained and calibrated on")
    return fig


def fig3_honest_qber(data):
    qber, model = data("fig3_honest_qber"), data("fig4_predicted_vs_observed")
    model = model[model.source == "bb84"].set_index("target")
    tau = 100 * model.threshold.iloc[0]
    fig, axes = plt.subplots(3, 1, figsize=(5.6, 3.3), sharex=True, gridspec_kw=dict(hspace=0.3))
    for ax, p in zip(axes, PROTOCOLS):
        q = 100 * qber[qber.protocol == p].qber
        ax.hist(q, np.arange(0, 12.01, 0.25), color=BLUE, edgecolor="white", linewidth=0.5)
        ax.axvline(tau, color=ORANGE, lw=1.8)
        top = ax.get_ylim()[1]
        ax.set_ylim(0, top * 1.12)
        ax.set_xlim(0, 15.5)
        ax.set_ylabel("Sessions", fontsize=7, color=GREY)
        ax.tick_params(axis="y", labelsize=6.5, colors=GREY)
        right = dict(ha="right", va="top")
        ax.text(15.4, top * 1.05, f"{LABEL[p]}: mean {q.mean():.1f}%, SD {q.std():.2f}", **right)
        ax.text(15.4, top * 0.78, f"{100 * model.observed[p]:.0f}% above threshold", color=GREY, **right)
    axes[0].text(tau + 0.12, axes[0].get_ylim()[1] * 0.42, "BB84 threshold", fontsize=7.5)
    axes[2].set_xticks(range(0, 13, 2))
    axes[2].set_xlabel("QBER of an honest session (%)")
    return fig


def fig4_error_model(data):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), gridspec_kw=dict(wspace=0.12))
    observed = dict(marker="o", ms=6, color=BLUE, mec="white", mew=0.8, ls="")
    predicted = dict(marker="D", ms=4.6, mfc="none", mec=ORANGE, mew=1.3, ls="")
    y = np.arange(9)[::-1]
    panels = (
        ("fig4_predicted_vs_observed", "(a) 2,000 key bits"),
        ("fig4_short_sessions", "(b) 64 key bits"),
    )
    for ax, (name, title) in zip(axes, panels):
        t = data(name)
        ax.hlines(y, t.lo * 100, t.hi * 100, color=BLUE, lw=1.8)
        ax.plot(t.observed * 100, y, label="Observed, 95% interval", **observed)
        ax.plot(t.predicted * 100, y, label="Predicted, no fitted parameter", **predicted)
        ax.set_yticks(y, [arrow(*d) for d in zip(t.source, t.target)] if ax is axes[0] else [])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(-4, 105)
        ax.set_ylim(-0.6, 8.6)
        ax.set_xlabel("Honest sessions flagged (%)")
        ax.set_title(title, fontsize=8.5, loc="left")
        value_axis(ax)
    handles = axes[0].get_legend_handles_labels()
    fig.legend(*handles, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=7.5)
    ax = axes[2]
    box = ax.get_position()
    ax.set_position([box.x0 + 0.085, box.y0, box.width - 0.04, box.height])
    t, y = data("study2_thresholds"), np.arange(6)[::-1]
    ax.plot(t.measured * 100, y, **observed)
    ax.plot(t.predicted * 100, y, **predicted)
    ax.set_yticks(y, [f"{LABEL[p]}, {100 * a:.0f}%" for p, a in zip(t.source, t.alpha)])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 14)
    ax.set_xticks(range(0, 15, 4))
    ax.set_ylim(-0.6, 5.6)
    ax.set_xlabel("QBER threshold (%)")
    ax.set_title("(c) Study 2 thresholds", fontsize=8.5, loc="left")
    value_axis(ax)
    return fig


def fig5_repairs(data):
    table = data("fig5_repairs")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    bars = (
        ("source", "Source threshold, unchanged", ORANGE, 0.25),
        ("renormalised", "Inputs renormalised on target", GREEN, 0),
        ("reset", "Threshold reset on target", BLUE, -0.25),
    )
    for name, label, colour, shift in bars:
        t = table[table.procedure == name].set_index(["source", "target"]).loc[DIRECTIONS]
        y = -np.arange(6) + shift
        ax.barh(y, t.far * 100, 0.21, color=colour, label=label)
        ax.hlines(y, t.lo * 100, t.hi * 100, color=INK, lw=0.8)
        for yy, mean, high in zip(y, t.far * 100, t.hi * 100):
            ax.text(max(mean, high) + 1.5, yy, f"{mean:.0f}", va="center", fontsize=7)
    ax.axvline(5, color=GREY, lw=0.9, ls=(0, (3, 2)))
    ax.set_yticks(-np.arange(6), [arrow(*d) for d in DIRECTIONS])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Honest target sessions flagged (%). Dashed line: 5% target")
    ax.legend(frameon=False, loc="lower right", fontsize=7.5)
    return fig


def fig6_evidence_transfer(data):
    runs = data("fig6_study2_runs")
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.75), sharey=True, gridspec_kw=dict(wspace=0.08))
    models = (
        ("qber", "QBER", ORANGE),
        ("static_errors", "Error evidence", GREEN),
        ("static_scan", "All evidence with scan", BLUE),
    )
    for ax, target in zip(axes, PROTOCOLS):
        sources = [target] + [p for p in PROTOCOLS if p != target]
        for i, source in enumerate(sources):
            for j, (name, label, colour) in enumerate(models):
                part = runs[(runs.source == source) & (runs.protocol == target) & (runs.model == name)]
                recall, x = 100 * part.recall, i + (j - 1) * 0.27
                ax.bar(x, recall.mean(), 0.235, color=colour, label=label if i == 0 else None)
                spread = x + np.linspace(-0.06, 0.06, len(recall))
                ax.plot(spread, recall, "o", ms=2.1, color=INK, mew=0)
                ax.text(x, recall.max() + 1.1, f"{recall.mean():.0f}", ha="center", fontsize=6.5)
        ax.set_xticks(range(3), [LABEL[s] + ("\n(own)" if s == target else "") for s in sources])
        ax.tick_params(axis="x", length=0, colors=INK)
        ax.set_title(f"Tested on {LABEL[target]}", fontsize=8.5, loc="left")
        ax.set_ylim(0, 50)
        value_axis(ax, "y")
    axes[0].set_ylabel("Attacked sessions detected (%)")
    axes[1].set_xlabel("Protocol that supplied the attack labels")
    handles = axes[1].get_legend_handles_labels()
    fig.legend(*handles, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.06), fontsize=7.5)
    return fig


def fig7_ablation(data):
    table = data("fig7_contrasts").set_index(["contrast", "protocol"])
    labels = {
        "static_scan-qber": "Scan monitor minus QBER",
        "physics_scan-physics": "Adding a scan",
        "static_scan-physics_scan": "Fixed reference minus\nlearned physics forecast",
        "physics-free": "Physics constraint minus\nunconstrained forecast",
    }
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    for r, contrast in enumerate(labels):
        for i, p in enumerate(PROTOCOLS):
            row, y, colour = table.loc[(contrast, p)], -r * 1.1 - i * 0.26, COLOUR[p]
            ax.hlines(y, row.lo, row.hi, color=colour, lw=1.8)
            face = colour if row.holm < 0.05 else "white"
            label = LABEL[p] if r == 0 else None
            ax.plot(row.delta_pp, y, "o", ms=6, color=face, mec=colour, mew=1.4, label=label)
            ax.text(row.hi + 0.7, y, f"{row.delta_pp:+.1f}", va="center", fontsize=7)
    ax.axvline(0, color=GREY, lw=0.9)
    ax.set_yticks([-r * 1.1 - 0.26 for r in range(4)], labels.values())
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-2.5, 32)
    ax.set_xlabel("Difference in recall at a 1% false-alarm target (points)")
    ax.legend(frameon=False, loc="lower right")
    value_axis(ax)
    return fig


def figS1_attack_family(data):
    names = dict(
        intercept_resend="intercept-resend",
        pns="photon-number splitting",
        blocking="blocking",
        loss_manipulation="loss manipulation",
        pns_matched="matched PNS",
        symmetric_attack="symmetric interception",
        asymmetric_attack="asymmetric interception",
        ancilla="ancilla probe",
        extra_depolarisation="extra depolarisation",
    )
    table = data("figS_attack_family")
    keys = list(dict.fromkeys(zip(table.protocol, table.attack)))
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    for name, label, colour, shift in (
        ("qber", "QBER", ORANGE, 0.18),
        ("static_scan", "Scan monitor", BLUE, -0.18),
    ):
        t = table[table.model == name].set_index(["protocol", "attack"]).loc[keys]
        y = -np.arange(len(keys)) + shift
        ax.barh(y, t.recall, 0.32, color=colour, label=label, xerr=t.sd, error_kw=dict(lw=0.8, ecolor=INK))
        for mean, sd, yy in zip(t.recall, t.sd, y):
            ax.text(mean + sd + 1, yy, f"{mean:.0f}", va="center", fontsize=6.8)
    ax.set_yticks(-np.arange(len(keys)), [f"{LABEL[p]}: {names[a]}" for p, a in keys])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Attacked sessions detected at a 1% target (%)")
    ax.set_xlim(0, 64)
    ax.legend(frameon=False, loc="upper right")
    return fig


def figS2_label_budget(data):
    table = data("figS_label_budget")
    gain = 100 * table["mean"]
    fig, ax = plt.subplots(figsize=(4.4, 2.4))
    ax.bar(range(len(gain)), gain, 0.55, color=BLUE)
    ax.axhline(0, color=GREY, lw=0.9)
    for i, v in enumerate(gain):
        side = dict(va="bottom") if v > 0 else dict(va="top")
        ax.text(i, v + np.copysign(0.25, v), f"{v:+.1f}", ha="center", fontsize=7.5, **side)
    ax.set_xticks(range(len(gain)), [f"{100 * f:.0f}%" for f in table.fraction])
    ax.set_ylim(-6, 6.5)
    ax.set_xlabel("Target labels used for training")
    ax.set_ylabel("Macro-F1, transfer\nminus scratch (points)")
    return fig


FIGURES = (
    fig2_zero_shot,
    fig3_honest_qber,
    fig4_error_model,
    fig5_repairs,
    fig6_evidence_transfer,
    fig7_ablation,
    figS1_attack_family,
    figS2_label_budget,
)


def draw(data_dir, out):
    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for function in FIGURES:
            fig = function(lambda name: pd.read_csv(data_dir / f"{name}.csv"))
            # No creation date, so that unchanged data give unchanged files.
            fig.savefig(out / f"{function.__name__}.pdf", metadata=dict(CreationDate=None))
            fig.savefig(out / f"{function.__name__}.png", dpi=300)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", default=ROOT / "build" / "data")
    parser.add_argument("--out", default=ROOT / "build" / "figures")
    args = parser.parse_args()
    draw(args.data, args.out)
    print(f"wrote {len(FIGURES)} figures to {args.out}")


if __name__ == "__main__":
    main()
