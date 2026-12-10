"""Figures from measured/saved values only; never synthesize ROC curves from AUC."""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def history(csv, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(csv)
    frame = frame[(frame.regime == "within") & (frame.schema == "full")]
    for protocol in ("bb84", "bkm07", "e91"):
        df = frame[frame.target == protocol].copy()
        df["name"] = df.model + " / " + df.representation
        grouped = df.groupby("name")[
            ["macro_f1", "attack_recall", "honest_false_alarm_rate"]
        ].agg(["mean", "std"])
        fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
        for ax, metric, title in zip(
            axes,
            ("macro_f1", "attack_recall", "honest_false_alarm_rate"),
            ("Macro-F1", "Attack recall", "Honest false alarms"),
        ):
            ax.barh(
                grouped.index,
                grouped[metric]["mean"],
                xerr=grouped[metric]["std"].fillna(0),
                color="#28788e",
                capsize=2,
            )
            ax.set_xlim(0, 1)
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.2)
        fig.suptitle(
            protocol.upper()
            + " — saved binary full-feature within-protocol results\nError bars: SD across training seeds on the same dataset"
        )
        fig.tight_layout()
        fig.savefig(out / (protocol + "_historical.png"), dpi=150)
        plt.close(fig)


def roc(job, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    found = False
    for path in Path(job).glob("roc_*.csv"):
        data = pd.read_csv(path)
        ax.plot(data.fpr, data.tpr, label=path.stem)
        found = True
    if not found:
        raise FileNotFoundError("No actual ROC coordinate files found")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(
        xlabel="Honest false-alarm rate",
        ylabel="Attack recall",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "roc.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["history", "roc"])
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    (history if a.command == "history" else roc)(a.input, a.out)
