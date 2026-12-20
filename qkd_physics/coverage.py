"""Audit zero-key sessions separately. Lack of evidence can trigger a link-health review."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from qkd_transfer.data import load_runs
from .evidence import column
from .monitor import cutoff


def audit(root):
    rows = []
    for protocol in ("bb84", "bkm07", "e91"):
        d = load_runs(root, protocol)
        cal = d.splits["cal_B"]
        cal = cal[d.binary[cal] == 0]
        test = d.splits["test"]
        _, support = column(d, "qber_key")
        k, n = column(d, "detection_rate")
        live = n.sum(1) > 0
        score = 1 - k.sum(1) / n.sum(1).clip(1)
        for alpha in (0.01, 0.05):
            t = cutoff(score[cal[live[cal]]], alpha)
            for label in np.unique(d.labels[test]):
                idx = test[d.labels[test] == label]
                ids = idx[live[idx]]
                no_key = support[ids].sum(1) == 0
                rows.append(
                    dict(
                        protocol=protocol,
                        alpha=alpha,
                        label=label,
                        total=len(idx),
                        usable_delivery=len(ids),
                        zero_key_with_delivery_exposure=no_key.sum(),
                        alerts=None if t is None else (score[ids] > t).sum(),
                        zero_key_alerts=(
                            None if t is None else (score[ids][no_key] > t).sum()
                        ),
                        threshold=t,
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    a = parser.parse_args()
    audit(a.data_root).to_csv(Path(a.out), index=False, mode="x")
