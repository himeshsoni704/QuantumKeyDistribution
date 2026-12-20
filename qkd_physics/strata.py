"""Paired test-session contrasts against pooled QBER at frozen cutoffs."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from qkd_transfer.data import load_runs


def compare(root, out, reps=1000):
    out = Path(out)
    if not (out / "complete.json").exists():
        raise ValueError("Monitor unfinished")
    metrics = pd.read_csv(out / "metrics.csv", float_precision="round_trip")
    rows = []
    for protocol, part in metrics.groupby("protocol"):
        d = load_runs(root, protocol)
        if d.provenance != json.loads((out / f"{protocol}.json").read_text()):
            raise ValueError("Changed data")
        data = Path(root)
        if (data / "data" / "feature_schema.json").exists():
            data = data / "data"
        ids = d.splits["test"]
        meta = (
            pd.read_csv(data / protocol / "runs.csv").iloc[ids].reset_index(drop=True)
        )
        with np.load(out / f"{protocol}_test.npz", allow_pickle=False) as saved:
            if not np.array_equal(d.groups[ids], saved["groups"]):
                raise ValueError("Group order")
            valid = saved["valid"]
            for alpha, block in part.groupby("alpha"):
                block = block.dropna(subset=["threshold"])
                if block.empty:
                    continue
                baseline = (
                    saved["pooled"]
                    > block.loc[block.model == "pooled", "threshold"].item()
                )
                choices = [("label", meta.label)]
                for field in (
                    "strength",
                    "duration",
                    "start",
                    "distance",
                    "visibility",
                    "error",
                ):
                    if field in meta:
                        values = meta[field].where(meta.label != 0)
                        if values.nunique() > 10:
                            values = pd.qcut(values, 4, duplicates="drop")
                        choices.append((field, values))
                for field, values in choices:
                    for key, group in meta[valid].groupby(values, observed=True):
                        idx = group.index.to_numpy()
                        for row in block.itertuples():
                            alarm = saved[row.model][idx] > row.threshold
                            diff = alarm.astype(int) - baseline[idx]
                            # Exact empirical paired bootstrap of {-1,0,1} differences.
                            freq = np.bincount(diff + 1, minlength=3) / len(idx)
                            draws = np.random.default_rng(730).multinomial(
                                len(idx), freq, reps
                            )
                            low, high = np.quantile(
                                (draws[:, 2] - draws[:, 0]) / len(idx), [0.025, 0.975]
                            )
                            rows.append(
                                dict(
                                    protocol=protocol,
                                    alpha=alpha,
                                    model=row.model,
                                    field=field,
                                    level=str(key),
                                    sessions=len(idx),
                                    alert_rate=alarm.mean(),
                                    delta_vs_pooled=diff.mean(),
                                    low=low,
                                    high=high,
                                )
                            )
    pd.DataFrame(rows).to_csv(out / "strata.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    compare(a.data_root, a.out)
