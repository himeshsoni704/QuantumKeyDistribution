"""Summarise independent acquisitions without counting repeated training seeds as datasets."""

import json, argparse
from pathlib import Path
import pandas as pd
from .loss_pilot import PROTOCOLS


def summarize(paths, out):
    tables = []
    family = []
    deltas = []
    details = []
    seen = set()
    for path in map(Path, paths):
        if not (path / "complete.json").exists():
            raise ValueError(f"unfinished: {path}")
        meta = {p: json.loads((path / f"{p}.json").read_text()) for p in PROTOCOLS}
        fingerprints = {m["data"]["arrays_sha256"] for m in meta.values()}
        if seen & fingerprints:
            raise ValueError("Repeated data; aggregate model seeds separately first")
        seen.update(fingerprints)
        ix = len(tables)
        tables.append(pd.read_csv(path / "scores.csv").assign(dataset=ix))
        deltas.append(pd.read_csv(path / "paired.csv").assign(dataset=ix))
        for row in json.loads((path / "families.json").read_text()):
            family.append(
                dict(
                    dataset=ix,
                    protocol=row["protocol"],
                    model=row["model"],
                    macro_f1=row["macro_f1"],
                )
            )
        for p, m in meta.items():
            details.append(
                dict(
                    dataset=ix,
                    protocol=p,
                    sha256=m["data"]["arrays_sha256"],
                    data_seed=m["data"]["config"].get("seed"),
                    model_seed=json.loads((path / "args.json").read_text())["seed"],
                    **{
                        key + "_" + k: v
                        for key in ("free", "physics")
                        for k, v in m[key].items()
                    },
                )
            )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    frame = pd.concat(tables)
    group = ["source", "protocol", "alpha", "model"]
    metrics = [
        "auroc",
        "average_precision",
        "standardized_partial_auc",
        "recall",
        "far",
    ]
    metrics.extend([k for k in frame if k.startswith("recall_") and k.count("_") == 1])
    frame.groupby(group)[metrics].agg(["mean", "std", "count"]).pipe(flatten).to_csv(
        out / "performance.csv"
    )
    pd.DataFrame(family).groupby(["protocol", "model"]).macro_f1.agg(
        ["mean", "std", "count"]
    ).to_csv(out / "families.csv")
    pd.concat(deltas).to_csv(out / "paired_by_dataset.csv", index=False)
    pd.DataFrame(details).to_csv(out / "fits.csv", index=False)
    frame[
        group
        + ["dataset", "calibration", "insufficient", "test", "abstentions"]
        + metrics
    ].to_csv(out / "by_dataset.csv", index=False)


def flatten(df):
    df.columns = ["_".join(c) for c in df.columns]
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    summarize(args.paths, args.out)
