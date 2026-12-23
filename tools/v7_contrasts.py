"""Secondary paired analysis. All contrasts average fits within acquisitions first."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from qkd_physics.v7.report import tost, holm

M = ["auroc", "macro_f1", "recall", "far"]
BASE = ["acquisition", "seed", "target", "schema", "model", "alpha"]


def difference(left, right, keys, name):
    a = left.merge(
        right[keys + M],
        on=keys,
        how="left",
        suffixes=("", "_other"),
        validate="many_to_one",
    )
    if a[[k + "_other" for k in M]].isna().any().any():
        raise ValueError("Incomplete pairing " + name)
    for k in M:
        a[k] = a[k] - a[k + "_other"]
    a["contrast"] = name
    a["fraction"] = 0.0
    return a[["source", *BASE, "fraction", "contrast", *M]]


def run(out):
    cfg = json.loads((out / "manifest.json").read_text())["config"]
    state = json.loads((out / "status.json").read_text())
    if state["stage"] != "complete":
        raise ValueError("Incomplete run")
    frames = []
    for f in sorted(out.glob("acq_*/disclose_*/fit_*/*/metrics.csv")):
        frame = pd.read_csv(f)
        part = frame[
            (frame.status == "ok")
            & (frame.disclosure == cfg["primary_disclosure"])
            & frame.regime.isin(["within", "joint", "zero", "lopo"])
        ]
        if part.empty:
            continue
        keys = ["regime", "source", "calibration", *BASE]
        m = part.groupby(keys).n_cal.transform("max")
        frames.append(part.loc[part.n_cal == m, keys + M])
    data = pd.concat(frames, ignore_index=True)
    cross = data[data.regime.isin(["zero", "lopo"])]
    within = data[data.regime == "within"]
    joint = data[data.regime == "joint"]
    ref = cross[cross.calibration == "target_reference"]
    frozen = cross[cross.calibration == "source_frozen"]
    # A two-source pool may resolve a level no individual target can resolve.
    frozen = frozen[frozen.alpha.isin(ref.alpha)]
    changes = [
        difference(ref, frozen, BASE + ["source"], "reference_minus_frozen"),
        difference(joint, within, BASE, "joint_minus_within"),
        difference(frozen, within, BASE, "frozen_minus_target_specialist"),
        difference(ref, within, BASE, "reference_minus_target_specialist"),
    ]
    source_baseline = within.drop(columns="target")
    changes.append(
        difference(
            frozen[frozen.regime == "zero"],
            source_baseline,
            ["source" if k == "target" else k for k in BASE],
            "frozen_minus_source_within",
        )
    )
    deltas = pd.concat(changes, ignore_index=True)
    paired = out / "paired_deltas.csv"
    if paired.exists():
        deltas = pd.concat(
            [deltas, pd.read_csv(paired).assign(schema="common")], ignore_index=True
        )
    keys = ["contrast", "model", "schema", "source", "target", "fraction", "alpha"]
    values = deltas.groupby(keys + ["acquisition"])[M].mean().reset_index()
    values.to_csv(out / "contrasts_by_acquisition.csv", index=False)
    rows = []
    for index, g in values.groupby(keys):
        x = g[M].to_numpy()
        row = dict(zip(keys, index), n_acquisitions=len(x))
        row.update(dict(zip(M, x.mean(0))))
        if len(x) >= 5:
            rng = np.random.default_rng(701)
            boot = x[rng.integers(0, len(x), size=(2000, len(x)))].mean(1)
            for suffix, q in [("lo", 0.025), ("hi", 0.975)]:
                row.update(
                    {
                        k + "_" + suffix: v
                        for k, v in zip(M, np.quantile(boot, q, axis=0))
                    }
                )
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "clustered_contrasts.csv", index=False)
    # One AUROC per acquisition. Average protocols, never treat them as independent replications.
    joint = values[values.contrast == "joint_minus_within"]
    rows = []
    for (model, schema), g in joint.groupby(["model", "schema"]):
        x = g.groupby("acquisition").auroc.mean()
        rows.append(
            dict(model=model, schema=schema, **tost(x, cfg["equivalence_margin"]))
        )
    frame = pd.DataFrame(rows)
    if "p" in frame:
        frame["holm_p"] = holm(frame.p.fillna(1))
    frame.to_csv(out / "joint_equivalence.csv", index=False)
    print(
        "Contrasts:",
        len(rows),
        "joint equivalence rows,",
        len(values),
        "acquisition-level differences",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
