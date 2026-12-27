"""Compare new experiment results with the archived ones.

usage: python -m experiments.compare --root RUNS [--out build/comparison.csv]

Reads the folders written by ``experiments.run``, averages over training seeds and prints
the largest difference per stage. The full table goes to the output file. Study 2 is
compared dataset by dataset.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from paper.common import ROOT, result

METRICS = ["auroc", "honest_false_alarm_rate", "attack_recall"]
KEYS = ["stage", "regime", "split", "model", "representation", "source", "target"]
# Output folder of experiments.run and name of the same stage in the archive.
STAGES = dict(
    zero_shot="primary",
    qber="individual_qber",
    source_threshold="pairwise_baselines_common",
    renormalised="pairwise_baselines_common_norm_honest",
    reset="pairwise_baseline_target_honest_common",
    architectures="architectures",
)


def protocols(value):
    """One spelling for a set of sources: 'bb84', "['bb84', 'e91']" and 'bb84+e91' occur."""
    return "+".join(p for p in ("bb84", "bkm07", "e91") if p in str(value))


def tidy(frame):
    frame = frame.assign(source=frame.source.map(protocols))
    if "representation" not in frame:
        frame["representation"] = "raw"
    frame["representation"] = frame.representation.fillna("raw")
    return frame.groupby(KEYS)[METRICS].mean()


def archived():
    runs = result("study1_runs.csv.gz")
    return tidy(runs.assign(stage=runs.stage.fillna("architectures")))


def study1(root):
    frames = []
    for folder, stage in STAGES.items():
        path = root / folder / "results.csv"
        if path.exists():
            frames.append(pd.read_csv(path).assign(stage=stage))
    for path in root.glob(
        "replication_*/replication_*/confirmation/*/seed_*/source_bkm07/zero_shot_e91/metrics.json"
    ):
        record = json.loads(path.read_text())
        stage = path.relative_to(root).parts[1]
        values = {k: record[k] for k in ("regime", "split", "model", "representation", "target")}
        values.update({k: record["metrics"][k] for k in METRICS}, source="bkm07", stage=stage)
        frames.append(pd.DataFrame([values]))
    return tidy(pd.concat(frames, ignore_index=True)) if frames else None


def study2(root):
    old = result("study2_runs.csv.gz").rename(columns=dict(far=METRICS[1]))
    families = [f"recall_{i}" for i in range(1, 6)]
    keys = ["seed", "source", "protocol", "model", "alpha"]
    frames = []
    for path in root.glob("study2_[0-9]*/scores.csv"):
        frames.append(pd.read_csv(path).assign(seed=int(path.parent.name.split("_")[1])))
    if not frames:
        return None
    new = pd.concat(frames).rename(columns=dict(far=METRICS[1]))
    columns = ["auroc", "honest_false_alarm_rate", *families]
    return new.set_index(keys)[columns].join(old.set_index(keys)[columns], rsuffix="_archived", how="inner")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "comparison.csv")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    found = False
    new = study1(args.root)
    if new is not None:
        found = True
        both = new.join(archived(), rsuffix="_archived", how="inner")
        for m in METRICS:
            both[m + "_difference"] = both[m] - both[m + "_archived"]
        both.to_csv(args.out)
        largest = both[[m + "_difference" for m in METRICS]].abs().groupby("stage").max()
        largest.insert(0, "results", both.groupby("stage").size())
        print("Study 1, largest absolute difference\n" + largest.round(4).to_string())
    new = study2(args.root)
    if new is not None:
        found = True
        new.to_csv(args.out.with_name(args.out.stem + "_study2.csv"))
        columns = [c for c in new if not c.endswith("_archived")]
        gap = pd.DataFrame({c: (new[c] - new[c + "_archived"]).abs() for c in columns})
        print(
            "\nStudy 2, largest absolute difference\n"
            + gap.groupby(["seed", "model"]).max().round(5).to_string()
        )
    if not found:
        raise SystemExit(f"no results in {args.root}")


if __name__ == "__main__":
    main()
