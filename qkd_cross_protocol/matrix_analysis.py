"""Build per-attack, per-protocol and FAR-filtered paper tables from saved predictions.

No training, no threshold tuning on test labels, no claims of independent five
test populations: repeated fit seeds share test groups.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root",required=True)
    args=parser.parse_args(argv)
    root=Path(args.out_root).resolve()
    stages=root/"stages"
    if not stages.exists():raise FileNotFoundError(stages)
    summary=[]
    attack=[]
    processed=0
    missing_original=0
    for stage in sorted(stages.iterdir()):
        if not stage.is_dir():continue
        for file in stage.rglob("metrics.json"):
            pred=file.with_name("predictions.npz")
            if not pred.exists():continue
            record=json.loads(file.read_text())
            with np.load(pred,allow_pickle=False) as data:
                actual=np.asarray(data["labels"])
                original=np.asarray(data["original_labels"]) if "original_labels" in data else None
                score=np.asarray(data["score"])
                threshold=float(data["threshold"])
            prediction=score>threshold
            row=dict(stage=stage.name,regime=record["regime"],target=record["target"],
                     source=str(record["source"]),model=record["model"],
                     schema=record.get("schema"),method=record.get("method"),
                     seed=record["seed"],split=record.get("split","test"),
                     budget=record.get("budget",record.get("budget_per_original_class")),
                     auroc=record["metrics"].get("auroc"),
                     attack_recall=record["metrics"].get("attack_recall"),
                     honest_false_alarm_rate=record["metrics"].get("honest_false_alarm_rate"),
                     macro_f1=record["metrics"].get("macro_f1"))
            summary.append(row)
            processed+=1
            if original is None:
                missing_original+=1
                continue
            for label in np.unique(original):
                chosen=original==label
                attack.append(dict(**{k:v for k,v in row.items()
                                      if k not in ("auroc","macro_f1","attack_recall",
                                                 "honest_false_alarm_rate")},
                                   original_label=int(label),n=int(chosen.sum()),
                                   alarms=int(prediction[chosen].sum()),
                                   alarm_fraction=float(prediction[chosen].mean())))
    if not summary:raise ValueError("No evaluation metrics/prediction pairs found")
    frame=pd.DataFrame(summary)
    frame.to_csv(root/"paper_evaluations.csv",index=False)
    frame[frame.split=="test"].groupby(
        ["stage","regime","source","target","model","schema","method","budget"],
        dropna=False
    )[["auroc","attack_recall","honest_false_alarm_rate","macro_f1"]].agg(
        ["mean","std","count"]
    ).to_csv(root/"paper_mean_sd.csv")
    selected=frame[(frame.split=="test") &
                   (frame.honest_false_alarm_rate.notna()) &
                   (frame.honest_false_alarm_rate<=0.05)]
    selected.sort_values(["attack_recall","auroc"],ascending=False).to_csv(
        root/"paper_observed_FAR_le_5percent.csv",index=False)
    if attack:
        pd.DataFrame(attack).to_csv(root/"paper_per_attack.csv",index=False)
    print(json.dumps(dict(evaluations=processed,original_label_unavailable=missing_original,
          note="Observed FAR <=5% is descriptive; test has few honest groups. Not an independent guarantee."),indent=2))
if __name__=="__main__":
    main()
