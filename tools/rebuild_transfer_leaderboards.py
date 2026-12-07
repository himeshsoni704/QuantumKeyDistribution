#!/usr/bin/env python3
"""Rebuild ALL original transfer study leaderboards from actual saved review.

Existing review source is READ-ONLY. Output must be new and separate.
Across-seed SD is fit variability on shared simulator test sessions, not
independent physical test replication. No missing result is imputed.
"""
import argparse
import json
from pathlib import Path
import pandas as pd

KEYS = ["stage", "regime", "source", "target", "model", "schema",
        "representation", "normalization", "method", "budget"]
METRICS = ["auroc", "average_precision", "accuracy", "macro_f1",
           "attack_recall", "honest_false_alarm_rate", "brier", "ece"]

def summarize(table):
    for name in KEYS+METRICS+["seed"]:
        if name not in table:
            raise ValueError("Missing original review field: "+name)
    rows=[]
    for key,group in table.groupby(KEYS,dropna=False,sort=True):
        row=dict(zip(KEYS,key))
        row["fit_seeds"]=int(group.seed.nunique())
        row["evaluations"]=len(group)
        for metric in METRICS:
            row[metric+"_mean"]=float(group[metric].mean())
            row[metric+"_sd"]=float(group[metric].std(ddof=1)) if len(group)>1 else None
        rows.append(row)
    return pd.DataFrame(rows)

def audit(input_file,output_folder):
    source=Path(input_file).resolve()
    destination=Path(output_folder).resolve()
    if destination==source.parent or destination in source.parents or source in destination.parents:
        raise ValueError("Output must not overwrite or nest inside archived review data")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Refusing to overwrite nonempty results directory")
    raw=pd.read_csv(source)
    overview=summarize(raw)
    destination.mkdir(parents=True,exist_ok=True)
    overview.to_csv(destination/"all_study_leaderboards.csv",index=False)
    for (stage,regime),part in overview.groupby(["stage","regime"]):
        folder=destination/stage
        folder.mkdir(exist_ok=True)
        part.sort_values(["target","auroc_mean"],ascending=[True,False]).to_csv(
            folder/(regime+"_all_model_ranks.csv"),index=False)
    if "primary" in raw.stage.values:
        stage=overview[overview.stage=="primary"]
        for regime in ("within","zero_shot","lopo","joint_shared_binary","few_shot"):
            frame=stage[stage.regime==regime]
            if frame.empty: continue
            frame=frame[(frame.schema=="common")&(frame.normalization=="standard")]
            if regime=="zero_shot":
                frame.pivot_table(index="source",columns="target",values="auroc_mean",
                                  aggfunc="max").to_csv(destination/"directional_best_auroc_descriptive.csv")
            best=frame.sort_values("auroc_mean",ascending=False).groupby(
                ["source","target"],dropna=False,sort=True).head(1)
            best.to_csv(destination/("primary_"+regime+"_top_auroc.csv"),index=False)
    report=dict(input_file=str(source),n_rows=len(raw),
        stages=raw.stage.value_counts().to_dict(),
        caveat="Same simulated test sessions reused across fit seeds. Best-of-test selection is descriptive.",
        missing_metrics="Unavailable metrics are not invented.",
        output_files=sorted(str(p.relative_to(destination)) for p in destination.rglob("*.csv")))
    (destination/"audit_manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    return report

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved-review",required=True)
    parser.add_argument("--out",required=True)
    args=parser.parse_args()
    print(json.dumps(audit(args.saved_review,args.out),indent=2))
