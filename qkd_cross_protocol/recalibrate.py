"""Target-honest-only recalibration of pre-existing baseline transfer fits.

Target attacks and test labels are NEVER used to pick the alarm threshold.
This does not retrain the model or fit a new normalizer.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from qkd_transfer.data import load_runs, sha256
from qkd_transfer.evaluation import (bootstrap, honest_threshold, metrics,
                                     save_json, temperature_score)
from qkd_transfer.features import features

PROTOCOLS=("bb84","bkm07","e91")

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",required=True)
    parser.add_argument("--baselines-root",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--bootstrap",type=int,default=1000)
    parser.add_argument("--alpha",type=float,default=.05)
    a=parser.parse_args(argv)
    if not 0<a.alpha<1:raise ValueError("Invalid target false alarm level")
    import torch
    torch.set_num_threads(a.threads)
    data=Path(a.data_root).resolve()
    baseline=Path(a.baselines_root).resolve()
    out=Path(a.out).resolve()
    if out==data or out in data.parents or data in out.parents:
        raise ValueError("Output must be outside original dataset")
    study=baseline/"study.json"
    if not study.exists():raise FileNotFoundError(f"Baseline not completed: {study}")
    provenance={p:load_runs(data,p) for p in PROTOCOLS}
    audit=json.loads(study.read_text())
    for p,d in provenance.items():
        if audit["datasets"][p]["arrays_sha256"] != d.provenance["arrays_sha256"]:
            raise ValueError("Baseline and recalibration arrays differ for "+p)
    identity=dict(data_root=str(data), baseline_study_sha256=sha256(study),
                  alpha=a.alpha, bootstrap=a.bootstrap,
                  protocols={p:d.provenance["arrays_sha256"] for p,d in provenance.items()})
    manifest=out/"manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("Recalibration manifest mismatch")
    else:
        save_json(manifest,identity)
    checkpoints=sorted(baseline.glob("*/*/*/*/seed_*/source_*/checkpoint.joblib"))
    if not checkpoints:raise FileNotFoundError("No baseline source checkpoint files found")
    records=[]
    for file in checkpoints:
        source=file.parent.name.removeprefix("source_")
        if source not in PROTOCOLS:continue
        source_fit=joblib.load(file)
        normalizer=source_fit["normalizer"]
        model=source_fit["model"]
        schema=source_fit["schema"]
        temp=float(source_fit["calibration"]["temperature"])
        seed=int(source_fit["seed"])
        for target in PROTOCOLS:
            if target==source:continue
            target_bundle=provenance[target]
            allx,allm,names=features(target_bundle,schema)
            if names!=normalizer.names:raise ValueError("Non-matching source and target names")
            honest_ids=target_bundle.splits["cal_B"]
            honest_ids=honest_ids[target_bundle.binary[honest_ids]==0]
            if not len(honest_ids):raise ValueError("No target honest calibration groups")
            if set(target_bundle.groups[honest_ids]) & set(target_bundle.groups[target_bundle.splits["test"]]):
                raise ValueError("Threshold calibration overlaps target test")
            from types import SimpleNamespace
            context=SimpleNamespace(device=a.device,batch_size=32)
            honest_scores=model.score(normalizer.transform(allx[honest_ids],allm[honest_ids]),
                                      allm[honest_ids],context)
            honest_scores=temperature_score(honest_scores,temp)
            locked=honest_threshold(honest_scores,a.alpha)
            for split in ("test","stress"):
                if split not in target_bundle.splits:continue
                ids=target_bundle.splits[split]
                if not len(ids):continue
                if set(target_bundle.groups[ids]) & set(target_bundle.groups[honest_ids]):
                    raise ValueError("Calibration and evaluation groups overlap")
                directory=out/file.parent.relative_to(baseline)/f"target_honest_{target}_{split}"
                expected=directory/"metrics.json"
                if expected.exists():
                    result=json.loads(expected.read_text())
                    records.append(result)
                    continue
                score=model.score(normalizer.transform(allx[ids],allm[ids]),allm[ids],context)
                score=temperature_score(score,temp)
                y=target_bundle.binary[ids];groups=target_bundle.groups[ids]
                result=dict(regime="honest_reference", source=[source],target=target,
                            schema=schema,model=source_fit["kind"],
                            representation=source_fit["representation"],
                            normalization=source_fit["normalization"],seed=seed,
                            method="source_frozen_target_honest_threshold",
                            budget_per_original_class=None,split=split,
                            threshold=float(locked["threshold"]),
                            honest_calibration_count=int(len(honest_ids)),
                            temperature_from_source=True,
                            target_attack_labels_used_for_calibration=False,
                            metrics=metrics(y,score,locked["threshold"]),
                            bootstrap=bootstrap(y,score,groups,locked["threshold"],a.bootstrap,seed))
                directory.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(directory/"predictions.npz",labels=y,groups=groups,
                                    original_labels=target_bundle.labels[ids],
                                    score=score,threshold=float(locked["threshold"]))
                save_json(expected,result)
                records.append(result)
        print("Recalibrated", file.parent.relative_to(baseline),flush=True)
    rows=[]
    for r in records:
        rows.append({k:v for k,v in r.items() if k not in ("metrics","bootstrap")}
                    |{k:v for k,v in r["metrics"].items() if isinstance(v,(int,float))})
    pd.DataFrame(rows).to_csv(out/"results.csv",index=False)
    save_json(out/"completion.json",{"completed":True,"evaluations":len(rows),
                                      "source_checkpoints":len(checkpoints)})
    print(f"Complete: {len(rows)} evaluations, target-honest calibration only",flush=True)

if __name__=="__main__":
    main()
