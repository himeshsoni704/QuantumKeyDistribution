"""Frozen BKM07 comparison on saved session counts. No data generation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from qkd_transfer.data import load_runs
from qkd_transfer.evaluation import honest_threshold, save_json
from qkd_transfer.physics_monitor import counts
from run_observation_collisions import features, CHANNELS


def read(root):
    folder = root / "data/bkm07"
    d = load_runs(root, "bkm07")
    cfg = d.provenance["config"]
    names = cfg["classes"]["bkm07"]
    rows = pd.read_csv(folder/"runs.csv")
    meta = pd.DataFrame(json.loads((folder/"eval_meta.json").read_text()))
    if meta.run_id.duplicated().any() or rows.seed.isna().any() or rows.seed.duplicated().any():
        raise ValueError(f"Ambiguous session provenance in {folder}")
    meta = meta.set_index("run_id").loc[rows.run_id].reset_index()
    if names[1:] != ["symmetric_attack", "asymmetric_attack"] or cfg.get("holdout_attack"):
        raise ValueError(f"Incompatible label ordering in {folder}")
    expected = np.array(["honest", *names[1:]])[d.labels]
    if np.any(d.labels < 0) or not np.array_equal(expected, meta.attack_family):
        raise ValueError("Session metadata disagrees with labels")
    return d, rows.seed.to_numpy(), meta


def inputs(d):
    _, _, arms = features(d)
    base = arms["key_support"]
    cols = [CHANNELS["bkm07"].index(c) for c in ("qber_zc", "qber_xc")]
    vals = arms["key_support_values"][:, base.shape[1]:]
    pairs = [tuple(v.sum(1) for v in counts(d, c)) for c in ("qber_zc", "qber_xc")]
    k, n = [sum(a[i] for a in pairs) for i in (0, 1)]
    if np.any(n == 0):
        raise ValueError("Pooled CTRL rate has zero support; report a coverage analysis")
    return {"baseline": base, "two_ctrl": np.column_stack((base, vals[:, cols])),
            "pooled_ctrl_rate": k/n}, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--primary", type=Path, help="One previously unexamined dataset designated before scoring")
    p.add_argument("--diagnostic", nargs="*", type=Path, default=[])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    src, seeds, _ = read(args.source)
    train = src.splits["train"]
    train = train[np.isin(src.labels[train], [0, 2])]
    cal = src.splits["cal_B"]
    cal = cal[src.labels[cal] == 0]
    fitted, thresholds, params = {}, {}, {}
    for arm, x in inputs(src)[0].items():
        if x.ndim == 2:
            model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
            model.fit(x[train], src.labels[train] != 0)
            fitted[arm] = model
            scaler, lr = model.steps[0][1], model.steps[1][1]
            params[arm] = dict(mean=scaler.mean_, scale=scaler.scale_, coef=lr.coef_, intercept=lr.intercept_)
            x = model.decision_function(x)
        r = honest_threshold(x[cal], .05, upper_bound=np.inf)
        if r["insufficient_resolution"]:
            raise ValueError("Insufficient honest calibration")
        thresholds[arm] = r["threshold"]
    save_json(args.out/"locked_design.json", dict(source=str(args.source), primary=str(args.primary),
        source_provenance=src.provenance, train_labels=[0,2], primary_label=1, primary_split="test",
        criterion="primary nominal: positive net hits and one-sided paired exact p<=.05 and one-sided 95% CTRL FAR upper bound<=.05",
        thresholds=thresholds, parameters=params))
    roots = [("historical", args.source)]
    if args.primary:
        roots.append(("primary",args.primary))
    roots.extend(("diagnostic",r) for r in args.diagnostic)
    tables, tests, provenance = [], [], []
    for role, root in roots:
        d, other_seeds, meta = read(root)
        cfg = d.provenance["config"]
        shared = np.intersect1d(seeds, other_seeds).size
        if role=="primary":
            for field in ("source_sha256","key_events","windows","hardware_effects"):
                if cfg.get(field) is None or cfg[field]!=src.provenance["config"].get(field):
                    raise ValueError(f"Primary differs in {field}; use as diagnostic")
            if shared or cfg.get("data_seed") in (None,src.provenance["config"].get("data_seed")):
                raise ValueError("Primary requires distinct dataset and session seeds")
        provenance.append(dict(role=role, root=str(root), shared_source_seeds=int(shared), **d.provenance))
        arms, pairs = inputs(d)
        for split in ("test","stress"):
            ids = np.asarray(d.splits.get(split, []),dtype=int)
            ids = ids[np.isin(d.labels[ids],[0,1])]
            if not len(ids):
                continue
            frame = pd.DataFrame(dict(root=str(root),role=role,split=split,session=d.groups[ids],
                seed=other_seeds[ids], family=meta.attack_family.iloc[ids].to_numpy(),
                stress_suite=cfg.get("stress_suite"),strength=meta.attack_strength.iloc[ids].to_numpy()))
            settings = pd.json_normalize(meta.simulator_noise_settings.iloc[ids]).reset_index(drop=True)
            frame = pd.concat([frame,settings],axis=1)
            for col,(k,n) in zip(("z","x"),pairs):
                frame[col+"_errors"], frame[col+"_support"] = k[ids], n[ids]
            for arm,x in arms.items():
                score = fitted[arm].decision_function(x[ids]) if arm in fitted else x[ids]
                frame[arm+"_score"] = score
                frame[arm] = score > thresholds[arm]
            tables.append(frame)
            h = frame.family.eq("honest")
            a = ~h
            if not h.any() or not a.any():
                raise ValueError("Missing evaluation class")
            gain = int((a & frame.two_ctrl & ~frame.baseline).sum())
            loss = int((a & ~frame.two_ctrl & frame.baseline).sum())
            fp = int(frame.two_ctrl[h].sum())
            upper = 1. if fp==h.sum() else beta.ppf(.95,fp+1,h.sum()-fp)
            pv = binomtest(gain,gain+loss,.5,alternative="greater").pvalue if gain+loss else 1.
            row = dict(root=str(root),role=role,split=split,honest=int(h.sum()),attacks=int(a.sum()),
                gained=gain,lost=loss,paired_p=pv,ctrl_far_upper95=upper)
            for arm in arms:
                row[arm+"_fp"],row[arm+"_hits"]=int(frame.loc[h,arm].sum()),int(frame.loc[a,arm].sum())
            row["primary_verdict"] = ("pass" if gain>loss and pv<=.05 and upper<=.05 else "unconfirmed") if (role,split)==("primary","test") else "descriptive"
            tests.append(row)
    scores = pd.concat(tables,ignore_index=True)
    scores.to_csv(args.out/"sessions.csv.gz",index=False)
    stats = pd.DataFrame(tests)
    stats.to_csv(args.out/"results.csv",index=False)
    save_json(args.out/"datasets.json",provenance)
    scores["drift_band"] = pd.cut(scores.drift_amp,[-np.inf,0,.3,.6,np.inf])
    scores["strength_band"] = pd.cut(scores.strength,[-np.inf,0,.05,.2,1])
    cols = ["baseline","two_ctrl","pooled_ctrl_rate"]
    groups = ["root","split","family","drift_band","strength_band"]
    scores.groupby(groups,observed=True)[cols].agg(["size","sum","mean"]).to_csv(args.out/"condition_rates.csv")
    scores["distance_band_km"] = pd.cut(scores.distance_km,[-np.inf,5,10,15,np.inf])
    for name in ("z","x"):
        scores[name+"_rate"] = scores[name+"_errors"].div(scores[name+"_support"].replace(0,np.nan))
    scores.groupby(["root","split","family","distance_band_km"],observed=True)[cols].agg(
        ["size","sum","mean"]).to_csv(args.out/"distance_rates.csv")
    scores.groupby(groups,observed=True)[["z_rate","x_rate","drift_amp","distance_km"]].agg(
        ["count","mean","median"]).to_csv(args.out/"basis_signatures.csv")
    print(stats.drop(columns="root").to_string(index=False))

if __name__=="__main__":
    main()
