"""Held-out diagnostics, never used for model selection or preprocessing."""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from qkd_transfer.data import load_runs, sha256
from qkd_transfer.evaluation import save_json, bootstrap, metrics
from .features import representation
from .benchmark import PROTOCOLS


def explain(data_root, job_dir, out, repeats=10, shap=False):
    d = Path(job_dir)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (
        sha256(d / "fit.joblib")
        != json.loads((d / "fit.sha256.json").read_text())["sha256"]
    ):
        raise ValueError("Checkpoint checksum mismatch")
    fit, norm, cal = joblib.load(d / "fit.joblib")
    if fit.config.get("drop_features"):
        raise ValueError("Use an unablated checkpoint for this attribution command")
    meta = json.loads((d / "training.json").read_text())
    j = meta["job"]
    rng = np.random.default_rng(j["seed"])
    rows = []
    for p in PROTOCOLS:
        data = load_runs(data_root, p)
        x, m, names = representation(data, j["schema"])
        ids = data.splits["test"]
        x, m = norm.transform(x[ids], m[ids]), m[ids]
        y = data.binary[ids]
        protocol = np.full(len(y), PROTOCOLS.index(p))
        base = fit.score(x, m, protocol)
        reference = roc_auc_score(y, base)
        # Permute complete feature trajectories AND support masks across sessions.
        for f, name in enumerate(names):
            changes = []
            for _ in range(repeats):
                perm = rng.permutation(len(y))
                a = x.copy()
                b = m.copy()
                a[:, :, f] = x[perm, :, f]
                b[:, :, f] = m[perm, :, f]
                changes.append(reference - roc_auc_score(y, fit.score(a, b, protocol)))
            rows.append(
                dict(
                    protocol=p,
                    feature=name,
                    auc_drop_mean=np.mean(changes),
                    auc_drop_sd=np.std(changes, ddof=1) if repeats > 1 else 0,
                )
            )
        if shap:
            if fit.kind not in ("rf", "decision_tree", "xgboost"):
                raise ValueError(
                    "TreeSHAP supported for rf, decision_tree, xgboost only"
                )
            import shap as shap_package

            values = shap_package.TreeExplainer(fit.estimator)(fit.design(x, m)[:128])
            np.savez_compressed(
                out / f"shap_{p}.npz",
                values=values.values,
                base_values=values.base_values,
            )
    pd.DataFrame(rows).to_csv(out / "permutation.csv", index=False)
    save_json(
        out / "manifest.json",
        dict(
            checkpoint_sha256=sha256(d / "fit.joblib"),
            repeats=repeats,
            note="Posthoc whole-session permutation. Correlated features can share importance. No causal claim. No test-driven tuning permitted.",
        ),
    )


def paired(out, count=1000, resample=bootstrap):
    root = Path(out)
    plan = json.loads((root / "plan.json").read_text())["jobs"]
    rows = []
    for j in plan:
        if j["regime"] != "few_transfer":
            continue
        target = j["targets"][0]
        scratch = next(
            k
            for k in plan
            if k["regime"] == "few_scratch"
            and k["targets"] == j["targets"]
            and all(k[v] == j[v] for v in ("schema", "model", "seed", "fraction"))
        )
        da = root / "jobs" / j["id"]
        db = root / "jobs" / scratch["id"]
        if not (da / "complete.json").exists() or not (db / "complete.json").exists():
            continue
        with np.load(
            da / f"predictions_{target}.npz", allow_pickle=False
        ) as a, np.load(db / f"predictions_{target}.npz", allow_pickle=False) as b:
            if not np.array_equal(a["groups"], b["groups"]) or not np.array_equal(
                a["labels"], b["labels"]
            ):
                raise ValueError("Paired groups or labels differ")
            for file in da.glob(f"metrics_{target}_*.json"):
                ra = json.loads(file.read_text())
                rb = json.loads((db / file.name).read_text())
                ta, tb = ra["calibration"]["threshold"], rb["calibration"]["threshold"]
                ci = resample(
                    a["labels"],
                    a["score"],
                    a["groups"],
                    ta,
                    count,
                    j["seed"],
                    b["score"],
                    tb,
                )
                row = dict(
                    source=j["sources"][0],
                    target=target,
                    model=j["model"],
                    schema=j["schema"],
                    seed=j["seed"],
                    fraction=j["fraction"],
                    method=j["mode"],
                    alpha=ra["alpha"],
                )
                for metric in (
                    "macro_f1",
                    "attack_recall",
                    "honest_false_alarm_rate",
                    "auroc",
                ):
                    row[metric + "_gain"] = (
                        ra["metrics"][metric] - rb["metrics"][metric]
                    )
                    row[metric + "_low"], row[metric + "_high"] = ci[metric]["ci95"]
                rows.append(row)
    pd.DataFrame(rows).to_csv(root / "paired_transfer_gains.csv", index=False)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["explain", "paired"])
    p.add_argument("--data-root")
    p.add_argument("--job")
    p.add_argument("--out", required=True)
    p.add_argument("--shap", action="store_true")
    p.add_argument("--bootstrap", type=int, default=1000)
    a = p.parse_args()
    if a.command == "explain":
        explain(a.data_root, a.job, a.out, shap=a.shap)
    else:
        paired(a.out, a.bootstrap)
