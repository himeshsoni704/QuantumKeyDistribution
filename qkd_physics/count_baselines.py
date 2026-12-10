"""New explicitly versioned count baselines; historical thresholding is untouched."""

import argparse
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from qkd_transfer.data import load_runs
from qkd_transfer.evaluation import honest_threshold, metrics, bootstrap, save_json


def values(d):
    j = d.names.index("qber_key")
    num = d.num[:, :, j]
    den = d.den[:, :, j]
    rate = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    pooled = np.divide(
        num.sum(1), den.sum(1), out=np.zeros(len(num)), where=den.sum(1) > 0
    )
    mean = rate.sum(1) / (den > 0).sum(1).clip(1)
    return (
        pooled,
        mean,
        np.column_stack([pooled, np.log1p(den.sum(1)), (den > 0).mean(1)]),
    )


def run(root, out, bootstrap_count=1000):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose new baseline output")
    bundles = {p: load_runs(root, p) for p in ("bb84", "bkm07", "e91")}
    out.mkdir(parents=True, exist_ok=True)
    for source, d in bundles.items():
        a, b, x = values(d)
        tr = d.splits["train"]
        fitted = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=0),
        ).fit(x[tr], d.binary[tr])
        ca = d.splits["cal_B"]
        ca = ca[d.binary[ca] == 0]
        for kind in ("pooled_error_v1", "mean_window_error_v1", "key_and_count_v1"):
            cs = (
                a[ca]
                if kind == "pooled_error_v1"
                else (
                    b[ca]
                    if kind == "mean_window_error_v1"
                    else fitted.predict_proba(x[ca])[:, 1]
                )
            )
            for target, t in bundles.items():
                ta, tb, tx = values(t)
                ids = t.splits["test"]
                score = (
                    ta[ids]
                    if kind == "pooled_error_v1"
                    else (
                        tb[ids]
                        if kind == "mean_window_error_v1"
                        else fitted.predict_proba(tx[ids])[:, 1]
                    )
                )
                for alpha in (0.01, 0.05):
                    cal = honest_threshold(cs, alpha)
                    result = dict(
                        model=kind,
                        source=source,
                        target=target,
                        alpha=alpha,
                        task="within" if source == target else "strict_zero_shot",
                        calibration=cal,
                        metrics=metrics(t.binary[ids], score, cal["threshold"]),
                        uncertainty=bootstrap(
                            t.binary[ids],
                            score,
                            t.groups[ids],
                            cal["threshold"],
                            bootstrap_count,
                            0,
                        ),
                        note="New calibration contract. Not a replacement for historical pooled-detector results.",
                    )
                    save_json(out / f"{source}_{target}_{kind}_{alpha}.json", result)
                np.savez_compressed(
                    out / f"{source}_{target}_{kind}.npz",
                    score=score,
                    labels=t.binary[ids],
                    groups=t.groups[ids],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    a = p.parse_args()
    run(a.data_root, a.out, a.bootstrap)
