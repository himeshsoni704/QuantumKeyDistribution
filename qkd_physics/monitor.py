"""Independent session calibration for unbounded disturbance statistics."""

import argparse, math, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import betabinom
from qkd_transfer.data import load_runs
from qkd_transfer.evaluation import binomial_ci
from .forecast import fit
from .evidence import column, statistics


def cutoff(values, alpha):
    x = np.asarray(values)
    if not 0 < alpha < 1 or not np.isfinite(x).all():
        raise ValueError("Invalid calibration")
    rank = math.ceil((len(x) + 1) * (1 - alpha))
    return None if rank > len(x) else float(np.sort(x)[rank - 1])


def evaluate(d, scores, valid):
    rows = []
    cal = d.splits["cal_B"]
    cal = cal[(d.labels[cal] == 0) & valid[cal]]
    test = d.splits["test"]
    ids = test[valid[test]]
    y = d.binary[ids]
    for name, s in scores.items():
        if not np.isfinite(s).all():
            raise ValueError(name)
        for alpha in (0.01, 0.05):
            t = cutoff(s[cal], alpha)
            row = dict(
                protocol=d.protocol,
                model=name,
                alpha=alpha,
                threshold=t,
                calibration=len(cal),
                insufficient=t is None,
                test=len(test),
                abstentions=len(test) - len(ids),
            )
            if len(set(y)) == 2:
                row.update(
                    auroc=roc_auc_score(y, s[ids]),
                    average_precision=average_precision_score(y, s[ids]),
                    standardized_partial_auc=roc_auc_score(y, s[ids], max_fpr=alpha),
                )
            if t is not None:
                for label in np.unique(d.labels[test]):
                    selected = ids[d.labels[ids] == label]
                    key = "far" if label == 0 else f"recall_{label}"
                    count = len(selected)
                    row[key + "_n"] = count
                    if count:
                        alerts = int((s[selected] > t).sum())
                        row[key] = alerts / count
                        row[key + "_low"], row[key + "_high"] = binomial_ci(
                            alerts, count
                        )
                if y.any():
                    row["recall"] = float((s[ids[y == 1]] > t).mean())
            rows.append(row)
    return rows


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))
    rows = []
    for protocol in ("bb84", "bkm07", "e91"):
        d = load_runs(a.data_root, protocol)
        (out / f"{protocol}.json").write_text(json.dumps(d.provenance, indent=2))
        k, n = column(d, "qber_key")
        valid = n.sum(1) > 0

        def honest(split):
            ids = d.splits[split]
            return ids[(d.labels[ids] == 0) & valid[ids]]

        tr = honest("train")
        if not len(tr):
            raise ValueError("No honest training runs")
        p = (k[tr].sum() + 0.5) / (n[tr].sum() + 1.0)
        scores = {
            "pooled": k.sum(1) / n.sum(1).clip(1),
            "window_mean": (k / n.clip(1)).sum(1) / (n > 0).sum(1).clip(1),
            **statistics(k, n, p),
        }
        for kind in ("gru", "tcn"):
            for law in ("binomial", "beta_binomial"):
                tag = kind + "_" + law
                pred, c, state = fit(
                    k, n, tr, honest("val"), kind, law, a.seed, a.epochs, a.device
                )
                torch.save(state, out / f"{protocol}_{tag}.pt")
                scores.update(
                    {tag + "_" + m: v for m, v in statistics(k, n, pred).items()}
                )
                if law == "beta_binomial":
                    pred = np.clip(pred, 1e-5, 1 - 1e-5)
                    surprise = -betabinom.logpmf(k, n, pred * c, (1 - pred) * c)
                    scores[tag + "_peak_nll"] = np.where(n > 0, surprise, 0).max(1)
        ids = d.splits["test"]
        np.savez_compressed(
            out / f"{protocol}_test.npz",
            groups=d.groups[ids].astype(str),
            labels=d.labels[ids],
            valid=valid[ids],
            **{key: v[ids] for key, v in scores.items()},
        )
        rows.extend(evaluate(d, scores, valid))
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
        print(protocol, len(scores), "scores", flush=True)
    (out / "complete.json").write_text(json.dumps(dict(rows=len(rows))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    run(parser.parse_args())
