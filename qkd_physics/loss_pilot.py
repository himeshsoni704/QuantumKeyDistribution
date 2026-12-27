"""Pilot for honest count prediction, classification and honest-reference transfer."""

import argparse, json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import torch
import joblib
from .forecast import fit as key_fit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from qkd_transfer.data import load_runs
from .evidence import column, deviance
from .observation_law import measurements, fit
from .monitor import evaluate
from .session_scan import scan

PROTOCOLS = ("bb84", "bkm07", "e91")


def signature(obs, p):
    # Per-window rms, avoiding a larger score solely from more available settings.
    r = deviance(obs.k, obs.n, p)
    parts = []
    for s in (slice(None, obs.error_cols), slice(obs.error_cols, None)):
        valid = obs.n[..., s] > 0
        v = valid.sum(-1) > 0
        energy = (r[..., s] ** 2).sum(-1) / valid.sum(-1).clip(1)
        mag = np.sqrt(energy)
        parts.extend(
            [
                mag.sum(1) / v.sum(1).clip(1),
                mag.max(1),
                (mag**2).sum(1) / v.sum(1).clip(1),
                v.mean(1),
            ]
        )
    return np.column_stack(parts), r


def classifier(x, y):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1, class_weight="balanced", max_iter=2000),
    ).fit(x, y)


def prepare(d, out, a):
    obs = measurements(d, a.intensities)
    k, n = column(d, "qber_key")
    valid = (
        (n.sum(1) > 0)
        & (obs.n[:, :, : obs.error_cols].sum((1, 2)) > 0)
        & (obs.n[:, :, obs.error_cols :].sum((1, 2)) > 0)
    )

    def subset(key):
        ids = d.splits[key]
        return ids[valid[ids]]

    train = subset("train")
    if (d.labels[train] < 0).any():
        raise ValueError("unknown attack in training")
    honest = train[d.labels[train] == 0].copy()
    np.random.default_rng(a.seed).shuffle(honest)
    tr, remaining = np.array_split(honest, 2)
    va = subset("val")
    va = va[d.labels[va] == 0]
    head = np.r_[remaining, train[d.labels[train] > 0]]
    if not min(len(tr), len(remaining), len(va)):
        raise ValueError("insufficient honest training or validation")
    prefix = d.protocol
    base = (obs.k[tr].sum((0, 1)) + 0.5) / (obs.n[tr].sum((0, 1)) + 1)
    scores = {"qber": k.sum(1) / n.sum(1).clip(1)}
    metadata = dict(
        data=d.provenance,
        names=obs.names,
        public=obs.intensities,
        reference=tr.tolist(),
        validation=va.tolist(),
        head=head.tolist(),
        base=base.tolist(),
    )
    # Single-observable recurrent baseline, using exactly the same reference set.
    phat, _, key_state = key_fit(
        k, n, tr, va, "gru", "binomial", a.seed, a.epochs, a.device
    )
    torch.save(key_state, out / f"{prefix}_key.pt")
    scores["key_peak"] = abs(deviance(k, n, phat)).max(1)
    models = {}
    features = {}
    family = []
    te = subset("test")
    for tag in ("static", "free", "physics"):
        p = base
        if tag != "static":
            p, state, metadata[tag] = fit(
                obs, tr, va, tag == "physics", a.epochs, a.device, a.seed
            )
            torch.save(state, out / f"{prefix}_{tag}.pt")
        x, r = signature(obs, p)
        # Identical predeclared aggregation for both likelihoods. Use only first
        # two moments and maxima as cross-protocol inputs, excluding masks.
        features[tag] = x[:, [0, 1, 2, 4, 5, 6]]
        scores[tag + "_anomaly"] = x[:, 1] + x[:, 5]
        scores[tag + "_peak_errors"] = x[:, 1]
        scores[tag + "_peak_delivery"] = x[:, 5]
        for suffix, cols in [
            ("", slice(None)),
            ("_errors", slice(0, 3)),
            ("_delivery", slice(3, 6)),
        ]:
            key = tag + suffix
            features[key] = features[tag][:, cols]
            models[key] = classifier(features[key][head], d.binary[head])
        # Separate closed-set diagnosis, restricted to known attacked sessions.
        private = np.column_stack([r.mean(1), r.min(1), r.max(1), np.abs(r).mean(1)])
        scores[tag + "_private"] = classifier(
            private[head], d.binary[head]
        ).predict_proba(private)[:, 1]
        if tag == "physics":
            # Test whether retaining signed per-setting deviations adds information.
            scores["physics_plus_qber"] = classifier(
                np.column_stack([private, scores["qber"]])[head], d.binary[head]
            ).predict_proba(np.column_stack([private, scores["qber"]]))[:, 1]
        train_att = head[d.labels[head] > 0]
        test_att = te[d.labels[te] > 0]
        labels = np.unique(d.labels[train_att])
        test_att = test_att[np.isin(d.labels[test_att], labels)]
        if len(labels) > 1 and len(test_att):
            for mode, z in [("qber", scores["qber"][:, None]), ("local", private)]:
                if mode == "qber" and tag != "static":
                    continue
                pred = classifier(z[train_att], d.labels[train_att]).predict(
                    z[test_att]
                )
                family.append(
                    dict(
                        protocol=prefix,
                        model=tag if mode == "local" else mode,
                        labels=labels.tolist(),
                        test=len(pred),
                        matrix=confusion_matrix(
                            d.labels[test_att], pred, labels=labels
                        ).tolist(),
                        macro_f1=f1_score(
                            d.labels[test_att],
                            pred,
                            labels=labels,
                            average="macro",
                            zero_division=0,
                        ),
                    )
                )
    if a.scan:
        j = obs.error_cols
        error = scan(obs.k[..., :j], obs.n[..., :j])
        delivery = scan(obs.k[..., j:], obs.n[..., j:])
        scores["scan_max"] = np.maximum(error, delivery)
        scores["scan_key"] = scan(k[..., None], n[..., None])
        for name in ("static", "free", "physics"):
            key = name + "_scan"
            features[key] = np.column_stack([features[name], error, delivery])
            models[key] = classifier(features[key][head], d.binary[head])
    joblib.dump(models, out / f"{prefix}_heads.joblib")
    (out / f"{prefix}.json").write_text(json.dumps(metadata, indent=2))
    return dict(
        data=d,
        valid=valid,
        models=models,
        features=features,
        scores=scores,
        family=family,
    )


def paired(d, ids, scores, frame, source):
    rows = []
    for alpha, g in frame.dropna(subset=["threshold"]).groupby("alpha"):
        limits = dict(zip(g.model, g.threshold))
        for new, old in [
            ("physics", "free"),
            ("physics", "static"),
            ("physics", "qber"),
            ("physics_anomaly", "free_anomaly"),
            ("physics_private", "free_private"),
            ("physics_plus_qber", "qber"),
            ("physics_private", "physics"),
            ("physics_scan", "physics"),
            ("physics_scan", "free_scan"),
            ("physics_scan", "static_scan"),
            ("physics_scan", "qber"),
        ]:
            if new not in limits or old not in limits:
                continue
            diff = (scores[new][ids] > limits[new]).astype(int) - (
                scores[old][ids] > limits[old]
            )
            for label, mask in [
                ("recall", d.binary[ids] == 1),
                ("far", d.binary[ids] == 0),
            ]:
                v = diff[mask]
                if not len(v):
                    continue
                draws = np.random.default_rng(645).multinomial(
                    len(v), np.bincount(v + 1, minlength=3) / len(v), 1000
                )
                low, high = np.quantile(
                    (draws[:, 2] - draws[:, 0]) / len(v), [0.025, 0.975]
                )
                rows.append(
                    dict(
                        source=source,
                        target=d.protocol,
                        alpha=alpha,
                        metric=label,
                        model=new,
                        baseline=old,
                        delta=v.mean(),
                        low=low,
                        high=high,
                        n=len(v),
                    )
                )
    return rows


def run(a):
    if not 1 <= a.epochs <= 100:
        raise ValueError("epochs 1..100")
    torch.set_num_threads(1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))
    prepared = {}
    for p in PROTOCOLS:
        prepared[p] = prepare(load_runs(a.data_root, p), out, a)
        print("fit", p, flush=True)
    tables = []
    comparisons = []
    for source, target in product(PROTOCOLS, repeat=2):
        t = prepared[target]
        d = t["data"]
        scores = {
            key: m.predict_proba(t["features"][key])[:, 1]
            for key, m in prepared[source]["models"].items()
        }
        if scores.keys() & t["scores"].keys():
            raise ValueError("Score name collision")
        scores.update(
            t["scores"] if source == target else {"qber": t["scores"]["qber"]}
        )
        df = pd.DataFrame(evaluate(d, scores, t["valid"]))
        df["source"] = source
        df["regime"] = "within" if source == target else "target_honest_reference"
        tables.append(df)
        ids = d.splits["test"]
        ids = ids[t["valid"][ids]]
        comparisons += paired(d, ids, scores, df, source)
        np.savez_compressed(
            out / f"{source}_to_{target}.npz",
            labels=d.labels[ids],
            groups=d.groups[ids].astype(str),
            **{m: s[ids] for m, s in scores.items()},
        )
        print("evaluated", source, target, flush=True)
    pd.concat(tables).to_csv(out / "scores.csv", index=False)
    pd.DataFrame(comparisons).to_csv(out / "paired.csv", index=False)
    (out / "families.json").write_text(
        json.dumps([row for t in prepared.values() for row in t["family"]], indent=2)
    )
    (out / "complete.json").write_text(json.dumps(dict(tables=len(tables))))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data-root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--intensities", type=float, nargs=3)
    a.add_argument("--seed", type=int, default=11)
    a.add_argument("--epochs", type=int, default=60)
    a.add_argument("--device", default="cpu")
    a.add_argument("--scan", action="store_true")
    run(a.parse_args())
