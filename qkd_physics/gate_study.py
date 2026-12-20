"""Session-level tests of reliability-weighted evidence fusion."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from qkd_transfer.data import load_runs
from qkd_transfer.evaluation import save_json
from .loss_pilot import PROTOCOLS, classifier
from .monitor import evaluate
from .reliability_gate import EXPERTS, MODES, prepare, bundle, fit, predict


def designs():
    for p in PROTOCOLS:
        yield (p,), PROTOCOLS
        yield tuple(q for q in PROTOCOLS if q != p), (p,)
    yield PROTOCOLS, PROTOCOLS


def comparison(scores, frame, y):
    """Paired bootstrap, conditional on trained models and frozen thresholds."""
    for alpha, block in frame.dropna(subset=["threshold"]).groupby("alpha"):
        lim = dict(zip(block.model, block.threshold))
        alert = scores["gate"] > lim["gate"]
        for name, threshold in lim.items():
            if name == "gate":
                continue
            delta = alert.astype(int) - (scores[name] > threshold)
            for metric, keep in [("far", y == 0), ("recall", y == 1)]:
                v = delta[keep]
                if len(v):
                    counts = np.bincount(v + 1, minlength=3)
                    b = np.random.default_rng(645).multinomial(
                        len(v), counts / len(v), 1000
                    )
                    lo, hi = np.quantile((b[:, 2] - b[:, 0]) / len(v), [0.025, 0.975])
                    yield dict(
                        alpha=alpha,
                        baseline=name,
                        metric=metric,
                        n=len(v),
                        delta=v.mean(),
                        low=lo,
                        high=hi,
                    )


def run(root, out, seed, epochs):
    if not 1 <= epochs <= 100:
        raise ValueError("Use 1 to 100 epochs")
    torch.set_num_threads(1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    data = {p: prepare(load_runs(root, p), seed) for p in PROTOCOLS}
    save_json(
        out / "settings.json",
        dict(seed=seed, epochs=epochs, experts=EXPERTS, modes=MODES),
    )
    for p, z in data.items():
        d = z["d"]
        save_json(
            out / f"{p}.json",
            dict(
                data=d.provenance,
                reference=z["ref"],
                head=z["train"],
                validation=z["val"],
                base=z["base"],
            ),
        )
    rows, comparisons, weights, fits = [], [], [], []
    for sources, targets in designs():
        key = "_".join(sources)
        train, val = [bundle(data, sources, s) for s in ("train", "val")]
        scores = {p: {"qber": data[p]["qber"]} for p in targets}

        # Same six static inputs as the V3 detector, pooled across sources for joint fits.
        def six(x):
            return x[:, :2, :3].reshape(len(x), 6)

        lr = classifier(six(train[0]), train[3].numpy())
        for p in targets:
            scores[p]["static"] = lr.predict_proba(six(data[p]["x"]))[:, 1]
        for mode in MODES:
            start = time.monotonic()
            net, meta = fit(train, val, mode, seed, epochs)
            fits.append(
                dict(
                    source=key,
                    seconds=time.monotonic() - start,
                    **{
                        k: meta[k]
                        for k in ("mode", "epoch", "parameters", "validation")
                    },
                )
            )
            save_json(out / f"{key}_{mode}.json", meta)
            torch.save(net.state_dict(), out / f"{key}_{mode}.pt")
            for p in targets:
                t = data[p]
                scores[p][mode], w = predict(net, meta, t)
                if mode == "gate":
                    d = t["d"]
                    test = d.splits["test"]
                    test = test[t["valid"][test]]
                    for label in np.unique(d.labels[test]):
                        ids = test[d.labels[test] == label]
                        weights.append(
                            dict(
                                source=key,
                                protocol=p,
                                label=label,
                                count=len(ids),
                                **dict(zip(EXPERTS, w[ids].mean(0))),
                            )
                        )
        for p in targets:
            d = data[p]["d"]
            s = scores[p]
            regime = (
                "joint"
                if len(sources) == 3
                else (
                    "lopo_reference"
                    if len(sources) == 2
                    else "within" if p in sources else "transfer_reference"
                )
            )
            desc = dict(source=key, protocol=p, regime=regime)
            ids = d.splits["test"]
            ids = ids[data[p]["valid"][ids]]
            held = {k: v[ids] for k, v in s.items()}
            np.savez_compressed(
                out / f"{key}_to_{p}.npz",
                labels=d.labels[ids],
                groups=d.groups[ids].astype(str),
                **held,
            )
            table = pd.DataFrame(evaluate(d, s, data[p]["valid"]))
            y = d.binary[ids]
            for rec in table.to_dict("records"):
                pred = (
                    held[rec["model"]] > rec["threshold"]
                    if pd.notna(rec["threshold"])
                    else None
                )
                if pred is not None:
                    rec["macro_f1"] = f1_score(
                        y, pred, labels=[0, 1], average="macro", zero_division=0
                    )
                rows.append({**rec, **desc})
            comparisons.extend({**row, **desc} for row in comparison(held, table, y))
        print("Completed", key, "to", targets, flush=True)
    for name, records in [
        ("scores", rows),
        ("paired", comparisons),
        ("weights", weights),
        ("fits", fits),
    ]:
        pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False)
    save_json(out / "complete.json", dict(rows=len(rows), fits=len(fits)))


def compare(v3, v4):
    """Against V3 on the identical held-out sessions. Check identities before differencing."""
    v3, v4 = map(Path, (v3, v4))
    for p in PROTOCOLS:
        a, b = [json.loads((r / f"{p}.json").read_text()) for r in (v3, v4)]
        if any(a[k] != b[k] for k in ("data", "reference", "head")):
            raise ValueError("Acquisition or training rows differ")
    old, new = [pd.read_csv(r / "scores.csv") for r in (v3, v4)]
    for source in PROTOCOLS:
        for target in PROTOCOLS:
            filename = f"{source}_to_{target}.npz"
            with np.load(v3 / filename) as a, np.load(v4 / filename) as b:
                if any(not np.array_equal(a[k], b[k]) for k in ("groups", "labels")):
                    raise ValueError("Unpaired sessions")

                def subset(df, names):
                    return df[
                        (df.source == source)
                        & (df.protocol == target)
                        & df.model.isin(names)
                    ]

                frame = pd.concat(
                    [
                        subset(old, ["physics", "physics_scan", "free", "static_scan"]),
                        subset(new, ["gate"]),
                    ]
                )
                s = {k: b[k] if k == "gate" else a[k] for k in frame.model.unique()}
                for row in comparison(s, frame, a["labels"] != 0):
                    yield dict(source=source, protocol=target, **row)


def aggregate(paths, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    for path in paths:
        if not (path / "complete.json").exists():
            raise ValueError("Incomplete gate fits")
        for name in PROTOCOLS:
            digest = json.loads((path / f"{name}.json").read_text())["data"][
                "arrays_sha256"
            ]
            if digest in seen:
                raise ValueError("Do not count repeated datasets as independent")
            seen.add(digest)
    for name in ("scores", "paired", "weights", "fits"):
        table = pd.concat(
            [pd.read_csv(p / f"{name}.csv").assign(dataset=p.name) for p in paths]
        )
        table.to_csv(out / f"{name}.csv", index=False)
        if name == "scores":
            cols = [
                "auroc",
                "average_precision",
                "macro_f1",
                "recall",
                "far",
                "abstentions",
            ]
            cols += [k for k in table if k.startswith("recall_") and k.count("_") == 1]
            summary = table.groupby(["regime", "source", "protocol", "alpha", "model"])[
                cols
            ].agg(["mean", "std", "count"])
            summary.columns = ["_".join(k) for k in summary.columns]
            summary.to_csv(out / "performance.csv")
    save_json(out / "complete.json", dict(datasets=len(paths)))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data-root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=11)
    a.add_argument("--epochs", type=int, default=100)
    args = a.parse_args()
    run(args.data_root, args.out, args.seed, args.epochs)
