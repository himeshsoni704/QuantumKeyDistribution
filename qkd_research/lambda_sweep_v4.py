"""Five-seed, six-weight GRU honest-physics ablation on v0.4 count data.

Runs entirely on CPU by default so existing workstation CUDA jobs remain untouched.
Each job is independently resumable, with dataset/code hashes and held-out-noise
evaluation. All losses use the same model, initialization, splits and optimizer.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import brier_score_loss

from .count_likelihoods_v4 import DualHeadMonitor
from .dataset_v4 import verify_protocol
from .pilot_v4 import evaluate

WEIGHTS = (0.0, 0.01, 0.03, 0.1, 0.12, 0.3)
PROTOCOLS = ("bb84", "bkm07", "e91")
SPLITS = ("train", "val", "cal_A", "cal_B", "test", "stress")
TARGET_FPRS = (0.01, 0.05)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def atomic_csv(path, frame):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def weight_tag(weight):
    return "lambda_" + format(weight, ".8g").replace(".", "p")


def wait_for_dataset(path, pause, enabled):
    path = Path(path)
    warned = False
    while not (path / "manifest.json").exists():
        if not enabled:
            raise FileNotFoundError(f"Dataset cohort not ready: {path}")
        if not warned:
            print(f"WAITING for completed dataset cohort {path}", flush=True)
            warned = True
        time.sleep(pause)
    # Dataset generator writes manifest after all files and checksums are ready.
    return verify_protocol(path)


def fit(protocol, names, num, den, labels, splits, seed, weight, epochs, threads):
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    n = torch.as_tensor(num, dtype=torch.float32)
    d = torch.as_tensor(den, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.float32)
    model = DualHeadMonitor(protocol, len(names), hidden=24)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-3)
    best_val = float("inf")
    best_state = None
    stale = 0
    history = []

    for epoch in range(epochs):
        model.train()
        shuffled = np.random.default_rng(seed * 100 + epoch).permutation(splits["train"])
        train_cls, train_aux, seen = 0.0, 0.0, 0
        batches = np.array_split(shuffled, max(1, int(np.ceil(len(shuffled) / 32))))
        for ids in batches:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(n[ids], d[ids], names, y[ids], weight)
            outputs["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            train_cls += float(outputs["classification_loss"].detach()) * len(ids)
            train_aux += float(outputs["physics_loss"].detach()) * len(ids)
            seen += len(ids)

        model.eval()
        with torch.no_grad():
            validation = model(n[splits["val"]], d[splits["val"]],
                               names, y[splits["val"]], weight)
            val_cls = float(validation["classification_loss"])
            val_aux = float(validation["physics_loss"]) if weight > 0 else None

        history.append(dict(epoch=epoch + 1,
                            train_classification_loss=train_cls / max(1, seen),
                            train_physics_loss=train_aux / max(1, seen) if weight > 0 else None,
                            val_classification_loss=val_cls,
                            val_physics_loss=val_aux))
        # Identical checkpoint-selection rule across all lambda conditions.
        if val_cls < best_val - 1e-4:
            best_val = val_cls
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= 5:
                break

    if best_state is None:
        raise RuntimeError("No trained epoch was selected")
    model.load_state_dict(best_state)
    model.eval()
    # Chunked inference avoids an unnecessarily large all-session GRU batch.
    output = []
    with torch.no_grad():
        for ids in np.array_split(np.arange(len(labels)),
                                  max(1, int(np.ceil(len(labels) / 128)))):
            logits = model(n[ids], d[ids], names)["logits"]
            output.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(output), best_state, history, dict(
        selected_val_classification_loss=best_val,
        epochs_trained=len(history),
        initialization_seed=seed,
        early_stopping_patience=5)


def expected_calibration(scores, labels, splits, target):
    idx = splits["cal_B"]
    honest = idx[labels[idx] == 0]
    if len(honest) < 1:
        raise ValueError("No honest cal_B examples")
    return float(np.quantile(scores[honest], 1 - target, method="higher")), len(honest)


def calculate_metrics(protocol, seed, weight, scores, labels, runs, splits, info):
    results, families = [], []
    attack_family = runs["attack_family"].to_numpy()
    for target in TARGET_FPRS:
        threshold, cal_n = expected_calibration(scores, labels, splits, target)
        for split in ("test", "stress"):
            ix = splits[split]
            if len(np.unique(labels[ix])) != 2:
                raise ValueError(f"Expected both classes in {protocol}/{split}")
            metrics = evaluate(labels[ix], scores[ix], threshold)
            base = dict(protocol=protocol, seed=seed, physics_weight=weight,
                        split=split, target_fpr=target, threshold=threshold,
                        cal_honest_n=cal_n,
                        train_n=len(splits["train"]),
                        val_n=len(splits["val"]),
                        **info)
            results.append(dict(**base, **metrics,
                                brier=float(brier_score_loss(labels[ix], scores[ix]))))
            for attack in sorted(set(attack_family[ix]) - {"honest"}):
                sel = ix[(attack_family[ix] == attack) & (labels[ix] != 0)]
                if len(sel):
                    families.append(dict(protocol=protocol, seed=seed,
                                         physics_weight=weight,
                                         split=split, target_fpr=target,
                                         attack_family=attack, n=int(len(sel)),
                                         recall=float((scores[sel] > threshold).mean())))
    return results, families


def consolidate(out):
    results, families = [], []
    for path in sorted((out / "jobs").glob("seed*/*/lambda_*/complete.json")):
        obj = json.loads(path.read_text())
        results.extend(obj["results"])
        families.extend(obj["attack_families"])
    if not results:
        return
    df = pd.DataFrame(results)
    atomic_csv(out / "results.csv", df)
    atomic_csv(out / "attack_family_recall.csv", pd.DataFrame(families))
    summary = df.groupby(
        ["protocol", "physics_weight", "split", "target_fpr"], as_index=False
    ).agg(seeds=("seed", "nunique"),
          auroc_mean=("auroc", "mean"), auroc_std=("auroc", "std"),
          macro_f1_mean=("macro_f1", "mean"),
          attack_recall_mean=("attack_recall", "mean"),
          observed_fpr_mean=("observed_fpr", "mean"),
          brier_mean=("brier", "mean"),
          honest_n_mean=("honest_n", "mean"))
    atomic_csv(out / "summary.csv", summary)
    return df


def paired_comparisons(df, out):
    fields = ("auroc", "macro_f1", "attack_recall", "observed_fpr", "brier")
    rows = []
    rng = np.random.default_rng(20261211)
    for (protocol, split, target), group in df.groupby(
            ["protocol", "split", "target_fpr"]):
        base = group[group.physics_weight == 0].set_index("seed")
        for weight in sorted(set(group.physics_weight) - {0.0}):
            other = group[group.physics_weight == weight].set_index("seed")
            shared = sorted(set(base.index) & set(other.index))
            for metric in fields:
                delta = np.array([other.loc[s, metric] - base.loc[s, metric]
                                  for s in shared], dtype=float)
                if len(delta) < 2:
                    continue
                means = delta[rng.integers(0, len(delta), size=(4000, len(delta)))].mean(1)
                # Exact paired sign-flip test, conservative with only five seeds.
                signs = np.array(list(itertools.product((-1, 1), repeat=len(delta))))
                null = (signs * delta[None, :]).mean(1)
                p = float(np.mean(np.abs(null) >= abs(delta.mean()) - 1e-12))
                lo, hi = np.quantile(means, (0.025, 0.975))
                rows.append(dict(protocol=protocol, split=split,
                                 target_fpr=target, physics_weight=weight,
                                 metric=metric, paired_seeds=len(shared),
                                 mean_delta=float(delta.mean()),
                                 ci95_lower=float(lo), ci95_upper=float(hi),
                                 exact_signflip_p=p))
    if not rows:
        return
    frame = pd.DataFrame(rows)
    # Holm control across the five nonzero weights for each protocol/split/FPR/metric.
    frame["holm_p"] = np.nan
    for _, indices in frame.groupby(
            ["protocol", "split", "target_fpr", "metric"]).groups.items():
        ordered = list(frame.loc[indices].sort_values("exact_signflip_p").index)
        n = len(ordered)
        running = 0.0
        for i, idx in enumerate(ordered):
            running = max(running, min(1.0, (n - i) * frame.loc[idx, "exact_signflip_p"]))
            frame.loc[idx, "holm_p"] = running
    atomic_csv(out / "paired_vs_lambda0.csv", frame)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="out_physics_v4/full")
    p.add_argument("--out", default="out_physics_v4/lambda_sweep_full")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    p.add_argument("--weights", nargs="+", type=float, default=list(WEIGHTS))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--wait-data", action="store_true")
    p.add_argument("--poll-seconds", type=int, default=60)
    args = p.parse_args(argv)
    if not args.seeds or not args.weights or args.epochs < 1 or args.threads < 1:
        p.error("Nonempty seeds and weights, epochs >= 1, threads >= 1 required")
    if len(set(args.weights)) != len(args.weights) or any(w < 0 for w in args.weights):
        p.error("Weights must be unique and nonnegative")
    if 0.0 not in args.weights:
        p.error("Include lambda=0 as the paired reference")
    out = Path(args.out).resolve()
    data = Path(args.data).resolve()
    out.mkdir(parents=True, exist_ok=True)

    code_files = ("qkd_research/lambda_sweep_v4.py",
                  "qkd_research/count_likelihoods_v4.py",
                  "qkd_research/pilot_v4.py",
                  "qkd_research/dataset_v4.py")
    source = Path(__file__).resolve().parent.parent
    config = dict(data_root=str(data), out_root=str(out),
                  seeds=args.seeds, protocols=args.protocols,
                  weights=args.weights, epochs=args.epochs,
                  cpu_threads=args.threads,
                  code_hashes={x: sha(source / x) for x in code_files},
                  comparison="same GRU init and data per seed; honest-only auxiliary loss",
                  calibration="honest cal_B quantile; observed FPR is not guaranteed",
                  stress="heldout_noise in synthetic dataset")
    manifest = out / "config.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise RuntimeError("Existing experiment has different code/config; use a different --out")
    else:
        atomic_json(manifest, config)

    jobs = [(s, pr, w) for s in args.seeds for pr in args.protocols for w in args.weights]
    status = dict(stage="running", completed=0, total=len(jobs), current=None)
    for seed in args.seeds:
        for protocol in args.protocols:
            cohort = data / f"seed{seed:02d}" / protocol
            wait_for_dataset(cohort, args.poll_seconds, args.wait_data)
            manifest_hash = sha(cohort / "manifest.json")
            names = json.loads((cohort / "feature_names.json").read_text())
            with np.load(cohort / "observations.npz", allow_pickle=False) as f:
                num, den = f["numerators"], f["denominators"]
            runs = pd.read_csv(cohort / "runs.csv")
            labels = runs.label.to_numpy().astype(int)
            splits = {x: np.where(runs.split.to_numpy() == x)[0] for x in SPLITS}
            for weight in args.weights:
                job = out / "jobs" / f"seed{seed:02d}" / protocol / weight_tag(weight)
                job.mkdir(parents=True, exist_ok=True)
                marker = job / "complete.json"
                identity = dict(protocol=protocol, seed=seed, physics_weight=weight,
                                epochs=args.epochs, code_hashes=config["code_hashes"],
                                cohort_manifest_sha256=manifest_hash)
                status["current"] = identity
                if marker.exists():
                    saved = json.loads(marker.read_text())
                    if saved.get("identity") != identity:
                        raise RuntimeError(f"Existing checkpoint identity mismatch: {marker}")
                    status["completed"] += 1
                    atomic_json(out / "status.json", status)
                    print("REUSE", seed, protocol, weight, flush=True)
                    continue
                atomic_json(out / "status.json", status)
                print("START", status["completed"] + 1, "/", len(jobs),
                      "seed", seed, protocol, "lambda", weight, flush=True)
                started = time.monotonic()
                scores, state, history, info = fit(
                    protocol, names, num, den, labels, splits,
                    seed, weight, args.epochs, args.threads)
                metrics, families = calculate_metrics(
                    protocol, seed, weight, scores, labels, runs, splits, info)
                tmp = job / "model.pt.tmp"
                torch.save(dict(state_dict=state, **identity), tmp)
                os.replace(tmp, job / "model.pt")
                atomic_csv(job / "learning_curve.csv", pd.DataFrame(history))
                atomic_json(marker, dict(identity=identity, results=metrics,
                                         attack_families=families,
                                         elapsed_seconds=round(time.monotonic() - started, 2)))
                status["completed"] += 1
                atomic_json(out / "status.json", status)
                consolidate(out)
                print("DONE", status["completed"], "/", len(jobs),
                      protocol, seed, weight,
                      "test_auroc", round(metrics[0]["auroc"], 4),
                      "test_recall", round(metrics[0]["attack_recall"], 4),
                      "test_fpr", round(metrics[0]["observed_fpr"], 4),
                      flush=True)
    frame = consolidate(out)
    paired_comparisons(frame, out)
    status["stage"] = "completed"
    status["current"] = None
    atomic_json(out / "status.json", status)
    print("ALL 90 PHYSICS-LOSS ABLATION FITS COMPLETED", flush=True)
    print("Results:", out / "results.csv", out / "summary.csv",
          out / "paired_vs_lambda0.csv", flush=True)


if __name__ == "__main__":
    main()
