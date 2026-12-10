"""Readout-only pooling ablation on a frozen SOURCE-trained temporal encoder."""

import argparse
import copy
import json
from pathlib import Path
import joblib
import torch
from .models import POOLINGS
from .benchmark import collect, evaluate, PROTOCOLS
from .features import representation
from qkd_transfer.data import load_runs, sha256
from qkd_transfer.evaluation import honest_threshold, save_json


def run(job_dir, data_root, out):
    source = Path(job_dir)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose new pooling output directory")
    out.mkdir(parents=True, exist_ok=True)
    if (
        sha256(source / "fit.joblib")
        != json.loads((source / "fit.sha256.json").read_text())["sha256"]
    ):
        raise ValueError("Checkpoint checksum mismatch")
    fit0, norm, _ = joblib.load(source / "fit.joblib")
    job = json.loads((source / "training.json").read_text())["job"]
    if fit0.config.get("drop_features"):
        raise ValueError("Use an unablated checkpoint for frozen pooling")
    if job["regime"] != "source" or fit0.kind not in (
        "tcn",
        "cnn",
        "gru",
        "lstm",
        "transformer",
    ):
        raise ValueError("Use a source-trained plain temporal model")
    bundles = {p: load_runs(data_root, p) for p in PROTOCOLS}
    prep = {p: representation(d, job["schema"]) for p, d in bundles.items()}
    train = collect(bundles, prep, job["sources"], "train")
    val = collect(bundles, prep, job["sources"], "val")
    calibration = collect(bundles, prep, job["sources"], "cal_B")
    honest = calibration[2] == 0
    for kind in POOLINGS:
        fit = copy.deepcopy(fit0)
        fit.net.pool.kind = kind
        fit.config = copy.deepcopy(fit.config)
        fit.config["pooling"] = kind
        frozen = {
            n: p.detach().clone()
            for n, p in fit.net.named_parameters()
            if not n.startswith(("pool.", "head."))
        }
        fit.fit(
            (norm.transform(train[0], train[1]), *train[1:4]),
            (norm.transform(val[0], val[1]), *val[1:4]),
            mode="pool_head",
        )
        assert all(
            torch.equal(p.cpu(), frozen[n].cpu())
            for n, p in fit.net.named_parameters()
            if n in frozen
        )
        scores = fit.score(
            norm.transform(calibration[0][honest], calibration[1][honest]),
            calibration[1][honest],
            calibration[3][honest],
        )
        cal = {str(a): honest_threshold(scores, a) for a in fit.config["alphas"]}
        folder = out / kind
        folder.mkdir(exist_ok=True)
        for item in cal.values():
            item["groups"] = calibration[4][honest].tolist()
        for p in job["targets"]:
            evaluate(fit, norm, cal, job, bundles[p], prep[p], folder, fit.config)
        joblib.dump((fit, norm, cal), folder / "fit.joblib", compress=3)
        save_json(
            folder / "manifest.json",
            dict(
                pooling=kind,
                parent_sha256=sha256(source / "fit.joblib"),
                encoder_frozen_verified=True,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.job, a.data_root, a.out)
