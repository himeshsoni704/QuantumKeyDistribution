"""Recover honest calibration scores by verifying a replay of the original fit."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import sha256
from .evaluation import honest_threshold
from .features import Preprocessor, features


def replay(data, original, out):
    # The earlier runner uses an explicitly seeded, single-threaded CPU fit.
    import torch
    from .detector_smoke import fit_adversary
    from .models import seed_all

    original = Path(original)
    manifest_path = original / "manifest.json"
    predictions_path = original / "predictions.csv.gz"
    manifest = json.loads(manifest_path.read_text())
    history = pd.read_csv(predictions_path).query("model == 'acgan_aux_classifier'")
    if history.empty or history.duplicated(["source", "target", "seed", "split", "group"]).any():
        raise ValueError("Expected unique archived AC-GAN predictions")
    counts, masks, labels, groups, split = [], [], [], [], {}
    offset = 0
    for protocol, dataset in data.items():
        old = manifest["datasets"][protocol]
        for key in ("arrays_sha256", "metadata_sha256", "schema_sha256"):
            if old[key] != dataset.provenance[key]:
                raise ValueError(f"{protocol} dataset differs from the original AC-GAN run")
        values, observed, names = features(dataset, "common")
        if names != manifest["schema"]:
            raise ValueError("AC-GAN feature schema differs")
        counts.append(values)
        masks.append(observed)
        labels.extend(dataset.binary)
        groups.extend(dataset.groups)
        split[protocol] = {key: ids + offset for key, ids in dataset.splits.items()}
        offset += len(dataset.labels)
    raw, mask = np.concatenate(counts), np.concatenate(masks)
    labels, groups = np.asarray(labels), np.asarray(groups)
    index = {g: i for i, g in enumerate(groups)}
    torch.set_num_threads(1)
    fits, checks = [], []
    for (source, seed), archived in history.groupby(["source", "seed"]):
        protocols = source.split("+")
        train = np.array([index[g] for p in protocols for g in manifest["train_groups"][p]])
        eligible_train = np.concatenate([split[p]["train"] for p in protocols])
        if len(np.unique(train)) != len(train) or not np.isin(train, eligible_train).all():
            raise ValueError("Archived training groups do not belong to the training split")
        honest = train[labels[train] == 0]
        reference = Preprocessor.fit(raw[honest], mask[honest], groups[honest], names)
        values = reference.transform(raw, mask)
        x = torch.tensor(np.concatenate([values, mask], -1), dtype=torch.float32)
        seed_all(int(seed))
        model = fit_adversary(x[train], torch.tensor(labels[train], dtype=torch.float32),
                              "gru", manifest["options"]["epochs"], conditional=True, auxiliary=True)
        with torch.no_grad():
            scores = model.judge(x, torch.zeros(len(x)))[1].numpy()
        archived_ids = np.array([index[g] for g in archived.group])
        for (target, part), rows in archived.groupby(["target", "split"]):
            expected = set(groups[split[target][part]])
            if set(rows.group) != expected:
                raise ValueError(f"Archived predictions do not fully cover {target}/{part}")
        if not np.allclose(scores[archived_ids], archived.score, atol=1e-6, rtol=1e-5):
            raise ValueError(f"{source}/seed {seed}: replay does not reproduce archived scores")
        by_target = {p: ids["cal_B"][labels[ids["cal_B"]] == 0] for p, ids in split.items()}
        source_cal = np.concatenate([by_target[p] for p in protocols])
        threshold = honest_threshold(scores[source_cal], .05, upper_bound=np.inf)["threshold"]
        if (not np.allclose(threshold, archived.threshold, atol=1e-6, rtol=1e-5)
                or not np.array_equal(scores[archived_ids] > threshold, archived.alert)):
            raise ValueError(f"{source}/seed {seed}: replay does not reproduce frozen alerts")
        for target, ids in by_target.items():
            if np.intersect1d(ids, archived_ids).size:
                raise ValueError("AC-GAN calibration overlaps archived evaluation")
            fits.append(pd.DataFrame(dict(source=source, seed=seed, calibration_domain=target,
                                          group=groups[ids], split="cal_B", score=scores[ids])))
        checks.append(dict(source=source, seed=int(seed), compared_sessions=len(archived),
                           max_score_error=float(np.max(np.abs(scores[archived_ids] - archived.score)))))
    pd.concat(fits, ignore_index=True).to_csv(out / "acgan_honest_calibration.csv.gz", index=False)
    return dict(status="verified_replay", fits=checks,
                archive_manifest_sha256=sha256(manifest_path),
                archive_predictions_sha256=sha256(predictions_path))
