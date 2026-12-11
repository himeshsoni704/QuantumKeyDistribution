"""Small CPU integrity checks for the full 90-fit lambda ablation."""
import json
import numpy as np
import pandas as pd
import pytest

from qkd_research.dataset_v4 import make_protocol, verify_protocol
from qkd_research.lambda_sweep_v4 import (
    WEIGHTS, PROTOCOLS, calculate_metrics, expected_calibration, fit, weight_tag
)


def test_weight_ids_are_distinct():
    assert len({weight_tag(w) for w in WEIGHTS}) == len(WEIGHTS)
    assert weight_tag(0.12) == "lambda_0p12"


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_model_and_test_stress_split(protocol, tmp_path):
    cohort = make_protocol(protocol, tmp_path / "seed00", seed=3,
                           pairs=24, windows=3, opportunities=100)
    verified = verify_protocol(cohort)
    assert verified["protocol"] == protocol
    with np.load(cohort / "observations.npz", allow_pickle=False) as arrays:
        num, den = arrays["numerators"], arrays["denominators"]
    names = json.loads((cohort / "feature_names.json").read_text())
    runs = pd.read_csv(cohort / "runs.csv")
    labels = runs.label.to_numpy().astype(int)
    splits = {s: np.where(runs.split.to_numpy() == s)[0]
              for s in ("train", "val", "cal_A", "cal_B", "test", "stress")}
    assert "heldout_noise" in set(runs.loc[runs.split == "stress", "noise_regime"])
    for weight in (0.0, 0.12):
        scores, state, history, info = fit(
            protocol, names, num, den, labels, splits,
            seed=3, weight=weight, epochs=1, threads=1)
        assert len(scores) == len(runs)
        assert np.isfinite(scores).all()
        assert state and len(history) == 1
        threshold, count = expected_calibration(scores, labels, splits, 0.05)
        assert np.isfinite(threshold) and count > 0
        results, families = calculate_metrics(
            protocol, 3, weight, scores, labels, runs, splits, info)
        assert len(results) == 4
        assert all(np.isfinite(x["auroc"]) for x in results)
        assert families
