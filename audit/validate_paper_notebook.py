#!/usr/bin/env python3
"""Static structural validation for the source-faithful QKD paper-review notebook.

Run from repository root:
    python audit/validate_paper_notebook.py

This does NOT execute the notebook, train a model, verify workstation results,
or establish any QKD security claim. It checks reproducibility-document quality
and compiles Python code cells to detect basic mistakes before interactive review.
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "QKD_Paper_Review.ipynb"
EXPECTED_PARTS = tuple("Part " + roman for roman in
                       ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"))
REQUIRED_ORIGINAL_STUDIES = (
    "qkd_pipeline.py",
    "changed.py",
    "qkd_ml_v3.py",
    "qkd_transfer/models.py",
    "run_transfer_study.py",
    "tools/qkd_followup.py",
    "run_jepa_anomaly.py",
    "qkd_transfer/masked_gan.py",
    "run_detector_smoke.py",
    "run_physics_monitor.py",
    "run_physics_pilot.py",
    "run_observation_collisions.py",
    "run_bkm07_final.py",
    "run_ctrl_temporal.py",
)
LEGACY_FILES = (
    "ablation_reseeded_summary.csv", "auc_vs_key_rounds.csv",
    "base_rate_precision.csv", "bb84_dataset.csv", "bkm07_dataset.csv",
    "bursty_honest_robustness.csv", "calibrated_benchmark.csv",
    "calibration_fpr_thresholds.csv", "cusum_detection_delay.csv",
    "dl_grouped_cv_benchmark.csv", "e91_dataset.csv",
    "final_detectability_sweep.csv", "final_dl_results.csv",
    "final_dl_strength_bins.csv", "final_min_detectable_excess.csv",
    "final_noise_robustness.csv", "final_temporal_test.csv",
    "min_detectable_strength.csv", "mixed_attack_experiment.csv",
    "shap_bb84.csv", "shap_bkm07.csv", "shap_e91.csv",
)
def validate():
    errors = []
    if not TARGET.is_file():
        raise FileNotFoundError(TARGET)
    nb = json.loads(TARGET.read_text(encoding="utf-8"))
    if nb.get("nbformat") != 4:
        errors.append("Wrong Jupyter major format")
    cells = nb.get("cells", [])
    texts = ["".join(c.get("source", [])) for c in cells]
    whole = "\n".join(texts)
    for part in EXPECTED_PARTS:
        if not any(t.lstrip().startswith("## "+part+" ") or
                   t.lstrip().startswith("## "+part+" —") for t in texts):
            errors.append(f"Missing paper section {part}")
    for symbol in REQUIRED_ORIGINAL_STUDIES + LEGACY_FILES:
        if symbol not in whole:
            errors.append(f"Missing original source or data inventory entry: {symbol}")
    ids = [c.get("id") for c in cells]
    if len(set(ids)) != len(cells):
        errors.append("Duplicated notebook cell IDs")
    if len(cells) < 70:
        errors.append("Unexpectedly small notebook")
    for index, c in enumerate(cells):
        if c.get("cell_type") != "code":
            continue
        if c.get("execution_count") is not None or c.get("outputs"):
            errors.append(f"Cell {index}: stale execution result was embedded")
        try:
            compile(texts[index], f"QKD_Paper_Review.ipynb::cell{index}", "exec")
        except SyntaxError as e:
            errors.append(f"Cell {index} syntax error: {e}")
    if "np.random.randn" in whole or "random sample predictions" in whole:
        errors.append("Potential synthetic data in research notebook")

    # Recheck actual historical confusion-matrix arithmetic independently
    # from the six committed JSON records; this is not original training.
    checked = 0
    for protocol in ("bb84", "bkm07", "e91"):
        for model in ("logistic", "ae_lstm"):
            metrics_file = ROOT / "out" / "results" / protocol / model / "seed0.json"
            if not metrics_file.is_file():
                print("UNAVAILABLE historic JSON:", metrics_file.relative_to(ROOT))
                continue
            recorded = json.loads(metrics_file.read_text(encoding="utf-8"))
            metrics = recorded.get("test", recorded).get("classification", {})
            matrix = metrics.get("confusion_matrix")
            if not matrix:
                errors.append(f"Missing stored confusion matrix: {metrics_file}")
                continue
            size = len(matrix)
            if any(len(row) != size for row in matrix):
                errors.append(f"Invalid historical confusion-matrix shape: {metrics_file}")
                continue
            total = sum(map(sum, matrix))
            accuracy = sum(matrix[i][i] for i in range(size))/total
            per_class = []
            for i in range(size):
                tp = matrix[i][i]
                support = sum(matrix[i]) + sum(row[i] for row in matrix)
                per_class.append(2*tp/support if support else 0.)
            f1 = sum(per_class)/size
            if not math.isclose(accuracy, metrics.get("accuracy",-1), rel_tol=0, abs_tol=1e-10):
                errors.append(f"Stored accuracy mismatch: {metrics_file}")
            if not math.isclose(f1, metrics.get("macro_f1",-1), rel_tol=0, abs_tol=1e-10):
                errors.append(f"Stored macro F1 mismatch: {metrics_file}")
            checked += 1
    print("Historical original result arithmetic checks:",checked,
          "(BKM07 scores remain pre-correction)")
    print(f"Notebook: {len(cells)} cells; "
          f"{sum(c.get('cell_type') == 'code' for c in cells)} code; "
          f"{sum(c.get('cell_type') == 'markdown' for c in cells)} Markdown")
    print(f"Original legacy result files indexed: {len(LEGACY_FILES)}")
    print(f"Original scientific scripts indexed: {len(REQUIRED_ORIGINAL_STUDIES)}")
    if errors:
        for error in errors:
            print("FAIL:", error, file=sys.stderr)
        return 1
    print("PASS: notebook schema, source coverage, historical result catalog and Python syntax")
    print("NOT EXECUTED: simulation, ML, DL, workstation metrics, independent replication")
    return 0
if __name__ == "__main__":
    raise SystemExit(validate())
