#!/usr/bin/env python3
"""Offline static scientific notebook and historical-result integrity check.

No simulator/model is reimplemented. This script compiles notebook Python cells
without executing them and checks arithmetic from six historical JSON results.
It never alters results. The model checkpoints or raw data may remain unavailable.

Usage:
    python audit/validate_notebook.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "QKD_full_pipeline.ipynb"

REQUIRED_PHRASES = (
    "PINNED_STUDIES",
    "LEGACY_CSVS",
    "PREDICTION_RECHECK",
    "HISTORICAL_RUNS",
    "BKM07",
    "QKD_NOTEBOOK_MODE",
    "full",
    "replay",
    "smoke",
    "run_physics_monitor.py",
    "run_physics_pilot.py",
    "run_observation_collisions.py",
    "run_bkm07_final.py",
    "run_ctrl_temporal.py",
    "run_jepa_anomaly.py",
    "run_detector_smoke.py",
    "run_transfer_study.py",
    "tools/qkd_followup.py",
)

def old_confusion_metrics(matrix):
    if not matrix or len(matrix) != len(matrix[0]):
        raise ValueError("A confusion matrix must be square and nonempty")
    size = len(matrix)
    if any(len(row) != size for row in matrix):
        raise ValueError("Inconsistent class dimension")
    total = sum(map(sum, matrix))
    if total == 0:
        raise ValueError("Confusion matrix is empty")
    accuracy = sum(matrix[i][i] for i in range(size)) / total
    by_class = []
    for i in range(size):
        tp = matrix[i][i]
        row_total = sum(matrix[i])
        column_total = sum(row[i] for row in matrix)
        denominator = row_total + column_total
        by_class.append(2 * tp / denominator if denominator else 0.0)
    return accuracy, sum(by_class) / size, total

def main():
    failed = []
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    if notebook.get("nbformat") != 4:
        failed.append("Unexpected notebook format")
    source_text = "\n".join("".join(c.get("source", [])) for c in cells)
    for phrase in REQUIRED_PHRASES:
        if phrase not in source_text:
            failed.append(f"Missing audited source/study reference: {phrase}")
    for i, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        try:
            compile(source, f"QKD_full_pipeline.ipynb::cell{i}", "exec")
        except SyntaxError as exc:
            failed.append(f"Invalid Python cell {i}: {exc}")
        if cell.get("outputs"):
            failed.append(f"Cell {i} embeds stale execution outputs")
        if cell.get("execution_count") is not None:
            failed.append(f"Cell {i} embeds a stale execution count")

    count = 0
    for protocol in ("bb84", "bkm07", "e91"):
        for model in ("logistic", "ae_lstm"):
            path = ROOT / "out" / "results" / protocol / model / "seed0.json"
            if not path.exists():
                print("UNAVAILABLE historic result:", path.relative_to(ROOT))
                continue
            stored = json.loads(path.read_text(encoding="utf-8"))
            cls = stored.get("test", stored).get("classification")
            if not cls or "confusion_matrix" not in cls:
                failed.append(f"Missing historic confusion matrix: {path}")
                continue
            accuracy, macro_f1, n_sessions = old_confusion_metrics(cls["confusion_matrix"])
            if not math.isclose(accuracy, cls["accuracy"], rel_tol=0, abs_tol=1e-10):
                failed.append(f"Historical accuracy mismatch: {path}")
            if not math.isclose(macro_f1, cls["macro_f1"], rel_tol=0, abs_tol=1e-10):
                failed.append(f"Historical macro-F1 mismatch: {path}")
            count += 1
            print(f"CHECKED {protocol:5s} {model:8s}: n={n_sessions} "
                  f"accuracy={accuracy:.6f} macro-F1={macro_f1:.6f}")
    print("Notebook cells", len(cells), "Python code cells",
          sum(c.get("cell_type") == "code" for c in cells))
    print("Historical confusion-matrix arithmetic checks:", count,
          "(BKM07 remains pre-correction)")
    if failed:
        for item in failed:
            print("FAIL:", item, file=sys.stderr)
        return 1
    print("PASS: static notebook syntax/source markers and available historic metric arithmetic")
    print("NOT TESTED: executing cells, model training, source-data matching, physical QKD security")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
