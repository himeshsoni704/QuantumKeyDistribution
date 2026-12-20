#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${QKD_PYTHON:-python3}"
MODE="${1:-pilot}"
ROOT="${2:?Supply a new output directory}"
mkdir -p "$ROOT"
exec 9>"$ROOT/evidence.lock"
flock -n 9 || exit 73
case "$MODE" in
pilot)
  "$PY" -m pytest -q tests/test_evidence_v2.py
  "$PY" -m qkd_physics.cohort --out "$ROOT/data_v2" --per-class 3 --windows 5 --rounds 1000 --calibration 100
  "$PY" -m qkd_physics.monitor --data-root "$ROOT/data_v2" --out "$ROOT/monitor" --epochs 2
  "$PY" -m qkd_physics.strata --data-root "$ROOT/data_v2" --out "$ROOT/monitor"
  "$PY" -m qkd_physics.benchmark run --config configs/physics/evidence_smoke.json --data-root "$ROOT/data_v2" --out "$ROOT/benchmark"
  ;;
full)
  DATA="${3:?Specify the data root}"
  "$PY" -m qkd_physics.benchmark run --config configs/physics/evidence.json --data-root "$DATA" --out "$ROOT/benchmark"
  "$PY" -m qkd_physics.analysis paired --out "$ROOT/benchmark"
  ;;
*) echo "Choose pilot or full" >&2; exit 2;;
esac
