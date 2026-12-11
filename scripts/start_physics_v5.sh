#!/usr/bin/env bash
# CPU-only objective revision, independent of the existing v4 and original runs.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="$HOME/Documents/QuantumKeyDistribution/.venv/bin/python"
[[ -x "$PY" ]] || { echo "Virtualenv Python not found: $PY" >&2; exit 2; }
OUT="$ROOT/out_physics_v5/lambda_sweep_full"
mkdir -p "$OUT"
exec 9>"$OUT/runner.lock"
flock -n 9 || { echo "v5 objective sweep already running; refusing duplicate"; exit 12; }
export CUDA_VISIBLE_DEVICES="-1"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
"$PY" -m pytest -q tests/test_physics_v5.py
exec nice -n 15 "$PY" -u -m qkd_research.run_physics_v5 \
    --data "$ROOT/out_physics_v4/full" \
    --out "$OUT" \
    --seeds 0 1 2 3 4 --protocols bb84 bkm07 e91 \
    --weights 0 0.01 0.03 0.1 0.12 0.3 \
    --epochs 100 --threads 2 --wait-data
