#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${QKD_PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON="$(command -v python3)"; fi
DATA="${1:?Usage: bash run_physics_benchmark.sh DATA_ROOT NEW_OUTPUT [CONFIG]}"
OUTPUT="${2:?Choose a new output directory}"
CONFIG="${3:-configs/physics/diagnostic.json}"
"$PYTHON" -m pytest tests/test_physics_benchmark.py -q
"$PYTHON" -m qkd_physics.benchmark plan --config "$CONFIG"
"$PYTHON" -m qkd_physics.benchmark run --config "$CONFIG" --data-root "$DATA" --out "$OUTPUT"
"$PYTHON" -m qkd_physics.analysis paired --out "$OUTPUT"
