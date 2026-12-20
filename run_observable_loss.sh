#!/usr/bin/env bash
# Usage: bash run_observable_loss.sh NEW_OUTPUT [EXISTING_DATA_ROOT]
set -euo pipefail
cd "$(dirname "$0")"
PY="${QKD_PYTHON:-python3}"
ROOT="${1:?Pass a fresh output directory}"
mkdir -p "$(dirname "$ROOT")"
mkdir "$ROOT"
git rev-parse HEAD > "$ROOT/commit.txt"
"$PY" -m pip freeze > "$ROOT/packages.txt"
"$PY" -m pytest -q tests/test_observation_law.py
if [[ $# -gt 1 ]]; then
  shift
  DATA="$1"
  shift
  "$PY" -u -m qkd_physics.loss_pilot --data-root "$DATA" --out "$ROOT/evaluation" --scan "$@"
  "$PY" -m qkd_physics.coverage --data-root "$DATA" --out "$ROOT/coverage.csv"
  exit
fi
for seed in 731 732 733 734 735 736; do
  OPTS=()
  if (( seed >= 734 )); then OPTS+=(--scan); fi
  "$PY" -u -m qkd_physics.cohort --out "$ROOT/data_$seed" --seed "$seed" \
    --per-class 80 --windows 10 --rounds 2000 --calibration 300
  "$PY" -u -m qkd_physics.loss_pilot --data-root "$ROOT/data_$seed" \
    --out "$ROOT/results_$seed" --epochs 60 --seed 11 "${OPTS[@]}"
  "$PY" -m qkd_physics.coverage --data-root "$ROOT/data_$seed" --out "$ROOT/coverage_$seed.csv"
done
"$PY" -m qkd_physics.loss_summary --out "$ROOT/initial" "$ROOT"/results_{731,732,733}
"$PY" -m qkd_physics.loss_summary --out "$ROOT/followup" "$ROOT"/results_{734,735,736}
echo "Results saved in $ROOT"
"$PY" -m qkd_physics.loss_summary --out "$ROOT/combined" "$ROOT"/results_{731,732,733,734,735,736}
