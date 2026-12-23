#!/usr/bin/env bash
# Keep all legacy acquisitions read-only. A repeated command verifies and resumes.
set -euo pipefail
cd "$(dirname "$0")"
export QKD_PYTHON="${QKD_PYTHON:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
BASE="${1:?Pass a new absolute output path}"
MODE="${2:-pilot}"
DATA="${3:-$HOME/Documents/qkd_three_v4}"
[[ "$BASE" == /* ]] || { echo "Use an absolute output path"; exit 2; }
mkdir -p "$BASE"
exec 9>"$BASE/.suite.lock"
flock -n 9 || { echo "Another suite is running in $BASE"; exit 1; }
df -h "$BASE"
"$QKD_PYTHON" -m pytest -q tests/test_monitor_v7.py
"$QKD_PYTHON" -m pip freeze > "$BASE/environment-$(date +%Y%m%d-%H%M%S).txt"
run_study() {
    local name="$1"
    shift
    bash run_reliability_v7.sh --out "$BASE/$name" "$@"
    "$QKD_PYTHON" -m tools.v7_contrasts "$BASE/$name"
    echo "Finished $BASE/$name"
}
case "$MODE" in
  pilot) run_study smoke --quick --generate ;;
  replay)
    "$QKD_PYTHON" -c 'import xgboost'
    run_study smoke --quick --generate
    run_study replay --data "$DATA"/data_{841..845} ;;
  full)
    "$QKD_PYTHON" -c 'import xgboost'
    run_study smoke --quick --generate
    run_study independent --generate
    run_study shift --generate --shift ;;
  *) echo "Choose pilot, replay or full"; exit 2 ;;
esac
