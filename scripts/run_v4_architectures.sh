#!/usr/bin/env bash
# Resume-safe sequential within-protocol architecture benchmark of the NEW synthetic v4 dataset.
# Does NOT replace the historical 40-stage matrix or simulate cross-protocol portability.
set -Eeuo pipefail
MODE="${1:-pilot}"
EXTRA="${2:-}"
[[ "$MODE" == "pilot" || "$MODE" == "full" ]] || { echo 'Usage: run_v4_architectures.sh pilot|full [--rockets]' >&2; exit 2; }
[[ -z "$EXTRA" || "$EXTRA" == '--rockets' ]] || { echo 'Unknown option' >&2;exit 2; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
ORIGINAL="${ORIGINAL_QKD_REPO:-$HOME/Documents/QuantumKeyDistribution}"
PY="${PYTHON_QKD:-$ORIGINAL/.venv/bin/python}"
[[ -x "$PY" ]] || { echo "Python not executable: $PY" >&2; exit 3; }
cd "$ROOT"
if [[ "$MODE" == full ]]; then
    BASE="$ROOT/out_physics_v4/full"
    DEVICE=cuda
    SEEDS=(0 1 2 3 4)
    EPOCHS=100
    LOG="$ORIGINAL/qkd_exhaustive_logs/full-all.log"
    if [[ ! -f "$LOG" ]] || ! grep -q 'ALL CONFIGURED STAGES COMPLETED' "$LOG"; then
        echo 'Original 40-stage matrix not confirmed complete: refusing concurrent GPU run.' >&2
        exit 10
    fi
    if pgrep -fa 'qkd_cross_protocol[.]matrix run|qkd_cross_protocol[.]runner run' >/dev/null; then
        echo 'Existing QKD training process detected; refusing overlap.' >&2; exit 11
    fi
    FREE=$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')
    (( FREE > 15*1024*1024 )) || { echo 'Less than 15 GiB free' >&2;exit 12; }
    [[ -f "$BASE/seed04/e91/manifest.json" ]] || { echo "Full versioned dataset not generated: $BASE" >&2; exit 13; }
    # Respect other compute users, including concurrent computer-vision GPU jobs.
    # Abort, do not silently contend with a running GPU process or stop that job.
    if command -v nvidia-smi >/dev/null 2>&1; then
        if nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -Eq '^[[:space:]]*[0-9]+[[:space:]]*$'; then
            echo 'GPU compute job already active; refusing to start overlapping benchmark.' >&2
            exit 17
        fi
    fi
else
    BASE="$ROOT/results/pilot"
    DEVICE=cpu
    SEEDS=(0)
    EPOCHS=6
fi
MODELS=(mlp cnn1d resnet1d inceptiontime lstm gru tcn transformer timesnet_tiny patchtst_tiny ae dae)
if [[ "$EXTRA" == '--rockets' ]]; then
    MODELS=(minirocket multirocket)
    "$PY" -c 'import aeon; from aeon.classification.convolution_based import MiniRocketClassifier,MultiRocketClassifier' || {
        echo 'Official aeon MiniRocket and MultiRocket unavailable; install aeon without overwriting old training environment' >&2
        exit 15
    }
fi
LABEL="${MODE}_$( [[ -z "$EXTRA" ]] && echo neural || echo rocket )"
OUT="$ROOT/out_physics_v4/architectures_$LABEL"
mkdir -p "$OUT"
exec 9>"$OUT/scheduler.lock"
flock -n 9 || { echo 'Duplicate schedule already running' >&2;exit 14; }
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
"$PY" -m pytest -q tests/test_physics_v4.py tests/test_architecture_matrix_v4.py
"$PY" -u -m qkd_research.architecture_matrix_v4 \
    --data "$BASE" --out "$OUT" --seeds "${SEEDS[@]}" \
    --protocols bb84 bkm07 e91 --epochs "$EPOCHS" \
    --input-schemas rates rates_plus_support \
    --models "${MODELS[@]}" --device "$DEVICE"
echo "Complete: $OUT/results.csv (synthetic within-protocol training only)"
