#!/usr/bin/env bash
# Usage: bash scripts/run_exhaustive_qkd.sh pilot|full all|individual|pairwise|threeway
set -Eeuo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ "$#" -ne 2 ]]; then
  echo "Usage: bash scripts/run_exhaustive_qkd.sh pilot|full all|individual|pairwise|threeway"
  exit 2
fi
PROFILE="$1"
PHASE="$2"
case "$PROFILE" in pilot|full) ;; *) echo "Invalid profile"; exit 2;; esac
case "$PHASE" in all|individual|pairwise|threeway) ;; *) echo "Invalid phase"; exit 2;; esac
BRANCH="$(git branch --show-current)"
if [[ "$BRANCH" != "research/exhaustive-protocol-matrix-20261209" ]]; then
  echo "ERROR: switch to research/exhaustive-protocol-matrix-20261209, currently $BRANCH"
  exit 2
fi
if [[ -x "$ROOT/.venv/bin/python" ]]; then PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then PY="$(command -v python3)"
else echo "ERROR: activate or install Python 3"; exit 2; fi
DATA="$ROOT/out_full_new"
OUT="$ROOT/out_qkd_exhaustive_$PROFILE"
LOGDIR="$ROOT/qkd_exhaustive_logs"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/$PROFILE-$PHASE.log"
PIDFILE="$LOGDIR/$PROFILE-$PHASE.pid"
for p in bb84 bkm07 e91; do
  for name in arrays.npz config.json splits.json runs.csv; do
    test -f "$DATA/data/$p/$name" || { echo "ERROR: missing $DATA/data/$p/$name"; exit 2; }
  done
done
test -f "$DATA/data/feature_schema.json"
"$PY" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA unavailable to the selected Python environment"
print("CUDA:",torch.cuda.get_device_name(0),"Torch:",torch.__version__)
PY
nvidia-smi
FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')"
if [[ "$FREE_MIB" =~ ^[0-9]+$ ]] && (( FREE_MIB < 12000 )); then
  echo "ERROR: less than 12 GiB free GPU VRAM ($FREE_MIB MiB)."
  echo "Check other Python/GPU processes; do not kill them automatically."
  exit 2
fi
df -h "$ROOT"
"$PY" -m pytest -q \
  tests/test_cross_protocol_models.py tests/test_cross_protocol_runner.py \
  tests/test_exhaustive_matrix.py tests/test_transfer_study.py
"$PY" qkd_pipeline.py selftest
"$PY" -m qkd_cross_protocol.matrix plan --profile "$PROFILE" --phase "$PHASE" \
  --data-root "$DATA" --out-root "$OUT" --device cuda --threads 2
if [[ -f "$PIDFILE" ]]; then
  OLD="$(cat "$PIDFILE")"
  if [[ "$OLD" =~ ^[0-9]+$ ]] && kill -0 "$OLD" 2>/dev/null; then
    echo "ERROR: existing PID $OLD still running"; exit 2
  fi
fi
if [[ -e "$OUT/matrix.lock" ]]; then
  echo "ERROR: previous matrix.lock exists; inspect original PID before recovering."
  cat "$OUT/matrix.lock"
  exit 2
fi
nohup "$PY" -u -m qkd_cross_protocol.matrix run \
  --profile "$PROFILE" --phase "$PHASE" \
  --data-root "$DATA" --out-root "$OUT" --device cuda --threads 2 \
  > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDFILE"
echo "Started exhaustive QKD $PROFILE/$PHASE (PID=$PID)"
echo "Master log: $LOG"
echo "Results: $OUT"
echo "Monitor: tail -F '$LOG'"
echo "Stage logs: $OUT/logs/"
echo "Original training data and earlier output folders are untouched."
