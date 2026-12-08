#!/usr/bin/env bash
# Start a QKD architecture experiment on the user's SSH workstation.
# This file NEVER modifies original generated datasets or historic results.
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MODE="${1:-}"
if [[ "$MODE" != "pilot" && "$MODE" != "full" ]]; then
  echo "Usage: bash scripts/run_cross_protocol_paper.sh pilot|full"
  exit 2
fi
BRANCH="$(git branch --show-current)"
if [[ "$BRANCH" != "research/cross-protocol-robust-20261207" ]]; then
  echo "WRONG BRANCH: $BRANCH"; exit 2
fi
if [[ -x .venv/bin/python ]]; then PY="$ROOT/.venv/bin/python";
elif command -v python3 >/dev/null 2>&1; then PY="$(command -v python3)";
else echo "ERROR: Python 3 unavailable. Activate your existing Python venv."; exit 2; fi
CFG="$ROOT/configs/cross_protocol_${MODE}.json"
DATA="${QKD_DATA_ROOT:-$ROOT/out_full_new}"
DATA="$(realpath "$DATA")"
OUT="$ROOT/out_crossproto_${MODE}_paper"
LOGDIR="$ROOT/crossproto_paper_logs"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/${MODE}.log"
PIDFILE="$LOGDIR/${MODE}.pid"
if [[ "$OUT" == "$DATA" || "$OUT" == "$DATA"/* || "$DATA" == "$OUT"/* ]]; then
  echo "ERROR: experiment outputs must not be inside original data"; exit 2
fi
for p in bb84 bkm07 e91; do
  for name in arrays.npz config.json splits.json runs.csv; do
    test -f "$DATA/data/$p/$name" || { echo "MISSING: $DATA/data/$p/$name"; exit 2; }
  done
done
test -f "$DATA/data/feature_schema.json" || { echo "MISSING feature_schema.json"; exit 2; }
"$PY" - <<'PY'
import torch
assert torch.cuda.is_available(), "No CUDA available in selected Python environment"
print("CUDA:", torch.cuda.get_device_name(0), "PyTorch:", torch.__version__)
PY
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi; fi
echo "--- Free disk space ---"
df -h "$ROOT"
echo "--- Running checks ---"
"$PY" -m pytest -q tests/test_cross_protocol_models.py tests/test_cross_protocol_runner.py
"$PY" -m unittest discover -s tests -p 'test_transfer_study.py' -v
"$PY" qkd_pipeline.py selftest
echo "--- Workload from original dataset ---"
"$PY" -m qkd_cross_protocol.runner plan --data-root "$DATA" --out "$OUT" --config "$CFG" --device cuda --threads 2
if [[ -f "$PIDFILE" ]]; then
  OLD="$(cat "$PIDFILE")"
  if [[ "$OLD" =~ ^[0-9]+$ ]] && kill -0 "$OLD" 2>/dev/null; then
    echo "ERROR: existing $MODE PID $OLD still running"; exit 2
  fi
fi
ARGS=(run --data-root "$DATA" --out "$OUT" --config "$CFG" --device cuda --threads 2)
if [[ -e "$OUT/manifest.json" ]]; then
  if [[ -f "$OUT/process.lock" ]]; then
    echo "ERROR: process.lock exists, inspect the original PID before resuming: $OUT/process.lock"
    exit 2
  fi
  ARGS+=(--resume)
elif [[ -d "$OUT" ]] && [[ -n "$(ls -A "$OUT")" ]]; then
  echo "ERROR: output exists without matching manifest: $OUT"; exit 2
fi
echo "--- Starting $MODE in background ---"
# The initial plan and tests ran synchronously above; the full model matrix runs via nohup.
nohup "$PY" -u -m qkd_cross_protocol.runner "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$PIDFILE"
echo "Started PID=$PID"
echo "Log: $LOG"
echo "Output: $OUT"
echo "Monitor: tail -F '$LOG'"
echo "Checkpoint count: find '$OUT' -name weights.pt | wc -l"
echo "Successful completion requires $OUT/completion.json, not merely a live PID."
