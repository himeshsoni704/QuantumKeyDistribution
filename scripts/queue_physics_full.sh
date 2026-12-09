#!/usr/bin/env bash
# Sequential, idempotent workstation execution. Invoke AFTER installing extension
# from the supplied archive or versioned research branch. Never overwrites old runs.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
PY="$PWD/.venv/bin/python"
[[ -x "$PY" ]] || { echo "Missing virtualenv Python at $PY" >&2; exit 2; }
BASE="$PWD/out_qkd_physics_v2"
mkdir -p "$BASE/logs" "$BASE/status"
exec 9>"$BASE/.queue.lock"
flock -n 9 || { echo "Another physics queue is running" >&2; exit 3; }
MODE="${1:-pilot}"
[[ "$MODE" == 'pilot' || "$MODE" == 'full' ]] || { echo "Usage: $0 [pilot|full]" >&2; exit 2; }
MATRIX="$PWD/out_qkd_exhaustive_full"
MASTER_LOG="$PWD/qkd_exhaustive_logs/full-all.log"
export PYTHONUNBUFFERED=1

check_disk() {
  local free
  free="$(df -Pk . | awk 'NR==2 { print $4 }')"
  if ((free < 15728640)); then
    echo "Less than 15 GiB free disk: stopping safely; existing outputs remain." >&2
    exit 4
  fi
}

wait_for_matrix() {
  while [[ -f "$MATRIX/matrix.lock" ]]; do
    local pid
    pid="$(cat "$MATRIX/matrix.lock")"
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      echo "Main QKD matrix PID $pid still running: do not overlap training"
      sleep 120
    else
      echo "Main QKD matrix lock is stale or invalid; manual investigation required" >&2
      exit 5
    fi
  done
  if [[ ! -f "$MASTER_LOG" ]] || ! grep -q '^ALL CONFIGURED STAGES COMPLETED' "$MASTER_LOG"; then
    echo 'Main matrix completion marker absent; not scheduling next experiment' >&2
    exit 6
  fi
}

wait_for_other_gpu_jobs() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo 'nvidia-smi not available: refusing GPU run' >&2
    exit 7
  fi
  local pids
  while true; do
    # Only compute-process PIDs. GUI Xorg processes are not counted.
    pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' || true)"
    if [[ -z "$pids" ]]; then break; fi
    echo "Waiting for existing GPU compute PIDs: $(echo "$pids" | tr '\n' ' ')"
    sleep 120
  done
}

stage() {
  local name="$1"; shift
  local done="$BASE/status/$name.completed"
  if [[ -f "$done" ]]; then
    echo "REUSE completed $name"
    return 0
  fi
  check_disk
  wait_for_other_gpu_jobs
  echo "RUN $name — $(date -Is)"
  local start
  start="$(date -Is)"
  if "$@" >"$BASE/logs/$name.log" 2>&1; then
    printf '{"completed":true,"started":"%s","finished":"%s","log":"%s"}\n' \
      "$start" "$(date -Is)" "$BASE/logs/$name.log" >"$done.tmp"
    mv "$done.tmp" "$done"
    echo "COMPLETED $name"
  else
    echo "FAILED $name; inspect $BASE/logs/$name.log" >&2
    tail -40 "$BASE/logs/$name.log" >&2 || true
    exit 8
  fi
}

wait_for_matrix
stage unit_tests "$PY" -m pytest -q tests/test_qkd_physics_extension.py tests/test_qkd_physics_model.py tests/test_qkd_physics_theory.py
stage analytical_power "$PY" -m qkd_research.observability_theory --out "$BASE/theoretical"
stage diagnostics "$PY" -m qkd_research.diagnostics \
  --data-root out_full_new --out "$BASE/diagnostics" --shap
stage pooling "$PY" -m qkd_research.pooling \
  --data-root out_full_new --stage-root "$MATRIX" \
  --out "$BASE/pooling" --device cuda
stage honest_predictive "$PY" -m qkd_research.predictive \
  --data-root out_full_new --out "$BASE/predictive" --device cuda
stage multibranch_pilot "$PY" -m qkd_research.physics_benchmark \
  --data-root out_full_new --original-matrix "$MATRIX" --out "$BASE/multibranch_pilot" \
  --schemas common --regimes within zero_shot lopo joint \
  --ablations full mean_pool no_residual --seeds 0 \
  --budgets 0.01 0.10 1.0 --adaptations head_only adapter full \
  --epochs 12 --forecast-epochs 5 --few-shot-epochs 7 --bootstrap 100 \
  --device cuda
if [[ "$MODE" == 'full' ]]; then
  stage multibranch_complete "$PY" -m qkd_research.physics_benchmark \
    --data-root out_full_new --original-matrix "$MATRIX" --out "$BASE/multibranch_complete" \
    --schemas common common_support shared_observables \
    --regimes within zero_shot lopo joint \
    --ablations full mean_pool attention_pool no_residual no_private no_local \
    --seeds 0 1 2 3 4 --budgets 0.01 0.05 0.10 0.20 0.50 1.0 \
    --adaptations head_only adapter full --device cuda
  stage multibranch_native "$PY" -m qkd_research.physics_benchmark \
    --data-root out_full_new --original-matrix "$MATRIX" --out "$BASE/multibranch_native" \
    --schemas full specific --regimes within \
    --ablations full mean_pool attention_pool no_residual no_private no_local \
    --seeds 0 1 2 3 4 --device cuda
fi
stage "consolidated_report_${MODE}" "$PY" -m qkd_research.research_report \
  --matrix "$MATRIX" --physics "$BASE" --out "$BASE/report" --chart
printf 'ALL SELECTED PHYSICS EXTENSION STAGES COMPLETED\n'
