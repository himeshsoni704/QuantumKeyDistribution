#!/usr/bin/env bash
# Protocol-specific physics research v0.3, SAFE against existing 40-stage matrix.
# CPU analytical controls run immediately; workstation GPU work queues only
# after original suite + any competing GPU compute jobs finish.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
PY="${QKD_PYTHON:-$PWD/.venv/bin/python}"
[[ -x "$PY" ]] || { echo "Missing Python $PY" >&2; exit 2; }
BASE="$PWD/out_qkd_physics_v3"
mkdir -p "$BASE/logs" "$BASE/status"
exec 9>"$BASE/.queue.lock"
flock -n 9 || { echo 'Another protocol physics queue is active' >&2; exit 3; }
MODE="${1:-pilot}"
[[ "$MODE" == 'pilot' || "$MODE" == 'full' ]] || { echo 'Usage: queue_protocol_v03.sh pilot|full' >&2; exit 2; }
export PYTHONUNBUFFERED=1

stage(){
    local name="$1"; shift
    local marker="$BASE/status/${name}.completed"
    if [[ -f "$marker" ]]; then echo "REUSE $name"; return; fi
    echo "START $name $(date -Is)" >&2
    if "$@" > "$BASE/logs/${name}.log" 2>&1; then
        printf '{"completed":true,"finished":"%s","name":"%s"}\n' \
            "$(date -Is)" "$name" > "${marker}.tmp"
        mv "${marker}.tmp" "$marker"
        echo "COMPLETED $name $(date -Is)" >&2
    else
        echo "FAILED $name; inspect $BASE/logs/${name}.log" >&2
        tail -35 "$BASE/logs/${name}.log" >&2 || true
        exit 4
    fi
}

check_disk(){
    local free_gib
    free_gib="$(df -Pk . | awk 'NR==2{printf "%.0f", $4/1048576}')"
    if (( free_gib < 15 )); then
        echo "Insufficient disk: ${free_gib} GiB free. Pausing without deleting checkpoints" >&2
        exit 5
    fi
}

wait_matrix(){
    local lock="out_qkd_exhaustive_full/matrix.lock"
    local log="qkd_exhaustive_logs/full-all.log"
    while [[ -f "$lock" ]]; do
        local pid
        pid="$(cat "$lock")"
        if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
            echo "Original QKD 40-stage matrix PID $pid still active; no competing GPU jobs" >&2
            sleep 120
        else
            echo "Main matrix lock appears stale; manual investigation required" >&2
            exit 6
        fi
    done
    [[ -f "$log" ]] && grep -q '^ALL CONFIGURED STAGES COMPLETED' "$log" || {
        echo "Original matrix completion not verified; refusing overlap" >&2; exit 7;
    }
}

wait_gpu(){
    command -v nvidia-smi >/dev/null || { echo 'No NVIDIA GPU detected'; exit 8; }
    while true; do
        local current
        current="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | \
             tr -d ' ' | grep -E '^[0-9]+$' || true)"
        [[ -z "$current" ]] && break
        echo "GPU already in use by compute processes: $current" >&2
        sleep 120
    done
}

gpu_stage(){ check_disk;wait_gpu;stage "$@"; }

# Safe CPU jobs may run before the original GPU benchmark finishes.
stage 'v3_tests' "$PY" -m pytest -q \
   tests/test_qkd_physics_extension.py tests/test_qkd_physics_model.py \
   tests/test_qkd_physics_theory.py tests/test_qkd_protocol_physics.py \
   tests/test_qkd_expanded_architectures.py
stage 'e91_identifiability_control' "$PY" -m qkd_research.e91_paired_study \
  --out "$BASE/toy_e91" --pairs 3000 --seeds 0 1 2 3 4
stage 'bb84_bkm07_matched_controls' "$PY" -m qkd_research.controlled_protocols \
  --out "$BASE/toy_bb84_bkm07" --pairs 3000 --seeds 0 1 2 3 4
stage 'e91_weak_temporal_control' "$PY" -m qkd_research.e91_temporal_study \
  --out "$BASE/toy_e91_weak_temporal" --pairs 700 --seeds 0 1 2 \
  --attack-min .003 --attack-max .035 --epochs 9 --device cpu

wait_matrix
check_disk
# Reuse v0.2 diagnostics and model outputs rather than mutate them.
gpu_stage 'actual_data_diagnostics' "$PY" -m qkd_research.diagnostics \
   --data-root out_full_new --out "$BASE/diagnostics" --shap
gpu_stage 'actual_data_frozen_pooling' "$PY" -m qkd_research.pooling \
   --data-root out_full_new --stage-root out_qkd_exhaustive_full \
   --out "$BASE/pooling" --device cuda
gpu_stage 'actual_data_honest_prediction' "$PY" -m qkd_research.predictive \
   --data-root out_full_new --out "$BASE/predictive" --device cuda

# The v0.2 multibranch has its own full experiment driver and resume.
gpu_stage 'multibranch_pilot' "$PY" -m qkd_research.physics_benchmark \
   --data-root out_full_new --original-matrix out_qkd_exhaustive_full \
   --out "$BASE/multibranch_pilot" --schemas common \
   --regimes within zero_shot lopo joint --ablations full mean_pool no_residual \
   --seeds 0 --budgets .01 .1 1.0 --adaptations head_only adapter full \
   --epochs 12 --forecast-epochs 5 --few-shot-epochs 7 --bootstrap 100 --device cuda

# Expanded published architecture candidates, first as a bounded pilot.
gpu_stage 'expanded_pilot' "$PY" -m qkd_research.expanded_architectures \
   --data-root out_full_new --original-matrix out_qkd_exhaustive_full \
   --out "$BASE/expanded_portable" --schemas common \
   --regimes within zero_shot lopo joint \
   --models logistic rf boosting svm isolation_forest mlp cnn1d resnet1d inceptiontime \
       lstm gru tcn transformer timesnet_tiny patchtst_tiny ae dae \
   --seeds 0 --epochs 12 --few-shot-epochs 6 --max-jobs 8 --device cuda

if [[ "$MODE" == 'full' ]]; then
  # The same output root resumes already completed pilot jobs, without
  # modifying the benchmark's code/data/config identity.
  gpu_stage 'expanded_portable_full' "$PY" -m qkd_research.expanded_architectures \
      --data-root out_full_new --original-matrix out_qkd_exhaustive_full \
      --out "$BASE/expanded_portable_full" \
      --schemas common common_support shared_observables \
      --regimes within zero_shot lopo joint --seeds 0 1 2 3 4 --bootstrap 1000 \
      --models logistic rf boosting svm isolation_forest mlp cnn1d resnet1d inceptiontime \
       lstm gru tcn transformer timesnet_tiny patchtst_tiny ae dae --device cuda
  gpu_stage 'expanded_native_full' "$PY" -m qkd_research.expanded_architectures \
      --data-root out_full_new --original-matrix out_qkd_exhaustive_full \
      --out "$BASE/expanded_native_full" \
      --schemas full specific --regimes within --seeds 0 1 2 3 4 \
      --e91-physics-loss-weight .1 --bootstrap 1000 \
      --models logistic rf boosting svm isolation_forest mlp cnn1d resnet1d inceptiontime \
       lstm gru tcn transformer timesnet_tiny patchtst_tiny ae dae --device cuda
  # Exact ROCKET implementations use aeon and run when installed in the Python env.
  if "$PY" -c 'from aeon.classification.convolution_based import MiniRocketClassifier, MultiRocketClassifier' >/dev/null 2>&1; then
    gpu_stage 'minirocket_multirocket_portable' "$PY" -m qkd_research.expanded_architectures \
        --data-root out_full_new --original-matrix out_qkd_exhaustive_full \
        --out "$BASE/rocket_portable" \
        --schemas common common_support shared_observables \
        --regimes within zero_shot lopo joint --seeds 0 1 2 3 4 \
        --models minirocket multirocket --budgets --device cpu
    gpu_stage 'minirocket_multirocket_native' "$PY" -m qkd_research.expanded_architectures \
        --data-root out_full_new --original-matrix out_qkd_exhaustive_full \
        --out "$BASE/rocket_native" --schemas full specific --regimes within \
        --seeds 0 1 2 3 4 --models minirocket multirocket --budgets --device cpu
  else
    echo 'SKIPPED aeon MiniRocket/MultiRocket: compatible aeon not installed; no substitute results invented' >&2
    printf '{"completed":false,"status":"dependency_missing","dependency":"aeon>=1.6"}\n' \
       > "$BASE/status/rocket_dependency_missing.json"
  fi
fi
stage 'report' "$PY" -m qkd_research.research_report \
  --matrix out_qkd_exhaustive_full --physics "$BASE" --out "$BASE/report" --chart
printf 'ALL AVAILABLE V3 QUEUE STAGES COMPLETE\n'
