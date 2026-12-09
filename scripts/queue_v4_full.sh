#!/usr/bin/env bash
# Execute from the PHYSICS WORKTREE after the original full 40-stage benchmark.
# This script never changes or kills the running historical experiment.
set -Eeuo pipefail
ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
ORIGINAL="${ORIGINAL_QKD_REPO:-$HOME/Documents/QuantumKeyDistribution}"
MATRIX_LOG="${ORIGINAL}/qkd_exhaustive_logs/full-all.log"
OUT="${ROOT}/out_physics_v4"
mkdir -p "$OUT"
exec 9>"$OUT/queue.lock"
if ! flock -n 9; then
  echo "Another v4 queue owns $OUT/queue.lock" >&2; exit 12
fi
if [[ ! -f "$MATRIX_LOG" ]] || ! grep -q 'ALL CONFIGURED STAGES COMPLETED' "$MATRIX_LOG"; then
  echo "Historical matrix has not reported successful completion. Not starting a competing run." >&2
  echo "Check: $MATRIX_LOG" >&2
  exit 13
fi
if pgrep -fa 'qkd_cross_protocol[.]matrix run|qkd_cross_protocol[.]runner run' >/dev/null; then
  echo "QKD benchmark processes appear active; refusing overlap." >&2;exit 14
fi
space_kib=$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')
if (( space_kib < 15*1024*1024 )); then
  echo "Refusing to generate while free disk is under 15 GiB" >&2;exit 15
fi
# Check for *all* CUDA compute users, not only the historical QKD processes.
# This includes other GPU research runs launched from the same workstation.
if command -v nvidia-smi >/dev/null 2>&1; then
  if nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -Eq '^[[:space:]]*[0-9]+[[:space:]]*$'; then
    echo 'Other CUDA compute process active; refusing to compete for GPU.' >&2; exit 17
  fi
fi
PY="${PYTHON_QKD:-$ORIGINAL/.venv/bin/python}"
if [[ ! -x "$PY" ]];then
  echo "Specify PYTHON_QKD or activate a working virtual environment" >&2;exit 16
fi
cd "$ROOT"
"$PY" -m pytest -q tests/test_physics_v4.py
"$PY" -m qkd_research.reference_validation_v4 --out "$OUT/reference" --seeds 0 1 2 3 4
"$PY" -m qkd_research.dataset_v4 --out "$OUT/full" --pairs 2000 --windows 50 --opportunities 2000 --seeds 0 1 2 3 4
"$PY" -m qkd_research.pilot_v4 --data "$OUT/full" --out "$OUT/classical_full" --seeds 0 1 2 3 4 --skip-neural --skip-importance --skip-shap
"$PY" -m qkd_research.shap_v4 --data "$OUT/full" --out "$OUT/shap" --seed 0
"$PY" -m qkd_research.pilot_v4 --data "$OUT/full" --out "$OUT/gru_physics_full" --seeds 0 1 2 3 4 --skip-importance --skip-shap --neural-epochs 100
"$PY" -m qkd_research.plot_v4 --results "$OUT/classical_full" --out "$OUT/figures"
# Full architecture experiment on the independent *synthetic* count datasets.
# Resumes individual completed fits, refusing changed code or data identities.
bash scripts/run_v4_architectures.sh full
if "$PY" -c 'import aeon; from aeon.classification.convolution_based import MiniRocketClassifier, MultiRocketClassifier' >/dev/null 2>&1; then
  bash scripts/run_v4_architectures.sh full --rockets
else
  printf '%s\n' 'MiniRocket/MultiRocket not executed: official aeon dependency absent.' \
    > "$OUT/UNAVAILABLE_AEON.txt"
fi
printf '%s\n' 'PHYSICS V4: dataset, classical, SHAP, GRU pilot, and native-architecture run finished.'
printf '%s\n' 'Still NOT included: verified external optical data, complete simulator fidelity, or cross-protocol LOPO/few-shot matrix.'
printf '%s\n' 'Remaining external validations and extensive cross-protocol canonical architecture matrix are NOT part of this queue.'
