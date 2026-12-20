#!/usr/bin/env bash
# Run from a clean checkout. A single fixed output root is also the resume key.
set -euo pipefail
cd "$(dirname "$0")"
PY="${QKD_PYTHON:-python3}"
ROOT="${QKD_SUITE_ROOT:-$HOME/Documents/qkd_three_v4}"
DATA="${QKD_DATA_ROOT:-$HOME/Documents/QuantumKeyDistribution/out_full_new}"
MODE="${1:-start}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
show() {
    echo "Output $ROOT"
    if [[ -f "$ROOT/suite.lock" ]]; then
        if flock -n "$ROOT/suite.lock" true; then echo "Supervisor idle"; else echo "Supervisor active"; fi
    fi
    for file in status v2 v3 v4 paired; do
        if [[ -f "$ROOT/$file.json" ]]; then
            echo "$file $(tr -d '\n' < "$ROOT/$file.json")"
        fi
    done
    for file in v2 v3 v4 paired suite; do
        if [[ -f "$ROOT/$file.log" ]]; then
            echo "--- $file"
            tail -n 3 "$ROOT/$file.log"
        fi
    done
}
if [[ "$MODE" == status ]]; then show; exit; fi
if [[ "$MODE" == logs ]]; then
    exec tail -n 5 -F "$ROOT"/{suite,v2,v3,v4,paired}.log
fi
EXTRA=()
case "$MODE" in
    start|resume) ;;
    smoke) EXTRA+=(--smoke) ;;
    *) echo 'Usage: bash run_three.sh start|resume|status|logs|smoke' >&2; exit 2 ;;
esac
if [[ "$MODE" == smoke && -z "${QKD_SUITE_ROOT:-}" ]]; then ROOT="${ROOT}_smoke"; fi
if [[ "$ROOT" != /* || "$DATA" != /* ]]; then echo "Use absolute paths" >&2; exit 2; fi
if [[ -f "$ROOT/suite.lock" ]] && ! flock -n "$ROOT/suite.lock" true; then
    echo "Already running. No second copy started."
    show
    exit
fi
command -v flock >/dev/null
command -v setsid >/dev/null
if [[ ! -f "$DATA/data/feature_schema.json" && ! -f "$DATA/feature_schema.json" ]]; then
    echo "Cannot find V2 data under $DATA. Set QKD_DATA_ROOT to the existing acquisition." >&2
    exit 2
fi
echo "Checking Python, data, space and study configuration..."
"$PY" -m qkd_physics.three_studies check "$ROOT" --data "$DATA" "${EXTRA[@]}"
if [[ -f "$ROOT/status.json" ]] && grep -q '"stage": "complete"' "$ROOT/status.json"; then
    echo "All studies already completed."
    show
    exit
fi
"$PY" -m pytest -q tests/test_evidence_v2.py tests/test_observation_law.py tests/test_reliability_gate.py
echo "Launching V2, V3 and V4"
CMD=("$PY" -u -m qkd_physics.three_studies supervise "$ROOT")
previous="$(cat "$ROOT/suite.pid" 2>/dev/null || true)"
# Prefer a transient user service where the workstation already enables lingering.
GPU_ENV=()
if [[ -v CUDA_VISIBLE_DEVICES ]]; then GPU_ENV+=(--setenv="CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"); fi
if command -v systemd-run >/dev/null && [[ "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null || true)" == yes ]] &&
    systemd-run --user --collect --unit="qkd-three-$$" --working-directory="$PWD" \
        --property="StandardOutput=append:$ROOT/suite.log" --property=StandardError=inherit \
        --setenv=OMP_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
        --setenv=NUMEXPR_NUM_THREADS=1 --setenv="PATH=$PATH" "${GPU_ENV[@]}" \
        "${CMD[@]}"; then
    echo "Started persistent user service for this login cycle."
else
    nohup setsid -f "${CMD[@]}" >> "$ROOT/suite.log" 2>&1 < /dev/null &
    echo "Started detached session. Host logout policy still applies."
fi
for i in {1..45}; do
    sleep 1
    if [[ -s "$ROOT/suite.pid" && "$(cat "$ROOT/suite.pid")" != "$previous" &&
          -s "$ROOT/v2.json" && -s "$ROOT/v3.json" && -s "$ROOT/v4.json" ]]; then
        sleep 5
        show
        if grep -q '"state": "failed"' "$ROOT"/{v2,v3,v4}.json; then
            echo "Check the failed worker log. One automatic retry is allowed." >&2
            exit 1
        fi
        exit
    fi
done
show
echo "Could not confirm startup. See $ROOT/suite.log" >&2
exit 1
