#!/usr/bin/env bash
# Usage: bash run_key_utility.sh FRESH_OUTPUT [V4_SUITE [--wait]]
set -euo pipefail
cd "$(dirname "$0")"
PY="${QKD_PYTHON:-python3}"
OUT="${1:?Pass a new absolute output path}"
SUITE="${2:-}"
[[ "$OUT" = /* && ( -z "$SUITE" || "$SUITE" = /* ) ]] || { echo "Use absolute paths" >&2; exit 2; }
[[ $# -le 3 && ( $# -lt 3 || "$3" == --wait ) ]] || exit 2
if [[ -n "$SUITE" ]]; then
    test -f "$SUITE/plan.json" || { echo "Missing V4 suite plan" >&2; exit 2; }
    case "$(realpath -m "$OUT")/" in
        "$(realpath "$SUITE")/"*) echo "Keep utility outputs separate from V4" >&2; exit 2;;
    esac
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$OUT"
"$PY" -m pytest -q tests/test_key_utility.py
"$PY" -u -m qkd_physics.ideal_key_pilot --out "$OUT/ideal"
if [[ -n "$SUITE" ]]; then
    if [[ "${3:-}" == --wait ]]; then
        echo "Waiting for V3 and V4 full results. V2 need not finish."
        while [[ ! -f "$SUITE/v3/full/combined/verified.json" || ! -f "$SUITE/v4/combined/verified.json" ]]; do
            if [[ ! -f "$SUITE/suite.lock" ]] || flock -n "$SUITE/suite.lock" true; then
                echo "Suite idle or interrupted. Resume V4 and use the replay command in the guide." >&2
                exit 1
            fi
            sleep 60
        done
    fi
    "$PY" -u -m qkd_physics.key_utility --suite "$SUITE" --out "$OUT/replay"
fi
echo "Finished. See $OUT"
