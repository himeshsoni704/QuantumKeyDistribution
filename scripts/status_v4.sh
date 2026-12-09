#!/usr/bin/env bash
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
OUT="$ROOT/out_physics_v4"
printf '=== v4 OUTPUTS ===\n'
for path in "$OUT/full" "$OUT/classical_full/summary.csv" "$OUT/shap/shap_validation.csv" "$OUT/gru_physics_full/summary.csv";do
  if [[ -e "$path" ]];then du -sh "$path";else printf 'PENDING %s\n' "$path";fi
done
printf '\n=== DISK ===\n';df -h "$ROOT"
printf '\n=== ACTIVE QKD ===\n';pgrep -fa 'qkd_cross_protocol.matrix|qkd_research.dataset_v4|qkd_research.pilot_v4' || true
