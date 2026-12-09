#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
BASE=out_qkd_physics_v2
printf '\n--- MAIN QKD BENCHMARK ---\n'
grep -E 'RUN |COMPLETED |REUSE |FAILED |ALL CONFIGURED' qkd_exhaustive_logs/full-all.log 2>/dev/null | tail -5 || :
printf '\n--- PHYSICS EXTENSION QUEUE ---\n'
pgrep -af 'queue_physics_full|qkd_research\.(physics_benchmark|pooling|predictive|diagnostics)' || :
printf '\n--- FINISHED WORKSTATION STAGES ---\n'
find "$BASE/status" -maxdepth 1 -name '*.completed' -printf '%f\n' 2>/dev/null | sort
printf '\n--- NEW MODEL JOB CHECKPOINTS ---\n'
for dir in "$BASE/multibranch_pilot" "$BASE/multibranch_complete" "$BASE/multibranch_native"; do
  [[ -d "$dir" ]] || continue
  printf '%s: completed=' "$dir"
  find "$dir" -name completion.json | wc -l
  printf '  source fits='
  find "$dir" -name source_weights.pt | wc -l
  printf '  few-shot fits='
  find "$dir" -path '*/adapt/*' -name weights.pt | wc -l
  printf '\n'
done
printf '\n--- LOG TAIL / STORAGE ---\n'
find "$BASE/logs" -name '*.log' -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort -r | head -7
[[ -d "$BASE" ]] && du -sh "$BASE" || :
df -h .
