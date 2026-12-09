#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo '=== Original QKD benchmark stage ==='
if [[ -f qkd_exhaustive_logs/full-all.log ]]; then
  grep -E '^\[[0-9]+/[0-9]+\] (RUN|REUSE|COMPLETED)|^ALL CONFIGURED STAGES COMPLETED' \
  qkd_exhaustive_logs/full-all.log | tail -9 || true
else
  echo 'Original launcher log not present in this worktree'
fi
echo '=== Protocol research v0.3 stages ==='
if [[ -d out_qkd_physics_v3/status ]]; then
  ls -l out_qkd_physics_v3/status/ || true
  for path in out_qkd_physics_v3/status/*missing.json; do
    [[ -f "$path" ]] && cat "$path" || true
  done
else echo 'Not started'; fi
echo '=== Recent training/checkpoints ==='
if [[ -d out_qkd_physics_v3 ]]; then
  find out_qkd_physics_v3 -name completion.json | wc -l
  find out_qkd_physics_v3 -name results.csv -printf '%TY-%Tm-%Td %TH:%TM %p\n' | sort -r | head -8
fi
echo '=== Compute / Disk ==='
ps -eo pid,etime,%cpu,args | grep -E 'qkd_cross_protocol.matrix|qkd_cross_protocol.runner|qkd_research\.' | grep -v grep || true
if command -v nvidia-smi >/dev/null; then nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv; fi
df -h .
