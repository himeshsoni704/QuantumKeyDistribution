#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
NEW=$PWD
OLD="$HOME/Documents/QKD-All-V5"
export QKD_PYTHON="$HOME/Documents/QuantumKeyDistribution/.venv-physics/bin/python"
export QKD_DATA_ROOT="$HOME/Documents/QuantumKeyDistribution/out_full_new"
export QKD_SUITE_ROOT="$HOME/Documents/qkd_three_v4"
DEST="$HOME/Documents/qkd_honest_v6"
exec 8>"$DEST.lock"
flock -n 8 || { echo "Another launch is active"; exit 1; }
"$QKD_PYTHON" -m unittest discover -s tests -p test_honest_v6.py
if [[ ! -f "$DEST/complete.json" ]]; then
    tmp=$(mktemp -d "$DEST.tmp.XXXXXX")
    "$QKD_PYTHON" honest_v6.py "$tmp/run"
    test ! -e "$DEST"
    mv -T "$tmp/run" "$DEST"
    rmdir "$tmp"
fi
cat "$DEST/summary.csv"
cd "$OLD"
test -f "$QKD_SUITE_ROOT/plan.json"
bash run_three.sh resume 8>&-
out=$(cat logs/latest_output.txt)
test -f "$out/ideal/complete.json" || { echo "Missing V5 ideal results"; exit 1; }
if [[ ! -f "$out/replay/complete.json" ]]; then
    if systemctl --user cat qkd-v5-recovery.timer >/dev/null 2>&1; then
        systemctl --user enable --now qkd-v5-recovery.timer
        systemctl --user start --no-block qkd-v5-recovery.service
    elif ! pgrep -u "$(id -u)" -f 'run_key_utility[.]sh|qkd_physics[.]key_utility' >/dev/null; then
        systemd-run --user --collect --unit=qkd-v5-replay-wait             --working-directory="$OLD" /bin/bash "$NEW/wait_v5.sh"             "$QKD_PYTHON" "$QKD_SUITE_ROOT" "$out"
    fi
elif [[ -f "$HOME/.config/systemd/user/qkd-v5-recovery.timer" ]] &&
     ! grep -q '"stage": "complete"' "$QKD_SUITE_ROOT/status.json"; then
    systemctl --user enable --now qkd-v5-recovery.timer
fi
bash run_three.sh status
echo "V5 output $out"
