#!/usr/bin/env bash
set -euo pipefail
until [[ -f "$2/v3/full/combined/verified.json" && -f "$2/v4/combined/verified.json" ]]; do
    if flock -n "$2/suite.lock" true; then echo "Suite interrupted"; exit 1; fi
    sleep 60
done
[[ ! -f "$3/replay/complete.json" ]] || exit 0
tmp=$(mktemp -d "$3/replay-work.XXXXXX")
"$1" -m qkd_physics.key_utility --suite "$2" --out "$tmp/replay"
test -f "$tmp/replay/complete.json"
if [[ -e "$3/replay" ]]; then
    echo "Prior replay preserved. New result in $tmp/replay"
    exit 1
fi
mv -T "$tmp/replay" "$3/replay"
rmdir "$tmp"
