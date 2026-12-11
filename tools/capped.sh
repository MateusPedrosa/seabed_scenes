#!/usr/bin/env bash
# Run a command with a RAM limit, a time limit and the computer kept awake: a job that needs too much memory is
# stopped (exit code 137) instead of slowing down the whole computer.
#   MEM=32G TIMEOUT=7200 tools/capped.sh <command> [args...]
# The RAM limit and keep-awake need systemd; without it the command runs with the time limit only.
set -euo pipefail
MEM=${MEM:-32G}
TIMEOUT=${TIMEOUT:-7200}
cap=() awake=()
if systemd-run --user --scope --quiet true 2>/dev/null; then
    cap=(systemd-run --user --scope --quiet -p MemoryMax="$MEM" -p MemorySwapMax=0)
else
    echo "note: systemd-run is not available, so there is no RAM limit" >&2
fi
if systemd-inhibit --what=sleep:idle true 2>/dev/null; then
    awake=(systemd-inhibit --what=sleep:idle --why="seabed_scenes job")
fi
exec "${cap[@]}" "${awake[@]}" timeout "$TIMEOUT" "$@"
