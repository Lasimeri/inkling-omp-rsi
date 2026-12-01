#!/usr/bin/env bash
set -uo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
live_dir="${1:-$root/runs/live}"
port="${2:-${INKBLOT_OMP_PORT:-8200}}"

# Keep the companion RSI dashboard pane resilient across window resizes or transient errors:
# exit cleanly only on intentional exit (0) or closed TTY; auto-respawn on unexpected non-zero exit.
while true; do
  "$root/bin/rsi-dashboard" --live-dir "$live_dir" --port "$port"
  rc=$?
  if (( rc == 0 )) || [[ ! -t 0 ]]; then
    exit "$rc"
  fi
  sleep 0.25
done
