#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
live_dir="${1:-$root/runs/live}"
port="${INKBLOT_OMP_PORT:-8200}"
exec "$root/bin/rsi-dashboard" --live-dir "$live_dir" --port "$port"
