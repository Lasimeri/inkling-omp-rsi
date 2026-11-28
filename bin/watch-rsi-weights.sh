#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
weights="${1:-$root/runs/live/weights_state.json}"
port="${INKBLOT_OMP_PORT:-8200}"
exec "$root/bin/rsi-weights-tui" --weights "$weights" --port "$port"
