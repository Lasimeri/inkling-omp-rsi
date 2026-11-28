#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
stream="${1:-$root/runs/live/live_thought.stream}"
exec "$root/bin/rsi-thought-tui" --stream "$stream"
