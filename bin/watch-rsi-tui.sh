#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
events="${1:-$root/runs/live/live_events.jsonl}"
exec "$root/bin/rsi-tui" --events "$events"
