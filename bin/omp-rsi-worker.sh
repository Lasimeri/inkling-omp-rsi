#!/usr/bin/env bash
# Single-model Slot-1 live-VRAM inter-turn RSI worker for inkling-omp-rsi.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
daemon="$root/bin/omp-rsi-daemon"
live_dir="$root/runs/live"
port="${INKBLOT_OMP_PORT:-8200}"
export TMPDIR="$root/runs/tmp"

umask 077
ulimit -c 0
mkdir -p "$root/runs" "$TMPDIR" "$live_dir"
exec 9>"$root/runs/worker.lock"
flock -n 9 || exit 0

[[ -x "$daemon" ]] || { echo "Missing daemon at $daemon" > "$live_dir/worker.log"; exit 1; }

printf 'running\n' > "$live_dir/status"
touch "$live_dir/live_events.jsonl" "$live_dir/live_thought.stream"

"$daemon" \
  --port "$port" \
  --rsi-slot 1 \
  --work-dir "$live_dir" \
  --mirror-gguf "$root/models/Inkblot-2-mini-Q4_0.rsi-live.gguf" \
  --apply-delta-bin "$root/bin/gguf-apply-delta" \
  --scope "${RSI_SCOPE:-all}" \
  --effort "${RSI_EFFORT:-0.2}" \
  --max-gens "${RSI_MAX_GENS:-0}" \
  --rollouts "${RSI_ROLLOUTS:-3}" \
  --max-new-tokens "${RSI_MAX_NEW_TOKENS:-4096}" \
  --zo-steps "${RSI_ZO_STEPS:-5}" \
  --zo-eps "${RSI_ZO_EPS:-1.2e-2}" \
  --zo-lr "${RSI_ZO_LR:-2.0e-2}" \
  >> "$live_dir/worker.log" 2>&1 &
daemon_pid=$!
printf '%s\n' "$daemon_pid" > "$live_dir/worker.pid"

trap 'kill -TERM "$daemon_pid" 2>/dev/null || true; printf "interrupted\n" > "$live_dir/status"; exit 143' TERM INT
set +e
wait "$daemon_pid"
st=$?
set -e
printf 'exit=%s\n' "$st" > "$live_dir/status"
exit "$st"
