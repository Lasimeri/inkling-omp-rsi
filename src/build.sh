#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TMPDIR="$root/runs/tmp"
mkdir -p "$TMPDIR" "$root/bin"

g++ -O3 -std=c++17 -Wall -Wextra -Werror \
  -I/media/1TB-NVMe/RSI-Inkling/vendor/llama.cpp/vendor \
  "$root/src/omp_rsi_daemon.cpp" \
  -o "$root/bin/omp-rsi-daemon"

rustc -O --edition=2024 -D warnings "$root/src/rsi_dashboard.rs"    -o "$root/bin/rsi-dashboard"
rustc -O --edition=2024 -D warnings "$root/src/rsi_tui.rs"          -o "$root/bin/rsi-tui"
rustc -O --edition=2024 -D warnings "$root/src/rsi_thought_tui.rs"  -o "$root/bin/rsi-thought-tui"
rustc -O --edition=2024 -D warnings "$root/src/rsi_weights_tui.rs"  -o "$root/bin/rsi-weights-tui"
rustc -O --edition=2024 -D warnings "$root/src/rsi_crypto_bench.rs" -o "$root/bin/rsi-crypto-bench"
rustc -O --edition=2024 -D warnings "$root/src/rsi_crypto_tui.rs"   -o "$root/bin/rsi-crypto-tui"

tcc -Wall -Werror "$root/src/gguf_apply_delta.c" -lm -o "$root/bin/gguf-apply-delta"

echo "BUILT inkling-omp-rsi: omp-rsi-daemon, unified rsi-dashboard + 3 standalone pure-Rust TUIs (zero ratatui), rsi-crypto-bench, rsi-crypto-tui, gguf-apply-delta (0 warnings, 0 errors)"
