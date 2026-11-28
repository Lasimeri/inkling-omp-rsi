# inkling-omp-rsi (Clean Single-Model Live-VRAM Inter-Turn RSI)

Self-contained working directory for running `Inkblot-2-mini-Q4_0.gguf` as a
**single GPU model** (`127.0.0.1:8200`, `2x 125K` (`128,000` tok/slot) `Q4_0` KV cache instances = `250K` (`256,000` tok) total,
`--ctx-size 256000 --parallel 2 --no-kv-unified --no-kv-offload --load-mode none`, 8 physical cores)
whose live weights are actively edited in VRAM between every OMP turn.

## Directory Layout

- `bin/omp-rsi-llama`: single-command cold-boot launcher (symlinked at `~/.local/bin/omp-rsi-llama` and `~/.local/bin/rsi-launch`).
- `bin/omp-rsi-worker.sh`, `bin/omp-rsi-daemon`: synchronized inter-turn Slot-1 Meta-Reasoning & live VRAM weight-editing daemon (`--scope all`: FP32 loop memory gates + MoE routers + residual queries + short convolutions; `48` quantized MoE experts strictly frozen).
- `bin/rsi-tui`, `bin/rsi-thought-tui`, `bin/rsi-weights-tui`, `bin/watch-rsi-*.sh`: all THREE TUIs written from scratch in pure Rust (`rustc -O --edition=2024 -D warnings`, zero `ratatui`, zero external crates, zero Python):
  1. **Control Monitor (`rsi-tui`)**: live `:8200` health, RTX 3090 Ti VRAM/load/W/C + RAM, `2x125K` KV state, inter-turn barrier & mistake counters, ZO loss sparkline, color-coded event feed.
  2. **Live Meta-Reasoning (`rsi-thought-tui`)**: `128 KiB` live SSE stream split into `RSI INTERNAL REASONING` and `FINAL META-SYNTHESIS OUTPUT` (up to `4,096` tok on Slot 1 GPU), `[k/j]` scrollback.
  3. **Live VRAM Weight-Diff & 24-Layer Map (`rsi-weights-tui`)**: live 24-layer architecture heatmap (`L00-L05` Prelude | `L06-L17` Looped Core x3 | `L18-L23` Postlude), subsystem delta breakdown (`Loop`, `Router`, `Res`, `Conv`, `48 MoE Experts 0.00%`), scrollable/filterable/sortable per-tensor diff table (`CUM dW%`, `TRI dW%`, `MAX|dW|`, heatbar).
- `bin/gguf-apply-delta`: offline `RSIDLT01` -> GGUF materializer.
- `bin/llama-server`: symlink to custom `/rsi`-enabled CUDA `llama-server`.
- `models/Inkblot-2-mini-Q4_0.gguf`: symlink to immutable Q4_0 checkpoint.
- `src/`: complete C++/Rust/C source + `src/build.sh`.
- `runs/`: `tmp/` (`TMPDIR`), `kv-slots/`, `live/` (`live_events.jsonl`, `live_thought.stream`, `weights_state.json`, `worker.log`, `accepted_genN.rsidelta`).

## How It Works

1. **Slot 0 (OMP):** Pinned exclusively to OMP with a dedicated `125K` (`128,000` tok) persistent `Q4_0` host-RAM KV cache instance (`--no-kv-unified --no-kv-offload`).
2. **Slot 1 (RSI):** Dedicated `125K` (`128,000` tok) `Q4_0` KV cache instance (`250K` total across both slots) for inter-turn RSI at full GPU speed (`4,096` max tokens, special boundary tokens preserved strictly on Slot 1 while Slot 0 stays clean for OpenAI chat).
3. **Inter-Turn Handoff & Live Weight Editing:** Every completed Slot 0 OMP turn arms the fail-closed barrier (`600s` ceiling), hands off to Slot 1 Meta-Reasoning + mistake detection + swap-invariant pairwise correctness judge (`Pass 1 vs Pass 2` and `Best RSI vs OMP Original`), runs monotonic antithetic `ZO-Regret-GSPO` (asymmetric Clip-Higher `0.20 / 0.28`) + `RePO` + `RMFT` directly on the FP32 loop-control, MoE-router, residual-query, and short-conv tensors in VRAM (`--scope all`, matching `rse_looper` `paper/main.pdf`), verifies `0%` drift across all `48` frozen MoE experts, commits accepted updates live in VRAM (`POST /rsi commit`), publishes per-tensor diff telemetry (`POST /rsi weights` + `weights_state.json`), clears Slot 1's temporary KV cells without touching Slot 0's `125K` KV instance, and releases Slot 0 (`turn_done`) so OMP's very next turn runs on the upgraded weights.
