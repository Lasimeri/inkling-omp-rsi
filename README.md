# inkling-omp-rsi (Clean Single-Model Live-VRAM Inter-Turn RSI)

Self-contained working directory for running `Inkblot-2-mini-Q4_0.gguf` as a
**single GPU model** (`127.0.0.1:8200`, `2x 125K` (`128,000` tok/slot) `Q4_0` KV cache instances = `250K` (`256,000` tok) total,
`--ctx-size 256000 --parallel 2 --no-kv-unified --no-kv-offload --load-mode none`, 8 physical cores)
whose live weights are actively edited in VRAM between every OMP turn.

## Directory Layout

- `bin/omp-rsi-llama`: single-command cold-boot launcher (symlinked at `~/.local/bin/omp-rsi-llama` and `~/.local/bin/rsi-launch`).
- `omp-extension/rsi-extension.ts`: native in-OMP v19.2.1 RSI extension loaded directly via `-e` (replaces blind detached text-only stage): captures real tool execution outcomes (`tool_result`, `turn_end`, `agent_end`), registers first-class `rsi_learn_and_commit` and `rsi_weights_status` tools + `/rsi` command, runs 5-step RMS-scaled antithetic ZO-Regret-GSPO + RePO + RMFT on `:8200/rsi` (Slot 1, `300` FP32 tensors = `137.61 MiB`, `48` MoE experts frozen `0%` drift), commits live in VRAM, and mirrors to NVMe **asynchronously** via a serialized `nice -n 19 ionice -c 3` queue (`bin/gguf-apply-delta --in-place`).
- `bin/rsi-dashboard`, `bin/watch-rsi-dashboard.sh`: unified aspect-ratio-dynamic pure-Rust `konsole` Mission Control Dashboard (`rustc -O --edition=2024 -D warnings`, zero `ratatui`, zero external crates) combining Control Monitor + Live Meta-Reasoning + Live 24-Layer VRAM Weight-Diff Map (`[0]` All-in-One, `[1]` Monitor, `[2]` Reasoning, `[3]` Weights).
- `bin/omp-rsi-worker.sh`, `bin/omp-rsi-daemon`: optional legacy detached daemon (`RSI_DETACHED_DAEMON=1`).
- `bin/gguf-apply-delta`: offline `RSIDLT01` -> GGUF materializer.
- `bin/llama-server`: symlink to custom `/rsi`-enabled CUDA `llama-server`.
- `models/Inkblot-2-mini-Q4_0.gguf`: symlink to immutable Q4_0 checkpoint.
- `src/`: complete C++/Rust/C source + `src/build.sh`.
- `runs/`: `tmp/` (`TMPDIR`), `kv-slots/`, `live/` (`live_events.jsonl`, `live_thought.stream`, `weights_state.json`, `worker.log`, `accepted_genN.rsidelta`).

## How It Works

1. **Slot 0 (OMP):** Pinned exclusively to OMP with a dedicated `125K` (`128,000` tok) persistent `Q4_0` host-RAM KV cache instance (`--no-kv-unified --no-kv-offload`).
2. **Slot 1 (RSI):** Dedicated `125K` (`128,000` tok) `Q4_0` KV cache instance (`250K` total across both slots) for inter-turn RSI at full GPU speed (`4,096` max tokens, special boundary tokens preserved strictly on Slot 1 while Slot 0 stays clean for OpenAI chat).
3. **Inter-Turn Handoff & Live Weight Editing:** Every completed Slot 0 OMP turn arms the fail-closed barrier (`600s` ceiling), hands off to Slot 1 Meta-Reasoning + mistake detection + swap-invariant pairwise correctness judge (`Pass 1 vs Pass 2` and `Best RSI vs OMP Original`), runs monotonic antithetic `ZO-Regret-GSPO` (asymmetric Clip-Higher `0.20 / 0.28`) + `RePO` + `RMFT` directly on the FP32 loop-control, MoE-router, residual-query, and short-conv tensors in VRAM (`--scope all`, matching `rse_looper` `paper/main.pdf`), verifies `0%` drift across all `48` frozen MoE experts, commits accepted updates live in VRAM (`POST /rsi commit`), publishes per-tensor diff telemetry (`POST /rsi weights` + `weights_state.json`), clears Slot 1's temporary KV cells without touching Slot 0's `125K` KV instance, and releases Slot 0 (`turn_done`) so OMP's very next turn runs on the upgraded weights.
