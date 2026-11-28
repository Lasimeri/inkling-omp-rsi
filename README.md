# inkling-omp-rsi (Frontier Every-Turn Neuron-Surgical Live-VRAM RSI)

Self-contained working directory for running `Inkblot-2-mini-Q4_0.gguf` as a
**single full-GPU model** (`127.0.0.1:8200`, **ALL `24/24` layers & ALL `48` MoE experts 100% on RTX 3090 Ti GPU** + **`2x 200K` (`204,800` tok/slot) = `400K` (`409,600` tok) unified `Q4_0` KV cache 100% resident in RTX 3090 Ti GDDR6X VRAM**, `--ctx-size 409600 --parallel 2 --kv-unified --cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on --batch-size 1024 --ubatch-size 512 --load-mode none`, 8 physical cores; **`2,018.3 tok/s` prompt prefill**, **`84.9 tok/s` decode**, `22,906 / 24,564 MiB` VRAM, `MMAP_GGUF_LINES=0`; set `INKBLOT_KV_MODE=unified-ram INKBLOT_OMP_CTX=1024000` for `1M` host-RAM KV)
whose live weights are actively fine-tuned in VRAM on **EVERY OMP turn** by the model itself from the regrets of its own mistakes and clean-turn self-play with zero external teacher, optionally steered at `0 MiB` VRAM by a parallel CPU `jevbase` System-One controller (`:8097`).

## Frontier Every-Turn Neuron-Surgical Regret-RSI Architecture

1. **Stage-1/Stage-2 Exact Causal Neuron Localization + Sparse `NS-EGGROLL-r4` + Diagonal Fisher EWC (`vendor/llama.cpp/tools/server/server-rsi.hpp`):**
   - Replaces noisy isotropic 36M-D probing with structured **rank-4 EGGROLL outer-product perturbations** (`U @ V^T / sqrt(r)`) across every 2D matrix (`ne1 > 1 && ne0 >= 16`) in the `300` editable FP32 tensors (`137.61 MiB`, `36.07M` params, `338,048` neurons) with a `1.25x` spectral prior on the `12` recurrent core layers (`L6..L17`).
   - `op="localize_neurons"` computes exact per-row causal gradient magnitudes and pins `hot_rows` to the top-K% most sensitive neurons (`~10-20%`), followed by `neuron_top_k` + `weight_top_k` sparsification, diagonal empirical Fisher EWC (`ewc_scale`), per-tensor momentum (`beta=0.65`), bold `1.0x`/`1.75x` line search, cumulative manifold ceiling (`max_cum_rel=0.30`), and instant `20 ms` 1-gen `rollback_gen` (mirrored to NVMe via `gguf-apply-delta --undo --in-place` under `flock`).
2. **Autoregressive Token-Surprise Credit Assignment + Reference KL Anchor (`score_logprob`):**
   - Computes exact completion `avg_logprob`, `hard_logprob` (mean of bottom-25% highest-NLL pivotal decision tokens), and Shannon `entropy` (bounded `[0.04..4.8]`) in one batched GPU pass.
   - Optimizes `eff_lp = 0.55 * avg_logprob + 0.45 * hard_logprob` with regret-normalized asymmetric Clip-Higher `GSPO` (`0.20 / 0.28`), pairwise `RePO`, `RMFT`, and exact reference KL anchor (`0.04 * (cur_eff_lp - ref_eff_lp)^2`).
3. **100% GPU-Resident `2x 200K` (`409,600` tok) Unified `Q4_0` KV + Parallel Zero-VRAM CPU `jevbase` Controller + `rsi_lock`/`rsi_unlock` Synchrony:**
   - Keeps ALL `24/24` layers, ALL `48` MoE experts, and BOTH `204,800`-token unified KV pools inside RTX 3090 Ti GDDR6X (`MMAP_GGUF_LINES=0`, **`2,018.3 tok/s` prompt**, **`84.9 tok/s` decode**).
   - Auto-starts CPU `jevbase serve` (`127.0.0.1:8097/v1/systemone`, `0 MiB` VRAM) and runs it concurrently with GPU generation (`0 ms` critical-path latency) to calibrate regret `rho` and subspace routing (`router_loop` / `core_reasoning` / `polish_sparse`).
   - `POST /rsi {"op":"rsi_lock"}` defers incoming Slot-0 OMP turns with fail-closed TTL + `dirtyVram` fail-closed `restore` guard while Slot 1 executes reasoning + neuron surgery + `48`-expert `0.000%`-drift audit + VRAM commit + 8-slot rolling NVMe ring buffer (`accepted_slot_0..7.rsidelta`, serialized via `flock`).
4. **Real-Time Paper-Trading Crypto RSI Benchmark & Dedicated Pure-Rust TUI (`bin/rsi-crypto-bench` + `bin/rsi-crypto-tui`):**
   - Zero real money! Streams live Kraken/Coinbase BTC/ETH/SOL ticks (`$10,000` paper portfolio), runs Slot-0 `LONG/SHORT/FLAT` decisions + parallel CPU `jevbase` regime routing + real-time horizon settlement + hindsight regret `rho` + live in-VRAM neuron-surgical `NS-EGGROLL-r4` weight updates on every tick.
   - Launch benchmark: `omp-rsi-llama --bench-crypto --ticks 60 --horizon 15 --fee-bps 0.8`
   - Launch dedicated pure-Rust trading TUI: `omp-rsi-llama --crypto-tui` (or `--plain` / `--oneshot`).
5. **Single-Window SSH-Native Unified Cockpit (`bin/omp-rsi-llama` + `bin/rsi-dashboard`):**
   - Pure Rust 2024 (`rustc -O --edition=2024 -D warnings`, zero `ratatui`, zero external crates) combining Control Monitor + Live Meta-Reasoning + 24-Layer VRAM Weight-Diff Heatmap (`[0] ALL`, `[1] MON`, `[2] RSI`, `[3] WGT`) with `JEV:CPU/OFF`, `N:xx% W:x.x% RB:x`, and `paper_trade` telemetry.
   - Auto-reattaches to live `omp` session inside isolated `tmux 3.8` (`TMUX_TMPDIR=runs/tmp`, zero `/tmp`, `F2` switch pane, `F3` zoom, `omp-rsi-llama -a` reattach, `--ls`, `--new`, `--kill-session`).

## Directory Layout

- `bin/omp-rsi-llama`: single-command cold-boot launcher (symlinked at `~/.local/bin/omp-rsi-llama` and `~/.local/bin/rsi-launch`).
- `omp-extension/rsi-extension.ts`: native in-OMP Every-Turn Neuron-Surgical Regret-RSI extension (`rsi_learn_and_commit`, `rsi_regrets`, `rsi_weights_status`, `/rsi [status|regrets|train|rollback|clear]`).
- `bin/rsi-dashboard`, `bin/watch-rsi-dashboard.sh`: unified pure-Rust SSH/Konsole Mission Control Dashboard.
- `bin/rsi-crypto-bench`, `bin/rsi-crypto-tui`: pure-Rust real-time paper-trading crypto RSI benchmark & live TUI (zero external crates, zero real money).
- `bin/gguf-apply-delta`: in-place `RSIDLT01` -> GGUF NVMe mirror patcher (`--in-place` and `--undo --in-place`, `fsync()`, immutable baseline `realpath()` guard).
- `bin/llama-server`: symlink to custom `/rsi`-enabled CUDA `llama-server`.
- `patches/`: `llama-cpp-rsi.patch` and `server-rsi.hpp`.
- `models/`: immutable symlink `Inkblot-2-mini-Q4_0.gguf` + writable live mirror `Inkblot-2-mini-Q4_0.rsi-live.gguf`.
- `src/`: complete C++/Rust/C sources + `src/build.sh`.
- `runs/`: `tmp/` (`TMPDIR` / `TMUX_TMPDIR`), `kv-slots/`, `gguf-mirror.lock`, `live/` (`live_events.jsonl`, `live_thought.stream`, `weights_state.json`, `regret_ledger.jsonl`, `accepted_slot_0..7.rsidelta`).
