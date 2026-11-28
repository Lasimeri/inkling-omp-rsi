# inkling-omp-rsi (Frontier Autoregressive Regret-Driven Live-VRAM RSI)

Self-contained working directory for running `Inkblot-2-mini-Q4_0.gguf` as a
**single full-GPU model** (`127.0.0.1:8200`, `24/24` GPU layers + **`2x 115K` (`115,200` tok/slot) = `230K` (`230,400` tok) `Q4_0` KV cache 100% resident in RTX 3090 Ti GDDR6X VRAM**, `--ctx-size 230400 --parallel 2 --no-kv-unified --cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on --load-mode none`, 8 physical cores)
whose live weights are actively fine-tuned in VRAM by the model itself from the regrets of its own mistakes with zero external teacher.

## Frontier Autoregressive Regret-RSI Architecture

1. **EGGROLL Low-Rank Matrix Perturbations + Per-Tensor Momentum (`vendor/llama.cpp/tools/server/server-rsi.hpp`):**
   - Replaces noisy isotropic 36M-D Rademacher probing with structured **rank-4 outer-product perturbations** (`U @ V^T / sqrt(r)`) across every 2D matrix (`ne1 > 1 && ne0 >= 16`) in the `300` editable FP32 tensors (`137.61 MiB`, `36.07M` params: `156` loop gates, `48` MoE routers, `48` residual queries, `48` short convs) with a `1.25x` spectral prior on the `12` recurrent looped core layers (`L6..L17`).
   - Variance-reduced antithetic population updates (`perturb_pop` preview + strictly monotonic `apply_pop` commit) with per-tensor momentum (`beta = 0.65`, cross-generation damping `0.5x`) and per-tensor L2 trust-region ball (`max_rel = 0.05`).
2. **Autoregressive Token-Surprise Credit Assignment + Reference KL Anchor (`score_logprob`):**
   - Computes exact completion `avg_logprob`, `hard_logprob` (mean of bottom-25% highest-NLL pivotal decision tokens), and Shannon `entropy` in one batched GPU pass.
   - Optimizes `eff_lp = 0.55 * avg_logprob + 0.45 * hard_logprob` with regret-normalized asymmetric Clip-Higher `GSPO` (`0.20 / 0.28`), pairwise `RePO`, `RMFT`, and an exact reference KL anchor (`0.04 * (cur_eff_lp - ref_eff_lp)^2`) to prevent policy collapse across compounding generations.
3. **100% GPU-Resident `2x 115K` (`230,400` tok) `Q4_0` KV Cache + Server-Side `rsi_lock`/`rsi_unlock` Synchrony:**
   - Eliminates `--no-kv-offload` PCIe KV thrashing AND Slot-0/Slot-1 concurrency races: full `24/24` GPU layers + 100% of all `48` MoE experts + both `115,200`-token `Q4_0` slots reside in GDDR6X VRAM (`MMAP_GGUF_LINES = 0`).
   - `POST /rsi {"op":"rsi_lock"}` defers incoming Slot-0 OMP tasks with a fail-closed auto-TTL while Slot-1 runs 3-loop reasoning (`88.4 - 94.5 tok/s`) + `EGGROLL-r4x3` + `audit` + `commit`, then `rsi_unlock` releases Slot 0 onto the upgraded weights (`11/11` lockstep completions, `9/9` compounding VRAM + async NVMe commits, `0` false read regrets, max takeover `13.79s`).
4. **Immediate Turn-1 Failure Takeover + Persistent Regret Ledger + Mastery Consolidation (`omp-extension/rsi-extension.ts`):**
   - Native in-OMP v19.2.1 extension (`omp -e`) captures real tool errors, pre-execution tool policy blocks (`turn_end.toolResults`), and cross-turn user corrections into `runs/live/regret_ledger.jsonl` with repeat-escalated counterfactual regret `rho`.
   - Takes over immediately on Turn 1 inside `turn_end` (3-loop failure audit -> counterfactual first-try -> regret synthesis -> `EGGROLL-r4x3` population ZO -> `48`-expert `0.000%`-drift audit -> VRAM commit -> `turn_release` in **`15.4s`**, zero hook timeouts), mirrors asynchronously to `models/Inkblot-2-mini-Q4_0.rsi-live.gguf` via `nice -n 19 ionice -c 3 bin/gguf-apply-delta --in-place` (`fsync()` + immutable baseline `realpath()` guard), and tracks autoregressive first-try mastery (`mastery_confirmed`) on subsequent clean executions.
5. **Single-Window SSH-Native Unified Cockpit (`bin/omp-rsi-llama` + `bin/rsi-dashboard`):**
   - Pure Rust 2024 (`rustc -O --edition=2024 -D warnings`, zero `ratatui`, zero external crates) combining Control Monitor + Live Meta-Reasoning + 24-Layer VRAM Weight-Diff Heatmap (`[0] ALL`, `[1] MON`, `[2] RSI`, `[3] WGT`).
   - Launched automatically side-by-side (or stacked on narrow terminals) with `omp` inside **ONE single terminal window** via isolated `tmux 3.8` (`TMUX_TMPDIR=runs/tmp`, zero `/tmp`, works natively over **SSH** and local terminals alike: `F2` switch pane, `F3` zoom, click/drag divider, `Ctrl-b d` detach, `omp-rsi-llama --attach` / `-a` to reattach, `omp-rsi-llama --ls` to list sessions, auto-closes cleanly when `omp` exits; set `RSI_SINGLE_WINDOW=0` for legacy separate Konsole window).

## Directory Layout

- `bin/omp-rsi-llama`: single-command cold-boot launcher (symlinked at `~/.local/bin/omp-rsi-llama` and `~/.local/bin/rsi-launch`).
- `omp-extension/rsi-extension.ts`: native in-OMP Frontier EGGROLL Regret-RSI extension (`rsi_learn_and_commit`, `rsi_regrets`, `rsi_weights_status`, `/rsi`).
- `bin/rsi-dashboard`, `bin/watch-rsi-dashboard.sh`: unified pure-Rust Konsole Mission Control Dashboard.
- `bin/gguf-apply-delta`: in-place `RSIDLT01` -> GGUF NVMe mirror patcher with `fsync()` and immutable baseline guard.
- `bin/llama-server`: symlink to custom `/rsi`-enabled CUDA `llama-server`.
- `patches/`: `llama-cpp-rsi.patch` and `server-rsi.hpp`.
- `models/`: immutable symlink `Inkblot-2-mini-Q4_0.gguf` + writable live mirror `Inkblot-2-mini-Q4_0.rsi-live.gguf`.
- `src/`: complete C++/Rust/C sources + `src/build.sh`.
- `runs/`: `tmp/` (`TMPDIR`), `kv-slots/`, `live/` (`live_events.jsonl`, `live_thought.stream`, `weights_state.json`, `regret_ledger.jsonl`, `accepted_genN.rsidelta`).
