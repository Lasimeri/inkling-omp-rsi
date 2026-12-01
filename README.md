# inkling-omp-rsi (Integrated-Loop Unconstrained 3-Eval Live-VRAM RSI)

Self-contained repository at `/media/1TB-NVMe/inkling-omp-rsi` (with local `vendor/llama.cpp` and local immutable baseline `models/Inkblot-2-mini-Q4_0.gguf`, zero NFS/RAID1 runtime dependency) for running `Inkblot-2-mini-Q4_0.gguf` as a
**single full-GPU model** (`127.0.0.1:8200`, **ALL `24/24` layers & ALL `48` MoE experts 100% on RTX 3090 Ti GPU** + **`2x 160K` (`163,840` tok/slot) = `320K` (`327,680` tok) unified `Q4_0` KV cache across all `60` native 4-pass cache slots 100% resident in RTX 3090 Ti GDDR6X VRAM**, `--ctx-size 327680 --parallel 2 --kv-unified --cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on --batch-size 512 --ubatch-size 256 --load-mode none`, 8 physical cores, `MMAP_GGUF_LINES=0`)
whose live weights are actively fine-tuned in VRAM on **EVERY OMP turn** using **Inkblot-2-mini's native integrated looping architecture (`L6..L17` recurrent passes)** with **zero artificial token or wall-clock time limits**, strictly completing **1st Eval (`2-pass`) -> 2nd Eval (`3-pass`) -> 3rd Final Eval (`4-pass`)** BEFORE any weight modification is permitted, optionally steered at `0 MiB` VRAM by a parallel CPU `jevbase` System-One controller (`:8097`).

## Integrated-Loop Unconstrained 3-Eval General RSI Architecture

1. **Native Integrated Looping Architecture (`vendor/llama.cpp/src/models/inkling2-loop.cpp` + `op:"set_loop_passes"`):**
   - Drives Inkblot-2-mini's built-in recurrent core (`L6..L17` cross-pass `loop_msg_query` and `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`) directly inside `llama.cpp` rather than using a dedicated external synthetic looping wrapper.
   - Pre-allocates `60` cache slots (`n_passes_max = 4`) and worst-case 4-pass CUDA graphs (`is_reserve`), with an `llm_graph_input_inkling2_loop_passes::can_reuse` graph-cache guard that cleanly rebuilds the graph whenever `POST /rsi {"op":"set_loop_passes","passes":N}` switches pass depth (`2`, `3`, `4`, or `0` = reset to default `3`).
   - Fail-closed reset: `rsi_unlock` and `rsi_lock_expired` automatically restore default `3`-pass execution and purge Slot-1 KV.
2. **Unconstrained Token & Time Budget + Mandatory 3-Eval Pre-Modification Gate (`omp-extension/rsi-extension.ts`):**
   - Zero artificial token caps (`n_predict: -1`, natural EOS stop up to the full Slot-1 KV window, no `68`/`84`/`448` truncation) and zero wall-clock `zoBudgetMs` / `90s` cutoffs.
   - `turn_end` acquires server-side `rsi_lock` (`90s` TTL refreshed every `15s` by a rolling heartbeat) synchronously in `< 20 ms` and launches the unconstrained RSI pipeline asynchronously, guaranteeing **zero `30,000 ms` OMP hook timeouts** while `:8200` holds Slot 0 in strict lockstep until `rsi_unlock`.
   - Before any `perturb` / `localize_neurons` / `apply_pop` / `commit` is permitted, runs all 3 integrated-loop evaluations on the same real OMP task/regret prompt:
     - **1st Eval:** Native `2`-pass recurrence (`L6..L17 x2`, `temp=0.0`, unconstrained EOS)
     - **2nd Eval:** Native `3`-pass recurrence (`L6..L17 x3`, `temp=0.15`, unconstrained EOS)
     - **3rd Final Eval:** Native `4`-pass deep recurrence (`L6..L17 x4`, `temp=0.20`, unconstrained EOS)
   - Emits `eval_triad_complete`, restores default `3`-pass execution, and distills the winning deeper-pass reasoning (plus up to 2 prioritized regret replay anchors) directly into the live `3`-pass serving weights.
3. **Stage-1/Stage-2 Exact Causal Neuron Localization + Sparse `NS-EGGROLL-r4` + Diagonal Fisher EWC (`vendor/llama.cpp/tools/server/server-rsi.hpp`):**
   - Structured **rank-4 EGGROLL outer-product perturbations** (`U @ V^T / sqrt(r)`) across all `300` editable FP32 tensors (`137.61 MiB`, `36.07M` params, `338,048` neurons) with a `1.25x` spectral prior on the `12` recurrent core layers (`L6..L17`).
   - `op="localize_neurons"` pins `hot_rows` to the top-K% most sensitive neurons, followed by Stage-2 hot-neuron refinement, `neuron_top_k` + `weight_top_k` sparsification, diagonal empirical Fisher EWC (`ewc_scale`), per-tensor momentum (`beta=0.65`), bold `1.0x`/`1.75x` line search, cumulative manifold ceiling (`max_cum_rel=0.30`), `48`-expert bit-exact FNV-1a audit (`0.000%` drift), instant `20 ms` 1-gen `rollback_gen`, and `flock`-serialized async NVMe mirroring (`gguf-apply-delta [--undo] --in-place`).
4. **Autoregressive Token-Surprise Credit Assignment + Reference KL Anchor (`score_logprob`):**
   - Computes exact completion `avg_logprob`, `hard_logprob` (mean of bottom-25% highest-NLL pivotal decision tokens), and Shannon `entropy` (bounded `[0.04..4.8]`) in one batched GPU pass.
   - Optimizes `eff_lp = 0.55 * avg_logprob + 0.45 * hard_logprob` with regret-normalized asymmetric Clip-Higher `GSPO` (`0.20 / 0.28`), pairwise `RePO`, `RMFT`, and exact reference KL anchor (`0.04 * (cur_eff_lp - ref_eff_lp)^2`).
5. **Single-Window SSH-Native Unified Cockpit (`bin/omp-rsi-llama` + `bin/rsi-dashboard`):**
   - Pure Rust 2024 (`rustc -O --edition=2024 -D warnings`, zero `ratatui`, zero external crates) combining Control Monitor + Live Meta-Reasoning + 24-Layer VRAM Weight-Diff Heatmap (`[0] ALL`, `[1] MON`, `[2] RSI`, `[3] WGT`) with `EVAL 1/3 -> 2/3 -> 3/3 (2p/3p/4p)`, `JEV:CPU/OFF`, and `N:xx% W:x.x% RB:x` telemetry.
   - Auto-reattaches to live `omp` session inside isolated `tmux 3.8` (`TMUX_TMPDIR=runs/tmp`, zero `/tmp`, `F2` switch pane, `F3` zoom, `omp-rsi-llama -a` reattach, `--ls`, `--new`, `--kill-session`).

## Directory Layout

- `bin/omp-rsi-llama`: single-command cold-boot launcher (symlinked at `~/.local/bin/omp-rsi-llama` and `~/.local/bin/rsi-launch`).
- `omp-extension/rsi-extension.ts`: native in-OMP Integrated-Loop 3-Eval Unconstrained RSI extension (`rsi_learn_and_commit`, `rsi_regrets`, `rsi_weights_status`, `/rsi [status|regrets|train|rollback|clear]`).
- `bin/rsi-dashboard`, `bin/watch-rsi-dashboard.sh`: unified pure-Rust SSH/Konsole Mission Control Dashboard.
- `bin/gguf-apply-delta`: in-place `RSIDLT01` -> GGUF NVMe mirror patcher (`--in-place` and `--undo --in-place`, `fsync()`, immutable baseline `realpath()` guard).
- `bin/llama-server`: symlink to local NVMe custom `/rsi` + runtime integrated-loop CUDA `llama-server` (`vendor/llama.cpp/build/bin/llama-server`).
- `vendor/llama.cpp`: local NVMe custom `llama.cpp` source & CUDA `sm_86` build tree (gitignored; diffs exported cleanly to `patches/`).
- `patches/`: `llama-cpp-rsi.patch` and `server-rsi.hpp`.
- `models/`: local immutable NVMe baseline `Inkblot-2-mini-Q4_0.gguf` (`chmod a-w`) + writable live mirror `Inkblot-2-mini-Q4_0.rsi-live.gguf`.
- `src/`: complete C++/Rust/C sources + `src/build.sh`.
- `runs/`: `tmp/` (`TMPDIR` / `TMUX_TMPDIR`), `kv-slots/`, `gguf-mirror.lock`, `live/` (`live_events.jsonl`, `live_thought.stream`, `weights_state.json`, `regret_ledger.jsonl`, `accepted_slot_0..7.rsidelta`).
