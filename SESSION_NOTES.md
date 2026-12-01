# Inkling-OMP-RSI: Complete Engineering Dossier & Session Notes (2026-11-28)

**Repository:** `https://github.com/Lasimeri/inkling-omp-rsi.git` (HTTPS, branch `main`)  
**Workspace Root:** `/media/1TB-NVMe/inkling-omp-rsi/` (self-contained NVMe repo; local `vendor/llama.cpp` + local immutable `models/Inkblot-2-mini-Q4_0.gguf`, zero NFS/RAID1 runtime dependency)  
**Upstream Reference:** `eelbaz/Recursive-Self-Improving-Loopers` (`commit 765453d`, integrated into local `vendor/llama.cpp`)  
**Hardware:** NVIDIA RTX 3090 Ti (`24,564 MiB` GDDR6X VRAM, `1,008 GB/s`), AMD Ryzen 7 5800X (8 physical cores / 16 threads), `62.7 GiB` DDR4 RAM, 1 TB NVMe SSD.  
**Model:** `Inkblot-2-mini-Q4_0` (24-layer Mixture-of-Experts with 12 recurrent looped core layers `L6..L17`, `48` quantized MoE expert tensors, `300` FP32 control/routing/residual/conv tensors = `36,074,496` editable parameters = `137.61 MiB`).

---

## 1. Mission & Core Design Principles

The objective of this entire build was to construct a **single-model, teacher-free, frontier-grade autoregressive regret-driven recursive self-improvement (RSI) system** integrated natively into `omp` (v19.2.1), capable of:

1. **Zero External Teacher:** The model improves its own live GPU weights strictly from its own real-world mistakes inside `omp` (compiler failures, unit test failures, `edit` syntax rejections, pre-execution tool policy blocks, and cross-turn user corrections), using hindsight counterfactual regret `rho`.
2. **Single Full-GPU Load (`127.0.0.1:8200`):** One CUDA `llama-server` process holds **100% of all 24/24 layers and all 48/48 MoE experts in VRAM** (`--n-gpu-layers 999`, zero `--override-tensor` whenever `free_mib >= 18,500 MiB`), **zero NVMe mmap** (`--load-mode none`, verified `MMAP_GGUF_LINES=0`), and **`2x 115K` (`115,200` tok/slot = `230,400` tok total) isolated `Q4_0` KV cache 100% resident in GDDR6X VRAM**:
   - **Slot 0 (`115,200` tok):** Dedicated exclusively to live `omp` coding sessions (`~/.omp/agent/models.yml` `contextWindow: 115200`).
   - **Slot 1 (`115,200` tok):** Dedicated exclusively to 3-loop failure reasoning, token-surprise logprob scoring, and live in-VRAM weight updates (special `<|content_thinking|>`/`<|content_text|>` boundary tokens preserved strictly on Slot 1).
3. **Lockstep Turn / Reasoning / Weight Synchrony:** Server-side `rsi_lock` / `rsi_unlock` (with fail-closed TTL) defers incoming Slot-0 OMP turns while Slot 1 completes 3-loop reasoning + EGGROLL optimization + audit + VRAM commit, ensuring zero `{busy: true}` aborts and guaranteeing Turn N+1 runs on the upgraded weights.
4. **Compounding Live VRAM + 100% Async NVMe Persistence:** Accepted updates commit permanently in RTX 3090 Ti VRAM (compounding `gen=1 -> gen=2 -> ... -> gen=N` without resetting) and mirror **100% asynchronously** via `nice -n 19 ionice -c 3` into writable `models/Inkblot-2-mini-Q4_0.rsi-live.gguf` (`fsync()` + `realpath()` immutable baseline guard), while all `48` quantized MoE expert tensors stay bit-exact locked (`0.000%` drift, FNV-1a audit hash `0x587eaa4a0d9c60b1`).
5. **Guaranteed Newest Model on Every Launch:** `bin/omp-rsi-llama` flushes any interrupted `accepted_gen*.rsidelta` files into `Inkblot-2-mini-Q4_0.rsi-live.gguf` on launch and automatically reloads `:8200` whenever disk holds a newer model, `bin/llama-server` was rebuilt, or `n_ctx` differs.
6. **Zero-Dependency Native Tooling:** Zero Python (`python`/`python3`), zero `/tmp` (`TMPDIR=runs/tmp`), zero `ratatui` / external Rust crates. Pure C++ (`llama.cpp`), Rust 2024 (`rustc -O --edition=2024 -D warnings`), C (`tcc -Wall -Werror`), TypeScript (`omp` extension), and Bash/`jq`/`awk`.

---

## 2. System Architecture

```text
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║  SINGLE-MODEL FRONTIER AUTOREGRESSIVE REGRET-RSI (RTX 3090 Ti, 127.0.0.1:8200, mmap=0)   ║
╠══════════════════════════════════════════════════════════════════════════════════════════╣
║  omp-rsi-llama ─▶ Flush pending .rsidelta ─▶ Verify server_boot.stamp & n_ctx=115200     ║
║                   (auto-reloads newest Inkblot-2-mini-Q4_0.rsi-live.gguf when idle)      ║
║                                               ▼                                          ║
║  ┌─────────────────────────────────────────┐  ┌───────────────────────────────────────┐  ║
║  │ SLOT 0: OMP AGENT (115,200 GPU Q4 KV)   │  │ SLOT 1: 3-LOOP RSI (115,200 GPU Q4 KV)│  ║
║  │ Full 24/24 GPU + 48/48 MoE Experts GPU  │  │ 1. POST /rsi rsi_lock (defers Slot 0) │  ║
║  │ Captures tool errors, policy blocks,    │──▶│ 2. L1 Audit -> L2 Alt -> L3 Synthesis │  ║
║  │ edit rejections, user corrections       │  │    @ 88.4 - 94.5 tok/s exclusive GPU  │  ║
║  │ Resumes Turn N+1 on UPGRADED VRAM       │◀─│ 3. EGGROLL-r4x3 + Surprise + KL Anchor│  ║
║  └─────────────────────────────────────────┘  └───────────────────┬───────────────────┘  ║
║                                                                   ▼                      ║
║  ┌────────────────────────────────────────────────────────────────────────────────────┐  ║
║  │ FRONTIER IN-VRAM OPTIMIZER (300 FP32 Tensors = 137.61 MiB, 36.07M Params)          │  ║
║  │ - EGGROLL rank-4 outer product U@V^T/sqrt(4) on 2D matrices (1.25x prior L6..L17)  │  ║
║  │ - eff_lp = 0.55*avg_lp + 0.45*hard_lp (bottom-25% NLL) + 0.04*(cur - ref)^2 KL     │  ║
║  │ - Per-tensor momentum (beta=0.65, 0.5x gen damp), trust ball max_rel=0.05          │  ║
║  │ - Strict monotonic preview (perturb_pop -> apply_pop) + 48 MoE audit (0.000% drift)│  ║
║  └────────────────────────────────────────┬───────────────────────────────────────────┘  ║
║                                           ▼                                              ║
║  ┌─────────────────────────────────────────┐  ┌───────────────────────────────────────┐  ║
║  │ ASYNC NVMe DISK MIRROR (0 Stall)        │  │ PURE-RUST KONSOLE MISSION CONTROL     │  ║
║  │ nice -n 19 ionice -c 3 gguf-apply-delta │  │ bin/rsi-dashboard (0 crates, SIGWINCH)│  ║
║  │ --in-place .rsi-live.gguf + fsync()     │  │ [0]ALL [1]MON [2]RSI [3]WGT WIDE/TALL │  ║
║  │ realpath() guard blocks immutable base  │  │ 24-Layer VRAM Heatmap + Mastery Feed  │  ║
║  └─────────────────────────────────────────┘  └───────────────────────────────────────┘  ║
╚══════════════════════════════════════════════════════════════════════════════════════════╝
```

---

## 3. Subsystem Deep Dive & Exact File Map

### 3.1 Custom `llama.cpp` `/rsi` & Native Integrated-Loop Engine
- **Source Files:**
  - `/media/1TB-NVMe/inkling-omp-rsi/vendor/llama.cpp/tools/server/server-rsi.hpp` (exported to `patches/server-rsi.hpp`)
  - `/media/1TB-NVMe/inkling-omp-rsi/vendor/llama.cpp/src/{llama-graph.h,llama-context.cpp,llama-model.h,llama-model.cpp,models/models.h,models/inkling2-loop.cpp}` + `tools/server/{server-context.cpp,server-context.h,server-queue.cpp,server-task.h,server.cpp}` (exported to `patches/llama-cpp-rsi.patch`)
  - Symlinked binary: `bin/llama-server -> /media/1TB-NVMe/inkling-omp-rsi/vendor/llama.cpp/build/bin/llama-server`
- **Editable Parameter Vault (`--scope all`):**
  - `300` FP32 tensors (`36,074,496` parameters, `137.61 MiB`):
    - `156` loop control / gating tensors (`loop_*`)
    - `48` MoE router gates & expert bias tensors (`ffn_gate_inp`, `exp_probs_b`)
    - `48` residual query tensors (`res_query`)
    - `48` short convolution tensors (`post_conv`)
  - `48` frozen quantized MoE expert tensors (`*_exps`) audited on every commit via 3-region FNV-1a checksum (`0x587eaa4a0d9c60b1`, strict `0.000%` drift).
- **EGGROLL Low-Rank Perturbation (`add_eggroll_inplace`):**
  - Inspired by Kaya & Hashemi (`arXiv:2609.10980`, ref `[1]` in `paper/main.pdf`).
  - For every 2D matrix (`ne1 > 1 && ne0 >= 16`), generates deterministic unit Rademacher factors `U[ne1 x r]` and `V[ne0 x r]` (`r = 4`) via `splitmix64`, scaled by `(scale / sqrt(r)) * tensor_rms_scale(ep)` so exact per-element RMS matches `|scale|` while confining updates to a structured rank-4 subspace.
  - Applies a `1.25x` spectral prior on layers `L6..L17` (`loop` and `router` groups), the 12 recurrent looped reasoning layers.
  - 1D tensors (`ne1 <= 1 || ne0 < 16`, e.g., `exp_probs_b`, `post_conv`) automatically fall back to RMS-normalized branchless Rademacher perturbation.
- **Population Momentum & Strict Monotonic Preview (`step_population`):**
  - `op="perturb_pop"`: computes candidate `scratch = cur + beta * mom + (1 - beta) * sum_k w_k D_k`, enforces NaN/Inf safety + L2 trust ball `||cand - orig|| / orig_norm <= max_rel`, pushes to VRAM **without mutating `cur` or `mom`** so the caller can evaluate exact loss before accepting.
  - `op="apply_pop"`: commits accepted step into `cur` and `mom` and pushes to VRAM. On `commit`, `mom` is damped by `0.5x` across generations; on `restore`, `mom` resets to `0`.
- **Single-Pass Token-Surprise Credit Assignment (`score_logprob`):**
  - Fast prefill of prompt prefix `[0 .. prompt_len - 2]` with zero output logits, followed by batched completion scoring (`<= 64` outputs/batch).
  - Computes in one vocab pass per token: exact `avg_logprob`, `hard_logprob` (mean of bottom-25% lowest-logprob / highest-surprise pivotal decision tokens via `std::nth_element`), and mean Shannon `entropy`.
- **Lockstep Synchrony (`rsi_lock` / `rsi_unlock`):**
  - `op="rsi_lock"` (`timeout_ms` clamped `[2000..90000]`): sets `rsi_locked = true` and `rsi_lock_until_us = now + timeout`.
  - In `server-context.cpp` Slot-0 task dispatch: any incoming Slot-0 task (next OMP turn or hidden `memory_summary`) is cleanly deferred via `queue_tasks.defer(std::move(task))` while Slot 1 executes unimpeded.
  - In `update_slots()`: fail-closed TTL expiration automatically clears `rsi_locked` and pops deferred tasks so Slot 0 can never deadlock even if the client crashes.
  - `op="rsi_unlock"`: clears `rsi_locked`, purges Slot 1's temporary KV cells (`llama_memory_seq_rm(mem, 1, -1, -1)`), and immediately pops deferred Slot-0 tasks onto the newly committed weights.
- **Complete `/rsi` Endpoint Surface:** `status`, `weights`, `kv_snapshot`, `perturb`, `apply`, `perturb_pop`, `apply_pop`, `restore`, `audit`, `commit`, `load_delta`, `score_logprob`, `rsi_lock`, `rsi_unlock`, `set_barrier`, `poll_turn`, `turn_done`.

### 3.2 Native In-OMP Regret-RSI Extension (`omp-extension/rsi-extension.ts`)
- Loaded directly by `omp -e inkling-omp-rsi/omp-extension/rsi-extension.ts` (legacy detached C++ daemon retired by default via `RSI_DETACHED_DAEMON=0`).
- **Persistent Regret Ledger (`runs/live/regret_ledger.jsonl`):**
  - Records tool errors (`tool_result`), pre-execution tool policy blocks (`turn_end.toolResults`), and cross-turn user corrections (`before_agent_start`).
  - Repeat-escalated counterfactual regret `rho = min(2.0, baseRho * (1 + 0.35 * priorRepeats))` (`baseRho = 0.85` for tool errors, `1.0` for user corrections).
  - Strict read-only tool filter (`read`, `grep`, `find`, `glob`, `ls`, `view_file`, `search`) prevents source-code words like `"shader"` or `"error"` from ever causing false-positive regrets.
- **Immediate Turn-1 Failure Takeover (`turn_end` -> `runRegretDrivenWeightUpdate`):**
  - Prioritizes the freshest failure from the current turn (`turnNewRegretIds`), acquires `rsi_lock`, waits cleanly for any already in-flight Slot-0 task to drain, runs 3-loop reasoning on Slot 1:
    1. **Loop 1/3 (`temp=0.0`):** Exact failure post-mortem of why it failed on the first try.
    2. **Loop 2/3 (`temp=0.72`):** Counterfactual first-try alternative.
    3. **Loop 3/3 (`temp=0.25`):** Distilled regret-minimizing first-try rule (stored directly into `targetRegret.verifiedSolution`).
  - Evaluates surprise-weighted KL-anchored multi-regret loss:
    - `eff_lp = 0.55 * avg_logprob + 0.45 * hard_logprob`
    - `Loss = GSPO_clip_higher(0.20, 0.28) + 0.35 * RePO + 0.15 * RMFT + 0.04 * (cur_eff_lp - ref_eff_lp)^2`
  - Runs `EGGROLL-r4x3` antithetic population probing (`3` rank-4 pairs = `6` low-rank directions in `fastHookMode`, `3` steps x `3` pairs + up to `2` prior-regret replay anchors in full `rsi_learn_and_commit` mode), previews via `perturb_pop`, strictly gates monotonic improvement, audits all `48` frozen MoE experts, commits live in VRAM (`op="commit"` -> `accepted_genN.rsidelta`), queues async NVMe mirroring, and ALWAYS releases `rsi_lock` + `turn_release` in `finally {}`.
- **Autoregressive First-Try Mastery (`mastery_confirmed`):**
  - When a subsequent clean tool execution succeeds after `resolvedAt + 1000ms` in the matching recovery tool domain (`read`/`grep`/`find` after a `bash` policy block, `edit` after an `edit_error`, `bash` after a build/test error), increments `masteryCount`, sets `consolidated: true`, persists to `regret_ledger.jsonl`, and emits `mastery_confirmed` to the dashboard.
- **Registered Native OMP Tools & Commands:**
  - `rsi_learn_and_commit` (explicit deep multi-step EGGROLL + replay consolidation)
  - `rsi_regrets` (optional `{ mode?: "list" | "log", mistake?: string }`)
  - `rsi_weights_status` (live per-tensor VRAM diff + 48-expert audit report)
  - `/rsi [status | regrets | train | clear]`

### 3.3 Async NVMe Disk Mirroring & Immutable Baseline Protection
- **Immutable Baseline (NEVER modified):** `models/Inkblot-2-mini-Q4_0.gguf` (local `chmod a-w` NVMe copy, `13.90 GiB`).
- **Writable Live Mirror:** `models/Inkblot-2-mini-Q4_0.rsi-live.gguf` (`14,922,755,808 B`), initialized as a one-time copy from baseline.
- **In-Place Patcher (`src/gguf_apply_delta.c` -> `bin/gguf-apply-delta`):**
  - Compiled with `tcc -Wall -Werror -lm`.
  - `--in-place <mirror.gguf> <delta.rsidelta>` verifies `realpath()` does not match any immutable baseline (exits `2` if attempted), patches only matching FP32 tensors in-place (touching `0` quantized MoE expert bytes), and calls `fsync()` before returning.
  - Invoked via a serialized detached `nice -n 19 ionice -c 3` queue (`enqueueAsyncDiskMirror`) that stamps `runs/live/server_synced_mtime.stamp` and emits `{"ev":"disk_mirror",...}` into `live_events.jsonl` even if a non-interactive `omp -p` process has already exited.

### 3.4 Smart Wrapper (`bin/omp-rsi-llama`, symlinked at `~/.local/bin/omp-rsi-llama` & `~/.local/bin/rsi-launch`)
- On **every single run**:
  1. Ensures `bin/rsi-dashboard` and `bin/gguf-apply-delta` exist (runs `src/build.sh` if missing).
  2. Ensures `models/Inkblot-2-mini-Q4_0.rsi-live.gguf` exists (one-time copy if missing).
  3. **Pending Delta Flush:** Checks all `runs/live/accepted_gen*.rsidelta`; if any delta has a newer mtime than `Inkblot-2-mini-Q4_0.rsi-live.gguf` (interrupted async mirror), flushes it in-place BEFORE booting.
  4. **Automatic Stale-Server Reload:** Checks running `:8200` `n_ctx`, `--model`, `bin/llama-server` mtime, `server_boot.stamp`, `server_synced_mtime.stamp`, and `RSI_FORCE_RELOAD`. If stale and idle (`slot0_busy == false && slot1_busy == false`), cleanly stops the old server and cold-boots the newest `Inkblot-2-mini-Q4_0.rsi-live.gguf`.
  5. **100% Full-GPU Expert Policy:** Loads all `24/24` layers and all `48/48` MoE experts on GPU whenever `free_mib >= 18,500 MiB` (tiered CPU fallback only if another GPU workload starves VRAM below `18.5 GiB`), with `--ctx-size 230400 --parallel 2 --no-kv-unified --cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on --load-mode none --threads 8 --threads-batch 8`.
  6. Seeds `runs/live/weights_state.json`, waits for calibration idle + `OMP_STARTUP_DELAY`, and launches **BOTH `omp` and `bin/rsi-dashboard` inside ONE unified SSH-native split-pane window** via isolated `tmux 3.8` (`TMUX_TMPDIR=runs/tmp`, `mouse on`, `F2` switch pane, `F3` zoom, `Ctrl-b d` detach, `omp-rsi-llama --attach` / `-a [session]` to reattach, `omp-rsi-llama --ls` to list sessions, `omp-rsi-llama --kill-session <name>` to close one, auto-selects side-by-side `>=150` cols vs stacked `<150` cols, cleanly tears down TUI pane on `omp` exit; pass `RSI_SINGLE_WINDOW=0` for legacy separate Konsole window).

### 3.5 Unified Pure-Rust Konsole Mission Control (`src/rsi_dashboard.rs` -> `bin/rsi-dashboard`)
- Compiled with `rustc -O --edition=2024 -D warnings` (zero `ratatui`, zero external crates; direct POSIX `termios`/`ioctl`/`poll`/`SIGWINCH`/`POLLHUP`).
- Combines Control Monitor + Decoded Live Meta-Reasoning (`@@START|`/`@@PROB|`/`@@TOK|`/`@@VERDICT|`, zero raw tag leakage) + 24-Layer VRAM Weight-Diff Heatmap & Ranked Tensor Table (`300` FP32 tensors, `48` locked MoE experts).
- Dynamic `WIDE` (2-column) vs `TALL` (3-tier vertical) layout switching on `SIGWINCH`, views `[0] ALL`, `[1] MON`, `[2] RSI`, `[3] WGT`, `[Tab]`, `[j/k]`, `[f]`, `[s]`, `[p]`, `[q]`, and clean exit on `POLLHUP` (zero orphan CPU spin).

---

## 4. Complete Log of Bugs Discovered & Eliminated

1. **`tcc: undefined symbol 'sqrt'` on `gguf_apply_delta.c`:** Added `-lm` in `src/build.sh`.
2. **`--kv-unified --ctx-size 256000` exhausted VRAM (`23,488 MiB`, `675 MiB` free):** Switched to isolated `--parallel 2 --no-kv-unified` slots (`20,162 MiB`, `4,001 MiB` free at `2x 115K`).
3. **`common_json` vs `nlohmann::json` ambiguity in `server-context.cpp`:** Typed `weights_snapshot()` as `common_json`.
4. **Rust 1.99 `suspicious-runtime-symbol-definitions` warning on `extern "C" fn read`:** Typed buffer pointer as `*mut core::ffi::c_void`.
5. **Incoherent vertical `@@TOK|` output in TUI:** Decoded `@@START|`, `@@PROB|`, `@@TOK|` (unescaping `\n`/`\\`), and `@@VERDICT|` in `rsi_dashboard.rs` and `rsi_thought_tui.rs`.
6. **OMP stalled/aborted under detached 600s barrier + hidden startup `memory_md/memory_summary` jobs:** Replaced detached text-only daemon with native in-OMP extension `omp-extension/rsi-extension.ts`.
7. **Flat `eps = 2e-3` shocked tiny `128`-element `exp_probs_b` biases:** Implemented RMS-normalized per-tensor scaling (`eps * max(1e-4, orig_norm / sqrt(ne))`).
8. **`nlohmann::json::type_error.306` on null `aud` in legacy `omp_rsi_daemon.cpp`:** Added null-safe `jval<T>()` helper.
9. **`rsi_regrets` empty schema caused model to shell out via `bash`:** Added optional `{ mode, mistake }` schema + direct-tool directive + anti-recursive `tool_result` guard.
10. **Orphan `rsi-dashboard` spinning at `71%` CPU on closed terminal:** Added `POLLHUP | POLLERR | POLLNVAL` clean exit.
11. **`--no-kv-offload` collapsed Slot-1 decode from `42 tok/s` to `5.82 tok/s` once Slot 0 held `17.5K` tokens -> exceeded OMP's `30,000 ms` `turn_end` hook cap:** Moved entire `2x 115K` (`230,400` tok) `Q4_0` KV cache into RTX 3090 Ti GDDR6X VRAM -> **`88.4 - 94.5 tok/s` (`16.2x` speedup)**, cutting full takeover wall time to **`11.9 - 13.8s`**.
12. **Concurrent Slot-0 launches raced Slot-1 RSI (`10 / 12` turns silently aborted on `{busy: true}`):** Implemented server-side `rsi_lock` / `rsi_unlock` with fail-closed TTL + `postRsiSafe()` + `finally { rsi_unlock; turn_release; }` -> **`11 / 11` (`100%`) lockstep completion**.
13. **False-positive `tool_error:shader` regret on successful `read` of `src/gpu.rs`:** Restricted read-only tools (`read`, `grep`, `find`, `glob`, `ls`) to `raw.isError === true` or explicit error prefixes; removed generic `"shader"` substring check -> **`0` false read regrets**.
14. **Old stuck regrets starved brand-new failures across consecutive turns + placeholder `verifiedSolution`:** Added `turnNewRegretIds` fresh-failure priority, `attempts < 2` cap, `0`-token rollout fallback, and persisted Loop 3/3's actual distilled rule.
15. **False `mastery_confirmed` on unrelated `bash` command:** Added `resolvedAt + 1000ms` guard and domain-matched recovery tool checks.
16. **`mistakes_seen` double-counted in `rsi_dashboard.rs`:** Counted strictly on `regret_logged`, not `turn_start`.
17. **Rust 2024 reserved keyword `gen` in `rsi_dashboard.rs`:** Renamed variable to `gnum`.
18. **Wrapper reused stale idle `:8200` server across model/binary/ctx changes:** Added pending `.rsidelta` flush + `server_boot.stamp` / `server_synced_mtime.stamp` / `n_ctx` freshness checks with automatic reload onto the newest `Inkblot-2-mini-Q4_0.rsi-live.gguf`.

---

## 5. Live Measured Benchmarks & Verification Proof

### 5.1 Before vs After Frontier Upgrade + Lockstep Synchrony

| Metric | Initial Host-RAM KV + Rademacher SPSA | Frontier GPU-KV + EGGROLL-r4x3 + `rsi_lock` |
| :--- | :--- | :--- |
| Model + KV placement | 24/24 GPU + host-RAM KV (`--no-kv-offload`) | **24/24 GPU + 48/48 MoE GPU + 2x115K `Q4_0` GPU KV** |
| VRAM / Host `VmRSS` / `MMAP_GGUF_LINES` | `20,651 MiB` (`3,512 free`) / `4.10 GiB` / `0` | **`20,162 MiB` (`4,001 free`) / `1.77 GiB` / `0`** |
| Slot-1 RSI decode (Slot 0 at `17.5K+` tok) | `5.82 tok/s` (exceeded 30s hook timeout) | **`88.4 - 94.5 tok/s` (`16.2x` speedup)** |
| Turn takeover completion rate | `2 / 12` (`16.7%`, busy-aborted) | **`11 / 11` (`100.0%`, lockstep)** |
| Max Turn-1 takeover wall time | `> 30,000 ms` (timed out) | **`13,789 ms` (zero timeouts)** |
| Single-step regret loss drop | `-0.0076` in `30.6s` | **`-0.0765` to `-0.0963` in `6.3s` (`10x+` gain)** |
| False `read` regrets / empty `0 tok` rollouts | Multiple false hits / empty Loop 3 | **`0` / `0`** |
| 48 frozen MoE expert drift audit | `0.000%` | **`0.000%` (`0x587eaa4a0d9c60b1`) across 11+ gens** |

### 5.2 Live 2-Project `omp` CLI Synchrony Audit (`runs/test-projects/{rust-lab,c-lab}`)
- **Project 1 (`rust-lab`):** Deliberate bugs in `clamp_voxel` and `chunk_index` -> `cargo test` failed -> immediate `rsi_lock` 3-loop EGGROLL commit -> OMP fixed `src/lib.rs` -> `cargo test` passed (`2 passed; 0 failed`).
- **Project 2 (`c-lab`):** Deliberate `-Werror` unused variable + physics sign error -> `tcc -Wall -Werror` failed -> immediate `rsi_lock` 3-loop EGGROLL commit -> OMP fixed `sim.c` -> `tcc -Wall -Werror sim.c -lm -o sim && ./sim` printed `PASS: v=5.9000`.
- **Aggregate Metrics:** `9` compounding VRAM generations (`gen=1 -> gen=9`, `300/300` FP32 `mean 3.882%`, `max 4.651%`), `9 / 9` async NVMe disk mirrors (`200 - 300 ms`), `7` `mastery_confirmed`, `11 / 11` `audit ok=1`.
- **Subsequent Interactive Live Session (10:06 - 10:07):** Committed **2 additional live generations** on top of the `2x 115K` full-GPU server (`mean_cum_rel: 3.925%`, `max_cum_rel: 4.578%`, `48/48` experts `0x587eaa4a0d9c60b1`), mirrored cleanly to `models/Inkblot-2-mini-Q4_0.rsi-live.gguf` (`mtime 2026-11-28 10:07`), `62` persistent records in `runs/live/regret_ledger.jsonl`.

---

## 6. Git Commit History (`https://github.com/Lasimeri/inkling-omp-rsi.git`)

| Commit | Summary |
| :--- | :--- |
| `337c66a` | Single-model 2x125K Q4_0 live-VRAM + NVMe-mirrored 3-loop RSI + pure-Rust Konsole dashboard |
| `0f312a9` | Harden `omp_rsi_daemon` JSON access against null audit/timings responses |
| `ad9912f` | Anchor RSI daemon to `latest_seq` on boot and clarify Slot0 label |
| `a713296` | Filter out OMP hidden startup `memory_md/memory_summary` background jobs |
| `68beb1b` | Build tool-verified RSI directly into OMP extension with async serialized NVMe disk mirror |
| `aea1e71` | Harden `rsi_regrets` tool (optional `mode`/`mistake` args + direct-tool guard) |
| `6602028` | Emit dedicated `regret_logged` telemetry event instead of zero-token `turn_start` |
| `1c19c60` | Catch pre-execution policy-blocked tool errors in `turn_end.toolResults` |
| `f86e12b` | Trigger immediate 3-loop RSI failure takeover inside `turn_end` before next turn starts |
| `3d8d094` | Ensure `omp-rsi-llama` auto-builds TUI if missing, seeds weights snapshot, confirms Konsole launch |
| `067f726` | Keep immediate 3-loop `turn_end` takeover under OMP 30s hook cap + `POLLHUP` dashboard exit |
| `377f3a2` | Frontier EGGROLL-r4 + momentum + token-surprise + KL-anchored regret RSI + GPU-resident KV |
| `4947828` | Lockstep `rsi_lock`/`rsi_unlock` synchrony, zero false read regrets, 100% GPU experts, `2x 115K` KV |
| `6531026` | Auto-load newest live model on every wrapper run + pending `.rsidelta` flush |

---

## 7. Post-Update & Post-Reboot Quick-Start Checklist

All learned weights (`models/Inkblot-2-mini-Q4_0.rsi-live.gguf`, `mtime 2026-11-28 10:07`), all delta checkpoints (`runs/live/accepted_gen*.rsidelta`), your persistent regret ledger (`runs/live/regret_ledger.jsonl`, `62` entries), `~/.omp/agent/models.yml`, and `~/.local/bin/omp-rsi-llama` are **100% persisted on NVMe** and survive system updates and reboots.

After updating and rebooting:

```bash
# 1. Start OMP + full-GPU 2x115K (230K) server + Pure-Rust Konsole Mission Control in any project:
cd /home/lasimeri/minecraft-clone
omp-rsi-llama
```

What happens automatically on cold boot after reboot:
1. `omp-rsi-llama` checks `runs/live/accepted_gen*.rsidelta` against `models/Inkblot-2-mini-Q4_0.rsi-live.gguf` and flushes any pending delta if needed.
2. Launches `bin/llama-server` on `127.0.0.1:8200` with **all 24/24 layers + 48/48 MoE experts on RTX 3090 Ti**, **`2x 115,200` (`230,400` total) `Q4_0` GPU KV**, `--load-mode none` (`mmap=0`), 8 physical cores.
3. Opens ONE unified Pure-Rust `konsole` RSI Mission Control Dashboard (`[0] ALL`, `[1] MON`, `[2] RSI`, `[3] WGT`).
4. Launches `omp` loaded with `-e inkling-omp-rsi/omp-extension/rsi-extension.ts` on `llama-inkblot/inkblot-2-mini-q4` (`contextWindow: 115200`).

### Useful Verification & Tuning Commands

```bash
# Check live server, slot sizes, VRAM, and zero mmap:
curl -fsS -X POST http://127.0.0.1:8200/rsi -H 'Content-Type: application/json' -d '{"op":"status"}' | jq .
curl -fsS http://127.0.0.1:8200/slots | jq '[.[] | {id, n_ctx}]'
nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader

# Force a clean server reload onto newest GGUF at any time:
RSI_FORCE_RELOAD=1 omp-rsi-llama --version

# Rebuild llama-server after any future vendor/llama.cpp edit:
TMPDIR=/media/1TB-NVMe/inkling-omp-rsi/runs/tmp \
  cmake --build /media/1TB-NVMe/inkling-omp-rsi/vendor/llama.cpp/build --target llama-server -j12

# Rebuild pure-Rust dashboard + C tools (0 warnings):
/media/1TB-NVMe/inkling-omp-rsi/src/build.sh
```

### Environment Tuning Reference

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `INKBLOT_OMP_CTX` | `327680` | Total `Q4_0` GPU KV across 2 slots & `60` 4-pass slots (`163,840` per slot) |
| `INKBLOT_OMP_THREADS` | `8` | Physical CPU cores for `--threads` / `--threads-batch` |
| `RSI_FORCE_RELOAD` | `0` | Set `1` to force-reload `:8200` onto newest live GGUF |
| `RSI_EGGROLL_RANK` | `4` | Low-rank outer-product rank `r` for 2D matrix perturbations |
| `RSI_EGGROLL_BETA` | `0.65` | Per-tensor momentum decay coefficient |
| `RSI_ZO_POP_K` | `3` | Antithetic EGGROLL probe pairs per population step |
| `RSI_SURPRISE_ALPHA` | `0.45` | Weight on bottom-25% highest-surprise tokens (`hard_logprob`) |
| `RSI_KL_COEF` | `0.04` | Exact reference KL anchor penalty coefficient |
| `RSI_OPEN_TUI` | `1` | Auto-open unified Pure-Rust Mission Control (`0` to disable) |
| `OMP_STARTUP_DELAY` | `5` | Settle seconds after calibration idle before exec'ing `omp` |

**Unchanged System Services:** Desktop Xeon Phi 7120A VPU worker (`phi@0.service`) and immutable baseline GGUFs were never modified.
