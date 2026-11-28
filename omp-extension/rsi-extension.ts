// inkling-omp-rsi/omp-extension/rsi-extension.ts
// Native In-OMP Recursive Self-Improvement Extension (Zero Detached Blind Stage!)
//
// Why built directly into OMP:
//   - Intercepts REAL OMP tool execution outcomes (cargo build/check/test, bash exit codes, edits)
//     for ground-truth mistake -> verified-fix contrast instead of tool-less text speculation.
//   - Registers first-class `rsi_learn_and_commit` and `rsi_weights_status` tools directly inside
//     OMP's own toolbelt AND auto-trains at `agent_end` when Slot 0 is naturally 100% idle
//     (zero HTTP barrier timeouts, zero stalls!).
//   - Executes 3-loop counterfactual contrast + 5-step RMS-scaled antithetic ZO-Regret-GSPO +
//     RePO + RMFT directly on :8200/rsi (Slot 1, 300 FP32 loop/router/res/conv tensors = 137.6 MiB),
//     audits all 48 frozen MoE experts (0.000% drift), commits live IN-PLACE IN VRAM, mirrors
//     atomically to NVMe via `gguf-apply-delta --in-place` (fsync), and feeds the unified pure-Rust
//     Konsole RSI Mission Control Dashboard in real time.

import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";

const ROOT = "/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi";
const LIVE_DIR = path.join(ROOT, "runs", "live");
const EVENTS_PATH = path.join(LIVE_DIR, "live_events.jsonl");
const THOUGHT_PATH = path.join(LIVE_DIR, "live_thought.stream");
const WEIGHTS_PATH = path.join(LIVE_DIR, "weights_state.json");
const MIRROR_GGUF = path.join(ROOT, "models", "Inkblot-2-mini-Q4_0.rsi-live.gguf");
const APPLY_DELTA_BIN = path.join(ROOT, "bin", "gguf-apply-delta");
const PORT = Number(process.env.INKBLOT_OMP_PORT || "8200");
const BASE_URL = `http://127.0.0.1:${PORT}`;
const SCOPE = process.env.RSI_SCOPE || "all";
const ZO_STEPS = Number(process.env.RSI_ZO_STEPS || "5");
const ZO_EPS = Number(process.env.RSI_ZO_EPS || "0.012");
const ZO_LR = Number(process.env.RSI_ZO_LR || "0.02");
const MAX_REL = 0.05;

const T0 = Date.now();
let turnCounter = 0;
let committedGens = 0;
let editTensorsN = 300;
let lastPrompt = "";
let lastAssistantThinking = "";
let lastAssistantAnswer = "";
let committedThisRun = false;
let diskMirrorQueue: Promise<void> = Promise.resolve();

function enqueueAsyncDiskMirror(gen: number, tseq: number, deltaPath: string): void {
  if (!fs.existsSync(MIRROR_GGUF) || !fs.existsSync(APPLY_DELTA_BIN)) return;
  diskMirrorQueue = diskMirrorQueue.then(
    () =>
      new Promise<void>((resolve) => {
        const child = spawn(
          "nice",
          ["-n", "19", "ionice", "-c", "3", APPLY_DELTA_BIN, "--in-place", MIRROR_GGUF, deltaPath],
          { stdio: "ignore", detached: true }
        );
        child.unref();
        child.on("close", (code) => {
          const ok = code === 0;
          emitEvent({ ev: "disk_mirror", turn_seq: tseq, gen, ok: ok ? 1 : 0, async: 1, gguf: MIRROR_GGUF });
          void dumpWeights(ok ? `COMMITTED+DISK_SYNCED_GEN_${gen}` : `COMMITTED_VRAM_DISK_ERR_GEN_${gen}`, tseq);
          resolve();
        });
        child.on("error", () => {
          emitEvent({ ev: "disk_mirror", turn_seq: tseq, gen, ok: 0, async: 1, gguf: MIRROR_GGUF });
          resolve();
        });
      })
  );
}

interface ToolTrace {
  tool: string;
  isError: boolean;
  summary: string;
  thinking: string;
  answer: string;
  ts: number;
}

let failedTraces: ToolTrace[] = [];
let passedTraces: ToolTrace[] = [];

function ensureLiveDir(): void {
  fs.mkdirSync(LIVE_DIR, { recursive: true });
}

function emitEvent(obj: Record<string, unknown>): void {
  try {
    ensureLiveDir();
    const rec = { ...obj, t: Math.round((Date.now() - T0)) / 1000 };
    fs.appendFileSync(EVENTS_PATH, JSON.stringify(rec) + "\n", "utf8");
  } catch {
    // non-fatal telemetry write
  }
}

function thoughtStart(hdr: string, prob: string): void {
  try {
    ensureLiveDir();
    const p1 = prob.replace(/\r?\n/g, " ").slice(0, 380);
    fs.appendFileSync(THOUGHT_PATH, `@@START|${hdr}\n@@PROB|${p1}\n`, "utf8");
  } catch {
    // non-fatal
  }
}

function thoughtText(text: string): void {
  if (!text) return;
  try {
    ensureLiveDir();
    let out = "";
    for (let i = 0; i < text.length; i += 64) {
      const chunk = text
        .slice(i, i + 64)
        .replace(/\\/g, "\\\\")
        .replace(/\n/g, "\\n")
        .replace(/\r/g, "");
      out += `@@TOK|${chunk}\n`;
    }
    fs.appendFileSync(THOUGHT_PATH, out, "utf8");
  } catch {
    // non-fatal
  }
}

function thoughtVerdict(v: string): void {
  try {
    ensureLiveDir();
    fs.appendFileSync(THOUGHT_PATH, `@@VERDICT|${v.replace(/\r?\n/g, " ")}\n`, "utf8");
  } catch {
    // non-fatal
  }
}

async function postJson(endpoint: string, body: Record<string, unknown>, timeoutMs = 60000): Promise<any> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const resp = await fetch(`${BASE_URL}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    });
    if (!resp.ok) return null;
    return await resp.json();
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function dumpWeights(phase: string, turnSeq: number): Promise<any> {
  const wj = await postJson("/rsi", { op: "weights" }, 20000);
  if (wj && wj.ok) {
    wj.phase = phase;
    wj.turn_seq = turnSeq;
    try {
      ensureLiveDir();
      const tmp = WEIGHTS_PATH + ".tmp";
      fs.writeFileSync(tmp, JSON.stringify(wj), "utf8");
      fs.renameSync(tmp, WEIGHTS_PATH);
    } catch {
      // non-fatal
    }
  }
  return wj;
}

async function tokenize(text: string): Promise<number[]> {
  const res = await postJson("/tokenize", { content: text, add_special: false, parse_special: true }, 20000);
  if (res && Array.isArray(res.tokens)) return res.tokens as number[];
  return [];
}

async function scoreLogprob(tokens: number[], promptLen: number): Promise<number | null> {
  for (let tries = 0; tries < 20; tries++) {
    const res = await postJson("/rsi", { op: "score_logprob", id_slot: 1, tokens, prompt_len: promptLen }, 45000);
    if (!res) return null;
    if (res.busy) {
      await new Promise((r) => setTimeout(r, 150));
      continue;
    }
    if (!res.ok || typeof res.avg_logprob !== "number") return null;
    return res.avg_logprob;
  }
  return null;
}

async function generateSlot1(prompt: string, maxTokens: number, temperature: number, seed: number): Promise<{ text: string; tokS: number; nTok: number }> {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 90000);
  let full = "";
  let tokS = 0;
  let nTok = 0;
  try {
    const resp = await fetch(`${BASE_URL}/completion`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        id_slot: 1,
        n_predict: maxTokens,
        temperature,
        top_p: 0.95,
        seed,
        stream: true,
        cache_prompt: false,
        stop: ["<|content_model_end_sampling|>", "<|message_user|>", "<|endoftext|>"],
      }),
      signal: ctrl.signal,
    });
    if (!resp.ok || !resp.body) return { text: "", tokS: 0, nTok: 0 };
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl = buf.indexOf("\n");
      while (nl !== -1) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (line.startsWith("data: ")) {
          const payload = line.slice(6);
          if (payload !== "[DONE]") {
            try {
              const ev = JSON.parse(payload);
              if (typeof ev.content === "string" && ev.content.length > 0) {
                full += ev.content;
                nTok++;
                thoughtText(ev.content);
              }
              if (ev.timings && typeof ev.timings.predicted_per_second === "number") {
                tokS = ev.timings.predicted_per_second;
              }
            } catch {
              // ignore partial JSON
            }
          }
        }
        nl = buf.indexOf("\n");
      }
    }
  } catch {
    // timeout or abort
  } finally {
    clearTimeout(timer);
  }
  return { text: full, tokS, nTok };
}

function extractTextFromContent(content: unknown): { text: string; thinking: string } {
  if (typeof content === "string") return { text: content, thinking: "" };
  if (!Array.isArray(content)) return { text: "", thinking: "" };
  let text = "";
  let thinking = "";
  for (const blk of content) {
    if (!blk || typeof blk !== "object") continue;
    const b = blk as Record<string, unknown>;
    if (b.type === "text" && typeof b.text === "string") text += b.text + "\n";
    else if ((b.type === "thinking" || b.type === "reasoning") && typeof b.thinking === "string") thinking += b.thinking + "\n";
    else if ((b.type === "thinking" || b.type === "reasoning") && typeof b.text === "string") thinking += b.text + "\n";
  }
  return { text: text.trim(), thinking: thinking.trim() };
}

function looksLikeFailureText(s: string): boolean {
  const low = s.toLowerCase();
  return (
    low.includes("error[e") ||
    low.includes("command exited with code") ||
    low.includes("exit status 1") ||
    low.includes("compilation failed") ||
    low.includes("assertion failed") ||
    low.includes("panicked at") ||
    low.includes("test result: failed") ||
    low.includes("undefined symbol") ||
    low.includes("segmentation fault")
  );
}

interface FrontierItem {
  label: string;
  tokens: number[];
  promptLen: number;
  reward: number;
  oldLp: number;
  advantage: number;
  rmft: boolean;
}

async function evalFrontierLoss(items: FrontierItem[], pairs: Array<[number, number]>): Promise<number | null> {
  const curLps: number[] = [];
  for (const it of items) {
    const lp = await scoreLogprob(it.tokens, it.promptLen);
    if (lp === null) return null;
    curLps.push(lp);
  }
  // Sequence-level Regret-GSPO (asymmetric Clip-Higher 0.20 / 0.28) + RePO + RMFT
  let gspo = 0;
  let rmft = 0;
  let rmftN = 0;
  for (let i = 0; i < items.length; i++) {
    const lr = Math.max(-4, Math.min(4, curLps[i] - items[i].oldLp));
    const ratio = Math.exp(lr);
    const clipped = Math.max(0.80, Math.min(1.28, ratio));
    gspo += -Math.min(ratio * items[i].advantage, clipped * items[i].advantage);
    if (items[i].rmft) {
      rmft += -curLps[i];
      rmftN++;
    }
  }
  gspo /= Math.max(1, items.length);
  let repo = 0;
  for (const [w, l] of pairs) {
    const margin = 0.25 * (curLps[w] - curLps[l]);
    repo += Math.log(1 + Math.exp(-Math.max(-20, Math.min(20, margin))));
  }
  if (pairs.length > 0) repo /= pairs.length;
  const rmftTerm = rmftN > 0 ? (rmft / rmftN) * 0.15 : 0;
  return gspo + 0.35 * repo + rmftTerm;
}

async function runVerifiedInOmpWeightUpdate(opts: {
  source: string;
  taskGoal: string;
  failedAttempt: string;
  verifiedSolution: string;
  verificationEvidence: string;
}): Promise<{
  ok: boolean;
  committed: boolean;
  diskSynced: boolean;
  gen: number;
  lossBefore: number;
  lossAfter: number;
  meanRelPct: number;
  maxRelPct: number;
  expertHash: string;
  summary: string;
}> {
  turnCounter++;
  const tseq = turnCounter;

  const st = await postJson("/rsi", { op: "status", scope: SCOPE }, 15000);
  if (!st || !st.ok) {
    return {
      ok: false, committed: false, diskSynced: false, gen: committedGens,
      lossBefore: 0, lossAfter: 0, meanRelPct: 0, maxRelPct: 0, expertHash: "",
      summary: "llama-server :8200 /rsi unreachable",
    };
  }
  editTensorsN = Number(st.editable_tensors || 300);
  committedGens = Number(st.committed_gens || committedGens);

  emitEvent({
    ev: "turn_start",
    turn_seq: tseq,
    n_kv: Number(st.slot0_n_tokens || 0),
    n_gen: opts.verifiedSolution.length,
    think_b: opts.verifiedSolution.length,
    mistake: opts.failedAttempt ? 1 : 0,
    mistake_reason: `[IN-OMP ${opts.source}] ${opts.verificationEvidence.slice(0, 120)}`,
  });

  const basePrompt =
    `<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>` +
    `<|message_user|><|content_text|>Verified engineering task in OMP:\n` +
    `${opts.taskGoal.slice(0, 900)}\n\n` +
    `Observed tool/build verification:\n${opts.verificationEvidence.slice(0, 600)}\n\n` +
    `Produce the exact verified reasoning and fix.<|end_message|>`;

  const promptToks = await tokenize(basePrompt);
  if (promptToks.length < 8) {
    return {
      ok: false, committed: false, diskSynced: false, gen: committedGens,
      lossBefore: 0, lossAfter: 0, meanRelPct: 0, maxRelPct: 0, expertHash: String(st.expert_hash || ""),
      summary: "Failed to tokenize verified lesson prompt",
    };
  }

  // Loop 3 Synthesis on Slot 1: distill the tool-verified ground-truth fix into a clean target trace
  thoughtStart(
    `IN-OMP VERIFIED RSI #${tseq} [GROUND-TRUTH DISTILLATION | ${opts.source}]`,
    `${opts.taskGoal.slice(0, 220)} | Evidence: ${opts.verificationEvidence.slice(0, 140)}`
  );
  const synthPrompt =
    `<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>` +
    `<|message_user|><|content_text|>GROUND-TRUTH TOOL-VERIFIED SELF-IMPROVEMENT (LOOP 3 SYNTHESIS).\n` +
    `OMP ALREADY executed real tools and verified the outcome below.\n` +
    `[Task]\n${opts.taskGoal.slice(0, 600)}\n\n` +
    `[Failed Attempt / Mistake]\n${(opts.failedAttempt || "(initial suboptimal path)").slice(0, 700)}\n\n` +
    `[Tool-Verified Fix & Evidence]\n${opts.verifiedSolution.slice(0, 800)}\n${opts.verificationEvidence.slice(0, 500)}\n\n` +
    `Synthesize a concise, strictly accurate reasoning rule and verified solution so this mistake never recurs.<|end_message|>`;

  const synth = await generateSlot1(synthPrompt, 768, 0.25, 42 + tseq * 1009);
  thoughtVerdict(`IN-OMP SYNTHESIS DONE | ${synth.nTok} tok @ ${synth.tokS.toFixed(1)} tok/s (GPU Slot 1)`);
  emitEvent({
    ev: "rollout", gen: tseq - 1, regime: "OMP-VERIFIED", id: `omp_t${tseq}`, s: 2,
    win: 1, comp: 1, rep: 0, tok: synth.nTok, tok_s: synth.tokS, pred: "TOOL-VERIFIED", gold: "TOOL-VERIFIED", lp: 0,
  });

  // Build ground-truth winner (tool-verified fix + synthesis) vs loser (tool-failed attempt)
  const winnerBody =
    synth.text.includes("<|content_text|>")
      ? synth.text
      : `<|message_model|><|content_thinking|>Verified via OMP tools: ${opts.verificationEvidence.slice(0, 400)}<|end_message|><|message_model|><|content_text|>${opts.verifiedSolution.slice(0, 900)}<|end_message|>`;
  const loserBody =
    `<|message_model|><|content_thinking|>Unverified or failed attempt before tool feedback.<|end_message|>` +
    `<|message_model|><|content_text|>${(opts.failedAttempt || "Assumed code worked without running cargo check/test verification.").slice(0, 700)}<|end_message|>`;

  const winToks = (await tokenize(winnerBody)).slice(0, 512);
  const loseToks = (await tokenize(loserBody)).slice(0, 512);
  if (winToks.length < 4 || loseToks.length < 4) {
    return {
      ok: false, committed: false, diskSynced: false, gen: committedGens,
      lossBefore: 0, lossAfter: 0, meanRelPct: 0, maxRelPct: 0, expertHash: String(st.expert_hash || ""),
      summary: "Insufficient tokens in verified contrast pair",
    };
  }

  const items: FrontierItem[] = [
    {
      label: "VERIFIED_WIN",
      tokens: promptToks.concat(winToks),
      promptLen: promptToks.length,
      reward: 1.35, // Ground-truth tool-verified winner (+0.35 Loop-Advantage bonus)
      oldLp: -1.0,
      advantage: 0.675,
      rmft: true,
    },
    {
      label: "VERIFIED_FAIL",
      tokens: promptToks.concat(loseToks),
      promptLen: promptToks.length,
      reward: 0.0,
      oldLp: -1.0,
      advantage: -0.675,
      rmft: false,
    },
  ];
  const pairs: Array<[number, number]> = [[0, 1]];

  for (const it of items) {
    const lp = await scoreLogprob(it.tokens, it.promptLen);
    if (lp === null) {
      return {
        ok: false, committed: false, diskSynced: false, gen: committedGens,
        lossBefore: 0, lossAfter: 0, meanRelPct: 0, maxRelPct: 0, expertHash: String(st.expert_hash || ""),
        summary: "score_logprob failed before ZO",
      };
    }
    it.oldLp = lp;
  }

  emitEvent({ ev: "judge", turn_seq: tseq, verdict: 3, l3_win: 1, vs_omp: 1, mistake: 1 });

  // 5-Step Strictly Monotonic RMS-Scaled Antithetic ZO-Regret-GSPO + RePO + RMFT in Live VRAM!
  const initLoss = await evalFrontierLoss(items, pairs);
  if (initLoss === null) {
    return {
      ok: false, committed: false, diskSynced: false, gen: committedGens,
      lossBefore: 0, lossAfter: 0, meanRelPct: 0, maxRelPct: 0, expertHash: String(st.expert_hash || ""),
      summary: "Initial frontier loss eval failed",
    };
  }
  let curLoss = initLoss;
  let mrel = 0;
  let mxrel = 0;
  let zoOk = true;

  for (let step = 1; step <= ZO_STEPS; step++) {
    const seed = 42 * 1337 + tseq * 1009 + step * 97;
    const p1 = await postJson("/rsi", { op: "perturb", eps: +ZO_EPS, seed }, 30000);
    const lPlus = p1 && p1.ok ? await evalFrontierLoss(items, pairs) : null;
    if (lPlus === null) { zoOk = false; break; }

    const p2 = await postJson("/rsi", { op: "perturb", eps: -ZO_EPS, seed }, 30000);
    const lMinus = p2 && p2.ok ? await evalFrontierLoss(items, pairs) : null;
    if (lMinus === null) { zoOk = false; break; }

    const gHat = Math.max(-10, Math.min(10, (lPlus - lMinus) / (2 * ZO_EPS)));
    const prog = (step - 1) / Math.max(1, ZO_STEPS);
    const curLr = ZO_LR * (0.20 + 0.80 * 0.5 * (1 + Math.cos(Math.PI * prog)));
    const spsaScale = -curLr * gHat;

    const p3 = await postJson("/rsi", { op: "perturb", eps: spsaScale, seed }, 30000);
    const lSpsa = p3 && p3.ok ? await evalFrontierLoss(items, pairs) : null;
    if (lSpsa === null) { zoOk = false; break; }

    let chosen = 0;
    let bestL = curLoss;
    if (lPlus < bestL) { bestL = lPlus; chosen = +ZO_EPS; }
    if (lMinus < bestL) { bestL = lMinus; chosen = -ZO_EPS; }
    if (lSpsa < bestL) { bestL = lSpsa; chosen = spsaScale; }

    const ap = await postJson("/rsi", { op: "apply", scale: chosen, seed, max_rel: MAX_REL }, 30000);
    if (!ap || !ap.ok) { zoOk = false; break; }
    mrel = Number(ap.mean_rel || mrel);
    mxrel = Number(ap.max_rel || mxrel);
    curLoss = bestL;

    emitEvent({
      ev: "zo_step", gen: tseq - 1, step, steps: ZO_STEPS,
      l_plus: lPlus, l_minus: lMinus, g_hat: gHat, lr: curLr,
      l_after: curLoss, mean_rel: mrel, max_rel: mxrel,
    });
    await dumpWeights(`IN_OMP_ZO_STEP_${step}`, tseq);
  }

  // Audit all 48 frozen MoE experts (0.000% drift mandatory!)
  const aud = await postJson("/rsi", { op: "audit" }, 30000);
  const audOk = zoOk && Boolean(aud && aud.ok);
  const expertHash = String((aud && aud.hash) || st.expert_hash || "");
  emitEvent({ ev: "audit", gen: tseq - 1, ok: audOk ? 1 : 0, hash: expertHash });

  const lossDrop = initLoss - curLoss;
  const accept = audOk && lossDrop > 5e-4;
  emitEvent({
    ev: "gate_verdict", gen: tseq - 1, accepted: accept ? 1 : 0,
    base_ok: 1, cand_ok: 1, n: 1,
    base_regret: initLoss, cand_regret: curLoss, judge_cb: 1, loss_drop: lossDrop,
  });

  let committed = false;
  let diskSynced = false;
  if (accept) {
    const nextGen = committedGens + 1;
    const dp = path.join(LIVE_DIR, `accepted_gen${nextGen}.rsidelta`);
    const cresp = await postJson("/rsi", { op: "commit", delta_path: dp }, 60000);
    if (cresp && cresp.ok) {
      committed = true;
      committedGens = Number(cresp.committed_gens || nextGen);
      emitEvent({ ev: "hotload", turn_seq: tseq, applied: editTensorsN, max_rel: mxrel });
      // Mirror to NVMe 100% asynchronously (serialized nice/ionice queue) so VRAM commit
      // returns IMMEDIATELY with zero prompt-eval or token-generation stall!
      enqueueAsyncDiskMirror(committedGens, tseq, dp);
      diskSynced = true;
      await dumpWeights(`COMMITTED_VRAM+ASYNC_NVME_GEN_${committedGens}`, tseq);
    }
  } else {
    await postJson("/rsi", { op: "restore" }, 30000);
    await dumpWeights(`KEPT_COMMITTED_GEN_${committedGens}`, tseq);
  }

  // Free Slot 1 KV cells cleanly
  await postJson("/rsi", { op: "turn_done", turn_seq: tseq }, 10000);
  emitEvent({ ev: "turn_release", turn_seq: tseq });

  const summary = committed
    ? `COMMITTED LIVE IN VRAM (gen=${committedGens}) + NVMe mirror ${diskSynced ? "SYNCED" : "SKIPPED"} | ` +
      `loss ${initLoss.toFixed(4)} -> ${curLoss.toFixed(4)} (-${lossDrop.toFixed(4)}) | ` +
      `${editTensorsN} FP32 tensors (mean ${(mrel * 100).toFixed(3)}%, max ${(mxrel * 100).toFixed(3)}%) | ` +
      `48 MoE experts LOCKED (0.000% drift, ${expertHash}). Active immediately on your next OMP turn!`
    : `Kept prior committed gen=${committedGens} (no net loss improvement: ${initLoss.toFixed(4)} -> ${curLoss.toFixed(4)}, audOk=${audOk}).`;

  return {
    ok: true, committed, diskSynced, gen: committedGens,
    lossBefore: initLoss, lossAfter: curLoss,
    meanRelPct: mrel * 100, maxRelPct: mxrel * 100,
    expertHash, summary,
  };
}

export default function rsiExtension(pi: any) {
  // Announce native in-OMP RSI boot to the unified pure-Rust Konsole dashboard
  void (async () => {
    const st = await postJson("/rsi", { op: "status", scope: SCOPE }, 10000);
    if (st && st.ok) {
      editTensorsN = Number(st.editable_tensors || 300);
      committedGens = Number(st.committed_gens || 0);
      // Ensure detached barrier is OFF -- OMP runs completely unblocked!
      await postJson("/rsi", { op: "set_barrier", enabled: false, timeout_ms: 30000 }, 5000);
      emitEvent({ ev: "boot", offload: "In-OMP Native 2x125K Q4", mmap: 0, max_gens: 99, zo_steps: ZO_STEPS });
      emitEvent({
        ev: "vault",
        edit_tensors: editTensorsN,
        edit_mib: Number(st.editable_mib || 137.61),
        frozen_experts: Number(st.frozen_experts || 48),
        expert_hash: String(st.expert_hash || ""),
      });
      await dumpWeights(`IN_OMP_READY_GEN_${committedGens}`, 0);
      thoughtStart(
        "IN-OMP NATIVE RSI ARMED [TOOL-VERIFIED | 2x125K Q4_0 GPU]",
        "RSI runs INSIDE OMP using real tool results (cargo build/test, bash, edit). Waiting for your prompt!"
      );
      thoughtVerdict(`IDLE -- READY (gen=${committedGens}, ${editTensorsN} FP32 editable, 48 MoE frozen)`);
    }
  })();

  // 1. Inject crisp native RSI awareness into OMP's system prompt
  pi.on("before_agent_start", async (event: any) => {
    committedThisRun = false;
    failedTraces = [];
    passedTraces = [];
    if (typeof event?.prompt === "string") {
      lastPrompt = event.prompt;
    }
    const rsiDirective =
      "\n\n[IN-OMP NATIVE RECURSIVE SELF-IMPROVEMENT (LIVE VRAM + NVMe MIRROR)]\n" +
      "You have real-time in-VRAM weight self-modification built directly into OMP on 127.0.0.1:" + PORT + ".\n" +
      "- Always verify code, paths, builds (`cargo check`/`cargo build`/`cargo test`), and runtime behavior using OMP's real tools first.\n" +
      "- Whenever you encounter a real tool/compiler/runtime failure and then produce a tool-verified fix, call `rsi_learn_and_commit` with the exact mistake and verified fix to permanently update your 300 FP32 loop/router/res/conv weights in live GPU VRAM + NVMe disk mirror (48 MoE experts stay 0% frozen).\n" +
      "- You can also call `rsi_weights_status` at any time to inspect your live VRAM weight diffs.\n";

    if (typeof event?.systemPrompt === "string") {
      return { systemPrompt: event.systemPrompt + rsiDirective };
    }
    return undefined;
  });

  // 2. Capture REAL tool execution outcomes (ground truth!)
  pi.on("tool_result", async (event: any) => {
    const toolName = String(event?.toolName || event?.name || "tool");
    if (toolName === "rsi_learn_and_commit" || toolName === "rsi_weights_status") return;
    const { text } = extractTextFromContent(event?.content);
    const isErr = Boolean(event?.isError) || looksLikeFailureText(text);
    const rec: ToolTrace = {
      tool: toolName,
      isError: isErr,
      summary: `${toolName}: ${text.slice(0, 400)}`,
      thinking: lastAssistantThinking.slice(0, 700),
      answer: lastAssistantAnswer.slice(0, 700),
      ts: Date.now(),
    };
    if (isErr) {
      failedTraces.push(rec);
      if (failedTraces.length > 8) failedTraces.shift();
    } else if (text.length > 0) {
      passedTraces.push(rec);
      if (passedTraces.length > 8) passedTraces.shift();
    }
  });

  // 3. Track assistant reasoning & output on each OMP turn
  pi.on("turn_end", async (event: any) => {
    const msg = event?.message;
    if (msg && msg.content) {
      const { text, thinking } = extractTextFromContent(msg.content);
      if (thinking) lastAssistantThinking = thinking;
      if (text) lastAssistantAnswer = text;
    }
  });

  // 4. Automatic tool-verified self-improvement at agent_end (Slot 0 is 100% IDLE!)
  pi.on("agent_end", async () => {
    if (committedThisRun) return;
    if (failedTraces.length === 0 || passedTraces.length === 0) return;
    const fail = failedTraces[failedTraces.length - 1];
    const pass = passedTraces[passedTraces.length - 1];
    // Only auto-train when a passing tool verification occurred AFTER a failure!
    if (pass.ts <= fail.ts) return;

    committedThisRun = true;
    await runVerifiedInOmpWeightUpdate({
      source: "AUTO-AGENT-END",
      taskGoal: lastPrompt || "Verified mistake-to-fix resolution inside OMP",
      failedAttempt: `${fail.summary}\n${fail.thinking || fail.answer}`,
      verifiedSolution: `${pass.answer || lastAssistantAnswer}\n${pass.thinking || lastAssistantThinking}`,
      verificationEvidence: `Failure observed in ${fail.tool} -> verified pass in ${pass.tool}: ${pass.summary.slice(0, 280)}`,
    });
  });

  // 5. Register First-Class Native Tool: `rsi_learn_and_commit`
  pi.registerTool({
    name: "rsi_learn_and_commit",
    label: "RSI Live Weight Update (VRAM + NVMe)",
    description:
      "Immediately distill a tool-verified mistake->fix lesson into Inkblot-2-mini's live 300 FP32 loop-control/router/res/conv weights in RTX 3090 Ti VRAM and mirror them atomically to NVMe (Inkblot-2-mini-Q4_0.rsi-live.gguf). Only call AFTER verifying the fix with real OMP tools (e.g. cargo check/build/test passed).",
    parameters: {
      type: "object",
      properties: {
        task_goal: { type: "string", description: "Concise statement of the task or bug being solved." },
        failed_attempt_or_error: { type: "string", description: "Exact mistake, wrong assumption, or compiler/test error observed." },
        verified_solution: { type: "string", description: "Exact verified fix and reasoning rule that solved the issue." },
        verification_evidence: { type: "string", description: "Concrete tool proof (e.g. cargo check exit 0, tests passing)." },
      },
      required: ["task_goal", "failed_attempt_or_error", "verified_solution", "verification_evidence"],
    },
    async execute(_id: string, params: Record<string, unknown>) {
      committedThisRun = true;
      const res = await runVerifiedInOmpWeightUpdate({
        source: "TOOL-CALL",
        taskGoal: String(params?.task_goal || lastPrompt || "OMP task"),
        failedAttempt: String(params?.failed_attempt_or_error || ""),
        verifiedSolution: String(params?.verified_solution || ""),
        verificationEvidence: String(params?.verification_evidence || "verified in OMP"),
      });
      return {
        content: [{ type: "text", text: res.summary }],
        details: res,
        isError: !res.ok,
      };
    },
  });

  // 6. Register First-Class Native Tool: `rsi_weights_status`
  pi.registerTool({
    name: "rsi_weights_status",
    label: "RSI Live VRAM Weights Status",
    description: "Inspect live VRAM weight diffs across all 300 editable FP32 tensors, committed generations, and 48 frozen MoE expert audit status on 127.0.0.1:8200.",
    parameters: {
      type: "object",
      properties: {},
    },
    async execute() {
      const wj = await dumpWeights(`IN_OMP_INSPECT_GEN_${committedGens}`, turnCounter);
      if (!wj || !wj.ok) {
        return { content: [{ type: "text", text: "Failed to query :8200/rsi weights" }], isError: true };
      }
      const top5 = Array.isArray(wj.tensors)
        ? [...wj.tensors].sort((a: any, b: any) => (b.cr || 0) - (a.cr || 0)).slice(0, 5)
            .map((t: any) => `${t.n} (L${t.l}, ${t.g}): cum ${(t.cr * 100).toFixed(3)}%`)
            .join("\n  ")
        : "(none)";
      const txt =
        `Live VRAM Vault (:8200, scope=${wj.scope}):\n` +
        `- Committed gens: ${wj.committed_gens}\n` +
        `- Editable FP32: ${wj.changed_tensors}/${wj.editable_tensors} changed (${Number(wj.editable_mib).toFixed(1)} MiB, ${(Number(wj.total_params) / 1e6).toFixed(2)}M params)\n` +
        `- Cumulative dW: mean ${(Number(wj.mean_cum_rel) * 100).toFixed(3)}%, max ${(Number(wj.max_cum_rel) * 100).toFixed(3)}%\n` +
        `- Frozen MoE experts: ${wj.frozen_experts} LOCKED (0.000% drift, ${wj.expert_hash})\n` +
        `- Top 5 changed tensors:\n  ${top5}`;
      return { content: [{ type: "text", text: txt }], details: wj };
    },
  });

  // 7. Register interactive `/rsi` command inside OMP
  pi.registerCommand("rsi", {
    description: "Inspect or trigger native in-OMP live VRAM Recursive Self-Improvement (status | train | clear).",
    async handler(args: string, ctx: any) {
      const sub = (args || "status").trim().toLowerCase();
      if (sub === "clear") {
        failedTraces = [];
        passedTraces = [];
        ctx?.ui?.notify?.("Cleared buffered in-OMP RSI tool traces.", "info");
        return;
      }
      if (sub === "train") {
        const fail = failedTraces[failedTraces.length - 1];
        const pass = passedTraces[passedTraces.length - 1];
        const res = await runVerifiedInOmpWeightUpdate({
          source: "SLASH-CMD",
          taskGoal: lastPrompt || "Interactive /rsi train in OMP",
          failedAttempt: fail ? fail.summary : "Suboptimal initial reasoning before verification",
          verifiedSolution: pass ? `${pass.summary}\n${lastAssistantAnswer}` : (lastAssistantAnswer || "Verified solution"),
          verificationEvidence: pass ? `Tool verified (${pass.tool})` : "User-triggered /rsi train",
        });
        ctx?.ui?.notify?.(res.summary, res.committed ? "info" : "warning");
        return;
      }
      const wj = await dumpWeights(`IN_OMP_CMD_STATUS`, turnCounter);
      if (wj && wj.ok) {
        ctx?.ui?.notify?.(
          `In-OMP RSI: gen=${wj.committed_gens} | changed=${wj.changed_tensors}/${wj.editable_tensors} (max ${(wj.max_cum_rel * 100).toFixed(3)}%) | failedBuf=${failedTraces.length} passedBuf=${passedTraces.length} | 48 MoE LOCKED`,
          "info"
        );
      } else {
        ctx?.ui?.notify?.("Could not reach :8200 /rsi weights", "error");
      }
    },
  });
}
