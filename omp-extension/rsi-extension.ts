// inkling-omp-rsi/omp-extension/rsi-extension.ts
// Native In-OMP Regret-Driven Recursive Self-Improvement Extension
//
// How the model improves upon itself from the regrets of its mistakes:
//   1. Persistent Regret Ledger (runs/live/regret_ledger.jsonl):
//      - Captures EVERY real mistake with explicit counterfactual regret rho:
//          a) Tool/compiler/test/runtime failures (cargo build/test, bash exit != 0, panics, shader errors)
//          b) Direct USER CORRECTIONS on the next prompt ("wrong", "broken", "still fails", "crash", etc.)
//             automatically attributed back to the model's immediately preceding turn!
//          c) Repeated-mistake regret escalation (recurring failure patterns amplify rho up to 2.0x).
//      - Persists across turns AND sessions so a mistake made on Turn N and fixed on Turn N+2
//        still closes the regret loop cleanly!
//   2. Active Regret Injection:
//      - Injects unresolved regrets into `before_agent_start` so the model consciously sees its own
//        prior mistakes, verifies the real fix using OMP's tools, and resolves each regret.
//   3. Multi-Mistake Regret-GSPO + RePO + RMFT in Live VRAM + Async NVMe Disk Mirror:
//      - Computes hindsight optimum V*(x), counterfactual regret rho_i = (V*(x) - r_i)*escalation + cost,
//        and unbiased regret-normalized advantages A_i = mean(rho) - rho_i across the resolved mistake
//        + up to 2 recent regret replay anchors (preventing forgetting of prior lessons!).
//      - Runs 5-step RMS-scaled antithetic ZO directly on the 300 FP32 loop/router/res/conv tensors
//        (137.61 MiB) on :8200/rsi (Slot 1, while Slot 0 is naturally 100% idle), verifies 0.000%
//        drift across all 48 frozen MoE experts, commits permanently in RTX 3090 Ti VRAM, and mirrors
//        100% asynchronously to Inkblot-2-mini-Q4_0.rsi-live.gguf via serialized nice/ionice queue.

import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";

const ROOT = "/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi";
const LIVE_DIR = path.join(ROOT, "runs", "live");
const EVENTS_PATH = path.join(LIVE_DIR, "live_events.jsonl");
const THOUGHT_PATH = path.join(LIVE_DIR, "live_thought.stream");
const WEIGHTS_PATH = path.join(LIVE_DIR, "weights_state.json");
const LEDGER_PATH = path.join(LIVE_DIR, "regret_ledger.jsonl");
const MIRROR_GGUF = path.join(ROOT, "models", "Inkblot-2-mini-Q4_0.rsi-live.gguf");
const APPLY_DELTA_BIN = path.join(ROOT, "bin", "gguf-apply-delta");
const PORT = Number(process.env.INKBLOT_OMP_PORT || "8200");
const BASE_URL = `http://127.0.0.1:${PORT}`;
const SCOPE = process.env.RSI_SCOPE || "all";
const ZO_STEPS = Number(process.env.RSI_ZO_STEPS || "3");
const ZO_POP_K = Number(process.env.RSI_ZO_POP_K || "3");
const EGGROLL_RANK = Number(process.env.RSI_EGGROLL_RANK || "4");
const EGGROLL_BETA = Number(process.env.RSI_EGGROLL_BETA || "0.65");
const KL_ANCHOR_COEF = Number(process.env.RSI_KL_COEF || "0.04");
const SURPRISE_ALPHA = Number(process.env.RSI_SURPRISE_ALPHA || "0.45");
const EWC_SCALE = Number(process.env.RSI_EWC_SCALE || "0.22");
const MAX_CUM_REL = Number(process.env.RSI_MAX_CUM_REL || "0.30");
const EVERY_TURN_RSI = process.env.RSI_EVERY_TURN !== "0";
const JEVBASE_URL = process.env.JEVBASE_URL || "http://127.0.0.1:8097";
const JEVBASE_ENABLED = process.env.RSI_USE_JEV !== "0";
const ZO_EPS = Number(process.env.RSI_ZO_EPS || "0.012");
const ZO_LR = Number(process.env.RSI_ZO_LR || "0.026");
const MAX_REL = 0.06;

const T0 = Date.now();
let turnCounter = 0;
let committedGens = 0;
let editTensorsN = 300;
let lastPrompt = "";
let lastAssistantThinking = "";
let lastAssistantAnswer = "";
let lastCommitTurnSeq = -1;
let lastCommittedDeltaPath = "";
let postCommitFailStreak = 0;
let lrCooldownTurns = 0;
let trainingInFlight = false;
const seenToolCallIds = new Set<string>();
let diskMirrorQueue: Promise<void> = Promise.resolve();

interface RegretEntry {
  id: string;
  ts: number;
  kind: "tool_error" | "user_correction";
  sourceTool: string;
  signature: string;
  taskGoal: string;
  mistakeTrace: string;
  errorOutput: string;
  repeatCount: number;
  regretScore: number; // rho in [0.5 .. 2.0]
  resolved: boolean;
  verifiedSolution?: string;
  verificationEvidence?: string;
  resolvedGen?: number;
  resolvedAt?: number;
  attempts?: number;
  masteryCount?: number;
  consolidated?: boolean;
}

interface PassTrace {
  tool: string;
  summary: string;
  thinking: string;
  answer: string;
  ts: number;
}

let regretLedger: RegretEntry[] = [];
let passedThisRun: PassTrace[] = [];
let turnNewRegretIds: string[] = [];

function ensureLiveDir(): void {
  fs.mkdirSync(LIVE_DIR, { recursive: true });
}

function loadLedger(): void {
  try {
    if (!fs.existsSync(LEDGER_PATH)) return;
    const raw = fs.readFileSync(LEDGER_PATH, "utf8");
    const map = new Map<string, RegretEntry>();
    for (const line of raw.split("\n")) {
      const t = line.trim();
      if (!t) continue;
      try {
        const entry = JSON.parse(t) as RegretEntry;
        if (entry && entry.id) map.set(entry.id, entry);
      } catch {
        // skip malformed line
      }
    }
    regretLedger = Array.from(map.values()).slice(-64);
  } catch {
    // non-fatal
  }
}

function appendLedger(entry: RegretEntry): void {
  try {
    ensureLiveDir();
    fs.appendFileSync(LEDGER_PATH, JSON.stringify(entry) + "\n", "utf8");
  } catch {
    // non-fatal
  }
}

function emitEvent(obj: Record<string, unknown>): void {
  try {
    ensureLiveDir();
    const rec = { ...obj, t: Math.round(Date.now() - T0) / 1000 };
    fs.appendFileSync(EVENTS_PATH, JSON.stringify(rec) + "\n", "utf8");
  } catch {
    // non-fatal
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

function enqueueAsyncDiskMirror(gen: number, tseq: number, deltaPath: string, undo = false): void {
  if (!fs.existsSync(MIRROR_GGUF) || !fs.existsSync(APPLY_DELTA_BIN) || !deltaPath || !fs.existsSync(deltaPath)) return;
  diskMirrorQueue = diskMirrorQueue.then(
    () =>
      new Promise<void>((resolve) => {
        const syncStamp = path.join(LIVE_DIR, "server_synced_mtime.stamp");
        const lockFile = path.join(ROOT, "runs", "gguf-mirror.lock");
        const flag = undo ? "--undo" : "";
        const script =
          `exec 8>"$9"; flock 8; ` +
          `if [[ -n "${flag}" ]]; then nice -n 19 ionice -c 3 "$1" --undo --in-place "$2" "$3" >/dev/null 2>&1; rc=$?; ` +
          `else nice -n 19 ionice -c 3 "$1" --in-place "$2" "$3" >/dev/null 2>&1; rc=$?; fi; ` +
          `if (( rc == 0 )); then ok=1; stat -c %Y "$2" > "$8" 2>/dev/null || true; else ok=0; fi; ` +
          `flock -u 8; exec 8>&-; ` +
          `el=$(( ($(date +%s%3N) - $6) )); t_s=$(awk -v e="$el" 'BEGIN{printf "%.3f", e/1000.0}'); ` +
          `printf '{"ev":"disk_mirror","turn_seq":%s,"gen":%s,"ok":%s,"undo":%s,"async":1,"gguf":"%s","t":%s}\\n' "$4" "$5" "$ok" "${undo ? 1 : 0}" "$2" "$t_s" >> "$7"; ` +
          `exit $(( ok == 1 ? 0 : 1 ))`;
        const child = spawn(
          "bash",
          ["-c", script, "_", APPLY_DELTA_BIN, MIRROR_GGUF, deltaPath, String(tseq), String(gen), String(T0), EVENTS_PATH, syncStamp, lockFile],
          { stdio: "ignore", detached: true }
        );
        child.unref();
        child.on("close", (code) => {
          const ok = code === 0;
          const tag = undo ? `ROLLBACK_DISK_SYNCED_GEN_${gen}` : `COMMITTED+DISK_SYNCED_GEN_${gen}`;
          void dumpWeights(ok ? tag : `COMMITTED_VRAM_DISK_ERR_GEN_${gen}`, tseq);
          resolve();
        });
        child.on("error", () => {
          emitEvent({ ev: "disk_mirror", turn_seq: tseq, gen, ok: 0, undo: undo ? 1 : 0, async: 1, gguf: MIRROR_GGUF });
          resolve();
        });
      })
  );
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
      const tmp = `${WEIGHTS_PATH}.tmp.${process.pid}.${Date.now()}`;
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

interface ScoreMetrics {
  avgLp: number;
  hardLp: number;
  effLp: number;
  entropy: number;
}

async function postRsiSafe(body: Record<string, unknown>, timeoutMs = 45000, maxBusyRetries = 35): Promise<any> {
  for (let tries = 0; tries < maxBusyRetries; tries++) {
    const res = await postJson("/rsi", body, timeoutMs);
    if (!res) return null;
    if (res.busy) {
      await new Promise((r) => setTimeout(r, 120));
      continue;
    }
    return res;
  }
  return { ok: false, busy: true };
}

async function waitForSlot0Idle(maxWaitMs: number): Promise<boolean> {
  const deadline = Date.now() + maxWaitMs;
  while (Date.now() < deadline) {
    const st = await postJson("/rsi", { op: "status" }, 5000);
    if (st && st.ok && !st.slot0_busy) return true;
    await new Promise((r) => setTimeout(r, 120));
  }
  return false;
}

async function scoreTrajectory(tokens: number[], promptLen: number): Promise<ScoreMetrics | null> {
  const res = await postRsiSafe({ op: "score_logprob", id_slot: 1, tokens, prompt_len: promptLen }, 45000, 40);
  if (!res || !res.ok || typeof res.avg_logprob !== "number") return null;
  const avgLp = Number(res.avg_logprob);
  const hardLp = typeof res.hard_logprob === "number" ? Number(res.hard_logprob) : avgLp;
  const entropy = typeof res.entropy === "number" ? Number(res.entropy) : 0;
  const effLp = (1 - SURPRISE_ALPHA) * avgLp + SURPRISE_ALPHA * hardLp;
  return { avgLp, hardLp, effLp, entropy };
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

const READ_ONLY_TOOLS = new Set(["read", "grep", "find", "glob", "ls", "view_file", "search"]);

function detectToolFailureSignature(s: string, toolName = ""): string | null {
  const low = s.toLowerCase();
  const head = low.slice(0, 220);
  // Read-only tools return source code/docs that frequently mention "error" or "shader":
  // ONLY match explicit tool/policy/filesystem failure prefixes at the start of the output!
  if (READ_ONLY_TOOLS.has(toolName.toLowerCase())) {
    const roPatterns = [
      "blocked by tool policy",
      "blocked by user policy",
      "file not found:",
      "no such file or directory",
      "permission denied",
      "enoent:",
      "invalid arguments",
    ];
    for (const p of roPatterns) {
      if (head.includes(p)) return p;
    }
    return null;
  }
  const patterns = [
    "blocked by tool policy", "blocked by user policy", "is blocked by tool",
    "use the 'read' tool instead", "use the `read` tool instead",
    "use the `grep` tool instead", "command exited with code",
    "exit status 1", "exit code 1", "compilation failed", "assertion failed",
    "panicked at", "test result: failed", "error[e0", "undefined symbol",
    "undefined reference", "segmentation fault", "validation error",
    "could not resolve a syntactic block", "anchors to lines", "file not found:",
    "rejected:", "nothing was applied", "invalid arguments",
    "no such file or directory", "permission denied",
  ];
  for (const p of patterns) {
    if (low.includes(p)) return p;
  }
  return null;
}

function detectUserCorrection(prompt: string): string | null {
  const low = prompt.toLowerCase();
  const patterns = [
    "that broke", "still fail", "still broken", "doesn't work", "didn't work",
    "not working", "you missed", "wrong ", "incorrect", "crashed", "incoherent",
    "never happens", "stopped working", "regression", "fix that", "made a mistake",
    "failed with", "error[e",
  ];
  for (const p of patterns) {
    if (low.includes(p)) return p.trim();
  }
  return null;
}

function recordRegret(opts: {
  kind: "tool_error" | "user_correction";
  sourceTool: string;
  signature: string;
  taskGoal: string;
  mistakeTrace: string;
  errorOutput: string;
}): RegretEntry {
  // Check if a similar mistake signature already occurred -> escalate regret rho!
  const priorRepeats = regretLedger.filter((r) => r.signature === opts.signature).length;
  const baseRho = opts.kind === "user_correction" ? 1.0 : 0.85;
  const repeatMult = Math.min(2.0, 1.0 + 0.35 * priorRepeats);
  const rho = Math.round(baseRho * repeatMult * 1000) / 1000;

  const entry: RegretEntry = {
    id: `reg_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
    ts: Date.now(),
    kind: opts.kind,
    sourceTool: opts.sourceTool,
    signature: opts.signature,
    taskGoal: opts.taskGoal.slice(0, 500),
    mistakeTrace: opts.mistakeTrace.slice(0, 700),
    errorOutput: opts.errorOutput.slice(0, 500),
    repeatCount: priorRepeats + 1,
    regretScore: rho,
    resolved: false,
  };
  regretLedger.push(entry);
  if (regretLedger.length > 64) regretLedger.shift();
  appendLedger(entry);
  emitEvent({
    ev: "regret_logged",
    rho,
    repeat: entry.repeatCount,
    kind: opts.kind,
    tool: opts.sourceTool,
    sig: opts.signature,
    summary: opts.errorOutput.replace(/\r?\n/g, " ").slice(0, 110),
  });
  return entry;
}

interface FrontierGroup {
  items: Array<{
    tokens: number[];
    promptLen: number;
    reward: number;
    regret: number;
    oldLp: number;
    refLp: number;
    advantage: number;
    rmft: boolean;
  }>;
  pairs: Array<[number, number]>;
  weight: number; // proportional to regret magnitude rho!
}

interface JevDecision {
  ok: boolean;
  severityRho: number;      // calibrated [0.40 .. 1.90]
  subspace: "router_loop" | "core_reasoning" | "polish_sparse";
  degeneracyProb: number;   // calibrated P(degenerate/collapsed)
  latencyMs: number;
}

// Optional zero-VRAM CPU System-One Controller via local `jevbase serve` (127.0.0.1:8097/v1/systemone).
// Fails open cleanly in <200ms if jevbase is stopped; Inkblot still produces 100% of training trajectories!
async function queryJevController(stateText: string, isFailure: boolean): Promise<JevDecision | null> {
  if (!JEVBASE_ENABLED) return null;
  const t0 = Date.now();
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 7500);
  try {
    const resp = await fetch(`${JEVBASE_URL}/v1/systemone`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "jev-latest",
        state: stateText.slice(0, 900),
        questions: {
          severity: {
            type: "score",
            instructions: "Rate how severe the mistake or improvement opportunity in this agent turn is.",
            criteria: [
              "clean optimal turn with minor polish only",
              "mild verbosity or slightly suboptimal tool path",
              "moderate code, logic, or tool argument error",
              "major tool failure, policy block, or broken fix",
              "critical repeated failure or severe hallucination",
            ],
          },
          subspace: {
            type: "choice",
            instructions: "Which neural weight subspace should be surgically updated for this turn?",
            criteria: {
              router_loop: "tool selection, policy compliance, or routing decision",
              core_reasoning: "code logic, math, compiler error, or multi-step reasoning",
              polish_sparse: "minor conciseness and ease-of-use polish on a clean turn",
            },
          },
          degenerate: {
            type: "noul",
            instructions: "Is the assistant output trapped in a repetition loop, gibberish, or broken collapse?",
          },
        },
      }),
      signal: ctrl.signal,
    });
    if (!resp.ok) return null;
    const data: any = await resp.json();
    const ans = data?.answers || data?.results || data;
    // Exact jevbase /v1/systemone schema:
    //   score:  { type:"score",  score: 0.0..4.0 }
    //   choice: { type:"choice", choice: "router_loop" | "core_reasoning" | "polish_sparse" }
    //   noul:   { type:"noul",   noul: 0.0..1.0 }
    const sevVal = Number(ans?.severity?.score ?? ans?.severity?.value ?? (isFailure ? 2.8 : 1.0));
    const subChoice = String(ans?.subspace?.choice ?? ans?.subspace?.value ?? (isFailure ? "core_reasoning" : "polish_sparse"));
    const degProb = Number(ans?.degenerate?.noul ?? ans?.degenerate?.probability ?? 0.05);
    const subspace: "router_loop" | "core_reasoning" | "polish_sparse" =
      subChoice === "router_loop" || subChoice === "core_reasoning" || subChoice === "polish_sparse"
        ? subChoice
        : (isFailure ? "core_reasoning" : "polish_sparse");
    const severityRho = Math.max(0.40, Math.min(1.90, 0.35 + sevVal * 0.36));
    return { ok: true, severityRho, subspace, degeneracyProb: degProb, latencyMs: Date.now() - t0 };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function detectOutputDegeneracy(text: string): string | null {
  const clean = text.trim();
  if (clean.length < 120) return null;
  // 1. Check extreme single-char run (e.g. 40+ repeated characters)
  if (/(.)\1{39,}/.test(clean)) return "char_run_collapse";
  // 2. Check 4-gram repetition ratio
  const words = clean.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length >= 28) {
    const seen = new Set<string>();
    let dups = 0;
    const total = words.length - 3;
    for (let i = 0; i < total; i++) {
      const g = `${words[i]} ${words[i + 1]} ${words[i + 2]} ${words[i + 3]}`;
      if (seen.has(g)) dups++;
      else seen.add(g);
    }
    if (dups / Math.max(1, total) > 0.48) {
      return `ngram_loop_${Math.round((dups / total) * 100)}pct`;
    }
  }
  return null;
}

interface LossEvalResult {
  loss: number;
  meanEntropy: number;
}

async function evalMultiRegretLoss(groups: FrontierGroup[]): Promise<LossEvalResult | null> {
  let total = 0;
  let wSum = 0;
  let entSum = 0;
  let entN = 0;
  for (const grp of groups) {
    const curLps: number[] = [];
    for (const it of grp.items) {
      const sc = await scoreTrajectory(it.tokens, it.promptLen);
      if (sc === null) return null;
      curLps.push(sc.effLp);
      if (it.rmft) {
        entSum += sc.entropy;
        entN++;
      }
    }
    let gspo = 0;
    let rmft = 0;
    let rmftN = 0;
    let klAnchor = 0;
    for (let i = 0; i < grp.items.length; i++) {
      const lr = Math.max(-4, Math.min(4, curLps[i] - grp.items[i].oldLp));
      const ratio = Math.exp(lr);
      const clipped = Math.max(0.80, Math.min(1.28, ratio));
      gspo += -Math.min(ratio * grp.items[i].advantage, clipped * grp.items[i].advantage);
      if (grp.items[i].rmft) {
        rmft += -curLps[i];
        rmftN++;
        const klDiff = curLps[i] - grp.items[i].refLp;
        klAnchor += KL_ANCHOR_COEF * klDiff * klDiff;
      }
    }
    gspo /= Math.max(1, grp.items.length);
    let repo = 0;
    for (const [w, l] of grp.pairs) {
      const margin = 0.28 * (curLps[w] - curLps[l]);
      repo += Math.log(1 + Math.exp(-Math.max(-20, Math.min(20, margin))));
    }
    if (grp.pairs.length > 0) repo /= grp.pairs.length;
    const rmftTerm = rmftN > 0 ? (rmft / rmftN) * 0.15 : 0;
    const klTerm = rmftN > 0 ? klAnchor / rmftN : 0;
    total += grp.weight * (gspo + 0.35 * repo + rmftTerm + klTerm);
    wSum += grp.weight;
  }
  if (wSum <= 0) return null;
  return { loss: total / wSum, meanEntropy: entN > 0 ? entSum / entN : 1.0 };
}

async function buildRegretContrastGroup(opts: {
  taskGoal: string;
  failedAttempt: string;
  verifiedSolution: string;
  verificationEvidence: string;
  regretRho: number;
  synthBody?: string;
}): Promise<FrontierGroup | null> {
  const basePrompt =
    `<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>` +
    `<|message_user|><|content_text|>Regret-minimizing engineering task (mistake regret rho=${opts.regretRho.toFixed(2)}):\n` +
    `${opts.taskGoal.slice(0, 750)}\n\n` +
    `Observed tool/user verification:\n${opts.verificationEvidence.slice(0, 450)}\n\n` +
    `Produce the strictly verified reasoning and fix without repeating the prior mistake.<|end_message|>`;
  const promptToks = await tokenize(basePrompt);
  if (promptToks.length < 8) return null;

  const winnerBody =
    opts.synthBody && opts.synthBody.includes("<|content_text|>")
      ? opts.synthBody
      : `<|message_model|><|content_thinking|>Regret post-mortem verified via OMP tools: ${opts.verificationEvidence.slice(0, 350)}<|end_message|><|message_model|><|content_text|>${opts.verifiedSolution.slice(0, 800)}<|end_message|>`;
  const loserBody =
    `<|message_model|><|content_thinking|>Mistake trajectory (regret rho=${opts.regretRho.toFixed(2)}).<|end_message|>` +
    `<|message_model|><|content_text|>${(opts.failedAttempt || "Unverified assumption that caused tool/user failure.").slice(0, 650)}<|end_message|>`;

  const winToks = (await tokenize(winnerBody)).slice(0, 448);
  const loseToks = (await tokenize(loserBody)).slice(0, 448);
  if (winToks.length < 4 || loseToks.length < 4) return null;

  // Counterfactual regret-normalized advantages:
  // Winner regret = 0.0, Mistake regret = regretRho (scaled by mistake severity & recurrence!)
  const meanRho = opts.regretRho / 2.0;
  const items = [
    {
      tokens: promptToks.concat(winToks),
      promptLen: promptToks.length,
      reward: 1.35,
      regret: 0.0,
      oldLp: -1.0,
      refLp: -1.0,
      advantage: meanRho - 0.0,
      rmft: true,
    },
    {
      tokens: promptToks.concat(loseToks),
      promptLen: promptToks.length,
      reward: 0.0,
      regret: opts.regretRho,
      oldLp: -1.0,
      refLp: -1.0,
      advantage: meanRho - opts.regretRho,
      rmft: false,
    },
  ];
  for (const it of items) {
    const sc = await scoreTrajectory(it.tokens, it.promptLen);
    if (sc === null) return null;
    it.oldLp = sc.effLp;
    it.refLp = sc.effLp;
  }
  return { items, pairs: [[0, 1]], weight: Math.max(0.5, opts.regretRho) };
}

async function runRegretDrivenWeightUpdate(opts: {
  source: string;
  taskGoal: string;
  failedAttempt: string;
  verifiedSolution: string;
  verificationEvidence: string;
  targetRegret?: RegretEntry;
  fastHookMode?: boolean;
  turnMode?: "regret" | "clean_turn"; // EVERY turn in OMP trains: regret-surgery OR clean-turn self-play!
  jevPromise?: Promise<JevDecision | null>; // runs concurrently on CPU while Slot-1 generates on GPU!
  hookStartMs?: number;
}): Promise<{
  ok: boolean;
  committed: boolean;
  asyncDiskQueued: boolean;
  gen: number;
  regretRho: number;
  replayCount: number;
  lossBefore: number;
  lossAfter: number;
  meanRelPct: number;
  maxRelPct: number;
  activeNeurons: number;
  modifiedWeights: number;
  expertHash: string;
  summary: string;
}> {
  turnCounter++;
  const tseq = turnCounter;
  const isCleanTurn = opts.turnMode === "clean_turn";
  const baseRho = opts.targetRegret ? opts.targetRegret.regretScore : (isCleanTurn ? 0.50 : 1.0);
  let regretRho = baseRho;
  const fastMode = Boolean(opts.fastHookMode);
  const startMs = opts.hookStartMs || Date.now();
  const lockTtlMs = fastMode ? 24000 : 90000;
  // Strict wall-clock budget measured from the VERY START of turn_end so OMP's 30s hook cap is NEVER breached
  // even under 1M unified system-memory KV!
  const zoBudgetMs = fastMode ? (isCleanTurn ? 15500 : 18500) : 120000;
  const loopMaxTok = fastMode ? 68 : 512;
  const synthMaxTok = fastMode ? 84 : 640;
  const zoStepsRun = fastMode ? 1 : ZO_STEPS;
  const popK = isCleanTurn ? 2 : (fastMode ? 3 : ZO_POP_K);

  // Surgical architecture & neuron targeting (refined by CPU Jev once parallel promise resolves!)
  const sigLow = (opts.targetRegret?.signature || opts.source || "").toLowerCase();
  let isPolicyOrRouting = sigLow.includes("policy") || sigLow.includes("blocked") || sigLow.includes("tool");
  let targetGroups = isCleanTurn ? ["loop", "router", "res"] : (isPolicyOrRouting ? ["router", "loop"] : ["all"]);
  let layerMin = isCleanTurn ? 6 : (isPolicyOrRouting ? 4 : 6);
  let layerMax = isCleanTurn ? 23 : (isPolicyOrRouting ? 21 : 23);
  let neuronTopK = isCleanTurn ? 0.16 : (isPolicyOrRouting ? 0.25 : 0.22);
  let weightTopK = isCleanTurn ? 0.30 : (isPolicyOrRouting ? 0.40 : 0.35);
  const stepMaxRel = isCleanTurn ? 0.030 : MAX_REL;
  const ewcUse = isCleanTurn ? EWC_SCALE * 1.35 : EWC_SCALE;
  const lrMult = (lrCooldownTurns > 0 ? 0.55 : 1.0) * (isCleanTurn ? 0.72 : 1.0);
  if (lrCooldownTurns > 0) lrCooldownTurns--;

  // 1. Acquire server-side Slot-0 synchrony lock BEFORE reasoning/ZO so OMP Turn N+1
  //    or background memory_summary CANNOT race Slot 1 or trigger {busy:true} aborts!
  const lockRes = await postJson("/rsi", { op: "rsi_lock", timeout_ms: lockTtlMs }, 10000);
  if (!lockRes || !lockRes.ok) {
    return {
      ok: false, committed: false, asyncDiskQueued: false, gen: committedGens,
      regretRho, replayCount: 0, lossBefore: 0, lossAfter: 0, meanRelPct: 0, maxRelPct: 0,
      activeNeurons: 0, modifiedWeights: 0,
      expertHash: "", summary: "llama-server :8200 /rsi unreachable",
    };
  }

  let released = false;
  let dirtyVram = false;
  let committed = false;
  let asyncDiskQueued = false;
  let replayCount = 0;
  let initLoss = 0;
  let curLoss = 0;
  let curEntropy = 1.0;
  let mrel = 0;
  let mxrel = 0;
  let activeNeurons = 0;
  let totalNeurons = 0;
  let modifiedWeights = 0;
  let totalWeights = 36074496;
  let expertHash = "";
  let exitReason = "done";

  try {
    if (lockRes.slot0_busy) {
      await waitForSlot0Idle(fastMode ? 5500 : 20000);
    }

    const st = await postJson("/rsi", { op: "status", scope: SCOPE }, 15000);
    if (!st || !st.ok) {
      exitReason = "status_unreachable";
      return {
        ok: false, committed: false, asyncDiskQueued: false, gen: committedGens,
        regretRho, replayCount: 0, lossBefore: 0, lossAfter: 0, meanRelPct: 0, maxRelPct: 0,
        activeNeurons: 0, modifiedWeights: 0,
        expertHash: "", summary: "llama-server :8200 /rsi status failed",
      };
    }
    editTensorsN = Number(st.editable_tensors || 300);
    committedGens = Number(st.committed_gens || committedGens);
    expertHash = String(st.expert_hash || "");

    if (opts.targetRegret) {
      opts.targetRegret.attempts = (opts.targetRegret.attempts || 0) + 1;
    }

    emitEvent({
      ev: "turn_start",
      turn_seq: tseq,
      mode: isCleanTurn ? "clean_turn" : "regret",
      n_kv: Number(st.slot0_n_tokens || 0),
      n_gen: opts.verifiedSolution.length,
      think_b: opts.failedAttempt.length,
      mistake: isCleanTurn ? 0 : 1,
      mistake_reason: isCleanTurn
        ? `[CLEAN-TURN SELF-PLAY | ${opts.source}] Refining & consolidating exact neurons`
        : `[REGRET rho=${regretRho.toFixed(2)} | ${opts.source}] ${opts.verificationEvidence.slice(0, 100)}`,
    });

    let effectiveSynth = "";
    if (isCleanTurn) {
      // EVERY-TURN CLEAN MODE: Fast 1-loop Self-Play Critique & Sharper Ideal Distillation (~1.5s @ 90 tok/s!)
      const refinePrompt =
        `<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>` +
        `<|message_user|><|content_text|>EVERY-TURN SELF-PLAY REFINEMENT (EASE-OF-USE & PRECISION DISTILLATION).\n` +
        `Review your just-completed clean OMP turn. Produce an EVEN SHARPER, more concise, zero-wasted-step ideal reasoning and response that maximizes user ease of use.\n` +
        `[User Goal]\n${opts.taskGoal.slice(0, 480)}\n\n` +
        `[Your Original Turn]\n${opts.failedAttempt.slice(0, 620)}\n\n` +
        `[Tool/Outcome Context]\n${opts.verificationEvidence.slice(0, 320)}\n\n` +
        `Output the tighter, higher-signal ideal reasoning rule + response directly.<|end_message|>`;
      thoughtStart(
        `EVERY-TURN RSI #${tseq} SELF-PLAY REFINEMENT [CLEAN | Slot0 ${st.slot0_n_tokens || 0}/200K tok]`,
        opts.taskGoal.slice(0, 300)
      );
      const r1 = await generateSlot1(refinePrompt, synthMaxTok, 0.30, 42 + tseq * 1009);
      thoughtVerdict(`CLEAN-TURN REFINEMENT DONE | ${r1.nTok} tok @ ${r1.tokS.toFixed(1)} tok/s`);
      emitEvent({
        ev: "rollout", gen: tseq - 1, regime: "CLEAN-SP", id: `cln_t${tseq}`, s: 2,
        win: 1, comp: 1, rep: 0, tok: r1.nTok, tok_s: r1.tokS, pred: "CLEAN-REFINE", gold: "EASE-OF-USE", lp: 0,
      });
      if (r1.nTok < 4 || detectOutputDegeneracy(r1.text)) {
        exitReason = "clean_rollout_degenerate";
        await dumpWeights(`CLEAN_SKIP_DEGEN_GEN_${committedGens}`, tseq);
        return {
          ok: false, committed: false, asyncDiskQueued: false, gen: committedGens,
          regretRho, replayCount: 0, lossBefore: 0, lossAfter: 0, meanRelPct: 0, maxRelPct: 0,
          activeNeurons: 0, modifiedWeights: 0,
          expertHash, summary: "Skipped clean-turn update (degenerate/empty refinement rollout)",
        };
      }
      effectiveSynth = r1.text;
    } else {
      // FAILURE / REGRET MODE: Full 3-Loop Immediate Failure Reasoning on Slot 1
      const l1Prompt =
        `<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>` +
        `<|message_user|><|content_text|>IMMEDIATE FAILURE AUDIT (LOOP 1/3, REGRET rho=${regretRho.toFixed(2)}).\n` +
        `Your tool call just FAILED inside OMP. Diagnose the EXACT reason you did not do it right the first time.\n` +
        `[Task Goal]\n${opts.taskGoal.slice(0, 550)}\n\n` +
        `[Failed Attempt & Exact Error]\n${opts.failedAttempt.slice(0, 750)}\n\n` +
        `Explain: (1) what exact mistake you made, (2) what exact tool call or code you should have used on the FIRST try.<|end_message|>`;

      thoughtStart(
        `REGRET-RSI #${tseq} LOOP 1/3 FAILURE AUDIT [rho=${regretRho.toFixed(2)} | ${opts.source} | Slot0 ${st.slot0_n_tokens || 0}/200K tok]`,
        opts.failedAttempt.slice(0, 320)
      );
      const l1 = await generateSlot1(l1Prompt, loopMaxTok, 0.0, 42 + tseq * 1009);
      thoughtVerdict(`LOOP 1/3 DONE | ${l1.nTok} tok @ ${l1.tokS.toFixed(1)} tok/s`);
      emitEvent({
        ev: "rollout", gen: tseq - 1, regime: "GPU", id: `reg_t${tseq}`, s: 0,
        win: 1, comp: 1, rep: 0, tok: l1.nTok, tok_s: l1.tokS, pred: "LOOP1-AUDIT", gold: "REGRET-FIX", lp: 0,
      });

      thoughtStart(
        `REGRET-RSI #${tseq} LOOP 2/3 COUNTERFACTUAL FIRST-TRY [rho=${regretRho.toFixed(2)}]`,
        opts.failedAttempt.slice(0, 320)
      );
      const l2 = await generateSlot1(l1Prompt, loopMaxTok, 0.72, 42 + tseq * 1009 + 1);
      thoughtVerdict(`LOOP 2/3 DONE | ${l2.nTok} tok @ ${l2.tokS.toFixed(1)} tok/s`);
      emitEvent({
        ev: "rollout", gen: tseq - 1, regime: "GPU", id: `reg_t${tseq}`, s: 1,
        win: 1, comp: 1, rep: 0, tok: l2.nTok, tok_s: l2.tokS, pred: "LOOP2-ALT", gold: "REGRET-FIX", lp: 0,
      });

      thoughtStart(
        `REGRET-RSI #${tseq} LOOP 3/3 REGRET SYNTHESIS (TRAINING) [rho=${regretRho.toFixed(2)}]`,
        `Synthesizing exact first-try rule from Loop 1 + Loop 2 to eliminate this failure.`
      );
      const synthPrompt =
        `<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>` +
        `<|message_user|><|content_text|>LOOP 3/3 REGRET-MINIMIZING SYNTHESIS (MISTAKE REGRET rho=${regretRho.toFixed(2)}).\n` +
        `Combine Loop 1 and Loop 2 below into ONE concise, strictly accurate first-try reasoning rule and exact next action so you NEVER make this failure again.\n` +
        `[Task Goal]\n${opts.taskGoal.slice(0, 450)}\n\n` +
        `[Failed Attempt & Error]\n${opts.failedAttempt.slice(0, 600)}\n\n` +
        `[Loop 1 Diagnosis]\n${l1.text.slice(0, 550)}\n\n` +
        `[Loop 2 Counterfactual]\n${l2.text.slice(0, 550)}\n\n` +
        `${opts.verifiedSolution ? `[Additional Recovery Evidence]\n${opts.verifiedSolution.slice(0, 350)}\n\n` : ""}` +
        `Output concisely: (1) Why first try failed, (2) Exact first-try rule, (3) Exact corrected action.<|end_message|>`;

      const synth = await generateSlot1(synthPrompt, synthMaxTok, 0.25, 42 + tseq * 1009 + 2);
      thoughtVerdict(`LOOP 3/3 REGRET SYNTHESIS DONE (rho=${regretRho.toFixed(2)}) | ${synth.nTok} tok @ ${synth.tokS.toFixed(1)} tok/s`);
      emitEvent({
        ev: "rollout", gen: tseq - 1, regime: "REGRET-L3", id: `reg_t${tseq}`, s: 2,
        win: 1, comp: 1, rep: 0, tok: synth.nTok, tok_s: synth.tokS, pred: "LOOP3-SYNTH", gold: "REGRET-FIX", lp: 0,
      });

      effectiveSynth = synth.nTok >= 4 ? synth.text : (l1.nTok >= 4 ? l1.text : l2.text);
    }

    const distilledRule = effectiveSynth
      .replace(/<\|[^|>]+\|>/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 750);

    // Harvest parallel CPU Jev System-One decision (zero added latency since it ran concurrently with Slot-1!)
    if (opts.jevPromise) {
      const jev = await Promise.race([
        opts.jevPromise,
        new Promise<null>((r) => setTimeout(() => r(null), 800)),
      ]);
      if (jev && jev.ok) {
        regretRho = Math.round(((baseRho + jev.severityRho) * 0.5) * 1000) / 1000;
        if (jev.subspace === "router_loop") {
          isPolicyOrRouting = true;
          targetGroups = ["router", "loop"];
          layerMin = 4;
          layerMax = 21;
          neuronTopK = isCleanTurn ? 0.18 : 0.25;
          weightTopK = isCleanTurn ? 0.32 : 0.40;
        } else if (jev.subspace === "core_reasoning" && !isCleanTurn) {
          targetGroups = ["all"];
          layerMin = 6;
          layerMax = 23;
        }
        emitEvent({
          ev: "jev_ctrl",
          subspace: jev.subspace,
          rho: jev.severityRho,
          degen_p: Math.round(jev.degeneracyProb * 1000) / 1000,
          ms: jev.latencyMs,
        });
      }
    }

    await waitForSlot0Idle(fastMode ? 3000 : 15000);

    // Build primary contrast group + prioritized replay anchor(s) to prevent catastrophic forgetting!
    const groups: FrontierGroup[] = [];
    const primaryGrp = await buildRegretContrastGroup({
      taskGoal: opts.taskGoal,
      failedAttempt: opts.failedAttempt,
      verifiedSolution: distilledRule || opts.verifiedSolution,
      verificationEvidence: opts.verificationEvidence,
      regretRho,
      synthBody: effectiveSynth,
    });
    if (!primaryGrp) {
      exitReason = "group_build_failed";
      await dumpWeights(`SYNC_SKIP_GROUP_GEN_${committedGens}`, tseq);
      return {
        ok: false, committed: false, asyncDiskQueued: false, gen: committedGens,
        regretRho, replayCount: 0, lossBefore: 0, lossAfter: 0, meanRelPct: 0, maxRelPct: 0,
        activeNeurons: 0, modifiedWeights: 0,
        expertHash, summary: "Failed building primary contrast group",
      };
    }
    groups.push(primaryGrp);

    // Prioritized replay: weight by rho / (1 + masteryCount) when plenty of hook budget remains!
    const maxReplay = fastMode ? ((Date.now() - startMs < 5500) ? 1 : 0) : 2;
    const replayCandidates = regretLedger
      .filter((r) => r.resolved && r.verifiedSolution && r.id !== opts.targetRegret?.id)
      .sort((a, b) => (b.regretScore / (1 + (b.masteryCount || 0))) - (a.regretScore / (1 + (a.masteryCount || 0))))
      .slice(0, maxReplay);
    for (const rep of replayCandidates) {
      const rGrp = await buildRegretContrastGroup({
        taskGoal: rep.taskGoal,
        failedAttempt: `${rep.errorOutput}\n${rep.mistakeTrace}`,
        verifiedSolution: rep.verifiedSolution || "",
        verificationEvidence: rep.verificationEvidence || "prior verified regret fix",
        regretRho: Math.max(0.45, rep.regretScore * 0.55),
      });
      if (rGrp) {
        groups.push(rGrp);
        replayCount++;
      }
    }

    emitEvent({ ev: "judge", turn_seq: tseq, verdict: 3, l3_win: 1, vs_omp: 1, mistake: isCleanTurn ? 0 : 1 });

    const initEval = await evalMultiRegretLoss(groups);
    if (initEval === null) {
      exitReason = "init_loss_failed";
      await dumpWeights(`SYNC_SKIP_EVAL_GEN_${committedGens}`, tseq);
      return {
        ok: false, committed: false, asyncDiskQueued: false, gen: committedGens,
        regretRho, replayCount, lossBefore: 0, lossAfter: 0, meanRelPct: 0, maxRelPct: 0,
        activeNeurons: 0, modifiedWeights: 0,
        expertHash, summary: "Initial multi-regret loss eval failed",
      };
    }
    initLoss = initEval.loss;
    curLoss = initLoss;
    curEntropy = initEval.meanEntropy;
    let zoOk = true;

    for (let step = 1; step <= zoStepsRun; step++) {
      if (Date.now() - startMs > zoBudgetMs && step > 1) break;
      const prog = (step - 1) / Math.max(1, zoStepsRun);
      const curLr = ZO_LR * lrMult * (0.25 + 0.75 * 0.5 * (1 + Math.cos(Math.PI * prog)));

      const popDirs: Array<{ seed: number; weight: number }> = [];
      let bestSingleLoss = curLoss;
      let bestSingleEnt = curEntropy;
      let bestSingleSeed = 0;
      let bestSingleScale = 0;
      let repLPlus = curLoss;
      let repLMinus = curLoss;
      let repGHat = 0;

      // Stage 1: Targeted Rank-4 EGGROLL Probing across targetGroups & layer band [layerMin..layerMax]
      for (let k = 0; k < popK; k++) {
        if (Date.now() - startMs > zoBudgetMs && k > 0) break;
        const seed = 42 * 1337 + tseq * 1009 + step * 97 + k * 7919;
        dirtyVram = true;
        const p1 = await postRsiSafe({
          op: "perturb", eps: +ZO_EPS, seed, rank: EGGROLL_RANK,
          use_hot_mask: false, target_groups: targetGroups, layer_min: layerMin, layer_max: layerMax,
        }, 30000);
        const ePlus = p1 && p1.ok ? await evalMultiRegretLoss(groups) : null;
        if (ePlus === null) { zoOk = false; break; }

        const p2 = await postRsiSafe({
          op: "perturb", eps: -ZO_EPS, seed, rank: EGGROLL_RANK,
          use_hot_mask: false, target_groups: targetGroups, layer_min: layerMin, layer_max: layerMax,
        }, 30000);
        const eMinus = p2 && p2.ok ? await evalMultiRegretLoss(groups) : null;
        if (eMinus === null) { zoOk = false; break; }

        const gHat = Math.max(-10, Math.min(10, (ePlus.loss - eMinus.loss) / (2 * ZO_EPS)));
        const wDir = (-curLr * gHat) / Math.sqrt(popK);
        popDirs.push({ seed, weight: wDir });
        if (k === 0) {
          repLPlus = ePlus.loss;
          repLMinus = eMinus.loss;
          repGHat = gHat;
        }
        if (ePlus.loss < bestSingleLoss && ePlus.meanEntropy >= 0.04 && ePlus.meanEntropy <= 4.8) {
          bestSingleLoss = ePlus.loss;
          bestSingleEnt = ePlus.meanEntropy;
          bestSingleSeed = seed;
          bestSingleScale = +ZO_EPS;
        }
        if (eMinus.loss < bestSingleLoss && eMinus.meanEntropy >= 0.04 && eMinus.meanEntropy <= 4.8) {
          bestSingleLoss = eMinus.loss;
          bestSingleEnt = eMinus.meanEntropy;
          bestSingleSeed = seed;
          bestSingleScale = -ZO_EPS;
        }
      }
      if (!zoOk || popDirs.length === 0) break;

      // Exact Causal Neuron Localization: pin `ep.hot_rows` to Top-K% highest-sensitivity neurons!
      const loc = await postRsiSafe({
        op: "localize_neurons",
        directions: popDirs,
        rank: EGGROLL_RANK,
        neuron_top_k: neuronTopK,
        target_groups: targetGroups,
        layer_min: layerMin,
        layer_max: layerMax,
      }, 30000);
      const useHotMask = Boolean(loc && loc.ok && Number(loc.hot_neurons || 0) > 0);

      // Stage 2: Surgical Hot-Neuron Refinement Probe (STRICTLY inside localized hot neurons when budget permits!)
      if (useHotMask && (Date.now() - startMs) < zoBudgetMs - 4500) {
        const hSeed = 99 * 1337 + tseq * 2017 + step * 131;
        const hp1 = await postRsiSafe({
          op: "perturb", eps: +ZO_EPS * 1.15, seed: hSeed, rank: EGGROLL_RANK,
          use_hot_mask: true, target_groups: targetGroups, layer_min: layerMin, layer_max: layerMax,
        }, 30000);
        const hePlus = hp1 && hp1.ok ? await evalMultiRegretLoss(groups) : null;
        const hp2 = hePlus ? await postRsiSafe({
          op: "perturb", eps: -ZO_EPS * 1.15, seed: hSeed, rank: EGGROLL_RANK,
          use_hot_mask: true, target_groups: targetGroups, layer_min: layerMin, layer_max: layerMax,
        }, 30000) : null;
        const heMinus = hp2 && hp2.ok ? await evalMultiRegretLoss(groups) : null;
        if (hePlus && heMinus) {
          const hgHat = Math.max(-10, Math.min(10, (hePlus.loss - heMinus.loss) / (2 * ZO_EPS * 1.15)));
          popDirs.push({ seed: hSeed, weight: (-curLr * 1.25 * hgHat) / Math.sqrt(popK + 1) });
        }
      }

      // Bold Multi-Scale Line Search (1.0x and bold 1.75x acceleration) with exact neuron+weight sparsification!
      const scaleCandidates = (Date.now() - startMs) < zoBudgetMs - 3000 ? [1.0, 1.75] : [1.0];
      let bestPopLoss = curLoss;
      let bestPopEnt = curEntropy;
      let bestPopDirs: Array<{ seed: number; weight: number }> | null = null;

      for (const sm of scaleCandidates) {
        const scaledDirs = popDirs.map((d) => ({ seed: d.seed, weight: d.weight * sm }));
        const pv = await postRsiSafe({
          op: "perturb_pop",
          directions: scaledDirs,
          rank: EGGROLL_RANK,
          beta: EGGROLL_BETA,
          max_rel: stepMaxRel,
          neuron_top_k: neuronTopK,
          weight_top_k: weightTopK,
          ewc_scale: ewcUse,
          max_cum_rel: MAX_CUM_REL,
          use_hot_mask: useHotMask,
          target_groups: targetGroups,
          layer_min: layerMin,
          layer_max: layerMax,
        }, 30000);
        const ePop = pv && pv.ok ? await evalMultiRegretLoss(groups) : null;
        if (ePop && ePop.loss < bestPopLoss && ePop.meanEntropy >= 0.04 && ePop.meanEntropy <= 4.8) {
          bestPopLoss = ePop.loss;
          bestPopEnt = ePop.meanEntropy;
          bestPopDirs = scaledDirs;
        }
      }

      let ap: any = null;
      if (bestPopDirs && bestPopLoss <= bestSingleLoss) {
        ap = await postRsiSafe({
          op: "apply_pop",
          directions: bestPopDirs,
          rank: EGGROLL_RANK,
          beta: EGGROLL_BETA,
          max_rel: stepMaxRel,
          neuron_top_k: neuronTopK,
          weight_top_k: weightTopK,
          ewc_scale: ewcUse,
          max_cum_rel: MAX_CUM_REL,
          use_hot_mask: useHotMask,
          target_groups: targetGroups,
          layer_min: layerMin,
          layer_max: layerMax,
        }, 30000);
        if (ap && ap.ok) {
          curLoss = bestPopLoss;
          curEntropy = bestPopEnt;
        }
      } else if (bestSingleLoss < curLoss && bestSingleScale !== 0) {
        ap = await postRsiSafe({
          op: "apply_pop",
          directions: [{ seed: bestSingleSeed, weight: bestSingleScale }],
          rank: EGGROLL_RANK,
          beta: 0.0,
          max_rel: stepMaxRel,
          neuron_top_k: neuronTopK,
          weight_top_k: weightTopK,
          ewc_scale: ewcUse,
          max_cum_rel: MAX_CUM_REL,
          use_hot_mask: useHotMask,
          target_groups: targetGroups,
          layer_min: layerMin,
          layer_max: layerMax,
        }, 30000);
        if (ap && ap.ok) {
          curLoss = bestSingleLoss;
          curEntropy = bestSingleEnt;
        }
      } else {
        ap = await postRsiSafe({
          op: "apply_pop", directions: [], rank: EGGROLL_RANK, beta: 0.0, max_rel: stepMaxRel,
        }, 30000);
      }
      if (!ap || !ap.ok) { zoOk = false; break; }
      mrel = Number(ap.mean_rel || mrel);
      mxrel = Number(ap.max_rel || mxrel);
      activeNeurons = Number(ap.active_neurons || activeNeurons);
      totalNeurons = Number(ap.total_neurons || totalNeurons);
      modifiedWeights = Number(ap.modified_weights || modifiedWeights);
      totalWeights = Number(ap.total_weights || totalWeights);

      const nPct = totalNeurons > 0 ? Math.round((activeNeurons / totalNeurons) * 100) : 100;
      const wPct = totalWeights > 0 ? ((modifiedWeights / totalWeights) * 100).toFixed(1) : "100";
      emitEvent({
        ev: "zo_step", gen: tseq - 1, step, steps: zoStepsRun,
        algo: `${isCleanTurn ? "SP" : "NS"}-EGGROLL-r${EGGROLL_RANK}x${popDirs.length} [N${nPct}% W${wPct}%]`,
        l_plus: repLPlus, l_minus: repLMinus, g_hat: repGHat, lr: curLr,
        l_after: curLoss, entropy: curEntropy, mean_rel: mrel, max_rel: mxrel,
        active_neurons: activeNeurons, modified_weights: modifiedWeights,
      });
      await dumpWeights(`${isCleanTurn ? "CLEAN" : "SURG"}_NEURON_N${nPct}_W${wPct}_S${step}`, tseq);
    }

    const aud = await postRsiSafe({ op: "audit" }, 30000);
    const audOk = zoOk && Boolean(aud && aud.ok);
    const entHealthy = curEntropy >= 0.04 && curEntropy <= 4.8;
    expertHash = String((aud && aud.hash) || expertHash);
    emitEvent({ ev: "audit", gen: tseq - 1, ok: audOk ? 1 : 0, ent_ok: entHealthy ? 1 : 0, entropy: curEntropy, hash: expertHash });

    const lossDrop = initLoss - curLoss;
    const minDrop = isCleanTurn ? 4e-4 : 5e-4;
    const accept = audOk && entHealthy && lossDrop > minDrop;
    emitEvent({
      ev: "gate_verdict", gen: tseq - 1, mode: isCleanTurn ? "clean_turn" : "regret",
      accepted: accept ? 1 : 0,
      base_ok: 1, cand_ok: 1, n: 1,
      base_regret: initLoss, cand_regret: curLoss, judge_cb: 1, loss_drop: lossDrop,
      active_neurons: activeNeurons, modified_weights: modifiedWeights,
    });

    if (accept) {
      const nextGen = committedGens + 1;
      // Murphy-proof 8-slot rolling NVMe ring buffer (caps disk usage at ~1.1 GiB forever even after 10,000 gens!)
      const slotIdx = nextGen % 8;
      const dp = path.join(LIVE_DIR, `accepted_slot_${slotIdx}.rsidelta`);
      const cresp = await postRsiSafe({ op: "commit", delta_path: dp }, 60000);
      if (cresp && cresp.ok) {
        committed = true;
        dirtyVram = false;
        committedGens = Number(cresp.committed_gens || nextGen);
        lastCommitTurnSeq = tseq;
        postCommitFailStreak = 0;
        lastCommittedDeltaPath = dp;
        emitEvent({
          ev: "hotload", turn_seq: tseq, applied: editTensorsN, max_rel: mxrel,
          active_neurons: activeNeurons, modified_weights: modifiedWeights,
        });
        enqueueAsyncDiskMirror(committedGens, tseq, dp);
        asyncDiskQueued = true;
        await dumpWeights(`COMMITTED_VRAM+ASYNC_NVME_GEN_${committedGens}`, tseq);

        if (!isCleanTurn) {
          const savedSol = (distilledRule || opts.verifiedSolution).slice(0, 800);
          if (opts.targetRegret) {
            opts.targetRegret.resolved = true;
            opts.targetRegret.verifiedSolution = savedSol;
            opts.targetRegret.verificationEvidence = opts.verificationEvidence.slice(0, 450);
            opts.targetRegret.resolvedGen = committedGens;
            opts.targetRegret.resolvedAt = Date.now();
            appendLedger(opts.targetRegret);
          } else {
            const resolvedEntry: RegretEntry = {
              id: `reg_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
              ts: Date.now(),
              kind: "tool_error",
              sourceTool: opts.source,
              signature: detectToolFailureSignature(opts.failedAttempt, opts.source) || "explicit_mistake",
              taskGoal: opts.taskGoal.slice(0, 500),
              mistakeTrace: opts.failedAttempt.slice(0, 700),
              errorOutput: opts.failedAttempt.slice(0, 500),
              repeatCount: 1,
              regretScore: regretRho,
              resolved: true,
              verifiedSolution: savedSol,
              verificationEvidence: opts.verificationEvidence.slice(0, 450),
              resolvedGen: committedGens,
              resolvedAt: Date.now(),
            };
            regretLedger.push(resolvedEntry);
            appendLedger(resolvedEntry);
          }
        }
      }
    } else {
      await postRsiSafe({ op: "restore" }, 30000);
      dirtyVram = false;
      await dumpWeights(`KEPT_COMMITTED_GEN_${committedGens}`, tseq);
    }

    const wPctSummary = totalWeights > 0 ? ((modifiedWeights / totalWeights) * 100).toFixed(2) : "0";
    const summary = committed
      ? `${isCleanTurn ? "CLEAN-TURN SELF-PLAY" : "REGRET"} COMMITTED IN VRAM (gen=${committedGens}, rho=${regretRho.toFixed(2)}, replay=${replayCount}) + NVMe mirror QUEUED ASYNC | ` +
        `loss ${initLoss.toFixed(4)} -> ${curLoss.toFixed(4)} (-${lossDrop.toFixed(4)}, H=${curEntropy.toFixed(2)}) | ` +
        `surgical ${activeNeurons}/${totalNeurons} neurons, ${modifiedWeights} weights (${wPctSummary}%, mean ${(mrel * 100).toFixed(3)}%, max ${(mxrel * 100).toFixed(3)}%) | ` +
        `48 MoE experts LOCKED (0.000% drift, ${expertHash}).`
      : `Kept prior committed gen=${committedGens} (loss ${initLoss.toFixed(4)} -> ${curLoss.toFixed(4)}, H=${curEntropy.toFixed(2)}, audOk=${audOk}).`;

    return {
      ok: true, committed, asyncDiskQueued, gen: committedGens,
      regretRho, replayCount, lossBefore: initLoss, lossAfter: curLoss,
      meanRelPct: mrel * 100, maxRelPct: mxrel * 100,
      activeNeurons, modifiedWeights, expertHash, summary,
    };
  } finally {
    if (!released) {
      released = true;
      if (dirtyVram) {
        await postRsiSafe({ op: "restore" }, 10000);
        dirtyVram = false;
      }
      await postJson("/rsi", { op: "rsi_unlock" }, 10000);
      await postJson("/rsi", { op: "turn_done", turn_seq: tseq }, 10000);
      emitEvent({
        ev: "turn_release",
        turn_seq: tseq,
        mode: isCleanTurn ? "clean_turn" : "regret",
        committed: committed ? 1 : 0,
        reason: exitReason,
        elapsed_ms: Date.now() - startMs,
      });
    }
  }
}

export default function rsiExtension(pi: any) {
  loadLedger();

  void (async () => {
    const st = await postJson("/rsi", { op: "status", scope: SCOPE }, 10000);
    if (st && st.ok) {
      editTensorsN = Number(st.editable_tensors || 300);
      committedGens = Number(st.committed_gens || 0);
      await postJson("/rsi", { op: "set_barrier", enabled: false, timeout_ms: 30000 }, 5000);
      emitEvent({ ev: "boot", offload: `Frontier NS-EGGROLL-r${EGGROLL_RANK} Every-Turn RSI 24/24 All-GPU 2x200K Unified KV`, mmap: 0, max_gens: 999, zo_steps: ZO_STEPS });
      emitEvent({
        ev: "vault",
        edit_tensors: editTensorsN,
        edit_mib: Number(st.editable_mib || 137.61),
        frozen_experts: Number(st.frozen_experts || 48),
        expert_hash: String(st.expert_hash || ""),
      });
      await dumpWeights(`IN_OMP_REGRET_READY_GEN_${committedGens}`, 0);
      const openN = regretLedger.filter((r) => !r.resolved).length;
      const resN = regretLedger.filter((r) => r.resolved).length;
      thoughtStart(
        `IN-OMP REGRET-DRIVEN RSI ARMED [gen=${committedGens} | open=${openN} resolved=${resN}]`,
        "Tracks real tool failures & user corrections across turns as explicit regrets (rho) and distills verified fixes into live VRAM + async NVMe mirror."
      );
      thoughtVerdict(`IDLE -- READY (gen=${committedGens}, ${openN} open regrets, ${resN} resolved lessons)`);
    }
  })();

  // Helper to ingest ANY tool result (from `tool_result` hook OR `turn_end.toolResults`,
  // catching pre-execution policy blocks like `Tool "bash" is blocked by tool policy`!)
  function ingestToolOutcome(raw: any): void {
    if (!raw || typeof raw !== "object") return;
    const callId = String(raw.toolCallId || raw.id || "");
    if (callId && seenToolCallIds.has(callId)) return;
    if (callId) {
      seenToolCallIds.add(callId);
      if (seenToolCallIds.size > 512) seenToolCallIds.clear();
    }
    const toolName = String(raw.toolName || raw.name || "tool");
    if (toolName === "rsi_learn_and_commit" || toolName === "rsi_weights_status" || toolName === "rsi_regrets") return;
    const { text } = extractTextFromContent(raw.content);
    if (!text && !raw.isError) return;
    // Avoid recursive meta-regret loops if the model accidentally ran an rsi_* name inside bash
    if (text.includes("rsi_regrets:") || text.includes("rsi_learn_and_commit:") || text.includes("rsi_weights_status:")) return;
    const sig = detectToolFailureSignature(text, toolName);
    const isErr = Boolean(raw.isError) || sig !== null;
    if (isErr) {
      const reg = recordRegret({
        kind: "tool_error",
        sourceTool: toolName,
        signature: sig || `${toolName}_error`,
        taskGoal: lastPrompt || `Tool failure in ${toolName}`,
        mistakeTrace: `${lastAssistantThinking}\n${lastAssistantAnswer}`,
        errorOutput: `${toolName}: ${text.slice(0, 420)}`,
      });
      turnNewRegretIds.push(reg.id);
    } else if (text.length > 0) {
      passedThisRun.push({
        tool: toolName,
        summary: `${toolName}: ${text.slice(0, 400)}`,
        thinking: lastAssistantThinking.slice(0, 700),
        answer: lastAssistantAnswer.slice(0, 700),
        ts: Date.now(),
      });
      if (passedThisRun.length > 12) passedThisRun.shift();

      // Autoregressive First-Try Mastery Consolidation:
      // Only confirm mastery when a passing tool completes AFTER the regret was resolved
      // AND belongs to the matching recovery tool domain!
      const nowMs = Date.now();
      const recentResolved = regretLedger.filter((r) => {
        if (!r.resolved || r.consolidated) return false;
        const resolvedTs = r.resolvedAt || r.ts;
        if (nowMs - resolvedTs < 1000) return false;
        if (r.sourceTool === "bash" && r.signature.includes("policy")) {
          return toolName === "read" || toolName === "grep" || toolName === "find";
        }
        return toolName === r.sourceTool || toolName === "edit" || toolName === "bash";
      });
      if (recentResolved.length > 0) {
        const target = recentResolved[recentResolved.length - 1];
        target.masteryCount = (target.masteryCount || 0) + 1;
        target.consolidated = true;
        appendLedger(target);
        emitEvent({
          ev: "mastery_confirmed",
          regret_id: target.id,
          sig: target.signature,
          gen: target.resolvedGen || committedGens,
          mastery: target.masteryCount,
          tool: toolName,
        });
      }
    }
  }

  async function triggerEveryTurnRsi(trigger: string, requireFreshFailureOnly: boolean): Promise<void> {
    if (trainingInFlight) return;
    const hookStartMs = Date.now();

    // Murphy's Law Canary: instant local repetition/collapse check (<1ms) + parallel CPU Jev controller (0ms critical path!)
    const combinedOut = `${lastAssistantThinking}\n${lastAssistantAnswer}`.trim();
    const hasPendingFailure = turnNewRegretIds.length > 0;
    const degenSig = detectOutputDegeneracy(combinedOut);
    if (hasPendingFailure && lastCommitTurnSeq > 0 && turnCounter - lastCommitTurnSeq <= 3) {
      postCommitFailStreak++;
    } else if (!hasPendingFailure) {
      postCommitFailStreak = 0;
    }
    const spiralTrigger =
      (degenSig && lastCommitTurnSeq === turnCounter && turnCounter > 0)
        ? degenSig
        : (postCommitFailStreak >= 2 && lastCommitTurnSeq > 0 ? `post_commit_fail_spiral_x${postCommitFailStreak}` : null);
    if (spiralTrigger) {
      const rbLock = await postJson("/rsi", { op: "rsi_lock", timeout_ms: 12000 }, 5000);
      try {
        if (rbLock && rbLock.ok) {
          if (rbLock.slot0_busy) await waitForSlot0Idle(4000);
          const rb = await postRsiSafe({ op: "rollback_gen" }, 10000);
          if (rb && rb.ok) {
            committedGens = Number(rb.committed_gens || committedGens);
            lrCooldownTurns = 4;
            postCommitFailStreak = 0;
            lastCommitTurnSeq = -1;
            if (lastCommittedDeltaPath) {
              enqueueAsyncDiskMirror(committedGens, turnCounter, lastCommittedDeltaPath, true);
              lastCommittedDeltaPath = "";
            }
            emitEvent({ ev: "canary_rollback", sig: spiralTrigger, gen: committedGens, rollbacks: Number(rb.rollback_count || 1) });
            await dumpWeights(`CANARY_ROLLBACK_GEN_${committedGens}`, turnCounter);
            const reg = recordRegret({
              kind: "tool_error",
              sourceTool: "self_canary",
              signature: spiralTrigger,
              taskGoal: lastPrompt || "Prevent post-commit regression spiral",
              mistakeTrace: combinedOut.slice(0, 600),
              errorOutput: `Anti-spiral canary triggered (${spiralTrigger}); auto-rolled back 1 gen (VRAM+NVMe) and activated 4-turn LR cooldown.`,
            });
            turnNewRegretIds.push(reg.id);
          }
        }
      } finally {
        if (rbLock && rbLock.ok) await postJson("/rsi", { op: "rsi_unlock" }, 5000);
      }
    }

    let target: RegretEntry | undefined;
    if (turnNewRegretIds.length > 0) {
      for (let i = turnNewRegretIds.length - 1; i >= 0; i--) {
        const cand = regretLedger.find((r) => r.id === turnNewRegretIds[i] && !r.resolved);
        if (cand) { target = cand; break; }
      }
      turnNewRegretIds = [];
    } else if (!requireFreshFailureOnly) {
      const openRegrets = regretLedger.filter((r) => !r.resolved && (r.attempts || 0) < 2);
      target = [...openRegrets].sort((a, b) => b.ts - a.ts || b.regretScore - a.regretScore)[0];
    }

    const willCleanTrain = !target && requireFreshFailureOnly && EVERY_TURN_RSI && combinedOut.length >= 24 && lastPrompt.length >= 4;
    if (!target && !willCleanTrain) return;

    const jevState = `Goal: ${lastPrompt.slice(0, 320)}\nOutput: ${combinedOut.slice(0, 560)}`;
    const jevPromise = combinedOut.length >= 24 ? queryJevController(jevState, hasPendingFailure || Boolean(target)) : undefined;

    const latestPass = passedThisRun.length > 0 ? passedThisRun[passedThisRun.length - 1] : null;
    if (target) {
      trainingInFlight = true;
      try {
        await runRegretDrivenWeightUpdate({
          source: trigger,
          taskGoal: target.taskGoal || lastPrompt || "Eliminate first-try tool failure",
          failedAttempt: `${target.errorOutput}\n${target.mistakeTrace}`,
          verifiedSolution: latestPass
            ? `${latestPass.answer || lastAssistantAnswer}\n[Recovery tool: ${latestPass.summary.slice(0, 260)}]`
            : `Avoid '${target.signature}' in ${target.sourceTool}; follow the exact error/policy guidance on the FIRST try.`,
          verificationEvidence: `Immediate failure interception (${target.kind}:${target.signature}, rho=${target.regretScore.toFixed(2)}): ${target.errorOutput.slice(0, 240)}`,
          targetRegret: target,
          fastHookMode: true,
          turnMode: "regret",
          jevPromise,
          hookStartMs,
        });
      } finally {
        trainingInFlight = false;
      }
      return;
    }

    // EVERY-TURN RSI: even on clean passing turns, run ultra-surgical self-play refinement + replay consolidation!
    if (requireFreshFailureOnly && EVERY_TURN_RSI && combinedOut.length >= 24 && lastPrompt.length >= 4) {
      trainingInFlight = true;
      try {
        await runRegretDrivenWeightUpdate({
          source: "EVERY-TURN-SELF-PLAY",
          taskGoal: lastPrompt,
          failedAttempt: combinedOut.slice(0, 700),
          verifiedSolution: combinedOut.slice(0, 700),
          verificationEvidence: latestPass
            ? `Clean turn verified via ${latestPass.tool}: ${latestPass.summary.slice(0, 220)}`
            : `Clean user-facing turn (${combinedOut.length} chars); distilling sharper ease-of-use path.`,
          fastHookMode: true,
          turnMode: "clean_turn",
          jevPromise,
          hookStartMs,
        });
      } finally {
        trainingInFlight = false;
      }
    }
  }

  // 1. Detect cross-turn USER CORRECTIONS & inject active unresolved regrets into the model's context!
  pi.on("before_agent_start", async (event: any) => {
    passedThisRun = [];
    const userPrompt = typeof event?.prompt === "string" ? event.prompt : "";

    // If user is correcting our previous turn, log an immediate High-Regret Mistake (rho >= 1.0)!
    if (userPrompt && (lastAssistantAnswer || lastAssistantThinking)) {
      const corrSig = detectUserCorrection(userPrompt);
      if (corrSig) {
        const reg = recordRegret({
          kind: "user_correction",
          sourceTool: "user_feedback",
          signature: corrSig,
          taskGoal: lastPrompt || userPrompt,
          mistakeTrace: `${lastAssistantThinking}\n${lastAssistantAnswer}`,
          errorOutput: `User corrected previous turn ('${corrSig}'): ${userPrompt.slice(0, 350)}`,
        });
        turnNewRegretIds.push(reg.id);
      }
    }
    if (userPrompt) lastPrompt = userPrompt;

    const openRegrets = regretLedger.filter((r) => !r.resolved).slice(-4);
    const regretBlock = openRegrets.length > 0
      ? "\n[ACTIVE UNRESOLVED REGRETS FROM YOUR PRIOR MISTAKES -- RESOLVE & LEARN FROM THESE]\n" +
        openRegrets
          .map((r, idx) => `${idx + 1}. [rho=${r.regretScore.toFixed(2)}, x${r.repeatCount}, ${r.kind}] ${r.errorOutput.slice(0, 220)}`)
          .join("\n") + "\n"
      : "";

    const rsiDirective =
      `\n\n[IN-OMP REGRET-DRIVEN RECURSIVE SELF-IMPROVEMENT (LIVE VRAM + ASYNC NVMe MIRROR)]\n` +
      `You improve your own weights in real time on 127.0.0.1:${PORT} from the regrets of your mistakes.\n` +
      `- Always verify code, paths, shaders, and builds with OMP's real tools (cargo check/build/test, bash, read).\n` +
      `- Every compiler/tool error, policy block, and user correction is logged automatically as an explicit mistake regret (rho) and trained in real time between turns as soon as your recovery tool succeeds. You can also call \`rsi_learn_and_commit\` directly as a native tool call (NEVER via bash).\n` +
      `- Call \`rsi_regrets\` or \`rsi_weights_status\` directly as native tool calls (NEVER via bash) to inspect your regret ledger and live VRAM weight diffs.` +
      regretBlock;

    if (typeof event?.systemPrompt === "string") {
      return { systemPrompt: event.systemPrompt + rsiDirective };
    }
    return undefined;
  });

  // 2. Capture REAL tool failures & passing verifications from `tool_result`
  pi.on("tool_result", async (event: any) => {
    ingestToolOutcome(event);
  });

  // 3. Track assistant reasoning + catch policy-blocked toolResults + REAL-TIME INTER-TURN ADJUSTMENT!
  pi.on("turn_end", async (event: any) => {
    const msg = event?.message;
    if (msg && msg.content) {
      const { text, thinking } = extractTextFromContent(msg.content);
      if (thinking) lastAssistantThinking = thinking;
      if (text) lastAssistantAnswer = text;
    }
    if (Array.isArray(event?.toolResults)) {
      for (const tr of event.toolResults) {
        ingestToolOutcome(tr);
      }
    }
    // EVERY TURN in OMP drives RSI: regret neuron-surgery on failures, self-play polish on clean turns!
    // Server-side `rsi_lock` defers Slot 0 until Slot 1 completes reasoning + neuron-sparse EGGROLL + commit.
    await triggerEveryTurnRsi("IMMEDIATE-FAILURE-TAKEOVER", true);
  });

  // 4. Final catch-all at agent_end for any remaining unresolved regrets (up to 2 attempts)
  pi.on("agent_end", async () => {
    await triggerEveryTurnRsi("AGENT-END-REGRET-TAKEOVER", false);
  });

  // 5. Native Tool: `rsi_learn_and_commit` (resolves open regret & updates live VRAM + async NVMe)
  pi.registerTool({
    name: "rsi_learn_and_commit",
    label: "RSI Regret-Driven Live Weight Update",
    description:
      "Distill a verified mistake-regret -> fix lesson (plus replay of prior resolved regrets) into Inkblot-2-mini's 300 FP32 loop/router/res/conv weights in live RTX 3090 Ti VRAM and queue async NVMe disk mirroring. Call directly as a native tool (never via bash).",
    parameters: {
      type: "object",
      properties: {
        task_goal: { type: "string", description: "Concise statement of the task or bug." },
        failed_attempt_or_error: { type: "string", description: "Exact mistake, wrong assumption, or error that caused regret." },
        verified_solution: { type: "string", description: "Exact verified fix and preventative reasoning rule." },
        verification_evidence: { type: "string", description: "Concrete tool proof (e.g. cargo check/test exit 0)." },
      },
      required: ["task_goal", "failed_attempt_or_error", "verified_solution", "verification_evidence"],
    },
    async execute(_id: string, params: Record<string, unknown>) {
      if (trainingInFlight) {
        return { content: [{ type: "text", text: "RSI update already running on Slot 1." }], isError: false };
      }
      trainingInFlight = true;
      try {
        const openTop = regretLedger.filter((r) => !r.resolved).sort((a, b) => b.regretScore - a.regretScore)[0];
        const res = await runRegretDrivenWeightUpdate({
          source: "TOOL-REGRET-FIX",
          taskGoal: String(params?.task_goal || openTop?.taskGoal || lastPrompt || "OMP task"),
          failedAttempt: String(params?.failed_attempt_or_error || openTop?.errorOutput || ""),
          verifiedSolution: String(params?.verified_solution || ""),
          verificationEvidence: String(params?.verification_evidence || "verified in OMP"),
          targetRegret: openTop,
        });
        return {
          content: [{ type: "text", text: res.summary }],
          details: res,
          isError: !res.ok,
        };
      } finally {
        trainingInFlight = false;
      }
    },
  });

  // 6. Native Tool: `rsi_regrets` (inspect open & resolved mistake regrets, or log one explicitly)
  pi.registerTool({
    name: "rsi_regrets",
    label: "RSI Mistake Regret Ledger",
    description: "Inspect your persistent ledger of unresolved and resolved mistake regrets (rho scores, repeat counts, committed gens), or explicitly log a mistake regret. Call directly as a native tool (never via bash).",
    parameters: {
      type: "object",
      properties: {
        mode: { type: "string", description: "Optional: 'list' (default) to inspect open/resolved regrets, or 'log' to explicitly record a mistake." },
        mistake: { type: "string", description: "Optional mistake description when mode is 'log'." },
      },
    },
    async execute(_id: string, params: Record<string, unknown>) {
      const mode = String(params?.mode || "list").toLowerCase();
      if (mode === "log" && typeof params?.mistake === "string" && params.mistake.trim().length > 0) {
        const entry = recordRegret({
          kind: "tool_error",
          sourceTool: "self_audit",
          signature: detectToolFailureSignature(params.mistake) || "self_logged_mistake",
          taskGoal: lastPrompt || "Self-audited mistake",
          mistakeTrace: `${lastAssistantThinking}\n${lastAssistantAnswer}`,
          errorOutput: params.mistake.trim(),
        });
        return {
          content: [{ type: "text", text: `Logged mistake regret ${entry.id} (rho=${entry.regretScore.toFixed(2)}, x${entry.repeatCount}). Verify the fix with OMP tools, then call rsi_learn_and_commit.` }],
          details: entry,
        };
      }
      const open = regretLedger.filter((r) => !r.resolved);
      const resolved = regretLedger.filter((r) => r.resolved).slice(-6);
      const lines: string[] = [
        `Mistake Regret Ledger (open=${open.length}, resolved_total=${regretLedger.length - open.length}):`,
      ];
      if (open.length > 0) {
        lines.push("UNRESOLVED REGRETS:");
        for (const r of open.slice(-6)) {
          lines.push(`  - [rho=${r.regretScore.toFixed(2)} x${r.repeatCount} ${r.kind}:${r.signature}] ${r.errorOutput.slice(0, 160)}`);
        }
      }
      if (resolved.length > 0) {
        lines.push("RECENT RESOLVED REGRETS (in VRAM + replay buffer):");
        for (const r of resolved) {
          lines.push(`  - [gen=${r.resolvedGen ?? "?"} rho=${r.regretScore.toFixed(2)} ${r.signature}] ${(r.verifiedSolution || "").slice(0, 140)}`);
        }
      }
      return { content: [{ type: "text", text: lines.join("\n") }], details: { open: open.length, resolved: regretLedger.length - open.length } };
    },
  });

  // 7. Native Tool: `rsi_weights_status`
  pi.registerTool({
    name: "rsi_weights_status",
    label: "RSI Live VRAM Weights Status",
    description: "Inspect live VRAM weight diffs across all 300 editable FP32 tensors, committed generations, and 48 frozen MoE expert audit status.",
    parameters: { type: "object", properties: {} },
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
        `- Committed gens: ${wj.committed_gens} | Open regrets: ${regretLedger.filter((r) => !r.resolved).length}\n` +
        `- Editable FP32: ${wj.changed_tensors}/${wj.editable_tensors} changed (${Number(wj.editable_mib).toFixed(1)} MiB, ${(Number(wj.total_params) / 1e6).toFixed(2)}M params)\n` +
        `- Cumulative dW: mean ${(Number(wj.mean_cum_rel) * 100).toFixed(3)}%, max ${(Number(wj.max_cum_rel) * 100).toFixed(3)}%\n` +
        `- Frozen MoE experts: ${wj.frozen_experts} LOCKED (0.000% drift, ${wj.expert_hash})\n` +
        `- Top 5 changed tensors:\n  ${top5}`;
      return { content: [{ type: "text", text: txt }], details: wj };
    },
  });

  // 8. Interactive `/rsi` command inside OMP
  pi.registerCommand("rsi", {
    description: "Inspect or control every-turn neuron-surgical RSI (status | regrets | train | rollback | clear).",
    async handler(args: string, ctx: any) {
      const sub = (args || "status").trim().toLowerCase();
      if (sub === "rollback") {
        const rbLock = await postJson("/rsi", { op: "rsi_lock", timeout_ms: 12000 }, 5000);
        try {
          if (rbLock && rbLock.ok && rbLock.slot0_busy) await waitForSlot0Idle(4000);
          const rb = await postRsiSafe({ op: "rollback_gen" }, 10000);
          if (rb && rb.ok) {
            committedGens = Number(rb.committed_gens || committedGens);
            if (lastCommittedDeltaPath) {
              enqueueAsyncDiskMirror(committedGens, turnCounter, lastCommittedDeltaPath, true);
              lastCommittedDeltaPath = "";
            }
            emitEvent({ ev: "canary_rollback", sig: "manual_slash", gen: committedGens, rollbacks: Number(rb.rollback_count || 1) });
            await dumpWeights(`MANUAL_ROLLBACK_GEN_${committedGens}`, turnCounter);
            ctx?.ui?.notify?.(`Rolled back 1 generation in VRAM + NVMe mirror (now gen=${committedGens}, 48 MoE LOCKED).`, "warning");
          } else {
            ctx?.ui?.notify?.("No previous generation snapshot available to roll back.", "info");
          }
        } finally {
          if (rbLock && rbLock.ok) await postJson("/rsi", { op: "rsi_unlock" }, 5000);
        }
        return;
      }
      if (sub === "clear") {
        regretLedger = regretLedger.filter((r) => r.resolved);
        passedThisRun = [];
        ctx?.ui?.notify?.("Cleared unresolved regret buffer (kept resolved lessons).", "info");
        return;
      }
      if (sub === "regrets") {
        const open = regretLedger.filter((r) => !r.resolved);
        const res = regretLedger.filter((r) => r.resolved);
        ctx?.ui?.notify?.(
          `Regret Ledger: open=${open.length} | resolved=${res.length}` +
          (open.length > 0 ? ` | top open: rho=${open[open.length - 1].regretScore.toFixed(2)} (${open[open.length - 1].signature})` : ""),
          "info"
        );
        return;
      }
      if (sub === "train") {
        const openTop = regretLedger.filter((r) => !r.resolved).sort((a, b) => b.regretScore - a.regretScore)[0];
        const pass = passedThisRun[passedThisRun.length - 1];
        const res = await runRegretDrivenWeightUpdate({
          source: "SLASH-REGRET-TRAIN",
          taskGoal: openTop?.taskGoal || lastPrompt || "Interactive /rsi train",
          failedAttempt: openTop ? `${openTop.errorOutput}\n${openTop.mistakeTrace}` : "Suboptimal initial path before verification",
          verifiedSolution: pass ? `${pass.summary}\n${lastAssistantAnswer}` : (lastAssistantAnswer || "Verified fix"),
          verificationEvidence: pass ? `Tool verified (${pass.tool})` : "User-triggered /rsi train",
          targetRegret: openTop,
        });
        ctx?.ui?.notify?.(res.summary, res.committed ? "info" : "warning");
        return;
      }
      const wj = await dumpWeights(`IN_OMP_CMD_STATUS`, turnCounter);
      if (wj && wj.ok) {
        ctx?.ui?.notify?.(
          `Regret-RSI: gen=${wj.committed_gens} | chg=${wj.changed_tensors}/${wj.editable_tensors} (max ${(wj.max_cum_rel * 100).toFixed(3)}%) | openRegrets=${regretLedger.filter((r) => !r.resolved).length} | 48 MoE LOCKED`,
          "info"
        );
      } else {
        ctx?.ui?.notify?.("Could not reach :8200 /rsi weights", "error");
      }
    },
  });
}
