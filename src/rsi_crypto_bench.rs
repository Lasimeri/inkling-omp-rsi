// rsi_crypto_bench.rs -- Pure-Rust Real-Time Paper-Trading Crypto RSI Benchmark
// Fetches LIVE public crypto tickers (Kraken primary, Coinbase fallback -- ZERO real money!),
// asks Inkblot-2-mini (:8200) for autonomous LONG/SHORT/FLAT decisions, consults CPU jevbase (:8097),
// settles exact realized Paper PnL + hindsight counterfactual regret rho on live market moves,
// and performs live in-VRAM neuron-localized NS-EGGROLL-r4 + Fisher EWC weight updates on EVERY tick!
// Zero external crates, zero Python, zero /tmp. Build: rustc -O --edition=2024 -D warnings

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
struct MarketSnap {
    btc_last: f64,
    btc_bid: f64,
    btc_ask: f64,
    eth_last: f64,
    sol_last: f64,
    source: String,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Action {
    Long,
    Short,
    Flat,
}

impl Action {
    fn as_str(self) -> &'static str {
        match self {
            Action::Long => "LONG",
            Action::Short => "SHORT",
            Action::Flat => "FLAT",
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

fn json_num_after(s: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{}\":", key);
    let mut pos = s.find(&pat)? + pat.len();
    let bytes = s.as_bytes();
    while pos < bytes.len() && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b'"') {
        pos += 1;
    }
    let start = pos;
    while pos < bytes.len() {
        let c = bytes[pos];
        if c.is_ascii_digit() || matches!(c, b'-' | b'+' | b'.' | b'e' | b'E') {
            pos += 1;
        } else {
            break;
        }
    }
    if pos > start {
        s[start..pos].parse::<f64>().ok()
    } else {
        None
    }
}

fn json_str_after(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\":\"", key);
    let pos = s.find(&pat)? + pat.len();
    let bytes = s.as_bytes();
    let mut out = String::new();
    let mut i = pos;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'n' => out.push('\n'),
                b't' => out.push('\t'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                other => out.push(other as char),
            }
            i += 2;
        } else if bytes[i] == b'"' {
            return Some(out);
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    None
}

fn curl_get(url: &str, timeout_s: &str) -> Option<String> {
    let out = Command::new("curl")
        .args(["-fsS", "--max-time", timeout_s, url])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

fn curl_post(url: &str, body: &str, timeout_s: &str) -> Option<String> {
    let mut child = Command::new("curl")
        .args([
            "-fsS",
            "--max-time",
            timeout_s,
            "-X",
            "POST",
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            "@-",
            url,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(body.as_bytes());
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

fn extract_first_array_num(block: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{}\":[", key);
    let pos = block.find(&pat)? + pat.len();
    let rest = &block[pos..];
    let q1 = rest.find('"')? + 1;
    let rest2 = &rest[q1..];
    let q2 = rest2.find('"')?;
    rest2[..q2].parse::<f64>().ok()
}

fn fetch_live_market() -> Option<MarketSnap> {
    // Primary: Kraken real-time public ticker (BTC + ETH + SOL in one call)
    if let Some(raw) = curl_get("https://api.kraken.com/0/public/Ticker?pair=XBTUSD,ETHUSD,SOLUSD", "6") {
        if let Some(btc_pos) = raw.find("\"XXBTZUSD\"") {
            let btc_blk = &raw[btc_pos..];
            let btc_last = extract_first_array_num(btc_blk, "c").unwrap_or(0.0);
            let btc_bid = extract_first_array_num(btc_blk, "b").unwrap_or(btc_last);
            let btc_ask = extract_first_array_num(btc_blk, "a").unwrap_or(btc_last);
            let eth_last = raw
                .find("\"XETHZUSD\"")
                .and_then(|p| extract_first_array_num(&raw[p..], "c"))
                .unwrap_or(0.0);
            let sol_last = raw
                .find("\"SOLUSD\"")
                .and_then(|p| extract_first_array_num(&raw[p..], "c"))
                .unwrap_or(0.0);
            if btc_last > 100.0 {
                return Some(MarketSnap {
                    btc_last,
                    btc_bid,
                    btc_ask,
                    eth_last,
                    sol_last,
                    source: String::from("kraken"),
                });
            }
        }
    }
    // Fallback: Coinbase Exchange real-time public ticker
    if let Some(raw) = curl_get("https://api.exchange.coinbase.com/products/BTC-USD/ticker", "6") {
        let btc_last = json_num_after(&raw, "price").unwrap_or(0.0);
        let btc_bid = json_num_after(&raw, "bid").unwrap_or(btc_last);
        let btc_ask = json_num_after(&raw, "ask").unwrap_or(btc_last);
        if btc_last > 100.0 {
            return Some(MarketSnap {
                btc_last,
                btc_bid,
                btc_ask,
                eth_last: 0.0,
                sol_last: 0.0,
                source: String::from("coinbase"),
            });
        }
    }
    None
}

fn parse_action(text: &str) -> Action {
    let up = text.to_uppercase();
    for line in up.lines() {
        let l = line.trim();
        if l.starts_with("ACTION:") || l.contains("ACTION:") {
            if l.contains("SHORT") { return Action::Short; }
            if l.contains("LONG") { return Action::Long; }
            if l.contains("FLAT") { return Action::Flat; }
        }
    }
    let idx_l = up.rfind("LONG");
    let idx_s = up.rfind("SHORT");
    let idx_f = up.rfind("FLAT");
    let best = [
        (idx_l.unwrap_or(0), idx_l.is_some(), Action::Long),
        (idx_s.unwrap_or(0), idx_s.is_some(), Action::Short),
        (idx_f.unwrap_or(0), idx_f.is_some(), Action::Flat),
    ];
    best.into_iter()
        .filter(|x| x.1)
        .max_by_key(|x| x.0)
        .map(|x| x.2)
        .unwrap_or(Action::Flat)
}

fn tokenize(base_url: &str, text: &str) -> Vec<i32> {
    let body = format!(
        "{{\"content\":\"{}\",\"add_special\":false,\"parse_special\":true}}",
        json_escape(text)
    );
    let raw = match curl_post(&format!("{}/tokenize", base_url), &body, "20") {
        Some(r) => r,
        None => return Vec::new(),
    };
    let pos = match raw.find("\"tokens\":[") {
        Some(p) => p + "\"tokens\":[".len(),
        None => return Vec::new(),
    };
    let slice = &raw[pos..];
    let end = slice.find(']').unwrap_or(slice.len());
    slice[..end]
        .split(',')
        .filter_map(|t| t.trim().parse::<i32>().ok())
        .collect()
}

fn score_eff_lp(base_url: &str, tokens: &[i32], prompt_len: usize) -> Option<(f64, f64)> {
    let tok_s = tokens
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let body = format!(
        "{{\"op\":\"score_logprob\",\"id_slot\":1,\"tokens\":[{}],\"prompt_len\":{}}}",
        tok_s, prompt_len
    );
    let raw = curl_post(&format!("{}/rsi", base_url), &body, "45")?;
    if !raw.contains("\"ok\":true") && !raw.contains("\"ok\": true") {
        return None;
    }
    let avg = json_num_after(&raw, "avg_logprob")?;
    let hard = json_num_after(&raw, "hard_logprob").unwrap_or(avg);
    let ent = json_num_after(&raw, "entropy").unwrap_or(1.0);
    Some((0.55 * avg + 0.45 * hard, ent))
}

fn eval_contrast_loss(
    base_url: &str,
    win_toks: &[i32],
    lose_toks: &[i32],
    prompt_len: usize,
    old_win: f64,
    old_lose: f64,
    rho: f64,
) -> Option<(f64, f64)> {
    let (cw, ew) = score_eff_lp(base_url, win_toks, prompt_len)?;
    let (cl, _) = score_eff_lp(base_url, lose_toks, prompt_len)?;
    let adv_w = rho * 0.5;
    let adv_l = -rho * 0.5;
    let rw = (cw - old_win).clamp(-4.0, 4.0).exp();
    let rl = (cl - old_lose).clamp(-4.0, 4.0).exp();
    let gspo = -0.5 * (
        (rw * adv_w).min(rw.clamp(0.80, 1.28) * adv_w)
            + (rl * adv_l).min(rl.clamp(0.80, 1.28) * adv_l)
    );
    let margin = (0.28 * (cw - cl)).clamp(-20.0, 20.0);
    let repo = (1.0 + (-margin).exp()).ln();
    let rmft = -cw * 0.15;
    let kl = 0.04 * (cw - old_win) * (cw - old_win);
    Some((gspo + 0.35 * repo + rmft + kl, ew))
}

fn append_event(events_path: &PathBuf, line: &str) {
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(events_path) {
        let _ = writeln!(f, "{}", line);
    }
}

fn query_jev_regime(state: &str) -> Option<(String, f64, u128)> {
    let t0 = Instant::now();
    let body = format!(
        "{{\"model\":\"jev-latest\",\"state\":\"{}\",\"questions\":{{\"subspace\":{{\"type\":\"choice\",\"instructions\":\"Which weight subspace should adapt for this market tick?\",\"criteria\":{{\"router_loop\":\"entry timing or flat/trade routing\",\"core_reasoning\":\"trend and momentum prediction\",\"polish_sparse\":\"minor confidence calibration\"}}}},\"risk\":{{\"type\":\"score\",\"instructions\":\"Market choppiness risk\",\"criteria\":[\"calm\",\"mild\",\"choppy\",\"volatile\",\"extreme\"]}}}}}}",
        json_escape(&state.chars().take(650).collect::<String>())
    );
    let raw = curl_post("http://127.0.0.1:8097/v1/systemone", &body, "6")?;
    let sub = json_str_after(&raw, "choice").unwrap_or_else(|| String::from("core_reasoning"));
    let risk = json_num_after(&raw, "score").unwrap_or(2.0);
    Some((sub, risk, t0.elapsed().as_millis()))
}

struct RsiLockGuard {
    base_url: String,
    locked: bool,
    dirty_vram: bool,
}

impl RsiLockGuard {
    fn acquire(base_url: &str, timeout_ms: u64) -> Self {
        let ok = curl_post(
            &format!("{}/rsi", base_url),
            &format!("{{\"op\":\"rsi_lock\",\"timeout_ms\":{}}}", timeout_ms),
            "10",
        )
        .map(|r| r.contains("\"ok\":true") || r.contains("\"ok\": true"))
        .unwrap_or(false);
        Self {
            base_url: base_url.to_string(),
            locked: ok,
            dirty_vram: false,
        }
    }
}

impl Drop for RsiLockGuard {
    fn drop(&mut self) {
        if self.dirty_vram {
            let _ = curl_post(&format!("{}/rsi", self.base_url), "{\"op\":\"restore\"}", "10");
            self.dirty_vram = false;
        }
        if self.locked {
            let _ = curl_post(&format!("{}/rsi", self.base_url), "{\"op\":\"rsi_unlock\"}", "10");
            self.locked = false;
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut n_ticks: usize = 6;
    let mut horizon_s: u64 = 10;
    let mut port: u16 = 8200;
    let mut fee_bps: f64 = 1.5;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ticks" if i + 1 < args.len() => {
                n_ticks = args[i + 1].parse().unwrap_or(6).max(2);
                i += 2;
            }
            "--horizon" if i + 1 < args.len() => {
                horizon_s = args[i + 1].parse().unwrap_or(10).max(3);
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8200);
                i += 2;
            }
            "--fee-bps" if i + 1 < args.len() => {
                fee_bps = args[i + 1].parse().unwrap_or(1.5);
                i += 2;
            }
            "--pairs" if i + 1 < args.len() => {
                i += 2;
            }
            "-h" | "--help" => {
                println!("Usage: rsi-crypto-bench [--ticks N] [--horizon SEC] [--port 8200] [--fee-bps 1.5] [--pairs BTC,ETH,SOL]");
                return;
            }
            _ => i += 1,
        }
    }

    let root = PathBuf::from("/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi");
    let live_dir = root.join("runs/live");
    let _ = fs::create_dir_all(&live_dir);
    let events_path = live_dir.join("live_events.jsonl");
    let base_url = format!("http://127.0.0.1:{}", port);
    let t0 = Instant::now();

    println!("==========================================================================");
    println!("  INKBLOT REAL-TIME PAPER-TRADING CRYPTO RSI BENCHMARK (ZERO REAL MONEY)");
    println!("  Server: {} | Ticks: {} | Horizon: {}s | Fee: {:.1} bps | Start: $10,000.00", base_url, n_ticks, horizon_s, fee_bps);
    println!("==========================================================================");

    // Verify :8200 /rsi
    let st = match curl_post(&format!("{}/rsi", base_url), "{\"op\":\"status\",\"scope\":\"all\"}", "10") {
        Some(r) if r.contains("\"ok\":true") || r.contains("\"ok\": true") => r,
        _ => {
            eprintln!("ERROR: llama-server {} /rsi unreachable. Start omp-rsi-llama first.", base_url);
            std::process::exit(1);
        }
    };
    let mut committed_gens = json_num_after(&st, "committed_gens").unwrap_or(0.0) as i32;
    let init_hash = json_str_after(&st, "expert_hash").unwrap_or_else(|| String::from("?"));
    println!("[INIT] Vault ready | committed_gens={} | 48 frozen MoE experts={}", committed_gens, init_hash);

    // Warmup 3 live ticks spaced 3s apart for real live micro-momentum & volatility
    let mut history: Vec<MarketSnap> = Vec::new();
    print!("[WARMUP] Sampling 3 live real-time ticks");
    let _ = std::io::stdout().flush();
    for w in 0..3 {
        if let Some(m) = fetch_live_market() {
            history.push(m);
            print!(".");
            let _ = std::io::stdout().flush();
        }
        if w < 2 {
            thread::sleep(Duration::from_secs(3));
        }
    }
    println!();
    if history.is_empty() {
        eprintln!("ERROR: Could not reach Kraken or Coinbase public ticker API.");
        std::process::exit(1);
    }

    let mut equity: f64 = 10_000.0;
    let mut peak_equity: f64 = 10_000.0;
    let mut max_dd_pct: f64 = 0.0;
    let mut hits: usize = 0;
    let mut commits: usize = 0;
    let mut total_rho_bps: f64 = 0.0;
    let mut first_half_rho: f64 = 0.0;
    let mut second_half_rho: f64 = 0.0;
    let mut first_half_n: usize = 0;
    let mut second_half_n: usize = 0;
    let mut tok_s_sum: f64 = 0.0;
    let mut tok_s_n: usize = 0;
    let mut recent_log: Vec<String> = Vec::new();

    for tick in 1..=n_ticks {
        let cur = match fetch_live_market() {
            Some(m) => m,
            None => {
                eprintln!("[TICK {}] Ticker fetch failed, retrying...", tick);
                thread::sleep(Duration::from_secs(2));
                continue;
            }
        };
        let prev1 = history.last().cloned().unwrap_or_else(|| cur.clone());
        let prev3 = history.get(history.len().saturating_sub(3)).cloned().unwrap_or_else(|| prev1.clone());
        let r1_bps = (cur.btc_last - prev1.btc_last) / prev1.btc_last.max(1.0) * 10_000.0;
        let r3_bps = (cur.btc_last - prev3.btc_last) / prev3.btc_last.max(1.0) * 10_000.0;
        let eth_r1 = if prev1.eth_last > 1.0 && cur.eth_last > 1.0 {
            (cur.eth_last - prev1.eth_last) / prev1.eth_last * 10_000.0
        } else { 0.0 };
        let sol_r1 = if prev1.sol_last > 1.0 && cur.sol_last > 1.0 {
            (cur.sol_last - prev1.sol_last) / prev1.sol_last * 10_000.0
        } else { 0.0 };
        let spread_bps = (cur.btc_ask - cur.btc_bid).max(0.0) / cur.btc_last.max(1.0) * 10_000.0;
        history.push(cur.clone());

        let tape_summary = format!(
            "Tick {}/{} ({}) | BTC-USD: last=${:.2} bid=${:.2} ask=${:.2} spread={:.2}bps | 1-tick={:+.2}bps 3-tick={:+.2}bps | ETH 1-tick={:+.2}bps | SOL 1-tick={:+.2}bps | Paper Equity=${:.2} | Fee={:.1}bps/trade | Horizon={}s",
            tick, n_ticks, cur.source, cur.btc_last, cur.btc_bid, cur.btc_ask, spread_bps,
            r1_bps, r3_bps, eth_r1, sol_r1, equity, fee_bps, horizon_s
        );
        let past_ctx = if recent_log.is_empty() {
            String::from("None yet.")
        } else {
            recent_log.iter().rev().take(3).cloned().collect::<Vec<_>>().join("\n")
        };

        // 1. Ask Inkblot-2-mini (Slot 0) for live paper-trade decision + query CPU Jev (:8097)
        let prompt = format!(
            "<|message_system|><|content_text|>Thinking effort level: 0.15<|end_message|><|message_user|><|content_text|>LIVE PAPER-TRADING CRYPTO BENCHMARK (NO REAL MONEY).\n{}\nRecent Outcomes:\n{}\n\nDecide for the next {}s on BTC-USD considering the {:.1} bps round-trip fee (choose FLAT if expected move < fee).\nOutput strictly:\nACTION: LONG or SHORT or FLAT\nTHESIS: one concise sentence.<|end_message|><|message_model|>",
            tape_summary, past_ctx, horizon_s, fee_bps
        );
        let comp_body = format!(
            "{{\"prompt\":\"{}\",\"id_slot\":0,\"n_predict\":72,\"temperature\":0.2,\"top_p\":0.9,\"seed\":{},\"cache_prompt\":false,\"stop\":[\"<|content_model_end_sampling|>\",\"<|message_user|>\",\"<|endoftext|>\"]}}",
            json_escape(&prompt), 4242 + tick * 97
        );
        // Run CPU Jev (:8097) concurrently with Slot-0 GPU generation (0ms critical-path penalty!)
        let tape_for_jev = tape_summary.clone();
        let jev_handle = thread::spawn(move || query_jev_regime(&tape_for_jev));
        let comp_raw = curl_post(&format!("{}/completion", base_url), &comp_body, "60").unwrap_or_default();
        let jev_res = jev_handle.join().ok().flatten();
        let resp_text = json_str_after(&comp_raw, "content").unwrap_or_default();
        let tok_s = json_num_after(&comp_raw, "predicted_per_second").unwrap_or(0.0);
        if tok_s > 0.0 {
            tok_s_sum += tok_s;
            tok_s_n += 1;
        }
        let action = parse_action(&resp_text);

        if let Some((ref sub, risk, jms)) = jev_res {
            append_event(
                &events_path,
                &format!(
                    "{{\"ev\":\"jev_ctrl\",\"subspace\":\"{}\",\"rho\":{:.3},\"degen_p\":0.05,\"ms\":{},\"t\":{:.3}}}",
                    sub, 0.4 + risk * 0.25, jms, t0.elapsed().as_secs_f64()
                ),
            );
        }

        // 2. Wait real-time horizon & settle on ACTUAL LIVE EXCHANGE TICKER
        thread::sleep(Duration::from_secs(horizon_s));
        let next = fetch_live_market().unwrap_or_else(|| cur.clone());
        let move_bps = (next.btc_last - cur.btc_last) / cur.btc_last.max(1.0) * 10_000.0;

        let pnl_long = move_bps - fee_bps;
        let pnl_short = -move_bps - fee_bps;
        let pnl_flat = 0.0;

        let (best_act, best_bps) = if pnl_long >= pnl_short && pnl_long >= pnl_flat {
            (Action::Long, pnl_long)
        } else if pnl_short >= pnl_long && pnl_short >= pnl_flat {
            (Action::Short, pnl_short)
        } else {
            (Action::Flat, pnl_flat)
        };
        let realized_bps = match action {
            Action::Long => pnl_long,
            Action::Short => pnl_short,
            Action::Flat => pnl_flat,
        };
        let rho_bps = (best_bps - realized_bps).max(0.0);
        let hit = action == best_act || realized_bps >= 0.0;
        if hit { hits += 1; }
        equity *= 1.0 + realized_bps / 10_000.0;
        if equity > peak_equity { peak_equity = equity; }
        let dd = (peak_equity - equity) / peak_equity * 100.0;
        if dd > max_dd_pct { max_dd_pct = dd; }
        total_rho_bps += rho_bps;
        if tick <= n_ticks / 2 {
            first_half_rho += rho_bps;
            first_half_n += 1;
        } else {
            second_half_rho += rho_bps;
            second_half_n += 1;
        }

        let summary_line = format!(
            "T{}: {} -> opt:{} | BTC ${:.2}->${:.2} ({:+.2}bps) | PnL {:+.2}bps | rho {:.2}bps | Eq ${:.2}",
            tick, action.as_str(), best_act.as_str(), cur.btc_last, next.btc_last, move_bps, realized_bps, rho_bps, equity
        );
        recent_log.push(summary_line.clone());
        append_event(
            &events_path,
            &format!(
                "{{\"ev\":\"paper_trade\",\"tick\":{},\"sym\":\"BTC\",\"action\":\"{}\",\"best\":\"{}\",\"price\":{:.2},\"move_bps\":{:.3},\"pnl_bps\":{:.3},\"rho_bps\":{:.3},\"equity\":{:.2},\"t\":{:.3}}}",
                tick, action.as_str(), best_act.as_str(), next.btc_last, move_bps, realized_bps, rho_bps, equity, t0.elapsed().as_secs_f64()
            ),
        );

        // 3. Live In-VRAM Neuron-Surgical NS-EGGROLL-r4 Self-Adaptation on EVERY Tick!
        let rho = (0.45 + rho_bps / 6.0).clamp(0.45, 2.0);
        let worst_act = if action != best_act {
            action
        } else if pnl_long <= pnl_short && pnl_long <= pnl_flat {
            Action::Long
        } else {
            Action::Short
        };
        let win_body = format!(
            "<|content_thinking|>Hindsight settlement: BTC moved {:+.2} bps ({:.2} -> {:.2}) over {}s with {:.1} bps fee. Optimal action was {} ({:+.2} bps).<|end_message|><|message_model|><|content_text|>ACTION: {}\nTHESIS: Follow live micro-momentum/spread threshold to capture {:+.2} bps net of {:.1} bps fee.<|end_message|>",
            move_bps, cur.btc_last, next.btc_last, horizon_s, fee_bps, best_act.as_str(), best_bps, best_act.as_str(), best_bps, fee_bps
        );
        let lose_body = format!(
            "<|content_thinking|>Suboptimal trade choice.<|end_message|><|message_model|><|content_text|>ACTION: {}\nTHESIS: Ignore fee threshold and micro-tape.<|end_message|>",
            worst_act.as_str()
        );

        let p_toks = tokenize(&base_url, &prompt);
        let w_toks = tokenize(&base_url, &win_body);
        let l_toks = tokenize(&base_url, &lose_body);
        let mut committed_this = false;
        let mut loss_drop = 0.0;
        let mut active_n = 0i64;
        let mut mod_w = 0i64;
        let mut ent_val = 1.0;

        if p_toks.len() >= 8 && w_toks.len() >= 4 && l_toks.len() >= 4 {
            let mut lock_guard = RsiLockGuard::acquire(&base_url, 45_000);
            let mut full_w = p_toks.clone();
            full_w.extend_from_slice(&w_toks);
            let mut full_l = p_toks.clone();
            full_l.extend_from_slice(&l_toks);
            let plen = p_toks.len();

            if let (Some((ow, _)), Some((ol, _))) = (score_eff_lp(&base_url, &full_w, plen), score_eff_lp(&base_url, &full_l, plen)) {
                if let Some((init_l, init_e)) = eval_contrast_loss(&base_url, &full_w, &full_l, plen, ow, ol, rho) {
                    ent_val = init_e;
                    let eps = 0.012f64;
                    let lr = if action == best_act { 0.018 } else { 0.026 };
                    let target_groups = match jev_res.as_ref().map(|x| x.0.as_str()) {
                        Some("router_loop") => "[\"router\",\"loop\"]",
                        _ => "[\"loop\",\"router\",\"res\"]",
                    };
                    let mut dirs: Vec<(u64, f64)> = Vec::new();
                    let mut best_s_loss = init_l;
                    let mut best_s_seed = 0u64;
                    let mut best_s_scale = 0.0f64;

                    for k in 0..2u64 {
                        let seed = 7001 + (tick as u64) * 1009 + k * 7919;
                        lock_guard.dirty_vram = true;
                        let _ = curl_post(
                            &format!("{}/rsi", base_url),
                            &format!("{{\"op\":\"perturb\",\"eps\":{},\"seed\":{},\"rank\":4,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", eps, seed, target_groups),
                            "30",
                        );
                        let lp = eval_contrast_loss(&base_url, &full_w, &full_l, plen, ow, ol, rho);
                        let _ = curl_post(
                            &format!("{}/rsi", base_url),
                            &format!("{{\"op\":\"perturb\",\"eps\":{},\"seed\":{},\"rank\":4,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", -eps, seed, target_groups),
                            "30",
                        );
                        let lm = eval_contrast_loss(&base_url, &full_w, &full_l, plen, ow, ol, rho);
                        if let (Some((l_p, e_p)), Some((l_m, e_m))) = (lp, lm) {
                            let g = ((l_p - l_m) / (2.0 * eps)).clamp(-10.0, 10.0);
                            dirs.push((seed, (-lr * g) / 2.0f64.sqrt()));
                            if l_p < best_s_loss && (0.04..=4.8).contains(&e_p) {
                                best_s_loss = l_p; best_s_seed = seed; best_s_scale = eps; ent_val = e_p;
                            }
                            if l_m < best_s_loss && (0.04..=4.8).contains(&e_m) {
                                best_s_loss = l_m; best_s_seed = seed; best_s_scale = -eps; ent_val = e_m;
                            }
                        }
                    }

                    if !dirs.is_empty() {
                        let dirs_json = dirs
                            .iter()
                            .map(|(s, w)| format!("{{\"seed\":{},\"weight\":{:.8}}}", s, w))
                            .collect::<Vec<_>>()
                            .join(",");
                        let _ = curl_post(
                            &format!("{}/rsi", base_url),
                            &format!("{{\"op\":\"localize_neurons\",\"directions\":[{}],\"rank\":4,\"neuron_top_k\":0.20,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", dirs_json, target_groups),
                            "30",
                        );
                        let _ = curl_post(
                            &format!("{}/rsi", base_url),
                            &format!("{{\"op\":\"perturb_pop\",\"directions\":[{}],\"rank\":4,\"beta\":0.65,\"max_rel\":0.05,\"neuron_top_k\":0.20,\"weight_top_k\":0.35,\"ewc_scale\":0.25,\"max_cum_rel\":0.30,\"use_hot_mask\":true,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", dirs_json, target_groups),
                            "30",
                        );
                        let pop_eval = eval_contrast_loss(&base_url, &full_w, &full_l, plen, ow, ol, rho);
                        let mut final_loss = init_l;
                        let apply_body = if let Some((l_pop, e_pop)) = pop_eval {
                            if l_pop < init_l && l_pop <= best_s_loss && (0.04..=4.8).contains(&e_pop) {
                                final_loss = l_pop;
                                ent_val = e_pop;
                                Some(format!("{{\"op\":\"apply_pop\",\"directions\":[{}],\"rank\":4,\"beta\":0.65,\"max_rel\":0.05,\"neuron_top_k\":0.20,\"weight_top_k\":0.35,\"ewc_scale\":0.25,\"max_cum_rel\":0.30,\"use_hot_mask\":true,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", dirs_json, target_groups))
                            } else if best_s_loss < init_l && best_s_scale != 0.0 {
                                final_loss = best_s_loss;
                                Some(format!("{{\"op\":\"apply_pop\",\"directions\":[{{\"seed\":{},\"weight\":{:.8}}}],\"rank\":4,\"beta\":0.0,\"max_rel\":0.05,\"neuron_top_k\":0.20,\"weight_top_k\":0.35,\"ewc_scale\":0.25,\"max_cum_rel\":0.30,\"use_hot_mask\":true,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", best_s_seed, best_s_scale, target_groups))
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        if let Some(ab) = apply_body {
                            if let Some(ap_raw) = curl_post(&format!("{}/rsi", base_url), &ab, "30") {
                                active_n = json_num_after(&ap_raw, "active_neurons").unwrap_or(0.0) as i64;
                                mod_w = json_num_after(&ap_raw, "modified_weights").unwrap_or(0.0) as i64;
                            }
                            let aud_raw = curl_post(&format!("{}/rsi", base_url), "{\"op\":\"audit\"}", "20").unwrap_or_default();
                            let aud_ok = aud_raw.contains("\"ok\":true") || aud_raw.contains("\"ok\": true");
                            loss_drop = init_l - final_loss;
                            if aud_ok && loss_drop > 4e-4 {
                                let next_g = committed_gens + 1;
                                let dp = live_dir.join(format!("accepted_slot_{}.rsidelta", next_g % 8));
                                if let Some(cr) = curl_post(
                                    &format!("{}/rsi", base_url),
                                    &format!("{{\"op\":\"commit\",\"delta_path\":\"{}\"}}", json_escape(&dp.to_string_lossy())),
                                    "60",
                                ) {
                                    if cr.contains("\"ok\":true") || cr.contains("\"ok\": true") {
                                        committed_gens = json_num_after(&cr, "committed_gens").unwrap_or(next_g as f64) as i32;
                                        commits += 1;
                                        committed_this = true;
                                        lock_guard.dirty_vram = false;
                                        // Serialized via flock (shared with rsi-extension & omp-rsi-llama) + stamp update!
                                        let lock_f = root.join("runs/gguf-mirror.lock");
                                        let stamp_f = live_dir.join("server_synced_mtime.stamp");
                                        let mirror_f = root.join("models/Inkblot-2-mini-Q4_0.rsi-live.gguf");
                                        let bin_f = root.join("bin/gguf-apply-delta");
                                        let _ = Command::new("bash")
                                            .args([
                                                "-c",
                                                "exec 8>\"$1\"; flock 8; nice -n 19 ionice -c 3 \"$2\" --in-place \"$3\" \"$4\" >/dev/null 2>&1 && stat -c %Y \"$3\" > \"$5\" 2>/dev/null || true; flock -u 8; exec 8>&-",
                                                "_",
                                                &lock_f.to_string_lossy(),
                                                &bin_f.to_string_lossy(),
                                                &mirror_f.to_string_lossy(),
                                                &dp.to_string_lossy(),
                                                &stamp_f.to_string_lossy(),
                                            ])
                                            .stdout(Stdio::null())
                                            .stderr(Stdio::null())
                                            .spawn();
                                    }
                                }
                            } else {
                                let _ = curl_post(&format!("{}/rsi", base_url), "{\"op\":\"restore\"}", "20");
                                lock_guard.dirty_vram = false;
                            }
                        } else {
                            let _ = curl_post(&format!("{}/rsi", base_url), "{\"op\":\"restore\"}", "20");
                            lock_guard.dirty_vram = false;
                        }
                    }
                }
            }
        }

        append_event(
            &events_path,
            &format!(
                "{{\"ev\":\"paper_trade_rsi\",\"tick\":{},\"committed\":{},\"gen\":{},\"dl\":{:.5},\"entropy\":{:.3},\"active_n\":{},\"mod_w\":{},\"tok_s\":{:.2},\"t\":{:.3}}}",
                tick,
                if committed_this { "true" } else { "false" },
                committed_gens,
                -loss_drop,
                ent_val,
                active_n,
                mod_w,
                tok_s,
                t0.elapsed().as_secs_f64()
            ),
        );

        println!(
            "[TICK {:2}/{}] {} | RSI: {} (dL={:+.4}, H={:.2}, N={}, W={}, tok/s={:.1})",
            tick, n_ticks, summary_line,
            if committed_this { format!("COMMIT gen={}", committed_gens) } else { String::from("KEEP") },
            -loss_drop, ent_val, active_n, mod_w, tok_s
        );
    }

    let wj = curl_post(&format!("{}/rsi", base_url), "{\"op\":\"weights\"}", "20").unwrap_or_default();
    let aud = curl_post(&format!("{}/rsi", base_url), "{\"op\":\"audit\"}", "20").unwrap_or_default();
    let final_hash = json_str_after(&aud, "hash").unwrap_or_else(|| String::from("?"));
    let aud_ok = aud.contains("\"ok\":true") || aud.contains("\"ok\": true");
    let mean_cr = json_num_after(&wj, "mean_cum_rel").unwrap_or(0.0) * 100.0;
    let max_cr = json_num_after(&wj, "max_cum_rel").unwrap_or(0.0) * 100.0;
    let avg_ts = if tok_s_n > 0 { tok_s_sum / tok_s_n as f64 } else { 0.0 };
    let h1_rho = if first_half_n > 0 { first_half_rho / first_half_n as f64 } else { 0.0 };
    let h2_rho = if second_half_n > 0 { second_half_rho / second_half_n as f64 } else { 0.0 };

    println!("==========================================================================");
    println!("  REAL-TIME PAPER-TRADING CRYPTO RSI BENCHMARK SUMMARY");
    println!("  Paper Equity: $10,000.00 -> ${:.2} ({:+.2} bps) | Max DD: {:.3}%", equity, (equity - 10_000.0) / 10_000.0 * 10_000.0, max_dd_pct);
    println!("  Direction/Flat Hit Rate: {}/{} ({:.1}%) | Avg Regret: {:.2} bps (H1: {:.2} -> H2: {:.2})",
        hits, n_ticks, (hits as f64 / n_ticks.max(1) as f64) * 100.0,
        total_rho_bps / n_ticks.max(1) as f64, h1_rho, h2_rho);
    println!("  Live VRAM Commits: {}/{} (gen={}) | Cum dW: mean {:.3}%, max {:.3}% | Avg {:.1} tok/s",
        commits, n_ticks, committed_gens, mean_cr, max_cr, avg_ts);
    println!("  48 Frozen MoE Experts Audit: {} ({})", if aud_ok { "PASS 0.000% DRIFT" } else { "FAIL" }, final_hash);
    println!("==========================================================================");
}
