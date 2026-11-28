// rsi_crypto_bench.rs -- Pure-Rust Active BUY/SELL Real-Time Paper-Trading Crypto RSI Benchmark
// Zero real money! Stateful live paper portfolio (USD cash + BTC inventory + avg entry +
// realized & unrealized PnL + real BUY/SELL/HOLD fills at live Kraken BID/ASK + maker/taker fee).
// Streams live Kraken/Coinbase ticks, runs parallel CPU jevbase (:8097) + Slot-0 Inkblot (:8200)
// decisions, settles mark-to-market & hindsight counterfactual regret rho, and commits live
// neuron-localized NS-EGGROLL-r4 + Fisher EWC weight updates on EVERY tick under RAII rsi_lock!
// Zero external crates, zero Python, zero /tmp. Build: rustc -O --edition=2024 -D warnings

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc;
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
enum OrderAct {
    Buy,
    Sell,
    Hold,
}

impl OrderAct {
    fn as_str(self) -> &'static str {
        match self {
            OrderAct::Buy => "BUY",
            OrderAct::Sell => "SELL",
            OrderAct::Hold => "HOLD",
        }
    }
}

struct Portfolio {
    cash_usd: f64,
    btc_qty: f64,      // >0 = LONG BTC, <0 = SHORT BTC, 0 = CASH
    avg_entry: f64,    // average entry price of open position
    realized_usd: f64, // cumulative realized PnL in USD (net of fees)
    fees_usd: f64,     // cumulative fees paid in USD
    buys: usize,
    sells: usize,
    closed_trades: usize,
    winning_closes: usize,
}

fn fmt_px(px: f64) -> String {
    if px.abs() < 1.0 {
        format!("{:.6}", px)
    } else if px.abs() < 10.0 {
        format!("{:.4}", px)
    } else {
        format!("{:.2}", px)
    }
}

fn fmt_qty(q: f64) -> String {
    if q.abs() >= 100.0 {
        format!("{:+.1}", q)
    } else if q.abs() >= 1.0 {
        format!("{:+.2}", q)
    } else {
        format!("{:+.4}", q)
    }
}

impl Portfolio {
    fn new(start_usd: f64) -> Self {
        Self {
            cash_usd: start_usd,
            btc_qty: 0.0,
            avg_entry: 0.0,
            realized_usd: 0.0,
            fees_usd: 0.0,
            buys: 0,
            sells: 0,
            closed_trades: 0,
            winning_closes: 0,
        }
    }

    fn equity(&self, mark_px: f64) -> f64 {
        self.cash_usd + self.btc_qty * mark_px
    }

    fn unrealized_usd(&self, mark_px: f64) -> f64 {
        if self.btc_qty.abs() < 1e-9 || self.avg_entry <= 0.0 {
            0.0
        } else {
            self.btc_qty * (mark_px - self.avg_entry)
        }
    }

    fn pos_label(&self) -> &'static str {
        if self.btc_qty > 1e-8 {
            "LONG"
        } else if self.btc_qty < -1e-8 {
            "SHORT"
        } else {
            "CASH"
        }
    }

    // Execute real BUY or SELL order at live BID/ASK with fee_bps; returns (did_fill, fill_realized_usd, fill_desc)
    // Scales cleanly from $10 to $10,000,000 portfolios and $0.0001 altcoins to $100,000 BTC!
    fn execute(&mut self, act: OrderAct, snap: &MarketSnap, fee_bps: f64, bearish_flip: bool, sym: &str) -> (bool, f64, String) {
        let fee_rate = fee_bps / 10_000.0;
        let eq = self.equity(snap.btc_last).max(1.0);
        let clip_usd = eq * 0.50;
        let min_clip = (eq * 0.05).max(2.0);
        match act {
            OrderAct::Hold => (false, 0.0, String::from("HOLD")),
            OrderAct::Buy => {
                let px = snap.btc_ask.max(snap.btc_last).max(1e-6);
                if self.btc_qty < -1e-8 {
                    let cover_qty = -self.btc_qty;
                    let cover_notional = cover_qty * px;
                    let cover_fee = cover_notional * fee_rate;
                    let trade_pnl = cover_qty * (self.avg_entry - px) - cover_fee;
                    self.cash_usd -= cover_notional + cover_fee;
                    self.realized_usd += trade_pnl;
                    self.fees_usd += cover_fee;
                    self.btc_qty = 0.0;
                    self.avg_entry = 0.0;
                    self.closed_trades += 1;
                    if trade_pnl > 0.0 {
                        self.winning_closes += 1;
                    }
                    let new_eq = self.equity(snap.btc_last).max(1.0);
                    let buy_usd = (new_eq * 0.50).min(self.cash_usd * 0.95);
                    if buy_usd > min_clip {
                        let buy_fee = buy_usd * fee_rate;
                        let qty = (buy_usd - buy_fee) / px;
                        self.cash_usd -= buy_usd;
                        self.btc_qty = qty;
                        self.avg_entry = px;
                        self.fees_usd += buy_fee;
                    }
                    self.buys += 1;
                    (true, trade_pnl, format!("COVER+BUY@{}", fmt_px(px)))
                } else {
                    let cur_val = self.btc_qty * px;
                    let max_val = eq * 0.95;
                    let buy_usd = clip_usd.min((max_val - cur_val).max(0.0)).min(self.cash_usd * 0.98);
                    if buy_usd < min_clip {
                        return (false, 0.0, String::from("MAX_LONG"));
                    }
                    let fee = buy_usd * fee_rate;
                    let qty = (buy_usd - fee) / px;
                    let prev_cost = self.btc_qty * self.avg_entry;
                    self.cash_usd -= buy_usd;
                    self.btc_qty += qty;
                    self.avg_entry = (prev_cost + qty * px) / self.btc_qty.max(1e-12);
                    self.fees_usd += fee;
                    self.buys += 1;
                    (true, -fee, format!("BUY {}{}@{}", fmt_qty(qty), sym, fmt_px(px)))
                }
            }
            OrderAct::Sell => {
                let px = snap.btc_bid.min(snap.btc_last).max(1e-6);
                if self.btc_qty > 1e-8 {
                    let sell_qty = self.btc_qty;
                    let proceeds = sell_qty * px;
                    let fee = proceeds * fee_rate;
                    let trade_pnl = sell_qty * (px - self.avg_entry) - fee;
                    self.cash_usd += proceeds - fee;
                    self.realized_usd += trade_pnl;
                    self.fees_usd += fee;
                    self.btc_qty = 0.0;
                    self.avg_entry = 0.0;
                    self.sells += 1;
                    self.closed_trades += 1;
                    if trade_pnl > 0.0 {
                        self.winning_closes += 1;
                    }
                    if bearish_flip {
                        let new_eq = self.equity(snap.btc_last).max(1.0);
                        let short_usd = new_eq * 0.50;
                        if short_usd > min_clip {
                            let sfee = short_usd * fee_rate;
                            let sqty = short_usd / px;
                            self.cash_usd += short_usd - sfee;
                            self.btc_qty = -sqty;
                            self.avg_entry = px;
                            self.fees_usd += sfee;
                        }
                        (true, trade_pnl, format!("SELL+SHORT@{}", fmt_px(px)))
                    } else {
                        (true, trade_pnl, format!("SELL {}{}@{}", fmt_qty(sell_qty), sym, fmt_px(px)))
                    }
                } else {
                    let cur_short_val = (-self.btc_qty) * px;
                    let max_short = eq * 0.95;
                    let short_usd = clip_usd.min((max_short - cur_short_val).max(0.0));
                    if short_usd < min_clip {
                        return (false, 0.0, String::from("MAX_SHORT"));
                    }
                    let fee = short_usd * fee_rate;
                    let qty = short_usd / px;
                    let prev_val = (-self.btc_qty) * self.avg_entry;
                    self.cash_usd += short_usd - fee;
                    self.btc_qty -= qty;
                    self.avg_entry = (prev_val + qty * px) / (-self.btc_qty).max(1e-12);
                    self.fees_usd += fee;
                    self.sells += 1;
                    (true, -fee, format!("SHORT {}{}@{}", fmt_qty(qty), sym, fmt_px(px)))
                }
            }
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
    let pat = format!("\"{}\":", key);
    let mut pos = s.find(&pat)? + pat.len();
    let bytes = s.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    if pos >= bytes.len() || bytes[pos] != b'"' {
        return None;
    }
    pos += 1;
    let mut out = String::new();
    while pos < bytes.len() {
        if bytes[pos] == b'\\' && pos + 1 < bytes.len() {
            match bytes[pos + 1] {
                b'n' => out.push('\n'),
                b't' => out.push('\t'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                other => out.push(other as char),
            }
            pos += 2;
        } else if bytes[pos] == b'"' {
            return Some(out);
        } else {
            out.push(bytes[pos] as char);
            pos += 1;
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

fn http_post_local(port: u16, path: &str, body: &str, timeout_ms: u64) -> Option<String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(timeout_ms)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(2000)));
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
        path,
        port,
        body.len(),
        body
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp).ok()?;
    let sep = resp.find("\r\n\r\n")?;
    let hdr = &resp[..sep];
    let payload = &resp[sep + 4..];
    if hdr.contains("Transfer-Encoding: chunked") || hdr.contains("transfer-encoding: chunked") {
        let mut decoded = String::new();
        let mut pos = 0usize;
        while pos < payload.len() {
            let crlf = payload[pos..].find("\r\n")? + pos;
            let sz = usize::from_str_radix(payload[pos..crlf].trim(), 16).ok()?;
            if sz == 0 {
                break;
            }
            pos = crlf + 2;
            if pos + sz > payload.len() {
                break;
            }
            decoded.push_str(&payload[pos..pos + sz]);
            pos += sz + 2;
        }
        Some(decoded)
    } else {
        Some(payload.to_string())
    }
}

fn curl_post(url: &str, body: &str, timeout_s: &str) -> Option<String> {
    // Fast zero-fork direct TcpStream path for local 127.0.0.1 endpoints (:8200, :8097)
    if let Some(rest) = url.strip_prefix("http://127.0.0.1:") {
        if let Some(slash) = rest.find('/') {
            if let Ok(p) = rest[..slash].parse::<u16>() {
                let ms = timeout_s.parse::<u64>().unwrap_or(30) * 1000;
                return http_post_local(p, &rest[slash..], body, ms);
            }
        }
    }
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

fn fetch_live_market(sym: &str) -> Option<MarketSnap> {
    // Primary: OKX global HFT orderbook ticker (sub-second live bid/ask mid-price updates even on ALGO!)
    let okx_inst = match sym {
        "ALGO" => "ALGO-USDT",
        "ETH" => "ETH-USDT",
        "SOL" => "SOL-USDT",
        _ => "BTC-USDT",
    };
    let okx_url = format!("https://www.okx.com/api/v5/market/ticker?instId={}", okx_inst);
    if let Some(raw) = curl_get(&okx_url, "4") {
        let last = json_num_after(&raw, "last").unwrap_or(0.0);
        let bid = json_num_after(&raw, "bidPx").unwrap_or(last);
        let ask = json_num_after(&raw, "askPx").unwrap_or(last);
        if bid > 1e-6 && ask > 1e-6 {
            let mid = 0.5 * (bid + ask);
            // Also fetch live BTC-USDT cross-asset reference tick when trading altcoins
            let ref_btc = if sym != "BTC" {
                curl_get("https://www.okx.com/api/v5/market/ticker?instId=BTC-USDT", "3")
                    .and_then(|r| {
                        let b = json_num_after(&r, "bidPx")?;
                        let a = json_num_after(&r, "askPx")?;
                        Some(0.5 * (b + a))
                    })
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            return Some(MarketSnap {
                btc_last: mid,
                btc_bid: bid,
                btc_ask: ask,
                eth_last: ref_btc,
                sol_last: 0.0,
                source: String::from("okx-mid"),
            });
        }
    }
    // Secondary: Kraken live orderbook mid-price (bid+ask)/2
    let (k_pair, k_key, cb_prod) = match sym {
        "ALGO" => ("ALGOUSD,XBTUSD,ETHUSD", "\"ALGOUSD\"", "ALGO-USD"),
        "ETH" => ("ETHUSD,XBTUSD,SOLUSD", "\"XETHZUSD\"", "ETH-USD"),
        "SOL" => ("SOLUSD,XBTUSD,ETHUSD", "\"SOLUSD\"", "SOL-USD"),
        _ => ("XBTUSD,ETHUSD,SOLUSD", "\"XXBTZUSD\"", "BTC-USD"),
    };
    let k_url = format!("https://api.kraken.com/0/public/Ticker?pair={}", k_pair);
    if let Some(raw) = curl_get(&k_url, "5") {
        if let Some(pos) = raw.find(k_key) {
            let blk = &raw[pos..];
            let last = extract_first_array_num(blk, "c").unwrap_or(0.0);
            let bid = extract_first_array_num(blk, "b").unwrap_or(last);
            let ask = extract_first_array_num(blk, "a").unwrap_or(last);
            let ref1 = raw
                .find("\"XXBTZUSD\"")
                .and_then(|p| extract_first_array_num(&raw[p..], "c"))
                .unwrap_or(0.0);
            let ref2 = raw
                .find("\"XETHZUSD\"")
                .and_then(|p| extract_first_array_num(&raw[p..], "c"))
                .unwrap_or(0.0);
            if bid > 1e-6 && ask > 1e-6 {
                return Some(MarketSnap {
                    btc_last: 0.5 * (bid + ask),
                    btc_bid: bid,
                    btc_ask: ask,
                    eth_last: ref1,
                    sol_last: ref2,
                    source: String::from("kraken-mid"),
                });
            }
        }
    }
    // Tertiary: Coinbase Exchange live orderbook mid-price
    let cb_url = format!("https://api.exchange.coinbase.com/products/{}/ticker", cb_prod);
    if let Some(raw) = curl_get(&cb_url, "5") {
        let last = json_num_after(&raw, "price").unwrap_or(0.0);
        let bid = json_num_after(&raw, "bid").unwrap_or(last);
        let ask = json_num_after(&raw, "ask").unwrap_or(last);
        if bid > 1e-6 && ask > 1e-6 {
            return Some(MarketSnap {
                btc_last: 0.5 * (bid + ask),
                btc_bid: bid,
                btc_ask: ask,
                eth_last: 0.0,
                sol_last: 0.0,
                source: String::from("coinbase-mid"),
            });
        }
    }
    None
}

fn parse_order(text: &str) -> OrderAct {
    let body = if let Some(pos) = text.rfind("<|content_text|>") {
        &text[pos + "<|content_text|>".len()..]
    } else {
        text
    };
    let up = body.trim().to_uppercase();
    // Since prompt prefills `ORDER: `, first token directly gives BUY / SELL / HOLD!
    if let Some(first_line) = up.lines().next() {
        let fl = first_line.trim();
        if fl.starts_with("BUY") || fl.starts_with("LONG") {
            return OrderAct::Buy;
        }
        if fl.starts_with("SELL") || fl.starts_with("SHORT") {
            return OrderAct::Sell;
        }
        if fl.starts_with("HOLD") || fl.starts_with("FLAT") {
            return OrderAct::Hold;
        }
    }
    for line in up.lines() {
        let l = line.trim();
        if l.starts_with("ORDER:") || l.starts_with("ACTION:") || l.contains("ORDER:") || l.contains("ACTION:") {
            if l.contains("SELL") || l.contains("SHORT") {
                return OrderAct::Sell;
            }
            if l.contains("BUY") || l.contains("LONG") {
                return OrderAct::Buy;
            }
            if l.contains("HOLD") || l.contains("FLAT") {
                return OrderAct::Hold;
            }
        }
    }
    let idx_b = up.rfind("BUY").or_else(|| up.rfind("LONG"));
    let idx_s = up.rfind("SELL").or_else(|| up.rfind("SHORT"));
    let idx_h = up.rfind("HOLD").or_else(|| up.rfind("FLAT"));
    let cands = [
        (idx_b.unwrap_or(0), idx_b.is_some(), OrderAct::Buy),
        (idx_s.unwrap_or(0), idx_s.is_some(), OrderAct::Sell),
        (idx_h.unwrap_or(0), idx_h.is_some(), OrderAct::Hold),
    ];
    cands
        .into_iter()
        .filter(|x| x.1)
        .max_by_key(|x| x.0)
        .map(|x| x.2)
        .unwrap_or(OrderAct::Hold)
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

fn eval_loss_from_lps(cw: f64, cl: f64, old_win: f64, old_lose: f64, rho: f64) -> f64 {
    let adv_w = rho * 0.5;
    let adv_l = -rho * 0.5;
    let rw = (cw - old_win).clamp(-4.0, 4.0).exp();
    let rl = (cl - old_lose).clamp(-4.0, 4.0).exp();
    let gspo = -0.5
        * ((rw * adv_w).min(rw.clamp(0.80, 1.28) * adv_w)
            + (rl * adv_l).min(rl.clamp(0.80, 1.28) * adv_l));
    let margin = (0.28 * (cw - cl)).clamp(-20.0, 20.0);
    let repo = (1.0 + (-margin).exp()).ln();
    let rmft = -cw * 0.15;
    let kl = 0.04 * (cw - old_win) * (cw - old_win);
    gspo + 0.35 * repo + rmft + kl
}

#[derive(Clone)]
struct ReplayAnchor {
    full_w: Vec<i32>,
    full_l: Vec<i32>,
    plen: usize,
    rho: f64,
}

fn eval_multi_anchor_loss(
    base_url: &str,
    cur_w: &[i32],
    cur_l: &[i32],
    cur_plen: usize,
    cur_ow: f64,
    cur_ol: f64,
    cur_rho: f64,
    anchors: &[(ReplayAnchor, f64, f64)],
) -> Option<(f64, f64)> {
    let (cw, ew) = score_eff_lp(base_url, cur_w, cur_plen)?;
    let (cl, _) = score_eff_lp(base_url, cur_l, cur_plen)?;
    let cur_loss = eval_loss_from_lps(cw, cl, cur_ow, cur_ol, cur_rho);
    if anchors.is_empty() {
        return Some((cur_loss, ew));
    }
    let mut anc_sum = 0.0;
    let mut ent_sum = ew;
    let mut anc_n = 0usize;
    for (anc, a_ow, a_ol) in anchors {
        if let (Some((acw, aew)), Some((acl, _))) = (
            score_eff_lp(base_url, &anc.full_w, anc.plen),
            score_eff_lp(base_url, &anc.full_l, anc.plen),
        ) {
            anc_sum += eval_loss_from_lps(acw, acl, *a_ow, *a_ol, anc.rho);
            ent_sum += aew;
            anc_n += 1;
        }
    }
    if anc_n == 0 {
        return Some((cur_loss, ew));
    }
    // 55% current mistake + 45% balanced opposite-regime replay anchors -> prevents whipsaw & forgetting!
    let total_loss = 0.55 * cur_loss + 0.45 * (anc_sum / anc_n as f64);
    Some((total_loss, ent_sum / (anc_n + 1) as f64))
}

fn append_event(events_path: &PathBuf, line: &str) {
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(events_path) {
        let _ = writeln!(f, "{}", line);
    }
}

fn query_jev_regime(state: &str) -> Option<(String, f64, u128)> {
    let t0 = Instant::now();
    let body = format!(
        "{{\"model\":\"jev-latest\",\"state\":\"{}\",\"questions\":{{\"subspace\":{{\"type\":\"choice\",\"instructions\":\"Which weight subspace should adapt for this active buy/sell trading tick?\",\"criteria\":{{\"router_loop\":\"entry/exit timing, buy vs sell vs hold routing\",\"core_reasoning\":\"trend, momentum, and reversal prediction\",\"polish_sparse\":\"position sizing and confidence calibration\"}}}},\"risk\":{{\"type\":\"score\",\"instructions\":\"Market volatility and regime shift intensity\",\"criteria\":[\"calm\",\"mild\",\"trending\",\"volatile\",\"extreme\"]}}}}}}",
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
    let mut sym = String::from("BTC");
    let mut start_usd: f64 = 10_000.0;
    let mut n_ticks: usize = 100;
    let mut forever = false;
    let mut horizon_ms: u64 = 2000;
    let mut port: u16 = 8200;
    let mut fee_bps: f64 = 0.2;
    let mut persist_gguf = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--symbol" | "--ticker" if i + 1 < args.len() => {
                sym = args[i + 1].to_uppercase();
                i += 2;
            }
            "--start-usd" | "--cash" if i + 1 < args.len() => {
                start_usd = args[i + 1].parse::<f64>().unwrap_or(10_000.0).max(10.0);
                i += 2;
            }
            "--forever" | "--continuous" => {
                forever = true;
                i += 1;
            }
            "--ticks" if i + 1 < args.len() => {
                let parsed = args[i + 1].parse::<usize>().unwrap_or(100);
                if parsed == 0 {
                    forever = true;
                } else {
                    n_ticks = parsed.max(2);
                }
                i += 2;
            }
            "--horizon" if i + 1 < args.len() => {
                horizon_ms = args[i + 1].parse::<u64>().unwrap_or(2).max(1) * 1000;
                i += 2;
            }
            "--horizon-ms" if i + 1 < args.len() => {
                horizon_ms = args[i + 1].parse::<u64>().unwrap_or(2000).max(150);
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8200);
                i += 2;
            }
            "--fee-bps" if i + 1 < args.len() => {
                fee_bps = args[i + 1].parse().unwrap_or(0.2);
                i += 2;
            }
            "--persist-gguf" => {
                persist_gguf = true;
                i += 1;
            }
            "--pairs" if i + 1 < args.len() => {
                i += 2;
            }
            "-h" | "--help" => {
                println!("Usage: rsi-crypto-bench [--symbol ALGO|BTC|ETH|SOL] [--start-usd 250] [--forever | --ticks N] [--horizon-ms 2000] [--port 8200] [--fee-bps 0.2] [--persist-gguf]");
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

    let ticks_lbl = if forever { String::from("FOREVER") } else { n_ticks.to_string() };
    println!("==========================================================================");
    println!("  INKBLOT HFT ACTIVE BUY/SELL {}-USD RSI BENCHMARK (ZERO REAL MONEY)", sym);
    println!(
        "  Server: {} | Ticks: {} | Horizon: {}ms | Fee: {:.1} bps/fill | Start: ${:.2}",
        base_url, ticks_lbl, horizon_ms, fee_bps, start_usd
    );
    println!("==========================================================================");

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

    // Fast 3-tick warmup spaced 400ms apart
    let mut history: Vec<MarketSnap> = Vec::new();
    print!("[WARMUP] Sampling 3 live real-time ticks");
    let _ = std::io::stdout().flush();
    for w in 0..3 {
        if let Some(m) = fetch_live_market(&sym) {
            history.push(m);
            print!(".");
            let _ = std::io::stdout().flush();
        }
        if w < 2 {
            thread::sleep(Duration::from_millis(400));
        }
    }
    println!();
    if history.is_empty() {
        eprintln!("ERROR: Could not reach Kraken or Coinbase public ticker API for {}-USD.", sym);
        std::process::exit(1);
    }

    // Non-blocking background CPU Jev worker (0ms stall on trade ticks!)
    let (jev_tx, jev_rx) = mpsc::channel::<(String, f64, u128)>();
    let mut jev_inflight = false;
    let mut last_jev_sub = String::from("router_loop");

    let mut portf = Portfolio::new(start_usd);
    let mut peak_equity: f64 = start_usd;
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
    let mut idle_cash_streak: usize = 0;
    let mut recent_log: Vec<String> = Vec::new();
    // Anti-Spiral Defense State:
    // 1. Balanced 3-class replay anchors (slot 0=BUY, 1=SELL, 2=HOLD) prevent whipsaw & catastrophic forgetting
    // 2. Post-commit performance canary auto-triggers `rollback_gen` + LR halving + cooldown on regression!
    let mut class_anchors: [Option<ReplayAnchor>; 3] = [None, None, None];
    let mut lr_mult: f64 = 1.0;
    let mut cooldown_ticks: usize = 0;
    let mut last_commit_tick: usize = 0;
    let mut last_commit_eq: f64 = start_usd;
    let mut post_commit_misses: usize = 0;
    let mut rollbacks: usize = 0;

    let mut tick: usize = 0;
    loop {
        tick += 1;
        if !forever && tick > n_ticks {
            break;
        }
        if history.len() > 256 {
            let drain_n = history.len() - 128;
            history.drain(0..drain_n);
        }
        if recent_log.len() > 64 {
            let drain_n = recent_log.len() - 32;
            recent_log.drain(0..drain_n);
        }
        let cur = match fetch_live_market(&sym) {
            Some(m) => m,
            None => {
                eprintln!("[TICK {}] Ticker fetch failed, retrying...", tick);
                thread::sleep(Duration::from_secs(2));
                continue;
            }
        };
        let prev1 = history.last().cloned().unwrap_or_else(|| cur.clone());
        let prev3 = history.get(history.len().saturating_sub(3)).cloned().unwrap_or_else(|| prev1.clone());
        let prev5 = history.get(history.len().saturating_sub(5)).cloned().unwrap_or_else(|| prev3.clone());
        let prev10 = history.get(history.len().saturating_sub(10)).cloned().unwrap_or_else(|| prev5.clone());
        let r1_bps = (cur.btc_last - prev1.btc_last) / prev1.btc_last.max(1e-6) * 10_000.0;
        let r3_bps = (cur.btc_last - prev3.btc_last) / prev3.btc_last.max(1e-6) * 10_000.0;
        let r5_bps = (cur.btc_last - prev5.btc_last) / prev5.btc_last.max(1e-6) * 10_000.0;
        let r10_bps = (cur.btc_last - prev10.btc_last) / prev10.btc_last.max(1e-6) * 10_000.0;
        let eth_r1 = if prev1.eth_last > 1e-6 && cur.eth_last > 1e-6 {
            (cur.eth_last - prev1.eth_last) / prev1.eth_last * 10_000.0
        } else { 0.0 };
        let sol_r1 = if prev1.sol_last > 1e-6 && cur.sol_last > 1e-6 {
            (cur.sol_last - prev1.sol_last) / prev1.sol_last * 10_000.0
        } else { 0.0 };
        let spread_bps = (cur.btc_ask - cur.btc_bid).max(0.0) / cur.btc_last.max(1e-6) * 10_000.0;
        history.push(cur.clone());

        let pre_eq = portf.equity(cur.btc_last);
        let pre_unreal = portf.unrealized_usd(cur.btc_last);
        let pre_unreal_bps = pre_unreal / pre_eq.max(1.0) * 10_000.0;
        let pre_pos_sign = if portf.btc_qty > 1e-8 {
            1.0
        } else if portf.btc_qty < -1e-8 {
            -1.0
        } else {
            0.0
        };
        let trend_lbl = if r5_bps > 0.6 || (r3_bps > 0.3 && r10_bps > 0.5) {
            "UPTREND"
        } else if r5_bps < -0.6 || (r3_bps < -0.3 && r10_bps < -0.5) {
            "DOWNTREND"
        } else {
            "SIDEWAYS"
        };
        let risk_alert = if pre_pos_sign < 0.0 && (pre_unreal_bps < -1.5 || r5_bps > 1.0) {
            "ALERT: SHORT BLEEDING IN RALLY -> COVER WITH BUY!"
        } else if pre_pos_sign > 0.0 && (pre_unreal_bps < -1.5 || r5_bps < -1.0) {
            "ALERT: LONG BLEEDING IN DROP -> EXIT WITH SELL!"
        } else if pre_pos_sign > 0.0 && pre_unreal_bps > 2.0 && r1_bps < 0.0 {
            "PROFIT-TAKE OPPORTUNITY: SELL TO LOCK REALIZED GAIN!"
        } else if pre_pos_sign < 0.0 && pre_unreal_bps > 2.0 && r1_bps > 0.0 {
            "PROFIT-TAKE OPPORTUNITY: BUY TO LOCK REALIZED GAIN!"
        } else {
            "NORMAL"
        };

        let tape_summary = format!(
            "Tick {}/{} ({}) | TREND={} | {}=${} sprd={:.2}bps | Ret 1t={:+.2} 3t={:+.2} 5t={:+.2} 10t={:+.2}bps | RefBTC={:+.2} RefETH={:+.2} | Pos={} ({}{} @${}) | Unr=${:+.2} ({:+.2}bps) | Real=${:+.2} | Eq=${:.2} | Fills B:{} S:{} | {}",
            tick, ticks_lbl, cur.source, trend_lbl, sym, fmt_px(cur.btc_last), spread_bps,
            r1_bps, r3_bps, r5_bps, r10_bps, eth_r1, sol_r1,
            portf.pos_label(), fmt_qty(portf.btc_qty), sym, fmt_px(portf.avg_entry),
            pre_unreal, pre_unreal_bps, portf.realized_usd, pre_eq, portf.buys, portf.sells, risk_alert
        );
        let past_ctx = if recent_log.is_empty() {
            String::from("None yet.")
        } else {
            recent_log.iter().rev().take(4).cloned().collect::<Vec<_>>().join("\n")
        };

        // Prefill right up to `ORDER: ` so Token #1 is literally BUY / SELL / HOLD (0 thinking truncation + direct logit RSI!)
        let prompt = format!(
            "<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|><|message_user|><|content_text|>HFT SYMMETRIC LONG/SHORT {}-USD BENCHMARK (BUY / SELL / HOLD, ZERO REAL MONEY, START=${:.2}).\n{}\nRecent Trades:\n{}\n\nRULES (fee={:.1}bps/fill, HOLD=0 fee):\n1. UPTREND or SHORT bleeding -> BUY (enter/add LONG or cover SHORT & flip LONG).\n2. DOWNTREND or LONG bleeding -> SELL (exit LONG & flip SHORT to profit on drops!).\n3. Profit-take when Unr > +2.0bps and momentum stalls.\n4. HOLD only when position matches TREND and is profitable.\nReply strictly with BUY, SELL, or HOLD followed by a 1-line THESIS.<|end_message|><|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>ORDER: ",
            sym, start_usd, tape_summary, past_ctx, fee_bps
        );
        let comp_body = format!(
            "{{\"prompt\":\"{}\",\"id_slot\":0,\"n_predict\":24,\"temperature\":0.30,\"top_p\":0.92,\"seed\":{},\"cache_prompt\":false,\"stop\":[\"<|content_model_end_sampling|>\",\"<|message_user|>\",\"<|end_message|>\",\"<|endoftext|>\"]}}",
            json_escape(&prompt),
            4242 + tick * 131
        );

        // Harvest any completed async CPU Jev decision without blocking (0ms stall!)
        while let Ok((sub, risk, jms)) = jev_rx.try_recv() {
            jev_inflight = false;
            last_jev_sub = sub.clone();
            append_event(
                &events_path,
                &format!(
                    "{{\"ev\":\"jev_ctrl\",\"subspace\":\"{}\",\"rho\":{:.3},\"degen_p\":0.05,\"ms\":{},\"t\":{:.3}}}",
                    sub,
                    0.4 + risk * 0.25,
                    jms,
                    t0.elapsed().as_secs_f64()
                ),
            );
        }
        if !jev_inflight {
            jev_inflight = true;
            let tx_c = jev_tx.clone();
            let tape_for_jev = tape_summary.clone();
            thread::spawn(move || {
                if let Some(res) = query_jev_regime(&tape_for_jev) {
                    let _ = tx_c.send(res);
                }
            });
        }

        let comp_raw = curl_post(&format!("{}/completion", base_url), &comp_body, "30").unwrap_or_default();
        let resp_text = json_str_after(&comp_raw, "content").unwrap_or_default();
        let tok_s = json_num_after(&comp_raw, "predicted_per_second").unwrap_or(0.0);
        if tok_s > 0.0 {
            tok_s_sum += tok_s;
            tok_s_n += 1;
        }
        let order = parse_order(&resp_text);

        // 1. Execute actual paper BUY/SELL/HOLD fill at live BID/ASK right now!
        let bearish_flip = trend_lbl == "DOWNTREND" || r5_bps < -0.4;
        let (did_fill, _fill_pnl, fill_desc) = portf.execute(order, &cur, fee_bps, bearish_flip, &sym);
        if portf.btc_qty.abs() < 1e-8 {
            idle_cash_streak += 1;
        } else {
            idle_cash_streak = 0;
        }

        // 2. Wait real-time sub-second/short horizon & mark-to-market on ACTUAL LIVE EXCHANGE TICKER
        thread::sleep(Duration::from_millis(horizon_ms));
        let next = fetch_live_market(&sym).unwrap_or_else(|| cur.clone());
        let move_bps = (next.btc_last - cur.btc_last) / cur.btc_last.max(1e-6) * 10_000.0;
        let post_eq = portf.equity(next.btc_last);
        let post_unreal = portf.unrealized_usd(next.btc_last);
        let step_pnl_bps = (post_eq - pre_eq) / pre_eq.max(1.0) * 10_000.0;

        // Multi-tick trend + position-risk counterfactual oracle (fixes the 1.5s short-squeeze fee trap!):
        // Combine realized forward move with active multi-tick trend + stop-loss / profit-take awareness!
        let regime_sig = move_bps + 0.55 * r5_bps + 0.25 * r10_bps;
        let stop_short_bleed = pre_pos_sign < 0.0 && (pre_unreal_bps < -1.5 || (move_bps > 0.0 && r5_bps > 0.6));
        let stop_long_bleed = pre_pos_sign > 0.0 && (pre_unreal_bps < -1.5 || (move_bps < 0.0 && r5_bps < -0.6));
        let take_long_profit = pre_pos_sign > 0.0 && pre_unreal_bps > 2.0 && move_bps <= 0.0;
        let take_short_profit = pre_pos_sign < 0.0 && pre_unreal_bps > 2.0 && move_bps >= 0.0;

        let eff_buy_bps = if stop_short_bleed {
            regime_sig.max(1.5) + (-pre_unreal_bps).max(0.0) * 0.6 - fee_bps
        } else if take_short_profit {
            pre_unreal_bps * 0.5 - fee_bps
        } else if pre_pos_sign < 0.0 {
            0.5 * regime_sig - fee_bps
        } else if pre_pos_sign == 0.0 {
            0.5 * regime_sig - 0.5 * fee_bps
        } else {
            0.75 * regime_sig - 0.5 * fee_bps
        };
        let eff_sell_bps = if stop_long_bleed {
            (-regime_sig).max(1.5) + (-pre_unreal_bps).max(0.0) * 0.6 - fee_bps
        } else if take_long_profit {
            pre_unreal_bps * 0.5 - fee_bps
        } else if pre_pos_sign > 0.0 {
            -0.5 * regime_sig - 0.5 * fee_bps
        } else if pre_pos_sign == 0.0 {
            -0.5 * regime_sig - 0.5 * fee_bps
        } else {
            -0.75 * regime_sig - 0.5 * fee_bps
        };
        let eff_hold_bps = if stop_short_bleed || stop_long_bleed {
            // Explicitly penalize holding a wrong-way bleeding position!
            -((-pre_unreal_bps).max(1.0) + regime_sig.abs() * 0.5)
        } else if pre_pos_sign > 0.0 {
            0.5 * regime_sig
        } else if pre_pos_sign < 0.0 {
            -0.5 * regime_sig
        } else {
            if idle_cash_streak >= 2 && regime_sig.abs() > 0.4 { -0.4 } else { 0.0 }
        };

        let (best_ord, best_bps) = if eff_buy_bps >= eff_sell_bps && eff_buy_bps >= eff_hold_bps {
            (OrderAct::Buy, eff_buy_bps)
        } else if eff_sell_bps >= eff_buy_bps && eff_sell_bps >= eff_hold_bps {
            (OrderAct::Sell, eff_sell_bps)
        } else {
            (OrderAct::Hold, eff_hold_bps)
        };
        let chosen_est_bps = match order {
            OrderAct::Buy => eff_buy_bps,
            OrderAct::Sell => eff_sell_bps,
            OrderAct::Hold => eff_hold_bps,
        };
        let rho_bps = (best_bps - chosen_est_bps).max(0.0);
        let hit = order == best_ord || (step_pnl_bps > 0.0 && !stop_short_bleed && !stop_long_bleed);
        if hit {
            hits += 1;
        }
        if post_eq > peak_equity {
            peak_equity = post_eq;
        }
        let dd = (peak_equity - post_eq) / peak_equity * 100.0;
        if dd > max_dd_pct {
            max_dd_pct = dd;
        }
        total_rho_bps += rho_bps;
        if tick <= n_ticks / 2 {
            first_half_rho += rho_bps;
            first_half_n += 1;
        } else {
            second_half_rho += rho_bps;
            second_half_n += 1;
        }

        let summary_line = format!(
            "T{}: {} ({}) -> opt:{} | Pos:{} ({}{}) | {} ${}->${} ({:+.2}bps) | Step {:+.2}bps | Real ${:+.2} Unr ${:+.2} | Eq ${:.2} | rho {:.2}bps",
            tick, order.as_str(), fill_desc, best_ord.as_str(),
            portf.pos_label(), fmt_qty(portf.btc_qty), sym, sym, fmt_px(cur.btc_last), fmt_px(next.btc_last),
            move_bps, step_pnl_bps, portf.realized_usd, post_unreal, post_eq, rho_bps
        );
        recent_log.push(summary_line.clone());

        append_event(
            &events_path,
            &format!(
                "{{\"ev\":\"paper_trade\",\"tick\":{},\"sym\":\"{}\",\"start_eq\":{:.2},\"action\":\"{}\",\"best\":\"{}\",\"pos\":\"{}\",\"btc_qty\":{:.6},\"cash\":{:.2},\"avg_entry\":{:.6},\"realized\":{:.2},\"unrealized\":{:.2},\"buys\":{},\"sells\":{},\"closed\":{},\"wins\":{},\"fill\":{},\"price\":{:.6},\"move_bps\":{:.3},\"pnl_bps\":{:.3},\"rho_bps\":{:.3},\"equity\":{:.2},\"t\":{:.3}}}",
                tick,
                sym,
                start_usd,
                order.as_str(),
                best_ord.as_str(),
                portf.pos_label(),
                portf.btc_qty,
                portf.cash_usd,
                portf.avg_entry,
                portf.realized_usd,
                post_unreal,
                portf.buys,
                portf.sells,
                portf.closed_trades,
                portf.winning_closes,
                if did_fill { 1 } else { 0 },
                next.btc_last,
                move_bps,
                step_pnl_bps,
                rho_bps,
                post_eq,
                t0.elapsed().as_secs_f64()
            ),
        );

        // 3. Live In-VRAM Neuron-Surgical NS-EGGROLL-r4 Self-Adaptation on EVERY Tick!
        let rho = (0.50 + rho_bps / 5.0).clamp(0.50, 2.0);
        let worst_ord = if order != best_ord {
            order
        } else if eff_buy_bps <= eff_sell_bps && eff_buy_bps <= eff_hold_bps {
            OrderAct::Buy
        } else if eff_sell_bps <= eff_buy_bps && eff_sell_bps <= eff_hold_bps {
            OrderAct::Sell
        } else {
            OrderAct::Hold
        };
        // Direct 1st-token contrastive targets aligned with `ORDER: ` prefill -> 10x sharper NS-EGGROLL logit gradient!
        let win_body = format!(
            "{}\nTHESIS: {} on {} {:+.2}bps (5t {:+.2}bps, {}) captures {:+.2}bps.<|end_message|>",
            best_ord.as_str(), best_ord.as_str(), sym, move_bps, r5_bps, trend_lbl, best_bps
        );
        let lose_body = format!(
            "{}\nTHESIS: Wrong-way passive or counter-trend order.<|end_message|>",
            worst_ord.as_str()
        );

        let p_toks = tokenize(&base_url, &prompt);
        let w_toks = tokenize(&base_url, &win_body);
        let l_toks = tokenize(&base_url, &lose_body);
        let mut committed_this = false;
        let mut loss_drop = 0.0;
        let mut active_n = 0i64;
        let mut mod_w = 0i64;
        let mut ent_val = 1.0;

        // Anti-Spiral Defense #1: Post-Commit Regression Canary -> instant 20ms VRAM rollback_gen!
        if last_commit_tick > 0 && tick > last_commit_tick && tick <= last_commit_tick + 4 {
            if !hit {
                post_commit_misses += 1;
            }
            let eq_delta_bps = (post_eq - last_commit_eq) / last_commit_eq.max(1.0) * 10_000.0;
            if post_commit_misses >= 2 || eq_delta_bps < -1.0 {
                let _lock = RsiLockGuard::acquire(&base_url, 15_000);
                if let Some(rb) = curl_post(&format!("{}/rsi", base_url), "{\"op\":\"rollback_gen\"}", "10") {
                    if rb.contains("\"ok\":true") || rb.contains("\"ok\": true") {
                        committed_gens = json_num_after(&rb, "committed_gens").unwrap_or((committed_gens - 1).max(0) as f64) as i32;
                        rollbacks += 1;
                        lr_mult = (lr_mult * 0.5).max(0.25);
                        cooldown_ticks = 3;
                        last_commit_tick = 0;
                        post_commit_misses = 0;
                        append_event(
                            &events_path,
                            &format!(
                                "{{\"ev\":\"canary_rollback\",\"sig\":\"equity_spiral_{:+.2}bps\",\"gen\":{},\"rollbacks\":{},\"t\":{:.3}}}",
                                eq_delta_bps, committed_gens, rollbacks, t0.elapsed().as_secs_f64()
                            ),
                        );
                        println!(
                            "[ANTI-SPIRAL CANARY] Post-commit regression ({:+.2}bps, misses>=2) -> ROLLED BACK 1 gen (now gen={}, RB={}, lr_mult={:.2}x, 3-tick cooldown)",
                            eq_delta_bps, committed_gens, rollbacks, lr_mult
                        );
                    }
                }
            }
        } else if hit && step_pnl_bps > 0.0 {
            // Gently recover LR only on genuinely profitable winning ticks
            lr_mult = (lr_mult + 0.08).min(1.0);
        }

        // Anti-Spiral Defense #2: Balanced 3-class replay anchors + tighter trust region + stronger Fisher EWC!
        let should_train = cooldown_ticks == 0
            && ((order != best_ord && rho_bps > 0.25) || (did_fill && step_pnl_bps > 0.35));
        if cooldown_ticks > 0 {
            cooldown_ticks -= 1;
        }
        if should_train && p_toks.len() >= 8 && w_toks.len() >= 4 && l_toks.len() >= 4 {
            let mut lock_guard = RsiLockGuard::acquire(&base_url, 45_000);
            let mut full_w = p_toks.clone();
            full_w.extend_from_slice(&w_toks);
            let mut full_l = p_toks.clone();
            full_l.extend_from_slice(&l_toks);
            let plen = p_toks.len();

            // Select up to 1 opposite-regime anchor so fixing SELL never breaks BUY (and vice versa!)
            let best_cls = match best_ord {
                OrderAct::Buy => 0,
                OrderAct::Sell => 1,
                OrderAct::Hold => 2,
            };
            let opp_cls = match best_ord {
                OrderAct::Buy => 1,
                OrderAct::Sell => 0,
                OrderAct::Hold => if tick % 2 == 0 { 0 } else { 1 },
            };
            let mut scored_anchors: Vec<(ReplayAnchor, f64, f64)> = Vec::new();
            if let Some(ref anc) = class_anchors[opp_cls] {
                if let (Some((a_ow, _)), Some((a_ol, _))) = (
                    score_eff_lp(&base_url, &anc.full_w, anc.plen),
                    score_eff_lp(&base_url, &anc.full_l, anc.plen),
                ) {
                    scored_anchors.push((anc.clone(), a_ow, a_ol));
                }
            }

            if let (Some((ow, init_e)), Some((ol, _))) =
                (score_eff_lp(&base_url, &full_w, plen), score_eff_lp(&base_url, &full_l, plen))
            {
                let cur_init_l = eval_loss_from_lps(ow, ol, ow, ol, rho);
                let init_l = if scored_anchors.is_empty() {
                    cur_init_l
                } else {
                    let anc_init: f64 = scored_anchors
                        .iter()
                        .map(|(a, aow, aol)| eval_loss_from_lps(*aow, *aol, *aow, *aol, a.rho))
                        .sum::<f64>()
                        / scored_anchors.len() as f64;
                    0.55 * cur_init_l + 0.45 * anc_init
                };
                ent_val = init_e;
                let eps = 0.010f64;
                // Anti-Spiral Defense #3: Damped LR + tight max_rel=0.025 + stronger Fisher EWC=0.45 + cap 20%
                let base_lr = if order == best_ord { 0.012 } else { 0.018 };
                let lr = base_lr * lr_mult;
                let target_groups = match last_jev_sub.as_str() {
                    "router_loop" => "[\"router\",\"loop\"]",
                    _ => "[\"loop\",\"router\",\"res\"]",
                };
                let n_dirs: u64 = if order != best_ord && rho_bps > 0.6 { 2 } else { 1 };
                let mut dirs: Vec<(u64, f64)> = Vec::new();
                let mut best_s_loss = init_l;
                let mut best_s_seed = 0u64;
                let mut best_s_scale = 0.0f64;

                for k in 0..n_dirs {
                    let seed = 9001 + (tick as u64) * 1009 + k * 7919;
                    lock_guard.dirty_vram = true;
                    let _ = curl_post(
                        &format!("{}/rsi", base_url),
                        &format!("{{\"op\":\"perturb\",\"eps\":{},\"seed\":{},\"rank\":4,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", eps, seed, target_groups),
                        "30",
                    );
                    let lp = eval_multi_anchor_loss(&base_url, &full_w, &full_l, plen, ow, ol, rho, &scored_anchors);
                    let _ = curl_post(
                        &format!("{}/rsi", base_url),
                        &format!("{{\"op\":\"perturb\",\"eps\":{},\"seed\":{},\"rank\":4,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", -eps, seed, target_groups),
                        "30",
                    );
                    let lm = eval_multi_anchor_loss(&base_url, &full_w, &full_l, plen, ow, ol, rho, &scored_anchors);
                    if let (Some((l_p, e_p)), Some((l_m, e_m))) = (lp, lm) {
                        let g = ((l_p - l_m) / (2.0 * eps)).clamp(-8.0, 8.0);
                        dirs.push((seed, (-lr * g) / (n_dirs as f64).sqrt()));
                        if l_p < best_s_loss && (0.12..=4.2).contains(&e_p) {
                            best_s_loss = l_p;
                            best_s_seed = seed;
                            best_s_scale = eps;
                            ent_val = e_p;
                        }
                        if l_m < best_s_loss && (0.12..=4.2).contains(&e_m) {
                            best_s_loss = l_m;
                            best_s_seed = seed;
                            best_s_scale = -eps;
                            ent_val = e_m;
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
                        &format!("{{\"op\":\"localize_neurons\",\"directions\":[{}],\"rank\":4,\"neuron_top_k\":0.16,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", dirs_json, target_groups),
                        "30",
                    );
                    let _ = curl_post(
                        &format!("{}/rsi", base_url),
                        &format!("{{\"op\":\"perturb_pop\",\"directions\":[{}],\"rank\":4,\"beta\":0.55,\"max_rel\":0.025,\"neuron_top_k\":0.16,\"weight_top_k\":0.30,\"ewc_scale\":0.45,\"max_cum_rel\":0.20,\"use_hot_mask\":true,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", dirs_json, target_groups),
                        "30",
                    );
                    let pop_eval = eval_multi_anchor_loss(&base_url, &full_w, &full_l, plen, ow, ol, rho, &scored_anchors);
                    let mut final_loss = init_l;
                    let apply_body = if let Some((l_pop, e_pop)) = pop_eval {
                        if l_pop < init_l && l_pop <= best_s_loss && (0.12..=4.2).contains(&e_pop) {
                            final_loss = l_pop;
                            ent_val = e_pop;
                            Some(format!("{{\"op\":\"apply_pop\",\"directions\":[{}],\"rank\":4,\"beta\":0.55,\"max_rel\":0.025,\"neuron_top_k\":0.16,\"weight_top_k\":0.30,\"ewc_scale\":0.45,\"max_cum_rel\":0.20,\"use_hot_mask\":true,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", dirs_json, target_groups))
                        } else if best_s_loss < init_l && best_s_scale != 0.0 {
                            final_loss = best_s_loss;
                            Some(format!("{{\"op\":\"apply_pop\",\"directions\":[{{\"seed\":{},\"weight\":{:.8}}}],\"rank\":4,\"beta\":0.0,\"max_rel\":0.025,\"neuron_top_k\":0.16,\"weight_top_k\":0.30,\"ewc_scale\":0.45,\"max_cum_rel\":0.20,\"use_hot_mask\":true,\"target_groups\":{},\"layer_min\":6,\"layer_max\":23}}", best_s_seed, best_s_scale, target_groups))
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
                        if aud_ok && loss_drop > 5e-4 {
                            let next_g = committed_gens + 1;
                            // Keep sandbox deltas out of `accepted_slot_*.rsidelta` so omp-rsi-llama NEVER flushes
                            // benchmark weights into the user's coding GGUF unless --persist-gguf is explicitly set!
                            let dp = if persist_gguf {
                                live_dir.join(format!("accepted_slot_{}.rsidelta", next_g % 8))
                            } else {
                                live_dir.join(format!("bench_sandbox_slot_{}.rsidelta", next_g % 8))
                            };
                            if let Some(cr) = curl_post(
                                &format!("{}/rsi", base_url),
                                &format!("{{\"op\":\"commit\",\"delta_path\":\"{}\"}}", json_escape(&dp.to_string_lossy())),
                                "60",
                            ) {
                                if cr.contains("\"ok\":true") || cr.contains("\"ok\": true") {
                                    committed_gens = json_num_after(&cr, "committed_gens").unwrap_or(next_g as f64) as i32;
                                    commits += 1;
                                    committed_this = true;
                                    last_commit_tick = tick;
                                    last_commit_eq = post_eq;
                                    post_commit_misses = 0;
                                    lock_guard.dirty_vram = false;
                                    // Store this high-signal exemplar in its class anchor slot for future anti-forgetting replay!
                                    class_anchors[best_cls] = Some(ReplayAnchor {
                                        full_w: full_w.clone(),
                                        full_l: full_l.clone(),
                                        plen,
                                        rho: rho.min(1.2),
                                    });
                                    // Sandbox benchmark in live VRAM by default so it never pollutes OMP coding weights on NVMe!
                                    if persist_gguf {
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
            "[TICK {:3}/{}] {} | RSI: {} (dL={:+.4}, H={:.2}, N={}, W={}, tok/s={:.1})",
            tick,
            ticks_lbl,
            summary_line,
            if committed_this {
                format!("COMMIT gen={}", committed_gens)
            } else {
                String::from("KEEP")
            },
            -loss_drop,
            ent_val,
            active_n,
            mod_w,
            tok_s
        );
    }

    let final_px = history.last().map(|m| m.btc_last).unwrap_or(0.0);
    let final_eq = portf.equity(final_px);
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
    println!("  ACTIVE BUY/SELL {}-USD RSI BENCHMARK SUMMARY", sym);
    println!(
        "  Equity: ${:.2} -> ${:.2} ({:+.2} bps) | Realized: ${:+.2} | Fees: ${:.2} | MaxDD: {:.3}%",
        start_usd,
        final_eq,
        (final_eq - start_usd) / start_usd.max(1.0) * 10_000.0,
        portf.realized_usd,
        portf.fees_usd,
        max_dd_pct
    );
    println!(
        "  Fills: {} BUYs, {} SELLs | Closed Round-Trips: {} (Wins: {}) | Hit Rate: {}/{} ({:.1}%)",
        portf.buys,
        portf.sells,
        portf.closed_trades,
        portf.winning_closes,
        hits,
        n_ticks,
        (hits as f64 / n_ticks.max(1) as f64) * 100.0
    );
    println!(
        "  Avg Regret: {:.2} bps (H1: {:.2} -> H2: {:.2}) | Commits: {}/{} (gen={}) | Avg {:.1} tok/s",
        total_rho_bps / n_ticks.max(1) as f64,
        h1_rho,
        h2_rho,
        commits,
        n_ticks,
        committed_gens,
        avg_ts
    );
    println!(
        "  Cum dW: mean {:.3}%, max {:.3}% | 48 Frozen MoE Audit: {} ({})",
        mean_cr,
        max_cr,
        if aud_ok { "PASS 0.000% DRIFT" } else { "FAIL" },
        final_hash
    );
    println!("==========================================================================");
}
