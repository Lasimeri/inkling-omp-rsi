// rsi_crypto_tui.rs -- Pure-Rust Real-Time Paper-Trading Crypto RSI Benchmark TUI
// Zero external crates, zero ratatui, zero Python, zero /tmp.
// Build: rustc -O --edition=2024 -D warnings src/rsi_crypto_tui.rs -o bin/rsi-crypto-tui
// Usage:
//   rsi-crypto-tui                  (live full-screen auto-refreshing TUI, q=quit, p=pause)
//   rsi-crypto-tui --oneshot        (single ANSI-colored TUI frame to stdout)
//   rsi-crypto-tui --plain          (single clean plain-Unicode TUI frame, no ANSI escapes)

use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::thread;
use std::time::Duration;

#[derive(Clone, Debug)]
struct TradeRow {
    tick: i64,
    sym: String,
    start_eq: f64,
    action: String,
    best: String,
    pos: String,
    btc_qty: f64,
    cash: f64,
    avg_entry: f64,
    realized: f64,
    unrealized: f64,
    buys: i64,
    sells: i64,
    closed: i64,
    wins: i64,
    price: f64,
    move_bps: f64,
    pnl_bps: f64,
    rho_bps: f64,
    equity: f64,
    t_sec: f64,
    jev_sub: String,
    rsi_gen: i64,
    rsi_dl: f64,
    rsi_h: f64,
    rsi_n: i64,
    rsi_w: i64,
    tok_s: f64,
    committed: bool,
}

#[derive(Default, Clone)]
struct TensorInfo {
    name: String,
    group: String,
    cum_rel: f64,
    ne: i64,
    cg: i64,
}

#[derive(Default, Clone)]
struct ServerState {
    up: bool,
    jev_up: bool,
    committed_gens: i64,
    rollback_count: i64,
    audit_ok: bool,
    expert_hash: String,
    frozen_experts: i64,
    active_neurons: i64,
    total_neurons: i64,
    modified_weights: i64,
    total_params: i64,
    mean_cum_rel: f64,
    max_cum_rel: f64,
    mmap_lines: usize,
    top_tensors: Vec<TensorInfo>,
}

#[derive(Default, Clone)]
struct HwStats {
    vram_used_mb: f64,
    vram_total_mb: f64,
    gpu_util: i32,
    gpu_watts: i32,
    gpu_temp: i32,
    ram_used_gb: f64,
    ram_total_gb: f64,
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
            out.push(bytes[pos + 1] as char);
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

fn tcp_alive(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(80)).is_ok()
}

fn http_post_rsi(port: u16, body: &str) -> Option<String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(250)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1200)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let req = format!(
        "POST /rsi HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
        port,
        body.len(),
        body
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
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

fn count_server_mmap_gguf(port: u16) -> usize {
    let port_flag = format!("--port {}", port);
    let entries = match fs::read_dir("/proc") {
        Ok(e) => e,
        Err(_) => return 0,
    };
    for ent in entries.flatten() {
        let name = ent.file_name();
        let pid_str = name.to_string_lossy();
        if !pid_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if let Ok(raw_cmd) = fs::read(format!("/proc/{}/cmdline", pid_str)) {
            let cmd = raw_cmd
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| String::from_utf8_lossy(s))
                .collect::<Vec<_>>()
                .join(" ");
            if cmd.contains("llama-server") && cmd.contains(&port_flag) {
                let maps = fs::read_to_string(format!("/proc/{}/maps", pid_str)).unwrap_or_default();
                return maps.lines().filter(|l| l.contains(".gguf")).count();
            }
        }
    }
    0
}

fn poll_server(port: u16) -> ServerState {
    let mut s = ServerState::default();
    s.up = tcp_alive(port);
    s.jev_up = tcp_alive(8097);
    s.mmap_lines = count_server_mmap_gguf(port);
    if !s.up {
        return s;
    }
    if let Some(st) = http_post_rsi(port, "{\"op\":\"status\",\"scope\":\"all\"}") {
        s.committed_gens = json_num_after(&st, "committed_gens").unwrap_or(0.0) as i64;
        s.rollback_count = json_num_after(&st, "rollback_count").unwrap_or(0.0) as i64;
        s.frozen_experts = json_num_after(&st, "frozen_experts").unwrap_or(48.0) as i64;
        s.total_params = json_num_after(&st, "total_params").unwrap_or(36_074_496.0) as i64;
        s.expert_hash = json_str_after(&st, "expert_hash").unwrap_or_else(|| String::from("?"));
        s.audit_ok = st.contains("\"ok\":true") || st.contains("\"ok\": true");
    }
    if let Some(wj) = http_post_rsi(port, "{\"op\":\"weights\"}") {
        s.mean_cum_rel = json_num_after(&wj, "mean_cum_rel").unwrap_or(0.0);
        s.max_cum_rel = json_num_after(&wj, "max_cum_rel").unwrap_or(0.0);
        s.active_neurons = json_num_after(&wj, "active_neurons").unwrap_or(0.0) as i64;
        s.total_neurons = json_num_after(&wj, "total_neurons").unwrap_or(338_048.0) as i64;
        s.modified_weights = json_num_after(&wj, "modified_weights").unwrap_or(0.0) as i64;
        if let Some(tp) = json_num_after(&wj, "total_params") {
            s.total_params = tp as i64;
        }
        // Parse top mutated tensors from the compact /rsi weights array
        let mut tensors: Vec<TensorInfo> = Vec::new();
        let mut rest = wj.as_str();
        while let Some(pos) = rest.find("{\"n\":") {
            let chunk = &rest[pos..];
            let end = chunk.find('}').unwrap_or(chunk.len());
            let obj = &chunk[..end];
            if let Some(name) = json_str_after(obj, "n") {
                let group = json_str_after(obj, "g").unwrap_or_else(|| String::from("?"));
                let cum_rel = json_num_after(obj, "cr").unwrap_or(0.0);
                let ne = json_num_after(obj, "ne").unwrap_or(0.0) as i64;
                let cg = json_num_after(obj, "cg").unwrap_or(0.0) as i64;
                if cum_rel > 0.0 || cg > 0 {
                    tensors.push(TensorInfo {
                        name,
                        group,
                        cum_rel,
                        ne,
                        cg,
                    });
                }
            }
            rest = &chunk[end.min(chunk.len())..];
        }
        tensors.sort_by(|a, b| b.cum_rel.partial_cmp(&a.cum_rel).unwrap_or(std::cmp::Ordering::Equal));
        tensors.truncate(5);
        s.top_tensors = tensors;
    }
    s
}

fn poll_hw() -> HwStats {
    let mut hw = HwStats::default();
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let line = String::from_utf8_lossy(&out.stdout);
            let parts: Vec<&str> = line.trim().split(',').map(|x| x.trim()).collect();
            if parts.len() >= 5 {
                hw.vram_used_mb = parts[0].parse().unwrap_or(0.0);
                hw.vram_total_mb = parts[1].parse().unwrap_or(24564.0);
                hw.gpu_util = parts[2].parse().unwrap_or(0);
                hw.gpu_watts = parts[3].parse::<f64>().unwrap_or(0.0).round() as i32;
                hw.gpu_temp = parts[4].parse::<f64>().unwrap_or(0.0).round() as i32;
            }
        }
    }
    if let Ok(mem) = fs::read_to_string("/proc/meminfo") {
        let mut tot = 0.0;
        let mut avail = 0.0;
        for l in mem.lines() {
            if l.starts_with("MemTotal:") {
                tot = l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
            } else if l.starts_with("MemAvailable:") {
                avail = l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
            }
        }
        hw.ram_total_gb = tot / (1024.0 * 1024.0);
        hw.ram_used_gb = (tot - avail).max(0.0) / (1024.0 * 1024.0);
    }
    hw
}

fn load_trades(events_path: &PathBuf) -> (Vec<TradeRow>, i64) {
    let raw = match fs::read_to_string(events_path) {
        Ok(r) => r,
        Err(_) => return (Vec::new(), 0),
    };
    let mut rows: Vec<TradeRow> = Vec::new();
    let mut last_jev = String::from("core");
    let mut bench_rb: i64 = 0;
    for line in raw.lines() {
        if line.contains("\"ev\":\"jev_ctrl\"") {
            if let Some(sub) = json_str_after(line, "subspace") {
                last_jev = match sub.as_str() {
                    "router_loop" => String::from("rtr_lp"),
                    "core_reasoning" => String::from("core"),
                    "polish_sparse" => String::from("polish"),
                    other => other.chars().take(6).collect(),
                };
            }
        } else if line.contains("\"ev\":\"canary_rollback\"") {
            bench_rb += 1;
        } else if line.contains("\"ev\":\"paper_trade\"") {
            let tick = json_num_after(line, "tick").unwrap_or(0.0) as i64;
            if tick == 1 {
                rows.clear();
                bench_rb = 0;
            }
            let row = TradeRow {
                tick,
                sym: json_str_after(line, "sym").unwrap_or_else(|| String::from("BTC")),
                start_eq: json_num_after(line, "start_eq").unwrap_or(10_000.0),
                action: json_str_after(line, "action").unwrap_or_else(|| String::from("HOLD")),
                best: json_str_after(line, "best").unwrap_or_else(|| String::from("HOLD")),
                pos: json_str_after(line, "pos").unwrap_or_else(|| String::from("CASH")),
                btc_qty: json_num_after(line, "btc_qty").unwrap_or(0.0),
                cash: json_num_after(line, "cash").unwrap_or(10_000.0),
                avg_entry: json_num_after(line, "avg_entry").unwrap_or(0.0),
                realized: json_num_after(line, "realized").unwrap_or(0.0),
                unrealized: json_num_after(line, "unrealized").unwrap_or(0.0),
                buys: json_num_after(line, "buys").unwrap_or(0.0) as i64,
                sells: json_num_after(line, "sells").unwrap_or(0.0) as i64,
                closed: json_num_after(line, "closed").unwrap_or(0.0) as i64,
                wins: json_num_after(line, "wins").unwrap_or(0.0) as i64,
                price: json_num_after(line, "price").unwrap_or(0.0),
                move_bps: json_num_after(line, "move_bps").unwrap_or(0.0),
                pnl_bps: json_num_after(line, "pnl_bps").unwrap_or(0.0),
                rho_bps: json_num_after(line, "rho_bps").unwrap_or(0.0),
                equity: json_num_after(line, "equity").unwrap_or(10_000.0),
                t_sec: json_num_after(line, "t").unwrap_or(0.0),
                jev_sub: last_jev.clone(),
                rsi_gen: json_num_after(line, "gen").unwrap_or(0.0) as i64,
                rsi_dl: json_num_after(line, "dl").unwrap_or(0.0),
                rsi_h: json_num_after(line, "entropy").unwrap_or(0.0),
                rsi_n: json_num_after(line, "active_n").unwrap_or(0.0) as i64,
                rsi_w: json_num_after(line, "mod_w").unwrap_or(0.0) as i64,
                tok_s: json_num_after(line, "tok_s").unwrap_or(0.0),
                committed: line.contains("\"committed\":true"),
            };
            rows.push(row);
        } else if line.contains("\"ev\":\"paper_trade_rsi\"") {
            let tick = json_num_after(line, "tick").unwrap_or(0.0) as i64;
            if let Some(r) = rows.iter_mut().rev().find(|x| x.tick == tick) {
                r.committed = line.contains("\"committed\":true");
                r.rsi_gen = json_num_after(line, "gen").unwrap_or(0.0) as i64;
                r.rsi_dl = json_num_after(line, "dl").unwrap_or(0.0);
                r.rsi_h = json_num_after(line, "entropy").unwrap_or(0.0);
                r.rsi_n = json_num_after(line, "active_n").unwrap_or(0.0) as i64;
                r.rsi_w = json_num_after(line, "mod_w").unwrap_or(0.0) as i64;
                r.tok_s = json_num_after(line, "tok_s").unwrap_or(0.0);
            }
        }
    }
    (rows, bench_rb)
}

fn sparkline(vals: &[f64]) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if vals.is_empty() {
        return String::from("(waiting for ticks)");
    }
    let min_v = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = (max_v - min_v).abs();
    let mut out = String::with_capacity(vals.len() * 3);
    for &v in vals {
        let idx = if span < 1e-9 {
            3
        } else {
            (((v - min_v) / span) * 7.0).round().clamp(0.0, 7.0) as usize
        };
        out.push(BARS[idx]);
    }
    out
}

fn bar_meter(frac: f64, width: usize) -> String {
    let f = frac.clamp(0.0, 1.0);
    let filled = (f * width as f64).round() as usize;
    let mut s = String::with_capacity(width * 3);
    for i in 0..width {
        s.push(if i < filled { '█' } else { '░' });
    }
    s
}

fn fit_chars(text: &str, width: usize) -> String {
    let mut out = String::with_capacity(width + 16);
    let mut count = 0usize;
    for ch in text.chars() {
        if count >= width {
            break;
        }
        out.push(ch);
        count += 1;
    }
    while count < width {
        out.push(' ');
        count += 1;
    }
    out
}

fn push_rule(buf: &mut String, l: &str, f: &str, r: &str, inner_w: usize) {
    buf.push_str(l);
    for _ in 0..inner_w {
        buf.push_str(f);
    }
    buf.push_str(r);
    buf.push('\n');
}

fn push_row(buf: &mut String, color: &str, text: &str, inner_w: usize, plain: bool) {
    let padded = fit_chars(text, inner_w.saturating_sub(2));
    if plain {
        buf.push_str("║ ");
        buf.push_str(&padded);
        buf.push_str(" ║\n");
    } else {
        buf.push_str("\x1b[1;36m║\x1b[0m ");
        buf.push_str(color);
        buf.push_str(&padded);
        buf.push_str("\x1b[0m \x1b[1;36m║\x1b[0m\n");
    }
}

fn fmt_px(px: f64) -> String {
    if px.abs() < 1.0 {
        format!("{:>8.5}", px)
    } else if px.abs() < 10.0 {
        format!("{:>8.4}", px)
    } else {
        format!("{:>8.2}", px)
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

fn render_frame(
    trades: &[TradeRow],
    bench_rb: i64,
    srv: &ServerState,
    hw: &HwStats,
    width: usize,
    tick_anim: usize,
    plain: bool,
    live_mode: bool,
) -> String {
    const SPIN: [char; 8] = ['|', '/', '-', '\\', '|', '/', '-', '\\'];
    let total_w = width.clamp(84, 100);
    let inner_w = total_w - 2;
    let mut buf = String::with_capacity(8192);
    if live_mode && !plain {
        buf.push_str("\x1b[H");
    }

    let sp = if live_mode { SPIN[tick_anim % SPIN.len()] } else { '*' };
    let border_c = if plain { "" } else { "\x1b[1;36m" };
    let reset_c = if plain { "" } else { "\x1b[0m" };

    // Top border
    buf.push_str(border_c);
    push_rule(&mut buf, "╔", "═", "╗", inner_w);
    buf.push_str(reset_c);

    let elapsed_s = trades.last().map(|t| t.t_sec).unwrap_or(0.0);
    let last_jev = trades.last().map(|t| t.jev_sub.as_str()).unwrap_or("core");
    let sym = trades.last().map(|t| t.sym.as_str()).unwrap_or("BTC");
    let title = format!(
        "{} INKBLOT CRYPTO PAPER-TRADING RSI TUI (PURE RUST) [{}-USD t={:.0}s JEV:{}]",
        sp, sym, elapsed_s, last_jev
    );
    push_row(&mut buf, "\x1b[1;37m", &title, inner_w, plain);

    let hw_line = format!(
        ":8200 [{}] 2x200K GPU-KV | JEV:{} | 3090Ti {:.1}/{:.1}G {}% {}W {}C | RAM {:.1}/{:.0}G | mmap:{}",
        if srv.up { "UP" } else { "DN" },
        if srv.jev_up { "CPU" } else { "OFF" },
        hw.vram_used_mb / 1024.0,
        hw.vram_total_mb / 1024.0,
        hw.gpu_util,
        hw.gpu_watts,
        hw.gpu_temp,
        hw.ram_used_gb,
        hw.ram_total_gb,
        if srv.mmap_lines == 0 { "OFF" } else { "ON!" }
    );
    push_row(
        &mut buf,
        if srv.up { "\x1b[0;32m" } else { "\x1b[1;31m" },
        &hw_line,
        inner_w,
        plain,
    );

    buf.push_str(border_c);
    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    buf.push_str(reset_c);

    // Compute portfolio & learning stats
    let n = trades.len();
    let start_eq = trades.first().map(|t| t.start_eq).unwrap_or(10_000.0).max(1.0);
    let cur_eq = trades.last().map(|t| t.equity).unwrap_or(start_eq);
    let ret_bps = (cur_eq - start_eq) / start_eq * 10_000.0;
    let mut peak = start_eq;
    let mut max_dd_pct = 0.0f64;
    let mut hits = 0usize;
    let mut total_rho = 0.0f64;
    let mut h1_rho = 0.0f64;
    let mut h2_rho = 0.0f64;
    let mut h1_n = 0usize;
    let mut h2_n = 0usize;
    let mut longs = 0usize;
    let mut shorts = 0usize;
    let mut flats = 0usize;
    let mut eq_series = Vec::with_capacity(n + 1);
    eq_series.push(start_eq);
    let mut px_series = Vec::with_capacity(n);
    let mut rho_series = Vec::with_capacity(n);
    for (idx, tr) in trades.iter().enumerate() {
        eq_series.push(tr.equity);
        px_series.push(tr.price);
        rho_series.push(tr.rho_bps);
        if tr.equity > peak {
            peak = tr.equity;
        }
        let dd = (peak - tr.equity) / peak * 100.0;
        if dd > max_dd_pct {
            max_dd_pct = dd;
        }
        if tr.action == tr.best || tr.pnl_bps > 0.0 || (tr.action == "HOLD" && tr.rho_bps < 0.15) {
            hits += 1;
        }
        match tr.action.as_str() {
            "BUY" | "LONG" => longs += 1,
            "SELL" | "SHORT" => shorts += 1,
            _ => flats += 1,
        }
        total_rho += tr.rho_bps;
        if idx < n / 2 {
            h1_rho += tr.rho_bps;
            h1_n += 1;
        } else {
            h2_rho += tr.rho_bps;
            h2_n += 1;
        }
    }
    let hit_pct = if n > 0 { (hits as f64 / n as f64) * 100.0 } else { 0.0 };
    let avg_rho = if n > 0 { total_rho / n as f64 } else { 0.0 };
    let h1_avg = if h1_n > 0 { h1_rho / h1_n as f64 } else { 0.0 };
    let h2_avg = if h2_n > 0 { h2_rho / h2_n as f64 } else { 0.0 };
    let last_px = trades.last().map(|t| t.price).unwrap_or(0.0);
    let first_px = trades.first().map(|t| t.price).unwrap_or(last_px);
    let bh_bps = if first_px > 1e-6 { (last_px - first_px) / first_px * 10_000.0 } else { 0.0 };

    let last_pos = trades.last().map(|t| t.pos.as_str()).unwrap_or("CASH");
    let last_qty = trades.last().map(|t| t.btc_qty).unwrap_or(0.0);
    let last_cash = trades.last().map(|t| t.cash).unwrap_or(start_eq);
    let last_entry = trades.last().map(|t| t.avg_entry).unwrap_or(0.0);
    let last_real = trades.last().map(|t| t.realized).unwrap_or(0.0);
    let last_unr = trades.last().map(|t| t.unrealized).unwrap_or(0.0);
    let last_buys = trades.last().map(|t| t.buys).unwrap_or(0);
    let last_sells = trades.last().map(|t| t.sells).unwrap_or(0);
    let last_closed = trades.last().map(|t| t.closed).unwrap_or(0);
    let last_wins = trades.last().map(|t| t.wins).unwrap_or(0);

    let kpi1 = format!(
        "EQUITY: ${:.2}/${:.0} ({:+.2}bps) | CASH: ${:.2} | POS: {} {}{} (@${})",
        cur_eq, start_eq, ret_bps, last_cash, last_pos, fmt_qty(last_qty), sym, fmt_px(last_entry).trim()
    );
    push_row(
        &mut buf,
        if ret_bps >= 0.0 { "\x1b[1;32m" } else { "\x1b[1;33m" },
        &kpi1,
        inner_w,
        plain,
    );

    let kpi2 = format!(
        "REALIZED: ${:+.2} | UNREAL: ${:+.2} | FILLS B:{} S:{} (Win {}/{}) | B&H:{:+.2}bps DD:{:.2}%",
        last_real, last_unr, last_buys, last_sells, last_wins, last_closed, bh_bps, max_dd_pct
    );
    push_row(&mut buf, "\x1b[1;33m", &kpi2, inner_w, plain);

    let kpi3 = format!(
        "TICKS:{} | HIT:{}/{} ({:.0}%) | ORD B:{} S:{} H:{} | REGRET:{:.2}bps (H1:{:.2}->H2:{:.2})",
        n, hits, n, hit_pct, longs, shorts, flats, avg_rho, h1_avg, h2_avg
    );
    push_row(&mut buf, "\x1b[0;37m", &kpi3, inner_w, plain);

    let eq_tail = &eq_series[eq_series.len().saturating_sub(20)..];
    let px_tail = &px_series[px_series.len().saturating_sub(20)..];
    let rho_tail = &rho_series[rho_series.len().saturating_sub(14)..];
    let hit_bar = bar_meter(hit_pct / 100.0, 12);
    let spk_line = format!(
        "HIT [{}] | EQ: {} | {}: {} | RHO: {}",
        hit_bar,
        sparkline(eq_tail),
        sym,
        sparkline(px_tail),
        sparkline(rho_tail)
    );
    push_row(&mut buf, "\x1b[0;36m", &spk_line, inner_w, plain);

    buf.push_str(border_c);
    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    buf.push_str(reset_c);

    // Trade Ledger Header
    let hdr = format!("TICK | ORD  | OPT  | POS   | {:<9} | MOVE bps | REALIZED | UNREAL  |   EQUITY   | VERD", format!("{} PRICE", sym));
    push_row(&mut buf, "\x1b[1;37m", &hdr, inner_w, plain);
    let sep = "-----+------+------+-------+-----------+----------+----------+---------+------------+-----";
    push_row(&mut buf, "\x1b[0;90m", sep, inner_w, plain);

    if trades.is_empty() {
        push_row(
            &mut buf,
            "\x1b[0;33m",
            "No paper_trade events yet in runs/live/live_events.jsonl. Run omp-rsi-llama --bench-crypto",
            inner_w,
            plain,
        );
    } else {
        let start_idx = trades.len().saturating_sub(14);
        for tr in &trades[start_idx..] {
            let is_hit = tr.action == tr.best || tr.pnl_bps > 0.0 || (tr.action == "HOLD" && tr.rho_bps < 0.15);
            let verd = if tr.action == tr.best {
                "OPT"
            } else if tr.pnl_bps > 0.0 {
                "GAIN"
            } else if is_hit {
                "SAFE"
            } else {
                "MISS"
            };
            let line = format!(
                "#{:<3} | {:<4} | {:<4} | {:<5} | ${} | {:>+8.2} | ${:>+7.2} | ${:>+6.2} | ${:>9.2} | {:<4}",
                tr.tick,
                tr.action,
                tr.best,
                tr.pos,
                fmt_px(tr.price),
                tr.move_bps,
                tr.realized,
                tr.unrealized,
                tr.equity,
                verd
            );
            let col = if tr.action == "BUY" {
                "\x1b[1;32m"
            } else if tr.action == "SELL" {
                "\x1b[1;35m"
            } else if tr.action == tr.best {
                "\x1b[0;36m"
            } else if is_hit {
                "\x1b[0;37m"
            } else {
                "\x1b[1;31m"
            };
            push_row(&mut buf, col, &line, inner_w, plain);
        }
    }

    buf.push_str(border_c);
    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    buf.push_str(reset_c);

    // Neuron-Surgical Live VRAM Adaptation & Audit Section
    let npct = if srv.total_neurons > 0 {
        (srv.active_neurons as f64 / srv.total_neurons as f64) * 100.0
    } else {
        0.0
    };
    let wpct = if srv.total_params > 0 {
        (srv.modified_weights as f64 / srv.total_params as f64) * 100.0
    } else {
        0.0
    };
    let rsi1 = format!(
        "LIVE VRAM RSI: Gen={} RB={} | Neurons:{}/{} ({:.1}%) | Weights:{}/{} ({:.2}%)",
        srv.committed_gens,
        srv.rollback_count.max(bench_rb),
        srv.active_neurons,
        srv.total_neurons,
        npct,
        srv.modified_weights,
        srv.total_params,
        wpct
    );
    push_row(&mut buf, "\x1b[1;35m", &rsi1, inner_w, plain);

    let rsi2 = format!(
        "MANIFOLD dW: mean {:.3}% / max {:.3}% (cap 30%) | {}MoE: {} {}",
        srv.mean_cum_rel * 100.0,
        srv.max_cum_rel * 100.0,
        srv.frozen_experts,
        if srv.audit_ok { "PASS 0.000%" } else { "CHECK" },
        srv.expert_hash
    );
    push_row(
        &mut buf,
        if srv.audit_ok { "\x1b[0;32m" } else { "\x1b[1;31m" },
        &rsi2,
        inner_w,
        plain,
    );

    if !srv.top_tensors.is_empty() {
        for t in &srv.top_tensors {
            let meter = bar_meter((t.cum_rel / 0.10).min(1.0), 16);
            let tline = format!(
                "  {:<30} [{:<6}] [{}] dW:{:>6.3}% | ne:{:<7} cg:{}",
                t.name,
                t.group,
                meter,
                t.cum_rel * 100.0,
                t.ne,
                t.cg
            );
            push_row(&mut buf, "\x1b[0;35m", &tline, inner_w, plain);
        }
    } else {
        push_row(
            &mut buf,
            "\x1b[0;90m",
            "  Top mutated tensors: awaiting live VRAM commit on :8200",
            inner_w,
            plain,
        );
    }

    // Bottom border
    buf.push_str(border_c);
    push_rule(&mut buf, "╚", "═", "╝", inner_w);
    buf.push_str(reset_c);

    if live_mode && !plain {
        buf.push_str("  [LIVE 4 FPS | Ctrl+C to exit | Live Kraken/Coinbase Active BUY/SELL Paper-Trading]\x1b[K\n\x1b[J");
    }
    buf
}

struct AltScreenGuard;
impl AltScreenGuard {
    fn enter() -> Self {
        let mut out = io::stdout();
        let _ = out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
        let _ = out.flush();
        Self
    }
}
impl Drop for AltScreenGuard {
    fn drop(&mut self) {
        let mut out = io::stdout();
        let _ = out.write_all(b"\x1b[?25h\x1b[?1049l");
        let _ = out.flush();
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut oneshot = false;
    let mut plain = false;
    let mut port: u16 = 8200;
    let mut width: usize = 98;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--oneshot" => {
                oneshot = true;
                i += 1;
            }
            "--plain" => {
                oneshot = true;
                plain = true;
                i += 1;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8200);
                i += 2;
            }
            "--width" if i + 1 < args.len() => {
                width = args[i + 1].parse().unwrap_or(98);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let root = PathBuf::from("/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi");
    let events_path = root.join("runs/live/live_events.jsonl");

    if oneshot {
        let (trades, bench_rb) = load_trades(&events_path);
        let srv = poll_server(port);
        let hw = poll_hw();
        let frame = render_frame(&trades, bench_rb, &srv, &hw, width, 0, plain, false);
        print!("{}", frame);
        let _ = io::stdout().flush();
        return;
    }

    let _screen = AltScreenGuard::enter();
    let mut tick_anim = 0usize;
    let mut srv = poll_server(port);
    let mut hw = poll_hw();
    loop {
        let (trades, bench_rb) = load_trades(&events_path);
        if tick_anim % 4 == 0 {
            srv = poll_server(port);
            hw = poll_hw();
        }
        let frame = render_frame(&trades, bench_rb, &srv, &hw, width, tick_anim, false, true);
        print!("{}", frame);
        let _ = io::stdout().flush();
        tick_anim = tick_anim.wrapping_add(1);
        thread::sleep(Duration::from_millis(250));
    }
}
