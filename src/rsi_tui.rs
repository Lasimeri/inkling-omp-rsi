// src/rsi_tui.rs
// Pure Rust from-scratch ANSI/termios Single-Model OMP <-> RSI Control Monitor.
// Zero ratatui, zero external crates, zero Python -- pure std + POSIX libc FFI.

use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::fs::MetadataExt;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[repr(C)]
#[derive(Clone, Copy)]
struct Termios {
    c_iflag: u32,
    c_oflag: u32,
    c_cflag: u32,
    c_lflag: u32,
    c_line: u8,
    c_cc: [u8; 32],
    c_ispeed: u32,
    c_ospeed: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Winsize {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

const ICANON: u32 = 0x0002;
const ECHO: u32 = 0x0008;
const VMIN: usize = 6;
const VTIME: usize = 5;
const TCSANOW: i32 = 0;
const TIOCGWINSZ: u64 = 0x5413;
const POLLIN: i16 = 0x0001;
const SIGINT: i32 = 2;
const SIGTERM: i32 = 15;

unsafe extern "C" {
    fn isatty(fd: i32) -> i32;
    fn tcgetattr(fd: i32, termios_p: *mut Termios) -> i32;
    fn tcsetattr(fd: i32, optional_actions: i32, termios_p: *const Termios) -> i32;
    fn ioctl(fd: i32, request: u64, ...) -> i32;
    fn poll(fds: *mut PollFd, nfds: u64, timeout: i32) -> i32;
    fn read(fd: i32, buf: *mut core::ffi::c_void, count: usize) -> isize;
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_sig(_sig: i32) {
    STOP.store(true, Ordering::SeqCst);
}

struct RawTerm {
    active: bool,
    orig: Termios,
}

impl RawTerm {
    fn enter() -> Self {
        let mut orig = Termios {
            c_iflag: 0,
            c_oflag: 0,
            c_cflag: 0,
            c_lflag: 0,
            c_line: 0,
            c_cc: [0; 32],
            c_ispeed: 0,
            c_ospeed: 0,
        };
        let active = unsafe {
            if isatty(0) != 0 && tcgetattr(0, &mut orig) == 0 {
                let mut raw = orig;
                raw.c_lflag &= !(ICANON | ECHO);
                raw.c_cc[VMIN] = 0;
                raw.c_cc[VTIME] = 0;
                tcsetattr(0, TCSANOW, &raw);
                true
            } else {
                false
            }
        };
        if active {
            let mut out = io::stdout();
            let _ = out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
            let _ = out.flush();
        }
        Self { active, orig }
    }
}

impl Drop for RawTerm {
    fn drop(&mut self) {
        if self.active {
            unsafe {
                tcsetattr(0, TCSANOW, &self.orig);
            }
            let mut out = io::stdout();
            let _ = out.write_all(b"\x1b[0m\x1b[?25h\x1b[?1049l");
            let _ = out.flush();
        }
    }
}

fn term_size() -> (usize, usize) {
    let mut ws = Winsize { ws_row: 33, ws_col: 102, ws_xpixel: 0, ws_ypixel: 0 };
    unsafe {
        if ioctl(1, TIOCGWINSZ, &mut ws) == 0 && ws.ws_col >= 60 && ws.ws_row >= 18 {
            return (ws.ws_col as usize, ws.ws_row as usize);
        }
    }
    (102, 33)
}

fn poll_key(timeout_ms: i32) -> Option<u8> {
    let mut pfd = PollFd { fd: 0, events: POLLIN, revents: 0 };
    let r = unsafe { poll(&mut pfd, 1, timeout_ms) };
    if r > 0 && (pfd.revents & POLLIN) != 0 {
        let mut ch = 0u8;
        if unsafe { read(0, (&mut ch as *mut u8).cast::<core::ffi::c_void>(), 1) } == 1 {
            return Some(ch);
        }
    }
    None
}

fn tcp_alive(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(80)).is_ok()
}

fn read_gpu_stats() -> (f64, f64, i32, i32, i32) {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader,nounits"])
        .output();
    if let Ok(o) = out {
        if o.status.success() {
            let s = String::from_utf8_lossy(&o.stdout);
            if let Some(line) = s.lines().next() {
                let parts: Vec<&str> = line.split(',').map(|x| x.trim()).collect();
                if parts.len() >= 5 {
                    let vu = parts[0].parse::<f64>().unwrap_or(0.0);
                    let vt = parts[1].parse::<f64>().unwrap_or(24564.0);
                    let gu = parts[2].parse::<f64>().unwrap_or(0.0) as i32;
                    let gw = parts[3].parse::<f64>().unwrap_or(0.0) as i32;
                    let gc = parts[4].parse::<f64>().unwrap_or(0.0) as i32;
                    return (vu, vt, gu, gw, gc);
                }
            }
        }
    }
    (0.0, 24564.0, 0, 0, 0)
}

fn read_ram_gib() -> (f64, f64) {
    let mut tot_kb = 0.0f64;
    let mut avail_kb = 0.0f64;
    if let Ok(s) = fs::read_to_string("/proc/meminfo") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                tot_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            }
        }
    }
    let tot = tot_kb / (1024.0 * 1024.0);
    let used = (tot_kb - avail_kb).max(0.0) / (1024.0 * 1024.0);
    (used, tot)
}

// Lightweight zero-dep JSON field extractors for flat JSONL telemetry objects.
fn json_str(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\":\"", key);
    let pos = line.find(&pat)? + pat.len();
    let bytes = line.as_bytes();
    let mut out = String::new();
    let mut i = pos;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            let n = bytes[i + 1];
            match n {
                b'n' => out.push(' '),
                b't' => out.push(' '),
                _ => out.push(n as char),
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

fn json_num(line: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{}\":", key);
    let mut pos = line.find(&pat)? + pat.len();
    let bytes = line.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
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
        line[start..pos].parse::<f64>().ok()
    } else {
        None
    }
}

struct FeedItem {
    color: u8, // 0=white, 1=green, 2=yellow, 3=cyan, 4=red, 5=magenta
    text: String,
}

struct State {
    elapsed_s: f64,
    offload: String,
    mmap_lines: i32,
    edit_tensors: i32,
    edit_mib: f64,
    frozen_experts: i32,
    expert_hash: String,
    audit_ok: bool,
    turns_seen: i32,
    mistakes_seen: i32,
    commits: i32,
    reverts: i32,
    last_tok_s: f64,
    last_regret: f64,
    base_regret: f64,
    last_max_rel: f64,
    last_mean_rel: f64,
    zo_step: i32,
    zo_steps: i32,
    loss_hist: Vec<f64>,
    turn_state: String,
    last_mistake: String,
    judge_summary: String,
    done: bool,
    feed: Vec<FeedItem>,
}

impl State {
    fn new() -> Self {
        Self {
            elapsed_s: 0.0,
            offload: String::from("Single-GPU 2x125K Q4"),
            mmap_lines: 0,
            edit_tensors: 0,
            edit_mib: 0.0,
            frozen_experts: 48,
            expert_hash: String::from("pending"),
            audit_ok: false,
            turns_seen: 0,
            mistakes_seen: 0,
            commits: 0,
            reverts: 0,
            last_tok_s: 0.0,
            last_regret: 0.0,
            base_regret: 0.0,
            last_max_rel: 0.0,
            last_mean_rel: 0.0,
            zo_step: 0,
            zo_steps: 3,
            loss_hist: Vec::new(),
            turn_state: String::from("Connecting to single GPU server :8200..."),
            last_mistake: String::from("none yet"),
            judge_summary: String::from("standing by"),
            done: false,
            feed: Vec::new(),
        }
    }

    fn push_feed(&mut self, color: u8, text: String) {
        self.feed.push(FeedItem { color, text });
        if self.feed.len() > 24 {
            let drain = self.feed.len() - 24;
            self.feed.drain(0..drain);
        }
    }

    fn ingest(&mut self, line: &str) {
        let ev = match json_str(line, "ev") {
            Some(v) => v,
            None => return,
        };
        if let Some(t) = json_num(line, "t") {
            self.elapsed_s = t;
        }
        match ev.as_str() {
            "boot" => {
                if let Some(o) = json_str(line, "offload") { self.offload = o; }
                if let Some(m) = json_num(line, "mmap") { self.mmap_lines = m as i32; }
                if let Some(z) = json_num(line, "zo_steps") { self.zo_steps = z as i32; }
                self.turn_state = String::from("IDLE -- Ready for OMP Slot 0 turn (2x125K=250K Q4_0 KV)");
                self.push_feed(3, format!(
                    "[{:5.0}s] Booted {} (mmap: {}, barrier ARMED)",
                    self.elapsed_s, self.offload, if self.mmap_lines == 0 { "OFF" } else { "ON!" }
                ));
            }
            "vault" => {
                if let Some(v) = json_num(line, "edit_tensors") { self.edit_tensors = v as i32; }
                if let Some(v) = json_num(line, "edit_mib") { self.edit_mib = v; }
                if let Some(v) = json_num(line, "frozen_experts") { self.frozen_experts = v as i32; }
                if let Some(h) = json_str(line, "expert_hash") { self.expert_hash = h; }
                self.audit_ok = true;
                self.push_feed(1, format!(
                    "[{:5.0}s] Vault bound: {} F32 tensors ({:.1} MiB) | {} experts LOCKED ({})",
                    self.elapsed_s, self.edit_tensors, self.edit_mib, self.frozen_experts, self.expert_hash
                ));
            }
            "turn_start" => {
                let seq = json_num(line, "turn_seq").unwrap_or(0.0) as i32;
                let n_kv = json_num(line, "n_kv").unwrap_or(0.0) as i32;
                let n_gen = json_num(line, "n_gen").unwrap_or(0.0) as i32;
                let m = json_num(line, "mistake").unwrap_or(0.0) as i32;
                let mr = json_str(line, "mistake_reason").unwrap_or_default();
                self.turns_seen = seq.max(self.turns_seen + 1);
                if m > 0 {
                    self.mistakes_seen += 1;
                    self.last_mistake = if mr.is_empty() { String::from("mistake detected") } else { mr.clone() };
                }
                self.turn_state = format!("BARRIER HELD -- Turn #{} Slot 1 RSI Meta-Reasoning ({} KV tok)", seq, n_kv);
                self.push_feed(if m > 0 { 2 } else { 3 }, format!(
                    "[{:5.0}s] TURN #{} OMP->RSI ({} KV, {} gen){}",
                    self.elapsed_s, seq, n_kv, n_gen,
                    if m > 0 { format!(" [MISTAKE: {}]", self.last_mistake) } else { String::new() }
                ));
            }
            "gate_base" => {
                if let Some(r) = json_num(line, "mean_regret") {
                    self.base_regret = r;
                    self.last_regret = r;
                }
            }
            "rollout" => {
                let s = json_num(line, "s").unwrap_or(0.0) as i32;
                let tok = json_num(line, "tok").unwrap_or(0.0) as i32;
                let ts = json_num(line, "tok_s").unwrap_or(0.0);
                let pred = json_str(line, "pred").unwrap_or_else(|| String::from("?"));
                if ts > 0.0 { self.last_tok_s = ts; }
                self.push_feed(0, format!(
                    "[{:5.0}s] Slot 1 Pass {} -> {} ({} tok @ {:.1} tok/s GPU)",
                    self.elapsed_s, s + 1, pred, tok, ts
                ));
            }
            "judge" => {
                let v = json_num(line, "verdict").unwrap_or(0.0) as i32;
                let vo = json_num(line, "vs_omp").unwrap_or(0.0) as i32;
                let seq = json_num(line, "turn_seq").unwrap_or(0.0) as i32;
                let p_str = if v > 0 { "P1>P2" } else if v < 0 { "P2>P1" } else { "TIE" };
                let o_str = if vo > 0 { "RSI>OMP!" } else if vo < 0 { "OMP>RSI" } else { "TIE" };
                self.judge_summary = format!("T{}: {} | {}", seq, p_str, o_str);
                self.turn_state = format!("BARRIER HELD -- Turn #{} live ZO VRAM weight editing", seq);
                self.push_feed(if vo > 0 { 1 } else { 5 }, format!(
                    "[{:5.0}s] Pairwise Judge T{}: {} | {}",
                    self.elapsed_s, seq, p_str, o_str
                ));
            }
            "zo_step" => {
                let st = json_num(line, "step").unwrap_or(0.0) as i32;
                let sts = json_num(line, "steps").unwrap_or(3.0) as i32;
                let la = json_num(line, "l_after").unwrap_or(0.0);
                let mr = json_num(line, "mean_rel").unwrap_or(0.0);
                let mx = json_num(line, "max_rel").unwrap_or(0.0);
                self.zo_step = st;
                self.zo_steps = sts;
                self.last_mean_rel = mr;
                self.last_max_rel = mx;
                self.loss_hist.push(la);
                if self.loss_hist.len() > 28 {
                    let d = self.loss_hist.len() - 28;
                    self.loss_hist.drain(0..d);
                }
                self.push_feed(5, format!(
                    "[{:5.0}s] ZO Step {}/{} | loss={:.4} | mean_rel={:.3}% max_rel={:.3}%",
                    self.elapsed_s, st, sts, la, mr * 100.0, mx * 100.0
                ));
            }
            "audit" => {
                self.audit_ok = json_num(line, "ok").unwrap_or(0.0) > 0.5;
                if let Some(h) = json_str(line, "hash") { self.expert_hash = h; }
            }
            "gate_verdict" => {
                let acc = json_num(line, "accepted").unwrap_or(0.0) > 0.5;
                let br = json_num(line, "base_regret").unwrap_or(0.0);
                let cr = json_num(line, "cand_regret").unwrap_or(0.0);
                let ld = json_num(line, "loss_drop").unwrap_or(0.0);
                self.last_regret = cr;
                if acc {
                    self.commits += 1;
                    self.push_feed(1, format!(
                        "[{:5.0}s] COMMITTED LIVE IN VRAM! regret {:.4}->{:.4} (loss drop {:.4})",
                        self.elapsed_s, br, cr, ld
                    ));
                } else {
                    self.reverts += 1;
                    self.push_feed(2, format!(
                        "[{:5.0}s] Reverted trial safely (regret {:.4}->{:.4}, no regression)",
                        self.elapsed_s, br, cr
                    ));
                }
            }
            "hotload" => {
                let app = json_num(line, "applied").unwrap_or(0.0) as i32;
                let mx = json_num(line, "max_rel").unwrap_or(0.0);
                self.push_feed(1, format!(
                    "[{:5.0}s] LIVE WEIGHTS ACTIVE: {} F32 tensors updated in VRAM (max {:.2}%)",
                    self.elapsed_s, app, mx * 100.0
                ));
            }
            "disk_mirror" => {
                let ok = json_num(line, "ok").unwrap_or(0.0) > 0.5;
                let g = json_num(line, "gen").unwrap_or(0.0) as i32;
                self.push_feed(if ok { 1 } else { 4 }, format!(
                    "[{:5.0}s] DISK MIRROR gen {}: {} (fsync'd Inkblot-2-mini-Q4_0.rsi-live.gguf)",
                    self.elapsed_s, g, if ok { "SYNCED TO NVMe" } else { "FAILED" }
                ));
            }
            "turn_release" => {
                let seq = json_num(line, "turn_seq").unwrap_or(0.0) as i32;
                self.turn_state = format!("IDLE -- Released OMP Slot 0 after Turn #{} (Slot 1 KV cleared)", seq);
                self.push_feed(3, format!(
                    "[{:5.0}s] TURN #{} RSI->OMP released Slot 0 (125K KV intact)",
                    self.elapsed_s, seq
                ));
            }
            "done" => {
                self.done = true;
                self.turn_state = String::from("STOPPED -- Daemon exited cleanly");
                self.push_feed(2, format!("[{:5.0}s] Daemon exited (commits={})", self.elapsed_s, self.commits));
            }
            _ => {}
        }
    }
}

fn truncate_pad(s: &str, width: usize) -> String {
    let mut out = String::with_capacity(width);
    let mut count = 0usize;
    for ch in s.chars() {
        if count >= width { break; }
        let safe = if ch == '\n' || ch == '\r' || ch == '\t' { ' ' } else { ch };
        out.push(safe);
        count += 1;
    }
    while count < width {
        out.push(' ');
        count += 1;
    }
    out
}

fn push_rule(buf: &mut String, left: &str, fill: &str, right: &str, inner_w: usize) {
    buf.push_str("\x1b[0;36m");
    buf.push_str(left);
    for _ in 0..inner_w {
        buf.push_str(fill);
    }
    buf.push_str(right);
    buf.push_str("\x1b[0m\x1b[K\r\n");
}

fn push_row(buf: &mut String, color: &str, text: &str, inner_w: usize) {
    let content_w = inner_w.saturating_sub(2);
    buf.push_str("\x1b[0;36m║\x1b[0m ");
    buf.push_str(color);
    buf.push_str(&truncate_pad(text, content_w));
    buf.push_str("\x1b[0m \x1b[0;36m║\x1b[0m\x1b[K\r\n");
}

fn sparkline(vals: &[f64]) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if vals.is_empty() {
        return String::from("(awaiting first ZO step)");
    }
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    for &v in vals {
        if v < mn { mn = v; }
        if v > mx { mx = v; }
    }
    let span = (mx - mn).max(1e-9);
    let mut out = String::with_capacity(vals.len() * 3);
    for &v in vals {
        let idx = (((v - mn) / span) * 7.0).round().clamp(0.0, 7.0) as usize;
        out.push(BARS[idx]);
    }
    out
}

fn render(
    st: &State,
    paused: bool,
    srv_up: bool,
    gpu: (f64, f64, i32, i32, i32),
    ram: (f64, f64),
    cols: usize,
    rows: usize,
    oneshot: bool,
) {
    let inner_w = cols.clamp(68, 128).saturating_sub(2);
    let mut buf = String::with_capacity(8192);
    if !oneshot {
        buf.push_str("\x1b[H");
    }

    push_rule(&mut buf, "╔", "═", "╗", inner_w);
    let mode_lbl = if st.done { "STOPPED" } else if paused { "PAUSED" } else { "RUNNING" };
    let header = format!(
        "INKLING SINGLE-MODEL OMP <-> RSI MONITOR (RUST)  [{}]  Uptime: {:4.0}m {:02.0}s",
        mode_lbl,
        (st.elapsed_s / 60.0).floor(),
        st.elapsed_s % 60.0
    );
    push_row(&mut buf, "\x1b[1;37m", &header, inner_w);
    push_row(&mut buf, "\x1b[1;33m", &format!("TURN STATE : {}", st.turn_state), inner_w);
    push_rule(&mut buf, "╠", "═", "╣", inner_w);

    let srv_line = format!(
        "SINGLE SERVER :8200 [{}] | 1 Model | 2x125K (250K) Q4_0 KV | S0 OMP / S1 RSI (4096t)",
        if srv_up { "UP  " } else { "DOWN" }
    );
    push_row(&mut buf, if srv_up { "\x1b[1;32m" } else { "\x1b[1;31m" }, &srv_line, inner_w);

    let hw_line = format!(
        "RTX 3090 Ti: {:4.1}/{:4.1} GiB | Load {:3}% | {:3}W {:2}C | RAM: {:4.1}/{:4.1} GiB | mmap: {}",
        gpu.0 / 1024.0, gpu.1 / 1024.0, gpu.2, gpu.3, gpu.4, ram.0, ram.1,
        if st.mmap_lines == 0 { "OFF" } else { "ON!" }
    );
    push_row(&mut buf, "\x1b[0;32m", &hw_line, inner_w);

    let vault_line = format!(
        "RSI GPU Speed: {:4.1} t/s | Editable: {} F32 ({:.1} MiB) | {} MoE Experts: {}",
        st.last_tok_s, st.edit_tensors, st.edit_mib, st.frozen_experts,
        if st.audit_ok { "LOCKED (0% drift)" } else { "AUDIT PENDING" }
    );
    push_row(&mut buf, "\x1b[0;36m", &vault_line, inner_w);

    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    let stats_line = format!(
        "Turns: {:3} | Mistakes: {:3} | Live VRAM Commits: {:3} | Reverts: {:3} | Regret: {:.4} -> {:.4}",
        st.turns_seen, st.mistakes_seen, st.commits, st.reverts, st.base_regret, st.last_regret
    );
    push_row(&mut buf, "\x1b[1;37m", &stats_line, inner_w);

    let judge_line = format!(
        "Pairwise Judge: {} | Last Mistake: {}",
        st.judge_summary, st.last_mistake
    );
    push_row(&mut buf, "\x1b[0;33m", &judge_line, inner_w);

    let zo_line = format!(
        "ZO Step {}/{} | Delta mean={:.3}% max={:.3}% | Loss: {}",
        st.zo_step, st.zo_steps, st.last_mean_rel * 100.0, st.last_max_rel * 100.0, sparkline(&st.loss_hist)
    );
    push_row(&mut buf, "\x1b[0;35m", &zo_line, inner_w);

    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    push_row(&mut buf, "\x1b[1;36m", "LIVE INTER-TURN TELEMETRY FEED (100% OMP Reasoning Cache -> Live VRAM)", inner_w);

    let feed_rows = rows.saturating_sub(14).clamp(4, 18);
    let start = st.feed.len().saturating_sub(feed_rows);
    for i in 0..feed_rows {
        if let Some(item) = st.feed.get(start + i) {
            let col = match item.color {
                1 => "\x1b[0;32m",
                2 => "\x1b[0;33m",
                3 => "\x1b[0;36m",
                4 => "\x1b[1;31m",
                5 => "\x1b[0;35m",
                _ => "\x1b[0;37m",
            };
            push_row(&mut buf, col, &item.text, inner_w);
        } else {
            push_row(&mut buf, "\x1b[0;90m", "", inner_w);
        }
    }

    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    push_row(&mut buf, "\x1b[0;37m", "Keys: [p] Pause/Resume   [q] Quit   |   Pure Rust ANSI/termios (Zero ratatui)", inner_w);
    push_rule(&mut buf, "╚", "═", "╝", inner_w);
    if !oneshot {
        buf.push_str("\x1b[J");
    }

    let mut out = io::stdout();
    let _ = out.write_all(buf.as_bytes());
    let _ = out.flush();
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut events_path = String::from("/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi/runs/live/live_events.jsonl");
    let mut oneshot = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--events" if i + 1 < args.len() => {
                events_path = args[i + 1].clone();
                i += 2;
            }
            "--oneshot" => {
                oneshot = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    unsafe {
        signal(SIGINT, on_sig);
        signal(SIGTERM, on_sig);
    }

    let _raw = if oneshot { None } else { Some(RawTerm::enter()) };
    let mut st = State::new();
    let mut paused = false;
    let mut last_ino: u64 = 0;
    let mut file_pos: u64 = 0;
    let mut carry = String::new();

    let mut last_hw = Instant::now() - Duration::from_secs(5);
    let mut gpu = (0.0, 24564.0, 0, 0, 0);
    let mut ram = (0.0, 62.7);
    let mut srv_up = false;

    while !STOP.load(Ordering::SeqCst) {
        if !paused {
            if let Ok(meta) = fs::metadata(&events_path) {
                let ino = meta.ino();
                let sz = meta.len();
                if ino != last_ino || sz < file_pos {
                    st = State::new();
                    file_pos = 0;
                    carry.clear();
                    last_ino = ino;
                }
                if sz > file_pos {
                    if let Ok(mut f) = File::open(&events_path) {
                        if f.seek(SeekFrom::Start(file_pos)).is_ok() {
                            let mut chunk = String::new();
                            if f.read_to_string(&mut chunk).is_ok() {
                                file_pos = f.stream_position().unwrap_or(sz);
                                carry.push_str(&chunk);
                                while let Some(nl) = carry.find('\n') {
                                    let line = carry[..nl].to_string();
                                    carry.drain(..=nl);
                                    st.ingest(&line);
                                }
                            }
                        }
                    }
                }
            }
        }

        if last_hw.elapsed() >= Duration::from_millis(1000) || oneshot {
            gpu = read_gpu_stats();
            ram = read_ram_gib();
            srv_up = tcp_alive(8200);
            last_hw = Instant::now();
        }

        let (cols, rows) = term_size();
        render(&st, paused, srv_up, gpu, ram, cols, rows, oneshot);
        if oneshot {
            break;
        }

        if let Some(ch) = poll_key(120) {
            match ch {
                b'q' | b'Q' | 3 => break,
                b'p' | b'P' => paused = !paused,
                _ => {}
            }
        }
    }
}
