// src/rsi_dashboard.rs
// Unified Pure-Rust From-Scratch ANSI/termios All-in-One RSI Mission Control Dashboard.
// Combines ALL THREE interfaces into ONE seamless live TUI:
//   [0] ALL-IN-ONE : Split 3-pane live view (Monitor + Meta-Reasoning + VRAM Weight-Diff Map)
//   [1] MONITOR    : Full-width Control Monitor, GPU/RAM telemetry, ZO sparkline, event feed
//   [2] REASONING  : Full-width 128 KiB Slot-1 Meta-Reasoning (4096 tok) with [j/k] scrollback
//   [3] WEIGHTS    : Full-width 24-Layer Heatmap + 300-tensor VRAM Weight-Diff table ([f]/[s])
// Zero ratatui, zero external crates, zero Python -- pure Rust std + POSIX libc FFI.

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
const POLLERR: i16 = 0x0008;
const POLLHUP: i16 = 0x0010;
const POLLNVAL: i16 = 0x0020;
const SIGINT: i32 = 2;
const SIGPIPE: i32 = 13;
const SIGTERM: i32 = 15;
const SIGWINCH: i32 = 28;
const MAX_THOUGHT_BUF: usize = 131072; // 128 KiB buffer for 4,096-token traces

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
static RESIZED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_sig(_sig: i32) {
    STOP.store(true, Ordering::SeqCst);
}

extern "C" fn on_winch(_sig: i32) {
    RESIZED.store(true, Ordering::SeqCst);
}

extern "C" fn on_ignore(_sig: i32) {}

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
    let mut ws = Winsize { ws_row: 0, ws_col: 0, ws_xpixel: 0, ws_ypixel: 0 };
    unsafe {
        if ioctl(1, TIOCGWINSZ, &mut ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0 {
            return (ws.ws_col as usize, ws.ws_row as usize);
        }
        if ioctl(0, TIOCGWINSZ, &mut ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0 {
            return (ws.ws_col as usize, ws.ws_row as usize);
        }
    }
    (120, 36)
}

fn poll_key(timeout_ms: i32) -> Option<u8> {
    let mut pfd = PollFd { fd: 0, events: POLLIN, revents: 0 };
    let r = unsafe { poll(&mut pfd, 1, timeout_ms) };
    if r > 0 {
        if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0 {
            STOP.store(true, Ordering::SeqCst);
            return None;
        }
        if (pfd.revents & POLLIN) != 0 {
            let mut ch = 0u8;
            let n = unsafe { read(0, (&mut ch as *mut u8).cast::<core::ffi::c_void>(), 1) };
            if n == 0 {
                STOP.store(true, Ordering::SeqCst);
                return None;
            }
            if n == 1 {
                return Some(ch);
            }
        }
    }
    None
}

fn tcp_alive(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(80)).is_ok()
}

fn post_rsi_http(port: u16, body: &str) -> Option<String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(250)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(2500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let req = format!(
        "POST /rsi HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
        port, body.len(), body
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
            if sz == 0 { break; }
            pos = crlf + 2;
            if pos + sz > payload.len() { break; }
            decoded.push_str(&payload[pos..pos + sz]);
            pos += sz + 2;
        }
        Some(decoded)
    } else {
        Some(payload.to_string())
    }
}

fn fetch_weights_http(port: u16) -> Option<String> {
    post_rsi_http(port, "{\"op\":\"weights\"}")
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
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

const SUBSPACE_KEYS: [&str; 7] = ["auto", "loop", "router", "router_loop", "res", "conv", "all"];
const SUBSPACE_LBLS: [&str; 7] = ["AUTO", "LOOP", "RTR", "LP+RT", "RES", "CONV", "ALL"];
const BAND_KEYS: [&str; 5] = ["auto", "core", "pre", "post", "all"];
const BAND_LBLS: [&str; 5] = ["AUTO", "L06-17", "L00-05", "L18-23", "L00-23"];
const TOPK_VALS: [f64; 6] = [0.0, 0.10, 0.20, 0.35, 0.60, 1.00];
const TOPK_LBLS: [&str; 6] = ["AUTO", "10%", "20%", "35%", "60%", "100%"];

struct SteerState {
    frozen: bool,
    subspace_idx: usize,
    band_idx: usize,
    lr_scale: f64,
    topk_idx: usize,
    directive: String,
    train_now_seq: u64,
    input_mode: bool,
    input_buf: String,
    status_msg: String,
}

impl SteerState {
    fn new() -> Self {
        Self {
            frozen: false,
            subspace_idx: 0,
            band_idx: 0,
            lr_scale: 1.0,
            topk_idx: 0,
            directive: String::new(),
            train_now_seq: 0,
            input_mode: false,
            input_buf: String::new(),
            status_msg: String::new(),
        }
    }

    fn load(path: &str) -> Self {
        let mut st = Self::new();
        if let Ok(raw) = fs::read_to_string(path) {
            if let Some(f) = json_num(&raw, "frozen") { st.frozen = f > 0.5; }
            else if raw.contains("\"frozen\":true") { st.frozen = true; }
            if let Some(sub) = json_str(&raw, "subspace") {
                if let Some(idx) = SUBSPACE_KEYS.iter().position(|&k| k == sub) {
                    st.subspace_idx = idx;
                }
            }
            if let Some(b) = json_str(&raw, "layer_band") {
                if let Some(idx) = BAND_KEYS.iter().position(|&k| k == b) {
                    st.band_idx = idx;
                }
            }
            if let Some(lr) = json_num(&raw, "lr_scale") {
                st.lr_scale = lr.clamp(0.25, 2.50);
            }
            if let Some(nk) = json_num(&raw, "neuron_top_k") {
                if nk <= 0.01 {
                    st.topk_idx = 0;
                } else {
                    let mut best = 1usize;
                    let mut best_d = 999.0f64;
                    for (idx, &v) in TOPK_VALS.iter().enumerate().skip(1) {
                        let d = (v - nk).abs();
                        if d < best_d { best_d = d; best = idx; }
                    }
                    st.topk_idx = best;
                }
            }
            if let Some(dir) = json_str(&raw, "directive") {
                st.directive = dir;
            }
            if let Some(seq) = json_num(&raw, "train_now_seq") {
                st.train_now_seq = seq.max(0.0) as u64;
            }
        }
        st
    }

    fn save(&self, steer_path: &str, events_path: &str, reason: &str) {
        let (lmin, lmax) = match BAND_KEYS[self.band_idx] {
            "core" => (6, 17),
            "pre" => (0, 5),
            "post" => (18, 23),
            "all" => (0, 23),
            _ => (-1, -1),
        };
        let payload = format!(
            "{{\"frozen\":{},\"subspace\":\"{}\",\"layer_band\":\"{}\",\"layer_min\":{},\"layer_max\":{},\"lr_scale\":{:.2},\"neuron_top_k\":{:.2},\"directive\":\"{}\",\"train_now_seq\":{}}}\n",
            if self.frozen { "true" } else { "false" },
            SUBSPACE_KEYS[self.subspace_idx],
            BAND_KEYS[self.band_idx],
            lmin,
            lmax,
            self.lr_scale,
            TOPK_VALS[self.topk_idx],
            json_escape(&self.directive),
            self.train_now_seq,
        );
        let tmp = format!("{}.tmp.{}", steer_path, std::process::id());
        if fs::write(&tmp, &payload).is_ok() {
            let _ = fs::rename(&tmp, steer_path);
        }
        let ev = format!(
            "{{\"ev\":\"user_steer\",\"reason\":\"{}\",\"frozen\":{},\"subspace\":\"{}\",\"band\":\"{}\",\"lr_scale\":{:.2},\"top_k\":\"{}\",\"directive\":\"{}\",\"train_seq\":{}}}\n",
            json_escape(reason),
            if self.frozen { 1 } else { 0 },
            SUBSPACE_LBLS[self.subspace_idx],
            BAND_LBLS[self.band_idx],
            self.lr_scale,
            TOPK_LBLS[self.topk_idx],
            json_escape(&self.directive),
            self.train_now_seq,
        );
        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(events_path) {
            let _ = f.write_all(ev.as_bytes());
        }
    }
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

fn json_str(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\":\"", key);
    let pos = s.find(&pat)? + pat.len();
    let bytes = s.as_bytes();
    let mut out = String::new();
    let mut i = pos;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            let n = bytes[i + 1];
            match n {
                b'n' | b't' => out.push(' '),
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

fn json_num(s: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{}\":", key);
    let mut pos = s.find(&pat)? + pat.len();
    let bytes = s.as_bytes();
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
        s[start..pos].parse::<f64>().ok()
    } else {
        None
    }
}

// ============================================================================
// 1. Control Monitor State
// ============================================================================
struct FeedItem {
    color: u8,
    text: String,
}

struct MonitorState {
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
    disk_syncs: i32,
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

impl MonitorState {
    fn new() -> Self {
        Self {
            elapsed_s: 0.0,
            offload: String::from("All-GPU 24/24 | 400K Unified KV"),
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
            disk_syncs: 0,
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
        if self.feed.len() > 48 {
            let d = self.feed.len() - 48;
            self.feed.drain(0..d);
        }
    }

    fn ingest(&mut self, line: &str) {
        let ev = match json_str(line, "ev") {
            Some(v) => v,
            None => return,
        };
        if let Some(t) = json_num(line, "t") { self.elapsed_s = t; }
        match ev.as_str() {
            "boot" => {
                if let Some(o) = json_str(line, "offload") { self.offload = o; }
                if let Some(m) = json_num(line, "mmap") { self.mmap_lines = m as i32; }
                if let Some(z) = json_num(line, "zo_steps") { self.zo_steps = z as i32; }
                self.turn_state = String::from("IDLE -- Waiting for first OMP prompt (no continuous RSI)");
                self.push_feed(3, format!("[{:5.0}s] Booted {} (mmap: {}, waiting for OMP prompt)",
                    self.elapsed_s, self.offload, if self.mmap_lines == 0 { "OFF" } else { "ON!" }));
            }
            "vault" => {
                if let Some(v) = json_num(line, "edit_tensors") { self.edit_tensors = v as i32; }
                if let Some(v) = json_num(line, "edit_mib") { self.edit_mib = v; }
                if let Some(v) = json_num(line, "frozen_experts") { self.frozen_experts = v as i32; }
                if let Some(h) = json_str(line, "expert_hash") { self.expert_hash = h; }
                self.audit_ok = true;
                self.push_feed(1, format!("[{:5.0}s] Vault: {} F32 ({:.1} MiB) | {} experts LOCKED ({})",
                    self.elapsed_s, self.edit_tensors, self.edit_mib, self.frozen_experts, self.expert_hash));
            }
            "regret_logged" => {
                let rho = json_num(line, "rho").unwrap_or(0.85);
                let rep = json_num(line, "repeat").unwrap_or(1.0) as i32;
                let tool = json_str(line, "tool").unwrap_or_else(|| String::from("tool"));
                let sig = json_str(line, "sig").unwrap_or_else(|| String::from("error"));
                self.mistakes_seen += 1;
                self.last_mistake = format!("rho={:.2} x{} ({}:{})", rho, rep, tool, sig);
                self.push_feed(2, format!("[{:5.0}s] REGRET LOGGED rho={:.2} (x{}) [{}: {}]",
                    self.elapsed_s, rho, rep, tool, sig));
            }
            "turn_start" => {
                let seq = json_num(line, "turn_seq").unwrap_or(0.0) as i32;
                let n_kv = json_num(line, "n_kv").unwrap_or(0.0) as i32;
                let n_gen = json_num(line, "n_gen").unwrap_or(0.0) as i32;
                let m = json_num(line, "mistake").unwrap_or(0.0) as i32;
                let mr = json_str(line, "mistake_reason").unwrap_or_default();
                self.turns_seen = seq.max(self.turns_seen + 1);
                if m > 0 {
                    self.last_mistake = if mr.is_empty() { String::from("mistake detected") } else { mr };
                }
                self.turn_state = format!("SLOT 1 RSI -- Turn #{} (Slot0 used: {}/200K tok)", seq, n_kv);
                self.push_feed(if m > 0 { 2 } else { 3 }, format!("[{:5.0}s] TURN #{} OMP->RSI (Slot0 {}/200K tok, {} gen){}",
                    self.elapsed_s, seq, n_kv, n_gen,
                    if m > 0 { format!(" [MISTAKE: {}]", self.last_mistake) } else { String::new() }));
            }
            "gate_base" => {
                if let Some(r) = json_num(line, "mean_regret") {
                    self.base_regret = r;
                    self.last_regret = r;
                }
            }
            "rollout" => {
                let s = json_num(line, "s").unwrap_or(0.0) as i32;
                let eval_idx = json_num(line, "eval_idx").unwrap_or((s + 1) as f64) as i32;
                let eval_tot = json_num(line, "eval_total").unwrap_or(3.0) as i32;
                let passes = json_num(line, "passes").unwrap_or(0.0) as i32;
                let tok = json_num(line, "tok").unwrap_or(0.0) as i32;
                let ts = json_num(line, "tok_s").unwrap_or(0.0);
                let lp = json_num(line, "lp").unwrap_or(0.0);
                let pred = json_str(line, "pred").unwrap_or_else(|| String::from("?"));
                if ts > 0.0 { self.last_tok_s = ts; }
                if passes > 0 {
                    self.turn_state = format!("EVAL {}/{} [L6..L17 x{}p] ({} tok @ {:.1} t/s)", eval_idx, eval_tot, passes, tok, ts);
                    self.push_feed(0, format!("[{:5.0}s] Eval {}/{} [{}p] -> {} ({} tok @ {:.1} t/s, lp={:.3})",
                        self.elapsed_s, eval_idx, eval_tot, passes, pred, tok, ts, lp));
                } else {
                    self.push_feed(0, format!("[{:5.0}s] Slot 1 Pass {} -> {} ({} tok @ {:.1} t/s)",
                        self.elapsed_s, s + 1, pred, tok, ts));
                }
            }
            "eval_triad_complete" => {
                let seq = json_num(line, "turn_seq").unwrap_or(0.0) as i32;
                let n = json_num(line, "evals_completed").unwrap_or(3.0) as i32;
                let wp = json_num(line, "winner_passes").unwrap_or(4.0) as i32;
                let lp_p = json_num(line, "loser_passes").unwrap_or(2.0) as i32;
                let t1 = json_num(line, "eval1_tok").unwrap_or(0.0) as i32;
                let t2 = json_num(line, "eval2_tok").unwrap_or(0.0) as i32;
                let t3 = json_num(line, "eval3_tok").unwrap_or(0.0) as i32;
                self.turn_state = format!("TRIAD {}/3 DONE (win={}p) -- Turn #{} live VRAM ZO", n, wp, seq);
                self.push_feed(1, format!("[{:5.0}s] TRIAD {}/3 COMPLETE T{} [2p:{}t | 3p:{}t | 4p:{}t] -> win={}p > {}p (editing weights)",
                    self.elapsed_s, n, seq, t1, t2, t3, wp, lp_p));
            }
            "judge" => {
                let v = json_num(line, "verdict").unwrap_or(0.0) as i32;
                let vo = json_num(line, "vs_omp").unwrap_or(0.0) as i32;
                let seq = json_num(line, "turn_seq").unwrap_or(0.0) as i32;
                let p_str = if v > 0 { "P1>P2" } else if v < 0 { "P2>P1" } else { "TIE" };
                let o_str = if vo > 0 { "RSI>OMP!" } else if vo < 0 { "OMP>RSI" } else { "TIE" };
                self.judge_summary = format!("T{}: {} | {}", seq, p_str, o_str);
                self.turn_state = format!("BARRIER HELD -- Turn #{} live ZO VRAM weight editing", seq);
                self.push_feed(if vo > 0 { 1 } else { 5 }, format!("[{:5.0}s] Judge T{}: {} | {}",
                    self.elapsed_s, seq, p_str, o_str));
            }
            "paper_trade" => {
                let tick = json_num(line, "tick").unwrap_or(0.0) as i32;
                let sym = json_str(line, "sym").unwrap_or_else(|| String::from("BTC"));
                let act = json_str(line, "action").unwrap_or_else(|| String::from("FLAT"));
                let best = json_str(line, "best").unwrap_or_else(|| String::from("FLAT"));
                let px = json_num(line, "price").unwrap_or(0.0);
                let pnl = json_num(line, "pnl_bps").unwrap_or(0.0);
                let eq = json_num(line, "equity").unwrap_or(10000.0);
                let rho = json_num(line, "rho_bps").unwrap_or(0.0);
                let col = if pnl > 0.0 { 1 } else if pnl < 0.0 { 2 } else { 3 };
                self.push_feed(col, format!(
                    "[{:5.0}s] TRADE #{} {} ${:.2} {} (opt:{}) | {:+.2}bps | Eq:${:.2} | rho:{:.2}bps",
                    self.elapsed_s, tick, sym, px, act, best, pnl, eq, rho
                ));
            }
            "jev_ctrl" => {
                let sub = json_str(line, "subspace").unwrap_or_else(|| String::from("core"));
                let rho = json_num(line, "rho").unwrap_or(0.5);
                let dp = json_num(line, "degen_p").unwrap_or(0.0);
                let ms = json_num(line, "ms").unwrap_or(0.0) as i32;
                self.push_feed(3, format!("[{:5.0}s] JEV-CPU: {} | rho={:.2} | degen={:.0}% ({}ms)",
                    self.elapsed_s, sub, rho, dp * 100.0, ms));
            }
            "canary_rollback" => {
                let sig = json_str(line, "sig").unwrap_or_else(|| String::from("degen"));
                let gnum = json_num(line, "gen").unwrap_or(0.0) as i32;
                self.push_feed(2, format!("[{:5.0}s] ROLLBACK -> gen={} ({})",
                    self.elapsed_s, gnum, sig));
            }
            "user_steer" => {
                let rsn = json_str(line, "reason").unwrap_or_else(|| String::from("steer"));
                let sub = json_str(line, "subspace").unwrap_or_else(|| String::from("AUTO"));
                let bnd = json_str(line, "band").unwrap_or_else(|| String::from("AUTO"));
                let lr = json_num(line, "lr_scale").unwrap_or(1.0);
                let frz = json_num(line, "frozen").unwrap_or(0.0) as i32;
                let dir = json_str(line, "directive").unwrap_or_default();
                let d_txt = if dir.is_empty() { String::new() } else { format!(" | \"{}\"", dir) };
                self.push_feed(3, format!("[{:5.0}s] STEER[{}] {} sub={} band={} lr={:.2}x{}",
                    self.elapsed_s, rsn, if frz > 0 { "FROZEN" } else { "ARMED" }, sub, bnd, lr, d_txt));
            }
            "steer_frozen" => {
                self.push_feed(2, format!("[{:5.0}s] WEIGHTS FROZEN (manual [x] lock skipped weight edit)", self.elapsed_s));
            }
            "mastery_confirmed" => {
                let sig = json_str(line, "sig").unwrap_or_else(|| String::from("lesson"));
                let tool = json_str(line, "tool").unwrap_or_else(|| String::from("tool"));
                let gnum = json_num(line, "gen").unwrap_or(0.0) as i32;
                let mc = json_num(line, "mastery").unwrap_or(1.0) as i32;
                self.push_feed(1, format!("[{:5.0}s] FIRST-TRY MASTERY x{} [gen={}] via {} ({})",
                    self.elapsed_s, mc, gnum, tool, sig));
            }
            "zo_step" => {
                let st = json_num(line, "step").unwrap_or(0.0) as i32;
                let sts = json_num(line, "steps").unwrap_or(3.0) as i32;
                let la = json_num(line, "l_after").unwrap_or(0.0);
                let mr = json_num(line, "mean_rel").unwrap_or(0.0);
                let mx = json_num(line, "max_rel").unwrap_or(0.0);
                let algo = json_str(line, "algo").unwrap_or_else(|| String::from("ZO"));
                self.zo_step = st;
                self.zo_steps = sts;
                self.last_mean_rel = mr;
                self.last_max_rel = mx;
                self.loss_hist.push(la);
                if self.loss_hist.len() > 24 {
                    let d = self.loss_hist.len() - 24;
                    self.loss_hist.drain(0..d);
                }
                self.push_feed(5, format!("[{:5.0}s] {} {}/{} | loss={:.4} | mean={:.3}% max={:.3}%",
                    self.elapsed_s, algo, st, sts, la, mr * 100.0, mx * 100.0));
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
                    self.push_feed(1, format!("[{:5.0}s] COMMITTED LIVE IN VRAM! regret {:.4}->{:.4} (-{:.4})",
                        self.elapsed_s, br, cr, ld));
                } else {
                    self.reverts += 1;
                    self.push_feed(2, format!("[{:5.0}s] Reverted trial safely (regret {:.4}->{:.4})",
                        self.elapsed_s, br, cr));
                }
            }
            "hotload" => {
                let app = json_num(line, "applied").unwrap_or(0.0) as i32;
                let mx = json_num(line, "max_rel").unwrap_or(0.0);
                self.push_feed(1, format!("[{:5.0}s] LIVE VRAM ACTIVE: {} F32 tensors (max {:.2}%)",
                    self.elapsed_s, app, mx * 100.0));
            }
            "disk_mirror" => {
                let ok = json_num(line, "ok").unwrap_or(0.0) > 0.5;
                let g = json_num(line, "gen").unwrap_or(0.0) as i32;
                if ok { self.disk_syncs += 1; }
                self.push_feed(if ok { 1 } else { 4 }, format!("[{:5.0}s] NVMe DISK MIRROR gen {}: {}",
                    self.elapsed_s, g, if ok { "SYNCED (fsync)" } else { "FAILED" }));
            }
            "turn_release" => {
                let seq = json_num(line, "turn_seq").unwrap_or(0.0) as i32;
                self.turn_state = format!("IDLE -- Released OMP Slot 0 after Turn #{} (Slot 1 KV cleared)", seq);
                self.push_feed(3, format!("[{:5.0}s] TURN #{} RSI->OMP released Slot 0 (1M Unified KV intact)",
                    self.elapsed_s, seq));
            }
            "done" => {
                self.done = true;
                self.turn_state = String::from("STOPPED -- Daemon exited cleanly");
            }
            _ => {}
        }
    }
}

// ============================================================================
// 2. Meta-Reasoning Stream State
// ============================================================================
struct ThoughtState {
    header: String,
    prompt: String,
    verdict: String,
    raw_body: String,
    streaming: bool,
}

impl ThoughtState {
    fn new() -> Self {
        Self {
            header: String::from("STANDING BY FOR NEXT OMP TURN [Slot 1 GPU, 200K / 400K Unified KV]"),
            prompt: String::from("Waiting for Slot 0 OMP reasoning turn..."),
            verdict: String::from("IDLE"),
            raw_body: String::new(),
            streaming: false,
        }
    }

    fn push_raw(&mut self, chunk: &str) {
        self.raw_body.push_str(chunk);
        if self.raw_body.len() > MAX_THOUGHT_BUF {
            let mut cut = self.raw_body.len() - MAX_THOUGHT_BUF;
            while cut < self.raw_body.len() && !self.raw_body.is_char_boundary(cut) {
                cut += 1;
            }
            self.raw_body.drain(..cut);
        }
    }

    fn ingest_chunk(&mut self, chunk: &str) {
        for raw_line in chunk.split('\n') {
            let line = raw_line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("@@START|").or_else(|| line.strip_prefix("@@ITEM@@ ")) {
                self.header = rest.trim().to_string();
                self.prompt.clear();
                self.raw_body.clear();
                self.verdict = String::from("STREAMING LIVE ON SLOT 1 GPU...");
                self.streaming = true;
            } else if let Some(rest) = line.strip_prefix("@@PROB|").or_else(|| line.strip_prefix("@@PROMPT@@ ")) {
                self.prompt = rest.trim().to_string();
            } else if let Some(rest) = line.strip_prefix("@@VERDICT|").or_else(|| line.strip_prefix("@@VERDICT@@ ")) {
                self.verdict = rest.trim().to_string();
                self.streaming = false;
            } else if let Some(rest) = line.strip_prefix("@@TOK|") {
                let mut dec = String::with_capacity(rest.len());
                let mut chars = rest.chars();
                while let Some(c) = chars.next() {
                    if c == '\\' {
                        match chars.next() {
                            Some('n') => dec.push('\n'),
                            Some('\\') => dec.push('\\'),
                            Some(other) => { dec.push('\\'); dec.push(other); }
                            None => dec.push('\\'),
                        }
                    } else {
                        dec.push(c);
                    }
                }
                self.push_raw(&dec);
            }
        }
    }

    fn split_think_and_final(&self) -> (String, String) {
        let clean = |s: &str| {
            s.replace("<|message_model|>", "")
                .replace("<|end_message|>", "")
                .replace("<|content_thinking|>", "")
                .replace("<|content_text|>", "")
                .replace("<|end_turn|>", "")
                .trim()
                .to_string()
        };
        if let Some(pos) = self.raw_body.rfind("<|content_text|>") {
            (clean(&self.raw_body[..pos]), clean(&self.raw_body[pos + "<|content_text|>".len()..]))
        } else {
            (clean(&self.raw_body), String::new())
        }
    }
}

// ============================================================================
// 3. Live VRAM Weight-Diff State
// ============================================================================
#[derive(Clone)]
struct TensorInfo {
    name: String,
    layer: i32,
    group: String,
    ne: usize,
    cum_rel: f64,
    cum_max: f64,
    trial_rel: f64,
    trial_max: f64,
    commits: i32,
}

struct WeightsSnap {
    source: String,
    phase: String,
    scope: String,
    committed_gens: i32,
    rollback_count: i32,
    editable_tensors: usize,
    changed_tensors: usize,
    total_params: usize,
    modified_weights: usize,
    active_neurons: usize,
    total_neurons: usize,
    editable_mib: f64,
    frozen_experts: usize,
    expert_hash: String,
    mean_cum_rel: f64,
    max_cum_rel: f64,
    mean_trial_rel: f64,
    max_trial_rel: f64,
    tensors: Vec<TensorInfo>,
}

impl WeightsSnap {
    fn empty() -> Self {
        Self {
            source: String::from("wait"),
            phase: String::from("WAITING FOR :8200 /rsi weights"),
            scope: String::from("all"),
            committed_gens: 0,
            rollback_count: 0,
            editable_tensors: 0,
            changed_tensors: 0,
            total_params: 0,
            modified_weights: 0,
            active_neurons: 0,
            total_neurons: 0,
            editable_mib: 0.0,
            frozen_experts: 48,
            expert_hash: String::from("pending"),
            mean_cum_rel: 0.0,
            max_cum_rel: 0.0,
            mean_trial_rel: 0.0,
            max_trial_rel: 0.0,
            tensors: Vec::new(),
        }
    }

    fn parse(raw: &str, src: &str) -> Option<Self> {
        if !raw.contains("\"ok\":true") && !raw.contains("\"ok\": true") {
            return None;
        }
        let mut snap = Self::empty();
        snap.source = src.to_string();
        snap.phase = json_str(raw, "phase").unwrap_or_else(|| String::from("LIVE VRAM (:8200)"));
        snap.scope = json_str(raw, "scope").unwrap_or_else(|| String::from("all"));
        snap.committed_gens = json_num(raw, "committed_gens").unwrap_or(0.0) as i32;
        snap.rollback_count = json_num(raw, "rollback_count").unwrap_or(0.0) as i32;
        snap.editable_tensors = json_num(raw, "editable_tensors").unwrap_or(0.0) as usize;
        snap.changed_tensors = json_num(raw, "changed_tensors").unwrap_or(0.0) as usize;
        snap.total_params = json_num(raw, "total_params").unwrap_or(0.0) as usize;
        snap.modified_weights = json_num(raw, "modified_weights").unwrap_or(0.0) as usize;
        snap.active_neurons = json_num(raw, "active_neurons").unwrap_or(0.0) as usize;
        snap.total_neurons = json_num(raw, "total_neurons").unwrap_or(0.0) as usize;
        snap.editable_mib = json_num(raw, "editable_mib").unwrap_or(0.0);
        snap.frozen_experts = json_num(raw, "frozen_experts").unwrap_or(48.0) as usize;
        snap.expert_hash = json_str(raw, "expert_hash").unwrap_or_else(|| String::from("?"));
        snap.mean_cum_rel = json_num(raw, "mean_cum_rel").unwrap_or(0.0);
        snap.max_cum_rel = json_num(raw, "max_cum_rel").unwrap_or(0.0);
        snap.mean_trial_rel = json_num(raw, "mean_trial_rel").unwrap_or(0.0);
        snap.max_trial_rel = json_num(raw, "max_trial_rel").unwrap_or(0.0);

        if let Some(arr_pos) = raw.find("\"tensors\":[") {
            let slice = &raw[arr_pos + "\"tensors\":[".len()..];
            let bytes = slice.as_bytes();
            let mut pos = 0usize;
            while pos < bytes.len() {
                if bytes[pos] == b']' { break; }
                if bytes[pos] == b'{' {
                    let start = pos;
                    while pos < bytes.len() && bytes[pos] != b'}' { pos += 1; }
                    if pos < bytes.len() {
                        let obj = &slice[start..=pos];
                        let t = TensorInfo {
                            name: json_str(obj, "n").unwrap_or_default(),
                            layer: json_num(obj, "l").unwrap_or(-1.0) as i32,
                            group: json_str(obj, "g").unwrap_or_else(|| String::from("other")),
                            ne: json_num(obj, "ne").unwrap_or(0.0) as usize,
                            cum_rel: json_num(obj, "cr").unwrap_or(0.0),
                            cum_max: json_num(obj, "cm").unwrap_or(0.0),
                            trial_rel: json_num(obj, "tr").unwrap_or(0.0),
                            trial_max: json_num(obj, "tm").unwrap_or(0.0),
                            commits: json_num(obj, "cg").unwrap_or(0.0) as i32,
                        };
                        if !t.name.is_empty() { snap.tensors.push(t); }
                    }
                }
                pos += 1;
            }
        }
        Some(snap)
    }
}

fn load_weights(json_path: &str, port: u16) -> WeightsSnap {
    let file_phase = fs::read_to_string(json_path).ok().and_then(|s| json_str(&s, "phase"));
    if let Some(raw) = fetch_weights_http(port) {
        if let Some(mut snap) = WeightsSnap::parse(&raw, "LIVE :8200") {
            if let Some(ph) = file_phase { snap.phase = ph; }
            return snap;
        }
    }
    if let Ok(raw) = fs::read_to_string(json_path) {
        if let Some(snap) = WeightsSnap::parse(&raw, "FILE SNAP") {
            return snap;
        }
    }
    WeightsSnap::empty()
}

// ============================================================================
// 4. Layout & Rendering Helpers
// ============================================================================
#[derive(Clone, Copy, PartialEq)]
enum ViewTab {
    AllInOne,
    Monitor,
    Reasoning,
    Weights,
}

impl ViewTab {
    fn next(self) -> Self {
        match self {
            Self::AllInOne => Self::Monitor,
            Self::Monitor => Self::Reasoning,
            Self::Reasoning => Self::Weights,
            Self::Weights => Self::AllInOne,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum FilterMode { All, Changed, Loop, Router, Res, Conv }
impl FilterMode {
    fn next(self) -> Self {
        match self {
            Self::All => Self::Changed,
            Self::Changed => Self::Loop,
            Self::Loop => Self::Router,
            Self::Router => Self::Res,
            Self::Res => Self::Conv,
            Self::Conv => Self::All,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::All => "ALL", Self::Changed => "CHG", Self::Loop => "LOOP",
            Self::Router => "RTR", Self::Res => "RES", Self::Conv => "CONV",
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum SortMode { CumDelta, TrialDelta, Layer, Name }
impl SortMode {
    fn next(self) -> Self {
        match self {
            Self::CumDelta => Self::TrialDelta,
            Self::TrialDelta => Self::Layer,
            Self::Layer => Self::Name,
            Self::Name => Self::CumDelta,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::CumDelta => "CUM", Self::TrialDelta => "TRI",
            Self::Layer => "LYR", Self::Name => "NAM",
        }
    }
}

fn truncate_pad(s: &str, width: usize) -> String {
    let mut out = String::with_capacity(width);
    let mut count = 0usize;
    for ch in s.chars() {
        if count >= width { break; }
        out.push(if ch == '\n' || ch == '\r' || ch == '\t' { ' ' } else { ch });
        count += 1;
    }
    while count < width {
        out.push(' ');
        count += 1;
    }
    out
}

fn wrap_lines(text: &str, width: usize) -> Vec<String> {
    let w = width.max(1);
    let mut lines = Vec::new();
    for raw_line in text.split('\n') {
        let clean: String = raw_line.chars().map(|c| if c == '\t' || c == '\r' { ' ' } else { c }).collect();
        if clean.is_empty() {
            lines.push(String::new());
            continue;
        }
        let chars: Vec<char> = clean.chars().collect();
        let mut idx = 0usize;
        while idx < chars.len() {
            let end = (idx + w).min(chars.len());
            if end == chars.len() {
                lines.push(chars[idx..end].iter().collect());
                break;
            }
            let mut brk = end;
            let search_start = idx + (w / 2);
            while brk > search_start && chars[brk - 1] != ' ' { brk -= 1; }
            if brk == search_start { brk = end; }
            lines.push(chars[idx..brk].iter().collect::<String>().trim_end().to_string());
            idx = brk;
            while idx < chars.len() && chars[idx] == ' ' { idx += 1; }
        }
    }
    lines
}

fn sparkline(vals: &[f64]) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    if vals.is_empty() { return String::from("--------"); }
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    for &v in vals { if v < mn { mn = v; } if v > mx { mx = v; } }
    let span = (mx - mn).max(1e-9);
    let mut out = String::with_capacity(vals.len() * 3);
    for &v in vals {
        let idx = (((v - mn) / span) * 7.0).round().clamp(0.0, 7.0) as usize;
        out.push(BARS[idx]);
    }
    out
}

fn heatbar(rel: f64, width: usize) -> String {
    let frac = (rel / 0.05).clamp(0.0, 1.0);
    let filled = (frac * width as f64).round() as usize;
    let mut out = String::with_capacity(width * 3);
    for i in 0..width {
        if i < filled { out.push('█'); }
        else if rel > 1e-7 && i == 0 { out.push('▒'); }
        else { out.push('·'); }
    }
    out
}

fn fmt_params(ne: usize) -> String {
    if ne >= 1_000_000 { format!("{:.2}M", ne as f64 / 1_000_000.0) }
    else if ne >= 1_000 { format!("{:.1}K", ne as f64 / 1_000.0) }
    else { format!("{}", ne) }
}

fn push_rule(buf: &mut String, left: &str, fill: &str, right: &str, inner_w: usize) {
    buf.push_str("\x1b[0;36m");
    buf.push_str(left);
    for _ in 0..inner_w { buf.push_str(fill); }
    buf.push_str(right);
    buf.push_str("\x1b[0m\x1b[K\r\n");
}

fn push_rule_final(buf: &mut String, left: &str, fill: &str, right: &str, inner_w: usize, oneshot: bool) {
    buf.push_str("\x1b[0;36m");
    buf.push_str(left);
    for _ in 0..inner_w { buf.push_str(fill); }
    buf.push_str(right);
    buf.push_str("\x1b[0m\x1b[K");
    if oneshot { buf.push_str("\r\n"); }
}

fn push_split_rule(buf: &mut String, left: &str, fill: &str, mid: &str, right: &str, lw: usize, rw: usize) {
    buf.push_str("\x1b[0;36m");
    buf.push_str(left);
    for _ in 0..lw { buf.push_str(fill); }
    buf.push_str(mid);
    for _ in 0..rw { buf.push_str(fill); }
    buf.push_str(right);
    buf.push_str("\x1b[0m\x1b[K\r\n");
}

fn push_row(buf: &mut String, color: &str, text: &str, inner_w: usize) {
    let cw = inner_w.saturating_sub(2);
    buf.push_str("\x1b[0;36m║\x1b[0m ");
    buf.push_str(color);
    buf.push_str(&truncate_pad(text, cw));
    buf.push_str("\x1b[0m \x1b[0;36m║\x1b[0m\x1b[K\r\n");
}

fn push_split_row(buf: &mut String, lc: &str, lt: &str, rc: &str, rt: &str, lw: usize, rw: usize) {
    let lcw = lw.saturating_sub(2);
    let rcw = rw.saturating_sub(2);
    buf.push_str("\x1b[0;36m║\x1b[0m ");
    buf.push_str(lc);
    buf.push_str(&truncate_pad(lt, lcw));
    buf.push_str("\x1b[0m \x1b[0;36m│\x1b[0m ");
    buf.push_str(rc);
    buf.push_str(&truncate_pad(rt, rcw));
    buf.push_str("\x1b[0m \x1b[0;36m║\x1b[0m\x1b[K\r\n");
}

fn feed_color(c: u8) -> &'static str {
    match c {
        1 => "\x1b[0;32m",
        2 => "\x1b[0;33m",
        3 => "\x1b[0;36m",
        4 => "\x1b[1;31m",
        5 => "\x1b[0;35m",
        _ => "\x1b[0;37m",
    }
}

fn layer_and_group_stats(snap: &WeightsSnap) -> ([usize; 24], [usize; 24], [f64; 24], [(usize, usize, f64); 4]) {
    let mut l_tot = [0usize; 24];
    let mut l_chg = [0usize; 24];
    let mut l_max = [0.0f64; 24];
    let mut g_stats = [(0usize, 0usize, 0.0f64); 4];
    for t in &snap.tensors {
        let eff = t.cum_rel.max(t.trial_rel);
        let moved = eff > 1e-7;
        if t.layer >= 0 && t.layer < 24 {
            let l = t.layer as usize;
            l_tot[l] += 1;
            if moved { l_chg[l] += 1; }
            if eff > l_max[l] { l_max[l] = eff; }
        }
        let gi = match t.group.as_str() {
            "loop" => Some(0), "router" => Some(1), "res" => Some(2), "conv" => Some(3), _ => None,
        };
        if let Some(i) = gi {
            g_stats[i].0 += 1;
            if moved { g_stats[i].1 += 1; }
            if eff > g_stats[i].2 { g_stats[i].2 = eff; }
        }
    }
    (l_tot, l_chg, l_max, g_stats)
}

fn filtered_sorted<'a>(snap: &'a WeightsSnap, filter: FilterMode, sort: SortMode) -> Vec<&'a TensorInfo> {
    let mut list: Vec<&TensorInfo> = snap.tensors.iter().filter(|t| match filter {
        FilterMode::All => true,
        FilterMode::Changed => t.cum_rel > 1e-7 || t.trial_rel > 1e-7,
        FilterMode::Loop => t.group == "loop",
        FilterMode::Router => t.group == "router",
        FilterMode::Res => t.group == "res",
        FilterMode::Conv => t.group == "conv",
    }).collect();
    list.sort_by(|a, b| match sort {
        SortMode::CumDelta => b.cum_rel.partial_cmp(&a.cum_rel).unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.trial_rel.partial_cmp(&a.trial_rel).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.layer.cmp(&b.layer)),
        SortMode::TrialDelta => b.trial_rel.partial_cmp(&a.trial_rel).unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.cum_rel.partial_cmp(&a.cum_rel).unwrap_or(std::cmp::Ordering::Equal)),
        SortMode::Layer => a.layer.cmp(&b.layer).then_with(|| a.name.cmp(&b.name)),
        SortMode::Name => a.name.cmp(&b.name),
    });
    list
}

fn render_all(
    mon: &MonitorState,
    th: &ThoughtState,
    ws: &WeightsSnap,
    steer: &SteerState,
    tab: ViewTab,
    filter: FilterMode,
    sort: SortMode,
    paused: bool,
    scroll: usize,
    tick: usize,
    srv_up: bool,
    jev_up: bool,
    gpu: (f64, f64, i32, i32, i32),
    ram: (f64, f64),
    cols: usize,
    rows: usize,
    oneshot: bool,
) {
    const SPIN: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
    let mut buf = String::with_capacity(28672);
    if !oneshot { buf.push_str("\x1b[H"); }

    // Ultra-small / tiny pane fallback (e.g. during rapid window resize or split down to <26 cols or <11 rows):
    // NEVER panic, NEVER lie about pane size, NEVER wrap or scroll off-screen!
    if cols < 26 || rows < 11 {
        let w = cols.max(1);
        let sp = if th.streaming { SPIN[tick % SPIN.len()] } else { '●' };
        let mini_lines = [
            ("\x1b[1;37m", format!("{} RSI :8200 [{}] {}x{}", sp, if srv_up { "UP" } else { "DN" }, cols, rows)),
            ("\x1b[0;32m", format!("G:{} T:{} M:{} 48MoE:0%", ws.committed_gens, mon.turns_seen, mon.mistakes_seen)),
            ("\x1b[1;33m", format!("ST: {}", mon.turn_state)),
            ("\x1b[0;36m", format!("GPU {:.1}/{:.1}G {}% {}W", gpu.0 / 1024.0, gpu.1 / 1024.0, gpu.2, gpu.3)),
            ("\x1b[1;35m", format!("dW max {:.2}% | JEV:{}", ws.max_cum_rel.max(ws.max_trial_rel) * 100.0, if jev_up { "CPU" } else { "OFF" })),
            ("\x1b[0;37m", format!("TH: {}", th.header)),
            ("\x1b[0;90m", String::from("Widen pane for full deck")),
        ];
        let show = rows.max(1).min(mini_lines.len());
        for i in 0..show {
            let (col, ref txt) = mini_lines[i];
            buf.push_str(col);
            buf.push_str(&truncate_pad(txt, w));
            buf.push_str("\x1b[0m\x1b[K");
            if i + 1 < show || oneshot {
                buf.push_str("\r\n");
            }
        }
        if !oneshot { buf.push_str("\x1b[J"); }
        let mut out = io::stdout();
        let _ = out.write_all(buf.as_bytes());
        let _ = out.flush();
        return;
    }

    let total_w = cols;
    let inner_w = total_w - 2;
    let wide_aspect = total_w >= 116 && rows >= 18 && (total_w * 10) >= (rows * 20);
    let layout_tag = if wide_aspect { "WIDE" } else if rows < 20 { "MINI" } else { "TALL" };

    // === UNIFIED TOP COMMAND BAR (ALWAYS VISIBLE, DYNAMIC TO WINDOW SIZE & ASPECT RATIO) ===
    push_rule(&mut buf, "╔", "═", "╗", inner_w);
    let sp = if th.streaming { SPIN[tick % SPIN.len()] } else { '●' };
    let t0 = if tab == ViewTab::AllInOne { "[*0:ALL*]" } else { "[0:ALL]" };
    let t1 = if tab == ViewTab::Monitor { "[*1:MON*]" } else { "[1:MON]" };
    let t2 = if tab == ViewTab::Reasoning { "[*2:RSI*]" } else { "[2:RSI]" };
    let t3 = if tab == ViewTab::Weights { "[*3:WGT*]" } else { "[3:WGT]" };
    let mode_lbl = if mon.done { "STOP" } else if paused { "PAUSE" } else { "LIVE" };
    let title = format!(
        "{} INKLING 3-LOOP RSI DECK (RUST) {} {} {} {} [{}:{}x{}] [{}] {:3.0}m{:02.0}s",
        sp, t0, t1, t2, t3, layout_tag, total_w, rows, mode_lbl, (mon.elapsed_s / 60.0).floor(), mon.elapsed_s % 60.0
    );
    push_row(&mut buf, "\x1b[1;37m", &title, inner_w);

    let compact_hdr = rows < 22;
    let hash_valid = mon.audit_ok || (!ws.expert_hash.is_empty() && ws.expert_hash != "pending" && ws.expert_hash != "?");
    let hw = format!(
        ":8200 [{}] 2x160K 4p-Loop KV | JEV:{} | 3090Ti {:4.1}/{:4.1}G {:3}% {:3}W {:2}C | RAM {:4.1}/{:4.1}G | mmap:{} | NVMe:{} | {}MoE:{}",
        if srv_up { "UP" } else { "DN" }, if jev_up { "CPU" } else { "OFF" },
        gpu.0 / 1024.0, gpu.1 / 1024.0, gpu.2, gpu.3, gpu.4,
        ram.0, ram.1, if mon.mmap_lines == 0 { "OFF" } else { "ON!" }, mon.disk_syncs,
        ws.frozen_experts, if hash_valid { "0%" } else { "?" }
    );
    push_row(&mut buf, if srv_up { "\x1b[0;32m" } else { "\x1b[1;31m" }, &hw, inner_w);

    if !compact_hdr {
        let npct = if ws.total_neurons > 0 { (ws.active_neurons as f64 / ws.total_neurons as f64) * 100.0 } else { 0.0 };
        let wpct = if ws.total_params > 0 { (ws.modified_weights as f64 / ws.total_params as f64) * 100.0 } else { 0.0 };
        let summary = format!(
            "STATE: {} | Turns:{} Mist:{} Gens:{} RB:{} | N:{:.0}% W:{:.1}% | Regret {:.4}->{:.4} | {} | Max {:.2}%",
            mon.turn_state, mon.turns_seen, mon.mistakes_seen, ws.committed_gens, ws.rollback_count,
            npct, wpct, mon.base_regret, mon.last_regret, sparkline(&mon.loss_hist),
            ws.max_cum_rel.max(ws.max_trial_rel) * 100.0
        );
        push_row(&mut buf, "\x1b[1;33m", &summary, inner_w);
    }

    // Exact line accounting so total emitted lines == rows (zero vertical overflow, zero scrolling off top!):
    //   Top border (1) + Title (1) + HW (1) + optional Summary (0|1) + Body Top Rule (1) + Body Bottom Rule (1) + Steer Bar (1) + Keys (1) + Bottom Border (1)
    let hdr_overhead = if compact_hdr { 8 } else { 9 };
    let body_rows = rows.saturating_sub(hdr_overhead).max(3);
    let (l_tot, l_chg, l_max, g_stats) = layer_and_group_stats(ws);
    let wlist = filtered_sorted(ws, filter, sort);

    // Helper: render 24-layer heatmap lines dynamically sized to target pane width
    let build_heatmap = |pw: usize| -> Vec<(&'static str, String)> {
        let per_row: usize = if pw >= 104 { 6 } else if pw >= 68 { 4 } else if pw >= 48 { 3 } else { 2 };
        let bar_w: usize = if pw >= 114 { 4 } else if pw >= 74 { 3 } else { 2 };
        let n_rows = (24 + per_row - 1) / per_row;
        let mut out = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            let first_l = r * per_row;
            let last_l = (first_l + per_row - 1).min(23);
            let tag = if last_l <= 5 { "PRE :" }
                else if first_l >= 18 { "POST:" }
                else if first_l >= 6 && last_l <= 17 { "LOOP:" }
                else if first_l < 6 { "P/LP:" }
                else { "L/PS:" };
            let mut line = String::from(tag);
            for k in 0..per_row {
                let l = first_l + k;
                if l >= 24 { break; }
                line.push_str(&format!(" L{:02}[{:2}/{:2} {}]", l, l_chg[l], l_tot[l], heatbar(l_max[l], bar_w)));
            }
            let col = if last_l >= 6 && first_l <= 17 { "\x1b[1;35m" } else { "\x1b[0;36m" };
            out.push((col, line));
        }
        out
    };

    match tab {
        ViewTab::AllInOne if wide_aspect => {
            // WIDE / LANDSCAPE ASPECT RATIO: 2-Column Side-by-Side Split
            let lw = (inner_w - 1) / 2;
            let rw = inner_w - 1 - lw;
            let lcw = lw.saturating_sub(2);
            let rcw = rw.saturating_sub(2);

            push_split_rule(&mut buf, "╠", "═", "╤", "╣", lw, rw);

            let mut left_lines: Vec<(&str, String)> = Vec::with_capacity(body_rows);
            let feed_h = (body_rows / 3).clamp(4, 12);
            left_lines.push(("\x1b[1;36m", format!(
                "TELEMETRY FEED | GPU {:.1} t/s | Judge: {}", mon.last_tok_s, mon.judge_summary
            )));
            let f_start = mon.feed.len().saturating_sub(feed_h - 1);
            for i in 0..(feed_h - 1) {
                if let Some(it) = mon.feed.get(f_start + i) {
                    left_lines.push((feed_color(it.color), it.text.clone()));
                } else {
                    left_lines.push(("\x1b[0;90m", String::new()));
                }
            }
            left_lines.push(("\x1b[0;36m", "─".repeat(lcw)));
            left_lines.push(("\x1b[1;35m", format!(
                "META-REASONING (Slot 1 GPU, 4096t, {} B) | {}", th.raw_body.len(), th.header
            )));
            let (think, fin) = th.split_think_and_final();
            let th_wrapped = wrap_lines(&think, lcw);
            let fin_wrapped = wrap_lines(&fin, lcw);
            let rem = body_rows.saturating_sub(left_lines.len());
            let fin_h = if rem >= 7 { 3 } else { 1 };
            let th_h = rem.saturating_sub(fin_h + 2).max(1);
            let th_start = th_wrapped.len().saturating_sub(th_h);
            for i in 0..th_h {
                if let Some(l) = th_wrapped.get(th_start + i) { left_lines.push(("\x1b[0;37m", l.clone())); }
                else { left_lines.push(("\x1b[0;90m", String::new())); }
            }
            left_lines.push(("\x1b[1;32m", format!("SYNTHESIS | VERDICT: {}", th.verdict)));
            let fin_start = fin_wrapped.len().saturating_sub(fin_h);
            for i in 0..fin_h {
                if let Some(l) = fin_wrapped.get(fin_start + i) { left_lines.push(("\x1b[0;32m", l.clone())); }
                else { left_lines.push(("\x1b[0;90m", String::new())); }
            }

            let mut right_lines: Vec<(&str, String)> = Vec::with_capacity(body_rows);
            right_lines.push(("\x1b[1;32m", format!(
                "VRAM WEIGHT MAP [{}] {} | Scope:{} ({:.1} MiB)", ws.source, ws.phase, ws.scope, ws.editable_mib
            )));
            for hline in build_heatmap(rcw) {
                right_lines.push(hline);
            }
            right_lines.push(("\x1b[0;33m", format!(
                "GRP: Lp {}/{} ({:.2}%) Rt {}/{} ({:.2}%) Rs {}/{} Cv {}/{} MoE 0/48",
                g_stats[0].1, g_stats[0].0, g_stats[0].2 * 100.0,
                g_stats[1].1, g_stats[1].0, g_stats[1].2 * 100.0,
                g_stats[2].1, g_stats[2].0, g_stats[3].1, g_stats[3].0
            )));
            right_lines.push(("\x1b[0;36m", "─".repeat(rcw)));
            let nm_w = rcw.saturating_sub(36).clamp(12, 42);
            right_lines.push(("\x1b[1;37m", format!(
                "ST  LYR GRP  {} CUM%   TRI%   BAR [{}|{}]",
                truncate_pad("TENSOR NAME", nm_w), filter.label(), sort.label()
            )));
            let t_rem = body_rows.saturating_sub(right_lines.len());
            let max_sc = wlist.len().saturating_sub(t_rem);
            let sc = scroll.min(max_sc);
            for i in 0..t_rem {
                if let Some(t) = wlist.get(sc + i) {
                    let (st_l, col) = if t.trial_rel > 1e-7 { ("TRI", "\x1b[1;35m") }
                        else if t.cum_rel > 1e-7 { ("CMT", "\x1b[1;32m") }
                        else { ("BAS", "\x1b[0;90m") };
                    let lyr = if t.layer >= 0 { format!("L{:02}", t.layer) } else { String::from("GLB") };
                    let nm = truncate_pad(&t.name, nm_w);
                    let bar = heatbar(t.cum_rel.max(t.trial_rel), 5);
                    right_lines.push((col, format!(
                        "{} {} {:<4} {} {:5.2}% {:5.2}% {}",
                        st_l, lyr, truncate_pad(&t.group, 4), nm,
                        t.cum_rel * 100.0, t.trial_rel * 100.0, bar
                    )));
                } else {
                    right_lines.push(("\x1b[0;90m", String::new()));
                }
            }

            for r in 0..body_rows {
                let (lc, lt) = left_lines.get(r).map(|x| (x.0, x.1.as_str())).unwrap_or(("\x1b[0;90m", ""));
                let (rc, rt) = right_lines.get(r).map(|x| (x.0, x.1.as_str())).unwrap_or(("\x1b[0;90m", ""));
                push_split_row(&mut buf, lc, lt, rc, rt, lw, rw);
            }
            push_split_rule(&mut buf, "╠", "═", "╧", "╣", lw, rw);
        }
        ViewTab::AllInOne => {
            // PORTRAIT / TALL / NARROW / COMPACT ASPECT RATIO:
            // Strictly bounded to EXACTLY `body_rows` lines with ZERO panicking clamps at ANY width/height!
            let cw = inner_w.saturating_sub(2);
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
            let mut used = 0usize;

            if body_rows < 13 {
                // Ultra-compact stacked mode for short panes (rows = 11..19)
                let feed_n = (body_rows / 2).max(1).min(body_rows.saturating_sub(2).max(1));
                push_row(&mut buf, "\x1b[1;36m", &format!(
                    "1) {} | G:{} T:{} M:{} | {:.1}t/s",
                    mon.turn_state, ws.committed_gens, mon.turns_seen, mon.mistakes_seen, mon.last_tok_s
                ), inner_w);
                used += 1;
                let f_lines = feed_n.saturating_sub(1);
                let f_start = mon.feed.len().saturating_sub(f_lines);
                for i in 0..f_lines {
                    if used >= body_rows { break; }
                    if let Some(it) = mon.feed.get(f_start + i) { push_row(&mut buf, feed_color(it.color), &it.text, inner_w); }
                    else { push_row(&mut buf, "\x1b[0;90m", "", inner_w); }
                    used += 1;
                }
                if used < body_rows {
                    push_row(&mut buf, "\x1b[1;35m", &format!("2) RSI: {} | {}", th.header, th.verdict), inner_w);
                    used += 1;
                }
                let rem_for_th = body_rows.saturating_sub(used + 1);
                let (think, fin) = th.split_think_and_final();
                let combined = if fin.is_empty() { think } else { format!("{}\n[FINAL] {}", think, fin) };
                let wrapped = wrap_lines(&combined, cw);
                let t_start = wrapped.len().saturating_sub(rem_for_th);
                for i in 0..rem_for_th {
                    if used >= body_rows { break; }
                    if let Some(l) = wrapped.get(t_start + i) { push_row(&mut buf, "\x1b[0;37m", l, inner_w); }
                    else { push_row(&mut buf, "\x1b[0;90m", "", inner_w); }
                    used += 1;
                }
                if used < body_rows {
                    push_row(&mut buf, "\x1b[1;32m", &format!(
                        "3) WGT: Lp {}/{} Rt {}/{} Rs {}/{} Cv {}/{} | Max {:.2}% | MoE 0/48",
                        g_stats[0].1, g_stats[0].0, g_stats[1].1, g_stats[1].0,
                        g_stats[2].1, g_stats[2].0, g_stats[3].1, g_stats[3].0,
                        ws.max_cum_rel.max(ws.max_trial_rel) * 100.0
                    ), inner_w);
                    used += 1;
                }
                while used < body_rows {
                    push_row(&mut buf, "\x1b[0;90m", "", inner_w);
                    used += 1;
                }
            } else {
                // Full 3-tier vertical layout (panic-free exact budget summing strictly to body_rows!)
                // Fixed structural lines inside body: 2 inner dividers + 3 tier headers = 5 lines
                let content_budget = body_rows.saturating_sub(5);
                let hmap = build_heatmap(cw);
                let feed_lines = (content_budget / 4).max(2).min(7);
                let max_wgt_content = content_budget.saturating_sub(feed_lines + 3).max(2);
                let wgt_content = (content_budget / 3).max(3).min(13).min(max_wgt_content);
                let th_lines = content_budget.saturating_sub(feed_lines + wgt_content).max(2);

                // Tier 1: Telemetry Feed
                push_row(&mut buf, "\x1b[1;36m", &format!(
                    "1) TELEMETRY | GPU {:.1} t/s | Judge: {}", mon.last_tok_s, mon.judge_summary
                ), inner_w);
                used += 1;
                let f_start = mon.feed.len().saturating_sub(feed_lines);
                for i in 0..feed_lines {
                    if used >= body_rows { break; }
                    if let Some(it) = mon.feed.get(f_start + i) { push_row(&mut buf, feed_color(it.color), &it.text, inner_w); }
                    else { push_row(&mut buf, "\x1b[0;90m", "", inner_w); }
                    used += 1;
                }

                // Tier 2: Live Meta-Reasoning
                if used < body_rows {
                    push_rule(&mut buf, "╠", "─", "╣", inner_w);
                    used += 1;
                }
                if used < body_rows {
                    push_row(&mut buf, "\x1b[1;35m", &format!(
                        "2) META-REASONING ({} B) | {} | {}", th.raw_body.len(), th.header, th.verdict
                    ), inner_w);
                    used += 1;
                }
                let (think, fin) = th.split_think_and_final();
                let combined = if fin.is_empty() { think } else { format!("{}\n[FINAL] {}", think, fin) };
                let wrapped = wrap_lines(&combined, cw);
                let t_start = wrapped.len().saturating_sub(th_lines);
                for i in 0..th_lines {
                    if used >= body_rows { break; }
                    if let Some(l) = wrapped.get(t_start + i) { push_row(&mut buf, "\x1b[0;37m", l, inner_w); }
                    else { push_row(&mut buf, "\x1b[0;90m", "", inner_w); }
                    used += 1;
                }

                // Tier 3: 24-Layer Weight Map + Top Changed Tensors
                if used < body_rows {
                    push_rule(&mut buf, "╠", "─", "╣", inner_w);
                    used += 1;
                }
                if used < body_rows {
                    push_row(&mut buf, "\x1b[1;32m", &format!(
                        "3) VRAM WEIGHTS [{}] {} | Lp {}/{} Rt {}/{} Rs {}/{} Cv {}/{} MoE 0/48 [{}|{}]",
                        ws.source, ws.phase, g_stats[0].1, g_stats[0].0, g_stats[1].1, g_stats[1].0,
                        g_stats[2].1, g_stats[2].0, g_stats[3].1, g_stats[3].0, filter.label(), sort.label()
                    ), inner_w);
                    used += 1;
                }
                let rem_wgt = body_rows.saturating_sub(used);
                let hmap_show = if rem_wgt >= hmap.len() + 2 {
                    hmap.len()
                } else {
                    rem_wgt.saturating_sub(1).min(hmap.len())
                };
                for (c, l) in hmap.iter().take(hmap_show) {
                    if used >= body_rows { break; }
                    push_row(&mut buf, c, l, inner_w);
                    used += 1;
                }
                let tbl_h = body_rows.saturating_sub(used);
                let max_sc = wlist.len().saturating_sub(tbl_h);
                let sc = scroll.min(max_sc);
                let nm_w = cw.saturating_sub(36).max(8).min(44);
                for i in 0..tbl_h {
                    if let Some(t) = wlist.get(sc + i) {
                        let (st_l, col) = if t.trial_rel > 1e-7 { ("TRI", "\x1b[1;35m") }
                            else if t.cum_rel > 1e-7 { ("CMT", "\x1b[1;32m") }
                            else { ("BAS", "\x1b[0;90m") };
                        let lyr = if t.layer >= 0 { format!("L{:02}", t.layer) } else { String::from("GLB") };
                        let row = format!(
                            "{} {} {:<4} {} {:5.2}% {:5.2}% {}",
                            st_l, lyr, truncate_pad(&t.group, 4), truncate_pad(&t.name, nm_w),
                            t.cum_rel * 100.0, t.trial_rel * 100.0, heatbar(t.cum_rel.max(t.trial_rel), 6)
                        );
                        push_row(&mut buf, col, &row, inner_w);
                    } else {
                        push_row(&mut buf, "\x1b[0;90m", "", inner_w);
                    }
                    used += 1;
                }
                let _ = used;
            }
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
        }
        ViewTab::Monitor => {
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
            push_row(&mut buf, "\x1b[0;33m", &format!(
                "Pairwise Judge: {} | Last Mistake: {} | Editable: {} F32 ({:.1} MiB)",
                mon.judge_summary, mon.last_mistake, mon.edit_tensors, mon.edit_mib
            ), inner_w);
            push_row(&mut buf, "\x1b[0;35m", &format!(
                "ZO Step {}/{} | Delta mean={:.3}% max={:.3}% | Loss Sparkline: {} | GPU Speed: {:.1} t/s",
                mon.zo_step, mon.zo_steps, mon.last_mean_rel * 100.0, mon.last_max_rel * 100.0,
                sparkline(&mon.loss_hist), mon.last_tok_s
            ), inner_w);
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
            let f_rows = body_rows.saturating_sub(3);
            let start = mon.feed.len().saturating_sub(f_rows);
            for i in 0..f_rows {
                if let Some(it) = mon.feed.get(start + i) {
                    push_row(&mut buf, feed_color(it.color), &it.text, inner_w);
                } else {
                    push_row(&mut buf, "\x1b[0;90m", "", inner_w);
                }
            }
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
        }
        ViewTab::Reasoning => {
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
            push_row(&mut buf, "\x1b[1;35m", &format!("STAGE  : {} ({} B)", th.header, th.raw_body.len()), inner_w);
            push_row(&mut buf, "\x1b[0;36m", &format!("TARGET : {}", th.prompt), inner_w);
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
            let cw = inner_w.saturating_sub(2);
            let (think, fin) = th.split_think_and_final();
            let tl = wrap_lines(&think, cw);
            let fl = wrap_lines(&fin, cw);
            let avail = body_rows.saturating_sub(5);
            let fh = (avail / 3).max(1).min(9).min(avail.saturating_sub(1).max(1));
            let th_h = avail.saturating_sub(fh).max(1);
            let max_sc = tl.len().saturating_sub(th_h);
            let eff_sc = scroll.min(max_sc);
            let start = max_sc.saturating_sub(eff_sc);
            for i in 0..th_h {
                if let Some(l) = tl.get(start + i) { push_row(&mut buf, "\x1b[0;37m", l, inner_w); }
                else { push_row(&mut buf, "\x1b[0;90m", "", inner_w); }
            }
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
            push_row(&mut buf, "\x1b[1;32m", &format!("FINAL META-SYNTHESIS OUTPUT | VERDICT: {}", th.verdict), inner_w);
            let fs_i = fl.len().saturating_sub(fh);
            for i in 0..fh {
                if let Some(l) = fl.get(fs_i + i) { push_row(&mut buf, "\x1b[0;32m", l, inner_w); }
                else { push_row(&mut buf, "\x1b[0;90m", "", inner_w); }
            }
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
        }
        ViewTab::Weights => {
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
            push_row(&mut buf, "\x1b[1;36m", &format!(
                "24-LAYER ARCHITECTURE HEATMAP [{} | {}] (L00-L05 Prelude | L06-L17 Looped Core x3 | L18-L23 Postlude)",
                ws.source, ws.phase
            ), inner_w);
            for band in 0..4 {
                let mut line = String::new();
                line.push_str(match band { 0 => "PRE :", 1 => "LP1 :", 2 => "LP2 :", _ => "POST:" });
                for k in 0..6 {
                    let l = band * 6 + k;
                    line.push_str(&format!(" L{:02}[{:2}/{:2} {}]", l, l_chg[l], l_tot[l], heatbar(l_max[l], 4)));
                }
                push_row(&mut buf, if band == 1 || band == 2 { "\x1b[1;35m" } else { "\x1b[0;36m" }, &line, inner_w);
            }
            push_row(&mut buf, "\x1b[0;33m", &format!(
                "SUBSYSTEMS: Loop {}/{} ({:.2}%) | Router {}/{} ({:.2}%) | Res {}/{} ({:.2}%) | Conv {}/{} ({:.2}%) | 48 MoE 0/48 (0.00%, {})",
                g_stats[0].1, g_stats[0].0, g_stats[0].2 * 100.0,
                g_stats[1].1, g_stats[1].0, g_stats[1].2 * 100.0,
                g_stats[2].1, g_stats[2].0, g_stats[2].2 * 100.0,
                g_stats[3].1, g_stats[3].0, g_stats[3].2 * 100.0, ws.expert_hash
            ), inner_w);
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
            push_row(&mut buf, "\x1b[1;37m", &format!(
                "STATE  LYR GRP    TENSOR NAME                              PARAMS GEN CUM dW% TRI dW% MAX|dW| HEATBAR [{}|{}|{}/{}]",
                filter.label(), sort.label(), wlist.len(), ws.tensors.len()
            ), inner_w);
            let t_rows = body_rows.saturating_sub(8).max(1);
            let max_sc = wlist.len().saturating_sub(t_rows);
            let sc = scroll.min(max_sc);
            for i in 0..t_rows {
                if let Some(t) = wlist.get(sc + i) {
                    let (st_l, col) = if t.trial_rel > 1e-7 { ("TRIAL ", "\x1b[1;35m") }
                        else if t.cum_rel > 1e-7 { ("COMMIT", "\x1b[1;32m") }
                        else { ("BASE  ", "\x1b[0;90m") };
                    let lyr = if t.layer >= 0 { format!("L{:02}", t.layer) } else { String::from("GLB") };
                    let nm = truncate_pad(&t.name, 40);
                    let row = format!(
                        "{} {} {:<6} {} {:>6} {:>3} {:6.3}% {:6.3}% {:.4} {}",
                        st_l, lyr, t.group, nm, fmt_params(t.ne), t.commits,
                        t.cum_rel * 100.0, t.trial_rel * 100.0, t.trial_max.max(t.cum_max),
                        heatbar(t.cum_rel.max(t.trial_rel), 8)
                    );
                    push_row(&mut buf, col, &row, inner_w);
                } else {
                    push_row(&mut buf, "\x1b[0;90m", "", inner_w);
                }
            }
            push_rule(&mut buf, "╠", "═", "╣", inner_w);
        }
    }

    if steer.input_mode {
        let prompt_line = format!("STEER> {}_   [Enter: Apply+Train | Esc: Cancel | Ctrl-U: Clear]", steer.input_buf);
        push_row(&mut buf, "\x1b[1;33m", &prompt_line, inner_w);
    } else {
        let dir_disp = if steer.directive.is_empty() {
            String::from("(none -- press [i] to steer)")
        } else {
            format!("\"{}\"", steer.directive)
        };
        let msg_part = if steer.status_msg.is_empty() {
            String::new()
        } else {
            format!(" | {}", steer.status_msg)
        };
        let steer_line = format!(
            "STEER [{}] Sub:{} Lyr:{} LR:{:.2}x TopK:{} | Dir: {}{}",
            if steer.frozen { "FROZEN" } else { "ARMED" },
            SUBSPACE_LBLS[steer.subspace_idx],
            BAND_LBLS[steer.band_idx],
            steer.lr_scale,
            TOPK_LBLS[steer.topk_idx],
            dir_disp,
            msg_part,
        );
        let steer_col = if steer.frozen { "\x1b[1;31m" } else if !steer.directive.is_empty() { "\x1b[1;32m" } else { "\x1b[0;36m" };
        push_row(&mut buf, steer_col, &steer_line, inner_w);
    }
    push_row(&mut buf, "\x1b[0;37m",
        "[0-3/Tab]View [j/k]Scr [i]Steer [c]Clr [w]Sub [l]Lyr [+/-]LR [n]TopK [x]Frz [t]Train [u]Undo [q]Quit",
        inner_w);
    push_rule_final(&mut buf, "╚", "═", "╝", inner_w, oneshot);
    if !oneshot { buf.push_str("\x1b[J"); }

    let mut out = io::stdout();
    let _ = out.write_all(buf.as_bytes());
    let _ = out.flush();
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut live_dir = String::from("/media/1TB-NVMe/inkling-omp-rsi/runs/live");
    let mut port: u16 = 8200;
    let mut oneshot = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--live-dir" if i + 1 < args.len() => { live_dir = args[i + 1].clone(); i += 2; }
            "--port" if i + 1 < args.len() => { port = args[i + 1].parse().unwrap_or(8200); i += 2; }
            "--oneshot" => { oneshot = true; i += 1; }
            _ => i += 1,
        }
    }

    let events_path = format!("{}/live_events.jsonl", live_dir);
    let stream_path = format!("{}/live_thought.stream", live_dir);
    let weights_path = format!("{}/weights_state.json", live_dir);
    let steer_path = format!("{}/rsi_steer.json", live_dir);

    unsafe {
        signal(SIGINT, on_sig);
        signal(SIGTERM, on_sig);
        signal(SIGPIPE, on_ignore);
        signal(SIGWINCH, on_winch);
    }

    let _raw = if oneshot { None } else { Some(RawTerm::enter()) };
    let mut mon = MonitorState::new();
    let mut th = ThoughtState::new();
    let mut ws = WeightsSnap::empty();
    let mut steer = SteerState::load(&steer_path);
    let mut tab = ViewTab::AllInOne;
    let mut filter = FilterMode::All;
    let mut sort = SortMode::CumDelta;
    let mut paused = false;
    let mut scroll: usize = 0;
    let mut tick: usize = 0;

    let mut ev_ino: u64 = 0;
    let mut ev_pos: u64 = 0;
    let mut ev_carry = String::new();
    let mut th_ino: u64 = 0;
    let mut th_pos: u64 = 0;

    let mut last_poll = Instant::now() - Duration::from_secs(5);
    let mut gpu = (0.0, 24564.0, 0, 0, 0);
    let mut ram = (0.0, 62.7);
    let mut srv_up = false;
    let mut jev_up = false;
    let mut prev_cols: usize = 0;
    let mut prev_rows: usize = 0;

    while !STOP.load(Ordering::SeqCst) {
        if !paused {
            if let Ok(meta) = fs::metadata(&events_path) {
                let ino = meta.ino();
                let sz = meta.len();
                if ino != ev_ino || sz < ev_pos {
                    mon = MonitorState::new();
                    ev_pos = 0;
                    ev_carry.clear();
                    ev_ino = ino;
                }
                if sz > ev_pos {
                    if let Ok(mut f) = File::open(&events_path) {
                        if f.seek(SeekFrom::Start(ev_pos)).is_ok() {
                            let mut chunk = String::new();
                            if f.read_to_string(&mut chunk).is_ok() {
                                ev_pos = f.stream_position().unwrap_or(sz);
                                ev_carry.push_str(&chunk);
                                while let Some(nl) = ev_carry.find('\n') {
                                    let line = ev_carry[..nl].to_string();
                                    ev_carry.drain(..=nl);
                                    mon.ingest(&line);
                                }
                            }
                        }
                    }
                }
            }

            if let Ok(meta) = fs::metadata(&stream_path) {
                let ino = meta.ino();
                let sz = meta.len();
                if ino != th_ino || sz < th_pos {
                    th = ThoughtState::new();
                    th_pos = 0;
                    th_ino = ino;
                }
                if sz > th_pos {
                    if let Ok(mut f) = File::open(&stream_path) {
                        if f.seek(SeekFrom::Start(th_pos)).is_ok() {
                            let mut bytes = Vec::new();
                            if f.read_to_end(&mut bytes).is_ok() {
                                th_pos = f.stream_position().unwrap_or(sz);
                                let chunk = String::from_utf8_lossy(&bytes);
                                th.ingest_chunk(&chunk);
                            }
                        }
                    }
                }
            }
        }

        if last_poll.elapsed() >= Duration::from_millis(900) || oneshot {
            gpu = read_gpu_stats();
            ram = read_ram_gib();
            srv_up = tcp_alive(port);
            jev_up = tcp_alive(8097);
            ws = load_weights(&weights_path, port);
            last_poll = Instant::now();
        }

        let (cols, rows) = term_size();
        if !oneshot && (RESIZED.swap(false, Ordering::SeqCst) || cols != prev_cols || rows != prev_rows) {
            let mut out = io::stdout();
            let _ = out.write_all(b"\x1b[2J\x1b[H");
            let _ = out.flush();
            prev_cols = cols;
            prev_rows = rows;
        }
        render_all(
            &mon, &th, &ws, &steer, tab, filter, sort, paused, scroll, tick,
            srv_up, jev_up, gpu, ram, cols, rows, oneshot,
        );
        if oneshot { break; }
        tick = tick.wrapping_add(1);

        if let Some(ch) = poll_key(90) {
            if steer.input_mode {
                match ch {
                    3 => break,
                    27 => {
                        // Esc: cancel input (drain any trailing ANSI escape bytes like arrows)
                        while poll_key(5).is_some() {}
                        steer.input_mode = false;
                        steer.input_buf.clear();
                        steer.status_msg = String::from("cancelled");
                    }
                    10 | 13 => {
                        let trimmed = steer.input_buf.trim().to_string();
                        steer.directive = trimmed.clone();
                        steer.input_mode = false;
                        steer.input_buf.clear();
                        if !trimmed.is_empty() {
                            steer.train_now_seq = steer.train_now_seq.saturating_add(1);
                            steer.status_msg = format!("steering queued (#{})", steer.train_now_seq);
                            steer.save(&steer_path, &events_path, "directive_train");
                        } else {
                            steer.status_msg = String::from("directive cleared");
                            steer.save(&steer_path, &events_path, "directive_clear");
                        }
                    }
                    127 | 8 => {
                        steer.input_buf.pop();
                    }
                    21 => {
                        steer.input_buf.clear();
                    }
                    32..=126 => {
                        if steer.input_buf.len() < 240 {
                            steer.input_buf.push(ch as char);
                        }
                    }
                    _ => {}
                }
            } else {
                match ch {
                    b'q' | b'Q' | 3 => break,
                    b'0' => { tab = ViewTab::AllInOne; scroll = 0; }
                    b'1' => { tab = ViewTab::Monitor; scroll = 0; }
                    b'2' => { tab = ViewTab::Reasoning; scroll = 0; }
                    b'3' => { tab = ViewTab::Weights; scroll = 0; }
                    b'\t' => { tab = tab.next(); scroll = 0; }
                    b'p' | b'P' => paused = !paused,
                    b'j' | b'J' => {
                        if tab == ViewTab::Reasoning { scroll = scroll.saturating_sub(3); }
                        else { scroll = scroll.saturating_add(1); }
                    }
                    b'k' | b'K' => {
                        if tab == ViewTab::Reasoning { scroll = scroll.saturating_add(3); }
                        else { scroll = scroll.saturating_sub(1); }
                    }
                    b'g' => scroll = if tab == ViewTab::Reasoning { 99999 } else { 0 },
                    b'G' => scroll = if tab == ViewTab::Reasoning { 0 } else { 99999 },
                    b'f' | b'F' => { filter = filter.next(); scroll = 0; }
                    b's' | b'S' => { sort = sort.next(); scroll = 0; }
                    b'r' | b'R' => { ws = load_weights(&weights_path, port); last_poll = Instant::now(); steer.status_msg = String::from("refreshed"); }
                    b'i' | b'I' | b':' => {
                        steer.input_mode = true;
                        steer.input_buf = steer.directive.clone();
                        steer.status_msg.clear();
                    }
                    b'c' | b'C' => {
                        steer.directive.clear();
                        steer.status_msg = String::from("directive cleared");
                        steer.save(&steer_path, &events_path, "clear_directive");
                    }
                    b'w' | b'W' => {
                        steer.subspace_idx = (steer.subspace_idx + 1) % SUBSPACE_KEYS.len();
                        steer.status_msg = format!("subspace={}", SUBSPACE_LBLS[steer.subspace_idx]);
                        steer.save(&steer_path, &events_path, "subspace");
                    }
                    b'l' | b'L' => {
                        steer.band_idx = (steer.band_idx + 1) % BAND_KEYS.len();
                        steer.status_msg = format!("band={}", BAND_LBLS[steer.band_idx]);
                        steer.save(&steer_path, &events_path, "layer_band");
                    }
                    b'+' | b'=' => {
                        steer.lr_scale = ((steer.lr_scale + 0.25) * 100.0).round() / 100.0;
                        if steer.lr_scale > 2.50 { steer.lr_scale = 2.50; }
                        steer.status_msg = format!("lr={:.2}x", steer.lr_scale);
                        steer.save(&steer_path, &events_path, "lr_up");
                    }
                    b'-' | b'_' => {
                        steer.lr_scale = ((steer.lr_scale - 0.25) * 100.0).round() / 100.0;
                        if steer.lr_scale < 0.25 { steer.lr_scale = 0.25; }
                        steer.status_msg = format!("lr={:.2}x", steer.lr_scale);
                        steer.save(&steer_path, &events_path, "lr_down");
                    }
                    b'n' | b'N' => {
                        steer.topk_idx = (steer.topk_idx + 1) % TOPK_VALS.len();
                        steer.status_msg = format!("topK={}", TOPK_LBLS[steer.topk_idx]);
                        steer.save(&steer_path, &events_path, "neuron_topk");
                    }
                    b'x' | b'X' => {
                        steer.frozen = !steer.frozen;
                        steer.status_msg = if steer.frozen { String::from("WEIGHTS FROZEN") } else { String::from("WEIGHTS ARMED") };
                        steer.save(&steer_path, &events_path, if steer.frozen { "freeze" } else { "unfreeze" });
                    }
                    b't' | b'T' => {
                        if steer.frozen {
                            steer.status_msg = String::from("unfreeze [x] first");
                        } else {
                            steer.train_now_seq = steer.train_now_seq.saturating_add(1);
                            steer.status_msg = format!("train #{} queued", steer.train_now_seq);
                            steer.save(&steer_path, &events_path, "train_now");
                        }
                    }
                    b'u' | b'U' => {
                        let _ = post_rsi_http(port, "{\"op\":\"rsi_lock\",\"timeout_ms\":10000}");
                        let rb = post_rsi_http(port, "{\"op\":\"rollback_gen\"}");
                        let _ = post_rsi_http(port, "{\"op\":\"rsi_unlock\"}");
                        if let Some(body) = rb {
                            if body.contains("\"ok\":true") {
                                let g = json_num(&body, "committed_gens").unwrap_or(0.0) as i32;
                                steer.status_msg = format!("UNDO -> gen={}", g);
                                let ev = format!("{{\"ev\":\"canary_rollback\",\"sig\":\"tui_manual_undo\",\"gen\":{}}}\n", g);
                                if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(&events_path) {
                                    let _ = f.write_all(ev.as_bytes());
                                }
                                ws = load_weights(&weights_path, port);
                                last_poll = Instant::now();
                            } else {
                                steer.status_msg = String::from("undo: busy or no prev gen");
                            }
                        } else {
                            steer.status_msg = String::from("undo: :8200 unreachable");
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}
