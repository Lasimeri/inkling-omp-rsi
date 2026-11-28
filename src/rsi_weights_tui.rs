// src/rsi_weights_tui.rs
// Pure Rust from-scratch ANSI/termios Live Weight-Diff & 24-Layer Architecture Inspector (VRAM).
// Shows exact changed tensors, layer locations (L0..L5 Prelude, L6..L17 Looped Core, L18..L23 Postlude),
// subsystem breakdown (Loop Gates, MoE Routers, Res Queries, Short Convs, 48 Frozen Experts),
// cumulative vs live-trial weight deltas, and scrollable/filterable per-tensor heatbars.
// Zero ratatui, zero external crates, zero Python -- pure std + POSIX libc FFI.

use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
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
    let mut ws = Winsize { ws_row: 38, ws_col: 112, ws_xpixel: 0, ws_ypixel: 0 };
    unsafe {
        if ioctl(1, TIOCGWINSZ, &mut ws) == 0 && ws.ws_col >= 72 && ws.ws_row >= 22 {
            return (ws.ws_col as usize, ws.ws_row as usize);
        }
    }
    (112, 38)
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

fn fetch_weights_http(port: u16) -> Option<String> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(250)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1200)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let body = "{\"op\":\"weights\"}";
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

fn json_str(s: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\":\"", key);
    let pos = s.find(&pat)? + pat.len();
    let bytes = s.as_bytes();
    let mut out = String::new();
    let mut i = pos;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            out.push(bytes[i + 1] as char);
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
    ok: bool,
    source: String,
    phase: String,
    scope: String,
    committed_gens: i32,
    editable_tensors: usize,
    changed_tensors: usize,
    total_params: usize,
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
            ok: false,
            source: String::from("disconnected"),
            phase: String::from("WAITING FOR :8200 /rsi weights"),
            scope: String::from("all"),
            committed_gens: 0,
            editable_tensors: 0,
            changed_tensors: 0,
            total_params: 0,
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
        snap.ok = true;
        snap.source = src.to_string();
        snap.phase = json_str(raw, "phase").unwrap_or_else(|| String::from("LIVE VRAM POLL (:8200)"));
        snap.scope = json_str(raw, "scope").unwrap_or_else(|| String::from("all"));
        snap.committed_gens = json_num(raw, "committed_gens").unwrap_or(0.0) as i32;
        snap.editable_tensors = json_num(raw, "editable_tensors").unwrap_or(0.0) as usize;
        snap.changed_tensors = json_num(raw, "changed_tensors").unwrap_or(0.0) as usize;
        snap.total_params = json_num(raw, "total_params").unwrap_or(0.0) as usize;
        snap.editable_mib = json_num(raw, "editable_mib").unwrap_or(0.0);
        snap.frozen_experts = json_num(raw, "frozen_experts").unwrap_or(48.0) as usize;
        snap.expert_hash = json_str(raw, "expert_hash").unwrap_or_else(|| String::from("?"));
        snap.mean_cum_rel = json_num(raw, "mean_cum_rel").unwrap_or(0.0);
        snap.max_cum_rel = json_num(raw, "max_cum_rel").unwrap_or(0.0);
        snap.mean_trial_rel = json_num(raw, "mean_trial_rel").unwrap_or(0.0);
        snap.max_trial_rel = json_num(raw, "max_trial_rel").unwrap_or(0.0);

        if let Some(arr_pos) = raw.find("\"tensors\":[") {
            let slice = &raw[arr_pos + "\"tensors\":[".len()..];
            let mut pos = 0usize;
            let bytes = slice.as_bytes();
            while pos < bytes.len() {
                if bytes[pos] == b']' {
                    break;
                }
                if bytes[pos] == b'{' {
                    let start = pos;
                    while pos < bytes.len() && bytes[pos] != b'}' {
                        pos += 1;
                    }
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
                        if !t.name.is_empty() {
                            snap.tensors.push(t);
                        }
                    }
                }
                pos += 1;
            }
        }
        Some(snap)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum FilterMode {
    All,
    Changed,
    Loop,
    Router,
    Res,
    Conv,
}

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
            Self::All => "ALL",
            Self::Changed => "CHANGED",
            Self::Loop => "LOOP",
            Self::Router => "ROUTER",
            Self::Res => "RES",
            Self::Conv => "CONV",
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum SortMode {
    CumDelta,
    TrialDelta,
    Layer,
    Name,
}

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
            Self::CumDelta => "CUM_DELTA",
            Self::TrialDelta => "TRIAL_DELTA",
            Self::Layer => "LAYER",
            Self::Name => "NAME",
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
    buf.push_str("\x1b[0;32m");
    buf.push_str(left);
    for _ in 0..inner_w {
        buf.push_str(fill);
    }
    buf.push_str(right);
    buf.push_str("\x1b[0m\x1b[K\r\n");
}

fn push_row(buf: &mut String, color: &str, text: &str, inner_w: usize) {
    let content_w = inner_w.saturating_sub(2);
    buf.push_str("\x1b[0;32m║\x1b[0m ");
    buf.push_str(color);
    buf.push_str(&truncate_pad(text, content_w));
    buf.push_str("\x1b[0m \x1b[0;32m║\x1b[0m\x1b[K\r\n");
}

fn heatbar(rel: f64, width: usize) -> String {
    // 5% (0.05) = full scale bar
    let frac = (rel / 0.05).clamp(0.0, 1.0);
    let filled = (frac * width as f64).round() as usize;
    let mut out = String::with_capacity(width * 3);
    for i in 0..width {
        if i < filled {
            out.push('█');
        } else if rel > 1e-7 && i == 0 {
            out.push('▒');
        } else {
            out.push('·');
        }
    }
    out
}

fn fmt_params(ne: usize) -> String {
    if ne >= 1_000_000 {
        format!("{:.2}M", ne as f64 / 1_000_000.0)
    } else if ne >= 1_000 {
        format!("{:.1}K", ne as f64 / 1_000.0)
    } else {
        format!("{}", ne)
    }
}

fn render(
    snap: &WeightsSnap,
    filter: FilterMode,
    sort: SortMode,
    scroll: usize,
    cols: usize,
    rows: usize,
    oneshot: bool,
) {
    let inner_w = cols.clamp(76, 132).saturating_sub(2);
    let mut buf = String::with_capacity(16384);
    if !oneshot {
        buf.push_str("\x1b[H");
    }

    push_rule(&mut buf, "╔", "═", "╗", inner_w);
    let title = format!(
        "INKLING LIVE VRAM WEIGHT-DIFF & LAYER MAP (RUST)  [Scope: {} | Gens: {} | {}]",
        snap.scope, snap.committed_gens, snap.source
    );
    push_row(&mut buf, "\x1b[1;37m", &title, inner_w);

    let sum1 = format!(
        "Phase: {} | Editable: {}/{} changed ({:.1} MiB, {:.2}M F32 params)",
        snap.phase, snap.changed_tensors, snap.editable_tensors, snap.editable_mib,
        snap.total_params as f64 / 1_000_000.0
    );
    push_row(&mut buf, "\x1b[1;33m", &sum1, inner_w);

    let sum2 = format!(
        "Cumulative dW: mean {:.3}% max {:.3}% | Active Trial: mean {:.3}% max {:.3}% | {} Experts: LOCKED ({})",
        snap.mean_cum_rel * 100.0, snap.max_cum_rel * 100.0,
        snap.mean_trial_rel * 100.0, snap.max_trial_rel * 100.0,
        snap.frozen_experts, snap.expert_hash
    );
    push_row(&mut buf, "\x1b[0;32m", &sum2, inner_w);

    // 24-Layer Architecture Map (4 rows x 6 layers = 24 layers!)
    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    push_row(&mut buf, "\x1b[1;36m", "24-LAYER ARCHITECTURE HEATMAP (L00-L05 Prelude | L06-L17 Looped Core x3 | L18-L23 Postlude)", inner_w);

    let mut l_tot = [0usize; 24];
    let mut l_chg = [0usize; 24];
    let mut l_max = [0.0f64; 24];
    let mut g_stats = [(0usize, 0usize, 0.0f64); 4]; // loop, router, res, conv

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
            "loop" => Some(0),
            "router" => Some(1),
            "res" => Some(2),
            "conv" => Some(3),
            _ => None,
        };
        if let Some(i) = gi {
            g_stats[i].0 += 1;
            if moved { g_stats[i].1 += 1; }
            if eff > g_stats[i].2 { g_stats[i].2 = eff; }
        }
    }

    for band in 0..4 {
        let mut line = String::new();
        let tag = match band {
            0 => "PRE :",
            1 => "LP1 :",
            2 => "LP2 :",
            _ => "POST:",
        };
        line.push_str(tag);
        for k in 0..6 {
            let l = band * 6 + k;
            let bar = heatbar(l_max[l], 4);
            line.push_str(&format!(" L{:02}[{:2}/{:2} {}]", l, l_chg[l], l_tot[l], bar));
        }
        let col = if band == 1 || band == 2 { "\x1b[1;35m" } else { "\x1b[0;36m" };
        push_row(&mut buf, col, &line, inner_w);
    }

    // Subsystem breakdown
    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    let sub_line = format!(
        "SUBSYSTEMS: Loop {}/{} (max {:.2}%) | Router {}/{} ({:.2}%) | Res {}/{} ({:.2}%) | Conv {}/{} ({:.2}%) | 48 MoE 0/48 (0.00%)",
        g_stats[0].1, g_stats[0].0, g_stats[0].2 * 100.0,
        g_stats[1].1, g_stats[1].0, g_stats[1].2 * 100.0,
        g_stats[2].1, g_stats[2].0, g_stats[2].2 * 100.0,
        g_stats[3].1, g_stats[3].0, g_stats[3].2 * 100.0
    );
    push_row(&mut buf, "\x1b[0;33m", &sub_line, inner_w);

    // Filter + sort per-tensor diff table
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

    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    let tbl_hdr = format!(
        "STATE  LYR GRP    TENSOR NAME                            PARAMS GEN CUM dW% TRI dW% MAX|dW| HEATBAR [{}|{}|{}/{}]",
        filter.label(), sort.label(), list.len(), snap.tensors.len()
    );
    push_row(&mut buf, "\x1b[1;37m", &tbl_hdr, inner_w);

    let table_rows = rows.saturating_sub(17).clamp(5, 26);
    let max_scroll = list.len().saturating_sub(table_rows);
    let eff_scroll = scroll.min(max_scroll);

    for i in 0..table_rows {
        if let Some(t) = list.get(eff_scroll + i) {
            let (state_lbl, color) = if t.trial_rel > 1e-7 {
                ("TRIAL ", "\x1b[1;35m")
            } else if t.cum_rel > 1e-7 {
                ("COMMIT", "\x1b[1;32m")
            } else {
                ("BASE  ", "\x1b[0;90m")
            };
            let lyr = if t.layer >= 0 { format!("L{:02}", t.layer) } else { String::from("GLB") };
            let name_short = truncate_pad(&t.name, 38);
            let max_dw = t.trial_max.max(t.cum_max);
            let bar = heatbar(t.cum_rel.max(t.trial_rel), 7);
            let row = format!(
                "{} {} {:<6} {} {:>6} {:>3} {:6.3}% {:6.3}% {:.4} {}",
                state_lbl, lyr, t.group, name_short, fmt_params(t.ne), t.commits,
                t.cum_rel * 100.0, t.trial_rel * 100.0, max_dw, bar
            );
            push_row(&mut buf, color, &row, inner_w);
        } else {
            push_row(&mut buf, "\x1b[0;90m", "", inner_w);
        }
    }

    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    push_row(&mut buf, "\x1b[0;37m", "Keys: [j/k] Scroll  [f] Filter  [s] Sort  [r] Refresh  [q] Quit  |  Pure Rust (Zero ratatui)", inner_w);
    push_rule(&mut buf, "╚", "═", "╝", inner_w);
    if !oneshot {
        buf.push_str("\x1b[J");
    }

    let mut out = io::stdout();
    let _ = out.write_all(buf.as_bytes());
    let _ = out.flush();
}

fn load_snapshot(json_path: &str, port: u16) -> WeightsSnap {
    // Prefer live HTTP query to :8200/rsi {"op":"weights"} (100% real-time VRAM truth!),
    // enriched with phase label from weights_state.json if present.
    let file_phase = fs::read_to_string(json_path)
        .ok()
        .and_then(|s| json_str(&s, "phase"));
    if let Some(raw) = fetch_weights_http(port) {
        if let Some(mut snap) = WeightsSnap::parse(&raw, "LIVE :8200") {
            if let Some(ph) = file_phase {
                snap.phase = ph;
            }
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

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut json_path = String::from("/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi/runs/live/weights_state.json");
    let mut port: u16 = 8200;
    let mut oneshot = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" if i + 1 < args.len() => {
                json_path = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8200);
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
    let mut filter = FilterMode::All;
    let mut sort = SortMode::CumDelta;
    let mut scroll: usize = 0;
    let mut snap = WeightsSnap::empty();
    let mut last_poll = Instant::now() - Duration::from_secs(5);

    while !STOP.load(Ordering::SeqCst) {
        if last_poll.elapsed() >= Duration::from_millis(800) || oneshot {
            snap = load_snapshot(&json_path, port);
            last_poll = Instant::now();
        }

        let (cols, rows) = term_size();
        render(&snap, filter, sort, scroll, cols, rows, oneshot);
        if oneshot {
            break;
        }

        if let Some(ch) = poll_key(100) {
            match ch {
                b'q' | b'Q' | 3 => break,
                b'j' | b'J' => scroll = scroll.saturating_add(1),
                b'k' | b'K' => scroll = scroll.saturating_sub(1),
                b'g' => scroll = 0,
                b'G' => scroll = 99999,
                b'f' | b'F' => { filter = filter.next(); scroll = 0; }
                b's' | b'S' => { sort = sort.next(); scroll = 0; }
                b'r' | b'R' => { snap = load_snapshot(&json_path, port); last_poll = Instant::now(); }
                _ => {}
            }
        }
    }
}
