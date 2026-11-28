// src/rsi_thought_tui.rs
// Pure Rust from-scratch ANSI/termios Live Meta-Reasoning Stream TUI (Slot 1 GPU, 4096 tok).
// Zero ratatui, zero external crates, zero Python -- pure std + POSIX libc FFI.

use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::sync::atomic::{AtomicBool, Ordering};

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
const MAX_BUF: usize = 131072; // 128 KiB buffer for full 4,096-token reasoning traces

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
    let mut ws = Winsize { ws_row: 34, ws_col: 102, ws_xpixel: 0, ws_ypixel: 0 };
    unsafe {
        if ioctl(1, TIOCGWINSZ, &mut ws) == 0 && ws.ws_col >= 60 && ws.ws_row >= 18 {
            return (ws.ws_col as usize, ws.ws_row as usize);
        }
    }
    (102, 34)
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

fn wrap_lines(text: &str, width: usize) -> Vec<String> {
    let w = width.max(16);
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
            while brk > search_start && chars[brk - 1] != ' ' {
                brk -= 1;
            }
            if brk == search_start {
                brk = end;
            }
            lines.push(chars[idx..brk].iter().collect::<String>().trim_end().to_string());
            idx = brk;
            while idx < chars.len() && chars[idx] == ' ' {
                idx += 1;
            }
        }
    }
    lines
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
    buf.push_str("\x1b[0;35m");
    buf.push_str(left);
    for _ in 0..inner_w {
        buf.push_str(fill);
    }
    buf.push_str(right);
    buf.push_str("\x1b[0m\x1b[K\r\n");
}

fn push_row(buf: &mut String, color: &str, text: &str, inner_w: usize) {
    let content_w = inner_w.saturating_sub(2);
    buf.push_str("\x1b[0;35m║\x1b[0m ");
    buf.push_str(color);
    buf.push_str(&truncate_pad(text, content_w));
    buf.push_str("\x1b[0m \x1b[0;35m║\x1b[0m\x1b[K\r\n");
}

fn sanitize_stream_tags(s: &str) -> String {
    s.replace("<|message_model|>", "")
        .replace("<|end_message|>", "")
        .replace("<|content_thinking|>", "")
        .replace("<|content_text|>", "")
        .replace("<|end_turn|>", "")
}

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
            header: String::from("STANDING BY FOR NEXT OMP TURN [Slot 1 GPU, 4096 tok]"),
            prompt: String::from("Waiting for live Slot 0 OMP reasoning turn..."),
            verdict: String::from("IDLE"),
            raw_body: String::new(),
            streaming: false,
        }
    }

    fn push_raw(&mut self, chunk: &str) {
        self.raw_body.push_str(chunk);
        if self.raw_body.len() > MAX_BUF {
            let mut cut = self.raw_body.len() - MAX_BUF;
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
        if let Some(pos) = self.raw_body.rfind("<|content_text|>") {
            let think = sanitize_stream_tags(&self.raw_body[..pos]);
            let fin = sanitize_stream_tags(&self.raw_body[pos + "<|content_text|>".len()..]);
            (think.trim().to_string(), fin.trim().to_string())
        } else {
            (sanitize_stream_tags(&self.raw_body).trim().to_string(), String::new())
        }
    }
}

fn render(st: &ThoughtState, tick: usize, scroll_up: usize, cols: usize, rows: usize, oneshot: bool) {
    const SPIN: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
    let inner_w = cols.clamp(68, 128).saturating_sub(2);
    let content_w = inner_w.saturating_sub(2);
    let mut buf = String::with_capacity(12288);
    if !oneshot {
        buf.push_str("\x1b[H");
    }

    push_rule(&mut buf, "╔", "═", "╗", inner_w);
    let sp = if st.streaming { SPIN[tick % SPIN.len()] } else { '●' };
    let title = format!(
        "{} OMP <-> RSI LIVE META-REASONING (RUST)  [Slot 1 GPU | 4096 tok]  ({} B)",
        sp, st.raw_body.len()
    );
    push_row(&mut buf, "\x1b[1;37m", &title, inner_w);
    push_row(&mut buf, "\x1b[1;33m", &format!("STAGE  : {}", st.header), inner_w);
    push_row(&mut buf, "\x1b[0;36m", &format!("TARGET : {}", st.prompt), inner_w);
    push_rule(&mut buf, "╠", "═", "╣", inner_w);

    let (think, fin) = st.split_think_and_final();
    let think_lines = wrap_lines(&think, content_w);
    let fin_lines = wrap_lines(&fin, content_w);

    let body_total = rows.saturating_sub(11).max(8);
    let fin_rows = (body_total / 3).clamp(3, 8);
    let think_rows = body_total.saturating_sub(fin_rows + 2).max(4);

    let max_scroll = think_lines.len().saturating_sub(think_rows);
    let eff_scroll = scroll_up.min(max_scroll);
    let think_start = max_scroll.saturating_sub(eff_scroll);

    let th_hdr = if eff_scroll > 0 {
        format!("RSI INTERNAL REASONING (scrolled -{} lines | total {})", eff_scroll, think_lines.len())
    } else {
        format!("RSI INTERNAL REASONING (LIVE TAIL | {} lines)", think_lines.len())
    };
    push_row(&mut buf, "\x1b[1;35m", &th_hdr, inner_w);
    for i in 0..think_rows {
        if let Some(line) = think_lines.get(think_start + i) {
            push_row(&mut buf, "\x1b[0;37m", line, inner_w);
        } else {
            push_row(&mut buf, "\x1b[0;90m", "", inner_w);
        }
    }

    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    push_row(&mut buf, "\x1b[1;32m", "FINAL META-SYNTHESIS OUTPUT", inner_w);
    let fin_start = fin_lines.len().saturating_sub(fin_rows);
    for i in 0..fin_rows {
        if let Some(line) = fin_lines.get(fin_start + i) {
            push_row(&mut buf, "\x1b[0;32m", line, inner_w);
        } else {
            push_row(&mut buf, "\x1b[0;90m", "", inner_w);
        }
    }

    push_rule(&mut buf, "╠", "═", "╣", inner_w);
    push_row(&mut buf, "\x1b[1;36m", &format!("VERDICT: {}", st.verdict), inner_w);
    push_row(&mut buf, "\x1b[0;37m", "Keys: [k/j] Scroll Reasoning  [g/G] Top/Live  [q] Quit  |  Pure Rust (Zero ratatui)", inner_w);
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
    let mut stream_path = String::from("/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi/runs/live/live_thought.stream");
    let mut oneshot = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--stream" if i + 1 < args.len() => {
                stream_path = args[i + 1].clone();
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
    let mut st = ThoughtState::new();
    let mut last_ino: u64 = 0;
    let mut file_pos: u64 = 0;
    let mut tick: usize = 0;
    let mut scroll_up: usize = 0;

    while !STOP.load(Ordering::SeqCst) {
        if let Ok(meta) = fs::metadata(&stream_path) {
            let ino = meta.ino();
            let sz = meta.len();
            if ino != last_ino || sz < file_pos {
                st = ThoughtState::new();
                file_pos = 0;
                scroll_up = 0;
                last_ino = ino;
            }
            if sz > file_pos {
                if let Ok(mut f) = File::open(&stream_path) {
                    if f.seek(SeekFrom::Start(file_pos)).is_ok() {
                        let mut bytes = Vec::new();
                        if f.read_to_end(&mut bytes).is_ok() {
                            file_pos = f.stream_position().unwrap_or(sz);
                            let chunk = String::from_utf8_lossy(&bytes);
                            st.ingest_chunk(&chunk);
                        }
                    }
                }
            }
        }

        let (cols, rows) = term_size();
        render(&st, tick, scroll_up, cols, rows, oneshot);
        if oneshot {
            break;
        }
        tick = tick.wrapping_add(1);

        if let Some(ch) = poll_key(90) {
            match ch {
                b'q' | b'Q' | 3 => break,
                b'k' | b'K' => scroll_up = scroll_up.saturating_add(3),
                b'j' | b'J' => scroll_up = scroll_up.saturating_sub(3),
                b'g' => scroll_up = 99999,
                b'G' => scroll_up = 0,
                _ => {}
            }
        }
    }
}
