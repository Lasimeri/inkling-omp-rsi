/* src/rsi_tui.c
 * Pure-C ANSI/termios Live Control Monitor for Single-Model Unified GPU OMP/RSI (:8200).
 * 250K Unified Q4_0 KV Cache | Slot 0 OMP / Slot 1 RSI | Live In-VRAM Weight Editing.
 * Compiled with tcc -Wall -Werror (zero ratatui, zero Python).
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <termios.h>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <errno.h>
#include <signal.h>
#include <math.h>
#include <time.h>

static volatile sig_atomic_t g_stop = 0;
static volatile sig_atomic_t g_resized = 0;
static struct termios g_orig_term;
static int g_term_raw = 0;

static void on_sig(int sig) {
    if (sig == SIGWINCH) { g_resized = 1; return; }
    g_stop = 1;
}

static void restore_term(void) {
    if (g_term_raw) {
        tcsetattr(STDIN_FILENO, TCSANOW, &g_orig_term);
        printf("\x1b[?25h\x1b[0m\n");
        fflush(stdout);
        g_term_raw = 0;
    }
}

static void enable_raw(void) {
    if (!isatty(STDIN_FILENO)) return;
    if (tcgetattr(STDIN_FILENO, &g_orig_term) == 0) {
        struct termios raw = g_orig_term;
        raw.c_lflag &= (tcflag_t)~(ICANON | ECHO);
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
            g_term_raw = 1;
            printf("\x1b[?25l\x1b[2J\x1b[H");
            fflush(stdout);
        }
    }
}

static int tcp_port_up(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return 0;
    int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    int rc = connect(fd, (struct sockaddr *)&addr, sizeof(addr));
    int ok = 0;
    if (rc == 0) {
        ok = 1;
    } else if (errno == EINPROGRESS) {
        fd_set wfds;
        FD_ZERO(&wfds);
        FD_SET(fd, &wfds);
        struct timeval tv = {0, 30000};
        if (select(fd + 1, NULL, &wfds, NULL, &tv) > 0) {
            int err = 0;
            socklen_t len = sizeof(err);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) == 0 && err == 0) ok = 1;
        }
    }
    close(fd);
    return ok;
}

static int json_get_str(const char *line, const char *key, char *out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\":\"", key);
    const char *p = strstr(line, pat);
    if (!p) return 0;
    p += strlen(pat);
    size_t n = 0;
    while (*p && *p != '"' && n + 1 < cap) {
        if (*p == '\\' && p[1]) p++;
        out[n++] = *p++;
    }
    out[n] = '\0';
    return 1;
}

static int json_get_num(const char *line, const char *key, double *out) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(line, pat);
    if (!p) return 0;
    p += strlen(pat);
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return 0;
    *out = v;
    return 1;
}

#define MAX_FEED 16
#define MAX_HIST 44

typedef struct {
    char offload[40];
    char turn_state[96];
    int mmap_lines;
    int zo_steps;
    int edit_tensors;
    double edit_mib;
    int frozen_experts;
    char expert_hash[32];
    int audit_ok;
    int turns_captured;
    int turns_released;
    int last_turn_seq;
    int last_turn_kv;
    int accepted_gens;
    int rejected_gens;
    int live_commits;
    int base_ok, base_n;
    double base_regret;
    int cur_ok, cur_n;
    double cur_regret;
    int last_verdict;
    int last_step, last_steps;
    double first_loss, last_loss;
    int have_first_loss;
    double last_mrel;
    double last_tok_s;
    double elapsed_s;
    int done;
    double loss_hist[MAX_HIST];
    int loss_cnt;
    char feed[MAX_FEED][180];
    int feed_col[MAX_FEED];
    int feed_cnt;
} RsiState;

static void push_feed(RsiState *st, int col, const char *msg) {
    if (st->feed_cnt < MAX_FEED) {
        snprintf(st->feed[st->feed_cnt], sizeof(st->feed[0]), "%s", msg);
        st->feed_col[st->feed_cnt] = col;
        st->feed_cnt++;
    } else {
        for (int i = 1; i < MAX_FEED; ++i) {
            memcpy(st->feed[i - 1], st->feed[i], sizeof(st->feed[0]));
            st->feed_col[i - 1] = st->feed_col[i];
        }
        snprintf(st->feed[MAX_FEED - 1], sizeof(st->feed[0]), "%s", msg);
        st->feed_col[MAX_FEED - 1] = col;
    }
}

static void ingest_line(RsiState *st, const char *line) {
    char ev[32] = {0};
    if (!json_get_str(line, "ev", ev, sizeof(ev))) return;
    double t = 0;
    if (json_get_num(line, "t", &t)) st->elapsed_s = t;

    char buf[180];
    if (strcmp(ev, "boot") == 0) {
        double v;
        json_get_str(line, "offload", st->offload, sizeof(st->offload));
        if (json_get_num(line, "mmap", &v)) st->mmap_lines = (int)v;
        if (json_get_num(line, "zo_steps", &v)) st->zo_steps = (int)v;
        snprintf(st->turn_state, sizeof(st->turn_state), "IDLE -- Ready for OMP Slot 0 turn (2x125K=250K Q4_0 KV)");
        snprintf(buf, sizeof(buf), "[%5.0fs] Booted %s (mmap: %s, inter-turn barrier ARMED)",
                 st->elapsed_s, st->offload[0] ? st->offload : "Single-GPU 2x125K Q4",
                 st->mmap_lines == 0 ? "OFF" : "ON!");
        push_feed(st, 3, buf);
    } else if (strcmp(ev, "vault") == 0) {
        double v;
        if (json_get_num(line, "edit_tensors", &v)) st->edit_tensors = (int)v;
        if (json_get_num(line, "edit_mib", &v)) st->edit_mib = v;
        if (json_get_num(line, "frozen_experts", &v)) st->frozen_experts = (int)v;
        json_get_str(line, "expert_hash", st->expert_hash, sizeof(st->expert_hash));
        st->audit_ok = 1;
        snprintf(buf, sizeof(buf), "[%5.0fs] Live VRAM Vault: %d F32 loop knobs (%.1f MiB) editable | %d experts frozen",
                 st->elapsed_s, st->edit_tensors, st->edit_mib, st->frozen_experts);
        push_feed(st, 3, buf);
    } else if (strcmp(ev, "turn_start") == 0) {
        double seq = 0, kv = 0, ng = 0, tb = 0, mis = 0;
        char mreason[96] = {0};
        json_get_num(line, "turn_seq", &seq);
        json_get_num(line, "n_kv", &kv);
        json_get_num(line, "n_gen", &ng);
        json_get_num(line, "think_b", &tb);
        json_get_num(line, "mistake", &mis);
        json_get_str(line, "mistake_reason", mreason, sizeof(mreason));
        st->turns_captured++;
        st->last_turn_seq = (int)seq;
        st->last_turn_kv = (int)kv;
        st->have_first_loss = 0;
        snprintf(st->turn_state, sizeof(st->turn_state), "SLOT 1 %s TURN #%d (%d KV tok) [SLOT 0 BARRIER HELD]",
                 mis > 0.5 ? "FIXING MISTAKE ON" : "AUDITING OMP", st->last_turn_seq, st->last_turn_kv);
        snprintf(buf, sizeof(buf), "[%5.0fs] OMP -> RSI Turn #%d (%d KV, %dB think): %s",
                 st->elapsed_s, (int)seq, (int)kv, (int)tb,
                 mis > 0.5 ? (mreason[0] ? mreason : "MISTAKE DETECTED") : "self-audit");
        push_feed(st, mis > 0.5 ? 4 : 2, buf);
    } else if (strcmp(ev, "judge") == 0) {
        double seq = 0, v = 0, vo = 0;
        json_get_num(line, "turn_seq", &seq);
        json_get_num(line, "verdict", &v);
        json_get_num(line, "vs_omp", &vo);
        const char *vs = (vo > 0.5) ? "RSI STRICTLY IMPROVED OVER OMP PRIOR!" :
                         (v > 0.5) ? "PASS #1 VERIFIED BETTER" :
                         (v < -0.5) ? "PASS #2 VERIFIED BETTER" : "TIE (no bias consensus)";
        snprintf(buf, sizeof(buf), "[%5.0fs] Swap-Invariant Judge (Turn #%d): %s",
                 st->elapsed_s, (int)seq, vs);
        push_feed(st, (vo > 0.5 || v != 0) ? 1 : 3, buf);
    } else if (strcmp(ev, "turn_release") == 0) {
        double seq = 0;
        json_get_num(line, "turn_seq", &seq);
        st->turns_released++;
        snprintf(st->turn_state, sizeof(st->turn_state), "OMP SLOT 0 RELEASED -- Ready for Turn #%d", (int)seq + 1);
        snprintf(buf, sizeof(buf), "[%5.0fs] RSI -> OMP Turn #%d done: freed Slot 1 KV & released Slot 0",
                 st->elapsed_s, (int)seq);
        push_feed(st, 3, buf);
    } else if (strcmp(ev, "hotload") == 0) {
        double app = 0, mr = 0;
        json_get_num(line, "applied", &app);
        json_get_num(line, "max_rel", &mr);
        st->live_commits++;
        snprintf(st->turn_state, sizeof(st->turn_state), "LIVE VRAM WEIGHTS UPDATED (%d F32 LOOP TENSORS)!", (int)app);
        snprintf(buf, sizeof(buf), "[%5.0fs] LIVE VRAM COMMIT: %d F32 loop tensors active now (max shift %.3f%%)",
                 st->elapsed_s, (int)app, mr * 100.0);
        push_feed(st, 1, buf);
    } else if (strcmp(ev, "gate_base") == 0) {
        double v;
        if (json_get_num(line, "correct", &v)) { st->base_ok = (int)v; st->cur_ok = (int)v; }
        if (json_get_num(line, "n", &v)) { st->base_n = (int)v; st->cur_n = (int)v; }
        if (json_get_num(line, "mean_regret", &v)) { st->base_regret = v; st->cur_regret = v; }
    } else if (strcmp(ev, "rollout") == 0) {
        char id[32]={0}, pred[24]={0};
        double s=0, win=0, tok=0, ts=0;
        json_get_str(line, "id", id, sizeof(id));
        json_get_str(line, "pred", pred, sizeof(pred));
        json_get_num(line, "s", &s);
        json_get_num(line, "win", &win);
        json_get_num(line, "tok", &tok);
        json_get_num(line, "tok_s", &ts);
        if (ts > 0) st->last_tok_s = ts;
        snprintf(buf, sizeof(buf), "[%5.0fs] Slot 1 Critique #%d (%s): %-7s | %4d tok @ %4.1f tok/s",
                 st->elapsed_s, (int)s + 1, id, pred[0] ? pred : "-", (int)tok, ts);
        push_feed(st, win > 0.5 ? 1 : 2, buf);
    } else if (strcmp(ev, "zo_step") == 0) {
        double step=0, steps=0, la=0, mr=0;
        json_get_num(line, "step", &step); json_get_num(line, "steps", &steps);
        json_get_num(line, "l_after", &la); json_get_num(line, "mean_rel", &mr);
        st->last_step = (int)step; st->last_steps = (int)steps;
        if (!st->have_first_loss) { st->first_loss = la; st->have_first_loss = 1; }
        st->last_loss = la; st->last_mrel = mr;
        if (st->loss_cnt < MAX_HIST) st->loss_hist[st->loss_cnt++] = la;
        else {
            for (int i = 1; i < MAX_HIST; ++i) st->loss_hist[i - 1] = st->loss_hist[i];
            st->loss_hist[MAX_HIST - 1] = la;
        }
        double pct = (st->first_loss > 1e-9) ? (100.0 * (st->first_loss - la) / st->first_loss) : 0.0;
        snprintf(st->turn_state, sizeof(st->turn_state), "EDITING LIVE VRAM WEIGHTS (ZO Step %d/%d, shift %.2f%%)",
                 (int)step, (int)steps, mr * 100.0);
        snprintf(buf, sizeof(buf), "[%5.0fs] In-VRAM ZO Step %d/%d: loss %.4f (%+.2f%%) | shift %.3f%%",
                 st->elapsed_s, (int)step, (int)steps, la, pct, mr * 100.0);
        push_feed(st, 0, buf);
    } else if (strcmp(ev, "audit") == 0) {
        double ok = 0;
        json_get_num(line, "ok", &ok);
        json_get_str(line, "hash", st->expert_hash, sizeof(st->expert_hash));
        st->audit_ok = (int)ok;
        snprintf(buf, sizeof(buf), "[%5.0fs] Safety Audit: 48 MoE experts %s (0%% drift)",
                 st->elapsed_s, st->audit_ok ? "INTACT" : "FAILED!");
        push_feed(st, st->audit_ok ? 1 : 4, buf);
    } else if (strcmp(ev, "gate_verdict") == 0) {
        double acc=0, bok=0, cok=0, n=0, br=0, cr=0;
        json_get_num(line, "accepted", &acc);
        json_get_num(line, "base_ok", &bok); json_get_num(line, "cand_ok", &cok);
        json_get_num(line, "n", &n); json_get_num(line, "base_regret", &br);
        json_get_num(line, "cand_regret", &cr);
        st->last_verdict = (int)acc;
        if (acc > 0.5) {
            st->accepted_gens++;
            st->cur_ok = (int)cok; st->cur_n = (int)n; st->cur_regret = cr;
        } else {
            st->rejected_gens++;
        }
        snprintf(buf, sizeof(buf), "[%5.0fs] GATE VERDICT: %d/%d -> %d/%d | Pen %.3f -> %.3f => %s",
                 st->elapsed_s, (int)bok, (int)n, (int)cok, (int)n, br, cr,
                 acc > 0.5 ? "COMMITTED LIVE IN VRAM!" : "REVERTED (SAFE)");
        push_feed(st, acc > 0.5 ? 1 : 2, buf);
    } else if (strcmp(ev, "done") == 0) {
        st->done = 1;
        snprintf(st->turn_state, sizeof(st->turn_state), "STOPPED (barrier disarmed)");
    }
}

static void read_hw_stats(int *vram_u, int *vram_t, int *gpu_u, int *gpu_w, int *gpu_c, double *ram_u, double *ram_t) {
    *vram_u = 0; *vram_t = 24564; *gpu_u = 0; *gpu_w = 0; *gpu_c = 0; *ram_u = 0.0; *ram_t = 62.7;
    FILE *p = popen("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader,nounits 2>/dev/null", "r");
    if (p) {
        double pw = 0.0;
        if (fscanf(p, "%d , %d , %d , %lf , %d", vram_u, vram_t, gpu_u, &pw, gpu_c) >= 3) {
            *gpu_w = (int)(pw + 0.5);
        }
        pclose(p);
    }
    FILE *m = fopen("/proc/meminfo", "r");
    if (m) {
        char k[64]; long kb = 0, tot = 0, avail = 0;
        while (fscanf(m, "%63s %ld kB", k, &kb) == 2) {
            if (strcmp(k, "MemTotal:") == 0) tot = kb;
            else if (strcmp(k, "MemAvailable:") == 0) avail = kb;
        }
        fclose(m);
        if (tot > 0) {
            *ram_t = (double)tot / 1048576.0;
            *ram_u = (double)(tot - avail) / 1048576.0;
        }
    }
}

static void print_rule(const char *l, const char *m, const char *r, int inner_w) {
    printf("\x1b[1;36m%s", l);
    for (int i = 0; i < inner_w; ++i) fputs(m, stdout);
    printf("%s\x1b[0m\x1b[K\n", r);
}

static void print_row(const char *color, const char *text, int inner_w) {
    int pad_w = inner_w - 2;
    if (pad_w < 10) pad_w = 10;
    printf("\x1b[1;36m║\x1b[0m %s%-*.*s\x1b[0m \x1b[1;36m║\x1b[0m\x1b[K\n", color, pad_w, pad_w, text);
}

static void render(const RsiState *st, const char *events_path, int paused, int srv_up) {
    struct winsize ws;
    int cols = 100, rows = 32;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col >= 76 && ws.ws_row >= 24) {
        cols = ws.ws_col;
        rows = ws.ws_row;
    }
    int inner_w = cols - 2;
    if (inner_w > 116) inner_w = 116;
    if (inner_w < 74) inner_w = 74;
    int feed_rows = rows - 16;
    if (feed_rows < 5) feed_rows = 5;
    if (feed_rows > MAX_FEED) feed_rows = MAX_FEED;

    int vu, vt, gu, gw, gc;
    double ru, rt;
    read_hw_stats(&vu, &vt, &gu, &gw, &gc, &ru, &rt);

    static const char *bars[8] = {"▁","▂","▃","▄","▅","▆","▇","█"};
    char spark[256] = {0};
    if (st->loss_cnt > 0) {
        double lo = st->loss_hist[0], hi = st->loss_hist[0];
        for (int i = 1; i < st->loss_cnt; ++i) {
            if (st->loss_hist[i] < lo) lo = st->loss_hist[i];
            if (st->loss_hist[i] > hi) hi = st->loss_hist[i];
        }
        double span = (hi - lo > 1e-9) ? (hi - lo) : 1.0;
        for (int i = 0; i < st->loss_cnt; ++i) {
            int idx = (int)floor((st->loss_hist[i] - lo) / span * 7.0 + 0.5);
            if (idx < 0) idx = 0;
            if (idx > 7) idx = 7;
            strcat(spark, bars[idx]);
        }
    } else {
        strcpy(spark, "(awaiting first verified improvement)");
    }

    const char *verdict = (st->last_verdict == 1) ? "LAST: COMMITTED LIVE IN VRAM" :
                          (st->last_verdict == 0) ? "LAST: REVERTED (SAFE)" : "STANDING BY";
    double err_drop = (st->have_first_loss && st->first_loss > 1e-9)
                      ? (100.0 * (st->first_loss - st->last_loss) / st->first_loss) : 0.0;

    char row[256];
    printf("\x1b[H");
    print_rule("╔", "═", "╗", inner_w);
    snprintf(row, sizeof(row), "INKLING SINGLE-MODEL OMP <-> RSI MONITOR  [%-8s]  Uptime: %4.0fm %02.0fs",
             st->done ? "STOPPED" : (paused ? "PAUSED" : "RUNNING"),
             floor(st->elapsed_s / 60.0), fmod(st->elapsed_s, 60.0));
    print_row("\x1b[1;37m", row, inner_w);
    snprintf(row, sizeof(row), "TURN STATE : %s", st->turn_state[0] ? st->turn_state : "Connecting to unified GPU server :8200...");
    print_row("\x1b[1;33m", row, inner_w);
    print_rule("╠", "═", "╣", inner_w);
    snprintf(row, sizeof(row), "SINGLE SERVER :8200 [%s] | 1 Model | 2x125K (250K) Q4_0 KV | S0 OMP / S1 RSI",
             srv_up ? "UP  " : "DOWN");
    print_row(srv_up ? "\x1b[1;32m" : "\x1b[1;31m", row, inner_w);
    snprintf(row, sizeof(row), "RTX 3090 Ti: %4.1f/%4.1f GiB | Load %3d%% | %3dW %2dC | RAM: %4.1f/%4.1f GiB | mmap: %s",
             vu / 1024.0, vt / 1024.0, gu, gw, gc, ru, rt, st->mmap_lines == 0 ? "OFF" : "ON!");
    print_row("\x1b[0;32m", row, inner_w);
    snprintf(row, sizeof(row), "RSI GPU Speed: %4.1f t/s | Editable: %d F32 (%.1f MiB) | 48 MoE Experts: %s",
             st->last_tok_s, st->edit_tensors, st->edit_mib,
             st->audit_ok ? "LOCKED (0% drift)" : "AUDIT PENDING");
    print_row("\x1b[0;37m", row, inner_w);
    print_rule("╠", "═", "╣", inner_w);
    snprintf(row, sizeof(row), "INTER-TURN HANDOFFS : Captured %d | Released %d | Last Turn #%d (%d KV tok)",
             st->turns_captured, st->turns_released, st->last_turn_seq, st->last_turn_kv);
    print_row("\x1b[1;37m", row, inner_w);
    snprintf(row, sizeof(row), "LIVE WEIGHT EDITS   : Commits %d | Reverted %d  |  %s",
             st->live_commits, st->rejected_gens, verdict);
    print_row("\x1b[0;37m", row, inner_w);
    snprintf(row, sizeof(row), "GATE & IN-VRAM ZO   : Pen %.3f -> %.3f | ZO %d/%d | Err %.4f (%+.2f%%) | Shift %.2f%%",
             st->base_regret, st->cur_regret, st->last_step, st->last_steps, st->last_loss, err_drop, st->last_mrel * 100.0);
    print_row("\x1b[0;37m", row, inner_w);
    int spark_cols = (st->loss_cnt > 0) ? st->loss_cnt : (int)strlen(spark);
    int pad = (inner_w - 2) - 24 - spark_cols;
    if (pad < 0) pad = 0;
    printf("\x1b[1;36m║\x1b[0m Loss Trend (down=good): \x1b[1;35m%s\x1b[0m%*s \x1b[1;36m║\x1b[0m\x1b[K\n", spark, pad, "");
    print_rule("╠", "═", "╣", inner_w);
    snprintf(row, sizeof(row), "LIVE INTER-TURN ACTIVITY LOG (latest %d events)", feed_rows);
    print_row("\x1b[1;37m", row, inner_w);
    int start = (st->feed_cnt > feed_rows) ? (st->feed_cnt - feed_rows) : 0;
    static const char *cols_ansi[5] = {"\x1b[0;37m", "\x1b[1;32m", "\x1b[1;33m", "\x1b[1;36m", "\x1b[1;31m"};
    for (int i = 0; i < feed_rows; ++i) {
        int idx = start + i;
        if (idx < st->feed_cnt) {
            int c = st->feed_col[idx];
            if (c < 0 || c > 4) c = 0;
            print_row(cols_ansi[c], st->feed[idx], inner_w);
        } else {
            print_row("\x1b[0;37m", "", inner_w);
        }
    }
    print_rule("╚", "═", "╝", inner_w);
    printf(" Keys: [q] quit  [p] pause  [c] clear log  [r] redraw  |  %s\x1b[K\x1b[J", events_path);
    fflush(stdout);
}

int main(int argc, char **argv) {
    const char *events_path = "/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi/runs/live/live_events.jsonl";
    int oneshot = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--oneshot") == 0) oneshot = 1;
        else if (strcmp(argv[i], "--events") == 0 && i + 1 < argc) events_path = argv[++i];
        else events_path = argv[i];
    }

    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    signal(SIGWINCH, on_sig);
    if (!oneshot) enable_raw();

    RsiState st;
    memset(&st, 0, sizeof(st));
    st.last_verdict = -1;

    FILE *fp = NULL;
    long offset = 0;
    int paused = 0;
    char line[2048];
    int tick = 0;
    int srv_up = 0;

    while (!g_stop) {
        if (g_resized) { g_resized = 0; printf("\x1b[2J\x1b[H"); }
        if (!fp) {
            fp = fopen(events_path, "r");
            if (fp && offset > 0) fseek(fp, offset, SEEK_SET);
        }
        if (fp && !paused) {
            struct stat sb;
            if (fstat(fileno(fp), &sb) == 0 && (long)sb.st_size < offset) {
                rewind(fp);
                offset = 0;
                memset(&st, 0, sizeof(st));
                st.last_verdict = -1;
            }
            clearerr(fp);
            while (fgets(line, sizeof(line), fp)) {
                ingest_line(&st, line);
                offset = ftell(fp);
            }
        }
        if (tick % 4 == 0 || oneshot) srv_up = tcp_port_up(8200);
        render(&st, events_path, paused, srv_up);
        if (oneshot) break;
        tick++;

        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(STDIN_FILENO, &fds);
        struct timeval tv = {0, 250000};
        if (select(STDIN_FILENO + 1, &fds, NULL, NULL, &tv) > 0) {
            char ch = 0;
            if (read(STDIN_FILENO, &ch, 1) == 1) {
                if (ch == 'q' || ch == 'Q') break;
                if (ch == 'p' || ch == 'P') paused = !paused;
                if (ch == 'c' || ch == 'C') st.feed_cnt = 0;
                if (ch == 'r' || ch == 'R') printf("\x1b[2J\x1b[H");
            }
        }
    }
    if (fp) fclose(fp);
    restore_term();
    return 0;
}
