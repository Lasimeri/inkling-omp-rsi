/* src/rsi_thought_tui.c
 * Pure-C ANSI/termios live viewer for Single-Model Slot 1 Meta-Reasoning & Output stream.
 * 128 KiB buffer (4,096 tok), flicker-free rendering, TIOCGWINSZ resize, [k/j] scrollback, fstat rewind.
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
#include <signal.h>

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

#define MAX_TEXT 131072
#define MAX_LINES 2048

typedef struct {
    char header[256];
    char prompt_ctx[512];
    char verdict[256];
    char thinking[MAX_TEXT];
    size_t think_len;
    char answer[MAX_TEXT];
    size_t ans_len;
    int section;
    int tok_count;
    int scroll_up;
} ThoughtState;

static void reset_for_new_item(ThoughtState *st) {
    st->verdict[0] = '\0';
    st->thinking[0] = '\0';
    st->think_len = 0;
    st->answer[0] = '\0';
    st->ans_len = 0;
    st->section = 0;
    st->tok_count = 0;
    st->scroll_up = 0;
}

static void append_text(char *dst, size_t *len, size_t cap, const char *src, size_t n) {
    for (size_t i = 0; i < n && (*len) + 1 < cap; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (c == '\r') continue;
        if (c == '\t') { dst[(*len)++] = ' '; continue; }
        if (c < 0x20 && c != '\n') continue;
        dst[(*len)++] = (char)c;
    }
    dst[*len] = '\0';
}

static void strip_special_tags(char *s) {
    static const char *tags[] = {
        "<|content_thinking|>", "<|message_model|>", "<|end_message|>",
        "<|content_model_end_sampling|>", "<|message_end|>", "<|endoftext|>",
        "<|message_user|>", "<|message_system|>"
    };
    for (size_t i = 0; i < sizeof(tags) / sizeof(tags[0]); ++i) {
        size_t tlen = strlen(tags[i]);
        char *p = NULL;
        while ((p = strstr(s, tags[i])) != NULL) {
            memmove(p, p + tlen, strlen(p + tlen) + 1);
        }
    }
}

static void ingest_stream_line(ThoughtState *st, const char *line) {
    if (strncmp(line, "@@START|", 8) == 0) {
        reset_for_new_item(st);
        const char *p = line + 8;
        const char *nl = strchr(p, '\n');
        size_t n = nl ? (size_t)(nl - p) : strlen(p);
        if (n >= sizeof(st->header)) n = sizeof(st->header) - 1;
        memcpy(st->header, p, n);
        st->header[n] = '\0';
    } else if (strncmp(line, "@@PROB|", 7) == 0) {
        const char *p = line + 7;
        const char *nl = strchr(p, '\n');
        size_t n = nl ? (size_t)(nl - p) : strlen(p);
        if (n >= sizeof(st->prompt_ctx)) n = sizeof(st->prompt_ctx) - 1;
        memcpy(st->prompt_ctx, p, n);
        st->prompt_ctx[n] = '\0';
    } else if (strncmp(line, "@@VERDICT|", 10) == 0) {
        const char *p = line + 10;
        const char *nl = strchr(p, '\n');
        size_t n = nl ? (size_t)(nl - p) : strlen(p);
        if (n >= sizeof(st->verdict)) n = sizeof(st->verdict) - 1;
        memcpy(st->verdict, p, n);
        st->verdict[n] = '\0';
    } else if (strncmp(line, "@@TOK|", 6) == 0) {
        const char *p = line + 6;
        char dec[512];
        size_t dn = 0;
        while (*p && *p != '\n' && dn + 1 < sizeof(dec)) {
            if (*p == '\\' && p[1] == 'n') { dec[dn++] = '\n'; p += 2; }
            else if (*p == '\\' && p[1] == '\\') { dec[dn++] = '\\'; p += 2; }
            else { dec[dn++] = *p++; }
        }
        dec[dn] = '\0';
        st->tok_count++;

        char *split = strstr(dec, "<|content_text|>");
        if (split) {
            *split = '\0';
            char *after = split + strlen("<|content_text|>");
            strip_special_tags(dec);
            strip_special_tags(after);
            if (dec[0]) {
                if (st->section == 0) append_text(st->thinking, &st->think_len, MAX_TEXT, dec, strlen(dec));
                else append_text(st->answer, &st->ans_len, MAX_TEXT, dec, strlen(dec));
            }
            st->section = 1;
            if (after[0]) append_text(st->answer, &st->ans_len, MAX_TEXT, after, strlen(after));
            return;
        }
        strip_special_tags(dec);
        dn = strlen(dec);
        if (dn == 0) return;
        if (st->section == 0) {
            append_text(st->thinking, &st->think_len, MAX_TEXT, dec, dn);
        } else {
            append_text(st->answer, &st->ans_len, MAX_TEXT, dec, dn);
        }
    }
}

static int wrap_text(const char *src, int width, char lines[MAX_LINES][140]) {
    int nlines = 0;
    const char *p = src;
    if (width > 136) width = 136;
    if (width < 20) width = 20;
    while (*p && nlines < MAX_LINES) {
        const char *nl = strchr(p, '\n');
        int seg = nl ? (int)(nl - p) : (int)strlen(p);
        if (seg == 0) {
            lines[nlines++][0] = '\0';
            p = nl ? nl + 1 : p;
            continue;
        }
        int off = 0;
        while (off < seg && nlines < MAX_LINES) {
            int rem = seg - off;
            int take = rem > width ? width : rem;
            if (rem > width) {
                int sp = take;
                while (sp > width / 2 && p[off + sp - 1] != ' ') sp--;
                if (p[off + sp - 1] == ' ') take = sp;
            }
            memcpy(lines[nlines], p + off, (size_t)take);
            lines[nlines][take] = '\0';
            nlines++;
            off += take;
            while (off < seg && p[off] == ' ') off++;
        }
        p = nl ? nl + 1 : p + seg;
    }
    return nlines;
}

static void print_rule(const char *l, const char *m, const char *r, int inner_w) {
    printf("\x1b[1;35m%s", l);
    for (int i = 0; i < inner_w; ++i) fputs(m, stdout);
    printf("%s\x1b[0m\x1b[K\n", r);
}

static void print_row(const char *color, const char *text, int inner_w) {
    int pad_w = inner_w - 2;
    if (pad_w < 10) pad_w = 10;
    printf("\x1b[1;35m║\x1b[0m %s%-*.*s\x1b[0m \x1b[1;35m║\x1b[0m\x1b[K\n", color, pad_w, pad_w, text);
}

static void render(const ThoughtState *st, const char *path, int paused, int spin_idx) {
    static char tlines[MAX_LINES][140];
    static char alines[MAX_LINES][140];
    static const char *spin[10] = {"⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"};

    struct winsize ws;
    int cols = 100, rows = 33;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col >= 70 && ws.ws_row >= 22) {
        cols = ws.ws_col;
        rows = ws.ws_row;
    }
    int inner_w = cols - 2;
    if (inner_w > 136) inner_w = 136;
    if (inner_w < 68) inner_w = 68;
    int text_w = inner_w - 2;

    int ans_rows = 6;
    int think_rows = rows - 11 - ans_rows;
    if (think_rows < 6) think_rows = 6;

    int nt = wrap_text(st->thinking, text_w, tlines);
    int na = wrap_text(st->answer, text_w, alines);
    int max_scroll = nt > think_rows ? nt - think_rows : 0;
    int sc = st->scroll_up;
    if (sc > max_scroll) sc = max_scroll;
    if (sc < 0) sc = 0;
    int t_start = max_scroll - sc;
    int a_start = na > ans_rows ? na - ans_rows : 0;

    int streaming = (st->header[0] && !st->verdict[0] && !paused);
    char row[256];
    printf("\x1b[H");
    print_rule("╔", "═", "╗", inner_w);
    snprintf(row, sizeof(row), "OMP <-> RSI LIVE META-REASONING [Slot 1 GPU] [%s %-6s] %4d/4096 | %s",
             streaming ? spin[spin_idx % 10] : "*",
             paused ? "PAUSED" : (streaming ? "LIVE" : "IDLE"),
             st->tok_count,
             st->section == 0 ? "THINKING" : "SYNTHESIS");
    print_row("\x1b[1;37m", row, inner_w);
    snprintf(row, sizeof(row), "%s", st->header[0] ? st->header : "Standing by for next OMP turn on Slot 0 (:8200)...");
    print_row("\x1b[1;33m", row, inner_w);
    snprintf(row, sizeof(row), "OMP Context: %s", st->prompt_ctx[0] ? st->prompt_ctx : "(send any prompt in omp-rsi-llama)");
    print_row("\x1b[0;37m", row, inner_w);
    print_rule("╠", "═", "╣", inner_w);
    snprintf(row, sizeof(row), "RSI INTERNAL REASONING (auditing OMP's reasoning live%s)",
             sc > 0 ? " -- SCROLLED" : ", auto-scrolling");
    print_row("\x1b[1;36m", row, inner_w);
    for (int i = 0; i < think_rows; ++i) {
        const char *ln = (t_start + i < nt) ? tlines[t_start + i] : "";
        print_row("\x1b[0;37m", ln, inner_w);
    }
    print_rule("╠", "═", "╣", inner_w);
    print_row("\x1b[1;32m", "FINAL META-SYNTHESIS OUTPUT (<|content_text|>)", inner_w);
    for (int i = 0; i < ans_rows; ++i) {
        const char *ln = (a_start + i < na) ? alines[a_start + i] : "";
        print_row("\x1b[1;32m", ln, inner_w);
    }
    print_rule("╠", "═", "╣", inner_w);
    snprintf(row, sizeof(row), "VERDICT: %s", st->verdict[0] ? st->verdict : (streaming ? "(streaming live from GPU Slot 1 :8200...)" : "(waiting for OMP turn)"));
    print_row("\x1b[1;33m", row, inner_w);
    print_rule("╚", "═", "╝", inner_w);
    printf(" Keys: [q] quit  [p] pause  [k/j] scroll  [g] bottom  |  %s\x1b[K\x1b[J", path);
    fflush(stdout);
}

int main(int argc, char **argv) {
    const char *path = "/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi/runs/live/live_thought.stream";
    int oneshot = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--oneshot") == 0) oneshot = 1;
        else if (strcmp(argv[i], "--stream") == 0 && i + 1 < argc) path = argv[++i];
        else path = argv[i];
    }

    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);
    signal(SIGWINCH, on_sig);
    if (!oneshot) enable_raw();

    static ThoughtState st;
    memset(&st, 0, sizeof(st));

    FILE *fp = NULL;
    long offset = 0;
    int paused = 0;
    char line[2048];
    int dirty = 1;
    int spin_idx = 0;

    while (!g_stop) {
        if (g_resized) { g_resized = 0; printf("\x1b[2J\x1b[H"); dirty = 1; }
        if (!fp) {
            fp = fopen(path, "r");
            if (fp && offset > 0) fseek(fp, offset, SEEK_SET);
        }
        if (fp && !paused) {
            struct stat sb;
            if (fstat(fileno(fp), &sb) == 0 && (long)sb.st_size < offset) {
                rewind(fp);
                offset = 0;
                memset(&st, 0, sizeof(st));
                dirty = 1;
            }
            clearerr(fp);
            while (fgets(line, sizeof(line), fp)) {
                ingest_stream_line(&st, line);
                offset = ftell(fp);
                dirty = 1;
            }
        }
        if (dirty || (st.header[0] && !st.verdict[0] && !paused)) {
            render(&st, path, paused, spin_idx++);
            dirty = 0;
        }
        if (oneshot) break;

        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(STDIN_FILENO, &fds);
        struct timeval tv = {0, 100000};
        if (select(STDIN_FILENO + 1, &fds, NULL, NULL, &tv) > 0) {
            char ch = 0;
            if (read(STDIN_FILENO, &ch, 1) == 1) {
                if (ch == 'q' || ch == 'Q') break;
                if (ch == 'p' || ch == 'P') { paused = !paused; dirty = 1; }
                if (ch == 'k' || ch == 'K') { st.scroll_up += 3; dirty = 1; }
                if (ch == 'j' || ch == 'J') { st.scroll_up = st.scroll_up > 3 ? st.scroll_up - 3 : 0; dirty = 1; }
                if (ch == 'g' || ch == 'G') { st.scroll_up = 0; dirty = 1; }
                if (ch == 'r' || ch == 'R') { printf("\x1b[2J\x1b[H"); dirty = 1; }
            }
        }
    }
    if (fp) fclose(fp);
    restore_term();
    return 0;
}
