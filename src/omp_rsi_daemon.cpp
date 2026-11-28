// src/omp_rsi_daemon.cpp
// Single-Model Live-Weight-Editing Inter-Turn OMP-Reasoning-Cache RSI Daemon
// Pure C++17 + POSIX sockets + nlohmann/json (ZERO Python, ZERO second model load!)
//
// Unified Single-Server Architecture (:8200, 250K Unified Q4_0 KV Cache, --parallel 2):
//   - Slot 0 (OMP live session): serves user's OMP session with up to ~250K persistent Q4_0 KV cache.
//   - Slot 1 (RSI inter-turn engine): runs at full GPU speed on the EXACT SAME live model!
//     1) Arms synchronized inter-turn barrier on :8200 (600s fail-safe ceiling, disarmed on exit)
//     2) Polls POST :8200/rsi {"op":"poll_turn"} every 100ms -> captures EVERY completed OMP turn
//     3) Detects real tool/build errors + user corrections from OMP's KV cache
//     4) Streams 2 counterfactual Meta-Reasoning critiques (up to 4,096 tok) on Slot 1 (id_slot=1)
//     5) Runs swap-invariant pairwise correctness judge (Pass 1 vs Pass 2 AND RSI vs OMP Original)
//     6) Whenever a verified improvement is found, runs strictly monotonic antithetic
//        ZO-Regret-GSPO + RePO + RMFT DIRECTLY on the live running model's 156 editable F32
//        loop-control tensors (108.42 MiB) in VRAM (Slot 0 parked idle at barrier!)
//     7) Audits all 48 frozen MoE experts (FNV-1a checksum = 0% drift) + greedy candidate gate
//     8) On strict acceptance: commits live IN-PLACE IN VRAM (POST :8200/rsi {"op":"commit"}) +
//        saves RSIDLT01 backup -> OMP's VERY NEXT TURN immediately executes on the edited weights!
//     9) Calls turn_done -> frees Slot 1 KV cells back to the 250K pool & releases OMP Slot 0!

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using json = nlohmann::json;

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

namespace {

static inline bool j_has(const json & j, const char * k) {
    return j.is_object() && j.contains(k) && !j[k].is_null();
}
template <typename T>
static inline T jval(const json & j, const char * k, const T & def) {
    if (!j_has(j, k)) return def;
    try { return j[k].get<T>(); } catch (...) { return def; }
}

// ============================================================================
// 1. Minimal Zero-Dependency Loopback HTTP/1.x + SSE Client (POSIX sockets)
// ============================================================================
struct HttpClient {
    std::string host = "127.0.0.1";
    int port = 8200;

    bool post_json(const std::string & path, const json & body, json & out, int timeout_s = 300) const {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return false;

        struct timeval tv;
        tv.tv_sec = timeout_s;
        tv.tv_usec = 0;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

        if (::connect(fd, (sockaddr *)&addr, sizeof(addr)) != 0) {
            ::close(fd);
            return false;
        }

        std::string payload = body.dump();
        std::string req = "POST " + path + " HTTP/1.1\r\n"
                          "Host: " + host + ":" + std::to_string(port) + "\r\n"
                          "Content-Type: application/json\r\n"
                          "Connection: close\r\n"
                          "Content-Length: " + std::to_string(payload.size()) + "\r\n\r\n" +
                          payload;

        size_t sent = 0;
        while (sent < req.size()) {
            ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
            if (n <= 0) { ::close(fd); return false; }
            sent += (size_t)n;
        }

        std::string resp;
        char buf[16384];
        for (;;) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            resp.append(buf, (size_t)n);
        }
        ::close(fd);

        size_t sep = resp.find("\r\n\r\n");
        if (sep == std::string::npos) return false;
        std::string hdr = resp.substr(0, sep);
        std::string body_str = resp.substr(sep + 4);

        if (hdr.find("Transfer-Encoding: chunked") != std::string::npos ||
            hdr.find("transfer-encoding: chunked") != std::string::npos) {
            std::string decoded;
            size_t pos = 0;
            while (pos < body_str.size()) {
                size_t crlf = body_str.find("\r\n", pos);
                if (crlf == std::string::npos) break;
                size_t csz = std::strtoul(body_str.substr(pos, crlf - pos).c_str(), nullptr, 16);
                if (csz == 0) break;
                pos = crlf + 2;
                if (pos + csz > body_str.size()) break;
                decoded.append(body_str, pos, csz);
                pos += csz + 2;
            }
            body_str = std::move(decoded);
        }

        try {
            out = json::parse(body_str);
            return true;
        } catch (...) {
            return false;
        }
    }

    bool post_sse(const std::string & path, const json & body, const std::function<void(const json &)> & on_event, int timeout_s = 1200) const {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return false;

        struct timeval tv;
        tv.tv_sec = timeout_s;
        tv.tv_usec = 0;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

        if (::connect(fd, (sockaddr *)&addr, sizeof(addr)) != 0) {
            ::close(fd);
            return false;
        }

        std::string payload = body.dump();
        std::string req = "POST " + path + " HTTP/1.0\r\n"
                          "Host: " + host + ":" + std::to_string(port) + "\r\n"
                          "Content-Type: application/json\r\n"
                          "Accept: text/event-stream\r\n"
                          "Connection: close\r\n"
                          "Content-Length: " + std::to_string(payload.size()) + "\r\n\r\n" +
                          payload;

        size_t sent = 0;
        while (sent < req.size()) {
            ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
            if (n <= 0) { ::close(fd); return false; }
            sent += (size_t)n;
        }

        std::string buf_acc;
        bool headers_done = false;
        bool got_any = false;
        char buf[4096];
        for (;;) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            buf_acc.append(buf, (size_t)n);
            if (!headers_done) {
                size_t sep = buf_acc.find("\r\n\r\n");
                if (sep == std::string::npos) continue;
                buf_acc.erase(0, sep + 4);
                headers_done = true;
            }
            size_t nl = 0;
            while ((nl = buf_acc.find('\n')) != std::string::npos) {
                std::string line = buf_acc.substr(0, nl);
                buf_acc.erase(0, nl + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.rfind("data: ", 0) == 0) {
                    std::string jstr = line.substr(6);
                    if (jstr == "[DONE]") continue;
                    try {
                        json ev = json::parse(jstr);
                        got_any = true;
                        on_event(ev);
                    } catch (...) {}
                }
            }
        }
        ::close(fd);
        return got_any;
    }
};

// ============================================================================
// 2. Live Telemetry & Live Thought Stream Writers (Monitor + Reasoning TUIs)
// ============================================================================
struct LiveTelemetry {
    FILE * fp = nullptr;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

    bool open(const std::string & path) {
        fp = std::fopen(path.c_str(), "a");
        return fp != nullptr;
    }
    double elapsed_s() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    void emit(const json & obj) {
        if (!fp) return;
        json j = obj;
        j["t"] = std::round(elapsed_s() * 1000.0) / 1000.0;
        std::string s = j.dump();
        std::fwrite(s.data(), 1, s.size(), fp);
        std::fputc('\n', fp);
        std::fflush(fp);
    }
    void close() { if (fp) { std::fclose(fp); fp = nullptr; } }
};

struct ThoughtStream {
    FILE * fp = nullptr;
    bool open(const std::string & path) {
        fp = std::fopen(path.c_str(), "a");
        return fp != nullptr;
    }
    void start_item(const std::string & hdr, const std::string & prob) {
        if (!fp) return;
        std::string p1 = prob;
        std::replace(p1.begin(), p1.end(), '\n', ' ');
        if (p1.size() > 380) p1 = p1.substr(0, 380) + "...";
        std::fprintf(fp, "@@START|%s\n@@PROB|%s\n", hdr.c_str(), p1.c_str());
        std::fflush(fp);
    }
    void emit_text(const std::string & text) {
        if (!fp || text.empty()) return;
        size_t pos = 0;
        while (pos < text.size()) {
            size_t len = std::min<size_t>(64, text.size() - pos);
            std::fputs("@@TOK|", fp);
            for (size_t i = 0; i < len; ++i) {
                char c = text[pos + i];
                if (c == '\n') std::fputs("\\n", fp);
                else if (c == '\\') std::fputs("\\\\", fp);
                else if (c != '\r') std::fputc(c, fp);
            }
            std::fputc('\n', fp);
            pos += len;
        }
        std::fflush(fp);
    }
    void emit_verdict(const std::string & v) {
        if (!fp) return;
        std::fprintf(fp, "@@VERDICT|%s\n", v.c_str());
        std::fflush(fp);
    }
    void close() { if (fp) { std::fclose(fp); fp = nullptr; } }
};

// ============================================================================
// 3. OMP Reasoning-Cache Extraction, Mistake Detector & Meta-Reasoning Scorer
// ============================================================================
static void erase_all(std::string & s, const std::string & sub) {
    size_t pos = 0;
    while ((pos = s.find(sub, pos)) != std::string::npos) s.erase(pos, sub.size());
}

static std::string trim_ws(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) a++;
    while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

static std::string to_lower_ascii(std::string s) {
    for (char & c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static bool detect_rep(const std::string & text, size_t ng = 8, int min_rep = 5) {
    std::vector<uint64_t> wh;
    size_t i = 0, n = text.size();
    while (i < n) {
        while (i < n && std::isspace((unsigned char)text[i])) i++;
        if (i >= n) break;
        size_t j = i;
        while (j < n && !std::isspace((unsigned char)text[j])) j++;
        uint64_t h = 14695981039346656037ULL;
        for (size_t k = i; k < j; ++k) { h ^= (uint8_t)text[k]; h *= 1099511628211ULL; }
        wh.push_back(h);
        i = j;
    }
    if (wh.size() < ng * (size_t)min_rep) return false;
    std::unordered_map<uint64_t, int> cnt;
    for (size_t k = 0; k + ng <= wh.size(); ++k) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t t = 0; t < ng; ++t) h ^= wh[k + t] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        if (++cnt[h] >= min_rep) return true;
    }
    return false;
}

static void extract_last_stage_parts(
    const std::string & raw,
    std::string & user_out,
    std::string & think_out,
    std::string & ans_out
) {
    user_out.clear(); think_out.clear(); ans_out.clear();
    size_t u_pos = raw.rfind("<|message_user|>");
    size_t m_pos = raw.rfind("<|message_model|>");
    if (u_pos != std::string::npos) {
        size_t uc = raw.find("<|content_text|>", u_pos);
        size_t ue = raw.find("<|end_message|>", u_pos);
        if (uc != std::string::npos) {
            size_t s = uc + std::strlen("<|content_text|>");
            size_t e = (ue != std::string::npos && ue > s) ? ue : raw.size();
            user_out = trim_ws(raw.substr(s, e - s));
        }
    }
    size_t th = raw.rfind("<|content_thinking|>");
    if (th != std::string::npos) {
        size_t s = th + std::strlen("<|content_thinking|>");
        size_t e1 = raw.find("<|end_message|>", s);
        size_t e2 = raw.find("<|content_text|>", s);
        size_t e = std::min(e1 == std::string::npos ? raw.size() : e1,
                            e2 == std::string::npos ? raw.size() : e2);
        think_out = trim_ws(raw.substr(s, e - s));
    }
    size_t tx = (m_pos != std::string::npos) ? raw.find("<|content_text|>", m_pos) : raw.rfind("<|content_text|>");
    if (tx != std::string::npos) {
        size_t s = tx + std::strlen("<|content_text|>");
        size_t e = raw.find("<|end_message|>", s);
        if (e == std::string::npos) e = raw.size();
        ans_out = trim_ws(raw.substr(s, e - s));
    }
    const char * drop[] = {"<|end_message|>", "<|content_model_end_sampling|>", "<|message_end|>", "<|endoftext|>"};
    for (const char * d : drop) { erase_all(think_out, d); erase_all(ans_out, d); }
    if (think_out.size() > 2000) think_out = think_out.substr(think_out.size() - 2000);
    if (ans_out.size() > 900) ans_out = ans_out.substr(0, 900);
    if (user_out.size() > 1000) user_out = user_out.substr(user_out.size() - 1000);
}

struct MistakeSignal {
    bool detected = false;
    bool tool_fail = false;
    bool user_corr = false;
    std::string summary;
};

static MistakeSignal detect_omp_mistake_signal(const std::string & tail_txt, const std::string & user_prompt) {
    MistakeSignal ms;
    std::string low_tail = to_lower_ascii(tail_txt);
    std::string low_user = to_lower_ascii(user_prompt);

    const char * tool_errs[] = {
        "command exited with code 1", "command exited with code 2", "exit status 1",
        "exit code 1", "error:", "undefined reference", "segmentation fault",
        "assertion failed", "traceback (most recent", "syntaxerror", "typeerror",
        "compilation failed", "failed:", "panic:", "cudamalloc failed"
    };
    for (const char * pat : tool_errs) {
        if (low_tail.find(pat) != std::string::npos) {
            ms.tool_fail = true;
            ms.summary = std::string("tool/build error matched '") + pat + "'";
            break;
        }
    }

    const char * user_corrs[] = {
        "wrong", "incorrect", "crashed", "broken", "doesn't work", "didn't work",
        "not working", "stopped", "still fail", "fix ", "mistake", "failed", "bug"
    };
    for (const char * pat : user_corrs) {
        if (low_user.find(pat) != std::string::npos) {
            ms.user_corr = true;
            if (!ms.summary.empty()) ms.summary += " + ";
            ms.summary += std::string("user correction '") + pat + "'";
            break;
        }
    }
    ms.detected = ms.tool_fail || ms.user_corr;
    if (ms.summary.empty()) ms.summary = "normal turn (self-audit)";
    return ms;
}

static std::string fmt_meta_reasoning_prompt(
    const std::string & user_prompt,
    const std::string & prev_reasoning,
    const std::string & prev_answer,
    const MistakeSignal & ms,
    const std::string & effort
) {
    std::string inst = ms.detected
        ? ("MISTAKE SIGNAL DETECTED (" + ms.summary + "). "
           "Diagnose the EXACT root cause of the error or failure in OMP's prior reasoning trace, "
           "explain what must change so this mistake does not recur, and produce a strictly verified, corrected solution.")
        : "Audit OMP's live reasoning trace step-by-step. Verify factual/technical accuracy, catch any logical gap, "
          "hidden assumption, or wasted loop, then synthesize a strictly cleaner, verified reasoning trace and final answer.";
    return "<|message_system|><|content_text|>Thinking effort level: " + effort +
           "<|end_message|><|message_user|><|content_text|>" + inst +
           "\n\n[OMP Prompt Context]\n" + (user_prompt.empty() ? "(live OMP KV tail)" : user_prompt) +
           "\n\n[Prior Reasoning Trace]\n" + (prev_reasoning.empty() ? "(none captured)" : prev_reasoning) +
           "\n\n[Prior Final Output]\n" + (prev_answer.empty() ? "(none)" : prev_answer) +
           "<|end_message|>";
}

static std::string fmt_loop3_synthesis_prompt(
    const std::string & user_prompt,
    const std::string & omp_think,
    const std::string & omp_ans,
    const std::string & l1_think,
    const std::string & l1_ans,
    const std::string & l2_think,
    const std::string & l2_ans,
    const MistakeSignal & ms,
    const std::string & effort
) {
    auto clip = [](const std::string & s, size_t mx) {
        return s.size() > mx ? s.substr(0, mx) + "..." : s;
    };
    return "<|message_system|><|content_text|>Thinking effort level: " + effort +
           "<|end_message|><|message_user|><|content_text|>"
           "LOOP-3 RECURSIVE SELF-IMPROVEMENT SYNTHESIS" +
           std::string(ms.detected ? (" (MISTAKE: " + ms.summary + ")") : "") +
           ". Compare OMP's original reasoning with Loop-1 and Loop-2 critiques below. "
           "Identify what BOTH prior loops missed or got right, eliminate every flaw, "
           "and synthesize ONE strictly superior, verified reasoning trace and final answer."
           "\n\n[OMP Prompt]\n" + clip(user_prompt.empty() ? "(live OMP KV tail)" : user_prompt, 700) +
           "\n\n[OMP Original]\n" + clip(omp_think.empty() ? omp_ans : (omp_think + "\n" + omp_ans), 600) +
           "\n\n[Loop 1 Audit]\n" + clip(l1_think + "\n" + l1_ans, 900) +
           "\n\n[Loop 2 Counterfactual]\n" + clip(l2_think + "\n" + l2_ans, 900) +
           "<|end_message|>";
}

static char parse_ab_choice(const std::string & raw) {
    std::string s = raw;
    size_t tx = s.rfind("<|content_text|>");
    if (tx != std::string::npos) s = s.substr(tx + std::strlen("<|content_text|>"));
    size_t bx = s.rfind("\\boxed{");
    if (bx != std::string::npos) {
        size_t i = bx + 7;
        while (i < s.size() && std::isspace((unsigned char)s[i])) i++;
        if (i < s.size()) {
            char c = (char)std::toupper((unsigned char)s[i]);
            if (c == 'A' || c == 'B') return c;
            if (c == 'T') return 'T';
        }
    }
    std::string up;
    for (char c : s) up.push_back((char)std::toupper((unsigned char)c));
    if (up.find("WINNER: A") != std::string::npos || up.find("BETTER: A") != std::string::npos) return 'A';
    if (up.find("WINNER: B") != std::string::npos || up.find("BETTER: B") != std::string::npos) return 'B';
    return 'T';
}

struct MetaGrade {
    bool completed = false;
    bool repetition = false;
    bool clean = false;
    double reward = 0.0;
    double regret_pen = 1.0;
    std::string think;
    std::string ans;
    std::string tag;
};

static MetaGrade grade_meta_reasoning(const std::string & raw, const std::string & prev_think, size_t n_gen, int max_new) {
    MetaGrade g;
    std::string u_unused;
    extract_last_stage_parts(raw, u_unused, g.think, g.ans);
    g.repetition = detect_rep(raw);
    bool has_split = (raw.find("<|content_text|>") != std::string::npos);
    g.completed = has_split && !g.ans.empty() && n_gen < (size_t)max_new;
    bool has_thought = (g.think.size() >= 24);
    bool not_verbatim = (prev_think.empty() || g.think != prev_think);
    g.clean = g.completed && !g.repetition && has_thought && not_verbatim;

    double eff = 1.0 - std::min(1.0, (double)n_gen / (double)std::max(1, max_new));
    double substance = has_thought ? std::min(0.20, (double)g.think.size() / 1200.0 * 0.20) : 0.0;
    double ans_bonus = (g.ans.size() >= 12) ? 0.15 : 0.0;
    double rew = (g.clean ? 0.65 : (g.completed ? 0.35 : 0.0))
               + substance + ans_bonus + 0.15 * eff
               - (g.repetition ? 0.60 : 0.0)
               - (!g.completed ? 0.30 : 0.0)
               - (!not_verbatim ? 0.25 : 0.0);
    g.reward = rew;
    g.regret_pen = std::max(0.0, 1.15 - rew);
    g.tag = g.clean ? "META-OK" : (g.repetition ? "LOOPED" : (g.completed ? "SHALLOW" : "TRUNC"));
    return g;
}

// ============================================================================
// 4. Single-Server (:8200) Slot-1 RSI Driver & In-VRAM Antithetic ZO-Regret-GSPO
// ============================================================================
struct Config {
    std::string host     = "127.0.0.1";
    int port             = 8200; // Single unified GPU server (Slot 0 = OMP 250K KV, Slot 1 = RSI!)
    int rsi_slot         = 1;
    std::string work_dir       = "/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi/runs/live";
    std::string mirror_gguf    = "/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi/models/Inkblot-2-mini-Q4_0.rsi-live.gguf";
    std::string apply_delta    = "/media/1TB-NVMe/RSI-Inkling/inkling-omp-rsi/bin/gguf-apply-delta";
    std::string scope          = "all";
    std::string effort   = "0.2";
    int max_gens         = 0;
    int rollouts         = 2;
    int max_new_tokens   = 4096;
    int zo_steps         = 3;
    double zo_eps        = 2.0e-3;
    double zo_lr         = 3.0e-3;
    double max_rel       = 0.05;
    uint64_t seed        = 42;
};

struct OmpTrace {
    std::string kv_hash;
    int n_kv = 0;
    std::string user_prompt;
    std::string omp_think;
    std::string omp_ans;
    MistakeSignal mistake;
};

struct Rollout {
    std::string id;
    std::vector<int32_t> full_tokens;
    int32_t prompt_len = 0;
    double old_lp = -1.0;
    double reward = 0.0;
    double regret = 0.0;
    double advantage = 0.0;
    double tok_s = 0.0;
    bool win = false;
    bool rmft = false;
    bool completed = false;
    bool repetition = false;
    std::string think;
    std::string ans;
    std::string tag;
};

struct FrontierGroup {
    std::string id;
    std::vector<Rollout> items;
    std::vector<std::pair<size_t, size_t>> repo_pairs;
    double mean_regret = 0.0;
};

static bool tokenize_prompt(const HttpClient & hc, const std::string & prompt, std::vector<int32_t> & out_toks) {
    json resp;
    if (!hc.post_json("/tokenize", json{{"content", prompt}, {"add_special", false}, {"parse_special", true}}, resp, 30)) return false;
    if (!resp.contains("tokens") || !resp["tokens"].is_array()) return false;
    out_toks.clear();
    for (const auto & v : resp["tokens"]) out_toks.push_back(v.get<int32_t>());
    return !out_toks.empty();
}

static bool generate_on_slot1(
    const HttpClient & hc,
    int rsi_slot,
    const std::vector<int32_t> & prompt_toks,
    int max_new,
    double temp,
    uint64_t seed,
    bool cache_prompt,
    ThoughtStream * tstream,
    std::vector<int32_t> & out_gen_toks,
    std::string & out_text,
    double & out_tok_s
) {
    json req = {
        {"prompt", prompt_toks},
        {"id_slot", rsi_slot},
        {"n_predict", max_new},
        {"temperature", temp},
        {"top_p", 0.95},
        {"seed", (int64_t)(seed & 0x7fffffffULL)},
        {"cache_prompt", cache_prompt},
        {"return_tokens", true},
        {"stream", true},
    };
    out_text.clear();
    out_gen_toks.clear();
    out_tok_s = 0.0;
    bool ok = hc.post_sse("/completion", req, [&](const json & ev) {
        if (ev.contains("content") && ev["content"].is_string()) {
            std::string piece = ev["content"].get<std::string>();
            if (!piece.empty()) {
                out_text += piece;
                if (tstream) tstream->emit_text(piece);
            }
        }
        if (ev.contains("tokens") && ev["tokens"].is_array()) {
            for (const auto & t : ev["tokens"]) out_gen_toks.push_back(t.get<int32_t>());
        }
        if (ev.is_object() && ev.contains("timings") && ev["timings"].is_object()) {
            double ps = jval<double>(ev["timings"], "predicted_per_second", 0.0);
            if (ps > 0.0) out_tok_s = ps;
        }
    }, 1200);
    if (!ok) return false;
    if (out_gen_toks.empty() && !out_text.empty()) {
        tokenize_prompt(hc, out_text, out_gen_toks);
    }
    return true;
}

static bool score_lp_slot1(const HttpClient & hc, int rsi_slot, const std::vector<int32_t> & full_toks, int32_t p_len, double & out_lp) {
    for (int tries = 0; tries < 40 && !g_stop; ++tries) {
        json resp;
        if (!hc.post_json("/rsi", json{{"op", "score_logprob"}, {"id_slot", rsi_slot}, {"tokens", full_toks}, {"prompt_len", p_len}}, resp, 300)) {
            return false;
        }
        if (resp.value("busy", false)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            continue;
        }
        if (!resp.value("ok", false)) return false;
        out_lp = resp.value("avg_logprob", -20.0);
        return true;
    }
    return false;
}

static bool eval_frontier_loss(const HttpClient & hc, int rsi_slot, const std::vector<FrontierGroup> & frontier, double & out_loss) {
    double sum_gspo = 0.0, sum_repo = 0.0, sum_rmft = 0.0;
    int n_it = 0, n_pr = 0, n_rm = 0;
    for (const auto & grp : frontier) {
        std::vector<double> cur_lps(grp.items.size(), -20.0);
        for (size_t i = 0; i < grp.items.size(); ++i) {
            const auto & it = grp.items[i];
            if (!score_lp_slot1(hc, rsi_slot, it.full_tokens, it.prompt_len, cur_lps[i])) return false;
            double log_r = std::clamp(cur_lps[i] - it.old_lp, -4.0, 4.0);
            double ratio = std::exp(log_r);
            double clipped = std::clamp(ratio, 0.80, 1.28);
            sum_gspo += -std::min(ratio * it.advantage, clipped * it.advantage);
            n_it++;
            if (it.rmft) { sum_rmft += -cur_lps[i]; n_rm++; }
        }
        for (const auto & pr : grp.repo_pairs) {
            double dw = cur_lps[pr.first] - grp.items[pr.first].old_lp;
            double dl = cur_lps[pr.second] - grp.items[pr.second].old_lp;
            double z = -(dw - dl);
            sum_repo += (z > 20.0) ? z : std::log1p(std::exp(z));
            n_pr++;
        }
    }
    double lg = n_it > 0 ? sum_gspo / n_it : 0.0;
    double lr = n_pr > 0 ? sum_repo / n_pr : 0.0;
    double lm = n_rm > 0 ? sum_rmft / n_rm : 0.0;
    out_loss = lg + 0.35 * lr + 0.10 * lm;
    return true;
}

static int judge_pairwise_swap_invariant(
    const HttpClient & hc,
    int rsi_slot,
    const OmpTrace & tr,
    const std::string & cand_a_think,
    const std::string & cand_a_ans,
    const std::string & cand_b_think,
    const std::string & cand_b_ans,
    uint64_t seed
) {
    auto run_one = [&](const std::string & t1, const std::string & a1, const std::string & t2, const std::string & a2, uint64_t s) -> char {
        std::string s1 = (t1.size() > 700 ? t1.substr(0, 700) : t1) + "\nOutput: " + (a1.size() > 400 ? a1.substr(0, 400) : a1);
        std::string s2 = (t2.size() > 700 ? t2.substr(0, 700) : t2) + "\nOutput: " + (a2.size() > 400 ? a2.substr(0, 400) : a2);
        std::string prompt =
            "<|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|>"
            "<|message_user|><|content_text|>"
            "You are a strict technical correctness verifier. Compare Critique A and Critique B of the task below. "
            "Pick whichever critique is MORE factually accurate, catches real errors/edge cases, and produces the more correct answer. "
            "Put ONLY \\boxed{A}, \\boxed{B}, or \\boxed{TIE} as your final answer.\n\n"
            "[Task]\n" + (tr.user_prompt.size() > 500 ? tr.user_prompt.substr(0, 500) : tr.user_prompt) +
            "\n\n[Mistake Context]\n" + tr.mistake.summary +
            "\n\n[Critique A]\n" + s1 +
            "\n\n[Critique B]\n" + s2 + "<|end_message|>";
        std::vector<int32_t> ptoks, gtoks;
        if (!tokenize_prompt(hc, prompt, ptoks)) return 'T';
        std::string raw;
        double ts = 0.0;
        if (!generate_on_slot1(hc, rsi_slot, ptoks, 128, 0.0, s, false, nullptr, gtoks, raw, ts)) return 'T';
        return parse_ab_choice(raw);
    };
    char c_ab = run_one(cand_a_think, cand_a_ans, cand_b_think, cand_b_ans, seed);
    char c_ba = run_one(cand_b_think, cand_b_ans, cand_a_think, cand_a_ans, seed + 1);
    if (c_ab == 'A' && c_ba == 'B') return +1;
    if (c_ab == 'B' && c_ba == 'A') return -1;
    return 0;
}

struct GateResult {
    int ok = 0, comp = 0, rep = 0, n = 0;
    double mean_regret = 0.0;
    double rep_pct = 0.0;
};

static bool eval_omp_cache_gate(
    const HttpClient & hc,
    const OmpTrace & tr,
    const Config & cfg,
    const std::string & tag,
    LiveTelemetry & telem,
    ThoughtStream & tstream,
    GateResult & out,
    std::string * out_think = nullptr,
    std::string * out_ans = nullptr
) {
    out = GateResult{};
    out.n = 1;
    std::string mp = fmt_meta_reasoning_prompt(tr.user_prompt, tr.omp_think, tr.omp_ans, tr.mistake, cfg.effort);
    std::vector<int32_t> ptoks, gtoks;
    if (!tokenize_prompt(hc, mp, ptoks)) return false;
    std::string raw;
    double tok_s = 0.0;
    std::string tid = "omp_" + std::to_string(tr.n_kv);
    tstream.start_item("GATE [" + tag + " | Single-Model GPU Slot 1] " + tid, tr.user_prompt);
    if (!generate_on_slot1(hc, cfg.rsi_slot, ptoks, cfg.max_new_tokens, 0.0, cfg.seed + 2000, true, &tstream, gtoks, raw, tok_s)) return false;
    MetaGrade mg = grade_meta_reasoning(raw, tr.omp_think, gtoks.size(), cfg.max_new_tokens);
    if (out_think) *out_think = mg.think;
    if (out_ans) *out_ans = mg.ans;
    out.mean_regret = mg.regret_pen;
    out.ok = mg.clean ? 1 : 0;
    out.comp = mg.completed ? 1 : 0;
    out.rep = mg.repetition ? 1 : 0;
    out.rep_pct = mg.repetition ? 100.0 : 0.0;
    char vb[256];
    std::snprintf(vb, sizeof(vb), "%s | reward=%.3f pen=%.3f | %zu tok @ %.1f tok/s (GPU Slot 1)",
                  mg.tag.c_str(), mg.reward, mg.regret_pen, gtoks.size(), tok_s);
    tstream.emit_verdict(vb);
    telem.emit({
        {"ev", "gate_item"}, {"tag", tag}, {"regime", "GPU"}, {"id", tid},
        {"win", mg.clean ? 1 : 0}, {"comp", mg.completed ? 1 : 0}, {"rep", mg.repetition ? 1 : 0},
        {"tok", gtoks.size()}, {"tok_s", tok_s}, {"pred", mg.tag}, {"gold", "META-OK"}, {"regret", mg.regret_pen}
    });
    return !g_stop;
}

} // namespace

int main(int argc, char ** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--port" || a == "--omp-port") cfg.port = std::atoi(need().c_str());
        else if (a == "--rsi-slot") cfg.rsi_slot = std::atoi(need().c_str());
        else if (a == "--work-dir") cfg.work_dir = need();
        else if (a == "--mirror-gguf") cfg.mirror_gguf = need();
        else if (a == "--apply-delta-bin") cfg.apply_delta = need();
        else if (a == "--scope") cfg.scope = need();
        else if (a == "--effort") cfg.effort = need();
        else if (a == "--max-gens") cfg.max_gens = std::atoi(need().c_str());
        else if (a == "--rollouts") cfg.rollouts = std::atoi(need().c_str());
        else if (a == "--max-new-tokens") cfg.max_new_tokens = std::atoi(need().c_str());
        else if (a == "--zo-steps") cfg.zo_steps = std::atoi(need().c_str());
        else if (a == "--zo-eps") cfg.zo_eps = std::strtod(need().c_str(), nullptr);
        else if (a == "--zo-lr") cfg.zo_lr = std::strtod(need().c_str(), nullptr);
        else if (a == "--seed") cfg.seed = std::strtoull(need().c_str(), nullptr, 10);
    }

    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);

    HttpClient hc{cfg.host, cfg.port};
    LiveTelemetry telem;
    ThoughtStream tstream;
    telem.open(cfg.work_dir + "/live_events.jsonl");
    tstream.open(cfg.work_dir + "/live_thought.stream");

    json st;
    while (!g_stop) {
        if (hc.post_json("/rsi", json{{"op", "status"}, {"scope", cfg.scope}}, st, 30) && st.value("ok", false)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    }
    if (g_stop) return 0;

    const int edit_tensors_n = jval<int>(st, "editable_tensors", 300);
    std::printf("[OMP-RSI] Single-Model Live-Edit Mode | Server=:%d (2x125K=250K Q4_0 KV | Slot 0 OMP / Slot %d RSI) scope=%s editable=%d (%.1f MiB) experts=%zu hash=%s\n",
                cfg.port, cfg.rsi_slot, cfg.scope.c_str(), edit_tensors_n,
                jval<double>(st, "editable_mib", 0.0), jval<size_t>(st, "frozen_experts", 0),
                jval<std::string>(st, "expert_hash", "").c_str());
    std::fflush(stdout);

    telem.emit({{"ev", "boot"}, {"offload", "Single-GPU 2x125K Q4"}, {"mmap", 0}, {"max_gens", cfg.max_gens > 0 ? cfg.max_gens : 99}, {"zo_steps", cfg.zo_steps}});
    telem.emit({
        {"ev", "vault"},
        {"edit_tensors", st.value("editable_tensors", 0)},
        {"edit_mib", st.value("editable_mib", 0.0)},
        {"frozen_experts", st.value("frozen_experts", 0)},
        {"expert_hash", st.value("expert_hash", std::string(""))}
    });
    auto dump_weights = [&](const std::string & phase, uint64_t tseq_val) {
        json wj;
        if (hc.post_json("/rsi", json{{"op", "weights"}}, wj, 15) && wj.value("ok", false)) {
            wj["phase"] = phase;
            wj["turn_seq"] = tseq_val;
            std::string tmp_p = cfg.work_dir + "/weights_state.json.tmp";
            std::string fin_p = cfg.work_dir + "/weights_state.json";
            FILE * wf = std::fopen(tmp_p.c_str(), "wb");
            if (wf) {
                std::string s = wj.dump();
                std::fwrite(s.data(), 1, s.size(), wf);
                std::fclose(wf);
                std::rename(tmp_p.c_str(), fin_p.c_str());
            }
        }
    };
    dump_weights("IDLE_BOOT", 0);

    // Non-blocking 2-phase barrier: keep Slot 0 OPEN during Slot-1 generation/judging so OMP NEVER times out!
    // Arm the micro-barrier (30s ceiling) ONLY during the short GPU ZO weight-edit + commit window!
    json st_bar;
    hc.post_json("/rsi", json{{"op", "set_barrier"}, {"enabled", false}, {"timeout_ms", 30000}}, st_bar, 10);

    // CRITICAL: Anchor last_turn_seq to server's current latest_seq on boot so the daemon NEVER
    // replays stale pre-boot turns or runs unprompted continuous RSI before the user's first OMP prompt!
    uint64_t last_turn_seq = 0;
    {
        json init_pt;
        if (hc.post_json("/rsi", json{{"op", "poll_turn"}, {"after_seq", (uint64_t)0}}, init_pt, 10) && jval<bool>(init_pt, "ok", false)) {
            last_turn_seq = jval<uint64_t>(init_pt, "latest_seq", 0);
            if (last_turn_seq > 0) {
                hc.post_json("/rsi", json{{"op", "turn_done"}, {"turn_seq", last_turn_seq}}, st_bar, 10);
            }
        }
    }
    int accepted_gens = jval<int>(st, "committed_gens", 0);
    int round_idx = 0;
    bool announced_wait = false;

    while (!g_stop && (cfg.max_gens == 0 || round_idx < cfg.max_gens)) {
        json pt;
        if (!hc.post_json("/rsi", json{{"op", "poll_turn"}, {"after_seq", last_turn_seq}}, pt, 10) ||
            !jval<bool>(pt, "ok", false)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            continue;
        }
        if (!jval<bool>(pt, "has_turn", false)) {
            if (!announced_wait) {
                tstream.start_item("IDLE -- WAITING FOR NEXT OMP PROMPT [2x125K Q4_0 GPU]",
                                   "Calibration complete. Standing by -- RSI triggers ONLY after a real OMP prompt turn (no continuous RSI without a goal).");
                tstream.emit_verdict(jval<bool>(pt, "slot0_busy", false) ? "OMP SLOT 0 REASONING NOW..." : "IDLE -- WAITING FOR OMP PROMPT");
                announced_wait = true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            continue;
        }

        announced_wait = false;
        uint64_t tseq = jval<uint64_t>(pt, "turn_seq", 0);
        int n_kv = jval<int>(pt, "n_tokens", 0);
        int n_gen = jval<int>(pt, "n_gen", 0);
        std::string kv_h = jval<std::string>(pt, "kv_hash", "");
        std::string tail_txt = jval<std::string>(pt, "tail_text", "");
        last_turn_seq = tseq;

        OmpTrace tr;
        tr.kv_hash = kv_h;
        tr.n_kv = n_kv;
        bool has_explicit_user = (tail_txt.rfind("<|message_user|>") != std::string::npos);
        extract_last_stage_parts(tail_txt, tr.user_prompt, tr.omp_think, tr.omp_ans);

        // Skip OMP hidden background maintenance jobs (startup memory consolidation,
        // title-generator, compaction, or system-only turns with no real user prompt!)
        std::string low_up = to_lower_ascii(tr.user_prompt);
        std::string low_tail = to_lower_ascii(tail_txt);
        bool is_housekeeping =
            (n_gen < 12) ||
            (!has_explicit_user && tr.user_prompt.empty()) ||
            (low_up.find("generate a concise title") != std::string::npos) ||
            (low_up.find("short title for this conversation") != std::string::npos) ||
            (low_up.find("summarize the conversation into a title") != std::string::npos) ||
            (low_tail.find("memory_summary") != std::string::npos) ||
            (low_tail.find("memory_md") != std::string::npos) ||
            (low_tail.find("raw_memories") != std::string::npos) ||
            (low_tail.find("rollout_summary") != std::string::npos) ||
            (low_up.find("consolidate memories") != std::string::npos) ||
            (low_up.find("memory consolidation") != std::string::npos);
        if (is_housekeeping) {
            std::printf("[TURN #%llu] skipped OMP background maintenance turn (Slot0=%d/128K tok, gen=%d, user_prompt=%zuB) -> staying IDLE\n",
                        (unsigned long long)tseq, n_kv, n_gen, tr.user_prompt.size());
            std::fflush(stdout);
            hc.post_json("/rsi", json{{"op", "turn_done"}, {"turn_seq", tseq}}, st_bar, 10);
            continue;
        }
        if (tr.user_prompt.empty() && tr.omp_think.empty()) {
            tr.user_prompt = tail_txt.size() > 800 ? tail_txt.substr(tail_txt.size() - 800) : tail_txt;
        }

        tr.mistake = detect_omp_mistake_signal(tail_txt, tr.user_prompt);

        int g = round_idx++;
        std::printf("[TURN #%llu OMP->RSI R%d] captured Slot 0 turn (Slot0=%d/128K tok, %d gen, think=%zuB, ans=%zuB, mistake=%s, barrier=%s)\n",
                    (unsigned long long)tseq, g + 1, n_kv, n_gen, tr.omp_think.size(), tr.omp_ans.size(),
                    tr.mistake.detected ? tr.mistake.summary.c_str() : "none",
                    jval<bool>(pt, "barrier_waiting", false) ? "HELD" : "OPEN");
        std::fflush(stdout);
        telem.emit({
            {"ev", "turn_start"}, {"turn_seq", tseq}, {"n_kv", n_kv},
            {"n_gen", n_gen}, {"think_b", tr.omp_think.size()},
            {"mistake", tr.mistake.detected ? 1 : 0}, {"mistake_reason", tr.mistake.summary}
        });
        telem.emit({{"ev", "gen_start"}, {"gen", g}, {"batch", cfg.rollouts}});

        std::string meta_prompt = fmt_meta_reasoning_prompt(tr.user_prompt, tr.omp_think, tr.omp_ans, tr.mistake, cfg.effort);
        std::vector<int32_t> meta_toks;
        if (!tokenize_prompt(hc, meta_prompt, meta_toks) || meta_toks.size() < 12) {
            hc.post_json("/rsi", json{{"op", "turn_done"}, {"turn_seq", tseq}}, st_bar, 10);
            telem.emit({{"ev", "turn_release"}, {"turn_seq", tseq}});
            continue;
        }

        // 1. 3-Loop GPU Slot-1 Recursive Self-Improvement (up to 4,096 tok, Slot 0 UNBLOCKED!)
        //    Loop 1: Baseline Audit | Loop 2: Counterfactual Exploration | Loop 3: Recursive Synthesis & Learning!
        std::vector<Rollout> rolls;
        GateResult base_gate;
        base_gate.n = 1;
        const double temps[4] = {0.0, 0.72, 0.35, 0.55};
        int n_rolls = std::max(3, cfg.rollouts);
        for (int s = 0; s < n_rolls && !g_stop; ++s) {
            std::vector<int32_t> gtoks;
            std::string raw;
            double tok_s = 0.0;
            std::vector<int32_t> cur_ptoks = meta_toks;
            std::string loop_lbl = (s == 0) ? "LOOP 1/3 AUDIT"
                                 : (s == 1) ? "LOOP 2/3 COUNTERFACTUAL"
                                            : "LOOP 3/3 RECURSIVE SYNTHESIS (LEARNING)";
            if (s == 2 && rolls.size() >= 2) {
                std::string l3_prompt = fmt_loop3_synthesis_prompt(
                    tr.user_prompt, tr.omp_think, tr.omp_ans,
                    rolls[0].think, rolls[0].ans,
                    rolls[1].think, rolls[1].ans,
                    tr.mistake, cfg.effort
                );
                std::vector<int32_t> l3_toks;
                if (tokenize_prompt(hc, l3_prompt, l3_toks) && l3_toks.size() >= 12) {
                    cur_ptoks = std::move(l3_toks);
                }
            }
            tstream.start_item(
                "TURN #" + std::to_string(tseq) + " " + loop_lbl + " [Slot0: " + std::to_string(n_kv) + "/128K tok]",
                tr.user_prompt
            );
            if (!generate_on_slot1(hc, cfg.rsi_slot, cur_ptoks, cfg.max_new_tokens, temps[s % 4],
                                   cfg.seed + (uint64_t)(tseq * 1009 + s), true, &tstream, gtoks, raw, tok_s)) {
                break;
            }
            MetaGrade mg = grade_meta_reasoning(raw, tr.omp_think, gtoks.size(), cfg.max_new_tokens);
            Rollout r;
            r.id = "t" + std::to_string(tseq) + "_" + std::to_string(n_kv);
            // Score all 3 trajectories against the shared base meta_toks prompt so Regret-GSPO + RePO compare apples-to-apples!
            r.prompt_len = (int32_t)meta_toks.size();
            r.full_tokens = meta_toks;
            r.full_tokens.insert(r.full_tokens.end(), gtoks.begin(), gtoks.end());
            r.win = mg.clean;
            r.completed = mg.completed;
            r.repetition = mg.repetition;
            r.tok_s = tok_s;
            r.reward = mg.reward;
            r.think = mg.think;
            r.ans = mg.ans;
            r.tag = (s == 2 && mg.clean) ? "LOOP3-SYNTH" : mg.tag;

            if (s == 0) {
                base_gate.ok = mg.clean ? 1 : 0;
                base_gate.comp = mg.completed ? 1 : 0;
                base_gate.rep = mg.repetition ? 1 : 0;
                base_gate.rep_pct = mg.repetition ? 100.0 : 0.0;
                base_gate.mean_regret = mg.regret_pen;
                telem.emit({
                    {"ev", "gate_base"}, {"correct", base_gate.ok}, {"n", 1},
                    {"completed", base_gate.comp}, {"rep_pct", base_gate.rep_pct}, {"mean_regret", base_gate.mean_regret}
                });
            }

            char vb[256];
            std::snprintf(vb, sizeof(vb), "%s | reward=%.3f pen=%.3f | %zu tok @ %.1f tok/s (GPU Slot 1)",
                          r.tag.c_str(), mg.reward, mg.regret_pen, gtoks.size(), tok_s);
            tstream.emit_verdict(vb);
            telem.emit({
                {"ev", "rollout"}, {"gen", g}, {"regime", s == 2 ? "LOOP3" : "GPU"}, {"id", r.id}, {"s", s},
                {"win", r.win ? 1 : 0}, {"comp", r.completed ? 1 : 0}, {"rep", r.repetition ? 1 : 0},
                {"tok", gtoks.size()}, {"tok_s", tok_s}, {"pred", r.tag}, {"gold", "META-OK"}, {"lp", 0.0}
            });
            rolls.push_back(std::move(r));
        }

        // 2. Swap-Invariant 3-Loop Correctness Judge (L1 vs L2, L3 Synthesis vs Best(L1,L2), Best RSI vs OMP)
        if (rolls.size() >= 2 && !g_stop) {
            int j_ab = judge_pairwise_swap_invariant(
                hc, cfg.rsi_slot, tr, rolls[0].think, rolls[0].ans, rolls[1].think, rolls[1].ans,
                cfg.seed + tseq * 7919ULL
            );
            double judge_bonus = tr.mistake.detected ? 0.55 : 0.40;
            if (j_ab > 0) rolls[0].reward += judge_bonus;
            else if (j_ab < 0) rolls[1].reward += judge_bonus;

            size_t best_12 = (rolls[1].reward > rolls[0].reward) ? 1 : 0;
            int j_l3 = 0;
            if (rolls.size() >= 3) {
                j_l3 = judge_pairwise_swap_invariant(
                    hc, cfg.rsi_slot, tr, rolls[2].think, rolls[2].ans, rolls[best_12].think, rolls[best_12].ans,
                    cfg.seed + tseq * 8419ULL
                );
                // rse_looper Loop-Advantage bonus (+0.35) when Loop 3 synthesis beats Loops 1-2!
                if (j_l3 > 0) rolls[2].reward += (judge_bonus + 0.35);
                else if (j_l3 == 0 && rolls[2].win) rolls[2].reward += 0.15;
                else if (j_l3 < 0) rolls[best_12].reward += 0.25;
            }

            size_t best_r = 0;
            for (size_t i = 1; i < rolls.size(); ++i) {
                if (rolls[i].reward > rolls[best_r].reward) best_r = i;
            }
            int j_vs_omp = 0;
            if (!tr.omp_think.empty() || !tr.omp_ans.empty()) {
                j_vs_omp = judge_pairwise_swap_invariant(
                    hc, cfg.rsi_slot, tr, rolls[best_r].think, rolls[best_r].ans, tr.omp_think, tr.omp_ans,
                    cfg.seed + tseq * 8831ULL
                );
            }
            bool verified_improvement = (j_ab != 0) || (j_l3 > 0) || (j_vs_omp > 0);

            if (j_vs_omp > 0) {
                std::string orig_resp = "<|message_model|><|content_thinking|>" + tr.omp_think +
                                        "<|end_message|><|message_model|><|content_text|>" + tr.omp_ans + "<|end_message|>";
                std::vector<int32_t> orig_gtoks;
                if (tokenize_prompt(hc, orig_resp, orig_gtoks) && !orig_gtoks.empty()) {
                    if (orig_gtoks.size() > 512) orig_gtoks.resize(512);
                    Rollout orig_r;
                    orig_r.id = "omp_orig_t" + std::to_string(tseq);
                    orig_r.prompt_len = (int32_t)meta_toks.size();
                    orig_r.full_tokens = meta_toks;
                    orig_r.full_tokens.insert(orig_r.full_tokens.end(), orig_gtoks.begin(), orig_gtoks.end());
                    orig_r.win = false;
                    orig_r.completed = true;
                    orig_r.repetition = false;
                    orig_r.reward = std::max(0.0, rolls[best_r].reward - 0.55);
                    orig_r.think = tr.omp_think;
                    orig_r.ans = tr.omp_ans;
                    orig_r.tag = "OMP-PRIOR";
                    rolls.push_back(std::move(orig_r));
                }
            }

            std::printf("[JUDGE T%llu] L1_vs_L2=%s | L3_vs_best12=%s | rsi_vs_omp=%s (mistake=%s)\n",
                        (unsigned long long)tseq,
                        j_ab > 0 ? "L1" : (j_ab < 0 ? "L2" : "TIE"),
                        j_l3 > 0 ? "LOOP3_WINS!" : (j_l3 < 0 ? "L12_BETTER" : "TIE"),
                        j_vs_omp > 0 ? "RSI_IMPROVED_OVER_OMP!" : (j_vs_omp < 0 ? "OMP_BETTER" : "TIE"),
                        tr.mistake.detected ? "YES" : "NO");
            std::fflush(stdout);
            telem.emit({
                {"ev", "judge"}, {"turn_seq", tseq},
                {"verdict", j_l3 > 0 ? 3 : (j_ab != 0 ? j_ab : (j_vs_omp > 0 ? 1 : 0))},
                {"l3_win", j_l3}, {"vs_omp", j_vs_omp}, {"mistake", tr.mistake.detected ? 1 : 0}
            });

            std::string base_think_copy = rolls[0].think;
            std::string base_ans_copy   = rolls[0].ans;

            double v_star = -1e9, v_min = 1e9;
            for (const auto & r : rolls) { v_star = std::max(v_star, r.reward); v_min = std::min(v_min, r.reward); }
            if (v_star - v_min >= 0.03) {
                // Arm short micro-barrier (30s ceiling) ONLY for the fast GPU ZO weight-editing window!
                hc.post_json("/rsi", json{{"op", "set_barrier"}, {"enabled", true}, {"timeout_ms", 30000}}, st_bar, 10);
                // Wait up to 20s if Slot 0 is mid-generation so VRAM mutation is 100% safe & non-disruptive!
                bool slot0_clear = false;
                for (int w = 0; w < 200 && !g_stop; ++w) {
                    json st_now;
                    if (hc.post_json("/rsi", json{{"op", "status"}}, st_now, 5) && st_now.value("ok", false)) {
                        if (!st_now.value("slot0_busy", true)) { slot0_clear = true; break; }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }

                double sum_rho = 0.0, min_rho = 1e9;
                for (auto & r : rolls) {
                    double tp = 0.05 * std::min(1.0, (double)(r.full_tokens.size() - (size_t)r.prompt_len) / (double)std::max(1, cfg.max_new_tokens));
                    r.regret = std::max(0.0, (v_star - r.reward) + tp);
                    sum_rho += r.regret;
                    min_rho = std::min(min_rho, r.regret);
                }
                double mr = sum_rho / (double)rolls.size();

                FrontierGroup fg;
                fg.id = rolls[0].id;
                fg.mean_regret = mr;
                for (size_t i = 0; i < rolls.size() && slot0_clear; ++i) {
                    score_lp_slot1(hc, cfg.rsi_slot, rolls[i].full_tokens, rolls[i].prompt_len, rolls[i].old_lp);
                    rolls[i].advantage = mr - rolls[i].regret;
                    rolls[i].rmft = (std::fabs(rolls[i].regret - min_rho) <= 1e-6) && rolls[i].win;
                }
                for (size_t i = 0; i < rolls.size(); ++i) {
                    for (size_t j = 0; j < rolls.size(); ++j) {
                        if (rolls[i].reward > rolls[j].reward + 0.03) fg.repo_pairs.push_back({i, j});
                    }
                }
                fg.items = std::move(rolls);
                std::vector<FrontierGroup> frontier;
                frontier.push_back(std::move(fg));

                // 3. Strictly Monotonic RMS-Scaled Antithetic ZO-Regret-GSPO + RePO + RMFT DIRECTLY IN LIVE VRAM!
                double init_loss = 0.0;
                bool zo_ok = slot0_clear && eval_frontier_loss(hc, cfg.rsi_slot, frontier, init_loss);
                double cur_loss = init_loss;
                double mrel = 0.0, mxrel = 0.0;
                for (int step = 1; zo_ok && step <= cfg.zo_steps && !g_stop; ++step) {
                    uint64_t step_seed = cfg.seed * 0x517cc1b727220a95ULL + (uint64_t)(tseq * 1009 + step * 97);
                    json r1, r2, r3, r4;
                    double l_plus = 0.0, l_minus = 0.0, l_spsa = 0.0;
                    if (!hc.post_json("/rsi", json{{"op", "perturb"}, {"eps", +cfg.zo_eps}, {"seed", step_seed}}, r1, 30) || !r1.value("ok", false) ||
                        !eval_frontier_loss(hc, cfg.rsi_slot, frontier, l_plus)) { zo_ok = false; break; }
                    if (!hc.post_json("/rsi", json{{"op", "perturb"}, {"eps", -cfg.zo_eps}, {"seed", step_seed}}, r2, 30) || !r2.value("ok", false) ||
                        !eval_frontier_loss(hc, cfg.rsi_slot, frontier, l_minus)) { zo_ok = false; break; }

                    double g_hat = std::clamp((l_plus - l_minus) / (2.0 * cfg.zo_eps), -10.0, 10.0);
                    double prog = (double)(step - 1) / (double)std::max(1, cfg.zo_steps);
                    double cur_lr = cfg.zo_lr * (0.20 + 0.80 * 0.5 * (1.0 + std::cos(3.14159265358979323846 * prog)));
                    double spsa_scale = -cur_lr * g_hat;

                    if (!hc.post_json("/rsi", json{{"op", "perturb"}, {"eps", spsa_scale}, {"seed", step_seed}}, r3, 30) || !r3.value("ok", false) ||
                        !eval_frontier_loss(hc, cfg.rsi_slot, frontier, l_spsa)) { zo_ok = false; break; }

                    double chosen = 0.0, best_l = cur_loss;
                    if (l_plus < best_l) { best_l = l_plus; chosen = +cfg.zo_eps; }
                    if (l_minus < best_l) { best_l = l_minus; chosen = -cfg.zo_eps; }
                    if (l_spsa < best_l) { best_l = l_spsa; chosen = spsa_scale; }

                    if (!hc.post_json("/rsi", json{{"op", "apply"}, {"scale", chosen}, {"seed", step_seed}, {"max_rel", cfg.max_rel}}, r4, 30) || !r4.value("ok", false)) {
                        zo_ok = false; break;
                    }
                    mrel = r4.value("mean_rel", mrel);
                    mxrel = r4.value("max_rel", mxrel);
                    cur_loss = best_l;
                    telem.emit({
                        {"ev", "zo_step"}, {"gen", g}, {"step", step}, {"steps", cfg.zo_steps},
                        {"l_plus", l_plus}, {"l_minus", l_minus}, {"g_hat", g_hat}, {"lr", cur_lr},
                        {"l_after", cur_loss}, {"mean_rel", mrel}, {"max_rel", mxrel}
                    });
                    dump_weights("ZO_TRIAL_STEP_" + std::to_string(step), tseq);
                }

                // 4. Frozen MoE Expert Audit (0% drift) + Candidate Gate + COMPOUNDING LIVE VRAM & NVMe COMMIT!
                json aud = json::object();
                bool aud_ok = zo_ok && hc.post_json("/rsi", json{{"op", "audit"}}, aud, 30) && jval<bool>(aud, "ok", false);
                telem.emit({{"ev", "audit"}, {"gen", g}, {"ok", aud_ok ? 1 : 0}, {"hash", jval<std::string>(aud, "hash", "")}});

                GateResult cand;
                std::string cand_think, cand_ans;
                if (aud_ok && eval_omp_cache_gate(hc, tr, cfg, "CAND_T" + std::to_string(tseq), telem, tstream, cand, &cand_think, &cand_ans)) {
                    int j_cb = judge_pairwise_swap_invariant(
                        hc, cfg.rsi_slot, tr, cand_think, cand_ans, base_think_copy, base_ans_copy,
                        cfg.seed + tseq * 9973ULL
                    );
                    bool loss_improved = (cur_loss < init_loss - 5e-4);
                    bool accept = (cand.rep == 0) &&
                                  (cand.ok >= base_gate.ok) &&
                                  (j_cb >= 0) &&
                                  ((j_cb > 0) ||
                                   (cand.ok > base_gate.ok) ||
                                   (cand.mean_regret < base_gate.mean_regret - 5e-4) ||
                                   (cand.comp > base_gate.comp) ||
                                   (loss_improved && cand.mean_regret <= base_gate.mean_regret + 0.025) ||
                                   (verified_improvement && loss_improved));
                    telem.emit({
                        {"ev", "gate_verdict"}, {"gen", g}, {"accepted", accept ? 1 : 0},
                        {"base_ok", base_gate.ok}, {"cand_ok", cand.ok}, {"n", 1},
                        {"base_regret", base_gate.mean_regret}, {"cand_regret", cand.mean_regret},
                        {"judge_cb", j_cb}, {"loss_drop", init_loss - cur_loss}
                    });
                    std::printf("[VERDICT T%llu] Gate %d/1 (%.4f) -> %d/1 (%.4f) loss=%.4f->%.4f judge=%d => %s\n",
                                (unsigned long long)tseq, base_gate.ok, base_gate.mean_regret,
                                cand.ok, cand.mean_regret, init_loss, cur_loss, j_cb,
                                accept ? "COMMITTED_LIVE_IN_VRAM" : "KEPT_PRIOR_COMMIT");
                    std::fflush(stdout);
                    if (accept) {
                        accepted_gens++;
                        std::string dp = cfg.work_dir + "/accepted_gen" + std::to_string(accepted_gens) + ".rsidelta";
                        json cresp;
                        if (hc.post_json("/rsi", json{{"op", "commit"}, {"delta_path", dp}}, cresp, 60) && jval<bool>(cresp, "ok", false)) {
                            std::printf("[LIVE VRAM COMMIT] gen=%d saved=%s (%d F32 tensors active permanently for OMP & RSI!)\n",
                                        accepted_gens, dp.c_str(), edit_tensors_n);
                            std::fflush(stdout);
                            telem.emit({
                                {"ev", "hotload"}, {"turn_seq", tseq},
                                {"applied", edit_tensors_n},
                                {"max_rel", mxrel}
                            });
                            bool mirror_ok = false;
                            if (!cfg.mirror_gguf.empty() && !cfg.apply_delta.empty() && ::access(cfg.mirror_gguf.c_str(), W_OK) == 0) {
                                pid_t cpid = ::fork();
                                if (cpid == 0) {
                                    char * const argv_m[] = {
                                        const_cast<char *>(cfg.apply_delta.c_str()),
                                        const_cast<char *>("--in-place"),
                                        const_cast<char *>(cfg.mirror_gguf.c_str()),
                                        const_cast<char *>(dp.c_str()),
                                        nullptr
                                    };
                                    ::execv(cfg.apply_delta.c_str(), argv_m);
                                    ::_exit(127);
                                } else if (cpid > 0) {
                                    int wst = 0;
                                    if (::waitpid(cpid, &wst, 0) == cpid && WIFEXITED(wst) && WEXITSTATUS(wst) == 0) {
                                        mirror_ok = true;
                                    }
                                }
                            }
                            std::printf("[DISK MIRROR] gen=%d gguf=%s status=%s (fsync'd, 0 expert bytes touched)\n",
                                        accepted_gens, cfg.mirror_gguf.c_str(), mirror_ok ? "SYNCED" : "SKIPPED_OR_ERR");
                            std::fflush(stdout);
                            telem.emit({
                                {"ev", "disk_mirror"}, {"turn_seq", tseq},
                                {"gen", accepted_gens}, {"ok", mirror_ok ? 1 : 0},
                                {"gguf", cfg.mirror_gguf}
                            });
                            dump_weights(mirror_ok ? ("COMMITTED+DISK_SYNCED_GEN_" + std::to_string(accepted_gens))
                                                   : ("COMMITTED_VRAM_GEN_" + std::to_string(accepted_gens)), tseq);
                        }
                    } else {
                        // Roll back ONLY the uncommitted trial back to the LAST COMMITTED gen (NEVER resets to baseline!)
                        json r_rst;
                        hc.post_json("/rsi", json{{"op", "restore"}}, r_rst, 30);
                        dump_weights("KEPT_COMMITTED_GEN_" + std::to_string(accepted_gens), tseq);
                    }
                } else {
                    json r_rst;
                    hc.post_json("/rsi", json{{"op", "restore"}}, r_rst, 30);
                    dump_weights("KEPT_COMMITTED_GEN_" + std::to_string(accepted_gens), tseq);
                }
                // Immediately disarm micro-barrier so OMP Slot 0 resumes with ZERO hang!
                hc.post_json("/rsi", json{{"op", "set_barrier"}, {"enabled", false}, {"timeout_ms", 30000}}, st_bar, 10);
            } else {
                std::printf("[TURN #%llu] low contrast (%.4f) -> skipping blind update\n", (unsigned long long)tseq, v_star - v_min);
                std::fflush(stdout);
            }
        }

        // 5. Release OMP Slot 0 & clear Slot 1's temporary KV cells (Slot 0 125K KV stays 100% intact!)
        hc.post_json("/rsi", json{{"op", "set_barrier"}, {"enabled", false}, {"timeout_ms", 30000}}, st_bar, 10);
        hc.post_json("/rsi", json{{"op", "turn_done"}, {"turn_seq", tseq}}, st_bar, 10);
        telem.emit({{"ev", "turn_release"}, {"turn_seq", tseq}});
        std::printf("[TURN #%llu RSI->OMP] freed Slot 1 KV & released OMP Slot 0\n", (unsigned long long)tseq);
        std::fflush(stdout);
    }

    hc.post_json("/rsi", json{{"op", "set_barrier"}, {"enabled", false}}, st_bar, 5);
    telem.emit({{"ev", "done"}, {"accepted_gens", accepted_gens}, {"final_ok", 0}, {"n", 0}, {"final_regret", 0.0}});
    telem.close();
    tstream.close();
    return 0;
}
