#pragma once
// server-rsi.hpp -- Live in-VRAM Regret-RSI tensor vault, KV-cache inspector, and exact logprob scorer
// Executes serialized inside server_context_impl::process_single_task (100% thread-safe with CUDA).

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "common.h"
#include "json.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

extern const std::vector<std::pair<std::string, ggml_tensor *>> &
llama_internal_get_tensor_map(const llama_model * model);
extern bool llama_internal_get_loop_info(
    const llama_model * model,
    uint32_t * active_passes,
    uint32_t * default_passes,
    uint32_t * max_passes,
    uint32_t * core_start,
    uint32_t * core_end);
extern bool llama_internal_set_loop_passes(const llama_model * model, uint32_t passes);

struct server_rsi_engine {
    struct editable_param {
        std::string name;
        ggml_tensor * tensor = nullptr;
        size_t ne = 0;
        int64_t ne0 = 1;
        int64_t ne1 = 1;
        int layer = -1;
        std::string group;
        double init_norm = 0.0;
        double orig_norm = 0.0;
        double prev_orig_norm = 0.0;
        std::vector<float> init;
        std::vector<float> orig;
        std::vector<float> prev_orig;
        std::vector<float> cur;
        std::vector<float> scratch;
        std::vector<float> mom;
        std::vector<float> fisher;     // diagonal empirical Fisher importance (anti-forgetting EWC)
        std::vector<uint8_t> hot_rows; // localized exact causal neurons (length ne1)
        int commit_count = 0;
    };

    bool bound = false;
    bool has_prev_snapshot = false;
    int rollback_count = 0;
    std::string scope = "all";
    std::vector<editable_param> params;
    std::vector<std::pair<std::string, ggml_tensor *>> frozen_experts;
    size_t total_elems = 0;
    uint64_t expert_hash_orig = 0;
    int committed_gens = 0;

    // Inter-turn OMP <-> RSI handoff queue & fail-closed barrier
    struct completed_turn {
        uint64_t seq = 0;
        int n_tokens = 0;
        int n_gen = 0;
        std::string kv_hash;
        std::string tail_text;
    };
    uint64_t turn_seq = 0;
    uint64_t turn_acked = 0;
    bool turn_barrier_enabled = false;
    int64_t barrier_timeout_us = 45000000LL;
    int64_t turn_pending_since_us = 0;
    bool rsi_locked = false;
    int64_t rsi_lock_until_us = 0;
    std::vector<completed_turn> turn_queue;

    void record_turn(const llama_vocab * vocab, const std::vector<llama_token> & toks, int n_gen, int64_t now_us) {
        const int n_tok = (int)toks.size();
        if (n_tok < 16) return;
        uint64_t kv_h = 14695981039346656037ULL;
        for (int i = 0; i < n_tok; ++i) {
            int32_t tk = (int32_t)toks[i];
            kv_h = fnv1a_bytes(kv_h, (const uint8_t *)&tk, sizeof(tk));
        }
        int start = std::max(0, n_tok - 2048);
        std::string tail_text;
        tail_text.reserve(4096);
        for (int i = start; i < n_tok; ++i) {
            llama_token tk = toks[i];
            if (tk >= 0) tail_text += common_token_to_piece(vocab, tk, true);
        }
        char hbuf[32];
        std::snprintf(hbuf, sizeof(hbuf), "0x%016llx", (unsigned long long)kv_h);
        completed_turn ct;
        ct.seq = ++turn_seq;
        ct.n_tokens = n_tok;
        ct.n_gen = n_gen;
        ct.kv_hash = hbuf;
        ct.tail_text = std::move(tail_text);
        turn_queue.push_back(std::move(ct));
        if (turn_queue.size() > 16) turn_queue.erase(turn_queue.begin());
        if (turn_barrier_enabled) {
            turn_pending_since_us = now_us;
        }
    }

    bool barrier_blocks_now(int64_t now_us) const {
        if (!turn_barrier_enabled || turn_seq <= turn_acked) return false;
        return (now_us - turn_pending_since_us) < barrier_timeout_us;
    }

    bool barrier_timed_out(int64_t now_us) const {
        if (!turn_barrier_enabled || turn_seq <= turn_acked) return false;
        return (now_us - turn_pending_since_us) >= barrier_timeout_us;
    }

    bool rsi_lock_active(int64_t now_us) const {
        return rsi_locked && now_us < rsi_lock_until_us;
    }

    bool rsi_lock_expired(int64_t now_us) const {
        return rsi_locked && now_us >= rsi_lock_until_us;
    }

    bool get_next_turn(uint64_t after_seq, completed_turn & out) const {
        for (const auto & ct : turn_queue) {
            if (ct.seq > after_seq) {
                out = ct;
                return true;
            }
        }
        return false;
    }

    static inline uint64_t splitmix64(uint64_t & s) {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    static inline float signed_mag_branchless(uint32_t mag_bits, uint64_t bit0) {
        uint32_t bits = mag_bits ^ (uint32_t)((bit0 & 1ULL) << 31);
        float out;
        std::memcpy(&out, &bits, sizeof(float));
        return out;
    }

    static void add_rademacher_inplace(float * __restrict dst, size_t n, float scale, uint64_t seed) {
        uint64_t s = seed ? seed : 0x9e3779b97f4a7c15ULL;
        uint32_t mag_bits = 0;
        std::memcpy(&mag_bits, &scale, sizeof(float));
        size_t i = 0;
        for (; i + 64 <= n; i += 64) {
            uint64_t bits = splitmix64(s);
            for (size_t b = 0; b < 64; b += 4) {
                dst[i + b + 0] += signed_mag_branchless(mag_bits, bits >> (b + 0));
                dst[i + b + 1] += signed_mag_branchless(mag_bits, bits >> (b + 1));
                dst[i + b + 2] += signed_mag_branchless(mag_bits, bits >> (b + 2));
                dst[i + b + 3] += signed_mag_branchless(mag_bits, bits >> (b + 3));
            }
        }
        if (i < n) {
            uint64_t bits = splitmix64(s);
            for (size_t b = 0; i < n; ++i, ++b) {
                dst[i] += signed_mag_branchless(mag_bits, bits >> b);
            }
        }
    }

    // EGGROLL structured low-rank outer-product perturbation: dst += (scale / sqrt(rank)) * U @ V^T
    // Matches per-element RMS == |scale| while confining updates to a rank-r structured subspace on 2D matrices.
    // When row_mask != nullptr, ONLY localized hot neurons (row_mask[row] != 0) are perturbed!
    static void add_eggroll_inplace(
        float * __restrict dst,
        int64_t ne0,
        int64_t ne1,
        float scale,
        uint64_t seed,
        int rank,
        const uint8_t * row_mask = nullptr
    ) {
        const size_t n = (size_t)(ne0 * ne1);
        if (rank <= 0 || ne1 <= 1 || ne0 < 16) {
            if (!row_mask) {
                add_rademacher_inplace(dst, n, scale, seed);
            } else {
                uint64_t s = seed ? seed : 0x9e3779b97f4a7c15ULL;
                uint32_t mag_bits = 0;
                std::memcpy(&mag_bits, &scale, sizeof(float));
                for (int64_t row = 0; row < ne1; ++row) {
                    if (!row_mask[row]) continue;
                    float * __restrict drow = dst + (size_t)row * (size_t)ne0;
                    for (int64_t c = 0; c < ne0; ) {
                        uint64_t bits = splitmix64(s);
                        for (int b = 0; b < 64 && c < ne0; ++b, ++c) {
                            drow[c] += signed_mag_branchless(mag_bits, bits >> b);
                        }
                    }
                }
            }
            return;
        }
        const int r = std::min(rank, 16);
        uint64_t s = seed ? seed : 0x9e3779b97f4a7c15ULL;
        const float norm_scale = scale / std::sqrt((float)r);

        // Generate unit Rademacher V[ne0 * r] (L1/L2-resident)
        std::vector<float> V((size_t)ne0 * (size_t)r);
        {
            const size_t v_total = V.size();
            size_t idx = 0;
            while (idx < v_total) {
                uint64_t bits = splitmix64(s);
                for (int b = 0; b < 64 && idx < v_total; ++b, ++idx) {
                    V[idx] = ((bits >> b) & 1ULL) ? 1.0f : -1.0f;
                }
            }
        }

        // Stream rows r_idx = 0..ne1-1 using tiny stack U_row[16]
        float u_row[16];
        uint64_t u_bits = 0;
        int u_avail = 0;
        for (int64_t row = 0; row < ne1; ++row) {
            for (int k = 0; k < r; ++k) {
                if (u_avail == 0) {
                    u_bits = splitmix64(s);
                    u_avail = 64;
                }
                u_row[k] = (u_bits & 1ULL) ? norm_scale : -norm_scale;
                u_bits >>= 1;
                u_avail--;
            }
            if (row_mask && !row_mask[row]) continue;
            float * __restrict drow = dst + (size_t)row * (size_t)ne0;
            const float * __restrict vp = V.data();
            if (r == 4) {
                const float u0 = u_row[0], u1 = u_row[1], u2 = u_row[2], u3 = u_row[3];
                for (int64_t col = 0; col < ne0; ++col) {
                    const float * vc = vp + (size_t)col * 4;
                    drow[col] += u0 * vc[0] + u1 * vc[1] + u2 * vc[2] + u3 * vc[3];
                }
            } else {
                for (int64_t col = 0; col < ne0; ++col) {
                    const float * vc = vp + (size_t)col * (size_t)r;
                    float acc = 0.0f;
                    for (int k = 0; k < r; ++k) acc += u_row[k] * vc[k];
                    drow[col] += acc;
                }
            }
        }
    }

    static uint64_t fnv1a_bytes(uint64_t h, const uint8_t * p, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            h ^= (uint64_t)p[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

    static bool is_editable(const std::string & name, const ggml_tensor * t, const std::string & sc) {
        if (!t || t->type != GGML_TYPE_F32) return false;
        if (name.find("_exps") != std::string::npos) return false;
        if (name.find("token_embd") != std::string::npos) return false;
        if (name == "output.weight") return false;
        if (name.find("_norm") != std::string::npos) return false;
        if (sc == "loop") return name.find("loop_") != std::string::npos;
        if (sc == "router") {
            return name.find("ffn_gate_inp") != std::string::npos ||
                   name.find("exp_probs_b") != std::string::npos ||
                   name.find("loop_msg_query") != std::string::npos ||
                   name.find("res_query") != std::string::npos;
        }
        return name.find("loop_") != std::string::npos ||
               name.find("ffn_gate_inp") != std::string::npos ||
               name.find("exp_probs_b") != std::string::npos ||
               name.find("res_query") != std::string::npos ||
               name.find("post_conv") != std::string::npos;
    }

    uint64_t audit_experts() const {
        uint64_t h = 14695981039346656037ULL;
        std::vector<uint8_t> buf(4096);
        for (const auto & kv : frozen_experts) {
            ggml_tensor * t = kv.second;
            size_t nb = ggml_nbytes(t);
            size_t chunk = std::min<size_t>(4096, nb);
            size_t offs[3] = {0, nb > chunk ? (nb / 2) & ~31ULL : 0, nb > chunk ? nb - chunk : 0};
            ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
            const char * bname = b ? ggml_backend_buffer_name(b) : "";
            bool is_cpu_mem = b && t->data &&
                (ggml_backend_buffer_is_host(b) || std::strncmp(bname, "CPU", 3) == 0);
            if (is_cpu_mem) {
                const uint8_t * base = (const uint8_t *)t->data;
                for (size_t off : offs) {
                    h = fnv1a_bytes(h, base + off, chunk);
                }
            } else if (b) {
                for (size_t off : offs) {
                    ggml_backend_tensor_get(t, buf.data(), off, chunk);
                    h = fnv1a_bytes(h, buf.data(), chunk);
                }
            }
        }
        return h;
    }

    static int parse_layer_idx(const std::string & name) {
        size_t p = name.find("blk.");
        if (p == std::string::npos) return -1;
        p += 4;
        if (p >= name.size() || !std::isdigit((unsigned char)name[p])) return -1;
        int v = 0;
        while (p < name.size() && std::isdigit((unsigned char)name[p])) {
            v = v * 10 + (name[p] - '0');
            ++p;
        }
        return v;
    }

    static std::string classify_group(const std::string & name) {
        if (name.find("loop_") != std::string::npos) return "loop";
        if (name.find("ffn_gate_inp") != std::string::npos || name.find("exp_probs_b") != std::string::npos) return "router";
        if (name.find("res_query") != std::string::npos) return "res";
        if (name.find("post_conv") != std::string::npos) return "conv";
        return "other";
    }

    common_json weights_snapshot() const {
        char hbuf[32];
        std::snprintf(hbuf, sizeof(hbuf), "0x%016llx", (unsigned long long)expert_hash_orig);
        common_json arr = common_json::array();
        size_t changed = 0;
        size_t total_neurons = 0, active_neurons = 0, modified_weights = 0;
        double sum_cum = 0.0, max_cum = 0.0;
        double sum_tri = 0.0, max_tri = 0.0;
        for (const auto & ep : params) {
            double c_dsq = 0.0, c_mx = 0.0;
            double t_dsq = 0.0, t_mx = 0.0;
            size_t t_mod_w = 0;
            for (size_t i = 0; i < ep.ne; ++i) {
                double cd = (double)ep.cur[i] - (double)ep.init[i];
                double acd = std::fabs(cd);
                c_dsq += cd * cd;
                if (acd > c_mx) c_mx = acd;
                if (acd > 1e-8) t_mod_w++;

                double td = (double)ep.cur[i] - (double)ep.orig[i];
                double atd = std::fabs(td);
                t_dsq += td * td;
                if (atd > t_mx) t_mx = atd;
            }
            modified_weights += t_mod_w;
            total_neurons += (size_t)ep.ne1;
            for (uint8_t h : ep.hot_rows) if (h) active_neurons++;
            double c_l2 = std::sqrt(c_dsq);
            double c_rel = c_l2 / (ep.init_norm > 0.0 ? ep.init_norm : 1.0);
            double t_rel = std::sqrt(t_dsq) / (ep.orig_norm > 0.0 ? ep.orig_norm : 1.0);
            if (c_rel > 1e-7 || t_rel > 1e-7) changed++;
            sum_cum += c_rel;
            if (c_rel > max_cum) max_cum = c_rel;
            sum_tri += t_rel;
            if (t_rel > max_tri) max_tri = t_rel;
            arr.push_back(common_json{
                {"n", ep.name},
                {"l", ep.layer},
                {"g", ep.group},
                {"ne", (int64_t)ep.ne},
                {"cr", c_rel},
                {"cd", c_l2},
                {"cm", c_mx},
                {"tr", t_rel},
                {"tm", t_mx},
                {"cg", ep.commit_count},
            });
        }
        double denom = (double)std::max<size_t>(1, params.size());
        return common_json{
            {"ok", true},
            {"scope", scope},
            {"committed_gens", committed_gens},
            {"rollback_count", rollback_count},
            {"can_rollback", has_prev_snapshot},
            {"editable_tensors", (int64_t)params.size()},
            {"changed_tensors", (int64_t)changed},
            {"total_params", (int64_t)total_elems},
            {"modified_weights", (int64_t)modified_weights},
            {"total_neurons", (int64_t)total_neurons},
            {"active_neurons", (int64_t)active_neurons},
            {"editable_mib", (double)(total_elems * sizeof(float)) / (1024.0 * 1024.0)},
            {"frozen_experts", (int64_t)frozen_experts.size()},
            {"expert_hash", std::string(hbuf)},
            {"mean_cum_rel", sum_cum / denom},
            {"max_cum_rel", max_cum},
            {"mean_trial_rel", sum_tri / denom},
            {"max_trial_rel", max_tri},
            {"tensors", std::move(arr)},
        };
    }

    void ensure_bound(const llama_model * model, const std::string & req_scope = "") {
        if (bound && (req_scope.empty() || req_scope == scope)) return;
        if (!req_scope.empty()) scope = req_scope;
        params.clear();
        frozen_experts.clear();
        total_elems = 0;
        const auto & tmap = llama_internal_get_tensor_map(model);
        for (const auto & kv : tmap) {
            if (!kv.second) continue;
            if (kv.first.find("_exps") != std::string::npos) {
                frozen_experts.push_back(kv);
                continue;
            }
            if (is_editable(kv.first, kv.second, scope)) {
                editable_param ep;
                ep.name = kv.first;
                ep.tensor = kv.second;
                ep.ne = (size_t)ggml_nelements(kv.second);
                ep.ne0 = std::max<int64_t>(1, kv.second->ne[0]);
                ep.ne1 = std::max<int64_t>(1, (int64_t)ep.ne / ep.ne0);
                ep.layer = parse_layer_idx(kv.first);
                ep.group = classify_group(kv.first);
                ep.orig.resize(ep.ne);
                ggml_backend_tensor_get(ep.tensor, ep.orig.data(), 0, ep.ne * sizeof(float));
                double sq = 0.0;
                for (float v : ep.orig) sq += (double)v * (double)v;
                ep.orig_norm = std::sqrt(sq) + 1e-12;
                ep.prev_orig_norm = ep.orig_norm;
                ep.init_norm = ep.orig_norm;
                ep.init = ep.orig;
                ep.prev_orig = ep.orig;
                ep.cur = ep.orig;
                ep.scratch.resize(ep.ne);
                ep.mom.assign(ep.ne, 0.0f);
                ep.fisher.assign(ep.ne, 0.0f);
                ep.hot_rows.assign((size_t)ep.ne1, (uint8_t)1);
                total_elems += ep.ne;
                params.push_back(std::move(ep));
            }
        }
        expert_hash_orig = audit_experts();
        bound = true;
    }

    void push_cur() const {
        for (const auto & ep : params) {
            ggml_backend_tensor_set(ep.tensor, ep.cur.data(), 0, ep.ne * sizeof(float));
        }
    }

    static inline float tensor_rms_scale(const editable_param & ep) {
        double rms = ep.orig_norm / std::sqrt((double)std::max<size_t>(1, ep.ne));
        // Spectral prior: modest 1.25x focus on the 12 recurrent looped core layers (L6..L17)
        double prior = (ep.layer >= 6 && ep.layer <= 17 && (ep.group == "loop" || ep.group == "router")) ? 1.25 : 1.0;
        return (float)std::max(1e-4, rms * prior);
    }

    static inline uint64_t tensor_salt(size_t idx) {
        return (uint64_t)(idx + 1) * 0x9e3779b97f4a7c15ULL;
    }

    static bool tensor_in_filter(
        const editable_param & ep,
        const std::vector<std::string> & groups,
        int layer_min,
        int layer_max
    ) {
        if (ep.layer >= 0 && (ep.layer < layer_min || ep.layer > layer_max)) return false;
        if (groups.empty()) return true;
        for (const auto & g : groups) {
            if (g == "all" || g == ep.group) return true;
        }
        return false;
    }

    void perturb(
        float eps,
        uint64_t seed,
        int rank = 4,
        bool use_hot_mask = false,
        const std::vector<std::string> & target_groups = {},
        int layer_min = 0,
        int layer_max = 99
    ) {
        for (size_t idx = 0; idx < params.size(); ++idx) {
            auto & ep = params[idx];
            if (!tensor_in_filter(ep, target_groups, layer_min, layer_max)) {
                ggml_backend_tensor_set(ep.tensor, ep.cur.data(), 0, ep.ne * sizeof(float));
                continue;
            }
            float scaled_eps = eps * tensor_rms_scale(ep);
            std::memcpy(ep.scratch.data(), ep.cur.data(), ep.ne * sizeof(float));
            const uint8_t * rmask = (use_hot_mask && ep.hot_rows.size() == (size_t)ep.ne1) ? ep.hot_rows.data() : nullptr;
            add_eggroll_inplace(ep.scratch.data(), ep.ne0, ep.ne1, scaled_eps, seed ^ tensor_salt(idx), rank, rmask);
            ggml_backend_tensor_set(ep.tensor, ep.scratch.data(), 0, ep.ne * sizeof(float));
        }
    }

    // Stage-1 -> Stage-2 Causal Neuron Localization:
    // Computes per-row (per-neuron) relative gradient energy from Stage-1 EGGROLL directions and flags
    // ONLY the top `neuron_top_k` fraction of causally sensitive neurons in `ep.hot_rows`.
    void localize_neurons(
        const std::vector<std::pair<uint64_t, float>> & dirs,
        int rank,
        float neuron_top_k,
        const std::vector<std::string> & target_groups,
        int layer_min,
        int layer_max,
        int64_t & hot_neurons_out,
        int64_t & total_neurons_out,
        int64_t & hot_tensors_out
    ) {
        hot_neurons_out = 0;
        total_neurons_out = 0;
        hot_tensors_out = 0;
        const float k_frac = std::max(0.05f, std::min(1.0f, neuron_top_k));
        std::vector<float> row_energy;
        std::vector<float> sorted_e;

        for (size_t idx = 0; idx < params.size(); ++idx) {
            auto & ep = params[idx];
            total_neurons_out += ep.ne1;
            ep.hot_rows.assign((size_t)ep.ne1, (uint8_t)0);
            if (!tensor_in_filter(ep, target_groups, layer_min, layer_max)) continue;

            const float rms_s = tensor_rms_scale(ep);
            std::fill(ep.scratch.begin(), ep.scratch.end(), 0.0f);
            for (const auto & dw : dirs) {
                if (std::fabs(dw.second) > 1e-12f) {
                    add_eggroll_inplace(ep.scratch.data(), ep.ne0, ep.ne1, dw.second * rms_s, dw.first ^ tensor_salt(idx), rank, nullptr);
                }
            }

            if (ep.ne1 <= 2 || k_frac >= 0.999f) {
                std::fill(ep.hot_rows.begin(), ep.hot_rows.end(), (uint8_t)1);
                hot_neurons_out += ep.ne1;
                hot_tensors_out++;
                continue;
            }

            row_energy.resize((size_t)ep.ne1);
            for (int64_t r = 0; r < ep.ne1; ++r) {
                const float * grow = ep.scratch.data() + (size_t)r * (size_t)ep.ne0;
                const float * wrow = ep.cur.data() + (size_t)r * (size_t)ep.ne0;
                double gsq = 0.0, wsq = 0.0;
                for (int64_t c = 0; c < ep.ne0; ++c) {
                    gsq += (double)grow[c] * (double)grow[c];
                    wsq += (double)wrow[c] * (double)wrow[c];
                }
                row_energy[(size_t)r] = (float)(std::sqrt(gsq) / (std::sqrt(wsq) + 1e-5));
            }
            sorted_e = row_energy;
            size_t keep = std::max<size_t>(1, (size_t)std::ceil((double)ep.ne1 * (double)k_frac));
            size_t nth = (size_t)ep.ne1 - keep;
            std::nth_element(sorted_e.begin(), sorted_e.begin() + nth, sorted_e.end());
            float thresh = sorted_e[nth];
            int64_t kept = 0;
            for (int64_t r = 0; r < ep.ne1; ++r) {
                if (row_energy[(size_t)r] >= thresh && kept < (int64_t)keep) {
                    ep.hot_rows[(size_t)r] = 1;
                    kept++;
                }
            }
            if (kept > 0) hot_tensors_out++;
            hot_neurons_out += kept;
        }
    }

    struct pop_stats {
        double mean_rel = 0.0;
        double max_rel_seen = 0.0;
        double mom_norm = 0.0;
        int64_t active_neurons = 0;
        int64_t total_neurons = 0;
        int64_t modified_weights = 0;
        int64_t total_weights = 0;
    };

    // Apply (or preview without mutating cur/mom) a variance-reduced, neuron-localized, weight-sparse
    // population of EGGROLL directions with momentum, diagonal Fisher EWC resistance, and cumulative safety cap.
    pop_stats step_population(
        const std::vector<std::pair<uint64_t, float>> & dirs,
        int rank,
        float beta,
        float max_rel,
        bool commit_to_cur,
        float neuron_top_k = 1.0f,
        float weight_top_k = 1.0f,
        float ewc_scale = 0.25f,
        float max_cum_rel = 0.30f,
        bool use_hot_mask = false,
        const std::vector<std::string> & target_groups = {},
        int layer_min = 0,
        int layer_max = 99
    ) {
        pop_stats ps;
        double sum_rel = 0.0, mx = 0.0, mom_sq = 0.0;
        const float b = std::max(0.0f, std::min(0.95f, beta));
        const float one_m_b = 1.0f - b;
        const float nk = std::max(0.05f, std::min(1.0f, neuron_top_k));
        const float wk = std::max(0.05f, std::min(1.0f, weight_top_k));
        const float ewc = std::max(0.0f, ewc_scale);
        std::vector<float> row_e, row_e_sort, mag_buf;

        for (size_t idx = 0; idx < params.size(); ++idx) {
            auto & ep = params[idx];
            ps.total_neurons += ep.ne1;
            ps.total_weights += (int64_t)ep.ne;
            if (!tensor_in_filter(ep, target_groups, layer_min, layer_max) || dirs.empty()) {
                ggml_backend_tensor_set(ep.tensor, ep.cur.data(), 0, ep.ne * sizeof(float));
                continue;
            }
            const float rms_s = tensor_rms_scale(ep);
            const uint8_t * rmask = (use_hot_mask && ep.hot_rows.size() == (size_t)ep.ne1) ? ep.hot_rows.data() : nullptr;
            std::fill(ep.scratch.begin(), ep.scratch.end(), 0.0f);
            for (const auto & dw : dirs) {
                if (std::fabs(dw.second) > 1e-12f) {
                    add_eggroll_inplace(
                        ep.scratch.data(), ep.ne0, ep.ne1,
                        dw.second * rms_s, dw.first ^ tensor_salt(idx), rank, rmask
                    );
                }
            }

            // 1. Exact neuron-level (row) Top-K sparsification if not already masked by hot_rows
            std::vector<uint8_t> row_active((size_t)ep.ne1, (uint8_t)1);
            if (rmask) {
                for (int64_t r = 0; r < ep.ne1; ++r) row_active[(size_t)r] = rmask[r];
            } else if (nk < 0.999f && ep.ne1 > 2) {
                row_e.resize((size_t)ep.ne1);
                for (int64_t r = 0; r < ep.ne1; ++r) {
                    const float * grow = ep.scratch.data() + (size_t)r * (size_t)ep.ne0;
                    double gsq = 0.0;
                    for (int64_t c = 0; c < ep.ne0; ++c) gsq += (double)grow[c] * (double)grow[c];
                    row_e[(size_t)r] = (float)std::sqrt(gsq);
                }
                row_e_sort = row_e;
                size_t keep = std::max<size_t>(1, (size_t)std::ceil((double)ep.ne1 * (double)nk));
                size_t nth = (size_t)ep.ne1 - keep;
                std::nth_element(row_e_sort.begin(), row_e_sort.begin() + nth, row_e_sort.end());
                float rth = row_e_sort[nth];
                int64_t kept = 0;
                for (int64_t r = 0; r < ep.ne1; ++r) {
                    if (row_e[(size_t)r] >= rth && kept < (int64_t)keep) {
                        row_active[(size_t)r] = 1;
                        kept++;
                    } else {
                        row_active[(size_t)r] = 0;
                    }
                }
            }
            for (int64_t r = 0; r < ep.ne1; ++r) {
                if (row_active[(size_t)r]) {
                    ps.active_neurons++;
                } else {
                    std::memset(ep.scratch.data() + (size_t)r * (size_t)ep.ne0, 0, (size_t)ep.ne0 * sizeof(float));
                }
            }

            // 2. Exact weight-level Top-K sparsification inside active neurons (surgical precision!)
            float w_thresh = 0.0f;
            if (wk < 0.999f && ep.ne >= 32) {
                mag_buf.clear();
                mag_buf.reserve(ep.ne / 4 + 16);
                for (size_t i = 0; i < ep.ne; ++i) {
                    float a = std::fabs(ep.scratch[i]);
                    if (a > 1e-12f) mag_buf.push_back(a);
                }
                if (mag_buf.size() >= 16) {
                    size_t wkeep = std::max<size_t>(1, (size_t)std::ceil((double)mag_buf.size() * (double)wk));
                    size_t wnth = mag_buf.size() - wkeep;
                    std::nth_element(mag_buf.begin(), mag_buf.begin() + wnth, mag_buf.end());
                    w_thresh = mag_buf[wnth];
                }
            }

            // 3. Apply momentum + diagonal Fisher EWC elastic protection + per-step & cumulative trust balls
            double dsq = 0.0, csq = 0.0;
            for (size_t i = 0; i < ep.ne; ++i) {
                float g = ep.scratch[i];
                if (w_thresh > 0.0f && std::fabs(g) < w_thresh) g = 0.0f;
                if (g == 0.0f) {
                    ep.scratch[i] = ep.cur[i];
                    double d = (double)ep.cur[i] - (double)ep.orig[i];
                    double cd = (double)ep.cur[i] - (double)ep.init[i];
                    dsq += d * d;
                    csq += cd * cd;
                    continue;
                }
                // Diagonal empirical Fisher EWC resistance protects consolidated weights without slowing unused neurons
                if (ewc > 0.0f && i < ep.fisher.size()) {
                    g /= (1.0f + ewc * ep.fisher[i]);
                }
                float m_new = (b > 0.0f) ? (b * ep.mom[i] + one_m_b * g) : g;
                if (!std::isfinite(m_new)) m_new = 0.0f;
                float cand = ep.cur[i] + m_new;
                if (!std::isfinite(cand)) cand = ep.orig[i];
                ep.scratch[i] = cand;
                if (commit_to_cur) {
                    ep.mom[i] = m_new;
                }
                ps.modified_weights++;
                mom_sq += (double)m_new * (double)m_new;
                double d = (double)cand - (double)ep.orig[i];
                double cd = (double)cand - (double)ep.init[i];
                dsq += d * d;
                csq += cd * cd;
            }
            double rel = std::sqrt(dsq) / ep.orig_norm;
            if (rel > (double)max_rel) {
                float s = (float)((double)max_rel / rel);
                for (size_t i = 0; i < ep.ne; ++i) {
                    ep.scratch[i] = ep.orig[i] + (ep.scratch[i] - ep.orig[i]) * s;
                }
                rel = (double)max_rel;
            }
            // Hard cumulative manifold ceiling vs initial weights (prevents runaway drift across 100-1000+ gens!)
            if (max_cum_rel > 0.0f) {
                double crel = std::sqrt(csq) / ep.init_norm;
                if (crel > (double)max_cum_rel) {
                    float s = (float)((double)max_cum_rel / crel);
                    for (size_t i = 0; i < ep.ne; ++i) {
                        ep.scratch[i] = ep.init[i] + (ep.scratch[i] - ep.init[i]) * s;
                    }
                }
            }
            if (commit_to_cur) {
                std::memcpy(ep.cur.data(), ep.scratch.data(), ep.ne * sizeof(float));
                ggml_backend_tensor_set(ep.tensor, ep.cur.data(), 0, ep.ne * sizeof(float));
            } else {
                ggml_backend_tensor_set(ep.tensor, ep.scratch.data(), 0, ep.ne * sizeof(float));
            }
            sum_rel += rel;
            if (rel > mx) mx = rel;
        }
        ps.mean_rel = sum_rel / std::max<size_t>(1, params.size());
        ps.max_rel_seen = mx;
        ps.mom_norm = std::sqrt(mom_sq);
        return ps;
    }

    void apply(float scale, uint64_t seed, float max_rel, double & mean_rel, double & max_rel_seen, int rank = 4) {
        std::vector<std::pair<uint64_t, float>> dirs;
        if (std::fabs(scale) > 1e-12f) dirs.push_back({seed, scale});
        auto ps = step_population(dirs, rank, 0.0f, max_rel, true);
        mean_rel = ps.mean_rel;
        max_rel_seen = ps.max_rel_seen;
    }

    void restore() {
        for (auto & ep : params) {
            ep.cur = ep.orig;
            std::fill(ep.mom.begin(), ep.mom.end(), 0.0f);
        }
        push_cur();
    }

    // Murphy's Law instant 1-generation surgical rollback (reverts last committed gen in ~20 ms!)
    bool rollback_last_gen() {
        if (!has_prev_snapshot) return false;
        for (auto & ep : params) {
            ep.orig = ep.prev_orig;
            ep.cur = ep.prev_orig;
            ep.orig_norm = ep.prev_orig_norm;
            std::fill(ep.mom.begin(), ep.mom.end(), 0.0f);
        }
        has_prev_snapshot = false;
        if (committed_gens > 0) committed_gens--;
        rollback_count++;
        push_cur();
        return audit_experts() == expert_hash_orig;
    }

    bool save_and_commit(const std::string & path) {
        if (audit_experts() != expert_hash_orig) return false;
        if (!path.empty()) {
            FILE * f = std::fopen(path.c_str(), "wb");
            if (!f) return false;
            const char magic[8] = {'R','S','I','D','L','T','0','1'};
            uint32_t count = (uint32_t)params.size();
            std::fwrite(magic, 1, 8, f);
            std::fwrite(&count, sizeof(uint32_t), 1, f);
            std::vector<float> delta;
            for (const auto & ep : params) {
                uint32_t nlen = (uint32_t)ep.name.size();
                uint64_t ne = (uint64_t)ep.ne;
                std::fwrite(&nlen, sizeof(uint32_t), 1, f);
                std::fwrite(ep.name.data(), 1, nlen, f);
                std::fwrite(&ne, sizeof(uint64_t), 1, f);
                delta.resize(ep.ne);
                for (size_t i = 0; i < ep.ne; ++i) delta[i] = ep.cur[i] - ep.orig[i];
                std::fwrite(delta.data(), sizeof(float), ep.ne, f);
            }
            std::fclose(f);
        }
        for (auto & ep : params) {
            bool moved = false;
            const float inv_rms = 1.0f / std::max(1e-5f, tensor_rms_scale(ep));
            ep.prev_orig = ep.orig;
            ep.prev_orig_norm = ep.orig_norm;
            for (size_t i = 0; i < ep.ne; ++i) {
                float d = ep.cur[i] - ep.orig[i];
                if (std::fabs(d) > 1e-9f) {
                    moved = true;
                    float nd = d * inv_rms;
                    ep.fisher[i] = std::min(16.0f, 0.92f * ep.fisher[i] + 0.08f * nd * nd);
                } else {
                    ep.fisher[i] *= 0.98f;
                }
            }
            if (moved) ep.commit_count++;
            ep.orig = ep.cur;
            for (float & m : ep.mom) m *= 0.5f;
            double sq = 0.0;
            for (float v : ep.orig) sq += (double)v * (double)v;
            ep.orig_norm = std::sqrt(sq) + 1e-12;
        }
        has_prev_snapshot = true;
        committed_gens++;
        push_cur();
        return true;
    }

    bool load_and_commit_delta(const std::string & path, int & applied_out, double & max_rel_out) {
        applied_out = 0;
        max_rel_out = 0.0;
        if (audit_experts() != expert_hash_orig) return false;
        FILE * f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        char magic[8];
        uint32_t count = 0;
        if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "RSIDLT01", 8) != 0 ||
            std::fread(&count, sizeof(uint32_t), 1, f) != 1) {
            std::fclose(f);
            return false;
        }
        std::unordered_map<std::string, size_t> idx_map;
        for (size_t i = 0; i < params.size(); ++i) idx_map[params[i].name] = i;
        std::vector<std::pair<size_t, std::vector<float>>> staged;
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t nlen = 0; uint64_t ne = 0;
            if (std::fread(&nlen, 4, 1, f) != 1 || nlen > 512) { std::fclose(f); return false; }
            std::string name(nlen, '\0');
            if (std::fread(&name[0], 1, nlen, f) != nlen || std::fread(&ne, 8, 1, f) != 1) { std::fclose(f); return false; }
            std::vector<float> delta((size_t)ne);
            if (std::fread(delta.data(), sizeof(float), (size_t)ne, f) != (size_t)ne) { std::fclose(f); return false; }
            auto it = idx_map.find(name);
            if (it == idx_map.end() || params[it->second].ne != (size_t)ne) continue;
            for (float v : delta) { if (!std::isfinite(v)) { std::fclose(f); return false; } }
            staged.push_back({it->second, std::move(delta)});
        }
        std::fclose(f);
        for (const auto & item : staged) {
            auto & ep = params[item.first];
            double dsq = 0.0;
            for (size_t i = 0; i < ep.ne; ++i) {
                dsq += (double)item.second[i] * (double)item.second[i];
                ep.cur[i] = ep.orig[i] + item.second[i];
                ep.orig[i] = ep.cur[i];
            }
            double rel = std::sqrt(dsq) / ep.orig_norm;
            if (rel > max_rel_out) max_rel_out = rel;
            double sq = 0.0;
            for (float v : ep.orig) sq += (double)v * (double)v;
            ep.orig_norm = std::sqrt(sq) + 1e-12;
            applied_out++;
        }
        committed_gens++;
        push_cur();
        return audit_experts() == expert_hash_orig;
    }

    struct score_result {
        double avg_lp = -20.0;
        double hard_lp = -20.0;
        double entropy = 0.0;
        int32_t scored = 0;
        bool ok = false;
    };

    static score_result score_logprob(
        llama_context * ctx,
        const llama_vocab * vocab,
        int32_t seq_id,
        const std::vector<llama_token> & tokens,
        int32_t prompt_len
    ) {
        score_result res;
        const int32_t n_tok = (int32_t)tokens.size();
        if (n_tok <= 1 || prompt_len >= n_tok) return res;
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        llama_memory_t mem = llama_get_memory(ctx);
        llama_memory_seq_rm(mem, seq_id, -1, -1);

        llama_batch_ext * b = llama_batch_ext_init(ctx);
        if (!b) return res;

        const int32_t step_b = std::max<int32_t>(1, std::min<int32_t>((int32_t)llama_n_batch(ctx), 64));
        double sum_lp = 0.0;
        double sum_ent = 0.0;
        std::vector<double> tok_lps;
        tok_lps.reserve((size_t)std::max<int32_t>(1, n_tok - prompt_len));
        bool ok = true;

        // Fast prefill of prompt prefix [0 .. prompt_len - 2] with 0 output logits
        const int32_t prefill_b = std::max<int32_t>(1, (int32_t)llama_n_batch(ctx));
        const int32_t pre_end = std::max<int32_t>(0, prompt_len - 1);
        for (int32_t pos = 0; pos < pre_end && ok; pos += prefill_b) {
            int32_t chunk = std::min(prefill_b, pre_end - pos);
            llama_batch_ext_clear(b);
            for (int32_t i = 0; i < chunk; ++i) {
                int32_t idx = llama_batch_ext_add_token(b, seq_id, tokens[(size_t)(pos + i)]);
                llama_pos p = pos + i;
                llama_batch_ext_set_pos(b, idx, &p);
                llama_batch_ext_set_output_logits(b, idx, false);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { ok = false; break; }
        }

        // Batched completion scoring [prompt_len - 1 .. n_tok - 2] in chunks of <= 64 outputs
        for (int32_t pos = pre_end; pos < n_tok - 1 && ok; pos += step_b) {
            int32_t chunk = std::min(step_b, (n_tok - 1) - pos);
            llama_batch_ext_clear(b);
            std::vector<std::pair<int32_t, llama_token>> want;
            want.reserve((size_t)chunk);
            for (int32_t i = 0; i < chunk; ++i) {
                int32_t gpos = pos + i;
                int32_t idx = llama_batch_ext_add_token(b, seq_id, tokens[(size_t)gpos]);
                llama_pos p = gpos;
                llama_batch_ext_set_pos(b, idx, &p);
                llama_batch_ext_set_output_logits(b, idx, true);
                want.push_back({idx, tokens[(size_t)(gpos + 1)]});
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { ok = false; break; }
            for (const auto & wl : want) {
                const float * lg = llama_get_logits_ith(ctx, wl.first);
                if (!lg || wl.second < 0 || wl.second >= n_vocab) { ok = false; break; }
                float mx = lg[0];
                for (int32_t v = 1; v < n_vocab; ++v) if (lg[v] > mx) mx = lg[v];
                double denom = 0.0;
                double wsum = 0.0;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    double dv = (double)(lg[v] - mx);
                    double ev = std::exp(dv);
                    denom += ev;
                    wsum += ev * dv;
                }
                double logz = std::log(denom);
                double lp = (double)(lg[wl.second] - mx) - logz;
                double ent = std::max(0.0, logz - wsum / denom);
                sum_lp += lp;
                sum_ent += ent;
                tok_lps.push_back(lp);
            }
        }
        llama_batch_ext_free(b);
        llama_memory_seq_rm(mem, seq_id, -1, -1);
        if (ok && !tok_lps.empty()) {
            res.ok = true;
            res.scored = (int32_t)tok_lps.size();
            res.avg_lp = sum_lp / (double)res.scored;
            res.entropy = sum_ent / (double)res.scored;
            // Surprise-weighted credit assignment: mean of bottom 25% (highest-NLL pivotal decision tokens)
            size_t k = std::max<size_t>(1, (tok_lps.size() + 3) / 4);
            std::nth_element(tok_lps.begin(), tok_lps.begin() + k, tok_lps.end());
            double hard_sum = 0.0;
            for (size_t i = 0; i < k; ++i) hard_sum += tok_lps[i];
            res.hard_lp = hard_sum / (double)k;
        }
        return res;
    }
};
