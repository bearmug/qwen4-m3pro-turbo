// think_guard.h - Unified <think> budget and rolling-window loop-collapse guard.
// Shared between single-stream speculative decode (src/engine.mm) and batched serving (src/server.mm).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct ThinkBudget {
    static constexpr uint32_t kLoopN = 12u;
    static constexpr uint32_t kDefaultLoopWindow = 512u;
    static constexpr uint32_t kMaxLoopWindow = 65536u;
    static constexpr uint32_t kMaxPreviewM = 16u;

    int32_t think_open_id = 248068;
    int32_t think_close_id = 248069;

    bool in_think = false;
    uint32_t cap = 0;
    uint32_t reserve = 0;
    uint32_t loop_min_tokens = 0;
    uint32_t loop_repeat_12 = 0;
    uint32_t loop_window = kDefaultLoopWindow;  // 0 = legacy unbounded global window
    uint32_t loop_min_span = 1u;                // consecutive repeated 12-grams required (>= 1)

    uint32_t think_tokens_emitted = 0;
    uint32_t consec_repeat_hits = 0;
    bool legacy_loop_triggered = false;         // only used when loop_window == 0 (legacy unbounded mode)

    // Last kLoopN-1 tokens inside current <think> segment for O(1) 12-gram hashing.
    int32_t tail_toks[kLoopN]{};
    uint32_t tail_len = 0;

    // Rolling window of recent 12-gram hashes (ring buffer of capacity loop_window when loop_window > 0).
    std::vector<uint64_t> hash_ring{};
    uint32_t ring_head = 0;
    uint32_t ring_size = 0;
    std::unordered_map<uint64_t, uint32_t> g12_counts{};

    // Cap-aware reserve helper: keeps reserve active even on short max_new_tokens caps
    // without starving <think> (caps reserve at max(1, max_new_tokens / 4)).
    static uint32_t effective_reserve(uint32_t max_new_tokens, int raw_reserve) {
        if (raw_reserve <= 0 || max_new_tokens <= 1u) return 0u;
        const uint32_t quarter = std::max<uint32_t>(1u, max_new_tokens / 4u);
        return std::min<uint32_t>(static_cast<uint32_t>(raw_reserve), quarter);
    }

    static uint32_t resolve_window(int raw_window) {
        if (raw_window < 0) return kDefaultLoopWindow;
        return std::min<uint32_t>(static_cast<uint32_t>(raw_window), kMaxLoopWindow);
    }

    static uint32_t resolve_min_span(int raw_span) {
        return raw_span > 1 ? static_cast<uint32_t>(raw_span) : 1u;
    }

    ThinkBudget() = default;
    ThinkBudget(bool in_t, uint32_t c, uint32_t r, uint32_t lm = 0, uint32_t lr = 0,
                uint32_t lw = kDefaultLoopWindow, uint32_t ls = 1u,
                int32_t open_id = 248068, int32_t close_id = 248069)
        : think_open_id(open_id),
          think_close_id(close_id),
          in_think(in_t),
          cap(c),
          reserve(r),
          loop_min_tokens(lm),
          loop_repeat_12(lr),
          loop_window(std::min<uint32_t>(lw, kMaxLoopWindow)),
          loop_min_span(ls > 1u ? ls : 1u) {
        if (loop_enabled() && loop_window > 0u) {
            hash_ring.resize(loop_window, 0ULL);
        }
    }

    static uint64_t hash_12gram(const int32_t* p) {
        uint64_t h = 14695981039346656037ULL;
        for (uint32_t i = 0; i < kLoopN; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(p[i]));
            h *= 1099511628211ULL;
        }
        return h;
    }

    bool loop_enabled() const { return loop_min_tokens > 0u && loop_repeat_12 > 1u; }

    void reset_loop_state() {
        consec_repeat_hits = 0;
        legacy_loop_triggered = false;
        tail_len = 0;
        ring_head = 0;
        ring_size = 0;
        g12_counts.clear();
        if (loop_enabled() && loop_window > 0u && hash_ring.size() != loop_window) {
            hash_ring.assign(loop_window, 0ULL);
        }
    }

    void observe(int32_t tok) {
        if (tok == think_open_id) {
            in_think = true;
            think_tokens_emitted = 0;
            reset_loop_state();
        } else if (tok == think_close_id) {
            in_think = false;
            consec_repeat_hits = 0;
            legacy_loop_triggered = false;
        } else if (in_think) {
            ++think_tokens_emitted;
            if (loop_enabled()) {
                if (tail_len < kLoopN) {
                    tail_toks[tail_len++] = tok;
                } else {
                    std::memmove(tail_toks, tail_toks + 1, (kLoopN - 1u) * sizeof(int32_t));
                    tail_toks[kLoopN - 1u] = tok;
                }
                if (tail_len == kLoopN) {
                    const uint64_t h = hash_12gram(tail_toks);
                    if (loop_window > 0u) {
                        if (hash_ring.size() != loop_window) hash_ring.assign(loop_window, 0ULL);
                        if (ring_size == loop_window) {
                            const uint64_t old_h = hash_ring[ring_head];
                            auto it = g12_counts.find(old_h);
                            if (it != g12_counts.end()) {
                                if (it->second <= 1u) {
                                    g12_counts.erase(it);
                                } else {
                                    --(it->second);
                                }
                            }
                            hash_ring[ring_head] = h;
                            ring_head = (ring_head + 1u == loop_window) ? 0u : (ring_head + 1u);
                        } else {
                            const uint32_t idx = (ring_head + ring_size) % loop_window;
                            hash_ring[idx] = h;
                            ++ring_size;
                        }
                    }
                    const uint32_t c = ++g12_counts[h];
                    if (c >= loop_repeat_12) {
                        ++consec_repeat_hits;
                        if (loop_window == 0u && consec_repeat_hits >= loop_min_span) {
                            legacy_loop_triggered = true;
                        }
                    } else {
                        consec_repeat_hits = 0;
                    }
                }
            }
        }
    }

    bool loop_due_now() const {
        if (!loop_enabled() || think_tokens_emitted < loop_min_tokens) return false;
        if (loop_window == 0u) return legacy_loop_triggered;
        return consec_repeat_hits >= loop_min_span;
    }

    bool due(uint32_t remaining) const {
        if (!in_think) return false;
        if ((cap && think_tokens_emitted >= cap) || (reserve && remaining <= reserve)) return true;
        if (loop_due_now()) return true;
        return false;
    }

    // Zero-allocation speculative preview over draft tokens d[1..M-1].
    // Bit-exact with calling observe(d[i]) and checking due(remaining - i) step-by-step.
    uint32_t preview_force_row(const int32_t* d, uint32_t M, uint32_t remaining) const {
        bool p_in = in_think;
        uint32_t p_emitted = think_tokens_emitted;
        uint32_t p_consec = consec_repeat_hits;
        bool p_legacy_trig = legacy_loop_triggered;
        bool p_reset_counts = false;

        int32_t p_tail[kLoopN]{};
        uint32_t p_tail_len = tail_len;
        if (p_tail_len > 0u) {
            std::memcpy(p_tail, tail_toks, p_tail_len * sizeof(int32_t));
        }

        // Fixed stack overlay for at most 2 * (kMaxPreviewM) hash count deltas (+add / -evict).
        uint64_t overlay_keys[2u * kMaxPreviewM]{};
        int32_t overlay_delta[2u * kMaxPreviewM]{};
        uint32_t overlay_n = 0;

        // Track newly inserted ring hashes in preview in case loop_window < M (tiny unit-test windows).
        uint64_t p_new_hashes[kMaxPreviewM]{};
        uint32_t p_new_n = 0;
        uint32_t p_ring_head = ring_head;
        uint32_t p_ring_size = ring_size;
        uint32_t p_evicted_from_base = 0;  // how many initial elements of hash_ring have been evicted

        auto add_delta = [&](uint64_t key, int32_t delta) {
            for (uint32_t j = 0; j < overlay_n; ++j) {
                if (overlay_keys[j] == key) {
                    overlay_delta[j] += delta;
                    return;
                }
            }
            if (overlay_n < 2u * kMaxPreviewM) {
                overlay_keys[overlay_n] = key;
                overlay_delta[overlay_n] = delta;
                ++overlay_n;
            }
        };

        auto get_count = [&](uint64_t key) -> int64_t {
            int64_t base_c = 0;
            if (!p_reset_counts) {
                auto it = g12_counts.find(key);
                if (it != g12_counts.end()) base_c = static_cast<int64_t>(it->second);
            }
            for (uint32_t j = 0; j < overlay_n; ++j) {
                if (overlay_keys[j] == key) {
                    return base_c + static_cast<int64_t>(overlay_delta[j]);
                }
            }
            return base_c;
        };

        const bool track_loop = loop_enabled();
        const uint32_t step_limit = std::min<uint32_t>(M, kMaxPreviewM + 1u);
        for (uint32_t i = 1; i < step_limit; ++i) {
            const int32_t tok = d[i];
            if (tok == think_open_id) {
                p_in = true;
                p_emitted = 0;
                p_consec = 0;
                p_legacy_trig = false;
                p_reset_counts = true;
                p_tail_len = 0;
                overlay_n = 0;
                p_new_n = 0;
                p_ring_head = 0;
                p_ring_size = 0;
                p_evicted_from_base = 0;
            } else if (tok == think_close_id) {
                p_in = false;
                p_consec = 0;
                p_legacy_trig = false;
            } else if (p_in) {
                ++p_emitted;
                if (track_loop) {
                    if (p_tail_len < kLoopN) {
                        p_tail[p_tail_len++] = tok;
                    } else {
                        std::memmove(p_tail, p_tail + 1, (kLoopN - 1u) * sizeof(int32_t));
                        p_tail[kLoopN - 1u] = tok;
                    }
                    if (p_tail_len == kLoopN) {
                        const uint64_t h = hash_12gram(p_tail);
                        if (loop_window > 0u) {
                            if (p_ring_size == loop_window) {
                                uint64_t old_h = 0ULL;
                                if (!p_reset_counts && p_evicted_from_base < ring_size) {
                                    old_h = hash_ring[p_ring_head];
                                    ++p_evicted_from_base;
                                } else {
                                    const uint32_t new_idx =
                                        p_evicted_from_base >= ring_size ? (p_evicted_from_base - ring_size) : 0u;
                                    // If p_reset_counts, evict from p_new_hashes starting at 0.
                                    const uint32_t src_idx = p_reset_counts ? p_evicted_from_base : new_idx;
                                    if (src_idx < p_new_n) old_h = p_new_hashes[src_idx];
                                    ++p_evicted_from_base;
                                }
                                add_delta(old_h, -1);
                                p_ring_head = (p_ring_head + 1u == loop_window) ? 0u : (p_ring_head + 1u);
                            } else {
                                ++p_ring_size;
                            }
                            if (p_new_n < kMaxPreviewM) p_new_hashes[p_new_n++] = h;
                        }
                        add_delta(h, +1);
                        const int64_t c = get_count(h);
                        if (c >= static_cast<int64_t>(loop_repeat_12)) {
                            ++p_consec;
                            if (loop_window == 0u && p_consec >= loop_min_span) {
                                p_legacy_trig = true;
                            }
                        } else {
                            p_consec = 0;
                        }
                    }
                }
            }
            const uint32_t rem_i = (remaining > i) ? (remaining - i) : 0u;
            const bool p_loop_due =
                track_loop && p_emitted >= loop_min_tokens &&
                (loop_window == 0u ? p_legacy_trig : (p_consec >= loop_min_span));
            const bool is_due = p_in && ((cap && p_emitted >= cap) || (reserve && rem_i <= reserve) || p_loop_due);
            if (is_due) return i;
        }
        return M;
    }
};

}  // namespace qwen4
