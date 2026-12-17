// batch_quorum.h - Exact DeepConf token-confidence shadow telemetry and
// mathematically irreversible plurality quorum early-stopping for batched decode.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "sampler.h"

namespace qwen4 {

// Per-lane token confidence tracker implementing DeepConf (arXiv:2508.15260):
//   C_i = -(1/k) * sum_{j=1..k} log P_top32(j)
// High C_i corresponds to a sharply peaked (confident) distribution; low C_i corresponds
// to a flat (uncertain) distribution. Forced </think> closures are excluded by caller.
struct LaneConfidence {
    static constexpr uint32_t kConfTopK = 20u;
    static constexpr uint32_t kWin64 = 64u;
    static constexpr uint32_t kWin256 = 256u;
    static constexpr uint32_t kTail128 = 128u;

    uint32_t n_tokens = 0;
    double sum_conf = 0.0;
    double sum_sampled_prob = 0.0;
    double min_win64 = std::numeric_limits<double>::infinity();
    double min_win256 = std::numeric_limits<double>::infinity();

    std::vector<float> win64_ring{};
    uint32_t win64_pos = 0;
    double win64_sum = 0.0;

    std::vector<float> win256_ring{};
    uint32_t win256_pos = 0;
    double win256_sum = 0.0;

    std::vector<float> tail128_ring{};
    uint32_t tail128_pos = 0;
    double tail128_sum = 0.0;

    static float compute_topk_confidence(const TopKItem* items, uint32_t n_items, float temperature) {
        if (!items || n_items == 0u) return 0.0f;
        float vals[kTop32];
        uint32_t valid = 0;
        float max_v = -std::numeric_limits<float>::infinity();
        const uint32_t lim = std::min<uint32_t>(n_items, kTop32);
        for (uint32_t i = 0; i < lim; ++i) {
            if (items[i].idx == UINT32_MAX || !std::isfinite(items[i].val)) continue;
            vals[valid++] = items[i].val;
            if (items[i].val > max_v) max_v = items[i].val;
        }
        if (valid == 0u) return 0.0f;
        const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
        // Sort descending so top-k is exact even if GPU top32 output isn't strictly sorted.
        std::sort(vals, vals + valid, [](float a, float b) { return a > b; });
        double z = 0.0;
        double exps[kTop32];
        for (uint32_t i = 0; i < valid; ++i) {
            const double e = std::exp(static_cast<double>((vals[i] - max_v) * inv_t));
            exps[i] = e;
            z += e;
        }
        if (!(z > 0.0)) return 0.0f;
        const uint32_t k = std::min<uint32_t>(kConfTopK, valid);
        double neg_log_sum = 0.0;
        for (uint32_t i = 0; i < k; ++i) {
            const double p = std::max(1e-9, exps[i] / z);
            neg_log_sum += -std::log(p);
        }
        return static_cast<float>(neg_log_sum / static_cast<double>(k));
    }

    void observe(const TopKItem* items, uint32_t n_items, float temperature, float sampled_prob) {
        const float ci = compute_topk_confidence(items, n_items, temperature);
        if (win64_ring.empty()) {
            win64_ring.assign(kWin64, 0.0f);
            win256_ring.assign(kWin256, 0.0f);
            tail128_ring.assign(kTail128, 0.0f);
        }
        ++n_tokens;
        sum_conf += static_cast<double>(ci);
        sum_sampled_prob += static_cast<double>(sampled_prob);

        // Rolling W=64
        if (n_tokens > kWin64) win64_sum -= static_cast<double>(win64_ring[win64_pos]);
        win64_ring[win64_pos] = ci;
        win64_sum += static_cast<double>(ci);
        win64_pos = (win64_pos + 1u == kWin64) ? 0u : (win64_pos + 1u);
        if (n_tokens >= kWin64) {
            min_win64 = std::min(min_win64, win64_sum / static_cast<double>(kWin64));
        }

        // Rolling W=256
        if (n_tokens > kWin256) win256_sum -= static_cast<double>(win256_ring[win256_pos]);
        win256_ring[win256_pos] = ci;
        win256_sum += static_cast<double>(ci);
        win256_pos = (win256_pos + 1u == kWin256) ? 0u : (win256_pos + 1u);
        if (n_tokens >= kWin256) {
            min_win256 = std::min(min_win256, win256_sum / static_cast<double>(kWin256));
        }

        // Rolling tail=128
        if (n_tokens > kTail128) tail128_sum -= static_cast<double>(tail128_ring[tail128_pos]);
        tail128_ring[tail128_pos] = ci;
        tail128_sum += static_cast<double>(ci);
        tail128_pos = (tail128_pos + 1u == kTail128) ? 0u : (tail128_pos + 1u);
    }

    double conf_mean() const { return n_tokens ? (sum_conf / static_cast<double>(n_tokens)) : 0.0; }
    double sampled_prob_mean() const {
        return n_tokens ? (sum_sampled_prob / static_cast<double>(n_tokens)) : 0.0;
    }
    double conf_min_win64() const { return std::isfinite(min_win64) ? min_win64 : conf_mean(); }
    double conf_min_win256() const { return std::isfinite(min_win256) ? min_win256 : conf_mean(); }
    double conf_tail128() const {
        if (n_tokens == 0u) return 0.0;
        const uint32_t denom = std::min<uint32_t>(n_tokens, kTail128);
        return tail128_sum / static_cast<double>(denom);
    }
};

enum class QuorumMode : uint8_t {
    Off = 0,
    Mcq = 1,
    Boxed = 2,
    Auto = 3,
};

inline bool parse_quorum_mode(const std::string& s, QuorumMode* out) {
    if (!out) return false;
    std::string lo;
    lo.reserve(s.size());
    for (unsigned char c : s) lo.push_back(static_cast<char>(std::tolower(c)));
    if (lo.empty() || lo == "off" || lo == "none" || lo == "0" || lo == "false") {
        *out = QuorumMode::Off;
        return true;
    }
    if (lo == "mcq") {
        *out = QuorumMode::Mcq;
        return true;
    }
    if (lo == "boxed" || lo == "math") {
        *out = QuorumMode::Boxed;
        return true;
    }
    if (lo == "auto") {
        *out = QuorumMode::Auto;
        return true;
    }
    return false;
}

inline std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// Extract the last balanced \boxed{...} payload (normalized by trimming outer whitespace/$).
inline std::string extract_last_boxed(const std::string& text) {
    const std::string needle = "\\boxed{";
    size_t pos = text.rfind(needle);
    if (pos == std::string::npos) return "";
    size_t i = pos + needle.size();
    int depth = 1;
    std::string body;
    for (; i < text.size(); ++i) {
        char c = text[i];
        if (c == '{') {
            ++depth;
            body.push_back(c);
        } else if (c == '}') {
            --depth;
            if (depth == 0) break;
            body.push_back(c);
        } else {
            body.push_back(c);
        }
    }
    if (depth != 0) return "";
    std::string out = trim_ws(body);
    // Unwrap simple \text{...} or \mathrm{...} wrappers
    for (const char* prefix : {"\\text{", "\\mathrm{", "\\textbf{"}) {
        const size_t plen = std::strlen(prefix);
        if (out.size() > plen + 1 && out.compare(0, plen, prefix) == 0 && out.back() == '}') {
            out = trim_ws(out.substr(plen, out.size() - plen - 1));
        }
    }
    while (!out.empty() && out.front() == '$') out.erase(out.begin());
    while (!out.empty() && out.back() == '$') out.pop_back();
    out = trim_ws(out);
    // Canonicalize leading-zero pure integers (e.g. AIME "019" -> "19", keeping "0" as "0").
    if (out.size() > 1 && out.front() == '0' &&
        std::all_of(out.begin(), out.end(), [](unsigned char c) { return std::isdigit(c); })) {
        size_t nz = out.find_first_not_of('0');
        out = (nz == std::string::npos) ? "0" : out.substr(nz);
    }
    return out;
}

inline bool is_mcq_letter(char c) {
    return c >= 'A' && c <= 'J';
}

// Canonical MCQ choice extraction (A-J) matching GPQA / MMLU-Pro answer formats.
inline std::string extract_mcq_letter(const std::string& text) {
    // 1. \boxed{X} or \boxed{(X)}
    const std::string boxed = extract_last_boxed(text);
    if (boxed.size() == 1 && is_mcq_letter(boxed[0])) return boxed;
    if (boxed.size() == 3 && boxed[0] == '(' && is_mcq_letter(boxed[1]) && boxed[2] == ')') {
        return std::string(1, boxed[1]);
    }
    if (boxed.size() >= 2 && is_mcq_letter(boxed[0]) && (boxed[1] == '.' || boxed[1] == ')' || boxed[1] == ':')) {
        return std::string(1, boxed[0]);
    }

    // Helper: scan for explicit "answer is (X)" / "Answer: X" / "**X**" patterns (last occurrence wins).
    std::string lower;
    lower.reserve(text.size());
    for (unsigned char c : text) lower.push_back(static_cast<char>(std::tolower(c)));

    auto find_after_cue = [&](const std::string& cue) -> std::string {
        size_t p = lower.rfind(cue);
        if (p == std::string::npos) return "";
        size_t i = p + cue.size();
        // Skip spaces, punctuation, markdown bold, parens, quotes, "option"/"choice"
        for (int skip = 0; skip < 24 && i < text.size(); ++skip) {
            if (lower.compare(i, 6, "option") == 0) {
                i += 6;
                continue;
            }
            if (lower.compare(i, 6, "choice") == 0) {
                i += 6;
                continue;
            }
            char c = text[i];
            if (c == ' ' || c == '\t' || c == ':' || c == '*' || c == '(' || c == '[' || c == '$' || c == '"' ||
                c == '\'' || c == '`') {
                ++i;
                continue;
            }
            break;
        }
        if (i < text.size() && is_mcq_letter(text[i])) {
            const bool next_ok = (i + 1 >= text.size()) || !std::isalnum(static_cast<unsigned char>(text[i + 1]));
            if (next_ok) return std::string(1, text[i]);
        }
        return "";
    };

    for (const char* cue : {"final answer is", "the correct answer is", "correct answer is", "answer is",
                            "final answer:", "the answer:", "answer:"}) {
        std::string ans = find_after_cue(cue);
        if (!ans.empty()) return ans;
    }

    // Fallback: last line standalone "(X)" or "**X**" or "X" or "X."
    std::string trimmed = trim_ws(text);
    size_t nl = trimmed.rfind('\n');
    std::string tail = trim_ws(nl == std::string::npos ? trimmed : trimmed.substr(nl + 1));
    // Strip surrounding markdown *, `, (, ), ., $
    size_t a = 0, b = tail.size();
    while (a < b && (tail[a] == '*' || tail[a] == '`' || tail[a] == '(' || tail[a] == '$')) ++a;
    while (b > a && (tail[b - 1] == '*' || tail[b - 1] == '`' || tail[b - 1] == ')' || tail[b - 1] == '.' ||
                     tail[b - 1] == '$')) {
        --b;
    }
    if (b == a + 1 && is_mcq_letter(tail[a])) return std::string(1, tail[a]);
    return "";
}

inline std::string extract_quorum_answer(QuorumMode mode, const std::string& visible_text) {
    if (mode == QuorumMode::Off || visible_text.empty()) return "";
    if (mode == QuorumMode::Mcq) return extract_mcq_letter(visible_text);
    if (mode == QuorumMode::Boxed) return extract_last_boxed(visible_text);
    // Auto: prefer \boxed{...} if present; else MCQ letter extraction.
    std::string boxed = extract_last_boxed(visible_text);
    if (!boxed.empty()) {
        if (boxed.size() == 3 && boxed[0] == '(' && is_mcq_letter(boxed[1]) && boxed[2] == ')') {
            return std::string(1, boxed[1]);
        }
        return boxed;
    }
    return extract_mcq_letter(visible_text);
}

struct QuorumState {
    QuorumMode mode = QuorumMode::Off;
    uint32_t total_n = 1;
    uint32_t min_agree = 0;  // 0 => default mathematical irreversibility (c1 > c2 + active && c1 >= 2)
    std::unordered_map<std::string, uint32_t> votes{};
    bool triggered = false;
    std::string winner{};
    uint32_t winner_votes = 0;

    QuorumState() = default;
    QuorumState(QuorumMode m, uint32_t n, uint32_t min_a = 0) : mode(m), total_n(n), min_agree(min_a) {}

    bool enabled() const { return mode != QuorumMode::Off && total_n >= 3u; }

    // Record a lane that finished (clean EOS or length cap). Only cleanly stopped lanes with a
    // valid extracted answer cast a vote; non-voting finished lanes still decrement `active`.
    void record_finished_lane(bool clean_stop, const std::string& visible_text) {
        if (!enabled() || !clean_stop) return;
        std::string ans = extract_quorum_answer(mode, visible_text);
        if (!ans.empty()) {
            ++votes[ans];
        }
    }

    // Exact irreversible unweighted plurality check:
    // Leader is mathematically guaranteed to win unweighted plurality regardless of remaining
    // active lanes iff c1 > c2 + active (with c1 >= max(2, min_agree)).
    bool check_irreversible(uint32_t active_lanes) {
        if (!enabled() || active_lanes == 0u || votes.empty()) return false;
        std::string best_ans;
        uint32_t c1 = 0, c2 = 0;
        for (const auto& kv : votes) {
            if (kv.second > c1) {
                c2 = c1;
                c1 = kv.second;
                best_ans = kv.first;
            } else if (kv.second > c2) {
                c2 = kv.second;
            }
        }
        const uint32_t floor_req = std::max<uint32_t>(2u, min_agree);
        if (c1 >= floor_req && c1 > c2 + active_lanes) {
            triggered = true;
            winner = std::move(best_ans);
            winner_votes = c1;
            return true;
        }
        return false;
    }
};

}  // namespace qwen4
