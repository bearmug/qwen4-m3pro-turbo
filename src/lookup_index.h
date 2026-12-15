// lookup_index.h - Online Suffix Automaton (SAMD) prompt-lookup proposer & decayed acceptance estimator.
// Suffix automaton maintains the most recent earlier occurrence of the longest suffix in [3..64] tokens
// in amortized O(1) per appended token (<= 64 link steps).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace qwen4 {

class LookupIndex final {
public:
    static constexpr uint32_t kMinimumMatch = 3;
    static constexpr uint32_t kLongestMatch = 64;

    struct Match final {
        uint32_t length = 0;  // 0 if no match, else in [kMinimumMatch .. kLongestMatch]
        uint32_t end = 0;     // index in tokens_ of earlier occurrence's last token
    };

    LookupIndex() { clear(); }

    void clear() {
        tokens_.clear();
        states_.assign(1, State{});
        edges_.clear();
        slots_.assign(kInitialSlots, 0u);
        last_ = 0;
        capped_ = 0;
        match_ = {};
    }

    void append(const int32_t* tokens, size_t n) {
        if (!tokens || n == 0) return;
        for (size_t i = 0; i < n; ++i) extend(static_cast<uint32_t>(tokens[i]));
    }

    void append_one(int32_t token) { extend(static_cast<uint32_t>(token)); }

    size_t size() const noexcept { return tokens_.size(); }
    const std::vector<uint32_t>& tokens() const noexcept { return tokens_; }
    void rewind(size_t new_size) {
        if (new_size >= tokens_.size()) return;
        std::vector<uint32_t> saved(tokens_.begin(), tokens_.begin() + static_cast<std::ptrdiff_t>(new_size));
        clear();
        for (uint32_t t : saved) extend(t);
    }
    Match match() const noexcept { return match_; }

    // Copies up to `count` tokens immediately following match_.end into `out` and returns the count.
    uint32_t copy_proposals(int32_t* out, uint32_t count) const noexcept {
        if (!match_.length || !out || count == 0) return 0;
        const size_t begin = static_cast<size_t>(match_.end) + 1;
        if (begin >= tokens_.size()) return 0;
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(count, tokens_.size() - begin));
        for (uint32_t i = 0; i < n; ++i) out[i] = static_cast<int32_t>(tokens_[begin + i]);
        return n;
    }

private:
    static constexpr uint32_t kNone = UINT32_MAX;
    static constexpr uint32_t kInitialSlots = 1024;

    struct State final {
        uint32_t length = 0;
        uint32_t link = kNone;
        uint32_t edges = kNone;
        uint32_t recent = 0;
    };
    struct Edge final {
        uint32_t from = 0;
        uint32_t token = 0;
        uint32_t to = 0;
        uint32_t next = kNone;
    };

    static uint64_t slot_hash(uint32_t from, uint32_t token) noexcept {
        uint64_t key = (static_cast<uint64_t>(from) << 32) | token;
        key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
        key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
        return key ^ (key >> 31);
    }

    uint32_t find_edge(uint32_t state, uint32_t token) const noexcept {
        const uint64_t mask = slots_.size() - 1;
        for (uint64_t slot = slot_hash(state, token) & mask;; slot = (slot + 1) & mask) {
            const uint32_t entry = slots_[slot];
            if (!entry) return kNone;
            const Edge& e = edges_[entry - 1];
            if (e.from == state && e.token == token) return entry - 1;
        }
    }

    void place_edge(uint32_t edge) noexcept {
        const uint64_t mask = slots_.size() - 1;
        uint64_t slot = slot_hash(edges_[edge].from, edges_[edge].token) & mask;
        while (slots_[slot]) slot = (slot + 1) & mask;
        slots_[slot] = edge + 1;
    }

    void connect(uint32_t from, uint32_t token, uint32_t to) {
        const uint32_t edge = static_cast<uint32_t>(edges_.size());
        edges_.push_back({from, token, to, states_[from].edges});
        states_[from].edges = edge;
        if (2 * edges_.size() > slots_.size()) {
            slots_.assign(2 * slots_.size(), 0u);
            for (uint32_t i = 0; i < edges_.size(); ++i) place_edge(i);
        } else {
            place_edge(edge);
        }
    }

    void extend(uint32_t token) {
        const uint32_t pos = static_cast<uint32_t>(tokens_.size());
        tokens_.push_back(token);
        const uint32_t cur = static_cast<uint32_t>(states_.size());
        states_.push_back({states_[last_].length + 1, 0, kNone, pos});
        uint32_t st = last_;
        for (; st != kNone && find_edge(st, token) == kNone; st = states_[st].link) {
            connect(st, token, cur);
        }
        if (st != kNone) {
            const uint32_t next = edges_[find_edge(st, token)].to;
            if (states_[st].length + 1 == states_[next].length) {
                states_[cur].link = next;
            } else {
                const uint32_t clone = static_cast<uint32_t>(states_.size());
                states_.push_back({states_[st].length + 1, states_[next].link, kNone, states_[next].recent});
                for (uint32_t e = states_[next].edges; e != kNone; e = edges_[e].next) {
                    connect(clone, edges_[e].token, edges_[e].to);
                }
                for (; st != kNone; st = states_[st].link) {
                    const uint32_t ei = find_edge(st, token);
                    if (ei == kNone || edges_[ei].to != next) break;
                    edges_[ei].to = clone;
                }
                states_[next].link = clone;
                states_[cur].link = clone;
            }
        }
        last_ = cur;

        if (pos < kLongestMatch) {
            capped_ = cur;
        } else {
            uint32_t held = capped_;
            while (states_[held].link != kNone && states_[states_[held].link].length >= kLongestMatch) {
                held = states_[held].link;
            }
            if (states_[held].link != kNone && states_[states_[held].link].length == kLongestMatch - 1) {
                held = states_[held].link;
            }
            const uint32_t edge_id = find_edge(held, token);
            capped_ = (edge_id != kNone) ? edges_[edge_id].to : 0u;
        }

        const uint32_t repeated = states_[cur].link;
        const uint32_t len = states_[repeated].length;
        match_ = (len < kMinimumMatch)
                     ? Match{}
                     : Match{std::min(len, kLongestMatch), states_[len > kLongestMatch ? capped_ : repeated].recent};

        for (st = capped_; st != kNone && states_[st].length >= kMinimumMatch; st = states_[st].link) {
            states_[st].recent = pos;
        }
    }

    std::vector<uint32_t> tokens_;
    std::vector<State> states_;
    std::vector<Edge> edges_;
    std::vector<uint32_t> slots_;
    uint32_t last_ = 0;
    uint32_t capped_ = 0;
    Match match_{};
};

// Decayed online lookup acceptance estimator seeded with L2-fitted Qwen3.x probabilities
// (Empirical suffix-match agreement prior column over 6 length buckets x 6 depth buckets).
class LookupAcceptance final {
public:
    static constexpr uint32_t kLenBuckets = 6;
    static constexpr uint32_t kDepthBuckets = 6;
    static constexpr float kPriorLabels = 4.0f;
    static constexpr float kHalfLife = 4096.0f;

    // Length buckets: {3}, {4-7}, {8-15}, {16-31}, {32-63}, {64}.
    // Depth buckets:  {0}, {1}, {2-3}, {4-7}, {8-15}, {16+}.
    static constexpr float kPrior[kLenBuckets][kDepthBuckets] = {
        {0.648f, 0.709f, 0.787f, 0.830f, 0.856f, 0.911f},
        {0.749f, 0.798f, 0.857f, 0.888f, 0.906f, 0.943f},
        {0.812f, 0.851f, 0.897f, 0.920f, 0.933f, 0.960f},
        {0.867f, 0.896f, 0.929f, 0.946f, 0.955f, 0.973f},
        {0.935f, 0.950f, 0.967f, 0.975f, 0.979f, 0.988f},
        {0.993f, 0.995f, 0.997f, 0.997f, 0.998f, 0.999f},
    };

    static uint32_t length_bucket(uint32_t length) noexcept {
        if (length < LookupIndex::kMinimumMatch) return 0;
        if (length == 3) return 0;
        if (length <= 7) return 1;
        if (length <= 15) return 2;
        if (length <= 31) return 3;
        if (length <= 63) return 4;
        return 5;
    }

    static uint32_t depth_bucket(uint32_t depth) noexcept {
        if (depth == 0) return 0;
        if (depth == 1) return 1;
        if (depth <= 3) return 2;
        if (depth <= 7) return 3;
        if (depth <= 15) return 4;
        return 5;
    }

    float rate(uint32_t match_len, uint32_t depth) const noexcept {
        const uint32_t lb = length_bucket(match_len);
        const uint32_t db = depth_bucket(depth);
        const auto& c = cells_[lb][db];
        return (kPrior[lb][db] * kPriorLabels + c.accepted) / (kPriorLabels + c.total);
    }

    // Expected tokens verified+emitted (1 anchor + accepted drafts) for a chain of `k` lookup proposals.
    double expected_emitted(uint32_t match_len, uint32_t k) const noexcept {
        double e = 1.0;
        double prod = 1.0;
        for (uint32_t d = 0; d < k; ++d) {
            prod *= static_cast<double>(rate(match_len, d));
            e += prod;
        }
        return e;
    }

    void observe(uint32_t match_len, uint32_t proposed, uint32_t accepted) noexcept {
        if (match_len < LookupIndex::kMinimumMatch || proposed == 0) return;
        const uint32_t labels = std::min(proposed, accepted + 1u);
        const float decay = std::exp2(-static_cast<float>(labels) / kHalfLife);
        const uint32_t lb = length_bucket(match_len);
        for (auto& row : cells_) {
            for (auto& c : row) {
                c.accepted *= decay;
                c.total *= decay;
            }
        }
        for (uint32_t d = 0; d < labels; ++d) {
            auto& c = cells_[lb][depth_bucket(d)];
            c.total += 1.0f;
            if (d < accepted) c.accepted += 1.0f;
        }
    }

private:
    struct Cell final {
        float accepted = 0.0f;
        float total = 0.0f;
    };
    std::array<std::array<Cell, kDepthBuckets>, kLenBuckets> cells_{};
};

}  // namespace qwen4
