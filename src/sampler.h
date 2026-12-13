// sampler.h - Deterministic seeded top-k / min-p / top-p sampling & lossless speculative rejection helper.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace qwen4 {

struct SamplingParams {
    float temperature = 0.0f;  // <= 0 => greedy argmax
    float top_p = 1.0f;        // (0, 1]
    int32_t top_k = 0;         // <= 0 => disabled
    float min_p = 0.0f;        // [0, 1)
    uint64_t seed = 0;
    bool has_seed = false;
};

// Host mirrors for mtp_verify.metal. Each tile produces one sorted list of 32 items.
inline constexpr uint32_t kTop32 = 32, kTop32Threads = 256, kTop32Tile = 1024;
inline constexpr uint32_t kTop32PartialStride = kTop32 + 1;  // lists plus one head per tile
constexpr uint32_t top32_parts(uint32_t n) { return (n + kTop32Tile - 1) / kTop32Tile; }
struct TopKItem { float val; uint32_t idx; };
struct TopKParams { uint32_t N, parts, remap_cut, special_base; };
static_assert(sizeof(TopKItem) == 8 && sizeof(TopKParams) == 16);

inline bool use_top32(const SamplingParams& sp) { return sp.top_k > 0 && sp.top_k <= int32_t(kTop32); }

struct Candidate {
    int32_t id = 0;
    float val = 0.0f;
};

struct CandidateDist {
    std::vector<Candidate> items;  // sorted descending by normalized probability

    float prob_of(int32_t id) const {
        for (const Candidate& c : items) {
            if (c.id == id) return c.val;
        }
        return 0.0f;
    }
};

// Same candidate interface as CandidateDist, without allocations for the compact GPU path.
struct SparseItems {
    std::array<Candidate, kTop32> data{};
    size_t count = 0;
    bool empty() const { return count == 0; }
    size_t size() const { return count; }
    void resize(size_t n) { count = n; }
    void push_back(Candidate c) { data[count++] = c; }
    Candidate* begin() { return data.data(); }
    Candidate* end() { return begin() + count; }
    const Candidate* begin() const { return data.data(); }
    const Candidate* end() const { return begin() + count; }
    Candidate& operator[](size_t i) { return data[i]; }
    const Candidate& operator[](size_t i) const { return data[i]; }
    const Candidate& back() const { return data[count - 1]; }
};

struct SparseDist {
    SparseItems items;  // sorted by descending logit, then ascending ID
    float prob_of(int32_t id) const {
        for (const Candidate& c : items) {
            if (c.id == id) return c.val;
        }
        return 0.0f;
    }
};

// Run exactly the same weight arithmetic and truncation on CPU and GPU-selected candidates.
template <typename Items>
inline void normalize_and_filter(Items& items, const SamplingParams& sp) {
    const float m = items[0].val;
    const float inv_t = 1.0f / sp.temperature;
    double sum_w = 0.0;
    for (Candidate& c : items) {
        const double w = std::exp(static_cast<double>(c.val - m) * static_cast<double>(inv_t));
        c.val = static_cast<float>(w);
        sum_w += w;
    }
    if (sum_w <= 0.0 || !std::isfinite(sum_w)) {
        items.resize(1);
        items[0].val = 1.0f;
        return;
    }
    const float inv_sum = static_cast<float>(1.0 / sum_w);
    for (Candidate& c : items) c.val *= inv_sum;

    auto truncate = [&](size_t keep) {
        if (keep == items.size()) return;
        items.resize(keep);
        double renorm = 0.0;
        for (const Candidate& c : items) renorm += c.val;
        if (renorm > 0.0) {
            const float inv_r = static_cast<float>(1.0 / renorm);
            for (Candidate& c : items) c.val *= inv_r;
        }
    };
    if (sp.min_p > 0.0f && items.size() > 1) {
        const float cutoff = sp.min_p * items[0].val;
        size_t keep = 1;
        while (keep < items.size() && items[keep].val >= cutoff) ++keep;
        truncate(keep);
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f && items.size() > 1) {
        double cum = 0.0;
        size_t keep = 0;
        while (keep < items.size()) {
            cum += items[keep++].val;
            if (cum >= static_cast<double>(sp.top_p)) break;
        }
        truncate(keep);
    }
}

inline bool candidate_precedes(const Candidate& a, const Candidate& b) {
    if (a.val != b.val) return a.val > b.val;
    return a.id < b.id;
}

// Pass the original vocabulary size for a compacted list; otherwise items describe the full vocabulary.
// For a compacted list, top_k must be enabled and not exceed the number of input slots.
inline SparseDist build_sparse_distribution(const TopKItem* items, int n_items, const SamplingParams& sp,
                                            size_t vocab_size = 0) {
    SparseDist dist;
    if (!items || n_items <= 0) return dist;
    if (!vocab_size) vocab_size = static_cast<size_t>(n_items);
    auto& out = dist.items;
    for (int i = 0; i < std::min(n_items, int(kTop32)); ++i) {
        if (items[i].idx != UINT32_MAX && !std::isnan(items[i].val))
            out.push_back({static_cast<int32_t>(items[i].idx), items[i].val});
    }
    std::sort(out.begin(), out.end(), candidate_precedes);
    const bool has_top_k = sp.top_k > 0 && static_cast<size_t>(sp.top_k) < vocab_size;
    if (out.empty() || ((sp.temperature <= 0.0f || !has_top_k) &&
                        out[0].val == -std::numeric_limits<float>::infinity()) ||
        (!has_top_k && sp.temperature > 0.0f && !std::isfinite(out[0].val))) {
        out.resize(1);
        out[0] = {0, 1.0f};
        return dist;
    }
    if (sp.temperature <= 0.0f) {
        out.resize(1);
        out[0].val = 1.0f;
        return dist;
    }
    if (has_top_k) {
        out.resize(std::min(out.size(), static_cast<size_t>(sp.top_k)));
    } else {
        const float thresh = out[0].val + sp.temperature * std::log(std::max(sp.min_p, 1e-7f));
        size_t keep = 1;
        while (keep < out.size() && out[keep].val >= thresh) ++keep;
        out.resize(keep);
    }
    normalize_and_filter(out, sp);
    return dist;
}

// Interpret the stored float probabilities as weights and use the same double normalizer for
// drawing, acceptance, and the residual. This avoids assigning roundoff mass to the last ID.
template <typename Dist>
inline double distribution_mass(const Dist& d) {
    double sum = 0.0;
    for (const Candidate& c : d.items) sum += c.val;
    return sum;
}

template <typename Items, typename Weight>
inline Candidate draw_weighted(const Items& items, Weight weight, double mass, std::mt19937_64& rng) {
    if (items.empty()) return {};
    if (items.size() == 1) return *items.begin();
    const double u = std::uniform_real_distribution<double>(0.0, mass)(rng);
    double cum = 0.0;
    Candidate last{};
    for (const Candidate& c : items) {
        const double w = weight(c);
        if (w <= 0.0) continue;
        cum += w;
        if (u < cum) return c;
        last = c;
    }
    return last;
}

template <typename Dist>
inline Candidate draw_distribution(const Dist& d, double mass, std::mt19937_64& rng) {
    return draw_weighted(d.items, [](const Candidate& c) { return c.val; }, mass, rng);
}

inline std::pair<int32_t, float> sample_sparse(const SparseDist& q, std::mt19937_64& rng) {
    const double mass = distribution_mass(q);
    const Candidate d = draw_distribution(q, mass, rng);
    return {d.id, mass > 0.0 ? static_cast<float>(d.val / mass) : 0.0f};
}

template <typename Dist>
inline double speculative_alpha(const Dist& p, const Dist& q, int32_t draft_id) {
    const double q_d = q.prob_of(draft_id);
    if (q_d <= 0.0) return 0.0;
    const double p_d = p.prob_of(draft_id) / distribution_mass(p);
    return std::min(1.0, p_d / (q_d / distribution_mass(q)));
}

template <typename Dist, typename Lookup>
inline int32_t sample_positive_residual(const Dist& p, double q_mass, Lookup q_weight, std::mt19937_64& rng) {
    const double p_mass = distribution_mass(p);
    if (p_mass <= 0.0) return 0;
    const double inv_p = 1.0 / p_mass, inv_q = q_mass > 0.0 ? 1.0 / q_mass : 0.0;
    const auto weight = [&](const Candidate& c) {
        return std::max(0.0, c.val * inv_p - q_weight(c.id) * inv_q);
    };
    double residual_mass = 0.0;
    for (const Candidate& c : p.items) residual_mass += weight(c);
    if (residual_mass <= 1e-12) return draw_distribution(p, p_mass, rng).id;
    return draw_weighted(p.items, weight, residual_mass, rng).id;
}

inline int32_t sample_residual_sparse(const SparseDist& p, const SparseDist& q, std::mt19937_64& rng) {
    return sample_positive_residual(p, distribution_mass(q), [&](int32_t id) { return q.prob_of(id); }, rng);
}

inline int32_t sample_residual_full(const CandidateDist& p, const CandidateDist& q, size_t vocab_size,
                                    std::mt19937_64& rng) {
    // O(vocab + |p| + |q|), not a linear q search per p item for an uncapped vocabulary.
    std::vector<float> weights(vocab_size, 0.0f);
    for (const Candidate& c : q.items) weights[c.id] = c.val;
    return sample_positive_residual(p, distribution_mass(q), [&](int32_t id) { return weights[id]; }, rng);
}

inline CandidateDist build_distribution(const float* logits, size_t vocab_size, const SamplingParams& sp) {
    CandidateDist dist;
    if (!logits || vocab_size == 0) return dist;

    if (sp.temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_val = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = logits[i];
            if (!std::isnan(v) && v > best_val) {
                best_val = v;
                best_id = static_cast<int32_t>(i);
            }
        }
        dist.items.push_back(Candidate{best_id, 1.0f});
        return dist;
    }

    auto& items = dist.items;
    if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < vocab_size) {
        const size_t K = static_cast<size_t>(sp.top_k);
        items.reserve(K);
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = logits[i];
            if (std::isnan(v)) continue;
            if (items.size() < K) {
                items.push_back(Candidate{static_cast<int32_t>(i), v});
                if (items.size() == K) {
                    // Maintain items[0] as smallest via min-heap on logit value (larger id popped first on tie).
                    auto cmp = [](const Candidate& a, const Candidate& b) {
                        if (a.val != b.val) return a.val > b.val;
                        return a.id < b.id;
                    };
                    std::make_heap(items.begin(), items.end(), cmp);
                }
            } else if (v > items.front().val) {
                auto cmp = [](const Candidate& a, const Candidate& b) {
                    if (a.val != b.val) return a.val > b.val;
                    return a.id < b.id;
                };
                std::pop_heap(items.begin(), items.end(), cmp);
                items.back() = Candidate{static_cast<int32_t>(i), v};
                std::push_heap(items.begin(), items.end(), cmp);
            }
        }
    } else {
        float max_val = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = logits[i];
            if (!std::isnan(v) && v > max_val) max_val = v;
        }
        if (!std::isfinite(max_val)) {
            items.push_back(Candidate{0, 1.0f});
            return dist;
        }
        const float rel_floor = std::max(sp.min_p, 1e-7f);
        const float thresh = max_val + sp.temperature * std::log(rel_floor);
        for (size_t i = 0; i < vocab_size; ++i) {
            const float v = logits[i];
            if (!std::isnan(v) && v >= thresh) {
                items.push_back(Candidate{static_cast<int32_t>(i), v});
            }
        }
    }

    if (items.empty()) {
        items.push_back(Candidate{0, 1.0f});
        return dist;
    }

    std::sort(items.begin(), items.end(), candidate_precedes);
    normalize_and_filter(items, sp);

    return dist;
}

// The B5 point-mass path retains its sampling arithmetic, ordering and RNG consumption.
template <typename Dist>
inline int32_t sample_from_dist(const Dist& d, std::mt19937_64& rng) {
    if (d.items.empty()) return 0;
    if (d.items.size() == 1) return d.items[0].id;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double u = uni(rng);
    double cum = 0.0;
    for (const Candidate& c : d.items) {
        cum += static_cast<double>(c.val);
        if (u < cum) return c.id;
    }
    return d.items.back().id;
}

template <typename Dist>
inline int32_t sample_residual(const Dist& d, int32_t rejected_id, float p_rejected, std::mt19937_64& rng) {
    if (d.items.empty()) return 0;
    double rem = 1.0 - static_cast<double>(p_rejected);
    if (rem <= 1e-12) {
        for (const Candidate& c : d.items) {
            if (c.id != rejected_id) return c.id;
        }
        return d.items[0].id;
    }
    std::uniform_real_distribution<double> uni(0.0, rem);
    const double u = uni(rng);
    double cum = 0.0;
    int32_t last_non_rej = d.items[0].id;
    for (const Candidate& c : d.items) {
        if (c.id == rejected_id) continue;
        last_non_rej = c.id;
        cum += static_cast<double>(c.val);
        if (u < cum) return c.id;
    }
    return last_non_rej;
}

inline int32_t sample_logits(const float* logits, size_t vocab_size, const SamplingParams& sp, std::mt19937_64& rng) {
    const CandidateDist d = build_distribution(logits, vocab_size, sp);
    return sample_from_dist(d, rng);
}

}  // namespace qwen4
