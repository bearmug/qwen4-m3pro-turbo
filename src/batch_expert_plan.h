// batch_expert_plan.h - Zero-dependency C++20 batch-aware MoE expert grouping &
// optional OEA/XShare/BASE union-capping planner for Qwen4-35B-A3B (256 experts, K=8).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace qwen4 {

struct BatchExpertPlan {
    // Per-token selected expert IDs [B * K] and normalized weights [B * K].
    std::vector<uint16_t> token_expert_ids;
    std::vector<float> token_expert_weights;
    // Deduplicated active expert list (sorted) for grouped weight-fetch dispatch.
    std::vector<uint16_t> unique_experts;
    // CSR-style inverted index: for unique_experts[u], tokens at offsets [csr_off[u], csr_off[u+1]).
    std::vector<uint32_t> csr_offsets;
    std::vector<uint32_t> csr_token_slots;  // encodes (b * K + slot)
    uint32_t batch_size = 0;
    uint32_t top_k = 0;
};

inline BatchExpertPlan build_grouped_expert_plan(
    const std::vector<uint16_t>& ids,
    const std::vector<float>& weights,
    uint32_t B,
    uint32_t K,
    uint32_t n_experts = 256
) {
    BatchExpertPlan plan;
    plan.token_expert_ids = ids;
    plan.token_expert_weights = weights;
    plan.batch_size = B;
    plan.top_k = K;

    std::vector<uint32_t> counts(n_experts, 0);
    for (uint16_t e : ids) {
        if (e < n_experts) counts[e]++;
    }
    std::vector<int32_t> e_to_u(n_experts, -1);
    for (uint32_t e = 0; e < n_experts; ++e) {
        if (counts[e] > 0) {
            e_to_u[e] = static_cast<int32_t>(plan.unique_experts.size());
            plan.unique_experts.push_back(static_cast<uint16_t>(e));
        }
    }
    const size_t U = plan.unique_experts.size();
    plan.csr_offsets.assign(U + 1, 0);
    for (size_t u = 0; u < U; ++u) {
        plan.csr_offsets[u + 1] = plan.csr_offsets[u] + counts[plan.unique_experts[u]];
    }
    plan.csr_token_slots.assign(B * K, 0);
    std::vector<uint32_t> cursor = plan.csr_offsets;
    for (uint32_t idx = 0; idx < B * K; ++idx) {
        int32_t u = e_to_u[ids[idx]];
        plan.csr_token_slots[cursor[u]++] = idx;
    }
    return plan;
}

// Compute softmax probabilities row-wise from router logits [B * E].
inline void softmax_rows(const float* logits, std::vector<float>& probs, uint32_t B, uint32_t E) {
    probs.resize(static_cast<size_t>(B) * E);
    for (uint32_t b = 0; b < B; ++b) {
        const float* row = logits + static_cast<size_t>(b) * E;
        float* out = probs.data() + static_cast<size_t>(b) * E;
        float m = -std::numeric_limits<float>::infinity();
        for (uint32_t e = 0; e < E; ++e) m = std::max(m, row[e]);
        float sum = 0.0f;
        for (uint32_t e = 0; e < E; ++e) {
            out[e] = std::exp(row[e] - m);
            sum += out[e];
        }
        const float inv = 1.0f / std::max(sum, 1e-12f);
        for (uint32_t e = 0; e < E; ++e) out[e] *= inv;
    }
}

// Exact Top-K batch routing + CSR grouping (Arm A).
inline BatchExpertPlan plan_batch_experts_exact(
    const float* router_logits,
    uint32_t B,
    uint32_t E = 256,
    uint32_t K = 8
) {
    std::vector<float> probs;
    softmax_rows(router_logits, probs, B, E);
    std::vector<uint16_t> ids(B * K);
    std::vector<float> weights(B * K);
    std::vector<uint16_t> order(E);

    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t e = 0; e < E; ++e) order[e] = static_cast<uint16_t>(e);
        const float* pb = probs.data() + static_cast<size_t>(b) * E;
        std::partial_sort(order.begin(), order.begin() + K, order.end(),
                          [pb](uint16_t a, uint16_t c) { return pb[a] > pb[c]; });
        float wsum = 0.0f;
        for (uint32_t j = 0; j < K; ++j) {
            ids[b * K + j] = order[j];
            weights[b * K + j] = pb[order[j]];
            wsum += pb[order[j]];
        }
        const float inv = 1.0f / std::max(wsum, 1e-12f);
        for (uint32_t j = 0; j < K; ++j) weights[b * K + j] *= inv;
    }
    return build_grouped_expert_plan(ids, weights, B, K, E);
}

// Optional OEA / XShare / BASE batch-aware union-capping planner (keeps K experts per token).
// If `expert_norms` is non-null ([E] calibrated expert output norms), ranks experts by
// BASE removal impact `p[b,e] * expert_norms[e]`; otherwise uses XShare router mass `p[b,e]`.
inline BatchExpertPlan plan_batch_experts_shared(
    const float* router_logits,
    uint32_t B,
    uint32_t E = 256,
    uint32_t K = 8,
    float target_union_frac = 0.80f,
    uint32_t k_core = 4,
    const float* expert_norms = nullptr
) {
    BatchExpertPlan exact = plan_batch_experts_exact(router_logits, B, E, K);
    const size_t U_exact = exact.unique_experts.size();
    const size_t target_u = std::max<size_t>(K, static_cast<size_t>(std::llround(U_exact * target_union_frac)));
    if (B <= 1 || U_exact <= target_u) return exact;

    std::vector<float> probs;
    softmax_rows(router_logits, probs, B, E);

    std::vector<uint8_t> is_core(E, 0);
    std::vector<uint8_t> is_active(E, 0);
    for (uint16_t e : exact.unique_experts) is_active[e] = 1;
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t j = 0; j < std::min(k_core, K); ++j) {
            is_core[exact.token_expert_ids[b * K + j]] = 1;
        }
    }

    auto ids = exact.token_expert_ids;
    size_t active_cnt = U_exact;
    while (active_cnt > target_u) {
        int32_t best_drop = -1;
        float best_score = std::numeric_limits<float>::infinity();
        for (uint32_t e = 0; e < E; ++e) {
            if (!is_active[e] || is_core[e]) continue;
            float score = 0.0f;
            const float norm_e = expert_norms ? expert_norms[e] : 1.0f;
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t j = 0; j < K; ++j) {
                    if (ids[b * K + j] == e) {
                        score += probs[static_cast<size_t>(b) * E + e] * norm_e;
                        break;
                    }
                }
            }
            if (score < best_score) {
                best_score = score;
                best_drop = static_cast<int32_t>(e);
            }
        }
        if (best_drop < 0) break;
        is_active[best_drop] = 0;
        active_cnt--;

        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t j = 0; j < K; ++j) {
                if (ids[b * K + j] == static_cast<uint16_t>(best_drop)) {
                    uint16_t rep = static_cast<uint16_t>(best_drop);
                    float rep_score = -1.0f;
                    for (uint32_t e = 0; e < E; ++e) {
                        if (!is_active[e]) continue;
                        bool already = false;
                        for (uint32_t jj = 0; jj < K; ++jj) {
                            if (ids[b * K + jj] == e) { already = true; break; }
                        }
                        if (already) continue;
                        const float sc = probs[static_cast<size_t>(b) * E + e] * (expert_norms ? expert_norms[e] : 1.0f);
                        if (sc > rep_score) {
                            rep_score = sc;
                            rep = static_cast<uint16_t>(e);
                        }
                    }
                    ids[b * K + j] = rep;
                }
            }
        }
    }

    std::vector<float> weights(B * K);
    for (uint32_t b = 0; b < B; ++b) {
        float wsum = 0.0f;
        for (uint32_t j = 0; j < K; ++j) {
            float w = probs[static_cast<size_t>(b) * E + ids[b * K + j]];
            weights[b * K + j] = w;
            wsum += w;
        }
        const float inv = 1.0f / std::max(wsum, 1e-12f);
        for (uint32_t j = 0; j < K; ++j) weights[b * K + j] *= inv;
    }
    return build_grouped_expert_plan(ids, weights, B, K, E);
}

}  // namespace qwen4
