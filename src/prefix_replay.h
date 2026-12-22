// prefix_replay.h - Exact state-only GDN recurrent replay for structural-boundary
// prefix caching (FrontierReplay, arXiv:2611.26020) compatible with RadixPrefixCache.
// Zero external dependencies (C++20 stdlib only).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

struct GdnReplayDims {
    uint32_t n_heads = 32;
    uint32_t d_k = 128;
    uint32_t d_v = 128;
};

// Exact step-by-step state-only GDN recurrence (matches _gdn_step / _gdn_prefill):
//   S <- S * exp(glog_t)
//   kv_mem[v] = sum_k S[k, v] * k_t[k]
//   delta[v]  = (v_t[v] - kv_mem[v]) * beta_t
//   S[k, v]  += k_t[k] * delta[v]
//
// Layout:
//   S:    [n_heads, d_k, d_v] row-major FP32 (updated in-place)
//   k:    [n_tokens, n_heads, d_k] FP32 (post-conv, L2-normalized)
//   v:    [n_tokens, n_heads, d_v] FP32 (post-conv)
//   beta: [n_tokens, n_heads] FP32 (sigmoid(b))
//   glog: [n_tokens, n_heads] FP32 (log-decay <= 0)
inline void replay_gdn_state_exact_fp32(
    float* S,
    const float* k,
    const float* v,
    const float* beta,
    const float* glog,
    size_t n_tokens,
    const GdnReplayDims& dims
) {
    const size_t H = dims.n_heads;
    const size_t DK = dims.d_k;
    const size_t DV = dims.d_v;
    const size_t mat_stride = DK * DV;
    std::vector<float> kv_mem(DV, 0.0f);

    for (size_t t = 0; t < n_tokens; ++t) {
        for (size_t h = 0; h < H; ++h) {
            float* Sh = S + h * mat_stride;
            const float* kh = k + (t * H + h) * DK;
            const float* vh = v + (t * H + h) * DV;
            const float b = beta[t * H + h];
            const float decay = std::exp(glog[t * H + h]);

            for (size_t i = 0; i < mat_stride; ++i) {
                Sh[i] *= decay;
            }
            for (size_t j = 0; j < DV; ++j) {
                kv_mem[j] = 0.0f;
            }
            for (size_t i = 0; i < DK; ++i) {
                const float ki = kh[i];
                const float* row = Sh + i * DV;
                for (size_t j = 0; j < DV; ++j) {
                    kv_mem[j] += row[j] * ki;
                }
            }
            for (size_t i = 0; i < DK; ++i) {
                const float ki_b = kh[i] * b;
                float* row = Sh + i * DV;
                for (size_t j = 0; j < DV; ++j) {
                    row[j] += ki_b * (vh[j] - kv_mem[j]);
                }
            }
        }
    }
}

// Apply cumulative exponential decay across a skipped span without token updates.
inline void decay_gdn_state_fp32(
    float* S,
    const float* cumulative_glog_per_head,
    const GdnReplayDims& dims
) {
    const size_t mat_stride = static_cast<size_t>(dims.d_k) * dims.d_v;
    for (size_t h = 0; h < dims.n_heads; ++h) {
        const float factor = std::exp(cumulative_glog_per_head[h]);
        float* Sh = S + h * mat_stride;
        for (size_t i = 0; i < mat_stride; ++i) {
            Sh[i] *= factor;
        }
    }
}

inline double gdn_state_rel_frob_error(const float* ref, const float* cand, size_t n) {
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(cand[i]);
        const double r = static_cast<double>(ref[i]);
        diff_sq += d * d;
        ref_sq += r * r;
    }
    return std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-12);
}

}  // namespace qwen4
