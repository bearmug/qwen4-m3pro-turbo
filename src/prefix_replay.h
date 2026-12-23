// prefix_replay.h - Exact state-only GDN recurrent replay for structural-boundary
// prefix caching (FrontierReplay, arXiv:2611.26020) compatible with RadixPrefixCache.
// Zero external dependencies (C++20 stdlib only).
#pragma once

#include <algorithm>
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
//
// Optimized via Loop 1 Kernel RSI (2026-12-23, Qwen4-35B-A3B Arm R):
//   * Head-outer loop keeps S[h] (dk*dv*4 = 64 KiB for Qwen4) hot in L1/L2 across all tokens.
//   * Per token, decay multiply and kv_mem reduction are fused into a single read-only pass
//     over S, followed by one fused decay + rank-1 update pass (2R+1W vs 2R+2W).
//   * Stack-allocated 64B-aligned scratch for DV <= 128 (with safe heap fallback for DV > 128).
//   * Precondition: S, k, v, beta, and glog MUST reference non-overlapping memory regions
//     (enforced via __restrict__ in detail::replay_gdn_state_exact_fp32_impl).
namespace detail {
inline void replay_gdn_state_exact_fp32_impl(
    float* __restrict__ S,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ beta,
    const float* __restrict__ glog,
    float* __restrict__ kv,
    float* __restrict__ dl,
    size_t n_tokens,
    size_t H,
    size_t DK,
    size_t DV
) {
    const size_t mat_stride = DK * DV;
    for (size_t h = 0; h < H; ++h) {
        float* __restrict__ Sh = S + h * mat_stride;

        for (size_t t = 0; t < n_tokens; ++t) {
            const size_t tok_idx = t * H + h;
            const float* __restrict__ kh = k + tok_idx * DK;
            const float* __restrict__ vh = v + tok_idx * DV;
            const float b = beta[tok_idx];
            const float decay = std::exp(glog[tok_idx]);

            // Pass 1: compute a = decay*S and kv = a^T * k in one read-only pass.
            for (size_t j = 0; j < DV; ++j) {
                kv[j] = 0.0f;
            }
            for (size_t i = 0; i < DK; ++i) {
                const float ki = kh[i];
                const float* __restrict__ row = Sh + i * DV;
                for (size_t j = 0; j < DV; ++j) {
                    const float a = row[j] * decay;
                    kv[j] += a * ki;
                }
            }

            // delta = (v - kv) * beta
            for (size_t j = 0; j < DV; ++j) {
                dl[j] = (vh[j] - kv[j]) * b;
            }

            // Pass 2: S <- decay*S + k * delta^T (read-modify-write).
            for (size_t i = 0; i < DK; ++i) {
                const float ki = kh[i];
                float* __restrict__ row = Sh + i * DV;
                for (size_t j = 0; j < DV; ++j) {
                    row[j] = row[j] * decay + ki * dl[j];
                }
            }
        }
    }
}
}  // namespace detail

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
    constexpr size_t kStackDv = 128;
    if (DV <= kStackDv) {
        alignas(64) float kv_stack[kStackDv];
        alignas(64) float dl_stack[kStackDv];
        detail::replay_gdn_state_exact_fp32_impl(S, k, v, beta, glog, kv_stack, dl_stack, n_tokens, H, DK, DV);
    } else {
        std::vector<float> heap_scratch(2 * DV);
        detail::replay_gdn_state_exact_fp32_impl(
            S, k, v, beta, glog, heap_scratch.data(), heap_scratch.data() + DV, n_tokens, H, DK, DV
        );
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
