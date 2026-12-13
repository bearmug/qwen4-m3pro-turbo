// hc_norm.metal - fused HyperConnection write + grouped RMSNorm + stream mix (Qwen4Exp).
// The three HC linear projections (down / block_inject / up) are NOT implemented here: the host
// dispatches qmm.metal (qmm_gemv_m1 / qmm_gemv_m4) between these kernels inside one Metal4Batch.
//
// Activations are float32. Pipeline (per HC block):
//   hc_write_norm   : [optional write] hyper_out = hyper_in + branch * inject_w ; normed = grouped RMSNorm(1 + w)
//   (qmm)           : mix_down = normed @ down^T ; raw_inj = normed @ block_inject^T
//   hc_silu_div4    : mix_act = silu(mix_down * 0.25) ; [optional combine] inject_w_out = 2*sigmoid(raw_inj*0.25)
//   (qmm)           : mix_up = mix_act @ up^T
//   hc_mix_streams  : mixed_out = 0.25 * sum_s sigmoid(mix_up_s) * normed_s
#include <metal_stdlib>
using namespace metal;

#include "qmm_common.h"

// Must match HcParams in tests/test_hc_norm.mm byte-for-byte.
struct HcParams {
    uint M;
    uint has_write;    // 1 => fused _hc_write before the norm
    uint has_combine;  // 1 => compute inject_w_out from raw_inj
    uint hc_norm_rem;  // byte_rem of hc_norm.weight inside its 4-byte aligned base
};

constant constexpr uint HC_GROUP = 2048u;
constant constexpr uint HC_STREAMS = 4u;
constant constexpr uint HC_MIX = 256u;
constant constexpr uint HC_TG = 256u;

inline float hc_sigmoid(float z) { return 1.0f / (1.0f + exp(-z)); }

// Grid: (M * 4) threadgroups x 256 threads. Threadgroup g -> row m = g / 4, stream s = g % 4.
// b0 hyper_in[M,8192] f32, b1 branch[M,2048] f32, b2 inject_w[M,4] f32,
// b3 hc_norm.weight (BF16, 4-byte aligned base + byte_rem), b4 hyper_out[M,8192] f32,
// b5 normed[M,8192] f32, b6 HcParams.
kernel void hc_write_norm(
    device const float* hyper_in [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* inject_w [[buffer(2)]],
    device const uint* hc_norm_w [[buffer(3)]],
    device float* hyper_out [[buffer(4)]],
    device float* normed [[buffer(5)]],
    constant HcParams& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint m = tg / HC_STREAMS;
    const uint s = tg % HC_STREAMS;
    if (m >= p.M) return;

    const uint base = m * (HC_STREAMS * HC_GROUP) + s * HC_GROUP;
    float v[HC_GROUP / HC_TG];
    float acc = 0.0f;
    float iw = 0.0f;
    if (p.has_write == 1u) iw = inject_w[m * HC_STREAMS + s];

    for (uint i = 0; i < HC_GROUP / HC_TG; ++i) {
        uint j = tid + i * HC_TG;
        float x = hyper_in[base + j];
        if (p.has_write == 1u) {
            x = x + branch[m * HC_GROUP + j] * iw;
            hyper_out[base + j] = x;
        }
        v[i] = x;
        acc += x * x;
    }

    threadgroup float partial[HC_TG / 32u];
    acc = simd_sum(acc);
    if (simd_lane == 0u) partial[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < HC_TG / 32u; ++i) total += partial[i];
    const float inv_rms = rsqrt(total / float(HC_GROUP) + 1e-6f);

    for (uint i = 0; i < HC_GROUP / HC_TG; ++i) {
        uint j = tid + i * HC_TG;
        float scale = 1.0f + load_bf16_rem(hc_norm_w, p.hc_norm_rem, s * HC_GROUP + j);
        normed[base + j] = v[i] * inv_rms * scale;
    }
}

// Grid: ceil(M*256 / 256) threadgroups x 256 threads.
// b0 mix_down[M,256], b1 raw_inj[M,4], b2 mix_act[M,256], b3 inject_w_out[M,4], b4 HcParams.
kernel void hc_silu_div4(
    device const float* mix_down [[buffer(0)]],
    device const float* raw_inj [[buffer(1)]],
    device float* mix_act [[buffer(2)]],
    device float* inject_w_out [[buffer(3)]],
    constant HcParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.M * HC_MIX) {
        float z = mix_down[gid] * 0.25f;
        mix_act[gid] = z / (1.0f + exp(-z));
    }
    if (p.has_combine == 1u && gid < p.M * HC_STREAMS) {
        inject_w_out[gid] = 2.0f * hc_sigmoid(raw_inj[gid] * 0.25f);
    }
}

// Grid: ceil(M*2048 / 256) threadgroups x 256 threads.
// b0 mix_up[M,8192], b1 normed[M,8192], b2 mixed_out[M,2048], b3 HcParams.
kernel void hc_mix_streams(
    device const float* mix_up [[buffer(0)]],
    device const float* normed [[buffer(1)]],
    device float* mixed_out [[buffer(2)]],
    constant HcParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.M * HC_GROUP) return;
    const uint m = gid / HC_GROUP;
    const uint j = gid % HC_GROUP;
    const uint row = m * (HC_STREAMS * HC_GROUP);
    float sum = 0.0f;
    for (uint s = 0; s < HC_STREAMS; ++s) {
        uint idx = row + s * HC_GROUP + j;
        sum += hc_sigmoid(mix_up[idx]) * normed[idx];
    }
    mixed_out[gid] = 0.25f * sum;
}
