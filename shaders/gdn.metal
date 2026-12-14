// gdn.metal - Gated DeltaNet (linear attention) kernels for Qwen4 (B2.3).
// Projections reuse qmm.metal. All BF16 parameter reads (conv1d.weight, A_log, dt_bias, norm.weight)
// go through load_bf16_rem so unaligned safetensors offsets are handled.
#include "qmm_common.h"

// Must match GdnParams in tests/test_gdn.mm byte-for-byte.
struct GdnParams {
    uint M;
    uint conv_w_rem;
    uint a_log_rem;
    uint dt_bias_rem;
    uint norm_w_rem;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

constant uint GDN_CONV_DIM = 8192u;
constant uint GDN_HK = 16u;
constant uint GDN_HV = 32u;
constant uint GDN_D = 128u;

// ---------------------------------------------------------------------------------------------
// Kernel 1: causal depthwise conv1d (k=4) + SiLU with 3-row rolling state.
// One thread per channel; launch 64 threadgroups x 128 threads. conv_state_in/out may alias (each
// thread only touches its own channel), but separate buffers are the intended use.
// ---------------------------------------------------------------------------------------------
kernel void gdn_conv1d_silu_update(
    device const float* conv_state_in   [[buffer(0)]],  // [3, 8192]
    device const float* mixed_qkv       [[buffer(1)]],  // [M, 8192]
    device const uint* conv_w           [[buffer(2)]],  // BF16 [8192, 4, 1]
    device float* conv_out              [[buffer(3)]],  // [M, 8192]
    device float* conv_state_out        [[buffer(4)]],  // [3, 8192]
    constant GdnParams& p               [[buffer(5)]],
    uint c                              [[thread_position_in_grid]])
{
    if (c >= GDN_CONV_DIM) return;
    const float w0 = load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 0u);
    const float w1 = load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 1u);
    const float w2 = load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 2u);
    const float w3 = load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 3u);
    float s0 = conv_state_in[c];
    float s1 = conv_state_in[GDN_CONV_DIM + c];
    float s2 = conv_state_in[2u * GDN_CONV_DIM + c];
    for (uint t = 0; t < p.M; ++t) {
        const float x = mixed_qkv[t * GDN_CONV_DIM + c];
        const float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        conv_out[t * GDN_CONV_DIM + c] = acc / (1.0f + precise::exp(-acc));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    conv_state_out[c] = s0;
    conv_state_out[GDN_CONV_DIM + c] = s1;
    conv_state_out[2u * GDN_CONV_DIM + c] = s2;
}

// ---------------------------------------------------------------------------------------------
// Kernel 2a: Q/K L2 norm. One simdgroup per (t, hk); 4 simdgroups per 128-thread TG.
// Launch ceil(M*16/4) threadgroups x 128 threads.
// ---------------------------------------------------------------------------------------------
kernel void gdn_qk_l2norm(
    device const float* conv_out    [[buffer(0)]],  // [M, 8192]: q[0..2047] k[2048..4095] v[4096..8191]
    device float* q_norm            [[buffer(1)]],  // [M, 16, 128]
    device float* k_norm            [[buffer(2)]],  // [M, 16, 128]
    constant GdnParams& p           [[buffer(3)]],
    uint3 tg_pos                    [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    const uint pair = tg_pos.x * 4u + (tid >> 5);
    if (pair >= p.M * GDN_HK) return;
    const uint t = pair / GDN_HK;
    const uint hk = pair % GDN_HK;
    device const float4* qi = reinterpret_cast<device const float4*>(conv_out + t * GDN_CONV_DIM + hk * GDN_D);
    device const float4* ki =
        reinterpret_cast<device const float4*>(conv_out + t * GDN_CONV_DIM + 2048u + hk * GDN_D);
    const float4 q = qi[lane];
    const float4 k = ki[lane];
    const float qs = simd_sum(dot(q, q));
    const float ks = simd_sum(dot(k, k));
    const float q_scale = precise::rsqrt(qs + 1e-6f) * 0.0883883476f;  // 1/sqrt(128)
    const float k_scale = precise::rsqrt(ks + 1e-6f);
    reinterpret_cast<device float4*>(q_norm + pair * GDN_D)[lane] = q * q_scale;
    reinterpret_cast<device float4*>(k_norm + pair * GDN_D)[lane] = k * k_scale;
}

// ---------------------------------------------------------------------------------------------
// Kernel 2b: scalar gates. One thread per (t, hv). Launch ceil(M*32/128) TGs x 128 threads.
// ---------------------------------------------------------------------------------------------
kernel void gdn_gates(
    device const float* a           [[buffer(0)]],  // [M, 32]
    device const float* b           [[buffer(1)]],  // [M, 32]
    device const uint* a_log        [[buffer(2)]],  // BF16 [32]
    device const uint* dt_bias      [[buffer(3)]],  // BF16 [32]
    device float* g                 [[buffer(4)]],  // [M, 32]
    device float* beta              [[buffer(5)]],  // [M, 32]
    constant GdnParams& p           [[buffer(6)]],
    uint i                          [[thread_position_in_grid]])
{
    if (i >= p.M * GDN_HV) return;
    const uint hv = i % GDN_HV;
    const float x = a[i] + load_bf16_rem(dt_bias, p.dt_bias_rem, hv);
    const float sp = (x > 20.0f) ? x : precise::log(1.0f + precise::exp(x));
    const float A = precise::exp(load_bf16_rem(a_log, p.a_log_rem, hv));
    g[i] = precise::exp(-A * sp);
    beta[i] = 1.0f / (1.0f + precise::exp(-b[i]));
}

// ---------------------------------------------------------------------------------------------
// Kernel 3: gated delta-rule recurrence. One TG per (hv, dv_block of 4); one simdgroup per dv row;
// each lane keeps S[hv, dv, lane + 32*i] (i=0..3) in registers across all M tokens.
// Launch grid = (32, 32, 1) TGs, 128 threads. state_in and state_out must be distinct buffers.
// ---------------------------------------------------------------------------------------------
kernel void gdn_recurrent_step(
    device const float* q_norm      [[buffer(0)]],  // [M, 16, 128]
    device const float* k_norm      [[buffer(1)]],  // [M, 16, 128]
    device const float* conv_out    [[buffer(2)]],  // [M, 8192], v at +4096
    device const float* g           [[buffer(3)]],  // [M, 32]
    device const float* beta        [[buffer(4)]],  // [M, 32]
    device const float* state_in    [[buffer(5)]],  // [32, 128(dv), 128(dk)]
    device float* state_out         [[buffer(6)]],
    device float* y                 [[buffer(7)]],  // [M, 32, 128]
    constant GdnParams& p           [[buffer(8)]],
    uint3 tg_pos                    [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    const uint hv = tg_pos.x;
    const uint hk = hv >> 1;
    const uint dv = tg_pos.y * 4u + (tid >> 5);
    const uint s_base = (hv * GDN_D + dv) * GDN_D;

    float s[4];
    for (uint i = 0; i < 4u; ++i) s[i] = state_in[s_base + lane + 32u * i];

    for (uint t = 0; t < p.M; ++t) {
        const uint kq = (t * GDN_HK + hk) * GDN_D + lane;
        const float gt = g[t * GDN_HV + hv];
        const float bt = beta[t * GDN_HV + hv];
        const float vt = conv_out[t * GDN_CONV_DIM + 4096u + hv * GDN_D + dv];
        float kr[4], qr[4];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            kr[i] = k_norm[kq + 32u * i];
            qr[i] = (p._pad0 == 0u) ? q_norm[kq + 32u * i] : 0.0f;
        }
        float part = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            s[i] *= gt;
            part += s[i] * kr[i];
        }
        const float kv_mem = simd_sum(part);
        const float delta = (vt - kv_mem) * bt;
        if (p._pad0 == 0u) {
            float part_y = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                s[i] += kr[i] * delta;
                part_y += s[i] * qr[i];
            }
            const float yv = simd_sum(part_y);
            if (lane == 0u) y[(t * GDN_HV + hv) * GDN_D + dv] = yv;
        } else {
            // Rollback state-only replay (enc_rb_batch): neither q_norm nor unused y is needed.
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                s[i] += kr[i] * delta;
            }
        }
    }

    for (uint i = 0; i < 4u; ++i) state_out[s_base + lane + 32u * i] = s[i];
}

// ---------------------------------------------------------------------------------------------
// Kernel 4: gated RMSNorm: y * rsqrt(mean(y^2)+eps) * weight(bare) * sigmoid(z).
// One simdgroup per (t, hv); launch ceil(M*32/4) TGs x 128 threads.
// ---------------------------------------------------------------------------------------------
kernel void gdn_rmsnorm_gated(
    device const float* y           [[buffer(0)]],  // [M, 32, 128]
    device const float* z           [[buffer(1)]],  // [M, 4096]
    device const uint* norm_w       [[buffer(2)]],  // BF16 [128]
    device float* out               [[buffer(3)]],  // [M, 4096]
    constant GdnParams& p           [[buffer(4)]],
    uint3 tg_pos                    [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    const uint pair = tg_pos.x * 4u + (tid >> 5);
    if (pair >= p.M * GDN_HV) return;
    const uint base = pair * GDN_D;  // (t*32 + hv) * 128 == t*4096 + hv*128
    float v[4];
    float ss = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        v[i] = y[base + lane + 32u * i];
        ss += v[i] * v[i];
    }
    ss = simd_sum(ss);
    const float inv_rms = precise::rsqrt(ss / 128.0f + 1e-6f);
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane + 32u * i;
        const float zz = z[base + d];
        const float sig = 1.0f / (1.0f + precise::exp(-zz));
        out[base + d] = v[i] * inv_rms * load_bf16_rem(norm_w, p.norm_w_rem, d) * sig;
    }
}
