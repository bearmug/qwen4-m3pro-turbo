// ple.metal - Per-Layer Embedding (PLE) gate + gated dilated conv, and MTP fuse_inputs helpers.
// All BF16 weight reads go through load_bf16_rem (unaligned safetensors offsets).
#include "qmm_common.h"

// Must match PleParams in tests/test_ple.mm byte-for-byte.
struct PleParams {
    uint M;
    uint nk_rem;
    uint nq_rem;
    uint nc_rem;
    uint conv_rem;
    uint _p0;
    uint _p1;
    uint _p2;
};

// Must match MtpNormParams in tests/test_ple.mm byte-for-byte.
struct MtpNormParams {
    uint M;
    uint D;
    uint w_rem;
    uint _pad;
};

constant uint PLE_GROUP = 2048u;
constant uint PLE_HID = 8192u;
constant uint PLE_STATE = 9u;

// Sum across a 256-thread threadgroup (8 simdgroups). Safe to call repeatedly.
inline float tg_sum256(float v, threadgroup float* scratch, uint tid, uint lane, uint sg) {
    float s = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) scratch[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0; i < 8u; ++i) t += scratch[i];
    return t;
}

// grid = (4, M, 1) threadgroups, 256 threads each.
kernel void ple_norm_gate(
    device const float* keys_raw     [[buffer(0)]],
    device const float* values       [[buffer(1)]],
    device const float* hidden       [[buffer(2)]],
    device const uint* norm_key_w    [[buffer(3)]],
    device const uint* norm_query_w  [[buffer(4)]],
    device const uint* norm_conv_w   [[buffer(5)]],
    device float* gated_values       [[buffer(6)]],
    device float* normed_gv          [[buffer(7)]],
    constant PleParams& p            [[buffer(8)]],
    uint3 tg_pos                     [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]])
{
    threadgroup float scratch[8];
    const uint s = tg_pos.x;
    const uint t = tg_pos.y;
    if (t >= p.M) return;
    const uint base = t * PLE_HID + s * PLE_GROUP;
    const uint wbase = s * PLE_GROUP;

    float k[8], q[8];
    float sk = 0.0f, sq = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        uint d = tid + i * 256u;
        k[i] = keys_raw[base + d];
        q[i] = hidden[base + d];
        sk += k[i] * k[i];
        sq += q[i] * q[i];
    }
    const float inv_k = rsqrt(tg_sum256(sk, scratch, tid, lane, sg) / 2048.0f + 1e-6f);
    const float inv_q = rsqrt(tg_sum256(sq, scratch, tid, lane, sg) / 2048.0f + 1e-6f);

    float dot_part = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        uint d = tid + i * 256u;
        float kn = k[i] * inv_k * (1.0f + load_bf16_rem(norm_key_w, p.nk_rem, wbase + d));
        float qn = q[i] * inv_q * (1.0f + load_bf16_rem(norm_query_w, p.nq_rem, wbase + d));
        dot_part += kn * qn;
    }
    const float dot_kq = tg_sum256(dot_part, scratch, tid, lane, sg);
    const float g = dot_kq / sqrt(2048.0f);
    const float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
    const float g_signed = sgn * sqrt(max(fabs(g), 1e-6f));
    const float sig_g = 1.0f / (1.0f + exp(-g_signed));

    float gv[8];
    float sg2 = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        uint d = tid + i * 256u;
        gv[i] = sig_g * values[t * PLE_GROUP + d];
        gated_values[base + d] = gv[i];
        sg2 += gv[i] * gv[i];
    }
    const float inv_gv = rsqrt(tg_sum256(sg2, scratch, tid, lane, sg) / 2048.0f + 1e-6f);
    for (uint i = 0; i < 8u; ++i) {
        uint d = tid + i * 256u;
        normed_gv[base + d] = gv[i] * inv_gv * (1.0f + load_bf16_rem(norm_conv_w, p.nc_rem, wbase + d));
    }
}

// One thread per channel c (0..8191). Launch 32 TGs x 256 threads.
kernel void ple_dilated_conv_add(
    device const float* conv_state_in  [[buffer(0)]],
    device const float* normed_gv      [[buffer(1)]],
    device const float* gated_values   [[buffer(2)]],
    device const float* hidden         [[buffer(3)]],
    device const uint* conv_w          [[buffer(4)]],
    device float* ple_out              [[buffer(5)]],
    device float* post_ple             [[buffer(6)]],
    device float* conv_state_out       [[buffer(7)]],
    constant PleParams& p              [[buffer(8)]],
    uint c                             [[thread_position_in_grid]])
{
    if (c >= PLE_HID) return;
    float w[4];
    for (uint tap = 0; tap < 4u; ++tap) w[tap] = load_bf16_rem(conv_w, p.conv_rem, c * 4u + tap);

    for (uint t = 0; t < p.M; ++t) {
        float acc = 0.0f;
        for (uint tap = 0; tap < 4u; ++tap) {
            uint idx = t + tap * 3u;
            float v = (idx < PLE_STATE) ? conv_state_in[idx * PLE_HID + c]
                                        : normed_gv[(idx - PLE_STATE) * PLE_HID + c];
            acc += v * w[tap];
        }
        float po = gated_values[t * PLE_HID + c] + acc / (1.0f + exp(-acc));
        ple_out[t * PLE_HID + c] = po;
        post_ple[t * PLE_HID + c] = hidden[t * PLE_HID + c] + po;
    }
    for (uint s = 0; s < PLE_STATE; ++s) {
        uint idx = p.M + s;
        conv_state_out[s * PLE_HID + c] = (idx < PLE_STATE) ? conv_state_in[idx * PLE_HID + c]
                                                            : normed_gv[(idx - PLE_STATE) * PLE_HID + c];
    }
}

// Ungrouped (1+w) RMSNorm over row width D (<= 8192, multiple of 256). 1 TG (256 threads) per row.
kernel void mtp_rmsnorm_1p(
    device const float* x          [[buffer(0)]],
    device const uint* w           [[buffer(1)]],
    device float* out              [[buffer(2)]],
    constant MtpNormParams& p      [[buffer(3)]],
    uint3 tg_pos                   [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]])
{
    threadgroup float scratch[8];
    const uint t = tg_pos.x;
    if (t >= p.M) return;
    device const float* row = x + t * p.D;
    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) ss += row[d] * row[d];
    const float inv = rsqrt(tg_sum256(ss, scratch, tid, lane, sg) / float(p.D) + 1e-6f);
    for (uint d = tid; d < p.D; d += 256u) {
        out[t * p.D + d] = row[d] * inv * (1.0f + load_bf16_rem(w, p.w_rem, d));
    }
}

// fused[m*4+s, d] = proj_emb[m, d] + proj_hid[m*4+s, d]; one thread per output element.
kernel void mtp_fuse_add(
    device const float* proj_emb   [[buffer(0)]],
    device const float* proj_hid   [[buffer(1)]],
    device float* fused            [[buffer(2)]],
    constant MtpNormParams& p      [[buffer(3)]],   // M = #emb rows, D = 2048
    uint gid                       [[thread_position_in_grid]])
{
    const uint total = p.M * 4u * p.D;
    if (gid >= total) return;
    const uint row = gid / p.D;
    const uint d = gid - row * p.D;
    const uint m = row >> 2;
    fused[gid] = proj_emb[m * p.D + d] + proj_hid[gid];
}
