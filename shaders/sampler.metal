// sampler.metal - batched embedding lookup, HC write-back, and two-stage argmax.
#include "qmm_common.h"

struct EmbedBatchParams {
    uint M;
    uint K;            // 2048
    uint bits;         // 8
    uint gs_shift;     // 6
    uint w_rem;
    uint s_rem;
    uint b_rem;
    uint w_stride_u32; // 512
    uint s_stride_u16; // 32
    uint tile_hc;      // 0 -> [M, K], 1 -> [M, 4, K]
    uint _p0;
    uint _p1;
};

struct HcWriteParams {
    uint M;
    uint K; // 2048
    uint S; // 4
    uint _pad;
};

struct ArgmaxParams {
    uint N;          // 248320
    uint row_offset; // element offset into logits
    uint _p0;
    uint _p1;
};

// Returns true if candidate (v, i) beats current (bv, bi). Both must be valid.
inline bool argmax_better(float v, int i, float bv, int bi) {
    return (v > bv) || (v == bv && i < bi);
}

// Merge candidate into best; invalid candidates are ignored.
inline void argmax_merge(thread bool& has, thread float& bv, thread int& bi,
                         bool ohas, float ov, int oi) {
    if (ohas && (!has || argmax_better(ov, oi, bv, bi))) {
        has = true;
        bv = ov;
        bi = oi;
    }
}

kernel void embed_lookup_q8_batch(
    device const uint* w [[buffer(0)]],
    device const uint* scales [[buffer(1)]],
    device const uint* biases [[buffer(2)]],
    device const int* token_ids [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant EmbedBatchParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint k4 = gid.x;
    uint m = gid.y;
    if (m >= p.M || k4 >= (p.K >> 2)) return;

    uint tok = uint(max(token_ids[m], 0));
    uint row_w = tok * p.w_stride_u32;
    uint row_s = tok * p.s_stride_u16;

    uint packed = load_u32_rem(w, p.w_rem, row_w + k4);
    uint g_idx = row_s + ((k4 << 2) >> p.gs_shift);
    float s = load_bf16_rem(scales, p.s_rem, g_idx);
    float b = load_bf16_rem(biases, p.b_rem, g_idx);
    float4 v = dequant_8b_4(packed, s, b);

    if (p.tile_hc == 0u) {
        uint o = m * p.K + (k4 << 2);
        out[o + 0u] = v.x;
        out[o + 1u] = v.y;
        out[o + 2u] = v.z;
        out[o + 3u] = v.w;
    } else {
        for (uint c = 0u; c < 4u; ++c) {
            uint o = (m * 4u + c) * p.K + (k4 << 2);
            out[o + 0u] = v.x;
            out[o + 1u] = v.y;
            out[o + 2u] = v.z;
            out[o + 3u] = v.w;
        }
    }
}

kernel void hc_apply_write(
    device const float* hyper_in [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* inject_w [[buffer(2)]],
    device float* hyper_out [[buffer(3)]],
    constant HcWriteParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.M * p.S * p.K) return;
    uint sk = p.S * p.K;
    uint m = gid / sk;
    uint rem = gid % sk;
    uint s = rem / p.K;
    uint d = rem % p.K;
    hyper_out[gid] = hyper_in[gid] + branch[m * p.K + d] * inject_w[m * p.S + s];
}

kernel void argmax_stage1(
    device const float* logits [[buffer(0)]],
    device float* partial_val [[buffer(1)]],
    device int* partial_idx [[buffer(2)]],
    constant ArgmaxParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_v[8];
    threadgroup int sh_i[8];
    threadgroup uint sh_has[8];

    bool has = false;
    float bv = 0.0f;
    int bi = 0;
    for (uint i = tg * 256u + tid; i < p.N; i += 256u * 256u) {
        float v = logits[p.row_offset + i];
        if (!has || v > bv || (v == bv && int(i) < bi)) {
            bv = v;
            bi = int(i);
            has = true;
        }
    }

    // Simdgroup reduction (all lanes participate uniformly).
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int oi = simd_shuffle_xor(bi, off);
        uint oh = simd_shuffle_xor(uint(has ? 1u : 0u), off);
        argmax_merge(has, bv, bi, oh != 0u, ov, oi);
    }

    if (lane == 0u) {
        sh_v[sg] = bv;
        sh_i[sg] = bi;
        sh_has[sg] = has ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        bool h = false;
        float v = 0.0f;
        int idx = 0;
        if (lane < 8u) {
            h = sh_has[lane] != 0u;
            v = sh_v[lane];
            idx = sh_i[lane];
        }
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_xor(v, off);
            int oi = simd_shuffle_xor(idx, off);
            uint oh = simd_shuffle_xor(uint(h ? 1u : 0u), off);
            argmax_merge(h, v, idx, oh != 0u, ov, oi);
        }
        if (tid == 0u) {
            // If nothing valid (N == 0 slice), emit index -1 so stage2 ignores it.
            partial_val[tg] = v;
            partial_idx[tg] = h ? idx : -1;
        }
    }
}

kernel void argmax_stage2(
    device const float* partial_val [[buffer(0)]],
    device const int* partial_idx [[buffer(1)]],
    device int* out_id [[buffer(2)]],
    device float* out_val [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_v[8];
    threadgroup int sh_i[8];
    threadgroup uint sh_has[8];

    float bv = partial_val[tid];
    int bi = partial_idx[tid];
    bool has = bi >= 0;

    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int oi = simd_shuffle_xor(bi, off);
        uint oh = simd_shuffle_xor(uint(has ? 1u : 0u), off);
        argmax_merge(has, bv, bi, oh != 0u, ov, oi);
    }

    if (lane == 0u) {
        sh_v[sg] = bv;
        sh_i[sg] = bi;
        sh_has[sg] = has ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        bool h = false;
        float v = 0.0f;
        int idx = 0;
        if (lane < 8u) {
            h = sh_has[lane] != 0u;
            v = sh_v[lane];
            idx = sh_i[lane];
        }
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_xor(v, off);
            int oi = simd_shuffle_xor(idx, off);
            uint oh = simd_shuffle_xor(uint(h ? 1u : 0u), off);
            argmax_merge(h, v, idx, oh != 0u, ov, oi);
        }
        if (tid == 0u) {
            out_id[0] = h ? idx : 0;
            out_val[0] = v;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Fused HC up-projection + sigmoid gate + stream mix (M=1).
// mixed_out[j] = 0.25 * sum_s sigmoid(dot(up_w[s * group + j], mix_act)) * normed[s * group + j].
// Launch: grid = (ceil(group / 4), 1, 1), tg = (128, 1, 1); one simdgroup per output element.
// ---------------------------------------------------------------------------------------------
struct HcUpMixParams {
    uint K;            // 256 (mix_act width)
    uint group;        // 2048 (stream width; up rows = 4 * group = 8192)
    uint bits;         // quantized bit width: 5, 6 (or 3, 4, 8); 0 = BF16
    uint gs_shift;     // log2(group_size), typically 6 (gs=64)
    uint w_rem;
    uint s_rem;
    uint b_rem;
    uint w_stride_u32; // uint32 words per row of up_w
    uint s_stride_u16; // groups per row (= K >> gs_shift)
    uint has_combine;  // 1 -> kernel tg 0 also writes inject_w_out
    uint _p1;
    uint _p2;
};

template <uint BITS>
constexpr uint hcu_blk_elems() {
    return (BITS == 3u || BITS == 5u) ? 32u : (BITS == 6u ? 16u : (BITS == 4u ? 8u : 4u));
}

template <uint BITS>
inline void hcu_dequant_block(device const uint* w, uint w_rem, uint wi, float s, float b, thread float* out) {
    if (BITS == 3u) {
        uint w0 = load_u32_rem(w, w_rem, wi);
        uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        uint w2 = load_u32_rem(w, w_rem, wi + 2u);
        dequant_3b_32(w0, w1, w2, s, b, out);
    } else if (BITS == 4u) {
        dequant_4b_8(load_u32_rem(w, w_rem, wi), s, b, out);
    } else if (BITS == 5u) {
        uint w0 = load_u32_rem(w, w_rem, wi);
        uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        uint w2 = load_u32_rem(w, w_rem, wi + 2u);
        uint w3 = load_u32_rem(w, w_rem, wi + 3u);
        uint w4 = load_u32_rem(w, w_rem, wi + 4u);
        dequant_5b_32(w0, w1, w2, w3, w4, s, b, out);
    } else if (BITS == 6u) {
        uint w0 = load_u32_rem(w, w_rem, wi);
        uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        uint w2 = load_u32_rem(w, w_rem, wi + 2u);
        dequant_6b_16(w0, w1, w2, s, b, out);
    } else {
        float4 v = dequant_8b_4(load_u32_rem(w, w_rem, wi), s, b);
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    }
}

// Per-lane partial dot of one weight row with x (before simd_sum); mirrors qmm.metal gemv_row_q.
template <uint BITS>
inline float hcu_row_q(threadgroup const float* x, device const uint* w, device const uint* scales,
                       device const uint* biases, constant HcUpMixParams& p, uint row, uint lane) {
    constexpr uint E = hcu_blk_elems<BITS>();
    constexpr uint WPB = (E * BITS) >> 5;
    const uint nblk = p.K / E;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;
    float acc = 0.0f;
    for (uint blk = lane; blk < nblk; blk += 32u) {
        const uint k0 = blk * E;
        const uint g = row_s + (k0 >> p.gs_shift);
        const float s = load_bf16_rem(scales, p.s_rem, g);
        const float b = load_bf16_rem(biases, p.b_rem, g);
        float vals[E];
        hcu_dequant_block<BITS>(w, p.w_rem, row_w + blk * WPB, s, b, vals);
        float a = 0.0f;
        for (uint i = 0; i < E / 4u; ++i) {
            a += dot(float4(vals[4u * i], vals[4u * i + 1u], vals[4u * i + 2u], vals[4u * i + 3u]),
                     float4(x[k0 + 4u * i], x[k0 + 4u * i + 1u], x[k0 + 4u * i + 2u], x[k0 + 4u * i + 3u]));
        }
        acc += a;
    }
    return acc;
}

inline float hcu_row_bf16(threadgroup const float* x, device const uint* w, constant HcUpMixParams& p,
                          uint row, uint lane) {
    const uint row_w = row * p.w_stride_u32;
    float acc = 0.0f;
    for (uint c = lane * 4u; c < p.K; c += 128u) {
        float4 wv = float4(load_bf16_rem(w, p.w_rem, row_w + c),
                           load_bf16_rem(w, p.w_rem, row_w + c + 1u),
                           load_bf16_rem(w, p.w_rem, row_w + c + 2u),
                           load_bf16_rem(w, p.w_rem, row_w + c + 3u));
        acc += dot(wv, float4(x[c], x[c + 1u], x[c + 2u], x[c + 3u]));
    }
    return acc;
}

// Full-row dot (simd_sum included; all 32 lanes must call uniformly).
inline float hc_dot_row(threadgroup const float* x, device const uint* w, device const uint* scales,
                        device const uint* biases, constant HcUpMixParams& p, uint row, uint lane) {
    float acc;
    switch (p.bits) {
        case 0u: acc = hcu_row_bf16(x, w, p, row, lane); break;
        case 3u: acc = hcu_row_q<3u>(x, w, scales, biases, p, row, lane); break;
        case 4u: acc = hcu_row_q<4u>(x, w, scales, biases, p, row, lane); break;
        case 5u: acc = hcu_row_q<5u>(x, w, scales, biases, p, row, lane); break;
        case 6u: acc = hcu_row_q<6u>(x, w, scales, biases, p, row, lane); break;
        default: acc = hcu_row_q<8u>(x, w, scales, biases, p, row, lane); break;
    }
    return simd_sum(acc);
}

kernel void hc_up_mix_m1(
    device const float* mix_down [[buffer(0)]],
    device const float* raw_inj [[buffer(1)]],
    device const float* normed [[buffer(2)]],
    device const uint* up_w [[buffer(3)]],
    device const uint* up_s [[buffer(4)]],
    device const uint* up_b [[buffer(5)]],
    device float* mixed_out [[buffer(6)]],
    device float* inject_w_out [[buffer(7)]],
    constant HcUpMixParams& p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_act[256];
    for (uint k = tid; k < p.K; k += 128u) {
        float z = mix_down[k] * 0.25f;
        sh_act[k] = z / (1.0f + exp(-z));
    }
    if (tg == 0u && p.has_combine != 0u && tid < 4u) {
        inject_w_out[tid] = 2.0f * (1.0f / (1.0f + exp(-raw_inj[tid] * 0.25f)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint j = tg * 4u + sg;
    if (j >= p.group) return;  // uniform per simdgroup; after barrier
    threadgroup const float* act = sh_act;
    float sum = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        float u = hc_dot_row(act, up_w, up_s, up_b, p, s * p.group + j, lane);
        float gate = 1.0f / (1.0f + exp(-u));
        sum += gate * normed[s * p.group + j];
    }
    if (lane == 0u) mixed_out[j] = 0.25f * sum;
}

// Extract 3-bit value i (0..31) from packed words; bit positions match dequant_3b_32.
inline uint q3_extract(uint w0, uint w1, uint w2, uint i) {
    if (i < 10u) return (w0 >> (i * 3u)) & 7u;
    if (i == 10u) return ((w0 >> 30) & 3u) | ((w1 & 1u) << 2);
    if (i < 21u) return (w1 >> (1u + (i - 11u) * 3u)) & 7u;
    if (i == 21u) return ((w1 >> 31) & 1u) | ((w2 & 3u) << 1);
    return (w2 >> (2u + (i - 22u) * 3u)) & 7u;
}

// sum_i (q_i*s + b) * x_i == s * sum(q_i*x_i) + b * sum(x_i); no wv[32] array.
inline float dot_q3_32_inline(device const uint* w, uint w_rem, uint word0,
                              float s, float b, device const float* x) {
    uint w0, w1, w2;
    if (w_rem == 0u) {
        w0 = w[word0];
        w1 = w[word0 + 1u];
        w2 = w[word0 + 2u];
    } else {
        uint u0 = w[word0];
        uint u1 = w[word0 + 1u];
        uint u2 = w[word0 + 2u];
        uint u3 = w[word0 + 3u];
        uint sh = w_rem * 8u;
        uint rsh = 32u - sh;
        w0 = (u0 >> sh) | (u1 << rsh);
        w1 = (u1 >> sh) | (u2 << rsh);
        w2 = (u2 >> sh) | (u3 << rsh);
    }
    device const float4* xp = reinterpret_cast<device const float4*>(x);
    float qsum = 0.0f;
    float xsum = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        float4 xv = xp[i];
        float4 q = float4(float(q3_extract(w0, w1, w2, 4u * i)),
                          float(q3_extract(w0, w1, w2, 4u * i + 1u)),
                          float(q3_extract(w0, w1, w2, 4u * i + 2u)),
                          float(q3_extract(w0, w1, w2, 4u * i + 3u)));
        qsum += dot(q, xv);
        xsum += xv.x + xv.y + xv.z + xv.w;
    }
    return s * qsum + b * xsum;
}

// ---------------------------------------------------------------------------------------------
// Fused MoE down (M=1): out[row] = sum_u union_w[u,0] * (act[u] . down[e_u, row]) + s_scale * (s_act . sh_down[row]).
// Launch: grid = (256, 1, 1), tg = (128, 1, 1); 4 simdgroups x 2 rows = 8 rows per TG.
// ---------------------------------------------------------------------------------------------
struct SamplerMoeQT {
    device const uint* w;
    device const uint* s;
    device const uint* b;
    uint w_rem;
    uint s_rem;
    uint b_rem;
    uint _pad;
};

struct SamplerMoeParams {
    SamplerMoeQT router;
    SamplerMoeQT sw_gate;
    SamplerMoeQT sw_up;
    SamplerMoeQT sw_down;
    SamplerMoeQT sh_gate;
    SamplerMoeQT sh_up;
    SamplerMoeQT sh_down;
    SamplerMoeQT sh_egate;
    uint M;
    uint u_max;
    uint _p0;
    uint _p1;
};

kernel void moe_down_fused_m1(
    device const uint* unique_experts [[buffer(0)]],
    device const uint* num_unique [[buffer(1)]],
    device const float* union_w [[buffer(2)]],
    device const float* act [[buffer(3)]],
    device const float* s_act [[buffer(4)]],
    device const float* s_scale [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant SamplerMoeParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint nu = num_unique[0];
    const uint half_id = lane >> 4;
    const uint blk = lane & 15u;
    const uint row = tg * 8u + sg * 2u + half_id;  // < 2048 for grid 256

    // Step A: routed down accumulation across unique experts.
    float r_acc = 0.0f;
    for (uint u = 0; u < nu; ++u) {
        const uint e = unique_experts[u];
        const uint rglob = e * 2048u + row;
        const uint word0 = rglob * 48u + blk * 3u;
        const uint gidx = rglob * 8u + (blk >> 1);
        float s = load_bf16_rem(p.sw_down.s, p.sw_down.s_rem, gidx);
        float b = load_bf16_rem(p.sw_down.b, p.sw_down.b_rem, gidx);
        float a = dot_q3_32_inline(p.sw_down.w, p.sw_down.w_rem, word0, s, b, act + u * 512u + blk * 32u);
        float d = a;
        d += simd_shuffle_xor(d, 8u);
        d += simd_shuffle_xor(d, 4u);
        d += simd_shuffle_xor(d, 2u);
        d += simd_shuffle_xor(d, 1u);
        if (blk == 0u) r_acc += d * union_w[u * 8u + 0u];
    }

    // Step B: shared down (8-bit, gs=128, K=512).
    const uint wi_base = row * 128u + blk * 8u;
    const uint sgidx = row * 4u + (blk >> 2);
    const float sh_s = load_bf16_rem(p.sh_down.s, p.sh_down.s_rem, sgidx);
    const float sh_b = load_bf16_rem(p.sh_down.b, p.sh_down.b_rem, sgidx);
    float sd = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        float4 wq = dequant_8b_4(load_u32_rem(p.sh_down.w, p.sh_down.w_rem, wi_base + i), sh_s, sh_b);
        float4 xv = *reinterpret_cast<device const float4*>(s_act + blk * 32u + i * 4u);
        sd += dot(wq, xv);
    }
    sd += simd_shuffle_xor(sd, 8u);
    sd += simd_shuffle_xor(sd, 4u);
    sd += simd_shuffle_xor(sd, 2u);
    sd += simd_shuffle_xor(sd, 1u);

    // Step C.
    if (blk == 0u) out[row] = r_acc + s_scale[0] * sd;
}

// ---------------------------------------------------------------------------------------------
// MoE gate+up+SwiGLU (M=1), register-lean. Grid (64, 8, 1), tg (128, 1, 1).
// act[u * 512 + row] = silu(gate . x) * (up . x); K = 2048 (64 blocks of 32), gs = 64.
// ---------------------------------------------------------------------------------------------
kernel void moe_gate_up_swiglu_q3_m1(
    device const uint* unique_experts [[buffer(0)]],
    device const uint* num_unique [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* act [[buffer(3)]],
    constant SamplerMoeParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint u = tgid.y;
    if (u >= num_unique[0]) return;
    const uint e = unique_experts[u];
    for (uint j = 0; j < 2u; ++j) {
        const uint row = tgid.x * 8u + sg * 2u + j;
        const uint rglob = e * 512u + row;
        float ag = 0.0f;
        float au = 0.0f;
        for (uint i = 0; i < 2u; ++i) {
            const uint blk = lane + 32u * i;
            const uint word0 = rglob * 192u + blk * 3u;
            const uint gidx = rglob * 32u + (blk >> 1);
            device const float* xb = x + blk * 32u;
            float gs = load_bf16_rem(p.sw_gate.s, p.sw_gate.s_rem, gidx);
            float gb = load_bf16_rem(p.sw_gate.b, p.sw_gate.b_rem, gidx);
            ag += dot_q3_32_inline(p.sw_gate.w, p.sw_gate.w_rem, word0, gs, gb, xb);
            float us = load_bf16_rem(p.sw_up.s, p.sw_up.s_rem, gidx);
            float ub = load_bf16_rem(p.sw_up.b, p.sw_up.b_rem, gidx);
            au += dot_q3_32_inline(p.sw_up.w, p.sw_up.w_rem, word0, us, ub, xb);
        }
        float g = simd_sum(ag);
        float uu = simd_sum(au);
        if (lane == 0u) act[u * 512u + row] = (g / (1.0f + exp(-g))) * uu;
    }
}

// ---------------------------------------------------------------------------------------------
// Fused GDN M=1 kernels. SamplerGdnParams matches GdnParams in gdn.metal (32 bytes).
// ---------------------------------------------------------------------------------------------
struct SamplerGdnParams {
    uint M;
    uint conv_w_rem;
    uint a_log_rem;
    uint dt_bias_rem;
    uint norm_w_rem;
    uint _p0;
    uint _p1;
    uint _p2;
};

// Grid (16,1,1), tg (128,1,1): 64 simdgroups = 64 heads of 128 channels (16 Q, 16 K, 32 V).
kernel void gdn_conv_l2norm_m1(
    device const float* conv_state_in [[buffer(0)]],
    device const float* mixed_qkv [[buffer(1)]],
    device const uint* conv_w [[buffer(2)]],
    device float* conv_state_out [[buffer(3)]],
    device float* q_norm [[buffer(4)]],
    device float* k_norm [[buffer(5)]],
    device float* v_out [[buffer(6)]],
    constant SamplerGdnParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint head = tg * 4u + sg;
    float val[4];
    float sq = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        const uint c = head * 128u + lane + 32u * i;
        const float s0 = conv_state_in[c];
        const float s1 = conv_state_in[8192u + c];
        const float s2 = conv_state_in[16384u + c];
        const float xv = mixed_qkv[c];
        conv_state_out[c] = s1;
        conv_state_out[8192u + c] = s2;
        conv_state_out[16384u + c] = xv;
        float acc = s0 * load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 0u)
                  + s1 * load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 1u)
                  + s2 * load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 2u)
                  + xv * load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 3u);
        val[i] = acc / (1.0f + precise::exp(-acc));
        sq += val[i] * val[i];
    }
    const float s = simd_sum(sq);
    if (head < 16u) {
        const float sc = precise::rsqrt(s + 1e-6f) * 0.0883883476f;
        for (uint i = 0; i < 4u; ++i) q_norm[head * 128u + lane + 32u * i] = val[i] * sc;
    } else if (head < 32u) {
        const float sc = precise::rsqrt(s + 1e-6f);
        for (uint i = 0; i < 4u; ++i) k_norm[(head - 16u) * 128u + lane + 32u * i] = val[i] * sc;
    } else {
        for (uint i = 0; i < 4u; ++i) v_out[(head - 32u) * 128u + lane + 32u * i] = val[i];
    }
}

// Grid (32,1,1) (hv = tg), tg (256,1,1): 8 simdgroups x 16 value rows each.
kernel void gdn_recurrent_rmsnorm_m1(
    device const float* q_norm [[buffer(0)]],
    device const float* k_norm [[buffer(1)]],
    device const float* v_in [[buffer(2)]],
    device const float* a [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device const float* z [[buffer(5)]],
    device const uint* a_log [[buffer(6)]],
    device const uint* dt_bias [[buffer(7)]],
    device const uint* norm_w [[buffer(8)]],
    device const float* state_in [[buffer(9)]],
    device float* state_out [[buffer(10)]],
    device float* gated_out [[buffer(11)]],
    constant SamplerGdnParams& p [[buffer(12)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg;
    const uint hk = hv >> 1;
    float q_reg[4];
    float k_reg[4];
    for (uint i = 0; i < 4u; ++i) {
        q_reg[i] = q_norm[hk * 128u + lane + 32u * i];
        k_reg[i] = k_norm[hk * 128u + lane + 32u * i];
    }
    const float al = load_bf16_rem(a_log, p.a_log_rem, hv);
    const float db = load_bf16_rem(dt_bias, p.dt_bias_rem, hv);
    const float xa = a[hv] + db;
    const float sp = (xa > 20.0f) ? xa : precise::log(1.0f + precise::exp(xa));
    const float g = precise::exp(-precise::exp(al) * sp);
    const float beta = 1.0f / (1.0f + precise::exp(-b[hv]));

    threadgroup float sh_y[128];
    for (uint r = 0; r < 16u; ++r) {
        const uint dv = sg * 16u + r;
        const uint base = (hv * 128u + dv) * 128u;
        float s_reg[4];
        for (uint i = 0; i < 4u; ++i) s_reg[i] = state_in[base + lane + 32u * i] * g;
        const float kv_mem = simd_sum(s_reg[0] * k_reg[0] + s_reg[1] * k_reg[1] + s_reg[2] * k_reg[2] + s_reg[3] * k_reg[3]);
        const float delta = (v_in[hv * 128u + dv] - kv_mem) * beta;
        for (uint i = 0; i < 4u; ++i) {
            s_reg[i] += k_reg[i] * delta;
            state_out[base + lane + 32u * i] = s_reg[i];
        }
        const float yv = simd_sum(s_reg[0] * q_reg[0] + s_reg[1] * q_reg[1] + s_reg[2] * q_reg[2] + s_reg[3] * q_reg[3]);
        if (lane == 0u) sh_y[dv] = yv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float yv = (tid < 128u) ? sh_y[tid] : 0.0f;
    const float sq = simd_sum(yv * yv);
    threadgroup float sh_sq[8];
    if (lane == 0u) sh_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint s = 0; s < 8u; ++s) tot += sh_sq[s];
    const float inv_rms = precise::rsqrt(tot / 128.0f + 1e-6f);
    if (tid < 128u) {
        const float nw = load_bf16_rem(norm_w, p.norm_w_rem, tid);
        const float sig = 1.0f / (1.0f + precise::exp(-z[hv * 128u + tid]));
        gated_out[hv * 128u + tid] = yv * inv_rms * nw * sig;
    }
}
