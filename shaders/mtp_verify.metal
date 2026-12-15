// mtp_verify.metal - Milestone B4: MTP d3 speculative decoding, fused M<=4 verification kernels,
// GDN/PLE rollback helpers and batched argmax.
#include "qmm_common.h"

// ---------------------------------------------------------------------------------------------
// ABI structs (must match host byte-for-byte).
// ---------------------------------------------------------------------------------------------
struct MtpMoeQT {
    device const uint* w;
    device const uint* s;
    device const uint* b;
    uint w_rem;
    uint s_rem;
    uint b_rem;
    uint _pad;
};  // 40 B

struct MtpMoeParams {
    MtpMoeQT router;
    MtpMoeQT sw_gate;
    MtpMoeQT sw_up;
    MtpMoeQT sw_down;
    MtpMoeQT sh_gate;
    MtpMoeQT sh_up;
    MtpMoeQT sh_down;
    MtpMoeQT sh_egate;
    uint M;
    uint u_max;
    uint _p0;
    uint _p1;
};  // 336 B

struct HcUpMixM4Params {
    uint K, group, bits, gs_shift, w_rem, s_rem, b_rem, w_stride_u32, s_stride_u16, has_combine, M, _p0;
};  // 48 B

struct RollbackParams {
    uint a;  // accepted token count a in 1..3
    uint _p0, _p1, _p2;
};  // 16 B

struct SliceCopyParams {
    uint src_off;
    uint dst_off;
    uint count;
    uint _pad;
};  // 16 B

struct ArgmaxBatchParams {
    uint M;
    uint N;
    uint num_groups;
    uint _pad;
};  // 16 B

struct RequantLmParams {
    uint N, K, w_rem, s_rem, b_rem, w_stride_u32, s_stride_u16, _pad;  // _pad = remap_cut (0: identity)
};  // 32 B

struct HcDownInjParams {
    uint M, K, N_down, N_inj, bits, gs_shift;
    uint d_w_rem, d_s_rem, d_b_rem, d_w_stride, d_s_stride, has_inj;
    uint i_w_rem, i_s_rem, i_b_rem, i_w_stride, i_s_stride, p0, p1, _p2;  // p0: inject bits (0 = same as bits); p1: pre-SiLU(0.25 x) the down rows
};  // 80 B

// ---------------------------------------------------------------------------------------------
// Inline dot helpers: weights loaded ONCE, applied to up to 4 tokens.
// sum_i (q_i*s + b) * x_i == s * sum(q_i*x_i) + b * sum(x_i).
// ---------------------------------------------------------------------------------------------

// float4 loads from device / threadgroup memory (overloaded on address space).
inline float4 mtp_ld4(device const float* p, uint i) { return reinterpret_cast<device const float4*>(p)[i]; }
inline float4 mtp_ld4(threadgroup const float* p, uint i) { return reinterpret_cast<threadgroup const float4*>(p)[i]; }

// Nibbles of one uint32, matching dequant_4b_8 element order.
inline float4 mtp_q4_lo(uint pk) {
    return float4(float(pk & 0xFu), float((pk >> 4) & 0xFu), float((pk >> 8) & 0xFu), float((pk >> 12) & 0xFu));
}
inline float4 mtp_q4_hi(uint pk) {
    return float4(float((pk >> 16) & 0xFu), float((pk >> 20) & 0xFu), float((pk >> 24) & 0xFu), float((pk >> 28) & 0xFu));
}

// Branchless 3-bit (3, 64) dot: sum_i q_i * x_i for 32 weights in (w0, w1, w2); bit positions match
// dequant_3b_32. x0..x7 are the eight float4 chunks of the 32 activations.
inline float mtp_q3_dot32_branchless(uint w0, uint w1, uint w2,
                                     float4 x0, float4 x1, float4 x2, float4 x3,
                                     float4 x4, float4 x5, float4 x6, float4 x7) {
    const float4 c0 = float4(float(w0 & 7u), float((w0 >> 3) & 7u), float((w0 >> 6) & 7u), float((w0 >> 9) & 7u));
    const float4 c1 = float4(float((w0 >> 12) & 7u), float((w0 >> 15) & 7u), float((w0 >> 18) & 7u), float((w0 >> 21) & 7u));
    const float4 c2 = float4(float((w0 >> 24) & 7u), float((w0 >> 27) & 7u),
                             float(((w0 >> 30) & 3u) | ((w1 & 1u) << 2)), float((w1 >> 1) & 7u));
    const float4 c3 = float4(float((w1 >> 4) & 7u), float((w1 >> 7) & 7u), float((w1 >> 10) & 7u), float((w1 >> 13) & 7u));
    const float4 c4 = float4(float((w1 >> 16) & 7u), float((w1 >> 19) & 7u), float((w1 >> 22) & 7u), float((w1 >> 25) & 7u));
    const float4 c5 = float4(float((w1 >> 28) & 7u), float(((w1 >> 31) & 1u) | ((w2 & 3u) << 1)),
                             float((w2 >> 2) & 7u), float((w2 >> 5) & 7u));
    const float4 c6 = float4(float((w2 >> 8) & 7u), float((w2 >> 11) & 7u), float((w2 >> 14) & 7u), float((w2 >> 17) & 7u));
    const float4 c7 = float4(float((w2 >> 20) & 7u), float((w2 >> 23) & 7u), float((w2 >> 26) & 7u), float((w2 >> 29) & 7u));
    const float4 t = (c0 * x0 + c1 * x1) + (c2 * x2 + c3 * x3) + ((c4 * x4 + c5 * x5) + (c6 * x6 + c7 * x7));
    return (t.x + t.y) + (t.z + t.w);
}

inline float mtp_xsum8(float4 x0, float4 x1, float4 x2, float4 x3, float4 x4, float4 x5, float4 x6, float4 x7) {
    const float4 t = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
    return (t.x + t.y) + (t.z + t.w);
}

// Compact 4-weights-at-a-time unpackers. Step i (0..7 / 0..3) extracts the 12 / 20 / 24 bits at bit offset
// 12 i / 20 i / 24 i of the little-endian weight stream held in consecutive words. Bits above the used
// width are don't-care (the unpack4 helpers only read the low bits); bit positions match dequant_3b_32 /
// dequant_5b_32 / dequant_6b_16.
inline uint mtp_q3_v12(uint w0, uint w1, uint w2, uint i) {
    switch (i) {
        case 0u: return w0;                        // bits   0..11 of w0
        case 1u: return w0 >> 12;                  // bits  12..23
        case 2u: return (w0 >> 24) | (w1 << 8);    // bits  24..35
        case 3u: return w1 >> 4;                   // bits  36..47
        case 4u: return w1 >> 16;                  // bits  48..59
        case 5u: return (w1 >> 28) | (w2 << 4);    // bits  60..71
        case 6u: return w2 >> 8;                   // bits  72..83
        default: return w2 >> 20;                  // bits  84..95
    }
}
inline float4 mtp_unpack4_3b(uint v) {
    return float4(float(v & 7u), float((v >> 3) & 7u), float((v >> 6) & 7u), float((v >> 9) & 7u));
}

inline uint mtp_q5_v20(uint w0, uint w1, uint w2, uint w3, uint w4, uint i) {
    switch (i) {
        case 0u: return w0;                        // bits   0..19
        case 1u: return (w0 >> 20) | (w1 << 12);   // bits  20..39
        case 2u: return w1 >> 8;                   // bits  40..59
        case 3u: return (w1 >> 28) | (w2 << 4);    // bits  60..79
        case 4u: return (w2 >> 16) | (w3 << 16);   // bits  80..99
        case 5u: return w3 >> 4;                   // bits 100..119
        case 6u: return (w3 >> 24) | (w4 << 8);    // bits 120..139
        default: return w4 >> 12;                  // bits 140..159
    }
}
inline float4 mtp_unpack4_5b(uint v) {
    return float4(float(v & 31u), float((v >> 5) & 31u), float((v >> 10) & 31u), float((v >> 15) & 31u));
}

inline uint mtp_q6_v24(uint w0, uint w1, uint w2, uint i) {
    switch (i) {
        case 0u: return w0;                        // bits  0..23
        case 1u: return (w0 >> 24) | (w1 << 8);    // bits 24..47
        case 2u: return (w1 >> 16) | (w2 << 16);   // bits 48..71
        default: return w2 >> 8;                   // bits 72..95
    }
}
inline float4 mtp_unpack4_6b(uint v) {
    return float4(float(v & 63u), float((v >> 6) & 63u), float((v >> 12) & 63u), float((v >> 18) & 63u));
}

// Collect active tokens (union weight != 0) of one unique expert.
template <uint MT = 4u>
inline uint mtp_collect(device const float* uw, uint M, thread uint* am, thread float* aw) {
    uint na = 0u;
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        const float wv = uw[m];
        if (m < M && wv != 0.0f) {
            am[na] = m;
            aw[na] = wv;
            na += 1u;
        }
    }
    return na;
}

// Threadgroup-memory overload (union weights preloaded to threadgroup memory).
template <uint MT = 4u>
inline uint mtp_collect(threadgroup const float* uw, uint M, thread uint* am, thread float* aw) {
    uint na = 0u;
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        const float wv = uw[m];
        if (m < M && wv != 0.0f) {
            am[na] = m;
            aw[na] = wv;
            na += 1u;
        }
    }
    return na;
}

// Load 3 consecutive (byte-shifted) words. WZ: w_rem == 0 known (hoisted by the caller). When !WZ the runtime
// w_rem is still checked: an aligned tensor must never reach the shifted path (rsh = 32 would be UB).
template <bool WZ>
inline void mtp_load3(device const uint* w, uint w_rem, uint wi, thread uint& w0, thread uint& w1, thread uint& w2) {
    if (WZ || w_rem == 0u) {
        w0 = w[wi];
        w1 = w[wi + 1u];
        w2 = w[wi + 2u];
        return;
    }
    const uint sh = w_rem * 8u;
    const uint rsh = 32u - sh;
    const uint u0 = w[wi];
    const uint u1 = w[wi + 1u];
    const uint u2 = w[wi + 2u];
    const uint u3 = w[wi + 3u];
    w0 = (u0 >> sh) | (u1 << rsh);
    w1 = (u1 >> sh) | (u2 << rsh);
    w2 = (u2 >> sh) | (u3 << rsh);
}

// Active-token collect from a precomputed bitmask (bit m set <=> m < M && uw[m] != 0).
template <uint MT = 4u>
inline uint mtp_collect_mask(uint mask, threadgroup const float* uw, thread uint* am, thread float* aw) {
    uint na = 0u;
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        if (((mask >> m) & 1u) != 0u) {
            am[na] = m;
            aw[na] = uw[m];
            na += 1u;
        }
    }
    return na;
}

// Load N consecutive words (w_rem == 0) with the widest loads the ACTUAL address alignment allows:
// uint4 when 16-byte aligned, uint2 when 8-byte aligned, scalar otherwise (tails: uint2 / scalar).
template <uint N>
inline void mtp_ldw_aligned(device const uint* wp, thread uint* out) {
    const ulong a = reinterpret_cast<ulong>(wp);
    constexpr uint N4 = N >> 2;
    constexpr uint R = N & 3u;
    if ((a & 15ul) == 0ul) {
        #pragma unroll
        for (uint i = 0; i < N4; ++i) {
            const uint4 v = reinterpret_cast<device const uint4*>(wp)[i];
            out[4u * i] = v.x;
            out[4u * i + 1u] = v.y;
            out[4u * i + 2u] = v.z;
            out[4u * i + 3u] = v.w;
        }
        if (R >= 2u) {
            const uint2 v = *reinterpret_cast<device const uint2*>(wp + 4u * N4);
            out[4u * N4] = v.x;
            out[4u * N4 + 1u] = v.y;
        }
        if ((R & 1u) != 0u) out[N - 1u] = wp[N - 1u];
    } else if ((a & 7ul) == 0ul) {
        #pragma unroll
        for (uint i = 0; i < N / 2u; ++i) {
            const uint2 v = reinterpret_cast<device const uint2*>(wp)[i];
            out[2u * i] = v.x;
            out[2u * i + 1u] = v.y;
        }
        if ((N & 1u) != 0u) out[N - 1u] = wp[N - 1u];
    } else {
        #pragma unroll
        for (uint i = 0; i < N; ++i) out[i] = wp[i];
    }
}

// Load N consecutive words into registers. WZ: w_rem == 0 known (hoisted by caller). VEC: alignment-checked
// vector loads (see mtp_ldw_aligned); otherwise scalar loads.
template <uint N, bool WZ, bool VEC>
inline void mtp_load_words(device const uint* w, uint w_rem, uint base, thread uint* out) {
    if (WZ) {
        device const uint* wp = w + base;
        if (VEC) {
            mtp_ldw_aligned<N>(wp, out);
        } else {
            #pragma unroll
            for (uint i = 0; i < N; ++i) out[i] = wp[i];
        }
    } else {
        const uint sh = w_rem * 8u;
        const uint rsh = 32u - sh;
        uint prev = w[base];
        #pragma unroll
        for (uint i = 0; i < N; ++i) {
            const uint nx = w[base + i + 1u];
            out[i] = (prev >> sh) | (nx << rsh);
            prev = nx;
        }
    }
}

// Quantized values (as float4) of 4-column chunk c (0..15) of one 64-element group held in ww[2 * BITS].
template <uint BITS>
inline float4 mtp_gq_chunk(thread const uint* ww, uint c);

template <>
inline float4 mtp_gq_chunk<8u>(thread const uint* ww, uint c) {
    const uint pk = ww[c];
    return float4(float(pk & 0xFFu), float((pk >> 8) & 0xFFu), float((pk >> 16) & 0xFFu), float((pk >> 24) & 0xFFu));
}

template <>
inline float4 mtp_gq_chunk<4u>(thread const uint* ww, uint c) {
    const uint pk = ww[c >> 1];
    return ((c & 1u) == 0u) ? mtp_q4_lo(pk) : mtp_q4_hi(pk);
}

template <>
inline float4 mtp_gq_chunk<6u>(thread const uint* ww, uint c) {
    thread const uint* b = ww + 3u * (c >> 2);
    return mtp_unpack4_6b(mtp_q6_v24(b[0], b[1], b[2], c & 3u));
}

template <>
inline float4 mtp_gq_chunk<5u>(thread const uint* ww, uint c) {
    thread const uint* b = ww + 5u * (c >> 3);
    return mtp_unpack4_5b(mtp_q5_v20(b[0], b[1], b[2], b[3], b[4], c & 7u));
}

// 4-bit (4, 64) group: 64 weights = 8 words, unpacked ONCE per word and applied to the active tokens.
// x is pre-offset to the group; token k reads x + am[k] * xs.
template <uint NK>
inline void mtp_dot_q4_act(device const uint* w, uint w_rem, uint word0, float s, float b,
                           device const float* x, uint xs, thread const uint* am, uint na,
                           thread float* acc) {
    float qsum[NK];
    float xsum[NK];
    #pragma unroll
    for (uint k = 0; k < NK; ++k) { qsum[k] = 0.0f; xsum[k] = 0.0f; }
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        const uint pk = load_u32_rem(w, w_rem, word0 + i);
        const float4 qa = mtp_q4_lo(pk);
        const float4 qb = mtp_q4_hi(pk);
        #pragma unroll
        for (uint k = 0; k < NK; ++k) {
            if (k < na) {
                device const float* xp = x + am[k] * xs;
                const float4 xa = mtp_ld4(xp, 2u * i);
                const float4 xb = mtp_ld4(xp, 2u * i + 1u);
                qsum[k] += dot(qa, xa) + dot(qb, xb);
                xsum[k] += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
            }
        }
    }
    #pragma unroll
    for (uint k = 0; k < NK; ++k) {
        if (k < na) acc[k] += s * qsum[k] + b * xsum[k];
    }
}

// 4-bit (4, 64) half group: 32 weights = 4 words.
template <uint NK>
inline void mtp_dot_q4_half_act(device const uint* w, uint w_rem, uint word0, float s, float b,
                                device const float* x, uint xs, thread const uint* am, uint na,
                                thread float* acc) {
    float qsum[NK];
    float xsum[NK];
    #pragma unroll
    for (uint k = 0; k < NK; ++k) { qsum[k] = 0.0f; xsum[k] = 0.0f; }
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        const uint pk = load_u32_rem(w, w_rem, word0 + i);
        const float4 qa = mtp_q4_lo(pk);
        const float4 qb = mtp_q4_hi(pk);
        #pragma unroll
        for (uint k = 0; k < NK; ++k) {
            if (k < na) {
                device const float* xp = x + am[k] * xs;
                const float4 xa = mtp_ld4(xp, 2u * i);
                const float4 xb = mtp_ld4(xp, 2u * i + 1u);
                qsum[k] += dot(qa, xa) + dot(qb, xb);
                xsum[k] += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
            }
        }
    }
    #pragma unroll
    for (uint k = 0; k < NK; ++k) {
        if (k < na) acc[k] += s * qsum[k] + b * xsum[k];
    }
}


// One quantized block (BITS in {4,5,6,8}) dotted with up to MT tokens; weights unpacked ONCE.
// xb points at token 0's block start; token m is at xb + m * xs. Adds s*sum(q*x) + b*sum(x) into acc[m].
template <uint BITS, uint MT, typename XP>
inline void mtp_block_acc(XP xb, uint xs, device const uint* w, uint w_rem, uint wi,
                          float s, float b, uint M, thread float* acc) {
    if (BITS == 8u) {
        const float4 wv = dequant_8b_4(load_u32_rem(w, w_rem, wi), s, b);
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < M) acc[m] += dot(wv, mtp_ld4(xb + m * xs, 0u));
        }
    } else if (BITS == 4u) {
        const uint pk = load_u32_rem(w, w_rem, wi);
        const float4 qa = mtp_q4_lo(pk);
        const float4 qb = mtp_q4_hi(pk);
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < M) {
                const float4 xa = mtp_ld4(xb + m * xs, 0u);
                const float4 xc = mtp_ld4(xb + m * xs, 1u);
                const float qsum = dot(qa, xa) + dot(qb, xc);
                const float xsum = (xa.x + xa.y + xa.z + xa.w) + (xc.x + xc.y + xc.z + xc.w);
                acc[m] += s * qsum + b * xsum;
            }
        }
    } else if (BITS == 6u) {
        uint ww[3];
        if (w_rem == 0u) mtp_load_words<3u, true, true>(w, 0u, wi, ww);
        else mtp_load_words<3u, false, false>(w, w_rem, wi, ww);
        float qsum[MT];
        float xsum[MT];
        #pragma unroll
        for (uint m = 0; m < MT; ++m) { qsum[m] = 0.0f; xsum[m] = 0.0f; }
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            const float4 q = mtp_unpack4_6b(mtp_q6_v24(ww[0], ww[1], ww[2], i));
            #pragma unroll
            for (uint m = 0; m < MT; ++m) {
                if (m < M) {
                    const float4 xv = mtp_ld4(xb + m * xs, i);
                    qsum[m] += dot(q, xv);
                    xsum[m] += xv.x + xv.y + xv.z + xv.w;
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < M) acc[m] += s * qsum[m] + b * xsum[m];
        }
    } else {
        uint ww[5];
        if (w_rem == 0u) mtp_load_words<5u, true, true>(w, 0u, wi, ww);
        else mtp_load_words<5u, false, false>(w, w_rem, wi, ww);
        float qsum[MT];
        float xsum[MT];
        #pragma unroll
        for (uint m = 0; m < MT; ++m) { qsum[m] = 0.0f; xsum[m] = 0.0f; }
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const float4 q = mtp_unpack4_5b(mtp_q5_v20(ww[0], ww[1], ww[2], ww[3], ww[4], i));
            #pragma unroll
            for (uint m = 0; m < MT; ++m) {
                if (m < M) {
                    const float4 xv = mtp_ld4(xb + m * xs, i);
                    qsum[m] += dot(q, xv);
                    xsum[m] += xv.x + xv.y + xv.z + xv.w;
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < M) acc[m] += s * qsum[m] + b * xsum[m];
        }
    }
}

// Shared-expert 8-bit (8, 128) down: weights dequantized once, applied to M tokens (M <= MT).
template <uint MT = 4u>
inline void mtp_sh_down_m(constant MtpMoeParams& p, uint row, uint blk,
                          device const float* s_act, uint M, thread float* sd) {
    const uint wi_base = row * 128u + blk * 8u;
    const uint sgidx = row * 4u + (blk >> 2);
    const float sh_s = load_bf16_rem(p.sh_down.s, p.sh_down.s_rem, sgidx);
    const float sh_b = load_bf16_rem(p.sh_down.b, p.sh_down.b_rem, sgidx);
    for (uint i = 0; i < 8u; ++i) {
        const float4 wq = dequant_8b_4(load_u32_rem(p.sh_down.w, p.sh_down.w_rem, wi_base + i), sh_s, sh_b);
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < M) {
                const float4 xv = *reinterpret_cast<device const float4*>(s_act + m * 512u + blk * 32u + i * 4u);
                sd[m] += dot(wq, xv);
            }
        }
    }
}

// Two-row shared-expert 8-bit (8, 128) down: rows row0 and row0 + 1 share the s_act reads. Weights are loaded
// once per row (alignment-checked uint4 / uint2 loads when w_rem == 0). Adds into sd0[m] / sd1[m] (m < M).
template <uint MT = 4u>
inline void mtp_sh_down_m2(constant MtpMoeParams& p, uint row0, uint blk, device const float* s_act, uint M,
                           thread float* sd0, thread float* sd1) {
    const uint wb0 = row0 * 128u + blk * 8u;
    const uint wb1 = wb0 + 128u;
    const uint sgi0 = row0 * 4u + (blk >> 2);
    const uint sgi1 = sgi0 + 4u;
    const float s0 = load_bf16_rem(p.sh_down.s, p.sh_down.s_rem, sgi0);
    const float b0 = load_bf16_rem(p.sh_down.b, p.sh_down.b_rem, sgi0);
    const float s1 = load_bf16_rem(p.sh_down.s, p.sh_down.s_rem, sgi1);
    const float b1 = load_bf16_rem(p.sh_down.b, p.sh_down.b_rem, sgi1);
    uint ww0[8];
    uint ww1[8];
    if (p.sh_down.w_rem == 0u) {
        mtp_load_words<8u, true, true>(p.sh_down.w, 0u, wb0, ww0);
        mtp_load_words<8u, true, true>(p.sh_down.w, 0u, wb1, ww1);
    } else {
        mtp_load_words<8u, false, false>(p.sh_down.w, p.sh_down.w_rem, wb0, ww0);
        mtp_load_words<8u, false, false>(p.sh_down.w, p.sh_down.w_rem, wb1, ww1);
    }
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        const float4 wq0 = dequant_8b_4(ww0[i], s0, b0);
        const float4 wq1 = dequant_8b_4(ww1[i], s1, b1);
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < M) {
                const float4 xv = *reinterpret_cast<device const float4*>(s_act + m * 512u + blk * 32u + i * 4u);
                sd0[m] += dot(wq0, xv);
                sd1[m] += dot(wq1, xv);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Router logits, M <= 4. Grid (64, 1, 1), tg (128, 1, 1); one expert per simdgroup e = tg * 4 + sg.
// ---------------------------------------------------------------------------------------------
template <uint MT, bool IS_FULL>
inline void mtp_router_row(device const float* x, device float* logits, constant MtpMoeParams& p,
                           uint e, uint lane) {
    const uint M = IS_FULL ? MT : p.M;
    float acc[MT];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) acc[m] = 0.0f;
    if (p.router.w_rem == 0u) {
        device const uint* wrow = p.router.w + e * 1024u;
        if ((reinterpret_cast<ulong>(wrow) & 15ul) == 0ul) {
            // 16-byte aligned row: one uint4 (8 bf16 weights) per lane per step, 8 steps.
            device const uint4* wrow4 = reinterpret_cast<device const uint4*>(wrow);
            for (uint i = 0; i < 8u; ++i) {
                const uint wi4 = lane + 32u * i;
                const uint4 wd = wrow4[wi4];
                const float wa0 = bf16_to_float(ushort(wd.x & 0xFFFFu));
                const float wa1 = bf16_to_float(ushort(wd.x >> 16));
                const float wa2 = bf16_to_float(ushort(wd.y & 0xFFFFu));
                const float wa3 = bf16_to_float(ushort(wd.y >> 16));
                const float wb0 = bf16_to_float(ushort(wd.z & 0xFFFFu));
                const float wb1 = bf16_to_float(ushort(wd.z >> 16));
                const float wb2 = bf16_to_float(ushort(wd.w & 0xFFFFu));
                const float wb3 = bf16_to_float(ushort(wd.w >> 16));
                const uint c = wi4 * 8u;
                #pragma unroll
                for (uint m = 0; m < MT; ++m) {
                    if (m < M) {
                        const float4 xa = *reinterpret_cast<device const float4*>(x + m * 2048u + c);
                        const float4 xb = *reinterpret_cast<device const float4*>(x + m * 2048u + c + 4u);
                        acc[m] += (wa0 * xa.x + wa1 * xa.y) + (wa2 * xa.z + wa3 * xa.w)
                                + ((wb0 * xb.x + wb1 * xb.y) + (wb2 * xb.z + wb3 * xb.w));
                    }
                }
            }
        } else {
            for (uint i = 0; i < 32u; ++i) {
                const uint wi = lane + 32u * i;
                const uint wd = wrow[wi];
                const float w0 = bf16_to_float(ushort(wd & 0xFFFFu));
                const float w1 = bf16_to_float(ushort(wd >> 16));
                const uint c = wi * 2u;
                #pragma unroll
                for (uint m = 0; m < MT; ++m) {
                    if (m < M) {
                        const float2 xv = *reinterpret_cast<device const float2*>(x + m * 2048u + c);
                        acc[m] += w0 * xv.x + w1 * xv.y;
                    }
                }
            }
        }
    } else {
        for (uint i = 0; i < 64u; ++i) {
            const uint c = lane + 32u * i;
            const float wv = load_bf16_rem(p.router.w, p.router.w_rem, e * 2048u + c);
            #pragma unroll
            for (uint m = 0; m < MT; ++m) {
                if (m < M) acc[m] += wv * x[m * 2048u + c];
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        if (m < M) {
            const float s = simd_sum(acc[m]);
            if (lane == 0u) logits[m * 256u + e] = s;
        }
    }
}

#define MTP_ROUTER_KERNEL(NAME, MT)                                                    \
kernel void NAME(                                                                      \
    device const float* x [[buffer(0)]],                                               \
    device float* logits [[buffer(1)]],                                                \
    constant MtpMoeParams& p [[buffer(2)]],                                            \
    uint tg [[threadgroup_position_in_grid]],                                          \
    uint sg [[simdgroup_index_in_threadgroup]],                                        \
    uint lane [[thread_index_in_simdgroup]]                                            \
) {                                                                                    \
    const uint e = tg * 4u + sg;                                                       \
    if (e >= 256u) return;                                                             \
    if (p.M == MT) {                                                                   \
        mtp_router_row<MT, true>(x, logits, p, e, lane);                               \
    } else {                                                                           \
        mtp_router_row<MT, false>(x, logits, p, e, lane);                              \
    }                                                                                  \
}

MTP_ROUTER_KERNEL(moe_router_logits_m4, 4u)
MTP_ROUTER_KERNEL(moe_router_logits_m6, 6u)
MTP_ROUTER_KERNEL(moe_router_logits_m8, 8u)

// ---------------------------------------------------------------------------------------------
// Shared expert gate+up (8-bit, gs128) + SwiGLU, M <= 4. Grid (129, 1, 1), tg (128, 1, 1).
// One row per simdgroup (row = tg * 4 + sg). K = 2048 = 128 uint4 (16 columns each, gs = 128 = 8 uint4):
// lane reads uint4 q = lane + 32 i (i < 4) -> contiguous 512 B per simdgroup step. uint4 loads are used
// when w_rem == 0 and the row is 16-byte aligned (checked per matrix, independently for gate / up);
// otherwise four scalar load_u32_rem words are assembled.
// Row 512 (tg 128, sg 0) is the scalar shared_expert_gate row: s_scale[m] = sigmoid(dot(x[m], shared_expert_gate));
// rows 513..515 do nothing.
// ---------------------------------------------------------------------------------------------
inline uint4 mtp_sh_ld4(device const uint* w, uint w_rem, uint widx, bool vec) {
    if (vec) return *reinterpret_cast<device const uint4*>(w + widx);
    return uint4(load_u32_rem(w, w_rem, widx), load_u32_rem(w, w_rem, widx + 1u),
                 load_u32_rem(w, w_rem, widx + 2u), load_u32_rem(w, w_rem, widx + 3u));
}

template <uint MT, bool IS_FULL>
inline void mtp_shared_gate_up_row(device const float* x, device float* s_act, constant MtpMoeParams& p,
                                   uint row, uint lane) {
    const uint M = IS_FULL ? MT : p.M;
    float ag[MT];
    float au[MT];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
    const bool gvec = (p.sh_gate.w_rem == 0u) &&
                      ((reinterpret_cast<ulong>(p.sh_gate.w + row * 512u) & 15ul) == 0ul);
    const bool uvec = (p.sh_up.w_rem == 0u) &&
                      ((reinterpret_cast<ulong>(p.sh_up.w + row * 512u) & 15ul) == 0ul);
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        const uint q = lane + 32u * i;
        const uint col = q * 16u;
        const uint widx = row * 512u + q * 4u;
        const uint gidx = row * 16u + (q >> 3);
        const uint4 gw = mtp_sh_ld4(p.sh_gate.w, p.sh_gate.w_rem, widx, gvec);
        const uint4 uw = mtp_sh_ld4(p.sh_up.w, p.sh_up.w_rem, widx, uvec);
        const float gs = load_bf16_rem(p.sh_gate.s, p.sh_gate.s_rem, gidx);
        const float gb = load_bf16_rem(p.sh_gate.b, p.sh_gate.b_rem, gidx);
        const float us = load_bf16_rem(p.sh_up.s, p.sh_up.s_rem, gidx);
        const float ub = load_bf16_rem(p.sh_up.b, p.sh_up.b_rem, gidx);
        const float4 g0 = dequant_8b_4(gw.x, gs, gb);
        const float4 g1 = dequant_8b_4(gw.y, gs, gb);
        const float4 g2 = dequant_8b_4(gw.z, gs, gb);
        const float4 g3 = dequant_8b_4(gw.w, gs, gb);
        const float4 u0 = dequant_8b_4(uw.x, us, ub);
        const float4 u1 = dequant_8b_4(uw.y, us, ub);
        const float4 u2 = dequant_8b_4(uw.z, us, ub);
        const float4 u3 = dequant_8b_4(uw.w, us, ub);
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < M) {
                device const float4* xp = reinterpret_cast<device const float4*>(x + m * 2048u + col);
                const float4 x0 = xp[0];
                const float4 x1 = xp[1];
                const float4 x2 = xp[2];
                const float4 x3 = xp[3];
                ag[m] += (dot(g0, x0) + dot(g1, x1)) + (dot(g2, x2) + dot(g3, x3));
                au[m] += (dot(u0, x0) + dot(u1, x1)) + (dot(u2, x2) + dot(u3, x3));
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        if (m < M) {
            const float g = simd_sum(ag[m]);
            const float u = simd_sum(au[m]);
            if (lane == 0u) s_act[m * 512u + row] = (g / (1.0f + precise::exp(-g))) * u;
        }
    }
}

#define MTP_SHARED_GU_KERNEL(NAME, MT)                                                 \
kernel void NAME(                                                                      \
    device const float* x [[buffer(0)]],                                               \
    device float* s_act [[buffer(1)]],                                                 \
    device float* s_scale [[buffer(2)]],                                               \
    constant MtpMoeParams& p [[buffer(3)]],                                            \
    uint tg [[threadgroup_position_in_grid]],                                          \
    uint sg [[simdgroup_index_in_threadgroup]],                                        \
    uint lane [[thread_index_in_simdgroup]]                                            \
) {                                                                                    \
    const uint M = p.M;                                                                \
    const uint row = tg * 4u + sg;                                                     \
    if (row >= 512u) {                                                                 \
        if (row != 512u) return;                                                       \
        float acc[MT];                                                                 \
        _Pragma("unroll")                                                              \
        for (uint m = 0; m < MT; ++m) acc[m] = 0.0f;                                   \
        for (uint i = 0; i < 16u; ++i) {                                               \
            const uint wi = lane + 32u * i;                                            \
            const uint col = wi * 4u;                                                  \
            const uint packed = load_u32_rem(p.sh_egate.w, p.sh_egate.w_rem, wi);      \
            const uint g = col >> 6;                                                   \
            const float s = load_bf16_rem(p.sh_egate.s, p.sh_egate.s_rem, g);          \
            const float b = load_bf16_rem(p.sh_egate.b, p.sh_egate.b_rem, g);          \
            const float4 wv = dequant_8b_4(packed, s, b);                              \
            _Pragma("unroll")                                                          \
            for (uint m = 0; m < MT; ++m) {                                            \
                if (m < M) acc[m] += dot(wv, *reinterpret_cast<device const float4*>(x + m * 2048u + col)); \
            }                                                                          \
        }                                                                              \
        _Pragma("unroll")                                                              \
        for (uint m = 0; m < MT; ++m) {                                                \
            if (m < M) {                                                               \
                const float v = simd_sum(acc[m]);                                      \
                if (lane == 0u) s_scale[m] = 1.0f / (1.0f + precise::exp(-v));         \
            }                                                                          \
        }                                                                              \
        return;                                                                        \
    }                                                                                  \
    if (M == MT) {                                                                     \
        mtp_shared_gate_up_row<MT, true>(x, s_act, p, row, lane);                      \
    } else {                                                                           \
        mtp_shared_gate_up_row<MT, false>(x, s_act, p, row, lane);                     \
    }                                                                                  \
}

MTP_SHARED_GU_KERNEL(moe_shared_gate_up_q8_m4, 4u)
MTP_SHARED_GU_KERNEL(moe_shared_gate_up_q8_m6, 6u)
MTP_SHARED_GU_KERNEL(moe_shared_gate_up_q8_m8, 8u)

// ---------------------------------------------------------------------------------------------
// MoE gate+up+SwiGLU, 3-bit (3, 64), M in 1..4. Grid (64, u_max, 1), tg (128, 1, 1).
// act[(u * M + m) * 512 + row] = silu(gate . x_m) * (up . x_m) for tokens m with union_w[u, m] != 0.
// Each simdgroup owns 2 rows (row0 = tg * 8 + sg * 2, row1 = row0 + 1). K = 2048 = 64 blocks of 32 weights
// (3 words each); the 32 lanes take blocks lane (pass 0) and lane + 32 (pass 1), i.e. contiguous 384 B of
// weights and 1024 floats of x per pass. Block blk belongs to group (blk >> 1) (gs 64): scale / bias are
// applied per lane (per 32-weight half group) BEFORE the cross-lane simd_sum, which is exactly equivalent to
// the per-group math. Weights of the 4 blocks (gate0, up0, gate1, up1) are loaded first, then x is read ONCE
// per active token per 4-column step and dotted against all 4 unpacked weight vectors.
// ---------------------------------------------------------------------------------------------
template <bool GZ, bool UZ, uint NK>
inline void mtp_gu3_blk(constant MtpMoeParams& p, device const float* x, thread const uint* am, uint na,
                        uint word0, uint word1, uint sidx0, uint sidx1, uint blk,
                        thread float* ag0, thread float* au0, thread float* ag1, thread float* au1) {
    uint g0w[3];
    uint u0w[3];
    uint g1w[3];
    uint u1w[3];
    mtp_load3<GZ>(p.sw_gate.w, p.sw_gate.w_rem, word0, g0w[0], g0w[1], g0w[2]);
    mtp_load3<UZ>(p.sw_up.w, p.sw_up.w_rem, word0, u0w[0], u0w[1], u0w[2]);
    mtp_load3<GZ>(p.sw_gate.w, p.sw_gate.w_rem, word1, g1w[0], g1w[1], g1w[2]);
    mtp_load3<UZ>(p.sw_up.w, p.sw_up.w_rem, word1, u1w[0], u1w[1], u1w[2]);
    const float gs0 = load_bf16_rem(p.sw_gate.s, p.sw_gate.s_rem, sidx0);
    const float gb0 = load_bf16_rem(p.sw_gate.b, p.sw_gate.b_rem, sidx0);
    const float us0 = load_bf16_rem(p.sw_up.s, p.sw_up.s_rem, sidx0);
    const float ub0 = load_bf16_rem(p.sw_up.b, p.sw_up.b_rem, sidx0);
    const float gs1 = load_bf16_rem(p.sw_gate.s, p.sw_gate.s_rem, sidx1);
    const float gb1 = load_bf16_rem(p.sw_gate.b, p.sw_gate.b_rem, sidx1);
    const float us1 = load_bf16_rem(p.sw_up.s, p.sw_up.s_rem, sidx1);
    const float ub1 = load_bf16_rem(p.sw_up.b, p.sw_up.b_rem, sidx1);
    float qg0[NK];
    float qu0[NK];
    float qg1[NK];
    float qu1[NK];
    float xs[NK];
    #pragma unroll
    for (uint k = 0; k < NK; ++k) { qg0[k] = 0.0f; qu0[k] = 0.0f; qg1[k] = 0.0f; qu1[k] = 0.0f; xs[k] = 0.0f; }
    device const float* xb = x + blk * 32u;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        const float4 wg0 = mtp_unpack4_3b(mtp_q3_v12(g0w[0], g0w[1], g0w[2], i));
        const float4 wu0 = mtp_unpack4_3b(mtp_q3_v12(u0w[0], u0w[1], u0w[2], i));
        const float4 wg1 = mtp_unpack4_3b(mtp_q3_v12(g1w[0], g1w[1], g1w[2], i));
        const float4 wu1 = mtp_unpack4_3b(mtp_q3_v12(u1w[0], u1w[1], u1w[2], i));
        #pragma unroll
        for (uint k = 0; k < NK; ++k) {
            if (k < na) {
                const float4 xv = mtp_ld4(xb + am[k] * 2048u, i);
                qg0[k] += dot(wg0, xv);
                qu0[k] += dot(wu0, xv);
                qg1[k] += dot(wg1, xv);
                qu1[k] += dot(wu1, xv);
                xs[k] += (xv.x + xv.y) + (xv.z + xv.w);
            }
        }
    }
    #pragma unroll
    for (uint k = 0; k < NK; ++k) {
        if (k < na) {
            ag0[k] += gs0 * qg0[k] + gb0 * xs[k];
            au0[k] += us0 * qu0[k] + ub0 * xs[k];
            ag1[k] += gs1 * qg1[k] + gb1 * xs[k];
            au1[k] += us1 * qu1[k] + ub1 * xs[k];
        }
    }
}

template <bool GZ, bool UZ, uint MT>
inline void mtp_gate_up_q3_body(device const uint* unique_experts, device const uint* num_unique,
                                device const float* x, device float* act, constant MtpMoeParams& p,
                                device const float* union_w, uint2 tgid, uint sg, uint lane) {
    const uint u = tgid.y;
    if (u >= num_unique[0]) return;
    const uint M = p.M;
    const uint e = unique_experts[u];
    uint am[MT];
    float aw[MT];
    #pragma unroll
    for (uint i = 0; i < MT; ++i) { am[i] = 0u; aw[i] = 0.0f; }
    const uint na = mtp_collect<MT>(union_w + u * 8u, M, am, aw);
    if (na == 0u) return;
    const uint row0 = tgid.x * 8u + sg * 2u;
    const uint rglob0 = e * 512u + row0;
    const uint rglob1 = rglob0 + 1u;
    float ag0[MT];
    float au0[MT];
    float ag1[MT];
    float au1[MT];
    #pragma unroll
    for (uint i = 0; i < MT; ++i) { ag0[i] = 0.0f; au0[i] = 0.0f; ag1[i] = 0.0f; au1[i] = 0.0f; }
    for (uint ps = 0; ps < 2u; ++ps) {
        const uint blk = lane + 32u * ps;             // 32-weight block 0..63
        const uint g = (lane >> 1) + 16u * ps;        // its 64-weight group 0..31
        const uint word0 = rglob0 * 192u + blk * 3u;
        const uint word1 = rglob1 * 192u + blk * 3u;
        const uint sidx0 = rglob0 * 32u + g;
        const uint sidx1 = rglob1 * 32u + g;
        if (na == 1u) {
            mtp_gu3_blk<GZ, UZ, 1u>(p, x, am, na, word0, word1, sidx0, sidx1, blk, ag0, au0, ag1, au1);
        } else if (na == 2u) {
            mtp_gu3_blk<GZ, UZ, 2u>(p, x, am, na, word0, word1, sidx0, sidx1, blk, ag0, au0, ag1, au1);
        } else if (MT <= 4u || na <= 4u) {
            mtp_gu3_blk<GZ, UZ, 4u>(p, x, am, na, word0, word1, sidx0, sidx1, blk, ag0, au0, ag1, au1);
        } else {
            mtp_gu3_blk<GZ, UZ, MT>(p, x, am, na, word0, word1, sidx0, sidx1, blk, ag0, au0, ag1, au1);
        }
    }
    #pragma unroll
    for (uint k = 0; k < MT; ++k) {
        if (k < na) {
            const float g0 = simd_sum(ag0[k]);
            const float u0 = simd_sum(au0[k]);
            const float g1 = simd_sum(ag1[k]);
            const float u1 = simd_sum(au1[k]);
            if (lane == 0u) {
                act[(u * M + am[k]) * 512u + row0] = (g0 / (1.0f + precise::exp(-g0))) * u0;
                act[(u * M + am[k]) * 512u + row0 + 1u] = (g1 / (1.0f + precise::exp(-g1))) * u1;
            }
        }
    }
}

#define MTP_GU3_KERNEL(NAME, MT)                                                       \
kernel void NAME(                                                                      \
    device const uint* unique_experts [[buffer(0)]],                                   \
    device const uint* num_unique [[buffer(1)]],                                       \
    device const float* x [[buffer(2)]],                                               \
    device float* act [[buffer(3)]],                                                   \
    constant MtpMoeParams& p [[buffer(4)]],                                            \
    device const float* union_w [[buffer(5)]],                                         \
    uint2 tgid [[threadgroup_position_in_grid]],                                       \
    uint sg [[simdgroup_index_in_threadgroup]],                                        \
    uint lane [[thread_index_in_simdgroup]]                                            \
) {                                                                                    \
    const bool gz = (p.sw_gate.w_rem == 0u);                                           \
    const bool uz = (p.sw_up.w_rem == 0u);                                             \
    if (gz && uz) {                                                                    \
        mtp_gate_up_q3_body<true, true, MT>(unique_experts, num_unique, x, act, p, union_w, tgid, sg, lane); \
    } else if (gz) {                                                                   \
        mtp_gate_up_q3_body<true, false, MT>(unique_experts, num_unique, x, act, p, union_w, tgid, sg, lane); \
    } else if (uz) {                                                                   \
        mtp_gate_up_q3_body<false, true, MT>(unique_experts, num_unique, x, act, p, union_w, tgid, sg, lane); \
    } else {                                                                           \
        mtp_gate_up_q3_body<false, false, MT>(unique_experts, num_unique, x, act, p, union_w, tgid, sg, lane); \
    }                                                                                  \
}

MTP_GU3_KERNEL(moe_gate_up_swiglu_q3_m4, 4u)
MTP_GU3_KERNEL(moe_gate_up_swiglu_q3_m6, 6u)

// Low-VGPR 1-row/simdgroup gate+up+SwiGLU for M in 5..8 (Grid (128, u_max, 1), tg (128, 1, 1)).
// Loads Q3 gate/up weights ONCE per K-block across all active tokens in the expert's bitmask (up to 4x fewer DRAM reads).
template <bool GZ, bool UZ, uint NK>
inline void mtp_gu3_m8_pass(constant MtpMoeParams& p, device const float* x, uint rglob,
                            thread const uint* am, uint na, uint u, uint M, uint row, uint lane,
                            device float* act) {
    float ag[NK], au[NK];
    #pragma unroll
    for (uint k = 0; k < NK; ++k) { ag[k] = 0.0f; au[k] = 0.0f; }
    for (uint ps = 0; ps < 2u; ++ps) {
        const uint blk = lane + 32u * ps;
        const uint g = (lane >> 1) + 16u * ps;
        const uint word0 = rglob * 192u + blk * 3u;
        const uint sidx0 = rglob * 32u + g;
        device const float* xb = x + blk * 32u;
        uint gw[3], uw[3];
        mtp_load3<GZ>(p.sw_gate.w, p.sw_gate.w_rem, word0, gw[0], gw[1], gw[2]);
        mtp_load3<UZ>(p.sw_up.w, p.sw_up.w_rem, word0, uw[0], uw[1], uw[2]);
        const float gs = load_bf16_rem(p.sw_gate.s, p.sw_gate.s_rem, sidx0);
        const float gb = load_bf16_rem(p.sw_gate.b, p.sw_gate.b_rem, sidx0);
        const float us = load_bf16_rem(p.sw_up.s, p.sw_up.s_rem, sidx0);
        const float ub = load_bf16_rem(p.sw_up.b, p.sw_up.b_rem, sidx0);
        float qg[NK], qu[NK], xs[NK];
        #pragma unroll
        for (uint k = 0; k < NK; ++k) { qg[k] = 0.0f; qu[k] = 0.0f; xs[k] = 0.0f; }
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const float4 wg = mtp_unpack4_3b(mtp_q3_v12(gw[0], gw[1], gw[2], i));
            const float4 wu = mtp_unpack4_3b(mtp_q3_v12(uw[0], uw[1], uw[2], i));
            #pragma unroll
            for (uint k = 0; k < NK; ++k) {
                if (NK <= 2u || k < na) {
                    const float4 xv = mtp_ld4(xb + am[k] * 2048u, i);
                    qg[k] += dot(wg, xv);
                    qu[k] += dot(wu, xv);
                    xs[k] += (xv.x + xv.y) + (xv.z + xv.w);
                }
            }
        }
        #pragma unroll
        for (uint k = 0; k < NK; ++k) {
            if (NK <= 2u || k < na) {
                ag[k] += gs * qg[k] + gb * xs[k];
                au[k] += us * qu[k] + ub * xs[k];
            }
        }
    }
    #pragma unroll
    for (uint k = 0; k < NK; ++k) {
        if (NK <= 2u || k < na) {
            const float g = simd_sum(ag[k]);
            const float uu = simd_sum(au[k]);
            if (lane == 0u) act[(u * M + am[k]) * 512u + row] = (g / (1.0f + precise::exp(-g))) * uu;
        }
    }
}

template <bool GZ, bool UZ>
inline void mtp_gate_up_q3_m8_body(device const uint* unique_experts, device const uint* num_unique,
                                   device const float* x, device float* act, constant MtpMoeParams& p,
                                   device const float* union_w, uint2 tgid, uint sg, uint lane) {
    const uint u = tgid.y;
    if (u >= num_unique[0]) return;
    const uint M = p.M;
    uint mk = 0u;
    device const float* uw = union_w + u * 8u;
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
        if (m < M && uw[m] != 0.0f) mk |= (1u << m);
    }
    if (mk == 0u) return;
    uint am[8]{};
    uint na = 0u;
    for (uint km = mk; km != 0u; km &= (km - 1u)) am[na++] = ctz(km);
    const uint e = unique_experts[u];
    const uint row = tgid.x * 4u + sg;
    const uint rglob = e * 512u + row;
    if (na == 1u) mtp_gu3_m8_pass<GZ, UZ, 1u>(p, x, rglob, am, 1u, u, M, row, lane, act);
    else if (na == 2u) mtp_gu3_m8_pass<GZ, UZ, 2u>(p, x, rglob, am, 2u, u, M, row, lane, act);
    else if (na <= 4u) mtp_gu3_m8_pass<GZ, UZ, 4u>(p, x, rglob, am, na, u, M, row, lane, act);
    else mtp_gu3_m8_pass<GZ, UZ, 8u>(p, x, rglob, am, na, u, M, row, lane, act);
}

kernel void moe_gate_up_swiglu_q3_m8(
    device const uint* unique_experts [[buffer(0)]],
    device const uint* num_unique [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* act [[buffer(3)]],
    constant MtpMoeParams& p [[buffer(4)]],
    device const float* union_w [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const bool gz = (p.sw_gate.w_rem == 0u);
    const bool uz = (p.sw_up.w_rem == 0u);
    if (gz && uz) mtp_gate_up_q3_m8_body<true, true>(unique_experts, num_unique, x, act, p, union_w, tgid, sg, lane);
    else if (gz) mtp_gate_up_q3_m8_body<true, false>(unique_experts, num_unique, x, act, p, union_w, tgid, sg, lane);
    else if (uz) mtp_gate_up_q3_m8_body<false, true>(unique_experts, num_unique, x, act, p, union_w, tgid, sg, lane);
    else mtp_gate_up_q3_m8_body<false, false>(unique_experts, num_unique, x, act, p, union_w, tgid, sg, lane);
}

// ---------------------------------------------------------------------------------------------
// Fused MoE down, 3-bit (3, 64) routed + 8-bit shared, M in 1..4. Grid (256,1,1), tg (64,1,1):
// 2 simdgroups x 4 rows = 8 rows per TG (256 * 8 = 2048 rows). Within a simdgroup each 16-lane half owns 2
// adjacent rows (r0, r1); lane blk = lane & 15 covers one 32-weight block (K = 512 = 16 blocks, 8 groups of
// 64). Both rows share every act read. Expert ids / union weights / active-token masks are cached in threadgroup memory.
// ---------------------------------------------------------------------------------------------
inline void mtp_acc4(thread float& a0, thread float& a1, thread float& a2, thread float& a3, uint m, float v) {
    if (m == 0u) a0 += v;
    else if (m == 1u) a1 += v;
    else if (m == 2u) a2 += v;
    else a3 += v;
}

// Generic per-token scalar accumulate: r[m] += v for the runtime token index m (unrolled select, stays in registers).
template <uint MT>
inline void mtp_acc_n(thread float* r, uint m, float v) {
    #pragma unroll
    for (uint i = 0; i < MT; ++i) {
        if (m == i) r[i] += v;
    }
}

// One 32-weight block of two rows (word0 / word1) dotted with the NK active tokens (xb = act + u*M*512 + blk*32,
// token am[k] at xb + am[k] * 512). a0[k] / a1[k] = s * sum(q*x) + b * sum(x) for k < na.
template <uint NK>
inline void mtp_down_blk_regs(thread const uint* r0w, thread const uint* r1w, device const float* xb,
                              thread const uint* am, uint na, float s0, float b0, float s1, float b1,
                              thread float* a0, thread float* a1) {
    float q0[NK];
    float q1[NK];
    float xs[NK];
    #pragma unroll
    for (uint k = 0; k < NK; ++k) { q0[k] = 0.0f; q1[k] = 0.0f; xs[k] = 0.0f; }
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        const float4 wv0 = mtp_unpack4_3b(mtp_q3_v12(r0w[0], r0w[1], r0w[2], i));
        const float4 wv1 = mtp_unpack4_3b(mtp_q3_v12(r1w[0], r1w[1], r1w[2], i));
        #pragma unroll
        for (uint k = 0; k < NK; ++k) {
            if (k < na) {
                const float4 xv = mtp_ld4(xb + am[k] * 512u, i);
                q0[k] += dot(wv0, xv);
                q1[k] += dot(wv1, xv);
                xs[k] += (xv.x + xv.y) + (xv.z + xv.w);
            }
        }
    }
    #pragma unroll
    for (uint k = 0; k < NK; ++k) {
        if (k < na) {
            a0[k] = s0 * q0[k] + b0 * xs[k];
            a1[k] = s1 * q1[k] + b1 * xs[k];
        }
    }
}

template <uint NK, bool WZ>
inline void mtp_down_blk(constant MtpMoeParams& p, device const float* xb, thread const uint* am, uint na,
                         uint word0, uint word1, float s0, float b0, float s1, float b1,
                         thread float* a0, thread float* a1) {
    uint r0w[3];
    uint r1w[3];
    mtp_load3<WZ>(p.sw_down.w, p.sw_down.w_rem, word0, r0w[0], r0w[1], r0w[2]);
    mtp_load3<WZ>(p.sw_down.w, p.sw_down.w_rem, word1, r1w[0], r1w[1], r1w[2]);
    mtp_down_blk_regs<NK>(r0w, r1w, xb, am, na, s0, b0, s1, b1, a0, a1);
}

template <bool WZ, uint MT>
inline void mtp_down_fused_body(device const float* act, device const float* s_act,
                                device const float* s_scale, device float* out, constant MtpMoeParams& p,
                                uint tg, uint sg, uint lane, uint nu,
                                threadgroup const ushort* sh_e, threadgroup const uchar* sh_mask,
                                threadgroup float (*sh_uw)[MT]) {
    const uint M = p.M;
    const uint half_id = lane >> 4;
    const uint blk = lane & 15u;
    const uint row0 = tg * 8u + sg * 4u + half_id * 2u;  // always < 2048 (256 TGs x 8 rows)
    const uint row1 = row0 + 1u;

    float t0[MT];
    float t1[MT];
    #pragma unroll
    for (uint i = 0; i < MT; ++i) { t0[i] = 0.0f; t1[i] = 0.0f; }
    for (uint u = 0; u < nu; ++u) {
        uint am[MT];
        float aw[MT];
        float a0[MT];
        float a1[MT];
        #pragma unroll
        for (uint i = 0; i < MT; ++i) { am[i] = 0u; aw[i] = 0.0f; a0[i] = 0.0f; a1[i] = 0.0f; }
        const uint na = mtp_collect_mask<MT>(uint(sh_mask[u]), sh_uw[u], am, aw);
        if (na == 0u) continue;
        const uint e = uint(sh_e[u]);
        const uint rg0 = e * 2048u + row0;
        const uint rg1 = rg0 + 1u;
        const uint word0 = rg0 * 48u + blk * 3u;
        const uint word1 = rg1 * 48u + blk * 3u;
        const uint gidx0 = rg0 * 8u + (blk >> 1);
        const uint gidx1 = rg1 * 8u + (blk >> 1);
        const float s0 = load_bf16_rem(p.sw_down.s, p.sw_down.s_rem, gidx0);
        const float b0 = load_bf16_rem(p.sw_down.b, p.sw_down.b_rem, gidx0);
        const float s1 = load_bf16_rem(p.sw_down.s, p.sw_down.s_rem, gidx1);
        const float b1 = load_bf16_rem(p.sw_down.b, p.sw_down.b_rem, gidx1);
        device const float* xb = act + (u * M) * 512u + blk * 32u;
        if (na == 1u) {
            mtp_down_blk<1u, WZ>(p, xb, am, na, word0, word1, s0, b0, s1, b1, a0, a1);
        } else if (na == 2u) {
            mtp_down_blk<2u, WZ>(p, xb, am, na, word0, word1, s0, b0, s1, b1, a0, a1);
        } else if (MT <= 4u || na <= 4u) {
            mtp_down_blk<4u, WZ>(p, xb, am, na, word0, word1, s0, b0, s1, b1, a0, a1);
        } else {
            mtp_down_blk<MT, WZ>(p, xb, am, na, word0, word1, s0, b0, s1, b1, a0, a1);
        }
        // Per-lane accumulation into scalar per-token registers; the cross-lane reduction is hoisted.
        #pragma unroll
        for (uint k = 0; k < MT; ++k) {
            if (k < na) {
                mtp_acc_n<MT>(t0, am[k], a0[k] * aw[k]);
                mtp_acc_n<MT>(t1, am[k], a1[k] * aw[k]);
            }
        }
    }

    float sd0[MT];
    float sd1[MT];
    #pragma unroll
    for (uint i = 0; i < MT; ++i) { sd0[i] = 0.0f; sd1[i] = 0.0f; }
    mtp_sh_down_m2<MT>(p, row0, blk, s_act, M, sd0, sd1);
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        if (m < M) {
            float tot0 = t0[m] + s_scale[m] * sd0[m];
            float tot1 = t1[m] + s_scale[m] * sd1[m];
            tot0 += simd_shuffle_xor(tot0, 8u);
            tot1 += simd_shuffle_xor(tot1, 8u);
            tot0 += simd_shuffle_xor(tot0, 4u);
            tot1 += simd_shuffle_xor(tot1, 4u);
            tot0 += simd_shuffle_xor(tot0, 2u);
            tot1 += simd_shuffle_xor(tot1, 2u);
            tot0 += simd_shuffle_xor(tot0, 1u);
            tot1 += simd_shuffle_xor(tot1, 1u);
            if (blk == 0u) {
                out[m * 2048u + row0] = tot0;
                out[m * 2048u + row1] = tot1;
            }
        }
    }
}

// NU = max unique experts cached per TG (8 * MT: 32 for MT = 4, 48 for MT = 6). TG = 64 threads >= NU.
#define MTP_DOWN_FUSED_KERNEL(NAME, MT, NU)                                            \
kernel void NAME(                                                                      \
    device const uint* unique_experts [[buffer(0)]],                                   \
    device const uint* num_unique [[buffer(1)]],                                       \
    device const float* union_w [[buffer(2)]],                                         \
    device const float* act [[buffer(3)]],                                             \
    device const float* s_act [[buffer(4)]],                                           \
    device const float* s_scale [[buffer(5)]],                                         \
    device float* out [[buffer(6)]],                                                   \
    constant MtpMoeParams& p [[buffer(7)]],                                            \
    uint tg [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                          \
    uint sg [[simdgroup_index_in_threadgroup]],                                        \
    uint lane [[thread_index_in_simdgroup]]                                            \
) {                                                                                    \
    threadgroup ushort sh_e[NU];                                                       \
    threadgroup uchar sh_mask[NU];                                                     \
    threadgroup float sh_uw[NU][MT];                                                   \
    const uint nu = min(num_unique[0], uint(NU));                                      \
    if (tid < NU) {                                                                    \
        const bool ok = (tid < nu);                                                    \
        uint mk = 0u;                                                                  \
        _Pragma("unroll")                                                              \
        for (uint m = 0; m < MT; ++m) {                                                \
            const float wv = ok ? union_w[tid * 8u + m] : 0.0f;                        \
            sh_uw[tid][m] = wv;                                                        \
            if (m < p.M && wv != 0.0f) mk |= (1u << m);                                \
        }                                                                              \
        sh_e[tid] = ok ? ushort(unique_experts[tid]) : ushort(0);                      \
        sh_mask[tid] = uchar(mk);                                                      \
    }                                                                                  \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
    if (p.sw_down.w_rem == 0u) {                                                       \
        mtp_down_fused_body<true, MT>(act, s_act, s_scale, out, p, tg, sg, lane, nu, sh_e, sh_mask, sh_uw); \
    } else {                                                                           \
        mtp_down_fused_body<false, MT>(act, s_act, s_scale, out, p, tg, sg, lane, nu, sh_e, sh_mask, sh_uw); \
    }                                                                                  \
}

MTP_DOWN_FUSED_KERNEL(moe_down_fused_m4, 4u, 32u)
MTP_DOWN_FUSED_KERNEL(moe_down_fused_m6, 6u, 48u)

// Zero-VGPR-accumulator 2-row/16-lanes MoE down for M in 5..8 (Grid (256, 1, 1), tg (64, 1, 1), NU = 64).
// Keeps per-token accumulators in bank-conflict-free threadgroup memory (sh_t0/sh_t1 [64][9]) so VGPR count stays <=28
// and DRAM readers achieve full Apple9 GPU occupancy.
template <bool WZ>
inline void mtp_down_fused_m8_body(device const float* act, device const float* s_act,
                                   device const float* s_scale, device float* out, constant MtpMoeParams& p,
                                   uint tg, uint tid, uint sg, uint lane, uint nu,
                                   threadgroup const ushort* sh_e, threadgroup const uchar* sh_mask,
                                   threadgroup const float (*sh_uw)[8],
                                   threadgroup float (*sh_t0)[9], threadgroup float (*sh_t1)[9]) {
    const uint M = p.M;
    const uint half_id = lane >> 4;
    const uint blk = lane & 15u;
    const uint row0 = tg * 8u + sg * 4u + half_id * 2u;  // 256 * 8 = 2048 rows
    const uint row1 = row0 + 1u;

    for (uint m = 0; m < 8u; ++m) {
        sh_t0[tid][m] = 0.0f;
        sh_t1[tid][m] = 0.0f;
    }
    for (uint u = 0; u < nu; ++u) {
        uint mk = uint(sh_mask[u]);
        if (mk == 0u) continue;
        const uint e = uint(sh_e[u]);
        const uint rg0 = e * 2048u + row0;
        const uint rg1 = rg0 + 1u;
        const uint word0 = rg0 * 48u + blk * 3u;
        const uint word1 = rg1 * 48u + blk * 3u;
        const uint gidx0 = rg0 * 8u + (blk >> 1);
        const uint gidx1 = rg1 * 8u + (blk >> 1);
        const float s0 = load_bf16_rem(p.sw_down.s, p.sw_down.s_rem, gidx0);
        const float b0 = load_bf16_rem(p.sw_down.b, p.sw_down.b_rem, gidx0);
        const float s1 = load_bf16_rem(p.sw_down.s, p.sw_down.s_rem, gidx1);
        const float b1 = load_bf16_rem(p.sw_down.b, p.sw_down.b_rem, gidx1);
        device const float* xb = act + (u * M) * 512u + blk * 32u;
        if ((mk & (mk - 1u)) == 0u) {
            const uint m0 = ctz(mk);
            float a0 = 0.0f, a1 = 0.0f;
            mtp_down_blk<1u, WZ>(p, xb, &m0, 1u, word0, word1, s0, b0, s1, b1, &a0, &a1);
            const float uw = sh_uw[u][m0];
            sh_t0[tid][m0] += uw * a0;
            sh_t1[tid][m0] += uw * a1;
        } else {
            uint r0w[3], r1w[3];
            mtp_load3<WZ>(p.sw_down.w, p.sw_down.w_rem, word0, r0w[0], r0w[1], r0w[2]);
            mtp_load3<WZ>(p.sw_down.w, p.sw_down.w_rem, word1, r1w[0], r1w[1], r1w[2]);
            while (mk != 0u) {
                uint am[2]{};
                uint rem = 0u;
                am[rem++] = ctz(mk);
                mk &= mk - 1u;
                if (mk != 0u) {
                    am[rem++] = ctz(mk);
                    mk &= mk - 1u;
                }
                float a0[2]{}, a1[2]{};
                mtp_down_blk_regs<2u>(r0w, r1w, xb, am, rem, s0, b0, s1, b1, a0, a1);
                for (uint k = 0; k < rem; ++k) {
                    const uint m = am[k];
                    const float uw = sh_uw[u][m];
                    sh_t0[tid][m] += uw * a0[k];
                    sh_t1[tid][m] += uw * a1[k];
                }
            }
        }
    }
    {
        const uint wb0 = row0 * 128u + blk * 8u;
        const uint wb1 = wb0 + 128u;
        const uint sgi0 = row0 * 4u + (blk >> 2);
        const uint sgi1 = sgi0 + 4u;
        const float sh_s0 = load_bf16_rem(p.sh_down.s, p.sh_down.s_rem, sgi0);
        const float sh_b0 = load_bf16_rem(p.sh_down.b, p.sh_down.b_rem, sgi0);
        const float sh_s1 = load_bf16_rem(p.sh_down.s, p.sh_down.s_rem, sgi1);
        const float sh_b1 = load_bf16_rem(p.sh_down.b, p.sh_down.b_rem, sgi1);
        uint ww0[8];
        uint ww1[8];
        if (p.sh_down.w_rem == 0u) {
            mtp_load_words<8u, true, true>(p.sh_down.w, 0u, wb0, ww0);
            mtp_load_words<8u, true, true>(p.sh_down.w, 0u, wb1, ww1);
        } else {
            mtp_load_words<8u, false, false>(p.sh_down.w, p.sh_down.w_rem, wb0, ww0);
            mtp_load_words<8u, false, false>(p.sh_down.w, p.sh_down.w_rem, wb1, ww1);
        }
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const float4 wq0 = dequant_8b_4(ww0[i], sh_s0, sh_b0);
            const float4 wq1 = dequant_8b_4(ww1[i], sh_s1, sh_b1);
            for (uint m = 0; m < M; ++m) {
                const float sc_m = s_scale[m];
                const float4 xv = *reinterpret_cast<device const float4*>(s_act + m * 512u + blk * 32u + i * 4u);
                sh_t0[tid][m] += sc_m * dot(wq0, xv);
                sh_t1[tid][m] += sc_m * dot(wq1, xv);
            }
        }
    }
    for (uint m = 0; m < M; ++m) {
        float tot0 = sh_t0[tid][m];
        float tot1 = sh_t1[tid][m];
        tot0 += simd_shuffle_xor(tot0, 8u);
        tot1 += simd_shuffle_xor(tot1, 8u);
        tot0 += simd_shuffle_xor(tot0, 4u);
        tot1 += simd_shuffle_xor(tot1, 4u);
        tot0 += simd_shuffle_xor(tot0, 2u);
        tot1 += simd_shuffle_xor(tot1, 2u);
        tot0 += simd_shuffle_xor(tot0, 1u);
        tot1 += simd_shuffle_xor(tot1, 1u);
        if (blk == 0u) {
            out[m * 2048u + row0] = tot0;
            out[m * 2048u + row1] = tot1;
        }
    }
}

kernel void moe_down_fused_m8(
    device const uint* unique_experts [[buffer(0)]],
    device const uint* num_unique [[buffer(1)]],
    device const float* union_w [[buffer(2)]],
    device const float* act [[buffer(3)]],
    device const float* s_act [[buffer(4)]],
    device const float* s_scale [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant MtpMoeParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup ushort sh_e[64];
    threadgroup uchar sh_mask[64];
    threadgroup float sh_uw[64][8];
    threadgroup float sh_t0[64][9];
    threadgroup float sh_t1[64][9];
    const uint nu = min(num_unique[0], 64u);
    const bool ok = (tid < nu);
    uint mk = 0u;
    for (uint m = 0; m < 8u; ++m) {
        const float wv = ok ? union_w[tid * 8u + m] : 0.0f;
        sh_uw[tid][m] = wv;
        if (m < p.M && wv != 0.0f) mk |= (1u << m);
    }
    sh_e[tid] = ok ? ushort(unique_experts[tid]) : ushort(0);
    sh_mask[tid] = uchar(mk);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.sw_down.w_rem == 0u) {
        mtp_down_fused_m8_body<true>(act, s_act, s_scale, out, p, tg, tid, sg, lane, nu, sh_e, sh_mask, sh_uw, sh_t0, sh_t1);
    } else {
        mtp_down_fused_m8_body<false>(act, s_act, s_scale, out, p, tg, tid, sg, lane, nu, sh_e, sh_mask, sh_uw, sh_t0, sh_t1);
    }
}

// ---------------------------------------------------------------------------------------------
// Split-U <=28-VGPR 2-row/16-lanes MoE down for M in 5..8.
// Grid (256, splits + 1, 1), tg (64, 1, 1):
//   - s in 0..splits-1: routed experts u in [u0, u1) only (loads only u1-u0 entries of union_w!).
//   - s == splits: shared expert only (runs in parallel with routed slices, zero straggler tail).
// When ntg.y == 1, runs both routed + shared in 1 pass directly into `out`.
// ---------------------------------------------------------------------------------------------
template <bool WZ>
inline void mtp_down_split_m8_body(device const float* act, device const float* s_act,
                                   device const float* s_scale, device float* partial, constant MtpMoeParams& p,
                                   uint2 tgid, uint2 ntg, uint tid, uint sg, uint lane,
                                   uint u0, uint u_cnt,
                                   threadgroup const ushort* sh_e, threadgroup const uchar* sh_mask,
                                   threadgroup const float (*sh_uw)[8],
                                   threadgroup float (*sh_t0)[9], threadgroup float (*sh_t1)[9]) {
    const uint M = p.M;
    const uint s = tgid.y;
    const uint n_slices = ntg.y;
    const bool do_shared = (n_slices == 1u) || (s == n_slices - 1u);
    const bool do_routed = (n_slices == 1u) || (s < n_slices - 1u);
    const uint half_id = lane >> 4;
    const uint blk = lane & 15u;
    const uint row0 = tgid.x * 8u + sg * 4u + half_id * 2u;
    const uint row1 = row0 + 1u;

    for (uint m = 0; m < 8u; ++m) {
        sh_t0[tid][m] = 0.0f;
        sh_t1[tid][m] = 0.0f;
    }
    if (do_routed) {
        for (uint lu = 0; lu < u_cnt; ++lu) {
            uint mk = uint(sh_mask[lu]);
            if (mk == 0u) continue;
            const uint u = u0 + lu;
            const uint e = uint(sh_e[lu]);
            const uint rg0 = e * 2048u + row0;
            const uint rg1 = rg0 + 1u;
            const uint word0 = rg0 * 48u + blk * 3u;
            const uint word1 = rg1 * 48u + blk * 3u;
            const uint gidx0 = rg0 * 8u + (blk >> 1);
            const uint gidx1 = rg1 * 8u + (blk >> 1);
            const float s0 = load_bf16_rem(p.sw_down.s, p.sw_down.s_rem, gidx0);
            const float b0 = load_bf16_rem(p.sw_down.b, p.sw_down.b_rem, gidx0);
            const float s1 = load_bf16_rem(p.sw_down.s, p.sw_down.s_rem, gidx1);
            const float b1 = load_bf16_rem(p.sw_down.b, p.sw_down.b_rem, gidx1);
            device const float* xb = act + (u * M) * 512u + blk * 32u;
            if ((mk & (mk - 1u)) == 0u) {
                const uint m0 = ctz(mk);
                float a0 = 0.0f, a1 = 0.0f;
                mtp_down_blk<1u, WZ>(p, xb, &m0, 1u, word0, word1, s0, b0, s1, b1, &a0, &a1);
                const float uw = sh_uw[lu][m0];
                sh_t0[tid][m0] += uw * a0;
                sh_t1[tid][m0] += uw * a1;
            } else {
                uint r0w[3], r1w[3];
                mtp_load3<WZ>(p.sw_down.w, p.sw_down.w_rem, word0, r0w[0], r0w[1], r0w[2]);
                mtp_load3<WZ>(p.sw_down.w, p.sw_down.w_rem, word1, r1w[0], r1w[1], r1w[2]);
                while (mk != 0u) {
                    uint am[2]{};
                    uint rem = 0u;
                    am[rem++] = ctz(mk);
                    mk &= mk - 1u;
                    if (mk != 0u) {
                        am[rem++] = ctz(mk);
                        mk &= mk - 1u;
                    }
                    float a0[2]{}, a1[2]{};
                    mtp_down_blk_regs<2u>(r0w, r1w, xb, am, rem, s0, b0, s1, b1, a0, a1);
                    for (uint k = 0; k < rem; ++k) {
                        const uint m = am[k];
                        const float uw = sh_uw[lu][m];
                        sh_t0[tid][m] += uw * a0[k];
                        sh_t1[tid][m] += uw * a1[k];
                    }
                }
            }
        }
    }
    if (do_shared) {
        const uint wb0 = row0 * 128u + blk * 8u;
        const uint wb1 = wb0 + 128u;
        const uint sgi0 = row0 * 4u + (blk >> 2);
        const uint sgi1 = sgi0 + 4u;
        const float sh_s0 = load_bf16_rem(p.sh_down.s, p.sh_down.s_rem, sgi0);
        const float sh_b0 = load_bf16_rem(p.sh_down.b, p.sh_down.b_rem, sgi0);
        const float sh_s1 = load_bf16_rem(p.sh_down.s, p.sh_down.s_rem, sgi1);
        const float sh_b1 = load_bf16_rem(p.sh_down.b, p.sh_down.b_rem, sgi1);
        uint ww0[8];
        uint ww1[8];
        if (p.sh_down.w_rem == 0u) {
            mtp_load_words<8u, true, true>(p.sh_down.w, 0u, wb0, ww0);
            mtp_load_words<8u, true, true>(p.sh_down.w, 0u, wb1, ww1);
        } else {
            mtp_load_words<8u, false, false>(p.sh_down.w, p.sh_down.w_rem, wb0, ww0);
            mtp_load_words<8u, false, false>(p.sh_down.w, p.sh_down.w_rem, wb1, ww1);
        }
        for (uint m = 0; m < M; ++m) {
            const float sc_m = s_scale[m];
            device const float* sx = s_act + m * 512u + blk * 32u;
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                const float4 xv = *reinterpret_cast<device const float4*>(sx + i * 4u);
                d0 += dot(dequant_8b_4(ww0[i], sh_s0, sh_b0), xv);
                d1 += dot(dequant_8b_4(ww1[i], sh_s1, sh_b1), xv);
            }
            sh_t0[tid][m] += sc_m * d0;
            sh_t1[tid][m] += sc_m * d1;
        }
    }
    for (uint m = 0; m < M; ++m) {
        float tot0 = sh_t0[tid][m];
        float tot1 = sh_t1[tid][m];
        tot0 += simd_shuffle_xor(tot0, 8u);
        tot1 += simd_shuffle_xor(tot1, 8u);
        tot0 += simd_shuffle_xor(tot0, 4u);
        tot1 += simd_shuffle_xor(tot1, 4u);
        tot0 += simd_shuffle_xor(tot0, 2u);
        tot1 += simd_shuffle_xor(tot1, 2u);
        tot0 += simd_shuffle_xor(tot0, 1u);
        tot1 += simd_shuffle_xor(tot1, 1u);
        if (blk == 0u) {
            partial[(s * M + m) * 2048u + row0] = tot0;
            partial[(s * M + m) * 2048u + row1] = tot1;
        }
    }
}

kernel void moe_down_split_m8(
    device const uint* unique_experts [[buffer(0)]],
    device const uint* num_unique [[buffer(1)]],
    device const float* union_w [[buffer(2)]],
    device const float* act [[buffer(3)]],
    device const float* s_act [[buffer(4)]],
    device const float* s_scale [[buffer(5)]],
    device float* partial [[buffer(6)]],
    constant MtpMoeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup ushort sh_e[64];
    threadgroup uchar sh_mask[64];
    threadgroup float sh_uw[64][8];
    threadgroup float sh_t0[64][9];
    threadgroup float sh_t1[64][9];
    const uint n_slices = ntg.y;
    const uint routed_splits = (n_slices > 1u) ? (n_slices - 1u) : 1u;
    const uint s = tgid.y;
    uint u0 = 0u, u_cnt = 0u;
    if (n_slices == 1u || s < routed_splits) {
        const uint nu = min(num_unique[0], 64u);
        u0 = (nu * s) / routed_splits;
        const uint u1 = (nu * (s + 1u)) / routed_splits;
        u_cnt = u1 - u0;
        if (tid < u_cnt) {
            const uint u = u0 + tid;
            uint mk = 0u;
            for (uint m = 0; m < 8u; ++m) {
                const float wv = union_w[u * 8u + m];
                sh_uw[tid][m] = wv;
                if (m < p.M && wv != 0.0f) mk |= (1u << m);
            }
            sh_e[tid] = ushort(unique_experts[u]);
            sh_mask[tid] = uchar(mk);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p.sw_down.w_rem == 0u) {
        mtp_down_split_m8_body<true>(act, s_act, s_scale, partial, p, tgid, ntg, tid, sg, lane, u0, u_cnt, sh_e, sh_mask, sh_uw, sh_t0, sh_t1);
    } else {
        mtp_down_split_m8_body<false>(act, s_act, s_scale, partial, p, tgid, ntg, tid, sg, lane, u0, u_cnt, sh_e, sh_mask, sh_uw, sh_t0, sh_t1);
    }
}

struct MoeDownRedParams {
    uint M;
    uint splits;
    uint p0;
    uint p1;
};

kernel void moe_down_reduce_m8(
    device const float* partial [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant MoeDownRedParams& rp [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tgid.x * 128u + tid;
    const uint m = tgid.y;
    if (row >= 2048u || m >= rp.M) return;
    float acc = 0.0f;
    for (uint s = 0; s < rp.splits; ++s) {
        acc += partial[(s * rp.M + m) * 2048u + row];
    }
    out[m * 2048u + row] = acc;
}

// ---------------------------------------------------------------------------------------------
// MoE gate+up+SwiGLU, 4-bit (4, 64), M in 1..4. Grid (64, u_max, 1), tg (128, 1, 1).
// K = 2048, gs = 64: one 64-element group per lane.
// ---------------------------------------------------------------------------------------------
kernel void moe_gate_up_swiglu_q4_m14(
    device const uint* unique_experts [[buffer(0)]],
    device const uint* num_unique [[buffer(1)]],
    device const float* x [[buffer(2)]],
    device float* act [[buffer(3)]],
    constant MtpMoeParams& p [[buffer(4)]],
    device const float* union_w [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint u = tgid.y;
    if (u >= num_unique[0]) return;
    const uint M = p.M;
    const uint e = unique_experts[u];
    uint am[4] = {0u, 0u, 0u, 0u};
    float aw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint na = mtp_collect(union_w + u * 8u, M, am, aw);
    if (na == 0u) return;
    for (uint j = 0; j < 2u; ++j) {
        const uint row = tgid.x * 8u + sg * 2u + j;
        const uint rglob = e * 512u + row;
        const uint word0 = rglob * 256u + lane * 8u;
        const uint gidx = rglob * 32u + lane;
        device const float* xb = x + lane * 64u;
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float gs = load_bf16_rem(p.sw_gate.s, p.sw_gate.s_rem, gidx);
        const float gb = load_bf16_rem(p.sw_gate.b, p.sw_gate.b_rem, gidx);
        const float us = load_bf16_rem(p.sw_up.s, p.sw_up.s_rem, gidx);
        const float ub = load_bf16_rem(p.sw_up.b, p.sw_up.b_rem, gidx);
        if (na == 1u) {
            mtp_dot_q4_act<1u>(p.sw_gate.w, p.sw_gate.w_rem, word0, gs, gb, xb, 2048u, am, 1u, ag);
            mtp_dot_q4_act<1u>(p.sw_up.w, p.sw_up.w_rem, word0, us, ub, xb, 2048u, am, 1u, au);
            const float g = simd_sum(ag[0]);
            const float uu = simd_sum(au[0]);
            if (lane == 0u) act[(u * M + am[0]) * 512u + row] = (g / (1.0f + precise::exp(-g))) * uu;
        } else {
            mtp_dot_q4_act<4u>(p.sw_gate.w, p.sw_gate.w_rem, word0, gs, gb, xb, 2048u, am, na, ag);
            mtp_dot_q4_act<4u>(p.sw_up.w, p.sw_up.w_rem, word0, us, ub, xb, 2048u, am, na, au);
            #pragma unroll
            for (uint k = 0; k < 4u; ++k) {
                if (k < na) {
                    const float g = simd_sum(ag[k]);
                    const float uu = simd_sum(au[k]);
                    if (lane == 0u) act[(u * M + am[k]) * 512u + row] = (g / (1.0f + precise::exp(-g))) * uu;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Fused MoE down, 4-bit (4, 64) routed + 8-bit shared, M in 1..4. Grid (512,1,1), tg (64,1,1).
// K = 512, gs = 64: 16 blocks of 32 columns per row.
// ---------------------------------------------------------------------------------------------
kernel void moe_down_fused_q4_m14(
    device const uint* unique_experts [[buffer(0)]],
    device const uint* num_unique [[buffer(1)]],
    device const float* union_w [[buffer(2)]],
    device const float* act [[buffer(3)]],
    device const float* s_act [[buffer(4)]],
    device const float* s_scale [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant MtpMoeParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint M = p.M;
    const uint nu = min(num_unique[0], 32u);
    threadgroup uint sh_e[32];
    threadgroup float sh_uw[32][4];
    if (tid < 32u) {
        uint ev = 0u;
        float4 uwv = float4(0.0f);
        if (tid < nu) {
            ev = unique_experts[tid];
            uwv = float4(union_w[tid * 8u], union_w[tid * 8u + 1u], union_w[tid * 8u + 2u], union_w[tid * 8u + 3u]);
        }
        sh_e[tid] = ev;
        sh_uw[tid][0] = uwv.x;
        sh_uw[tid][1] = uwv.y;
        sh_uw[tid][2] = uwv.z;
        sh_uw[tid][3] = uwv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_id = lane >> 4;
    const uint blk = lane & 15u;
    const uint row = tg * 4u + sg * 2u + half_id;

    float r_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint u = 0; u < nu; ++u) {
        uint am[4] = {0u, 0u, 0u, 0u};
        float aw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint na = mtp_collect(sh_uw[u], M, am, aw);
        if (na == 0u) continue;
        const uint e = sh_e[u];
        const uint rglob = e * 2048u + row;
        const uint word0 = rglob * 64u + blk * 4u;
        const uint gidx = rglob * 8u + (blk >> 1);
        const float s = load_bf16_rem(p.sw_down.s, p.sw_down.s_rem, gidx);
        const float b = load_bf16_rem(p.sw_down.b, p.sw_down.b_rem, gidx);
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        device const float* xb = act + (u * M) * 512u + blk * 32u;
        if (na == 1u) {
            mtp_dot_q4_half_act<1u>(p.sw_down.w, p.sw_down.w_rem, word0, s, b, xb, 512u, am, 1u, a);
        } else {
            mtp_dot_q4_half_act<4u>(p.sw_down.w, p.sw_down.w_rem, word0, s, b, xb, 512u, am, na, a);
        }
        #pragma unroll
        for (uint k = 0; k < 4u; ++k) {
            if (k < na) {
                #pragma unroll
                for (uint m = 0; m < 4u; ++m) {
                    if (am[k] == m) r_acc[m] += a[k] * aw[k];
                }
            }
        }
    }

    float sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mtp_sh_down_m(p, row, blk, s_act, M, sd);
    #pragma unroll
    for (uint m = 0; m < 4u; ++m) {
        if (m < M) {
            float tot = r_acc[m] + s_scale[m] * sd[m];
            tot += simd_shuffle_xor(tot, 8u);
            tot += simd_shuffle_xor(tot, 4u);
            tot += simd_shuffle_xor(tot, 2u);
            tot += simd_shuffle_xor(tot, 1u);
            if (blk == 0u) out[m * 2048u + row] = tot;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Fused HC up-projection + sigmoid gate + stream mix, M in 1..4.
// Grid (group / 4, 1, 1), tg (128, 1, 1); one simdgroup per output element j, up_w row read once.
// ---------------------------------------------------------------------------------------------
template <uint BITS>
constexpr uint hcm4_blk_elems() {
    return (BITS == 3u || BITS == 5u) ? 32u : (BITS == 6u ? 16u : (BITS == 4u ? 8u : 4u));
}

template <uint BITS>
inline void hcm4_dequant_block(device const uint* w, uint w_rem, uint wi, float s, float b, thread float* out) {
    if (BITS == 3u) {
        const uint w0 = load_u32_rem(w, w_rem, wi);
        const uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        const uint w2 = load_u32_rem(w, w_rem, wi + 2u);
        dequant_3b_32(w0, w1, w2, s, b, out);
    } else if (BITS == 4u) {
        dequant_4b_8(load_u32_rem(w, w_rem, wi), s, b, out);
    } else if (BITS == 5u) {
        const uint w0 = load_u32_rem(w, w_rem, wi);
        const uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        const uint w2 = load_u32_rem(w, w_rem, wi + 2u);
        const uint w3 = load_u32_rem(w, w_rem, wi + 3u);
        const uint w4 = load_u32_rem(w, w_rem, wi + 4u);
        dequant_5b_32(w0, w1, w2, w3, w4, s, b, out);
    } else if (BITS == 6u) {
        const uint w0 = load_u32_rem(w, w_rem, wi);
        const uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        const uint w2 = load_u32_rem(w, w_rem, wi + 2u);
        dequant_6b_16(w0, w1, w2, s, b, out);
    } else {
        const float4 v = dequant_8b_4(load_u32_rem(w, w_rem, wi), s, b);
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    }
}

// Per-lane partial dots (before simd_sum) for m < M; weights dequantized once per block.
template <uint BITS, uint MT>
inline void hcm4_row_q(threadgroup const float (*x)[256], device const uint* w, device const uint* scales,
                       device const uint* biases, constant HcUpMixM4Params& p, uint row, uint lane,
                       thread float* acc) {
    constexpr uint E = hcm4_blk_elems<BITS>();
    constexpr uint WPB = (E * BITS) >> 5;
    const uint nblk = p.K / E;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;
    for (uint blk = lane; blk < nblk; blk += 32u) {
        const uint k0 = blk * E;
        const uint g = row_s + (k0 >> p.gs_shift);
        const float s = load_bf16_rem(scales, p.s_rem, g);
        const float b = load_bf16_rem(biases, p.b_rem, g);
        float vals[E];
        hcm4_dequant_block<BITS>(w, p.w_rem, row_w + blk * WPB, s, b, vals);
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < p.M) {
                float a = 0.0f;
                for (uint i = 0; i < E / 4u; ++i) {
                    a += dot(float4(vals[4u * i], vals[4u * i + 1u], vals[4u * i + 2u], vals[4u * i + 3u]),
                             float4(x[m][k0 + 4u * i], x[m][k0 + 4u * i + 1u],
                                    x[m][k0 + 4u * i + 2u], x[m][k0 + 4u * i + 3u]));
                }
                acc[m] += a;
            }
        }
    }
}

template <uint MT>
inline void hcm4_row_bf16(threadgroup const float (*x)[256], device const uint* w,
                          constant HcUpMixM4Params& p, uint row, uint lane, thread float* acc) {
    const uint row_w = row * p.w_stride_u32;
    for (uint c = lane * 4u; c < p.K; c += 128u) {
        const float4 wv = float4(load_bf16_rem(w, p.w_rem, row_w + c),
                                 load_bf16_rem(w, p.w_rem, row_w + c + 1u),
                                 load_bf16_rem(w, p.w_rem, row_w + c + 2u),
                                 load_bf16_rem(w, p.w_rem, row_w + c + 3u));
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < p.M) {
                acc[m] += dot(wv, float4(x[m][c], x[m][c + 1u], x[m][c + 2u], x[m][c + 3u]));
            }
        }
    }
}

// Full-row dots for m < M (simd_sum included; all 32 lanes must call uniformly).
template <uint MT>
inline void hc_dot_row_mt(threadgroup const float (*x)[256], device const uint* w, device const uint* scales,
                          device const uint* biases, constant HcUpMixM4Params& p, uint row, uint lane,
                          thread float* out) {
    float acc[MT]{};
    switch (p.bits) {
        case 0u: hcm4_row_bf16<MT>(x, w, p, row, lane, acc); break;
        case 3u: hcm4_row_q<3u, MT>(x, w, scales, biases, p, row, lane, acc); break;
        case 4u: hcm4_row_q<4u, MT>(x, w, scales, biases, p, row, lane, acc); break;
        case 5u: hcm4_row_q<5u, MT>(x, w, scales, biases, p, row, lane, acc); break;
        case 6u: hcm4_row_q<6u, MT>(x, w, scales, biases, p, row, lane, acc); break;
        default: hcm4_row_q<8u, MT>(x, w, scales, biases, p, row, lane, acc); break;
    }
    #pragma unroll
    for (uint m = 0; m < MT; ++m) out[m] = simd_sum(acc[m]);
}

template <uint MT>
inline void hc_up_mix_generic_body(device const float* mix_down, device const float* raw_inj,
                                   device const float* normed, device const uint* up_w, device const uint* up_s,
                                   device const uint* up_b, device float* mixed_out, device float* inject_w_out,
                                   constant HcUpMixM4Params& p, threadgroup float (*sh_act)[256],
                                   uint tg, uint tid, uint sg, uint lane) {
    for (uint m = 0; m < p.M; ++m) {
        for (uint k = tid; k < p.K; k += 128u) {
            const float z = mix_down[m * p.K + k] * 0.25f;
            sh_act[m][k] = z / (1.0f + precise::exp(-z));
        }
    }
    if (tg == 0u && p.has_combine != 0u && tid < 4u) {
        for (uint m = 0; m < p.M; ++m) {
            inject_w_out[m * 4u + tid] = 2.0f * (1.0f / (1.0f + precise::exp(-raw_inj[m * 4u + tid] * 0.25f)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint j = tg * 4u + sg;
    if (j >= p.group) return;  // uniform per simdgroup; after barrier
    float sum[MT]{};
    for (uint s = 0; s < 4u; ++s) {
        float u[MT];
        hc_dot_row_mt<MT>(sh_act, up_w, up_s, up_b, p, s * p.group + j, lane, u);
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < p.M) {
                const float gate = 1.0f / (1.0f + precise::exp(-u[m]));
                sum[m] += gate * normed[(m * 4u + s) * p.group + j];
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < p.M) mixed_out[m * p.group + j] = 0.25f * sum[m];
        }
    }
}

kernel void hc_up_mix_m4(
    device const float* mix_down [[buffer(0)]],   // [M, K]
    device const float* raw_inj [[buffer(1)]],    // [M, 4]
    device const float* normed [[buffer(2)]],     // [M, 4, group]
    device const uint* up_w [[buffer(3)]],
    device const uint* up_s [[buffer(4)]],
    device const uint* up_b [[buffer(5)]],
    device float* mixed_out [[buffer(6)]],        // [M, group]
    device float* inject_w_out [[buffer(7)]],     // [M, 4]
    constant HcUpMixM4Params& p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_act[4][256];
    hc_up_mix_generic_body<4u>(mix_down, raw_inj, normed, up_w, up_s, up_b, mixed_out, inject_w_out, p, sh_act, tg,
                               tid, sg, lane);
}

kernel void hc_up_mix_m8(
    device const float* mix_down [[buffer(0)]],   // [M, K]
    device const float* raw_inj [[buffer(1)]],    // [M, 4]
    device const float* normed [[buffer(2)]],     // [M, 4, group]
    device const uint* up_w [[buffer(3)]],
    device const uint* up_s [[buffer(4)]],
    device const uint* up_b [[buffer(5)]],
    device float* mixed_out [[buffer(6)]],        // [M, group]
    device float* inject_w_out [[buffer(7)]],     // [M, 4]
    constant HcUpMixM4Params& p [[buffer(8)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sh_act[8][256];
    hc_up_mix_generic_body<8u>(mix_down, raw_inj, normed, up_w, up_s, up_b, mixed_out, inject_w_out, p, sh_act, tg,
                               tid, sg, lane);
}

// ---------------------------------------------------------------------------------------------
// Specialized HC up-mix kernels (bits 4/5/6/8): per-block weight unpack ONCE, no vals[] arrays.
// Grid (group / 4, 1, 1), tg (128, 1, 1): 4 channels per TG; sh_act filled once per TG.
// bits 0 / 3 fall back to hc_up_mix_m4 (group / 4 grid).
// ---------------------------------------------------------------------------------------------
template <uint BITS, uint MT, bool FULL>
inline void hcm4_dot_row_q(threadgroup const float (*x)[256], device const uint* w, device const uint* scales,
                           device const uint* biases, constant HcUpMixM4Params& p, uint row, uint lane,
                           thread float* out) {
    constexpr uint E = hcm4_blk_elems<BITS>();
    constexpr uint WPB = (E * BITS) >> 5;
    const uint nblk = p.K / E;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;
    const uint M = FULL ? MT : p.M;
    float acc[MT];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (uint blk = lane; blk < nblk; blk += 32u) {
        const uint k0 = blk * E;
        const uint g = row_s + (k0 >> p.gs_shift);
        const float s = load_bf16_rem(scales, p.s_rem, g);
        const float b = load_bf16_rem(biases, p.b_rem, g);
        mtp_block_acc<BITS, MT>(&x[0][k0], 256u, w, p.w_rem, row_w + blk * WPB, s, b, M, acc);
    }
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        if (m < M) out[m] = simd_sum(acc[m]);
    }
}

// Fill sh_act = silu(mix_down * 0.25) (or a raw copy when p._p0 != 0: mix_down already holds the activation),
// write inject weights (tg 0), barrier.
inline void hc_up_prologue(device const float* mix_down, device const float* raw_inj, device float* inject_w_out,
                           constant HcUpMixM4Params& p, threadgroup float (*sh_act)[256], uint tg, uint tid) {
    if (p._p0 != 0u) {
        for (uint m = 0; m < p.M; ++m) {
            for (uint k = tid; k < p.K; k += 128u) sh_act[m][k] = mix_down[m * p.K + k];
        }
    } else {
        for (uint m = 0; m < p.M; ++m) {
            for (uint k = tid; k < p.K; k += 128u) {
                const float z = mix_down[m * p.K + k] * 0.25f;
                sh_act[m][k] = z / (1.0f + exp(-z));
            }
        }
    }
    if (tg == 0u && p.has_combine != 0u && tid < 4u) {
        for (uint m = 0; m < p.M; ++m) {
            inject_w_out[m * 4u + tid] = 2.0f * (1.0f / (1.0f + precise::exp(-raw_inj[m * 4u + tid] * 0.25f)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Generic 4-stream body (bits 4 / 8): 100% active lanes; FULL (M == MT) specialization has no m < M branches.
template <uint BITS, uint MT, bool FULL>
inline void hc_up_body_gen_impl(device const float* normed, device const uint* up_w, device const uint* up_s,
                                device const uint* up_b, device float* mixed_out, constant HcUpMixM4Params& p,
                                threadgroup float (*sh_act)[256], uint j, uint lane) {
    if (j >= p.group) return;  // uniform per simdgroup; after barrier
    float sum[MT];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) sum[m] = 0.0f;
    for (uint s = 0; s < 4u; ++s) {
        float u[MT];
        #pragma unroll
        for (uint m = 0; m < MT; ++m) u[m] = 0.0f;
        hcm4_dot_row_q<BITS, MT, FULL>(sh_act, up_w, up_s, up_b, p, s * p.group + j, lane, u);
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (FULL || m < p.M) {
                const float gate = 1.0f / (1.0f + exp(-u[m]));
                sum[m] += gate * normed[(m * 4u + s) * p.group + j];
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (FULL || m < p.M) mixed_out[m * p.group + j] = 0.25f * sum[m];
        }
    }
}

template <uint BITS, uint MT>
inline void hc_up_body_gen(device const float* normed, device const uint* up_w, device const uint* up_s,
                           device const uint* up_b, device float* mixed_out, constant HcUpMixM4Params& p,
                           threadgroup float (*sh_act)[256], uint j, uint lane) {
    if (p.M == MT) {
        hc_up_body_gen_impl<BITS, MT, true>(normed, up_w, up_s, up_b, mixed_out, p, sh_act, j, lane);
    } else {
        hc_up_body_gen_impl<BITS, MT, false>(normed, up_w, up_s, up_b, mixed_out, p, sh_act, j, lane);
    }
}

template <uint MT>
inline void hc_up_body_q4(device const float* normed, device const uint* up_w, device const uint* up_s,
                          device const uint* up_b, device float* mixed_out, constant HcUpMixM4Params& p,
                          threadgroup float (*sh_act)[256], uint j, uint lane) {
    hc_up_body_gen<4u, MT>(normed, up_w, up_s, up_b, mixed_out, p, sh_act, j, lane);
}

template <uint MT>
inline void hc_up_body_q8(device const float* normed, device const uint* up_w, device const uint* up_s,
                          device const uint* up_b, device float* mixed_out, constant HcUpMixM4Params& p,
                          threadgroup float (*sh_act)[256], uint j, uint lane) {
    hc_up_body_gen<8u, MT>(normed, up_w, up_s, up_b, mixed_out, p, sh_act, j, lane);
}

// 5-bit lane-packed body (K = 256, gs = 64): 4 streams x 8 blocks = 32 lanes, zero idle lanes.
template <uint MT>
inline void hc_up_body_q5(device const float* normed, device const uint* up_w, device const uint* up_s,
                          device const uint* up_b, device float* mixed_out, constant HcUpMixM4Params& p,
                          threadgroup float (*sh_act)[256], uint j, uint lane) {
    if (j >= p.group) return;  // uniform per simdgroup; after barrier
    const uint s = lane >> 3;
    const uint blk = lane & 7u;
    const uint row = s * p.group + j;
    const uint wi = row * p.w_stride_u32 + blk * 5u;
    const uint g = row * p.s_stride_u16 + ((blk * 32u) >> p.gs_shift);
    const float sc = load_bf16_rem(up_s, p.s_rem, g);
    const float bi = load_bf16_rem(up_b, p.b_rem, g);
    float u_part[MT];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) u_part[m] = 0.0f;
    mtp_block_acc<5u, MT>(&sh_act[0][blk * 32u], 256u, up_w, p.w_rem, wi, sc, bi, p.M, u_part);
    const bool is_head = ((lane & 7u) == 0u);
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        if (m < p.M) {
            u_part[m] += simd_shuffle_xor(u_part[m], 4u);
            u_part[m] += simd_shuffle_xor(u_part[m], 2u);
            u_part[m] += simd_shuffle_xor(u_part[m], 1u);
            float term = is_head ? (1.0f / (1.0f + exp(-u_part[m]))) * normed[(m * 4u + s) * p.group + j]
                                 : 0.0f;
            term += simd_shuffle_xor(term, 16u);
            term += simd_shuffle_xor(term, 8u);
            if (lane == 0u) mixed_out[m * p.group + j] = 0.25f * term;
        }
    }
}

// 6-bit lane-packed body (K = 256, gs = 64): 2 streams x 16 blocks = 32 lanes per pass, 2 passes.
template <uint MT>
inline void hc_up_body_q6(device const float* normed, device const uint* up_w, device const uint* up_s,
                          device const uint* up_b, device float* mixed_out, constant HcUpMixM4Params& p,
                          threadgroup float (*sh_act)[256], uint j, uint lane) {
    if (j >= p.group) return;  // uniform per simdgroup; after barrier
    const uint blk = lane & 15u;
    const bool is_head = ((lane & 15u) == 0u);
    float sum[MT];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) sum[m] = 0.0f;
    for (uint pair = 0u; pair < 2u; ++pair) {
        const uint s = pair * 2u + (lane >> 4);
        const uint row = s * p.group + j;
        const uint wi = row * p.w_stride_u32 + blk * 3u;
        const uint g = row * p.s_stride_u16 + ((blk * 16u) >> p.gs_shift);
        const float sc = load_bf16_rem(up_s, p.s_rem, g);
        const float bi = load_bf16_rem(up_b, p.b_rem, g);
        float u_part[MT];
        #pragma unroll
        for (uint m = 0; m < MT; ++m) u_part[m] = 0.0f;
        mtp_block_acc<6u, MT>(&sh_act[0][blk * 16u], 256u, up_w, p.w_rem, wi, sc, bi, p.M, u_part);
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < p.M) {
                u_part[m] += simd_shuffle_xor(u_part[m], 8u);
                u_part[m] += simd_shuffle_xor(u_part[m], 4u);
                u_part[m] += simd_shuffle_xor(u_part[m], 2u);
                u_part[m] += simd_shuffle_xor(u_part[m], 1u);
                float term = is_head ? (1.0f / (1.0f + exp(-u_part[m]))) * normed[(m * 4u + s) * p.group + j]
                                     : 0.0f;
                term += simd_shuffle_xor(term, 16u);
                if (lane == 0u) sum[m] += term;
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < p.M) mixed_out[m * p.group + j] = 0.25f * sum[m];
        }
    }
}

#define MTP_HC_KERNEL(NAME, BODY, MT)                                                  \
kernel void NAME(                                                                      \
    device const float* mix_down [[buffer(0)]],                                        \
    device const float* raw_inj [[buffer(1)]],                                         \
    device const float* normed [[buffer(2)]],                                          \
    device const uint* up_w [[buffer(3)]],                                             \
    device const uint* up_s [[buffer(4)]],                                             \
    device const uint* up_b [[buffer(5)]],                                             \
    device float* mixed_out [[buffer(6)]],                                             \
    device float* inject_w_out [[buffer(7)]],                                          \
    constant HcUpMixM4Params& p [[buffer(8)]],                                         \
    uint tg [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                          \
    uint sg [[simdgroup_index_in_threadgroup]],                                        \
    uint lane [[thread_index_in_simdgroup]]                                            \
) {                                                                                    \
    threadgroup float sh_act[MT][256];                                                 \
    hc_up_prologue(mix_down, raw_inj, inject_w_out, p, sh_act, tg, tid);               \
    BODY<MT>(normed, up_w, up_s, up_b, mixed_out, p, sh_act, tg * 4u + sg, lane);      \
}

MTP_HC_KERNEL(hc_up_mix_q4_m4, hc_up_body_q4, 4u)
MTP_HC_KERNEL(hc_up_mix_q5_m4, hc_up_body_q5, 4u)
MTP_HC_KERNEL(hc_up_mix_q6_m4, hc_up_body_q6, 4u)
MTP_HC_KERNEL(hc_up_mix_q8_m4, hc_up_body_q8, 4u)
MTP_HC_KERNEL(hc_up_mix_q4_m6, hc_up_body_q4, 6u)
MTP_HC_KERNEL(hc_up_mix_q5_m6, hc_up_body_q5, 6u)
MTP_HC_KERNEL(hc_up_mix_q6_m6, hc_up_body_q6, 6u)
MTP_HC_KERNEL(hc_up_mix_q8_m6, hc_up_body_q8, 6u)
MTP_HC_KERNEL(hc_up_mix_q4_m8, hc_up_body_q4, 8u)
MTP_HC_KERNEL(hc_up_mix_q5_m8, hc_up_body_q5, 8u)
MTP_HC_KERNEL(hc_up_mix_q6_m8, hc_up_body_q6, 8u)
MTP_HC_KERNEL(hc_up_mix_q8_m8, hc_up_body_q8, 8u)

// ---------------------------------------------------------------------------------------------
// Quantized GEMV, M <= 4. y[m * N + n].
//   qmm_gemv_q4_m1 / q8_m1: Grid ((N + 3) / 4, 1, 1), tg (128, 1, 1): one row per simdgroup n = tg * 4 + sg.
//   qmm_gemv_q{4,5,6,8}_m4 / q6_m1: Grid ((N + 7) / 8, 1, 1), tg (128, 1, 1): 2 rows per simdgroup
//   n0 = (tg * 4 + sg) * 2 sharing x loads (gs = 64 group-strided; other layouts fall back to 1-row path).
// ---------------------------------------------------------------------------------------------
struct MtpQmmParams {
    uint M, K, N, bits, gs_shift, w_rem, s_rem, b_rem, w_stride_u32, s_stride_u16, expert_offset_rows, _pad;
};  // 48 B, identical to QmmParams

template <uint BITS, uint MT>
inline void mtp_gemv_body(device const float* x, device const uint* w, device const uint* scales,
                          device const uint* biases, device float* y, constant MtpQmmParams& p,
                          uint n, uint lane) {
    if (n >= p.N) return;  // uniform per simdgroup
    const uint row = p.expert_offset_rows + n;
    constexpr uint E = hcm4_blk_elems<BITS>();
    constexpr uint WPB = (E * BITS) >> 5;
    const uint nblk = p.K / E;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;
    const uint M = (MT == 1u) ? 1u : p.M;
    float acc[MT];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (uint blk = lane; blk < nblk; blk += 32u) {
        const uint k0 = blk * E;
        const uint g = row_s + (k0 >> p.gs_shift);
        const float s = load_bf16_rem(scales, p.s_rem, g);
        const float b = load_bf16_rem(biases, p.b_rem, g);
        mtp_block_acc<BITS, MT>(x + k0, p.K, w, p.w_rem, row_w + blk * WPB, s, b, M, acc);
    }
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        if (m < M) {
            const float v = simd_sum(acc[m]);
            if (lane == 0u) y[m * p.N + n] = v;
        }
    }
}

// Load one 64-element group (2 * BITS words). 5-bit, w_rem == 0: uniform-per-row 8-byte alignment (al8, hoisted
// by the caller) selects 5 x uint2 loads (group stride 40 B keeps every lane 8-byte aligned); no lane divergence.
template <uint BITS, bool WZ>
inline void mtp_load_group(device const uint* w, uint w_rem, uint base, bool al8, thread uint* out) {
    if (BITS == 5u && WZ) {
        device const uint* wp = w + base;
        if (al8) {
            device const uint2* wp2 = reinterpret_cast<device const uint2*>(wp);
            #pragma unroll
            for (uint i = 0; i < 5u; ++i) {
                const uint2 v = wp2[i];
                out[2u * i] = v.x;
                out[2u * i + 1u] = v.y;
            }
        } else {
            #pragma unroll
            for (uint i = 0; i < 10u; ++i) out[i] = wp[i];
        }
    } else {
        mtp_load_words<2u * BITS, WZ, true>(w, w_rem, base, out);
    }
}

// 2-row shared-x, 64-element-group-strided GEMV body. scales/biases loaded once per group, x loaded once
// per 4-column vector and shared by both rows. IS_M4 removes every m < M branch.
template <uint BITS, uint MT, bool IS_M4, bool WZ>
inline void mtp_gemv2_body_impl(device const float* x, device const uint* w, device const uint* scales,
                                device const uint* biases, device float* y, constant MtpQmmParams& p,
                                uint tg, uint sg, uint lane) {
    const uint n0 = (tg * 4u + sg) * 2u;
    if (n0 >= p.N) return;  // uniform per simdgroup
    if (p.gs_shift != 6u || (p.K & 63u) != 0u) {
        mtp_gemv_body<BITS, MT>(x, w, scales, biases, y, p, n0, lane);
        mtp_gemv_body<BITS, MT>(x, w, scales, biases, y, p, n0 + 1u, lane);
        return;
    }
    const uint n1 = n0 + 1u;
    const bool has1 = (n1 < p.N);
    const uint row0 = p.expert_offset_rows + n0;
    const uint row1 = p.expert_offset_rows + n1;
    constexpr uint WPG = 2u * BITS;  // words per 64-element group
    const uint M = (MT == 1u) ? 1u : (IS_M4 ? MT : p.M);
    float acc0[MT];
    float acc1[MT];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    const uint ngrp = p.K >> 6;
    const bool al0 = (reinterpret_cast<ulong>(w + row0 * p.w_stride_u32) & 7ul) == 0ul;  // uniform per row
    const bool al1 = (reinterpret_cast<ulong>(w + row1 * p.w_stride_u32) & 7ul) == 0ul;
    for (uint grp = lane; grp < ngrp; grp += 32u) {
        const uint sidx0 = row0 * p.s_stride_u16 + grp;
        const float s0 = load_bf16_rem(scales, p.s_rem, sidx0);
        const float b0 = load_bf16_rem(biases, p.b_rem, sidx0);
        float s1 = 0.0f;
        float b1 = 0.0f;
        uint ww0[WPG];
        uint ww1[WPG];
        mtp_load_group<BITS, WZ>(w, p.w_rem, row0 * p.w_stride_u32 + grp * WPG, al0, ww0);
        if (has1) {
            const uint sidx1 = row1 * p.s_stride_u16 + grp;
            s1 = load_bf16_rem(scales, p.s_rem, sidx1);
            b1 = load_bf16_rem(biases, p.b_rem, sidx1);
            mtp_load_group<BITS, WZ>(w, p.w_rem, row1 * p.w_stride_u32 + grp * WPG, al1, ww1);
        } else {
            #pragma unroll
            for (uint i = 0; i < WPG; ++i) ww1[i] = 0u;
        }
        float qs0[MT];
        float qs1[MT];
        float xs[MT];
        #pragma unroll
        for (uint m = 0; m < MT; ++m) { qs0[m] = 0.0f; qs1[m] = 0.0f; xs[m] = 0.0f; }
        device const float* xg = x + grp * 64u;
        #pragma unroll
        for (uint c = 0; c < 16u; ++c) {
            const float4 q0 = mtp_gq_chunk<BITS>(ww0, c);
            const float4 q1 = mtp_gq_chunk<BITS>(ww1, c);
            #pragma unroll
            for (uint m = 0; m < MT; ++m) {
                if (m < M) {
                    const float4 xv = mtp_ld4(xg + m * p.K, c);
                    qs0[m] += dot(q0, xv);
                    qs1[m] += dot(q1, xv);
                    xs[m] += (xv.x + xv.y) + (xv.z + xv.w);
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < M) {
                acc0[m] += s0 * qs0[m] + b0 * xs[m];
                acc1[m] += s1 * qs1[m] + b1 * xs[m];
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        if (m < M) {
            const float v0 = simd_sum(acc0[m]);
            if (lane == 0u) y[m * p.N + n0] = v0;
            if (has1) {
                const float v1 = simd_sum(acc1[m]);
                if (lane == 0u) y[m * p.N + n1] = v1;
            }
        }
    }
}

// w_rem == 0 is hoisted out of the group loop by instantiating a specialization.
template <uint BITS, uint MT, bool IS_M4>
inline void mtp_gemv2_body(device const float* x, device const uint* w, device const uint* scales,
                           device const uint* biases, device float* y, constant MtpQmmParams& p,
                           uint tg, uint sg, uint lane) {
    if (p.w_rem == 0u) {
        mtp_gemv2_body_impl<BITS, MT, IS_M4, true>(x, w, scales, biases, y, p, tg, sg, lane);
    } else {
        mtp_gemv2_body_impl<BITS, MT, IS_M4, false>(x, w, scales, biases, y, p, tg, sg, lane);
    }
}

#define MTP_GEMV_KERNEL(NAME, BITS, MT)                                                \
kernel void NAME(                                                                      \
    device const float* x [[buffer(0)]],                                               \
    device const uint* w [[buffer(1)]],                                                \
    device const uint* scales [[buffer(2)]],                                           \
    device const uint* biases [[buffer(3)]],                                           \
    device float* y [[buffer(4)]],                                                     \
    constant MtpQmmParams& p [[buffer(5)]],                                            \
    uint tg [[threadgroup_position_in_grid]],                                          \
    uint sg [[simdgroup_index_in_threadgroup]],                                        \
    uint lane [[thread_index_in_simdgroup]]                                            \
) {                                                                                    \
    mtp_gemv_body<BITS, MT>(x, w, scales, biases, y, p, tg * 4u + sg, lane);           \
}

#define MTP_GEMV2_KERNEL(NAME, BITS, MT)                                               \
kernel void NAME(                                                                      \
    device const float* x [[buffer(0)]],                                               \
    device const uint* w [[buffer(1)]],                                                \
    device const uint* scales [[buffer(2)]],                                           \
    device const uint* biases [[buffer(3)]],                                           \
    device float* y [[buffer(4)]],                                                     \
    constant MtpQmmParams& p [[buffer(5)]],                                            \
    uint tg [[threadgroup_position_in_grid]],                                          \
    uint sg [[simdgroup_index_in_threadgroup]],                                        \
    uint lane [[thread_index_in_simdgroup]]                                            \
) {                                                                                    \
    if (MT != 1u && p.M == MT) {                                                       \
        mtp_gemv2_body<BITS, MT, true>(x, w, scales, biases, y, p, tg, sg, lane);      \
    } else {                                                                           \
        mtp_gemv2_body<BITS, MT, false>(x, w, scales, biases, y, p, tg, sg, lane);     \
    }                                                                                  \
}

// Grid ((N + 3) / 4, 1, 1), tg (128, 1, 1): 1 row / simdgroup.
MTP_GEMV_KERNEL(qmm_gemv_q8_m1, 8u, 1u)
MTP_GEMV_KERNEL(qmm_gemv_q4_m1, 4u, 1u)
// Grid ((N + 7) / 8, 1, 1), tg (128, 1, 1): 2 rows / simdgroup.
MTP_GEMV2_KERNEL(qmm_gemv_q8_m4, 8u, 4u)
MTP_GEMV2_KERNEL(qmm_gemv_q4_m4, 4u, 4u)
MTP_GEMV2_KERNEL(qmm_gemv_q6_m1, 6u, 1u)
MTP_GEMV2_KERNEL(qmm_gemv_q6_m4, 6u, 4u)
MTP_GEMV2_KERNEL(qmm_gemv_q5_m4, 5u, 4u)
// 6-row (K <= 5 speculative verify) variants: same bodies, MT = 6 (IS_M4 here means "M == MT").
MTP_GEMV2_KERNEL(qmm_gemv_q8_m6, 8u, 6u)
MTP_GEMV2_KERNEL(qmm_gemv_q4_m6, 4u, 6u)
MTP_GEMV2_KERNEL(qmm_gemv_q6_m6, 6u, 6u)
MTP_GEMV2_KERNEL(qmm_gemv_q5_m6, 5u, 6u)
MTP_GEMV2_KERNEL(qmm_gemv_q8_m8, 8u, 8u)
MTP_GEMV2_KERNEL(qmm_gemv_q4_m8, 4u, 8u)
MTP_GEMV2_KERNEL(qmm_gemv_q6_m8, 6u, 8u)
MTP_GEMV2_KERNEL(qmm_gemv_q5_m8, 5u, 8u)

// ---------------------------------------------------------------------------------------------
// Split-K8 GEMV, M <= 4. Grid (N, 1, 1), tg (256, 1, 1): one output row per TG (n = tg),
// 8 simdgroups split K; partials reduced through threadgroup memory.
// ---------------------------------------------------------------------------------------------
template <uint BITS, uint MT>
inline void mtp_splitk8_body(device const float* x, device const uint* w, device const uint* scales,
                             device const uint* biases, device float* y, constant MtpQmmParams& p,
                             uint tg, uint tid, uint sg, uint lane, threadgroup float (*sh)[MT]) {
    const uint n = tg;
    if (n >= p.N) return;  // uniform per threadgroup; before any barrier
    const uint row = p.expert_offset_rows + n;
    constexpr uint E = hcm4_blk_elems<BITS>();
    constexpr uint WPB = (E * BITS) >> 5;
    const uint nblk = p.K / E;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;
    float acc[MT];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (uint blk = tid; blk < nblk; blk += 256u) {
        const uint k0 = blk * E;
        const uint g = row_s + (k0 >> p.gs_shift);
        const float s = load_bf16_rem(scales, p.s_rem, g);
        const float b = load_bf16_rem(biases, p.b_rem, g);
        mtp_block_acc<BITS, MT>(x + k0, p.K, w, p.w_rem, row_w + blk * WPB, s, b, p.M, acc);
    }
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        const float v = simd_sum(acc[m]);
        if (lane == 0u) sh[sg][m] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (m < p.M) {
                float t = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 8u; ++i) t += sh[i][m];
                y[m * p.N + n] = t;
            }
        }
    }
}

#define MTP_SPLITK8_KERNEL(NAME, BITS, MT)                                             \
kernel void NAME(                                                                      \
    device const float* x [[buffer(0)]],                                               \
    device const uint* w [[buffer(1)]],                                                \
    device const uint* scales [[buffer(2)]],                                           \
    device const uint* biases [[buffer(3)]],                                           \
    device float* y [[buffer(4)]],                                                     \
    constant MtpQmmParams& p [[buffer(5)]],                                            \
    uint tg [[threadgroup_position_in_grid]],                                          \
    uint tid [[thread_index_in_threadgroup]],                                          \
    uint sg [[simdgroup_index_in_threadgroup]],                                        \
    uint lane [[thread_index_in_simdgroup]]                                            \
) {                                                                                    \
    threadgroup float sh[8][MT];                                                       \
    mtp_splitk8_body<BITS, MT>(x, w, scales, biases, y, p, tg, tid, sg, lane, sh);     \
}

MTP_SPLITK8_KERNEL(qmm_splitk8_q4_m4, 4u, 4u)
MTP_SPLITK8_KERNEL(qmm_splitk8_q5_m4, 5u, 4u)
MTP_SPLITK8_KERNEL(qmm_splitk8_q6_m4, 6u, 4u)
MTP_SPLITK8_KERNEL(qmm_splitk8_q8_m4, 8u, 4u)
MTP_SPLITK8_KERNEL(qmm_splitk8_q4_m6, 4u, 6u)
MTP_SPLITK8_KERNEL(qmm_splitk8_q5_m6, 5u, 6u)
MTP_SPLITK8_KERNEL(qmm_splitk8_q6_m6, 6u, 6u)
MTP_SPLITK8_KERNEL(qmm_splitk8_q8_m6, 8u, 6u)
MTP_SPLITK8_KERNEL(qmm_splitk8_q4_m8, 4u, 8u)
MTP_SPLITK8_KERNEL(qmm_splitk8_q5_m8, 5u, 8u)
MTP_SPLITK8_KERNEL(qmm_splitk8_q6_m8, 6u, 8u)
MTP_SPLITK8_KERNEL(qmm_splitk8_q8_m8, 8u, 8u)

// ---------------------------------------------------------------------------------------------
// Fused HC down + inject split-K4 GEMV (K = 8192), M <= 4.
// Grid (has_inj ? N_down + N_inj : N_down, 1, 1), tg (128, 1, 1): one output row per TG, 4 simdgroups split K.
// Down rows use the kernel's BITS (= p.bits); inject rows use ibits = (p.p0 != 0) ? p.p0 : p.bits so layers
// with mixed down / inject bit widths stay fused in one dispatch. Down rows (mix_down) are pre-activated
// with silu(0.25 x) when p.p1 != 0; inject rows are never touched.
// ---------------------------------------------------------------------------------------------
template <uint BITS, uint MT, bool FULL>
inline void mtp_hc_down_inj_body(device const float* x, device const uint* w, device const uint* scales,
                                 device const uint* biases, device float* out, constant HcDownInjParams& p,
                                 uint w_rem, uint s_rem, uint b_rem, uint w_stride, uint s_stride,
                                 uint row, uint row_out, uint stride_out, bool pre_silu,
                                 uint tid, uint sg, uint lane, threadgroup float (*sh)[MT]) {
    constexpr uint E = hcm4_blk_elems<BITS>();
    constexpr uint WPB = (E * BITS) >> 5;
    const uint nblk = p.K / E;
    const uint row_w = row * w_stride;
    const uint row_s = row * s_stride;
    const uint M = FULL ? MT : p.M;
    float acc[MT];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (uint blk = tid; blk < nblk; blk += 128u) {
        const uint k0 = blk * E;
        const uint g = row_s + (k0 >> p.gs_shift);
        const float s = load_bf16_rem(scales, s_rem, g);
        const float b = load_bf16_rem(biases, b_rem, g);
        mtp_block_acc<BITS, MT>(x + k0, p.K, w, w_rem, row_w + blk * WPB, s, b, M, acc);
    }
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        if (FULL || m < M) {
            const float v = simd_sum(acc[m]);
            if (lane == 0u) sh[sg][m] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        #pragma unroll
        for (uint m = 0; m < MT; ++m) {
            if (FULL || m < M) {
                float val = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) val += sh[i][m];
                if (pre_silu) {
                    const float v = val * 0.25f;
                    val = v / (1.0f + exp(-v));
                }
                out[m * stride_out + row_out] = val;
            }
        }
    }
}

// Inject rows: runtime bit-width dispatch (uniform per dispatch); unknown widths fall back to BITS.
template <uint BITS, uint MT, bool FULL>
inline void mtp_hc_inj_bits(uint ibits, device const float* x, device const uint* i_w, device const uint* i_s,
                            device const uint* i_b, device float* y_inj, constant HcDownInjParams& p, uint j,
                            uint tid, uint sg, uint lane, threadgroup float (*sh)[MT]) {
    switch (ibits) {
        case 4u:
            mtp_hc_down_inj_body<4u, MT, FULL>(x, i_w, i_s, i_b, y_inj, p, p.i_w_rem, p.i_s_rem, p.i_b_rem,
                                               p.i_w_stride, p.i_s_stride, j, j, p.N_inj, false, tid, sg, lane, sh);
            break;
        case 5u:
            mtp_hc_down_inj_body<5u, MT, FULL>(x, i_w, i_s, i_b, y_inj, p, p.i_w_rem, p.i_s_rem, p.i_b_rem,
                                               p.i_w_stride, p.i_s_stride, j, j, p.N_inj, false, tid, sg, lane, sh);
            break;
        case 6u:
            mtp_hc_down_inj_body<6u, MT, FULL>(x, i_w, i_s, i_b, y_inj, p, p.i_w_rem, p.i_s_rem, p.i_b_rem,
                                               p.i_w_stride, p.i_s_stride, j, j, p.N_inj, false, tid, sg, lane, sh);
            break;
        case 8u:
            mtp_hc_down_inj_body<8u, MT, FULL>(x, i_w, i_s, i_b, y_inj, p, p.i_w_rem, p.i_s_rem, p.i_b_rem,
                                               p.i_w_stride, p.i_s_stride, j, j, p.N_inj, false, tid, sg, lane, sh);
            break;
        default:
            mtp_hc_down_inj_body<BITS, MT, FULL>(x, i_w, i_s, i_b, y_inj, p, p.i_w_rem, p.i_s_rem, p.i_b_rem,
                                                 p.i_w_stride, p.i_s_stride, j, j, p.N_inj, false, tid, sg, lane, sh);
            break;
    }
}

#define MTP_HC_DOWN_INJ_KERNEL(NAME, BITS, MT)                                                     \
kernel void NAME(                                                                                  \
    device const float* x [[buffer(0)]],                                                           \
    device const uint* d_w [[buffer(1)]],                                                          \
    device const uint* d_s [[buffer(2)]],                                                          \
    device const uint* d_b [[buffer(3)]],                                                          \
    device const uint* i_w [[buffer(4)]],                                                          \
    device const uint* i_s [[buffer(5)]],                                                          \
    device const uint* i_b [[buffer(6)]],                                                          \
    device float* y_down [[buffer(7)]],                                                            \
    device float* y_inj [[buffer(8)]],                                                             \
    constant HcDownInjParams& p [[buffer(9)]],                                                     \
    uint tg [[threadgroup_position_in_grid]],                                                      \
    uint tid [[thread_index_in_threadgroup]],                                                      \
    uint sg [[simdgroup_index_in_threadgroup]],                                                    \
    uint lane [[thread_index_in_simdgroup]]                                                        \
) {                                                                                                \
    threadgroup float sh[4][MT];                                                                   \
    if (tg < p.N_down) {                                                                           \
        const bool act = (p.p1 != 0u);                                                             \
        if (p.M == MT) {                                                                           \
            mtp_hc_down_inj_body<BITS, MT, true>(x, d_w, d_s, d_b, y_down, p, p.d_w_rem, p.d_s_rem, \
                p.d_b_rem, p.d_w_stride, p.d_s_stride, tg, tg, p.N_down, act, tid, sg, lane, sh);  \
        } else {                                                                                   \
            mtp_hc_down_inj_body<BITS, MT, false>(x, d_w, d_s, d_b, y_down, p, p.d_w_rem,          \
                p.d_s_rem, p.d_b_rem, p.d_w_stride, p.d_s_stride, tg, tg, p.N_down, act, tid, sg,  \
                lane, sh);                                                                         \
        }                                                                                          \
    } else {                                                                                       \
        if (p.has_inj == 0u) return;                                                               \
        const uint j = tg - p.N_down;                                                              \
        if (j >= p.N_inj) return;                                                                  \
        const uint ibits = (p.p0 != 0u) ? p.p0 : p.bits;                                           \
        if (p.M == MT) {                                                                           \
            mtp_hc_inj_bits<BITS, MT, true>(ibits, x, i_w, i_s, i_b, y_inj, p, j, tid, sg, lane, sh); \
        } else {                                                                                   \
            mtp_hc_inj_bits<BITS, MT, false>(ibits, x, i_w, i_s, i_b, y_inj, p, j, tid, sg, lane, sh); \
        }                                                                                          \
    }                                                                                              \
}

MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q4_m4, 4u, 4u)
MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q5_m4, 5u, 4u)
MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q6_m4, 6u, 4u)
MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q8_m4, 8u, 4u)
MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q4_m6, 4u, 6u)
MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q5_m6, 5u, 6u)
MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q6_m6, 6u, 6u)
MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q8_m6, 8u, 6u)
MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q4_m8, 4u, 8u)
MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q5_m8, 5u, 8u)
MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q6_m8, 6u, 8u)
MTP_HC_DOWN_INJ_KERNEL(hc_down_inj_splitk4_q8_m8, 8u, 8u)

// ---------------------------------------------------------------------------------------------
// In-RAM draft-only 3-bit lm_head requantizer (6-bit gs64 -> 3-bit gs64, bf16 scale/bias).
// Grid ((N * 32 + 255) / 256, 1, 1), tg (256, 1, 1): one thread per (row, 64-weight group).
// ---------------------------------------------------------------------------------------------
kernel void requant_lm_q6_to_q3(
    device const uint* lm_w [[buffer(0)]],
    device const uint* lm_s [[buffer(1)]],
    device const uint* lm_b [[buffer(2)]],
    device uint* q3_w [[buffer(3)]],
    device ushort* q3_s [[buffer(4)]],
    device ushort* q3_b [[buffer(5)]],
    constant RequantLmParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.N * 32u) return;
    const uint row = gid >> 5;  // compacted destination row n
    const uint grp = gid & 31u;
    const uint src_n = (p._pad == 0u) ? row : ((row < p._pad) ? (248044u + row) : (row - p._pad));
    const uint g = src_n * p.s_stride_u16 + grp;
    const float s = load_bf16_rem(lm_s, p.s_rem, g);
    const float b = load_bf16_rem(lm_b, p.b_rem, g);
    float v[64];
    #pragma unroll
    for (uint sb = 0; sb < 4u; ++sb) {
        const uint wi = src_n * p.w_stride_u32 + grp * 12u + sb * 3u;
        const uint w0 = load_u32_rem(lm_w, p.w_rem, wi);
        const uint w1 = load_u32_rem(lm_w, p.w_rem, wi + 1u);
        const uint w2 = load_u32_rem(lm_w, p.w_rem, wi + 2u);
        dequant_6b_16(w0, w1, w2, s, b, v + sb * 16u);
    }
    float mn = v[0];
    float mx = v[0];
    #pragma unroll
    for (uint i = 1; i < 64u; ++i) {
        mn = min(mn, v[i]);
        mx = max(mx, v[i]);
    }
    const float sc = (mx - mn) * (1.0f / 7.0f);
    const ushort sc_bf = float_to_bf16_rn(sc);
    const ushort bi_bf = float_to_bf16_rn(mn);
    const float sc_f = bf16_to_float(sc_bf);
    const float bi_f = bf16_to_float(bi_bf);
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    uint q[64];
    #pragma unroll
    for (uint i = 0; i < 64u; ++i) {
        q[i] = min(7u, uint(max(0.0f, rint((v[i] - bi_f) * inv))));
    }
    uint ow[6];
    #pragma unroll
    for (uint half_i = 0; half_i < 2u; ++half_i) {
        thread const uint* qq = q + half_i * 32u;
        uint w0 = 0u;
        uint w1 = 0u;
        uint w2 = 0u;
        #pragma unroll
        for (uint i = 0; i < 10u; ++i) w0 |= qq[i] << (i * 3u);
        w0 |= (qq[10] & 3u) << 30;
        w1 = (qq[10] >> 2) & 1u;
        #pragma unroll
        for (uint i = 0; i < 10u; ++i) w1 |= qq[11u + i] << (1u + i * 3u);
        w1 |= (qq[21] & 1u) << 31;
        w2 = (qq[21] >> 1) & 3u;
        #pragma unroll
        for (uint i = 0; i < 10u; ++i) w2 |= qq[22u + i] << (2u + i * 3u);
        ow[half_i * 3u] = w0;
        ow[half_i * 3u + 1u] = w1;
        ow[half_i * 3u + 2u] = w2;
    }
    #pragma unroll
    for (uint i = 0; i < 6u; ++i) q3_w[gid * 6u + i] = ow[i];
    q3_s[gid] = sc_bf;
    q3_b[gid] = bi_bf;
}

// ---------------------------------------------------------------------------------------------
// In-RAM draft-only 4-bit (4, 64) lm_head requantizer (6-bit gs64 -> 4-bit gs64, bf16 scale/bias).
// Grid ((N * 32 + 255) / 256, 1, 1), tg (256, 1, 1): one thread per (row, 64-weight group).
// Output: dst_w[row * 256 + grp * 8 + k] (8 nibbles/word, dequant_4b_8 order), dst_s/dst_b[row * 32 + grp].
// ---------------------------------------------------------------------------------------------
kernel void requant_lm_q6_to_q4(
    device const uint* lm_w [[buffer(0)]],
    device const uint* lm_s [[buffer(1)]],
    device const uint* lm_b [[buffer(2)]],
    device uint* dst_w [[buffer(3)]],
    device ushort* dst_s [[buffer(4)]],
    device ushort* dst_b [[buffer(5)]],
    constant RequantLmParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.N * 32u) return;
    const uint row = gid >> 5;  // compacted destination row n
    const uint grp = gid & 31u;
    const uint src_n = (p._pad == 0u) ? row : ((row < p._pad) ? (248044u + row) : (row - p._pad));
    const uint g = src_n * p.s_stride_u16 + grp;
    const float s = load_bf16_rem(lm_s, p.s_rem, g);
    const float b = load_bf16_rem(lm_b, p.b_rem, g);
    float v[64];
    #pragma unroll
    for (uint sb = 0; sb < 4u; ++sb) {
        const uint wi = src_n * p.w_stride_u32 + grp * 12u + sb * 3u;
        const uint w0 = load_u32_rem(lm_w, p.w_rem, wi);
        const uint w1 = load_u32_rem(lm_w, p.w_rem, wi + 1u);
        const uint w2 = load_u32_rem(lm_w, p.w_rem, wi + 2u);
        dequant_6b_16(w0, w1, w2, s, b, v + sb * 16u);
    }
    float wmin = v[0];
    float wmax = v[0];
    #pragma unroll
    for (uint i = 1; i < 64u; ++i) {
        wmin = min(wmin, v[i]);
        wmax = max(wmax, v[i]);
    }
    const float scale = (wmax - wmin) / 15.0f;
    // Round scale / bias to BF16 FIRST and quantize against the rounded values (what the GEMV dequantizes with).
    const ushort sc_bf = float_to_bf16_rn(scale);
    const ushort bi_bf = float_to_bf16_rn(wmin);
    const float q_sc = bf16_to_float(sc_bf);
    const float q_mn = bf16_to_float(bi_bf);
    const float inv = (q_sc > 0.0f) ? (1.0f / q_sc) : 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        uint word = 0u;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const int qi = clamp(int(rint((v[k * 8u + i] - q_mn) * inv)), 0, 15);
            word |= uint(qi) << (4u * i);
        }
        dst_w[row * 256u + grp * 8u + k] = word;
    }
    dst_s[row * 32u + grp] = sc_bf;
    dst_b[row * 32u + grp] = bi_bf;
}

// ---------------------------------------------------------------------------------------------
// 3-bit draft lm_head GEMV, M = 1. Grid ((N + 7) / 8, 1, 1), tg (128, 1, 1): 2 rows per simdgroup,
// lane = one 64-element group (K == 2048, gs == 64 only; other shapes write nothing).
// ---------------------------------------------------------------------------------------------
kernel void qmm_gemv_q3_m1(
    device const float* x [[buffer(0)]],
    device const uint* q3_w [[buffer(1)]],
    device const ushort* q3_s [[buffer(2)]],
    device const ushort* q3_b [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant MtpQmmParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = (tg * 4u + sg) * 2u;
    if (n0 >= p.N) return;  // uniform per simdgroup
    if (p.K != 2048u) return;  // layout requires 32 groups of 64
    const uint n1 = n0 + 1u;
    const bool has1 = (n1 < p.N);
    device const uint* r0 = q3_w + (n0 * 32u + lane) * 6u;
    device const uint* r1 = q3_w + ((has1 ? n1 : n0) * 32u + lane) * 6u;
    device const float4* xp = reinterpret_cast<device const float4*>(x + lane * 64u);

    float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    float xsum = mtp_xsum8(x0, x1, x2, x3, x4, x5, x6, x7);
    float qs0 = mtp_q3_dot32_branchless(r0[0], r0[1], r0[2], x0, x1, x2, x3, x4, x5, x6, x7);
    float qs1 = 0.0f;
    if (has1) qs1 = mtp_q3_dot32_branchless(r1[0], r1[1], r1[2], x0, x1, x2, x3, x4, x5, x6, x7);

    x0 = xp[8]; x1 = xp[9]; x2 = xp[10]; x3 = xp[11];
    x4 = xp[12]; x5 = xp[13]; x6 = xp[14]; x7 = xp[15];
    xsum += mtp_xsum8(x0, x1, x2, x3, x4, x5, x6, x7);
    qs0 += mtp_q3_dot32_branchless(r0[3], r0[4], r0[5], x0, x1, x2, x3, x4, x5, x6, x7);
    if (has1) qs1 += mtp_q3_dot32_branchless(r1[3], r1[4], r1[5], x0, x1, x2, x3, x4, x5, x6, x7);

    const float s0 = bf16_to_float(q3_s[n0 * 32u + lane]);
    const float b0 = bf16_to_float(q3_b[n0 * 32u + lane]);
    const float v0 = simd_sum(s0 * qs0 + b0 * xsum);
    if (lane == 0u) y[n0] = v0;
    if (has1) {
        const float s1 = bf16_to_float(q3_s[n1 * 32u + lane]);
        const float b1 = bf16_to_float(q3_b[n1 * 32u + lane]);
        const float v1 = simd_sum(s1 * qs1 + b1 * xsum);
        if (lane == 0u) y[n1] = v1;
    }
}

// ---------------------------------------------------------------------------------------------
// 4-bit (4, 64) draft lm_head GEMV, M = 1 (weights from requant_lm_q6_to_q4). Grid ((N + 7) / 8, 1, 1),
// tg (128, 1, 1): 2 rows per simdgroup, lane = one 64-element group (K == 2048 only; else writes nothing).
// Weight words are read at element offset 0 of a dedicated buffer (no w_rem); uint4 loads when 16B aligned.
// ---------------------------------------------------------------------------------------------
kernel void qmm_gemv_q4_m1_g64(
    device const float* x [[buffer(0)]],
    device const uint* q4_w [[buffer(1)]],
    device const ushort* q4_s [[buffer(2)]],
    device const ushort* q4_b [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant MtpQmmParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = (tg * 4u + sg) * 2u;
    if (n0 >= p.N) return;  // uniform per simdgroup
    if (p.K != 2048u) return;  // layout requires 32 groups of 64
    const uint n1 = n0 + 1u;
    const bool has1 = (n1 < p.N);
    uint ww0[8];
    uint ww1[8];
    mtp_load_words<8u, true, true>(q4_w, 0u, n0 * 256u + lane * 8u, ww0);
    mtp_load_words<8u, true, true>(q4_w, 0u, (has1 ? n1 : n0) * 256u + lane * 8u, ww1);
    device const float4* xp = reinterpret_cast<device const float4*>(x + lane * 64u);
    float qs0 = 0.0f;
    float qs1 = 0.0f;
    float xsum = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        const float4 xa = xp[2u * i];
        const float4 xb = xp[2u * i + 1u];
        qs0 += dot(mtp_q4_lo(ww0[i]), xa) + dot(mtp_q4_hi(ww0[i]), xb);
        qs1 += dot(mtp_q4_lo(ww1[i]), xa) + dot(mtp_q4_hi(ww1[i]), xb);
        xsum += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
    }
    const float s0 = bf16_to_float(q4_s[n0 * 32u + lane]);
    const float b0 = bf16_to_float(q4_b[n0 * 32u + lane]);
    const float v0 = simd_sum(s0 * qs0 + b0 * xsum);
    if (lane == 0u) y[n0] = v0;
    if (has1) {
        const float s1 = bf16_to_float(q4_s[n1 * 32u + lane]);
        const float b1 = bf16_to_float(q4_b[n1 * 32u + lane]);
        const float v1 = simd_sum(s1 * qs1 + b1 * xsum);
        if (lane == 0u) y[n1] = v1;
    }
}

// ---------------------------------------------------------------------------------------------
// Fused zero-copy GDN, M = 1..4.
// ---------------------------------------------------------------------------------------------
struct MtpGdnParams {
    uint M, conv_w_rem, a_log_rem, dt_bias_rem, norm_w_rem, _p0, _p1, _p2;
};  // 32 B, identical to GdnParams

// Grid (64, 1, 1), tg (32, 1, 1): 1 simdgroup = 1 head of 128 channels (16 Q, 16 K, 32 V).
// V (SiLU(conv)) is written to conv_out[t * 8192 + 4096 + (head - 32) * 128 + d] (gdn_recurrent_step layout).
kernel void gdn_conv_l2norm_m4(
    device const float* conv_state_in [[buffer(0)]],  // [3, 8192]
    device const float* mixed_qkv [[buffer(1)]],      // [M, 8192]
    device const uint* conv_w [[buffer(2)]],          // BF16 [8192, 4]
    device float* conv_state_out [[buffer(3)]],       // [3, 8192]
    device float* q_norm [[buffer(4)]],               // [M, 16, 128]
    device float* k_norm [[buffer(5)]],               // [M, 16, 128]
    device float* conv_out [[buffer(6)]],             // [M, 8192]
    constant MtpGdnParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint head = tg;
    float w0[4], w1[4], w2[4], w3[4];
    float s0[4], s1[4], s2[4];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        const uint c = head * 128u + lane + 32u * i;
        w0[i] = load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 0u);
        w1[i] = load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 1u);
        w2[i] = load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 2u);
        w3[i] = load_bf16_rem(conv_w, p.conv_w_rem, c * 4u + 3u);
        s0[i] = conv_state_in[c];
        s1[i] = conv_state_in[8192u + c];
        s2[i] = conv_state_in[16384u + c];
    }
    for (uint t = 0; t < p.M; ++t) {
        float val[4];
        float sq = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            const uint c = head * 128u + lane + 32u * i;
            const float xv = mixed_qkv[t * 8192u + c];
            const float acc = s0[i] * w0[i] + s1[i] * w1[i] + s2[i] * w2[i] + xv * w3[i];
            val[i] = acc / (1.0f + precise::exp(-acc));
            sq += val[i] * val[i];
            s0[i] = s1[i];
            s1[i] = s2[i];
            s2[i] = xv;
        }
        const float s = simd_sum(sq);
        if (head < 16u) {
            const float sc = precise::rsqrt(s + 1e-6f) * 0.0883883476f;
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) q_norm[(t * 16u + head) * 128u + lane + 32u * i] = val[i] * sc;
        } else if (head < 32u) {
            const float sc = precise::rsqrt(s + 1e-6f);
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) k_norm[(t * 16u + head - 16u) * 128u + lane + 32u * i] = val[i] * sc;
        } else {
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                conv_out[t * 8192u + 4096u + (head - 32u) * 128u + lane + 32u * i] = val[i];
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        const uint c = head * 128u + lane + 32u * i;
        conv_state_out[c] = s0[i];
        conv_state_out[8192u + c] = s1[i];
        conv_state_out[16384u + c] = s2[i];
    }
}

// Grid (32, 1, 1) (hv = tg), tg (256, 1, 1): 8 simdgroups x 16 value rows each.
kernel void gdn_recurrent_rmsnorm_m4(
    device const float* q_norm [[buffer(0)]],    // [M, 16, 128]
    device const float* k_norm [[buffer(1)]],    // [M, 16, 128]
    device const float* conv_out [[buffer(2)]],  // [M, 8192], v at +4096
    device const float* a [[buffer(3)]],         // [M, 32]
    device const float* b [[buffer(4)]],         // [M, 32]
    device const float* z [[buffer(5)]],         // [M, 4096]
    device const uint* a_log [[buffer(6)]],
    device const uint* dt_bias [[buffer(7)]],
    device const uint* norm_w [[buffer(8)]],
    device const float* state_in [[buffer(9)]],
    device float* state_out [[buffer(10)]],
    device float* gated_out [[buffer(11)]],      // [M, 4096]
    device float* g_out [[buffer(12)]],          // [M, 32]
    device float* beta_out [[buffer(13)]],       // [M, 32]
    constant MtpGdnParams& p [[buffer(14)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg;
    const uint hk = hv >> 1;
    const float A = precise::exp(load_bf16_rem(a_log, p.a_log_rem, hv));
    const float db = load_bf16_rem(dt_bias, p.dt_bias_rem, hv);

    float qr[4][4];
    float kr[4][4];
    float gt[4];
    float bt[4];
    #pragma unroll
    for (uint t = 0; t < 4u; ++t) {
        gt[t] = 0.0f;
        bt[t] = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) { qr[t][i] = 0.0f; kr[t][i] = 0.0f; }
        if (t < p.M) {
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                qr[t][i] = q_norm[(t * 16u + hk) * 128u + lane + 32u * i];
                kr[t][i] = k_norm[(t * 16u + hk) * 128u + lane + 32u * i];
            }
            const float xa = a[t * 32u + hv] + db;
            const float sp = (xa > 20.0f) ? xa : precise::log(1.0f + precise::exp(xa));
            gt[t] = precise::exp(-A * sp);
            bt[t] = 1.0f / (1.0f + precise::exp(-b[t * 32u + hv]));
            if (tid == t) {
                g_out[t * 32u + hv] = gt[t];
                beta_out[t * 32u + hv] = bt[t];
            }
        }
    }

    threadgroup float sh_y[4][128];
    for (uint r = 0; r < 16u; ++r) {
        const uint dv = sg * 16u + r;
        const uint base = (hv * 128u + dv) * 128u;
        float s_reg[4];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) s_reg[i] = state_in[base + lane + 32u * i];
        #pragma unroll
        for (uint t = 0; t < 4u; ++t) {
            if (t < p.M) {
                const float vt = conv_out[t * 8192u + 4096u + hv * 128u + dv];
                float part = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) {
                    s_reg[i] *= gt[t];
                    part += s_reg[i] * kr[t][i];
                }
                const float kv_mem = simd_sum(part);
                const float delta = (vt - kv_mem) * bt[t];
                float part_y = 0.0f;
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) {
                    s_reg[i] += kr[t][i] * delta;
                    part_y += s_reg[i] * qr[t][i];
                }
                const float yv = simd_sum(part_y);
                if (lane == 0u) sh_y[t][dv] = yv;
            }
        }
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) state_out[base + lane + 32u * i] = s_reg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sh_sq[4][8];
    #pragma unroll
    for (uint t = 0; t < 4u; ++t) {
        if (t < p.M) {
            const float yv = (tid < 128u) ? sh_y[t][tid] : 0.0f;
            const float sq = simd_sum(yv * yv);
            if (lane == 0u) sh_sq[t][sg] = sq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        const float nw = load_bf16_rem(norm_w, p.norm_w_rem, tid);
        #pragma unroll
        for (uint t = 0; t < 4u; ++t) {
            if (t < p.M) {
                float tot = 0.0f;
                #pragma unroll
                for (uint s = 0; s < 8u; ++s) tot += sh_sq[t][s];
                const float inv_rms = precise::rsqrt(tot / 128.0f + 1e-6f);
                const float sig = 1.0f / (1.0f + precise::exp(-z[(t * 32u + hv) * 128u + tid]));
                gated_out[(t * 32u + hv) * 128u + tid] = sh_y[t][tid] * inv_rms * nw * sig;
            }
        }
    }
}

// Register-lean GDN recurrent + RMSNorm for M in 5..8 (caches q_norm/k_norm in threadgroup memory).
kernel void gdn_recurrent_rmsnorm_m8(
    device const float* q_norm [[buffer(0)]],
    device const float* k_norm [[buffer(1)]],
    device const float* conv_out [[buffer(2)]],
    device const float* a [[buffer(3)]],
    device const float* b [[buffer(4)]],
    device const float* z [[buffer(5)]],
    device const uint* a_log [[buffer(6)]],
    device const uint* dt_bias [[buffer(7)]],
    device const uint* norm_w [[buffer(8)]],
    device const float* state_in [[buffer(9)]],
    device float* state_out [[buffer(10)]],
    device float* gated_out [[buffer(11)]],
    device float* g_out [[buffer(12)]],
    device float* beta_out [[buffer(13)]],
    constant MtpGdnParams& p [[buffer(14)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg;
    const uint hk = hv >> 1;
    const float A = precise::exp(load_bf16_rem(a_log, p.a_log_rem, hv));
    const float db = load_bf16_rem(dt_bias, p.dt_bias_rem, hv);

    threadgroup float sh_q[8][128];
    threadgroup float sh_k[8][128];
    float gt[8]{};
    float bt[8]{};
    if (tid < 128u) {
        for (uint t = 0; t < p.M; ++t) {
            sh_q[t][tid] = q_norm[(t * 16u + hk) * 128u + tid];
            sh_k[t][tid] = k_norm[(t * 16u + hk) * 128u + tid];
        }
    }
    for (uint t = 0; t < p.M; ++t) {
        const float xa = a[t * 32u + hv] + db;
        const float sp = (xa > 20.0f) ? xa : precise::log(1.0f + precise::exp(xa));
        gt[t] = precise::exp(-A * sp);
        bt[t] = 1.0f / (1.0f + precise::exp(-b[t * 32u + hv]));
        if (tid == t) {
            g_out[t * 32u + hv] = gt[t];
            beta_out[t * 32u + hv] = bt[t];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sh_y[8][128];
    for (uint r = 0; r < 16u; ++r) {
        const uint dv = sg * 16u + r;
        const uint base = (hv * 128u + dv) * 128u;
        float s_reg[4];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) s_reg[i] = state_in[base + lane + 32u * i];
        for (uint t = 0; t < p.M; ++t) {
            const float vt = conv_out[t * 8192u + 4096u + hv * 128u + dv];
            float kr[4], qr[4];
            float part = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                kr[i] = sh_k[t][lane + 32u * i];
                qr[i] = sh_q[t][lane + 32u * i];
                s_reg[i] *= gt[t];
                part += s_reg[i] * kr[i];
            }
            const float kv_mem = simd_sum(part);
            const float delta = (vt - kv_mem) * bt[t];
            float part_y = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                s_reg[i] += kr[i] * delta;
                part_y += s_reg[i] * qr[i];
            }
            const float yv = simd_sum(part_y);
            if (lane == 0u) sh_y[t][dv] = yv;
        }
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) state_out[base + lane + 32u * i] = s_reg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float sh_sq[8][8];
    for (uint t = 0; t < p.M; ++t) {
        const float yv = (tid < 128u) ? sh_y[t][tid] : 0.0f;
        const float sq = simd_sum(yv * yv);
        if (lane == 0u) sh_sq[t][sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        const float nw = load_bf16_rem(norm_w, p.norm_w_rem, tid);
        for (uint t = 0; t < p.M; ++t) {
            float tot = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 8u; ++s) tot += sh_sq[t][s];
            const float inv_rms = precise::rsqrt(tot / 128.0f + 1e-6f);
            const float sig = 1.0f / (1.0f + precise::exp(-z[(t * 32u + hv) * 128u + tid]));
            gated_out[(t * 32u + hv) * 128u + tid] = sh_y[t][tid] * inv_rms * nw * sig;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GDN conv-state replay: advance the [3, 8192] shift state by `a` accepted tokens.
// Grid (8192 / 128, 1, 1), tg (128, 1, 1).
// ---------------------------------------------------------------------------------------------
kernel void gdn_conv_replay(
    device const float* conv_state_in [[buffer(0)]],
    device const float* mixed_qkv [[buffer(1)]],
    device float* conv_state_out [[buffer(2)]],
    constant RollbackParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint c = gid;
    if (c >= 8192u) return;
    float s0 = conv_state_in[c];
    float s1 = conv_state_in[8192u + c];
    float s2 = conv_state_in[16384u + c];
    for (uint t = 0; t < p.a; ++t) {
        const float xv = mixed_qkv[t * 8192u + c];
        s0 = s1;
        s1 = s2;
        s2 = xv;
    }
    conv_state_out[c] = s0;
    conv_state_out[8192u + c] = s1;
    conv_state_out[16384u + c] = s2;
}

// ---------------------------------------------------------------------------------------------
// PLE conv-state advance: [9, 8192] shift by `a` tokens. Grid (8192 / 256, 1, 1), tg (256, 1, 1).
// ---------------------------------------------------------------------------------------------
kernel void ple_conv_advance(
    device const float* conv_state_in [[buffer(0)]],
    device const float* normed_gv [[buffer(1)]],
    device float* conv_state_out [[buffer(2)]],
    constant RollbackParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint c = gid;
    if (c >= 8192u) return;
    for (uint s = 0; s < 9u; ++s) {
        const uint idx = p.a + s;
        conv_state_out[s * 8192u + c] = (idx < 9u) ? conv_state_in[idx * 8192u + c]
                                                   : normed_gv[(idx - 9u) * 8192u + c];
    }
}

// ---------------------------------------------------------------------------------------------
// Slice copy (32-bit elements). Grid ((count + 255) / 256, 1, 1), tg (256, 1, 1).
// ---------------------------------------------------------------------------------------------
kernel void slice_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant SliceCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    dst[p.dst_off + gid] = src[p.src_off + gid];
}

// Bit-exact uint32 slice copy (avoids denormal flushing on integer IDs/counts under fast-math).
kernel void slice_copy_u32(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant SliceCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    dst[p.dst_off + gid] = src[p.src_off + gid];
}

// ---------------------------------------------------------------------------------------------
// Batched two-stage greedy argmax over logits [M, N].
// ---------------------------------------------------------------------------------------------
inline void mtp_argmax_merge(thread bool& has, thread float& bv, thread int& bi,
                             bool ohas, float ov, int oi) {
    if (ohas && (!has || ov > bv || (ov == bv && oi < bi))) {
        has = true;
        bv = ov;
        bi = oi;
    }
}

// Grid (256, M, 1), tg (256, 1, 1).
kernel void argmax_batch_stage1(
    device const float* logits [[buffer(0)]],
    device float* partial_val [[buffer(1)]],
    device int* partial_idx [[buffer(2)]],
    constant ArgmaxBatchParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint m = tgid.y;
    if (m >= p.M) return;
    const uint tg_x = tgid.x;

    threadgroup float sh_v[8];
    threadgroup int sh_i[8];
    threadgroup uint sh_has[8];

    bool has = false;
    float bv = 0.0f;
    int bi = 0;
    for (uint i = tg_x * 256u + tid; i < p.N; i += 256u * 256u) {
        const float v = logits[m * p.N + i];
        if (!has || v > bv || (v == bv && int(i) < bi)) {
            bv = v;
            bi = int(i);
            has = true;
        }
    }

    for (ushort off = 16; off >= 1; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        const uint oh = simd_shuffle_xor(uint(has ? 1u : 0u), off);
        mtp_argmax_merge(has, bv, bi, oh != 0u, ov, oi);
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
            const float ov = simd_shuffle_xor(v, off);
            const int oi = simd_shuffle_xor(idx, off);
            const uint oh = simd_shuffle_xor(uint(h ? 1u : 0u), off);
            mtp_argmax_merge(h, v, idx, oh != 0u, ov, oi);
        }
        if (tid == 0u) {
            partial_val[m * 256u + tg_x] = v;
            partial_idx[m * 256u + tg_x] = h ? idx : -1;
        }
    }
}

// Grid (M, 1, 1), tg (256, 1, 1).
kernel void argmax_batch_stage2(
    device const float* partial_val [[buffer(0)]],
    device const int* partial_idx [[buffer(1)]],
    device int* out_ids [[buffer(2)]],
    constant ArgmaxBatchParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tg >= p.M) return;  // uniform per threadgroup

    threadgroup float sh_v[8];
    threadgroup int sh_i[8];
    threadgroup uint sh_has[8];

    float bv = partial_val[tg * 256u + tid];
    int bi = partial_idx[tg * 256u + tid];
    bool has = bi >= 0;

    for (ushort off = 16; off >= 1; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        const uint oh = simd_shuffle_xor(uint(has ? 1u : 0u), off);
        mtp_argmax_merge(has, bv, bi, oh != 0u, ov, oi);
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
            const float ov = simd_shuffle_xor(v, off);
            const int oi = simd_shuffle_xor(idx, off);
            const uint oh = simd_shuffle_xor(uint(h ? 1u : 0u), off);
            mtp_argmax_merge(h, v, idx, oh != 0u, ov, oi);
        }
        if (tid == 0u) out_ids[tg] = h ? idx : 0;
    }
}

// ---------------------------------------------------------------------------------------------
// Stage-2 argmax with draft lm_head shortlist remap (grid (1,1,1), tg (256,1,1)); same reduction as
// argmax_stage2 (sampler.metal). Compacted index >= remap_cut maps back to spec_base + (idx - remap_cut).
// ---------------------------------------------------------------------------------------------
struct ArgmaxRemapParams {
    uint remap_cut;
    uint spec_base;
    uint _p0;
    uint _p1;
};  // 16 B

kernel void argmax_stage2_remap(
    device const float* partial_val [[buffer(0)]],
    device const int* partial_idx [[buffer(1)]],
    device int* out_id [[buffer(2)]],
    device float* out_val [[buffer(3)]],
    constant ArgmaxRemapParams& p [[buffer(4)]],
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
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        const uint oh = simd_shuffle_xor(uint(has ? 1u : 0u), off);
        mtp_argmax_merge(has, bv, bi, oh != 0u, ov, oi);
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
            const float ov = simd_shuffle_xor(v, off);
            const int oi = simd_shuffle_xor(idx, off);
            const uint oh = simd_shuffle_xor(uint(h ? 1u : 0u), off);
            mtp_argmax_merge(h, v, idx, oh != 0u, ov, oi);
        }
        if (tid == 0u) {
            idx = h ? idx : 0;
            if (p.remap_cut != 0u) {
                if (p._p0 != 0u) {
                    idx = (uint(idx) < p.remap_cut) ? int(p.spec_base + uint(idx)) : int(uint(idx) - p.remap_cut);
                } else if (uint(idx) >= p.remap_cut) {
                    idx = int(p.spec_base + (uint(idx) - p.remap_cut));
                }
            }
            out_id[0] = idx;
            out_val[0] = v;
        }
    }
}

// Exact Top-32. Stage 1 emits the best 32 from each 1024-logit tile. Stage 2 merges the
// tile lists for each row; no element outside those lists can have global rank <= 32.
struct TopKItem { float val; uint idx; };
struct TopKParams { uint N, parts, remap_cut, special_base; };

// Compare monotonic IEEE keys (NaNs are filtered on load). The final gather reads
// the original float, so signed-zero ties obey ID order without changing logit bits.
inline uint topk32_key(uint bits) {
    if ((bits & 0x7fffffffu) == 0u) return 0x80000000u;
    return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

inline bool topk32_better(uint2 a, uint2 b) {
    return a.x > b.x || (a.x == b.x && a.y < b.y);
}

inline uint2 topk32_empty() { return uint2(0u, 0xffffffffu); }

inline uint2 topk32_load(device const uint* logits, uint id, uint n) {
    if (id < n) {
        const uint bits = logits[id];
        if ((bits & 0x7fffffffu) <= 0x7f800000u) return uint2(topk32_key(bits), id);
    }
    return topk32_empty();
}

inline uint2 topk32_sort(uint2 v, uint lane) {
    #pragma unroll
    for (ushort width = 2; width <= 32; width *= 2) {
        #pragma unroll
        for (ushort step = width / 2; step != 0; step /= 2) {
            const uint2 b = simd_shuffle_xor(v, step);
            const bool want_best = ((lane & step) == 0u) == ((lane & width) == 0u);
            if (topk32_better(b, v) == want_best) v = b;
        }
    }
    return v;
}

// Compare a descending list against the other list in reverse. The better halves form
// a 32-wide bitonic sequence; the other 32 items cannot survive the merge.
inline uint2 topk32_merge(uint2 a, uint2 b, uint lane) {
    b = simd_shuffle_xor(b, 31);
    uint2 v = topk32_better(b, a) ? b : a;
    #pragma unroll
    for (ushort step = 16; step != 0; step /= 2) {
        b = simd_shuffle_xor(v, step);
        if (topk32_better(b, v) == ((lane & step) == 0u)) v = b;
    }
    return v;
}

// One sorted list per SIMD group, reduced to one per threadgroup. Only SIMD 0's
// result is live on return. Both stages dispatch exactly 8 SIMD groups of 32 lanes.
inline uint2 topk32_reduce_group(uint2 v, threadgroup uint2* lists, uint sg, uint lane) {
    const uint i = sg * 32u + lane;
    #pragma unroll
    for (uint half_width = 4; half_width != 0; half_width /= 2) {
        if (sg >= half_width && sg < 2u * half_width) lists[i] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < half_width) v = topk32_merge(v, lists[i + half_width * 32u], lane);
    }
    return v;
}

inline void topk32_tile(device const uint* logits, device uint2* partial,
                        constant TopKParams& p, threadgroup uint2* lists, threadgroup uint2* candidates,
                        threadgroup uint* bounds, threadgroup atomic_uint& count,
                        uint2 tile, uint sg, uint lane) {
    const uint tid = sg * 32u + lane;
    const uint start = tile.x * 1024u + tid;
    device const uint* row = logits + tile.y * p.N;
    const uint2 a = topk32_load(row, start, p.N);
    const uint2 b = topk32_load(row, start + 256u, p.N);
    const uint2 c = topk32_load(row, start + 512u, p.N);
    const uint2 d = topk32_load(row, start + 768u, p.N);

    // At least four distinct lanes in each SIMD group have a logit at or above its
    // fourth largest lane maximum. A min over the eight groups gives a safe tile
    // bound; removing all ties in the reduction can only lower this bound.
    uint best = max(max(a.x, b.x), max(c.x, d.x));
    #pragma unroll
    for (uint j = 0; j < 3u; ++j) {
        const uint peak = simd_max(best);
        if (best == peak) best = 0u;
    }
    const uint bound = simd_max(best);
    if (lane == 0u) bounds[sg] = bound;
    if (tid == 0u) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint floor_key = max(1u, simd_min(bounds[lane & 7u]));
    const bool ka = a.x >= floor_key, kb = b.x >= floor_key, kc = c.x >= floor_key, kd = d.x >= floor_key;
    const uint kept = uint(ka) + uint(kb) + uint(kc) + uint(kd);
    const uint lane_off = simd_prefix_exclusive_sum(kept);
    const uint n = simd_sum(kept);
    uint base = 0u;
    if (lane == 0u && n != 0u) base = atomic_fetch_add_explicit(&count, n, memory_order_relaxed);
    uint i = simd_broadcast_first(base) + lane_off;
    if (ka) candidates[i++] = a;
    if (kb) candidates[i++] = b;
    if (kc) candidates[i++] = c;
    if (kd) candidates[i] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = atomic_load_explicit(&count, memory_order_relaxed);
    uint2 v = topk32_empty();
    for (uint off = sg * 32u; off < total; off += 256u) {
        const uint2 item = off + lane < total ? candidates[off + lane] : topk32_empty();
        v = topk32_merge(v, topk32_sort(item, lane), lane);
    }
    v = topk32_reduce_group(v, lists, sg, lane);
    if (sg == 0u) {
        device uint2* dst = partial + tile.y * p.parts * 33u;
        dst[p.parts + tile.x * 32u + lane] = v;
        if (lane == 0u) dst[tile.x] = v.x != 0u ? uint2(v.x, tile.x) : topk32_empty();
    }
}

inline void topk32_finish(device const uint2* partial, device TopKItem* out, device const uint* logits,
                          constant TopKParams& p, threadgroup uint2* lists, threadgroup uint* tiles,
                          uint row, uint sg, uint lane, bool remap, bool spec_first = false) {
    partial += row * p.parts * 33u;
    // A tile outside the 32 best tile heads cannot contribute any global winner.
    // Tile order breaks head ties exactly as original ID order (tiles are contiguous).
    uint2 h = topk32_empty();
    for (uint off = sg * 32u; off < p.parts; off += 256u) {
        const uint2 item = off + lane < p.parts ? partial[off + lane] : topk32_empty();
        h = topk32_merge(h, topk32_sort(item, lane), lane);
    }
    h = topk32_reduce_group(h, lists, sg, lane);
    if (sg == 0u) tiles[lane] = h.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 v = topk32_empty();
    for (uint rank = sg; rank < 32u; rank += 8u) {
        const uint tile = tiles[rank];
        if (tile == 0xffffffffu) break;
        v = topk32_merge(v, partial[p.parts + tile * 32u + lane], lane);
    }
    v = topk32_reduce_group(v, lists, sg, lane);
    if (sg == 0u) {
        const float val = v.y != 0xffffffffu ? as_type<float>(logits[row * p.N + v.y]) : -INFINITY;
        if (remap && p.remap_cut != 0u && v.y != 0xffffffffu) {
            if (spec_first) {
                v.y = (v.y < p.remap_cut) ? (p.special_base + v.y) : (v.y - p.remap_cut);
            } else if (v.y >= p.remap_cut) {
                v.y = p.special_base + v.y - p.remap_cut;
            }
        }
        out[row * 32u + lane] = TopKItem{val, v.y};
    }
}

kernel void topk32_batch_stage1(
    device const uint* logits [[buffer(0)]], device uint2* partial [[buffer(1)]],
    constant TopKParams& p [[buffer(2)]], uint2 tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint2 lists[8 * 32];
    threadgroup uint2 candidates[1024];
    threadgroup uint bounds[8];
    threadgroup atomic_uint count;
    topk32_tile(logits, partial, p, lists, candidates, bounds, count, tile, sg, lane);
}

kernel void topk32_batch_stage2(
    device const uint2* partial [[buffer(0)]], device TopKItem* out [[buffer(1)]],
    device const uint* logits [[buffer(2)]],
    constant TopKParams& p [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint2 lists[8 * 32];
    threadgroup uint tiles[32];
    topk32_finish(partial, out, logits, p, lists, tiles, row, sg, lane, false);
}

kernel void topk32_remap_stage1(
    device const uint* logits [[buffer(0)]], device uint2* partial [[buffer(1)]],
    constant TopKParams& p [[buffer(2)]], uint tile [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint2 lists[8 * 32];
    threadgroup uint2 candidates[1024];
    threadgroup uint bounds[8];
    threadgroup atomic_uint count;
    topk32_tile(logits, partial, p, lists, candidates, bounds, count, uint2(tile, 0u), sg, lane);
}

kernel void topk32_remap_stage2(
    device const uint2* partial [[buffer(0)]], device TopKItem* out [[buffer(1)]],
    device const uint* logits [[buffer(2)]],
    constant TopKParams& p [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint2 lists[8 * 32];
    threadgroup uint tiles[32];
    topk32_finish(partial, out, logits, p, lists, tiles, 0u, sg, lane, true, false);
}

kernel void topk32_specfirst_stage2(
    device const uint2* partial [[buffer(0)]], device TopKItem* out [[buffer(1)]],
    device const uint* logits [[buffer(2)]],
    constant TopKParams& p [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint2 lists[8 * 32];
    threadgroup uint tiles[32];
    topk32_finish(partial, out, logits, p, lists, tiles, 0u, sg, lane, true, true);
}

// Single-simdgroup sampled draft draw over the exact remapped Top-32 list. Mirrors
// build_sparse_distribution (compact top_k path) + sample_sparse; `u` is drawn on the CPU.
struct SampleTop32Params {
    float inv_temp;
    float top_p;
    float min_p;
    float u;
    uint top_k;
    uint vocab;
    uint p0, p1;
};

struct SampleTop32BatchParams {
    float inv_temp;
    float top_p;
    float min_p;
    uint top_k;
    uint vocab;
    uint M;
    uint p0, p1;
    float u[8];
};

inline uint sample_top32_row(
    device const TopKItem* top32, device TopKItem* out_copy,
    float inv_temp, float top_p, float min_p, float u, uint top_k, uint vocab, uint lane
) {
    const TopKItem it = top32[lane];
    out_copy[lane] = it;
    const bool valid = (lane < top_k) && (it.idx < vocab) && isfinite(it.val);
    const float mv = simd_max(valid ? it.val : -INFINITY);
    float w = valid ? precise::exp((it.val - mv) * inv_temp) : 0.0f;
    const float sum_w = simd_sum(w);
    float prob = (sum_w > 0.0f && isfinite(sum_w)) ? (w / sum_w) : 0.0f;
    const float max_p = simd_max(prob);
    if (min_p > 0.0f && lane > 0u && prob < min_p * max_p) prob = 0.0f;
    const float s1 = simd_sum(prob);
    if (s1 > 0.0f) prob /= s1;
    const float cum = simd_prefix_inclusive_sum(prob);
    const float prev_cum = cum - prob;
    if (top_p > 0.0f && top_p < 1.0f && lane > 0u && prev_cum >= top_p) prob = 0.0f;
    const float s2 = simd_sum(prob);
    const float q = (s2 > 0.0f) ? (prob / s2) : (lane == 0u ? 1.0f : 0.0f);
    const float cdf = simd_prefix_inclusive_sum(q);
    const uint hit = (q > 0.0f && cdf > u) ? lane : 32u;
    uint chosen = simd_min(hit);
    if (chosen >= 32u) chosen = simd_max(q > 0.0f ? lane : 0u);
    uint tok = simd_shuffle(it.idx, ushort(chosen));
    if (tok >= vocab) tok = 0u;
    return tok;
}

kernel void sample_top32_gpu(
    device const TopKItem* top32 [[buffer(0)]], device int* out_tok [[buffer(1)]],
    device TopKItem* out_copy [[buffer(2)]], constant SampleTop32Params& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint tok = sample_top32_row(top32, out_copy, p.inv_temp, p.top_p, p.min_p, p.u, p.top_k, p.vocab, lane);
    if (lane == 0u) out_tok[0] = int(tok);
}

kernel void topk32_specfirst_batch_stage2(
    device const uint2* partial [[buffer(0)]], device TopKItem* out [[buffer(1)]],
    device const uint* logits [[buffer(2)]],
    constant TopKParams& p [[buffer(3)]], uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint2 lists[8 * 32];
    threadgroup uint tiles[32];
    topk32_finish(partial, out, logits, p, lists, tiles, row, sg, lane, true, true);
}

// Grid (M, 1, 1), tg (32, 1, 1).
kernel void sample_top32_batch_gpu(
    device const TopKItem* top32 [[buffer(0)]], device int* out_tok [[buffer(1)]],
    device TopKItem* out_copy [[buffer(2)]], constant SampleTop32BatchParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.M) return;
    const uint tok = sample_top32_row(top32 + row * 32u, out_copy + row * 32u, p.inv_temp, p.top_p, p.min_p,
                                      p.u[row], p.top_k, p.vocab, lane);
    if (lane == 0u) out_tok[row] = int(tok);
}
