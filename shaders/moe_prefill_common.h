#pragma once
// moe_prefill.metal - prefill-oriented kernels: 32x64 tiled quantized GEMM, grouped (expert-sorted) MoE pipeline
// (M <= 512 rows, 256 experts, top-8) and a dense causal FlashAttention-style gated SDPA.
// All math is FP32; every weight read goes through load_u32_rem / load_bf16_rem (unaligned safetensors).
#include "qmm_common.h"

constant constexpr uint MP_HID = 2048;
constant constexpr uint MP_INTER = 512;
constant constexpr uint MP_NEXP = 256;
constant constexpr uint MP_TOPK = 8;
constant constexpr uint MP_GS_SHIFT = 6;  // routed experts: group size 64

// One quantized tensor (8-byte device pointers + residual byte offsets) = 40 bytes.
// Layout identical to MoeHost / HQT in engine.mm and MoeQT in moe.metal.
struct MoePQT {
    device const uint* w;
    device const uint* s;
    device const uint* b;
    uint w_rem;
    uint s_rem;
    uint b_rem;
    uint pad;
};

// 336 bytes, byte-for-byte MoeHost. t[0] router, t[1] sw_gate, t[2] sw_up, t[3] sw_down,
// t[4..6] sh_gate/up/down (unused here), t[7] sh_egate (8b / gs64, [1, 2048]).
struct MoePrefillParams {
    MoePQT t[8];
    uint M;
    uint max_tiles;
    uint p0;
    uint p1;
};

// Byte-exact copy of QsaParams (qsa.metal) - 176 bytes.
struct MoePrefillQsaParams {
    uint M;
    uint offset;
    uint cache_stride;
    uint num_blocks;
    uint first_new_block;
    uint sparse;
    uint score_stride;
    uint q_norm_rem;
    uint k_norm_rem;
    uint iq_norm_rem;
    uint ik_norm_rem;
    uint _pad;
    float inv_freq[32];
};

inline void mp_dequant_32_tg_f32(device const uint* w, uint w_rem,
                                 device const uint* s, uint s_rem,
                                 device const uint* b, uint b_rem,
                                 uint row_w, uint row_sb, uint col0,
                                 uint bits, uint gs_shift,
                                 threadgroup float* dst, uint dst_stride) {
    if (bits == 0u) {
        const uint wi = (row_w + col0) >> 1;
        for (uint i = 0; i < 16u; ++i) {
            const uint u = load_u32_rem(w, w_rem, wi + i);
            dst[(2u * i + 0u) * dst_stride] = bf16_to_float(ushort(u & 0xFFFFu));
            dst[(2u * i + 1u) * dst_stride] = bf16_to_float(ushort(u >> 16));
        }
        return;
    }
    const uint g = row_sb + (col0 >> gs_shift);
    const float sc = load_bf16_rem(s, s_rem, g);
    const float bi = load_bf16_rem(b, b_rem, g);
    if (bits == 3u) {
        const uint wi = row_w + (col0 >> 5) * 3u;
        const uint w0 = load_u32_rem(w, w_rem, wi);
        const uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        const uint w2 = load_u32_rem(w, w_rem, wi + 2u);
        for (uint i = 0; i < 10u; ++i) dst[i * dst_stride] = float((w0 >> (i * 3u)) & 7u) * sc + bi;
        dst[10u * dst_stride] = float(((w0 >> 30) & 3u) | ((w1 & 1u) << 2)) * sc + bi;
        for (uint i = 0; i < 10u; ++i) dst[(11u + i) * dst_stride] = float((w1 >> (1u + i * 3u)) & 7u) * sc + bi;
        dst[21u * dst_stride] = float(((w1 >> 31) & 1u) | ((w2 & 3u) << 1)) * sc + bi;
        for (uint i = 0; i < 10u; ++i) dst[(22u + i) * dst_stride] = float((w2 >> (2u + i * 3u)) & 7u) * sc + bi;
    } else if (bits == 4u) {
        const uint wi = row_w + (col0 >> 3);
        for (uint c = 0; c < 4u; ++c) {
            const uint packed = load_u32_rem(w, w_rem, wi + c);
            for (uint i = 0; i < 8u; ++i) {
                dst[(c * 8u + i) * dst_stride] = float((packed >> (i * 4u)) & 0xFu) * sc + bi;
            }
        }
    } else if (bits == 5u) {
        const uint wi = row_w + (col0 >> 5) * 5u;
        const uint buf[5] = {
            load_u32_rem(w, w_rem, wi),
            load_u32_rem(w, w_rem, wi + 1u),
            load_u32_rem(w, w_rem, wi + 2u),
            load_u32_rem(w, w_rem, wi + 3u),
            load_u32_rem(w, w_rem, wi + 4u)
        };
        for (uint i = 0; i < 32u; ++i) {
            const uint bp = i * 5u;
            const uint bi_w = bp >> 5;
            const uint bo = bp & 31u;
            uint v = buf[bi_w] >> bo;
            if (bo > 27u) v |= buf[bi_w + 1u] << (32u - bo);
            dst[i * dst_stride] = float(v & 0x1Fu) * sc + bi;
        }
    } else if (bits == 6u) {
        const uint wi = row_w + (col0 >> 4) * 3u;
        for (uint h = 0; h < 2u; ++h) {
            const uint w0 = load_u32_rem(w, w_rem, wi + h * 3u);
            const uint w1 = load_u32_rem(w, w_rem, wi + h * 3u + 1u);
            const uint w2 = load_u32_rem(w, w_rem, wi + h * 3u + 2u);
            const uint base_i = h * 16u;
            for (uint i = 0; i < 5u; ++i) dst[(base_i + i) * dst_stride] = float((w0 >> (i * 6u)) & 0x3Fu) * sc + bi;
            dst[(base_i + 5u) * dst_stride] = float(((w0 >> 30) & 3u) | ((w1 & 0xFu) << 2)) * sc + bi;
            for (uint i = 0; i < 4u; ++i) dst[(base_i + 6u + i) * dst_stride] = float((w1 >> (4u + i * 6u)) & 0x3Fu) * sc + bi;
            dst[(base_i + 10u) * dst_stride] = float(((w1 >> 28) & 0xFu) | ((w2 & 3u) << 4)) * sc + bi;
            for (uint i = 0; i < 5u; ++i) dst[(base_i + 11u + i) * dst_stride] = float((w2 >> (2u + i * 6u)) & 0x3Fu) * sc + bi;
        }
    } else {
        const uint wi = row_w + (col0 >> 2);
        for (uint c = 0; c < 8u; ++c) {
            const float4 v = dequant_8b_4(load_u32_rem(w, w_rem, wi + c), sc, bi);
            dst[(c * 4u + 0u) * dst_stride] = v.x;
            dst[(c * 4u + 1u) * dst_stride] = v.y;
            dst[(c * 4u + 2u) * dst_stride] = v.z;
            dst[(c * 4u + 3u) * dst_stride] = v.w;
        }
    }
}

// Legacy 8/16-element helper kept for routed MoE until Step 3 replaces it.
inline void mp_dequant_run(device const uint* w, uint w_rem,
                           device const uint* s, uint s_rem,
                           device const uint* b, uint b_rem,
                           uint row_w, uint row_sb, uint col0,
                           uint bits, uint gs_shift, uint count,
                           thread float* out) {
    if (bits == 0u) {
        for (uint i = 0; i < count; ++i) out[i] = load_bf16_rem(w, w_rem, row_w + col0 + i);
        return;
    }
    const uint g = row_sb + (col0 >> gs_shift);
    const float sc = load_bf16_rem(s, s_rem, g);
    const float bi = load_bf16_rem(b, b_rem, g);
    if (bits == 4u) {
        const uint wi = row_w + (col0 >> 3);
        for (uint c = 0; c < (count >> 3); ++c) {
            dequant_4b_8(load_u32_rem(w, w_rem, wi + c), sc, bi, &out[c * 8u]);
        }
        return;
    }
    if (bits == 8u) {
        const uint wi = row_w + (col0 >> 2);
        for (uint c = 0; c < (count >> 2); ++c) {
            float4 v = dequant_8b_4(load_u32_rem(w, w_rem, wi + c), sc, bi);
            out[c * 4u + 0u] = v.x;
            out[c * 4u + 1u] = v.y;
            out[c * 4u + 2u] = v.z;
            out[c * 4u + 3u] = v.w;
        }
        return;
    }
    const uint mask = (1u << bits) - 1u;
    for (uint i = 0; i < count; ++i) {
        const uint bit_pos = (col0 + i) * bits;
        const uint wi = row_w + (bit_pos >> 5);
        const uint bo = bit_pos & 31u;
        uint val = load_u32_rem(w, w_rem, wi) >> bo;
        if (bo + bits > 32u) {
            val |= load_u32_rem(w, w_rem, wi + 1u) << (32u - bo);
        }
        out[i] = float(val & mask) * sc + bi;
    }
}

template <uint BITS>
inline void mp_dequant_8_tg_f32(device const uint* w, uint w_rem,
                                device const uint* s, uint s_rem,
                                device const uint* b, uint b_rem,
                                uint row_w, uint row_sb, uint col0,
                                uint gs_shift,
                                threadgroup float* dst) {
    if (BITS == 0u) {
        const uint wi = (row_w + col0) >> 1;
        for (uint i = 0; i < 4u; ++i) {
            const uint u = load_u32_rem(w, w_rem, wi + i);
            dst[2u * i + 0u] = bf16_to_float(ushort(u & 0xFFFFu));
            dst[2u * i + 1u] = bf16_to_float(ushort(u >> 16));
        }
        return;
    }
    const uint g = row_sb + (col0 >> gs_shift);
    const float sc = load_bf16_rem(s, s_rem, g);
    const float bi = load_bf16_rem(b, b_rem, g);
    if (BITS == 4u) {
        const uint packed = load_u32_rem(w, w_rem, row_w + (col0 >> 3));
        for (uint i = 0; i < 8u; ++i) {
            dst[i] = float((packed >> (i * 4u)) & 0xFu) * sc + bi;
        }
    } else if (BITS == 5u) {
        const uint q = (col0 >> 3) & 3u;
        const uint wi = row_w + (col0 >> 5) * 5u + q;
        const uint base_bit = q * 8u;
        const uint w0 = load_u32_rem(w, w_rem, wi);
        const uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        for (uint i = 0; i < 8u; ++i) {
            const uint bp = base_bit + i * 5u;
            const uint bo = bp & 31u;
            uint v = (bp < 32u) ? (w0 >> bo) : (w1 >> bo);
            if (bp < 32u && bo > 27u) v |= w1 << (32u - bo);
            dst[i] = float(v & 0x1Fu) * sc + bi;
        }
    } else if (BITS == 6u) {
        const uint h8 = (col0 >> 3) & 1u;
        const uint wi = row_w + (col0 >> 4) * 3u + h8;
        const uint base_bit = h8 ? 16u : 0u;
        const uint w0 = load_u32_rem(w, w_rem, wi);
        const uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        for (uint i = 0; i < 8u; ++i) {
            const uint bp = base_bit + i * 6u;
            const uint bo = bp & 31u;
            uint v = (bp < 32u) ? (w0 >> bo) : (w1 >> bo);
            if (bp < 32u && bo > 26u) v |= w1 << (32u - bo);
            dst[i] = float(v & 0x3Fu) * sc + bi;
        }
    } else {
        const uint wi = row_w + (col0 >> 2);
        for (uint c = 0; c < 2u; ++c) {
            const float4 v = dequant_8b_4(load_u32_rem(w, w_rem, wi + c), sc, bi);
            dst[c * 4u + 0u] = v.x;
            dst[c * 4u + 1u] = v.y;
            dst[c * 4u + 2u] = v.z;
            dst[c * 4u + 3u] = v.w;
        }
    }
}

template <uint BITS>
inline void mp_dequant_16_tg_f32(device const uint* w, uint w_rem,
                                 device const uint* s, uint s_rem,
                                 device const uint* b, uint b_rem,
                                 uint row_w, uint row_sb, uint col0,
                                 uint gs_shift,
                                 threadgroup float* dst) {
    if (BITS == 0u) {
        const uint wi = (row_w + col0) >> 1;
        for (uint i = 0; i < 8u; ++i) {
            const uint u = load_u32_rem(w, w_rem, wi + i);
            dst[2u * i + 0u] = bf16_to_float(ushort(u & 0xFFFFu));
            dst[2u * i + 1u] = bf16_to_float(ushort(u >> 16));
        }
        return;
    }
    const uint g = row_sb + (col0 >> gs_shift);
    const float sc = load_bf16_rem(s, s_rem, g);
    const float bi = load_bf16_rem(b, b_rem, g);
    if (BITS == 3u) {
        const uint k_half = (col0 >> 4) & 1u;
        const uint wi = row_w + (col0 >> 5) * 3u + k_half;
        const uint base_bit = k_half ? 16u : 0u;
        const uint w0 = load_u32_rem(w, w_rem, wi);
        const uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        for (uint i = 0; i < 16u; ++i) {
            const uint bp = base_bit + i * 3u;
            const uint bo = bp & 31u;
            uint v = (bp < 32u) ? (w0 >> bo) : (w1 >> bo);
            if (bp < 32u && bo > 29u) v |= w1 << (32u - bo);
            dst[i] = float(v & 7u) * sc + bi;
        }
    } else if (BITS == 4u) {
        const uint wi = row_w + (col0 >> 3);
        const uint w0 = load_u32_rem(w, w_rem, wi);
        const uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        for (uint i = 0; i < 8u; ++i) dst[i] = float((w0 >> (i * 4u)) & 0xFu) * sc + bi;
        for (uint i = 0; i < 8u; ++i) dst[8u + i] = float((w1 >> (i * 4u)) & 0xFu) * sc + bi;
    } else if (BITS == 5u) {
        const uint k_half = (col0 >> 4) & 1u;
        const uint wi = row_w + (col0 >> 5) * 5u + k_half * 2u;
        const uint base_bit = k_half ? 16u : 0u;
        const uint buf[3] = {
            load_u32_rem(w, w_rem, wi),
            load_u32_rem(w, w_rem, wi + 1u),
            load_u32_rem(w, w_rem, wi + 2u)
        };
        for (uint i = 0; i < 16u; ++i) {
            const uint bp = base_bit + i * 5u;
            const uint bi_w = bp >> 5;
            const uint bo = bp & 31u;
            uint v = buf[bi_w] >> bo;
            if (bo > 27u) v |= buf[bi_w + 1u] << (32u - bo);
            dst[i] = float(v & 0x1Fu) * sc + bi;
        }
    } else if (BITS == 6u) {
        const uint wi = row_w + (col0 >> 4) * 3u;
        const uint w0 = load_u32_rem(w, w_rem, wi);
        const uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        const uint w2 = load_u32_rem(w, w_rem, wi + 2u);
        for (uint i = 0; i < 5u; ++i) dst[i] = float((w0 >> (i * 6u)) & 0x3Fu) * sc + bi;
        dst[5] = float(((w0 >> 30) & 3u) | ((w1 & 0xFu) << 2)) * sc + bi;
        for (uint i = 0; i < 4u; ++i) dst[6u + i] = float((w1 >> (4u + i * 6u)) & 0x3Fu) * sc + bi;
        dst[10] = float(((w1 >> 28) & 0xFu) | ((w2 & 3u) << 4)) * sc + bi;
        for (uint i = 0; i < 5u; ++i) dst[11u + i] = float((w2 >> (2u + i * 6u)) & 0x3Fu) * sc + bi;
    } else {
        const uint wi = row_w + (col0 >> 2);
        for (uint c = 0; c < 4u; ++c) {
            const float4 v = dequant_8b_4(load_u32_rem(w, w_rem, wi + c), sc, bi);
            dst[c * 4u + 0u] = v.x;
            dst[c * 4u + 1u] = v.y;
            dst[c * 4u + 2u] = v.z;
            dst[c * 4u + 3u] = v.w;
        }
    }
}

template <uint N>
inline void mp_load_u32_window(device const uint* w, uint w_rem, uint wi, thread uint* out) {
    if (w_rem == 0u) {
        for (uint i = 0; i < N; ++i) out[i] = w[wi + i];
    } else {
        const uint sh = w_rem * 8u;
        const uint rsh = 32u - sh;
        uint cur = w[wi];
        for (uint i = 0; i < N; ++i) {
            const uint nxt = w[wi + i + 1u];
            out[i] = (cur >> sh) | (nxt << rsh);
            cur = nxt;
        }
    }
}

template <uint BITS>
inline void mp_dequant_32_tg_bf16(device const uint* w, uint w_rem,
                                    device const uint* s, uint s_rem,
                                    device const uint* b, uint b_rem,
                                    uint row_w, uint row_sb, uint col0,
                                    uint gs_shift,
                                    threadgroup bfloat* dst) {
    if (BITS == 0u) {
        uint uw[16];
        mp_load_u32_window<16u>(w, w_rem, (row_w + col0) >> 1, uw);
        for (uint i = 0; i < 8u; ++i) {
            const uint u0 = uw[2u * i];
            const uint u1 = uw[2u * i + 1u];
            *reinterpret_cast<threadgroup bfloat4*>(dst + i * 4u) = bfloat4(
                as_type<bfloat>(ushort(u0 & 0xFFFFu)),
                as_type<bfloat>(ushort(u0 >> 16)),
                as_type<bfloat>(ushort(u1 & 0xFFFFu)),
                as_type<bfloat>(ushort(u1 >> 16)));
        }
        return;
    }
    const uint g = row_sb + (col0 >> gs_shift);
    const float sc = load_bf16_rem(s, s_rem, g);
    const float bi = load_bf16_rem(b, b_rem, g);
    if (BITS == 3u) {
        uint uw[3];
        mp_load_u32_window<3u>(w, w_rem, row_w + (col0 >> 5) * 3u, uw);
        const uint w0 = uw[0];
        const uint w1 = uw[1];
        const uint w2 = uw[2];
        *reinterpret_cast<threadgroup bfloat4*>(dst +  0) = bfloat4(float4(float(w0 & 7u), float((w0 >> 3) & 7u), float((w0 >> 6) & 7u), float((w0 >> 9) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup bfloat4*>(dst +  4) = bfloat4(float4(float((w0 >> 12) & 7u), float((w0 >> 15) & 7u), float((w0 >> 18) & 7u), float((w0 >> 21) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup bfloat4*>(dst +  8) = bfloat4(float4(float((w0 >> 24) & 7u), float((w0 >> 27) & 7u), float(((w0 >> 30) & 3u) | ((w1 & 1u) << 2)), float((w1 >> 1) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup bfloat4*>(dst + 12) = bfloat4(float4(float((w1 >> 4) & 7u), float((w1 >> 7) & 7u), float((w1 >> 10) & 7u), float((w1 >> 13) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup bfloat4*>(dst + 16) = bfloat4(float4(float((w1 >> 16) & 7u), float((w1 >> 19) & 7u), float((w1 >> 22) & 7u), float((w1 >> 25) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup bfloat4*>(dst + 20) = bfloat4(float4(float((w1 >> 28) & 7u), float(((w1 >> 31) & 1u) | ((w2 & 3u) << 1)), float((w2 >> 2) & 7u), float((w2 >> 5) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup bfloat4*>(dst + 24) = bfloat4(float4(float((w2 >> 8) & 7u), float((w2 >> 11) & 7u), float((w2 >> 14) & 7u), float((w2 >> 17) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup bfloat4*>(dst + 28) = bfloat4(float4(float((w2 >> 20) & 7u), float((w2 >> 23) & 7u), float((w2 >> 26) & 7u), float((w2 >> 29) & 7u)) * sc + bi);
    } else if (BITS == 4u) {
        uint uw[4];
        mp_load_u32_window<4u>(w, w_rem, row_w + (col0 >> 3), uw);
        for (uint u = 0; u < 4u; ++u) {
            const uint p = uw[u];
            *reinterpret_cast<threadgroup bfloat4*>(dst + u * 8u + 0u) = bfloat4(float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u)) * sc + bi);
            *reinterpret_cast<threadgroup bfloat4*>(dst + u * 8u + 4u) = bfloat4(float4(float((p >> 16) & 15u), float((p >> 20) & 15u), float((p >> 24) & 15u), float((p >> 28) & 15u)) * sc + bi);
        }
    } else if (BITS == 5u) {
        uint buf[5];
        mp_load_u32_window<5u>(w, w_rem, row_w + (col0 >> 5) * 5u, buf);
        for (uint g4 = 0; g4 < 8u; ++g4) {
            uint qv[4];
            for (uint k = 0; k < 4u; ++k) {
                const uint bp = (g4 * 4u + k) * 5u;
                const uint bi_w = bp >> 5;
                const uint bo = bp & 31u;
                uint v = buf[bi_w] >> bo;
                if (bo > 27u) v |= buf[bi_w + 1u] << (32u - bo);
                qv[k] = v & 0x1Fu;
            }
            *reinterpret_cast<threadgroup bfloat4*>(dst + g4 * 4u) =
                bfloat4(float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3])) * sc + bi);
        }
    } else if (BITS == 6u) {
        uint uw[6];
        mp_load_u32_window<6u>(w, w_rem, row_w + (col0 >> 4) * 3u, uw);
        for (uint h = 0; h < 2u; ++h) {
            const uint w0 = uw[h * 3u + 0u];
            const uint w1 = uw[h * 3u + 1u];
            const uint w2 = uw[h * 3u + 2u];
            const uint bo = h * 16u;
            *reinterpret_cast<threadgroup bfloat4*>(dst + bo +  0u) = bfloat4(float4(float(w0 & 0x3Fu), float((w0 >> 6) & 0x3Fu), float((w0 >> 12) & 0x3Fu), float((w0 >> 18) & 0x3Fu)) * sc + bi);
            *reinterpret_cast<threadgroup bfloat4*>(dst + bo +  4u) = bfloat4(float4(float((w0 >> 24) & 0x3Fu), float(((w0 >> 30) & 3u) | ((w1 & 0xFu) << 2)), float((w1 >> 4) & 0x3Fu), float((w1 >> 10) & 0x3Fu)) * sc + bi);
            *reinterpret_cast<threadgroup bfloat4*>(dst + bo +  8u) = bfloat4(float4(float((w1 >> 16) & 0x3Fu), float((w1 >> 22) & 0x3Fu), float(((w1 >> 28) & 0xFu) | ((w2 & 3u) << 4)), float((w2 >> 2) & 0x3Fu)) * sc + bi);
            *reinterpret_cast<threadgroup bfloat4*>(dst + bo + 12u) = bfloat4(float4(float((w2 >> 8) & 0x3Fu), float((w2 >> 14) & 0x3Fu), float((w2 >> 20) & 0x3Fu), float((w2 >> 26) & 0x3Fu)) * sc + bi);
        }
    } else {
        uint uw[8];
        mp_load_u32_window<8u>(w, w_rem, row_w + (col0 >> 2), uw);
        for (uint c = 0; c < 8u; ++c) {
            *reinterpret_cast<threadgroup bfloat4*>(dst + c * 4u) =
                bfloat4(dequant_8b_4(uw[c], sc, bi));
        }
    }
}

template <uint BITS>
inline void mp_dequant_16_tg_bf16(device const uint* w, uint w_rem,
                                    device const uint* s, uint s_rem,
                                    device const uint* b, uint b_rem,
                                    uint row_w, uint row_sb, uint col0,
                                    uint gs_shift,
                                    threadgroup bfloat* dst) {
    if (BITS == 0u) {
        uint uw[8];
        mp_load_u32_window<8u>(w, w_rem, (row_w + col0) >> 1, uw);
        for (uint i = 0; i < 4u; ++i) {
            const uint u0 = uw[2u * i];
            const uint u1 = uw[2u * i + 1u];
            *reinterpret_cast<threadgroup bfloat4*>(dst + i * 4u) = bfloat4(
                as_type<bfloat>(ushort(u0 & 0xFFFFu)),
                as_type<bfloat>(ushort(u0 >> 16)),
                as_type<bfloat>(ushort(u1 & 0xFFFFu)),
                as_type<bfloat>(ushort(u1 >> 16)));
        }
        return;
    }
    const uint g = row_sb + (col0 >> gs_shift);
    const float sc = load_bf16_rem(s, s_rem, g);
    const float bi = load_bf16_rem(b, b_rem, g);
    if (BITS == 4u) {
        uint uw[2];
        mp_load_u32_window<2u>(w, w_rem, row_w + (col0 >> 3), uw);
        for (uint u = 0; u < 2u; ++u) {
            const uint p = uw[u];
            *reinterpret_cast<threadgroup bfloat4*>(dst + u * 8u + 0u) = bfloat4(float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u)) * sc + bi);
            *reinterpret_cast<threadgroup bfloat4*>(dst + u * 8u + 4u) = bfloat4(float4(float((p >> 16) & 15u), float((p >> 20) & 15u), float((p >> 24) & 15u), float((p >> 28) & 15u)) * sc + bi);
        }
    } else if (BITS == 5u) {
        const uint bit_start = col0 * 5u;
        const uint wi = row_w + (bit_start >> 5);
        const uint bo = bit_start & 31u;
        uint buf[3];
        mp_load_u32_window<3u>(w, w_rem, wi, buf);
        for (uint g4 = 0; g4 < 4u; ++g4) {
            uint qv[4];
            for (uint k = 0; k < 4u; ++k) {
                const uint bp = bo + (g4 * 4u + k) * 5u;
                const uint bi_w = bp >> 5;
                const uint b_off = bp & 31u;
                uint v = buf[bi_w] >> b_off;
                if (b_off > 27u) v |= buf[bi_w + 1u] << (32u - b_off);
                qv[k] = v & 0x1Fu;
            }
            *reinterpret_cast<threadgroup bfloat4*>(dst + g4 * 4u) =
                bfloat4(float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3])) * sc + bi);
        }
    } else if (BITS == 6u) {
        uint uw[3];
        mp_load_u32_window<3u>(w, w_rem, row_w + (col0 >> 4) * 3u, uw);
        const uint w0 = uw[0];
        const uint w1 = uw[1];
        const uint w2 = uw[2];
        *reinterpret_cast<threadgroup bfloat4*>(dst +  0u) = bfloat4(float4(float(w0 & 0x3Fu), float((w0 >> 6) & 0x3Fu), float((w0 >> 12) & 0x3Fu), float((w0 >> 18) & 0x3Fu)) * sc + bi);
        *reinterpret_cast<threadgroup bfloat4*>(dst +  4u) = bfloat4(float4(float((w0 >> 24) & 0x3Fu), float(((w0 >> 30) & 3u) | ((w1 & 0xFu) << 2)), float((w1 >> 4) & 0x3Fu), float((w1 >> 10) & 0x3Fu)) * sc + bi);
        *reinterpret_cast<threadgroup bfloat4*>(dst +  8u) = bfloat4(float4(float((w1 >> 16) & 0x3Fu), float((w1 >> 22) & 0x3Fu), float(((w1 >> 28) & 0xFu) | ((w2 & 3u) << 4)), float((w2 >> 2) & 0x3Fu)) * sc + bi);
        *reinterpret_cast<threadgroup bfloat4*>(dst + 12u) = bfloat4(float4(float((w2 >> 8) & 0x3Fu), float((w2 >> 14) & 0x3Fu), float((w2 >> 20) & 0x3Fu), float((w2 >> 26) & 0x3Fu)) * sc + bi);
    } else {
        uint uw[4];
        mp_load_u32_window<4u>(w, w_rem, row_w + (col0 >> 2), uw);
        for (uint c = 0; c < 4u; ++c) {
            *reinterpret_cast<threadgroup bfloat4*>(dst + c * 4u) =
                bfloat4(dequant_8b_4(uw[c], sc, bi));
        }
    }
}

template <uint BITS>
inline void mp_dequant_32_tg_f16(device const uint* w, uint w_rem,
                                   device const uint* s, uint s_rem,
                                   device const uint* b, uint b_rem,
                                   uint row_w, uint row_sb, uint col0,
                                   uint gs_shift,
                                   threadgroup half* dst) {
    if (BITS == 0u) {
        uint uw[16];
        mp_load_u32_window<16u>(w, w_rem, (row_w + col0) >> 1, uw);
        for (uint i = 0; i < 8u; ++i) {
            const uint u0 = uw[2u * i];
            const uint u1 = uw[2u * i + 1u];
            *reinterpret_cast<threadgroup half4*>(dst + i * 4u) = half4(
                half(float(as_type<bfloat>(ushort(u0 & 0xFFFFu)))),
                half(float(as_type<bfloat>(ushort(u0 >> 16)))),
                half(float(as_type<bfloat>(ushort(u1 & 0xFFFFu)))),
                half(float(as_type<bfloat>(ushort(u1 >> 16)))));
        }
        return;
    }
    const uint g = row_sb + (col0 >> gs_shift);
    const float sc = load_bf16_rem(s, s_rem, g);
    const float bi = load_bf16_rem(b, b_rem, g);
    if (BITS == 3u) {
        uint uw[3];
        mp_load_u32_window<3u>(w, w_rem, row_w + (col0 >> 5) * 3u, uw);
        const uint w0 = uw[0];
        const uint w1 = uw[1];
        const uint w2 = uw[2];
        *reinterpret_cast<threadgroup half4*>(dst +  0) = half4(float4(float(w0 & 7u), float((w0 >> 3) & 7u), float((w0 >> 6) & 7u), float((w0 >> 9) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup half4*>(dst +  4) = half4(float4(float((w0 >> 12) & 7u), float((w0 >> 15) & 7u), float((w0 >> 18) & 7u), float((w0 >> 21) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup half4*>(dst +  8) = half4(float4(float((w0 >> 24) & 7u), float((w0 >> 27) & 7u), float(((w0 >> 30) & 3u) | ((w1 & 1u) << 2)), float((w1 >> 1) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup half4*>(dst + 12) = half4(float4(float((w1 >> 4) & 7u), float((w1 >> 7) & 7u), float((w1 >> 10) & 7u), float((w1 >> 13) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup half4*>(dst + 16) = half4(float4(float((w1 >> 16) & 7u), float((w1 >> 19) & 7u), float((w1 >> 22) & 7u), float((w1 >> 25) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup half4*>(dst + 20) = half4(float4(float((w1 >> 28) & 7u), float(((w1 >> 31) & 1u) | ((w2 & 3u) << 1)), float((w2 >> 2) & 7u), float((w2 >> 5) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup half4*>(dst + 24) = half4(float4(float((w2 >> 8) & 7u), float((w2 >> 11) & 7u), float((w2 >> 14) & 7u), float((w2 >> 17) & 7u)) * sc + bi);
        *reinterpret_cast<threadgroup half4*>(dst + 28) = half4(float4(float((w2 >> 20) & 7u), float((w2 >> 23) & 7u), float((w2 >> 26) & 7u), float((w2 >> 29) & 7u)) * sc + bi);
    } else if (BITS == 4u) {
        uint uw[4];
        mp_load_u32_window<4u>(w, w_rem, row_w + (col0 >> 3), uw);
        for (uint u = 0; u < 4u; ++u) {
            const uint p = uw[u];
            *reinterpret_cast<threadgroup half4*>(dst + u * 8u + 0u) = half4(float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u)) * sc + bi);
            *reinterpret_cast<threadgroup half4*>(dst + u * 8u + 4u) = half4(float4(float((p >> 16) & 15u), float((p >> 20) & 15u), float((p >> 24) & 15u), float((p >> 28) & 15u)) * sc + bi);
        }
    } else if (BITS == 5u) {
        uint buf[5];
        mp_load_u32_window<5u>(w, w_rem, row_w + (col0 >> 5) * 5u, buf);
        for (uint g4 = 0; g4 < 8u; ++g4) {
            uint qv[4];
            for (uint k = 0; k < 4u; ++k) {
                const uint bp = (g4 * 4u + k) * 5u;
                const uint bi_w = bp >> 5;
                const uint bo = bp & 31u;
                uint v = buf[bi_w] >> bo;
                if (bo > 27u) v |= buf[bi_w + 1u] << (32u - bo);
                qv[k] = v & 0x1Fu;
            }
            *reinterpret_cast<threadgroup half4*>(dst + g4 * 4u) =
                half4(float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3])) * sc + bi);
        }
    } else if (BITS == 6u) {
        uint uw[6];
        mp_load_u32_window<6u>(w, w_rem, row_w + (col0 >> 4) * 3u, uw);
        for (uint h = 0; h < 2u; ++h) {
            const uint w0 = uw[h * 3u + 0u];
            const uint w1 = uw[h * 3u + 1u];
            const uint w2 = uw[h * 3u + 2u];
            const uint bo = h * 16u;
            *reinterpret_cast<threadgroup half4*>(dst + bo +  0u) = half4(float4(float(w0 & 0x3Fu), float((w0 >> 6) & 0x3Fu), float((w0 >> 12) & 0x3Fu), float((w0 >> 18) & 0x3Fu)) * sc + bi);
            *reinterpret_cast<threadgroup half4*>(dst + bo +  4u) = half4(float4(float((w0 >> 24) & 0x3Fu), float(((w0 >> 30) & 3u) | ((w1 & 0xFu) << 2)), float((w1 >> 4) & 0x3Fu), float((w1 >> 10) & 0x3Fu)) * sc + bi);
            *reinterpret_cast<threadgroup half4*>(dst + bo +  8u) = half4(float4(float((w1 >> 16) & 0x3Fu), float((w1 >> 22) & 0x3Fu), float(((w1 >> 28) & 0xFu) | ((w2 & 3u) << 4)), float((w2 >> 2) & 0x3Fu)) * sc + bi);
            *reinterpret_cast<threadgroup half4*>(dst + bo + 12u) = half4(float4(float((w2 >> 8) & 0x3Fu), float((w2 >> 14) & 0x3Fu), float((w2 >> 20) & 0x3Fu), float((w2 >> 26) & 0x3Fu)) * sc + bi);
        }
    } else {
        uint uw[8];
        mp_load_u32_window<8u>(w, w_rem, row_w + (col0 >> 2), uw);
        for (uint c = 0; c < 8u; ++c) {
            *reinterpret_cast<threadgroup half4*>(dst + c * 4u) =
                half4(dequant_8b_4(uw[c], sc, bi));
        }
    }
}

template <uint BITS>
inline void mp_dequant_16_tg_f16(device const uint* w, uint w_rem,
                                   device const uint* s, uint s_rem,
                                   device const uint* b, uint b_rem,
                                   uint row_w, uint row_sb, uint col0,
                                   uint gs_shift,
                                   threadgroup half* dst) {
    if (BITS == 0u) {
        uint uw[8];
        mp_load_u32_window<8u>(w, w_rem, (row_w + col0) >> 1, uw);
        for (uint i = 0; i < 4u; ++i) {
            const uint u0 = uw[2u * i];
            const uint u1 = uw[2u * i + 1u];
            *reinterpret_cast<threadgroup half4*>(dst + i * 4u) = half4(
                half(float(as_type<bfloat>(ushort(u0 & 0xFFFFu)))),
                half(float(as_type<bfloat>(ushort(u0 >> 16)))),
                half(float(as_type<bfloat>(ushort(u1 & 0xFFFFu)))),
                half(float(as_type<bfloat>(ushort(u1 >> 16)))));
        }
        return;
    }
    const uint g = row_sb + (col0 >> gs_shift);
    const float sc = load_bf16_rem(s, s_rem, g);
    const float bi = load_bf16_rem(b, b_rem, g);
    if (BITS == 3u) {
        const uint k_half = (col0 >> 4) & 1u;
        const uint wi = row_w + (col0 >> 5) * 3u + k_half;
        const uint base_bit = k_half ? 16u : 0u;
        uint uw[2];
        mp_load_u32_window<2u>(w, w_rem, wi, uw);
        const uint w0 = uw[0];
        const uint w1 = uw[1];
        for (uint g4 = 0; g4 < 4u; ++g4) {
            float qv[4];
            for (uint k = 0; k < 4u; ++k) {
                const uint bp = base_bit + (g4 * 4u + k) * 3u;
                const uint bo = bp & 31u;
                uint v = (bp < 32u) ? (w0 >> bo) : (w1 >> bo);
                if (bp < 32u && bo > 29u) v |= w1 << (32u - bo);
                qv[k] = float(v & 7u);
            }
            *reinterpret_cast<threadgroup half4*>(dst + g4 * 4u) =
                half4(float4(qv[0], qv[1], qv[2], qv[3]) * sc + bi);
        }
    } else if (BITS == 4u) {
        uint uw[2];
        mp_load_u32_window<2u>(w, w_rem, row_w + (col0 >> 3), uw);
        for (uint u = 0; u < 2u; ++u) {
            const uint p = uw[u];
            *reinterpret_cast<threadgroup half4*>(dst + u * 8u + 0u) = half4(float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u)) * sc + bi);
            *reinterpret_cast<threadgroup half4*>(dst + u * 8u + 4u) = half4(float4(float((p >> 16) & 15u), float((p >> 20) & 15u), float((p >> 24) & 15u), float((p >> 28) & 15u)) * sc + bi);
        }
    } else if (BITS == 5u) {
        const uint bit_start = col0 * 5u;
        const uint wi = row_w + (bit_start >> 5);
        const uint bo = bit_start & 31u;
        uint buf[3];
        mp_load_u32_window<3u>(w, w_rem, wi, buf);
        for (uint g4 = 0; g4 < 4u; ++g4) {
            uint qv[4];
            for (uint k = 0; k < 4u; ++k) {
                const uint bp = bo + (g4 * 4u + k) * 5u;
                const uint bi_w = bp >> 5;
                const uint b_off = bp & 31u;
                uint v = buf[bi_w] >> b_off;
                if (b_off > 27u) v |= buf[bi_w + 1u] << (32u - b_off);
                qv[k] = v & 0x1Fu;
            }
            *reinterpret_cast<threadgroup half4*>(dst + g4 * 4u) =
                half4(float4(float(qv[0]), float(qv[1]), float(qv[2]), float(qv[3])) * sc + bi);
        }
    } else if (BITS == 6u) {
        uint uw[3];
        mp_load_u32_window<3u>(w, w_rem, row_w + (col0 >> 4) * 3u, uw);
        const uint w0 = uw[0];
        const uint w1 = uw[1];
        const uint w2 = uw[2];
        *reinterpret_cast<threadgroup half4*>(dst +  0u) = half4(float4(float(w0 & 0x3Fu), float((w0 >> 6) & 0x3Fu), float((w0 >> 12) & 0x3Fu), float((w0 >> 18) & 0x3Fu)) * sc + bi);
        *reinterpret_cast<threadgroup half4*>(dst +  4u) = half4(float4(float((w0 >> 24) & 0x3Fu), float(((w0 >> 30) & 3u) | ((w1 & 0xFu) << 2)), float((w1 >> 4) & 0x3Fu), float((w1 >> 10) & 0x3Fu)) * sc + bi);
        *reinterpret_cast<threadgroup half4*>(dst +  8u) = half4(float4(float((w1 >> 16) & 0x3Fu), float((w1 >> 22) & 0x3Fu), float(((w1 >> 28) & 0xFu) | ((w2 & 3u) << 4)), float((w2 >> 2) & 0x3Fu)) * sc + bi);
        *reinterpret_cast<threadgroup half4*>(dst + 12u) = half4(float4(float((w2 >> 8) & 0x3Fu), float((w2 >> 14) & 0x3Fu), float((w2 >> 20) & 0x3Fu), float((w2 >> 26) & 0x3Fu)) * sc + bi);
    } else {
        uint uw[4];
        mp_load_u32_window<4u>(w, w_rem, row_w + (col0 >> 2), uw);
        for (uint c = 0; c < 4u; ++c) {
            *reinterpret_cast<threadgroup half4*>(dst + c * 4u) =
                half4(dequant_8b_4(uw[c], sc, bi));
        }
    }
}

template <uint BITS>
inline void mp_dequant_8_reg_f32(device const uint* w, uint w_rem,
                                 device const uint* s, uint s_rem,
                                 device const uint* b, uint b_rem,
                                 uint row_w, uint row_sb, uint col0,
                                 uint gs_shift,
                                 thread float4& o0, thread float4& o1) {
    const uint g = row_sb + (col0 >> gs_shift);
    const float sc = load_bf16_rem(s, s_rem, g);
    const float bi = load_bf16_rem(b, b_rem, g);
    if (BITS == 4u) {
        const uint packed = load_u32_rem(w, w_rem, row_w + (col0 >> 3));
        o0 = float4(float((packed >>  0) & 0xFu), float((packed >>  4) & 0xFu),
                    float((packed >>  8) & 0xFu), float((packed >> 12) & 0xFu)) * sc + bi;
        o1 = float4(float((packed >> 16) & 0xFu), float((packed >> 20) & 0xFu),
                    float((packed >> 24) & 0xFu), float((packed >> 28) & 0xFu)) * sc + bi;
    } else if (BITS == 5u) {
        const uint q = (col0 >> 3) & 3u;
        const uint wi = row_w + (col0 >> 5) * 5u + q;
        const uint base_bit = q * 8u;
        const uint w0 = load_u32_rem(w, w_rem, wi);
        const uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        float tmp[8];
        for (uint i = 0; i < 8u; ++i) {
            const uint bp = base_bit + i * 5u;
            const uint bo = bp & 31u;
            uint v = (bp < 32u) ? (w0 >> bo) : (w1 >> bo);
            if (bp < 32u && bo > 27u) v |= w1 << (32u - bo);
            tmp[i] = float(v & 0x1Fu) * sc + bi;
        }
        o0 = float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        o1 = float4(tmp[4], tmp[5], tmp[6], tmp[7]);
    } else if (BITS == 6u) {
        const uint h8 = (col0 >> 3) & 1u;
        const uint wi = row_w + (col0 >> 4) * 3u + h8;
        const uint base_bit = h8 ? 16u : 0u;
        const uint w0 = load_u32_rem(w, w_rem, wi);
        const uint w1 = load_u32_rem(w, w_rem, wi + 1u);
        float tmp[8];
        for (uint i = 0; i < 8u; ++i) {
            const uint bp = base_bit + i * 6u;
            const uint bo = bp & 31u;
            uint v = (bp < 32u) ? (w0 >> bo) : (w1 >> bo);
            if (bp < 32u && bo > 26u) v |= w1 << (32u - bo);
            tmp[i] = float(v & 0x3Fu) * sc + bi;
        }
        o0 = float4(tmp[0], tmp[1], tmp[2], tmp[3]);
        o1 = float4(tmp[4], tmp[5], tmp[6], tmp[7]);
    } else {
        const uint wi = row_w + (col0 >> 2);
        o0 = dequant_8b_4(load_u32_rem(w, w_rem, wi), sc, bi);
        o1 = dequant_8b_4(load_u32_rem(w, w_rem, wi + 1u), sc, bi);
    }
}

inline float mp_silu_fast(float v) { return v / (1.0f + exp(-v)); }

