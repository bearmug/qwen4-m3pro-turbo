// qmm_common.h - shared BF16, MLX affine bit-unpacking helpers, and host/GPU uniform structs.
#ifndef QWEN4_QMM_COMMON_H
#define QWEN4_QMM_COMMON_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define Q4_U32 uint
#else
#include <cstdint>
#define Q4_U32 uint32_t
#endif

struct QmmParams {
    Q4_U32 M;          // input rows
    Q4_U32 K;          // input features
    Q4_U32 N;          // output features
    Q4_U32 bits;       // 0 = BF16, else 3, 4, 5, 6, 8
    Q4_U32 gs_shift;   // log2(group_size): 5=32, 6=64, 7=128
    Q4_U32 w_rem;      // weight aligned_offset & 3 (0..3)
    Q4_U32 s_rem;      // scales aligned_offset & 3 (0..3)
    Q4_U32 b_rem;      // biases aligned_offset & 3 (0..3)
    Q4_U32 w_stride_u32; // uint32 words per row of W (for bits>0), or bf16 elems/row (bits==0)
    Q4_U32 s_stride_u16; // groups per row (= K >> gs_shift)
    Q4_U32 expert_offset_rows; // 0 for dense 2D matrix, else expert_id * N
    Q4_U32 _pad;
};

struct EmbedParams {
    Q4_U32 token_id;
    Q4_U32 K;          // hidden_size = 2048
    Q4_U32 bits;       // 8
    Q4_U32 gs_shift;   // 6
    Q4_U32 w_rem;
    Q4_U32 s_rem;
    Q4_U32 b_rem;
    Q4_U32 w_stride_u32; // 512
    Q4_U32 s_stride_u16; // 32
    Q4_U32 tile_hc;    // 0 -> [K], 1 -> tiled [4 * K]
};

#ifdef __METAL_VERSION__

inline float bf16_to_float(ushort v) {
    return as_type<float>(uint(v) << 16);
}

inline ushort float_to_bf16_rn(float f) {
    uint u = as_type<uint>(f);
    uint lsb = (u >> 16) & 1u;
    return ushort((u + 0x7FFFu + lsb) >> 16);
}

// Safely load a little-endian uint32 from a 4-byte-aligned base + byte_rem (0..3).
inline uint load_u32_rem(device const uint* base, uint byte_rem, uint idx) {
    if (byte_rem == 0u) return base[idx];
    uint sh = byte_rem * 8u;
    return (base[idx] >> sh) | (base[idx + 1u] << (32u - sh));
}

// Safely load a uint16 (BF16) from a 4-byte-aligned base + byte_rem (0..3).
inline ushort load_u16_rem(device const uint* base, uint byte_rem, uint idx) {
    device const uchar* b = reinterpret_cast<device const uchar*>(base) + byte_rem;
    if ((byte_rem & 1u) == 0u) {
        return reinterpret_cast<device const ushort*>(b)[idx];
    }
    uint off = idx * 2u;
    return ushort(b[off]) | (ushort(b[off + 1u]) << 8u);
}

inline float load_bf16_rem(device const uint* base, uint byte_rem, uint idx) {
    return bf16_to_float(load_u16_rem(base, byte_rem, idx));
}

inline float4 dequant_8b_4(uint packed, float s, float b) {
    float4 q = float4(
        float(packed & 0xFFu),
        float((packed >> 8) & 0xFFu),
        float((packed >> 16) & 0xFFu),
        float((packed >> 24) & 0xFFu)
    );
    return q * s + b;
}

inline void dequant_4b_8(uint packed, float s, float b, thread float* out) {
    for (uint i = 0; i < 8u; ++i) {
        uint q = (packed >> (i * 4u)) & 0xFu;
        out[i] = float(q) * s + b;
    }
}

inline void dequant_3b_32(uint w0, uint w1, uint w2, float s, float b, thread float* out) {
    for (uint i = 0; i < 10u; ++i) {
        out[i] = float((w0 >> (i * 3u)) & 7u) * s + b;
    }
    out[10] = float(((w0 >> 30) & 3u) | ((w1 & 1u) << 2)) * s + b;
    for (uint i = 0; i < 10u; ++i) {
        out[11u + i] = float((w1 >> (1u + i * 3u)) & 7u) * s + b;
    }
    out[21] = float(((w1 >> 31) & 1u) | ((w2 & 3u) << 1)) * s + b;
    for (uint i = 0; i < 10u; ++i) {
        out[22u + i] = float((w2 >> (2u + i * 3u)) & 7u) * s + b;
    }
}

inline void dequant_6b_16(uint w0, uint w1, uint w2, float s, float b, thread float* out) {
    for (uint i = 0; i < 5u; ++i) {
        out[i] = float((w0 >> (i * 6u)) & 0x3Fu) * s + b;
    }
    out[5] = float(((w0 >> 30) & 0x3u) | ((w1 & 0xFu) << 2)) * s + b;
    for (uint i = 0; i < 4u; ++i) {
        out[6u + i] = float((w1 >> (4u + i * 6u)) & 0x3Fu) * s + b;
    }
    out[10] = float(((w1 >> 28) & 0xFu) | ((w2 & 0x3u) << 4)) * s + b;
    for (uint i = 0; i < 5u; ++i) {
        out[11u + i] = float((w2 >> (2u + i * 6u)) & 0x3Fu) * s + b;
    }
}

inline void dequant_5b_32(uint w0, uint w1, uint w2, uint w3, uint w4, float s, float b, thread float* out) {
    uint buf[5] = {w0, w1, w2, w3, w4};
    for (uint i = 0; i < 32u; ++i) {
        uint bp = i * 5u;
        uint wi = bp >> 5;
        uint bo = bp & 31u;
        uint v = buf[wi] >> bo;
        if (bo > 27u) {
            v |= buf[wi + 1u] << (32u - bo);
        }
        out[i] = float(v & 0x1Fu) * s + b;
    }
}

inline float dequant_affine_elem_rem(
    device const uint* w_base,
    uint w_rem,
    device const uint* s_base,
    uint s_rem,
    device const uint* b_base,
    uint b_rem,
    uint row_u32_base,
    uint row_sb_base,
    uint col,
    uint bits,
    uint gs_shift
) {
    uint bit_pos = col * bits;
    uint wi = row_u32_base + (bit_pos >> 5);
    uint bo = bit_pos & 31u;
    uint val = load_u32_rem(w_base, w_rem, wi) >> bo;
    if (bo + bits > 32u) {
        val |= load_u32_rem(w_base, w_rem, wi + 1u) << (32u - bo);
    }
    val &= ((1u << bits) - 1u);
    uint g_idx = row_sb_base + (col >> gs_shift);
    float s = load_bf16_rem(s_base, s_rem, g_idx);
    float b = load_bf16_rem(b_base, b_rem, g_idx);
    return float(val) * s + b;
}

#endif  // __METAL_VERSION__
#endif  // QWEN4_QMM_COMMON_H
