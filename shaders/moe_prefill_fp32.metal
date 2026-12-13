#include "moe_prefill_common.h"

// ---------------------------------------------------------------------------------------------
// 1. Dense tiled GEMM for prefill: y[M,N] = x[M,K] * W[N,K]^T.
//    BM=32, BN=64, BK=32, 128 threads, FP32 MMA, zero register spill, contiguous Bs[n][k].
//    Grid ((N+63)/64, (M+31)/32, 1), tg (128,1,1). K must be a multiple of 32.
// ---------------------------------------------------------------------------------------------
kernel void qmm_gemm_prefill(
    device const float* x           [[buffer(0)]],
    device const uint* w            [[buffer(1)]],
    device const uint* scales       [[buffer(2)]],
    device const uint* biases       [[buffer(3)]],
    device float* y                 [[buffer(4)]],
    constant QmmParams& p           [[buffer(5)]],
    uint3 tg_pos                    [[threadgroup_position_in_grid]],
    uint t                          [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]])
{
    threadgroup float As[32][33];
    threadgroup float Bs[64][33];   // [n][k] contiguous dequant writes; reused as Cs[32][65] in epilogue

    const uint n0 = tg_pos.x * 64u;
    const uint m0 = tg_pos.y * 32u;
    const uint K = p.K;
    const uint sg_r = sg >> 1;      // 0..1 -> 16 rows
    const uint sg_c = sg & 1u;      // 0..1 -> 32 cols

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint gn = n0 + t;
    const bool b_valid = (t < 64u) && (gn < p.N);
    const uint row = p.expert_offset_rows + gn;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;

    for (uint k0 = 0; k0 < K; k0 += 32u) {
        for (uint i = 0; i < 2u; ++i) {
            uint idx4 = t + i * 128u;   // 256 float4s -> 32 x 32
            uint r = idx4 >> 3;
            uint c = (idx4 & 7u) * 4u;
            uint gm = m0 + r;
            float4 fv = (gm < p.M) ? *reinterpret_cast<device const float4*>(x + gm * K + k0 + c) : float4(0.0f);
            As[r][c + 0u] = fv.x;
            As[r][c + 1u] = fv.y;
            As[r][c + 2u] = fv.z;
            As[r][c + 3u] = fv.w;
        }
        if (t < 64u) {
            if (b_valid) {
                mp_dequant_32_tg_f32(w, p.w_rem, scales, p.s_rem, biases, p.b_rem, row_w, row_s, k0,
                                     p.bits, p.gs_shift, &Bs[t][0], 1u);
            } else {
                for (uint i = 0; i < 32u; ++i) Bs[t][i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sk = 0; sk < 32u; sk += 8u) {
            simdgroup_float8x8 a_f[2], b_f[4];
            for (uint i = 0; i < 2u; ++i) {
                simdgroup_load(a_f[i], &As[sg_r * 16u + i * 8u][sk], 33u, ulong2(0, 0), false);
            }
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(b_f[j], &Bs[sg_c * 32u + j * 8u][sk], 33u, ulong2(0, 0), true);
            }
            for (uint i = 0; i < 2u; ++i) {
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_f[i], b_f[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs = &Bs[0][0];  // [32][65] = 2080 floats <= 64*33 = 2112 floats
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(acc[i][j], Cs + (sg_r * 16u + i * 8u) * 65u + sg_c * 32u + j * 8u, 65u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < 16u; ++i) {
        uint idx = t + i * 128u;
        uint r = idx >> 6;
        uint c = idx & 63u;
        uint gm = m0 + r;
        uint gc = n0 + c;
        if (gm < p.M && gc < p.N) {
            y[gm * p.N + gc] = Cs[r * 65u + c];
        }
    }
}

// BM=32, BN=64, BK=32, 128 threads (4 SGs), pure FP32 MMA, M-major grid (12.375 KiB TG -> occupancy 2).
// Grid ((M+31)/32, (N+63)/64, 1), tg (128,1,1).
template <uint BITS>
inline void qmm_gemm_prefill_body(
    device const float* x,
    device const uint* w,
    device const uint* scales,
    device const uint* biases,
    device float* y,
    constant QmmParams& p,
    threadgroup float* As,   // [32 * 33]
    threadgroup float* Bs,   // [64 * 33], reused as Cs[32 * 65]
    uint3 tg_pos,
    uint t,
    uint sg)
{
    const uint m0 = tg_pos.x * 32u;
    const uint n0 = tg_pos.y * 64u;
    const uint K = p.K;
    const uint sg_r = sg >> 1;      // 0..1 -> 16 rows each
    const uint sg_c = sg & 1u;      // 0..1 -> 32 cols each

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint bn = t >> 1;         // 0..63
    const uint k_half = t & 1u;     // 0..1 -> 16 columns each
    const uint gn = n0 + bn;
    const bool b_valid = (gn < p.N);
    const uint row = p.expert_offset_rows + gn;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;

    for (uint k0 = 0; k0 < K; k0 += 32u) {
        for (uint i = 0; i < 2u; ++i) {
            const uint idx4 = t + i * 128u;   // 256 float4s -> 32 x 32
            const uint r = idx4 >> 3;
            const uint c = (idx4 & 7u) * 4u;
            const uint gm = m0 + r;
            const float4 fv = (gm < p.M) ? *reinterpret_cast<device const float4*>(x + gm * K + k0 + c) : float4(0.0f);
            As[r * 33u + c + 0u] = fv.x;
            As[r * 33u + c + 1u] = fv.y;
            As[r * 33u + c + 2u] = fv.z;
            As[r * 33u + c + 3u] = fv.w;
        }
        if (b_valid) {
            mp_dequant_16_tg_f32<BITS>(w, p.w_rem, scales, p.s_rem, biases, p.b_rem,
                                       row_w, row_s, k0 + k_half * 16u, p.gs_shift, &Bs[bn * 33u + k_half * 16u]);
        } else {
            for (uint i = 0; i < 16u; ++i) Bs[bn * 33u + k_half * 16u + i] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sk = 0; sk < 32u; sk += 8u) {
            simdgroup_float8x8 a_f[2], b_f[4];
            for (uint i = 0; i < 2u; ++i) {
                simdgroup_load(a_f[i], &As[(sg_r * 16u + i * 8u) * 33u + sk], 33u, ulong2(0, 0), false);
            }
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(b_f[j], &Bs[(sg_c * 32u + j * 8u) * 33u + sk], 33u, ulong2(0, 0), true);
            }
            for (uint i = 0; i < 2u; ++i) {
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_f[i], b_f[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs = Bs;     // [32][65] = 2080 floats <= 64 * 33 = 2112 floats
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(acc[i][j], Cs + (sg_r * 16u + i * 8u) * 65u + sg_c * 32u + j * 8u, 65u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((p.N & 3u) == 0u) {
        for (uint i = 0; i < 4u; ++i) {
            const uint idx4 = t + i * 128u;
            const uint r = idx4 >> 4;
            const uint c = (idx4 & 15u) * 4u;
            const uint gm = m0 + r;
            const uint gc = n0 + c;
            if (gm < p.M && gc < p.N) {
                *reinterpret_cast<device float4*>(y + gm * p.N + gc) =
                    float4(Cs[r * 65u + c + 0u], Cs[r * 65u + c + 1u],
                           Cs[r * 65u + c + 2u], Cs[r * 65u + c + 3u]);
            }
        }
    } else {
        for (uint i = 0; i < 16u; ++i) {
            const uint idx = t + i * 128u;
            const uint r = idx >> 6;
            const uint c = idx & 63u;
            const uint gm = m0 + r;
            const uint gc = n0 + c;
            if (gm < p.M && gc < p.N) y[gm * p.N + gc] = Cs[r * 65u + c];
        }
    }
}

kernel void qmm_gemm_prefill_q0(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bs[64 * 33];
    qmm_gemm_prefill_body<0u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_q4(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bs[64 * 33];
    qmm_gemm_prefill_body<4u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_q5(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bs[64 * 33];
    qmm_gemm_prefill_body<5u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_q6(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bs[64 * 33];
    qmm_gemm_prefill_body<6u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_q8(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bs[64 * 33];
    qmm_gemm_prefill_body<8u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

// ---------------------------------------------------------------------------------------------
// 3. routed gate+up + SwiGLU per tile of <=32 sorted rows of one expert.
//    BM=32, BN=32, BK=32, 128 threads (4 SGs), pure FP32 MMA, 12.375 KiB TG (occupancy 2).
//    Grid (16, tt, 1) via indirect buffer, tg (128,1,1). act[(s0 + r) * 512 + n].
// ---------------------------------------------------------------------------------------------
template <uint BITS>
inline void mp_gate_up_body(device const float* x,
                            device const ushort* tile_expert,
                            device const uint* tile_m0,
                            device const ushort* tile_m_len,
                            device const uint* total_tiles,
                            device const uint* expert_offsets,
                            device const ushort* sorted_tok,
                            device float* act,
                            constant MoePrefillParams& p,
                            threadgroup float* As,   // [32 * 33]
                            threadgroup float* Bg,   // [32 * 33], reused as Cg [32 * 33]
                            threadgroup float* Bu,   // [32 * 33], reused as Cu [32 * 33]
                            uint2 tg, uint t, uint sg) {
    const uint tidx = tg.y;
    if (tidx >= total_tiles[0]) return;
    const uint e = tile_expert[tidx];
    const uint s0 = expert_offsets[e] + tile_m0[tidx];
    const uint m_len = tile_m_len[tidx];
    const uint n0 = tg.x * 32u;
    const uint sg_r = sg >> 1;   // 0..1 -> 16 rows each
    const uint sg_c = sg & 1u;   // 0..1 -> 16 cols each
    const bool row0_active = (sg_r * 16u < m_len);
    const bool row1_active = (sg_r * 16u + 8u < m_len);

    simdgroup_float8x8 acc_g[2][2], acc_u[2][2];
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint is_up = t >> 6;         // 0..63 -> gate, 64..127 -> up
    const uint bn = (t >> 1) & 31u;    // 0..31
    const uint k_half = t & 1u;        // 0..1 -> 16 cols each
    const uint row = e * MP_INTER + n0 + bn;
    const uint row_w = row * (64u * BITS);
    const uint row_s = row * 32u;
    device const uint* wb = is_up ? p.t[2].w : p.t[1].w;
    device const uint* sb = is_up ? p.t[2].s : p.t[1].s;
    device const uint* bb = is_up ? p.t[2].b : p.t[1].b;
    const uint w_rem = is_up ? p.t[2].w_rem : p.t[1].w_rem;
    const uint s_rem = is_up ? p.t[2].s_rem : p.t[1].s_rem;
    const uint b_rem = is_up ? p.t[2].b_rem : p.t[1].b_rem;
    threadgroup float* B_dst = (is_up ? Bu : Bg) + bn * 33u + k_half * 16u;

    uint a_tok[2];
    bool a_valid[2];
    for (uint i = 0; i < 2u; ++i) {
        const uint ar = (t + i * 128u) >> 3;
        a_valid[i] = (ar < m_len);
        a_tok[i] = a_valid[i] ? uint(sorted_tok[s0 + ar]) : 0u;
    }

    for (uint k0 = 0; k0 < MP_HID; k0 += 32u) {
        for (uint i = 0; i < 2u; ++i) {
            const uint idx4 = t + i * 128u;
            const uint r = idx4 >> 3;
            const uint c = (idx4 & 7u) * 4u;
            const float4 fv = a_valid[i]
                ? *reinterpret_cast<device const float4*>(x + a_tok[i] * MP_HID + k0 + c)
                : float4(0.0f);
            As[r * 33u + c + 0u] = fv.x;
            As[r * 33u + c + 1u] = fv.y;
            As[r * 33u + c + 2u] = fv.z;
            As[r * 33u + c + 3u] = fv.w;
        }

        mp_dequant_16_tg_f32<BITS>(wb, w_rem, sb, s_rem, bb, b_rem, row_w, row_s, k0 + k_half * 16u, MP_GS_SHIFT, B_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0_active) {
            for (uint sk = 0; sk < 32u; sk += 8u) {
                simdgroup_float8x8 a_f0, a_f1;
                simdgroup_load(a_f0, As + (sg_r * 16u) * 33u + sk, 33u, ulong2(0, 0), false);
                if (row1_active) {
                    simdgroup_load(a_f1, As + (sg_r * 16u + 8u) * 33u + sk, 33u, ulong2(0, 0), false);
                }
                for (uint j = 0; j < 2u; ++j) {
                    simdgroup_float8x8 bg_f, bu_f;
                    const uint row_b = (sg_c * 16u + j * 8u) * 33u + sk;
                    simdgroup_load(bg_f, Bg + row_b, 33u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_g[0][j], a_f0, bg_f, acc_g[0][j]);
                    if (row1_active) simdgroup_multiply_accumulate(acc_g[1][j], a_f1, bg_f, acc_g[1][j]);
                    simdgroup_load(bu_f, Bu + row_b, 33u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_u[0][j], a_f0, bu_f, acc_u[0][j]);
                    if (row1_active) simdgroup_multiply_accumulate(acc_u[1][j], a_f1, bu_f, acc_u[1][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0_active) {
        for (uint j = 0; j < 2u; ++j) {
            const uint off_c = (sg_r * 16u) * 33u + sg_c * 16u + j * 8u;
            simdgroup_store(acc_g[0][j], Bg + off_c, 33u);
            simdgroup_store(acc_u[0][j], Bu + off_c, 33u);
        }
    }
    if (row1_active) {
        for (uint j = 0; j < 2u; ++j) {
            const uint off_c = (sg_r * 16u + 8u) * 33u + sg_c * 16u + j * 8u;
            simdgroup_store(acc_g[1][j], Bg + off_c, 33u);
            simdgroup_store(acc_u[1][j], Bu + off_c, 33u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 2u; ++i) {
        const uint idx4 = t + i * 128u;
        const uint r = idx4 >> 3;
        const uint c = (idx4 & 7u) * 4u;
        if (r < m_len) {
            const float4 v = float4(Bg[r * 33u + c + 0u], Bg[r * 33u + c + 1u],
                                    Bg[r * 33u + c + 2u], Bg[r * 33u + c + 3u]);
            const float4 u = float4(Bu[r * 33u + c + 0u], Bu[r * 33u + c + 1u],
                                    Bu[r * 33u + c + 2u], Bu[r * 33u + c + 3u]);
            *reinterpret_cast<device float4*>(act + (s0 + r) * MP_INTER + n0 + c) =
                (v / (1.0f + precise::exp(-v))) * u;
        }
    }
}

kernel void moe_prefill_gate_up_swiglu_q3(device const float* x           [[buffer(0)]],
                                          device const ushort* tile_expert [[buffer(1)]],
                                          device const uint* tile_m0       [[buffer(2)]],
                                          device const ushort* tile_m_len  [[buffer(3)]],
                                          device const uint* total_tiles   [[buffer(4)]],
                                          device const uint* expert_offsets [[buffer(5)]],
                                          device const ushort* sorted_tok  [[buffer(6)]],
                                          device float* m_act_sorted       [[buffer(7)]],
                                          constant MoePrefillParams& p     [[buffer(8)]],
                                          uint2 tg [[threadgroup_position_in_grid]],
                                          uint t   [[thread_index_in_threadgroup]],
                                          uint sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bg[32 * 33];
    threadgroup float Bu[32 * 33];
    mp_gate_up_body<3u>(x, tile_expert, tile_m0, tile_m_len, total_tiles, expert_offsets, sorted_tok,
                        m_act_sorted, p, As, Bg, Bu, tg, t, sg);
}

kernel void moe_prefill_gate_up_swiglu_q4(device const float* x           [[buffer(0)]],
                                          device const ushort* tile_expert [[buffer(1)]],
                                          device const uint* tile_m0       [[buffer(2)]],
                                          device const ushort* tile_m_len  [[buffer(3)]],
                                          device const uint* total_tiles   [[buffer(4)]],
                                          device const uint* expert_offsets [[buffer(5)]],
                                          device const ushort* sorted_tok  [[buffer(6)]],
                                          device float* m_act_sorted       [[buffer(7)]],
                                          constant MoePrefillParams& p     [[buffer(8)]],
                                          uint2 tg [[threadgroup_position_in_grid]],
                                          uint t   [[thread_index_in_threadgroup]],
                                          uint sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bg[32 * 33];
    threadgroup float Bu[32 * 33];
    mp_gate_up_body<4u>(x, tile_expert, tile_m0, tile_m_len, total_tiles, expert_offsets, sorted_tok,
                        m_act_sorted, p, As, Bg, Bu, tg, t, sg);
}

// ---------------------------------------------------------------------------------------------
// 4. routed down projection per tile. BM=32, BN=64, BK=32, K=512, N=2048, 128 threads (4 SGs), pure FP32.
//    Grid (32, tt, 1) via indirect buffer, tg (128,1,1), 12.375 KiB TG (occupancy 2).
// ---------------------------------------------------------------------------------------------
template <uint BITS>
inline void mp_down_body(device const float* act,
                         device const ushort* tile_expert,
                         device const uint* tile_m0,
                         device const ushort* tile_m_len,
                         device const uint* total_tiles,
                         device const uint* expert_offsets,
                         device float* down,
                         constant MoePrefillParams& p,
                         threadgroup float* As,   // [32 * 33]
                         threadgroup float* Bd,   // [64 * 33], reused as Cd [32 * 65]
                         uint2 tg, uint t, uint sg) {
    const uint tidx = tg.y;
    if (tidx >= total_tiles[0]) return;
    const uint e = tile_expert[tidx];
    const uint s0 = expert_offsets[e] + tile_m0[tidx];
    const uint m_len = tile_m_len[tidx];
    const uint n0 = tg.x * 64u;
    const uint sg_r = sg >> 1;   // 0..1 -> 16 rows each
    const uint sg_c = sg & 1u;   // 0..1 -> 32 cols each
    const bool row0_active = (sg_r * 16u < m_len);
    const bool row1_active = (sg_r * 16u + 8u < m_len);

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint bn = t >> 1;            // 0..63
    const uint k_half = t & 1u;        // 0..1 -> 16 cols each
    const uint row = e * MP_HID + n0 + bn;
    const uint row_w = row * (16u * BITS);   // 512 * BITS / 32 words per row
    const uint row_s = row * 8u;             // 512 / 64 groups per row
    threadgroup float* B_dst = Bd + bn * 33u + k_half * 16u;

    for (uint k0 = 0; k0 < MP_INTER; k0 += 32u) {
        for (uint i = 0; i < 2u; ++i) {
            const uint idx4 = t + i * 128u;
            const uint r = idx4 >> 3;
            const uint c = (idx4 & 7u) * 4u;
            const float4 fv = (r < m_len)
                ? *reinterpret_cast<device const float4*>(act + (s0 + r) * MP_INTER + k0 + c)
                : float4(0.0f);
            As[r * 33u + c + 0u] = fv.x;
            As[r * 33u + c + 1u] = fv.y;
            As[r * 33u + c + 2u] = fv.z;
            As[r * 33u + c + 3u] = fv.w;
        }

        mp_dequant_16_tg_f32<BITS>(p.t[3].w, p.t[3].w_rem, p.t[3].s, p.t[3].s_rem, p.t[3].b, p.t[3].b_rem,
                                   row_w, row_s, k0 + k_half * 16u, MP_GS_SHIFT, B_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0_active) {
            for (uint sk = 0; sk < 32u; sk += 8u) {
                simdgroup_float8x8 a_f0, a_f1;
                simdgroup_load(a_f0, As + (sg_r * 16u) * 33u + sk, 33u, ulong2(0, 0), false);
                if (row1_active) {
                    simdgroup_load(a_f1, As + (sg_r * 16u + 8u) * 33u + sk, 33u, ulong2(0, 0), false);
                }
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_float8x8 b_f;
                    simdgroup_load(b_f, Bd + (sg_c * 32u + j * 8u) * 33u + sk, 33u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][j], a_f0, b_f, acc[0][j]);
                    if (row1_active) simdgroup_multiply_accumulate(acc[1][j], a_f1, b_f, acc[1][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0_active) {
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(acc[0][j], Bd + (sg_r * 16u) * 65u + sg_c * 32u + j * 8u, 65u);
        }
    }
    if (row1_active) {
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(acc[1][j], Bd + (sg_r * 16u + 8u) * 65u + sg_c * 32u + j * 8u, 65u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 4u; ++i) {
        const uint idx4 = t + i * 128u;
        const uint r = idx4 >> 4;
        const uint c = (idx4 & 15u) * 4u;
        if (r < m_len) {
            *reinterpret_cast<device float4*>(down + (s0 + r) * MP_HID + n0 + c) =
                float4(Bd[r * 65u + c + 0u], Bd[r * 65u + c + 1u],
                       Bd[r * 65u + c + 2u], Bd[r * 65u + c + 3u]);
        }
    }
}

kernel void moe_prefill_down_q3(device const float* m_act_sorted     [[buffer(0)]],
                                device const ushort* tile_expert     [[buffer(1)]],
                                device const uint* tile_m0           [[buffer(2)]],
                                device const ushort* tile_m_len      [[buffer(3)]],
                                device const uint* total_tiles       [[buffer(4)]],
                                device const uint* expert_offsets    [[buffer(5)]],
                                device float* m_down_sorted          [[buffer(6)]],
                                constant MoePrefillParams& p         [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint t   [[thread_index_in_threadgroup]],
                                uint sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bd[64 * 33];
    mp_down_body<3u>(m_act_sorted, tile_expert, tile_m0, tile_m_len, total_tiles, expert_offsets,
                     m_down_sorted, p, As, Bd, tg, t, sg);
}

kernel void moe_prefill_down_q4(device const float* m_act_sorted     [[buffer(0)]],
                                device const ushort* tile_expert     [[buffer(1)]],
                                device const uint* tile_m0           [[buffer(2)]],
                                device const ushort* tile_m_len      [[buffer(3)]],
                                device const uint* total_tiles       [[buffer(4)]],
                                device const uint* expert_offsets    [[buffer(5)]],
                                device float* m_down_sorted          [[buffer(6)]],
                                constant MoePrefillParams& p         [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint t   [[thread_index_in_threadgroup]],
                                uint sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bd[64 * 33];
    mp_down_body<4u>(m_act_sorted, tile_expert, tile_m0, tile_m_len, total_tiles, expert_offsets,
                     m_down_sorted, p, As, Bd, tg, t, sg);
}
// ---------------------------------------------------------------------------------------------
// 5b. Fused shared expert gate+up+SwiGLU (q8, gs=128) in occupancy-2 BM=32, BN=32, 128T.
//     M-major grid ((M+31)/32, 16, 1), tg (128, 1, 1).
// ---------------------------------------------------------------------------------------------
kernel void moe_prefill_sh_gate_up_swiglu_q8(device const float* x       [[buffer(0)]],
                                             device float* s_act         [[buffer(1)]],
                                             constant MoePrefillParams& p [[buffer(2)]],
                                             uint2 tg [[threadgroup_position_in_grid]],
                                             uint t   [[thread_index_in_threadgroup]],
                                             uint sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bg[32 * 33];
    threadgroup float Bu[32 * 33];

    const uint m0 = tg.x * 32u;
    const uint n0 = tg.y * 32u;
    const uint sg_r = sg >> 1;
    const uint sg_c = sg & 1u;

    simdgroup_float8x8 acc_g[2][2], acc_u[2][2];
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint is_up = t >> 6;
    const uint bn = (t >> 1) & 31u;
    const uint k_half = t & 1u;
    const uint row = n0 + bn;
    const uint row_w = row * 512u;
    const uint row_s = row * 16u;
    device const uint* wb = is_up ? p.t[5].w : p.t[4].w;
    device const uint* sb = is_up ? p.t[5].s : p.t[4].s;
    device const uint* bb = is_up ? p.t[5].b : p.t[4].b;
    const uint w_rem = is_up ? p.t[5].w_rem : p.t[4].w_rem;
    const uint s_rem = is_up ? p.t[5].s_rem : p.t[4].s_rem;
    const uint b_rem = is_up ? p.t[5].b_rem : p.t[4].b_rem;
    threadgroup float* B_dst = (is_up ? Bu : Bg) + bn * 33u + k_half * 16u;

    for (uint k0 = 0; k0 < MP_HID; k0 += 32u) {
        for (uint i = 0; i < 2u; ++i) {
            const uint idx4 = t + i * 128u;
            const uint r = idx4 >> 3;
            const uint c = (idx4 & 7u) * 4u;
            const uint gm = m0 + r;
            const float4 fv = (gm < p.M)
                ? *reinterpret_cast<device const float4*>(x + gm * MP_HID + k0 + c)
                : float4(0.0f);
            As[r * 33u + c + 0u] = fv.x;
            As[r * 33u + c + 1u] = fv.y;
            As[r * 33u + c + 2u] = fv.z;
            As[r * 33u + c + 3u] = fv.w;
        }
        mp_dequant_16_tg_f32<8u>(wb, w_rem, sb, s_rem, bb, b_rem, row_w, row_s, k0 + k_half * 16u, 7u, B_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sk = 0; sk < 32u; sk += 8u) {
            simdgroup_float8x8 a_f[2];
            for (uint i = 0; i < 2u; ++i) {
                simdgroup_load(a_f[i], As + (sg_r * 16u + i * 8u) * 33u + sk, 33u, ulong2(0, 0), false);
            }
            for (uint j = 0; j < 2u; ++j) {
                simdgroup_float8x8 bg_f, bu_f;
                const uint row_b = (sg_c * 16u + j * 8u) * 33u + sk;
                simdgroup_load(bg_f, Bg + row_b, 33u, ulong2(0, 0), true);
                for (uint i = 0; i < 2u; ++i) simdgroup_multiply_accumulate(acc_g[i][j], a_f[i], bg_f, acc_g[i][j]);
                simdgroup_load(bu_f, Bu + row_b, 33u, ulong2(0, 0), true);
                for (uint i = 0; i < 2u; ++i) simdgroup_multiply_accumulate(acc_u[i][j], a_f[i], bu_f, acc_u[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 2u; ++j) {
            const uint off_c = (sg_r * 16u + i * 8u) * 33u + sg_c * 16u + j * 8u;
            simdgroup_store(acc_g[i][j], Bg + off_c, 33u);
            simdgroup_store(acc_u[i][j], Bu + off_c, 33u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < 2u; ++i) {
        const uint idx4 = t + i * 128u;
        const uint r = idx4 >> 3;
        const uint c = (idx4 & 7u) * 4u;
        const uint gm = m0 + r;
        if (gm < p.M) {
            const float4 v = float4(Bg[r * 33u + c + 0u], Bg[r * 33u + c + 1u],
                                    Bg[r * 33u + c + 2u], Bg[r * 33u + c + 3u]);
            const float4 u = float4(Bu[r * 33u + c + 0u], Bu[r * 33u + c + 1u],
                                    Bu[r * 33u + c + 2u], Bu[r * 33u + c + 3u]);
            *reinterpret_cast<device float4*>(s_act + gm * MP_INTER + n0 + c) =
                (v / (1.0f + exp(-v))) * u;
        }
    }
}
// Fused mix_up = mix_act @ up^T and mixed_out = 0.25 * sum_s sigmoid(mix_up_s) * normed_s (pure FP32, M-major).
// BM=32, BN=32, BK=32, 128 threads, 12.375 KiB TG (occupancy 2). Grid (ceil(M/32), 2048/32=64, 1), tg (128, 1, 1).
template <uint BITS>
inline void hc_up_mix_prefill_body(
    device const float* mix_act,
    device const float* normed,
    device const uint* w,
    device const uint* scales,
    device const uint* biases,
    device float* mixed_out,
    constant QmmParams& p,
    threadgroup float* As,   // [32 * 33]
    threadgroup float* Bs,   // [32 * 33], reused as Cs [32 * 33]
    threadgroup float* Out,  // [32 * 33]
    uint2 tg_pos,
    uint t,
    uint sg)
{
    threadgroup float* Cs = Bs;

    const uint m0 = tg_pos.x * 32u;
    const uint c0 = tg_pos.y * 32u;
    const uint K = p.K;
    const uint sg_r = sg >> 1;
    const uint sg_c = sg & 1u;

    for (uint idx = t; idx < 32u * 33u; idx += 128u) {
        Out[idx] = 0.0f;
    }

    const uint bn = t >> 2;
    const uint q = t & 3u;

    for (uint s = 0; s < 4u; ++s) {
        simdgroup_float8x8 acc[2][2];
        for (uint i = 0; i < 2u; ++i) {
            for (uint j = 0; j < 2u; ++j) {
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        const uint row = s * 2048u + c0 + bn;
        const uint row_w = row * p.w_stride_u32;
        const uint row_s = row * p.s_stride_u16;

        for (uint k0 = 0; k0 < K; k0 += 32u) {
            for (uint i = 0; i < 2u; ++i) {
                uint idx4 = t + i * 128u;
                uint r = idx4 >> 3;
                uint c = (idx4 & 7u) * 4u;
                uint gm = m0 + r;
                float4 fv = (gm < p.M) ? *reinterpret_cast<device const float4*>(mix_act + gm * K + k0 + c) : float4(0.0f);
                As[r * 33u + c + 0u] = fv.x;
                As[r * 33u + c + 1u] = fv.y;
                As[r * 33u + c + 2u] = fv.z;
                As[r * 33u + c + 3u] = fv.w;
            }
            mp_dequant_8_tg_f32<BITS>(w, p.w_rem, scales, p.s_rem, biases, p.b_rem,
                                      row_w, row_s, k0 + q * 8u, p.gs_shift, &Bs[bn * 33u + q * 8u]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint sk = 0; sk < 32u; sk += 8u) {
                simdgroup_float8x8 a_f[2], b_f[2];
                for (uint i = 0; i < 2u; ++i) {
                    simdgroup_load(a_f[i], &As[(sg_r * 16u + i * 8u) * 33u + sk], 33u, ulong2(0, 0), false);
                }
                for (uint j = 0; j < 2u; ++j) {
                    simdgroup_load(b_f[j], &Bs[(sg_c * 16u + j * 8u) * 33u + sk], 33u, ulong2(0, 0), true);
                }
                for (uint i = 0; i < 2u; ++i) {
                    for (uint j = 0; j < 2u; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], a_f[i], b_f[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0; i < 2u; ++i) {
            for (uint j = 0; j < 2u; ++j) {
                simdgroup_store(acc[i][j], Cs + (sg_r * 16u + i * 8u) * 33u + sg_c * 16u + j * 8u, 33u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < 2u; ++i) {
            const uint idx4 = t + i * 128u;
            const uint r = idx4 >> 3;
            const uint c = (idx4 & 7u) * 4u;
            const uint gm = m0 + r;
            if (gm < p.M) {
                const float4 v = float4(Cs[r * 33u + c + 0u], Cs[r * 33u + c + 1u],
                                        Cs[r * 33u + c + 2u], Cs[r * 33u + c + 3u]);
                const float4 sig = 1.0f / (1.0f + exp(-v));
                const float4 nv = *reinterpret_cast<device const float4*>(normed + gm * 8192u + s * 2048u + c0 + c);
                const float4 prod = sig * nv;
                Out[r * 33u + c + 0u] += prod.x;
                Out[r * 33u + c + 1u] += prod.y;
                Out[r * 33u + c + 2u] += prod.z;
                Out[r * 33u + c + 3u] += prod.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 2u; ++i) {
        const uint idx4 = t + i * 128u;
        const uint r = idx4 >> 3;
        const uint c = (idx4 & 7u) * 4u;
        const uint gm = m0 + r;
        if (gm < p.M) {
            *reinterpret_cast<device float4*>(mixed_out + gm * 2048u + c0 + c) =
                0.25f * float4(Out[r * 33u + c + 0u], Out[r * 33u + c + 1u],
                               Out[r * 33u + c + 2u], Out[r * 33u + c + 3u]);
        }
    }
}

kernel void hc_up_mix_prefill_q4(device const float* mix_act [[buffer(0)]], device const float* normed [[buffer(1)]],
                                 device const uint* w [[buffer(2)]], device const uint* scales [[buffer(3)]],
                                 device const uint* biases [[buffer(4)]], device float* mixed_out [[buffer(5)]],
                                 constant QmmParams& p [[buffer(6)]],
                                 uint2 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bs[32 * 33];
    threadgroup float Out[32 * 33];
    hc_up_mix_prefill_body<4u>(mix_act, normed, w, scales, biases, mixed_out, p, As, Bs, Out, tg_pos, t, sg);
}

kernel void hc_up_mix_prefill_q5(device const float* mix_act [[buffer(0)]], device const float* normed [[buffer(1)]],
                                 device const uint* w [[buffer(2)]], device const uint* scales [[buffer(3)]],
                                 device const uint* biases [[buffer(4)]], device float* mixed_out [[buffer(5)]],
                                 constant QmmParams& p [[buffer(6)]],
                                 uint2 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bs[32 * 33];
    threadgroup float Out[32 * 33];
    hc_up_mix_prefill_body<5u>(mix_act, normed, w, scales, biases, mixed_out, p, As, Bs, Out, tg_pos, t, sg);
}

kernel void hc_up_mix_prefill_q6(device const float* mix_act [[buffer(0)]], device const float* normed [[buffer(1)]],
                                 device const uint* w [[buffer(2)]], device const uint* scales [[buffer(3)]],
                                 device const uint* biases [[buffer(4)]], device float* mixed_out [[buffer(5)]],
                                 constant QmmParams& p [[buffer(6)]],
                                 uint2 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bs[32 * 33];
    threadgroup float Out[32 * 33];
    hc_up_mix_prefill_body<6u>(mix_act, normed, w, scales, biases, mixed_out, p, As, Bs, Out, tg_pos, t, sg);
}

kernel void hc_up_mix_prefill_q8(device const float* mix_act [[buffer(0)]], device const float* normed [[buffer(1)]],
                                 device const uint* w [[buffer(2)]], device const uint* scales [[buffer(3)]],
                                 device const uint* biases [[buffer(4)]], device float* mixed_out [[buffer(5)]],
                                 constant QmmParams& p [[buffer(6)]],
                                 uint2 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float As[32 * 33];
    threadgroup float Bs[32 * 33];
    threadgroup float Out[32 * 33];
    hc_up_mix_prefill_body<8u>(mix_act, normed, w, scales, biases, mixed_out, p, As, Bs, Out, tg_pos, t, sg);
}
