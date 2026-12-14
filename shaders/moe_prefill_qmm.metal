#include "moe_prefill_common.h"

// FP16-MMA dense prefill GEMM (M >= 64, N >= 64, K % 64 == 0): BM=64, BN=64, BK=64, 128T.
// M-major grid ((M+63)/64, (N+63)/64, 1), tg (128,1,1). Uses half MMA -> FP32 acc; direct store on interior.
template <uint BITS>
inline void qmm_gemm_prefill_bf16_body(
    device const float* x,
    device const uint* w,
    device const uint* scales,
    device const uint* biases,
    device float* y,
    constant QmmParams& p,
    threadgroup half* As,   // [64 * 68]
    threadgroup half* Bs,   // [64 * 68]
    uint3 tg_pos,
    uint t,
    uint sg)
{
    const uint m0 = tg_pos.x * 64u;
    const uint n0 = tg_pos.y * 64u;
    const uint K = p.K;
    const uint sg_r = sg >> 1;      // 0..1 -> 32 rows each
    const uint sg_c = sg & 1u;      // 0..1 -> 32 cols each

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint bn = t >> 1;         // 0..63
    const uint kh = t & 1u;         // 0..1 -> 32 cols each
    const uint gn = n0 + bn;
    const bool b_valid = (gn < p.N);
    const uint row = p.expert_offset_rows + gn;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;

    for (uint k0 = 0; k0 < K; k0 += 64u) {
        for (uint i = 0; i < 8u; ++i) {
            const uint idx4 = t + i * 128u;
            const uint r = idx4 >> 4;
            const uint c = (idx4 & 15u) * 4u;
            const uint gm = m0 + r;
            const float4 fv = (gm < p.M)
                ? *reinterpret_cast<device const float4*>(x + gm * K + k0 + c)
                : float4(0.0f);
            *reinterpret_cast<threadgroup half4*>(&As[r * 68u + c]) = half4(clamp(fv, -65504.0f, 65504.0f));
        }
        if (b_valid) {
            mp_dequant_32_tg_f16<BITS>(w, p.w_rem, scales, p.s_rem, biases, p.b_rem,
                                       row_w, row_s, k0 + kh * 32u, p.gs_shift, &Bs[bn * 68u + kh * 32u]);
        } else {
            for (uint i = 0; i < 8u; ++i) *reinterpret_cast<threadgroup half4*>(&Bs[bn * 68u + kh * 32u + i * 4u]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sk = 0; sk < 64u; sk += 8u) {
            simdgroup_matrix<half, 8, 8> a[4], bf;
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_load(a[i], &As[(sg_r * 32u + i * 8u) * 68u + sk], 68u, ulong2(0, 0), false);
            }
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(bf, &Bs[(sg_c * 32u + j * 8u) * 68u + sk], 68u, ulong2(0, 0), true);
                for (uint i = 0; i < 4u; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], bf, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m0 + 64u <= p.M && n0 + 64u <= p.N) {
        for (uint i = 0; i < 4u; ++i) {
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_store(acc[i][j], y + (m0 + sg_r * 32u + i * 8u) * p.N + n0 + sg_c * 32u + j * 8u, p.N);
            }
        }
    } else {
        threadgroup float* Cs = reinterpret_cast<threadgroup float*>(As);  // 2176 floats >= 32*65=2080
        for (uint pass = 0; pass < 2u; ++pass) {
            if (sg_r == pass) {
                for (uint i = 0; i < 4u; ++i) {
                    for (uint j = 0; j < 4u; ++j) {
                        simdgroup_store(acc[i][j], Cs + (i * 8u) * 65u + sg_c * 32u + j * 8u, 65u);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 16u; ++i) {
                const uint idx = t + i * 128u;
                const uint r = idx >> 6;
                const uint c = idx & 63u;
                const uint gm = m0 + pass * 32u + r;
                const uint gc = n0 + c;
                if (gm < p.M && gc < p.N) y[gm * p.N + gc] = Cs[r * 65u + c];
            }
            if (pass == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void qmm_gemm_prefill_bf16_q0(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                     device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                     device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                     uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bs[64 * 68];
    qmm_gemm_prefill_bf16_body<0u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_bf16_q4(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                     device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                     device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                     uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bs[64 * 68];
    qmm_gemm_prefill_bf16_body<4u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_bf16_q5(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                     device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                     device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                     uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bs[64 * 68];
    qmm_gemm_prefill_bf16_body<5u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_bf16_q6(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                     device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                     device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                     uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bs[64 * 68];
    qmm_gemm_prefill_bf16_body<6u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_bf16_q8(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                     device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                     device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                     uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bs[64 * 68];
    qmm_gemm_prefill_bf16_body<8u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

// FP16-MMA small-batch GEMM (M in 1..8, K % 64 == 0): BM=8, BN=64, BK=64, 128T (4 simdgroups).
// Grid ((N + 63) / 64, 1, 1), tg (128, 1, 1). Each simdgroup owns two 8x8 N-tiles (16 output cols).
// When HILO is true, X is decomposed into hi+lo half residuals (As + As_lo) for near-FP32 precision on tight logits.
template <uint BITS, bool HILO>
inline void qmm_gemm_m8_mma_body(
    device const float* x,
    device const uint* w,
    device const uint* scales,
    device const uint* biases,
    device float* y,
    constant QmmParams& p,
    threadgroup half* As,      // [8 * 68]
    threadgroup half* As_lo,   // [8 * 68] (used when HILO)
    threadgroup half* Bs,      // [64 * 68]
    uint3 tg_pos,
    uint t,
    uint sg)
{
    const uint n0 = tg_pos.x * 64u;
    const uint K = p.K;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ar = t >> 4;          // 0..7
    const uint ac = (t & 15u) * 4u;  // 0..60
    const uint bn = t >> 1;          // 0..63
    const uint kh = t & 1u;          // 0..1 -> 32 cols each
    const uint gn = n0 + bn;
    const bool b_valid = (gn < p.N);
    const uint row = p.expert_offset_rows + gn;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;

    for (uint k0 = 0; k0 < K; k0 += 64u) {
        const float4 fv = (ar < p.M)
            ? *reinterpret_cast<device const float4*>(x + ar * K + k0 + ac)
            : float4(0.0f);
        const half4 hv = half4(clamp(fv, -65504.0f, 65504.0f));
        *reinterpret_cast<threadgroup half4*>(&As[ar * 68u + ac]) = hv;
        if (HILO) {
            *reinterpret_cast<threadgroup half4*>(&As_lo[ar * 68u + ac]) =
                half4(clamp(fv - float4(hv), -65504.0f, 65504.0f));
        }
        if (b_valid) {
            mp_dequant_32_tg_f16<BITS>(w, p.w_rem, scales, p.s_rem, biases, p.b_rem,
                                       row_w, row_s, k0 + kh * 32u, p.gs_shift, &Bs[bn * 68u + kh * 32u]);
        } else {
            for (uint i = 0; i < 8u; ++i) {
                *reinterpret_cast<threadgroup half4*>(&Bs[bn * 68u + kh * 32u + i * 4u]) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sk = 0; sk < 64u; sk += 8u) {
            simdgroup_matrix<half, 8, 8> a, b0, b1;
            simdgroup_load(a, &As[sk], 68u, ulong2(0, 0), false);
            simdgroup_load(b0, &Bs[(sg * 16u + 0u) * 68u + sk], 68u, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[(sg * 16u + 8u) * 68u + sk], 68u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, a, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a, b1, acc1);
            if (HILO) {
                simdgroup_matrix<half, 8, 8> alo;
                simdgroup_load(alo, &As_lo[sk], 68u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc0, alo, b0, acc0);
                simdgroup_multiply_accumulate(acc1, alo, b1, acc1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.M == 8u && n0 + 64u <= p.N) {
        simdgroup_store(acc0, y + n0 + sg * 16u + 0u, p.N);
        simdgroup_store(acc1, y + n0 + sg * 16u + 8u, p.N);
    } else {
        threadgroup float* Cs = reinterpret_cast<threadgroup float*>(Bs);  // 4352 halves >= 8*65 floats
        simdgroup_store(acc0, Cs + sg * 16u + 0u, 65u);
        simdgroup_store(acc1, Cs + sg * 16u + 8u, 65u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 4u; ++i) {
            const uint idx = t + i * 128u;
            const uint r = idx >> 6;
            const uint c = idx & 63u;
            if (r < p.M && n0 + c < p.N) y[r * p.N + n0 + c] = Cs[r * 65u + c];
        }
    }
}

#define QMM_M8_MMA_KERNEL(NAME, BITS)                                                                          \
kernel void NAME(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],                      \
                 device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],             \
                 device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],                           \
                 uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],        \
                 uint sg [[simdgroup_index_in_threadgroup]]) {                                                 \
    threadgroup half As[8 * 68];                                                                               \
    threadgroup half Bs[64 * 68];                                                                              \
    qmm_gemm_m8_mma_body<BITS, false>(x, w, scales, biases, y, p, As, As, Bs, tg_pos, t, sg);                  \
}

#define QMM_M8_MMA_HILO_KERNEL(NAME, BITS)                                                                     \
kernel void NAME(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],                      \
                 device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],             \
                 device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],                           \
                 uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],        \
                 uint sg [[simdgroup_index_in_threadgroup]]) {                                                 \
    threadgroup half As[8 * 68];                                                                               \
    threadgroup half As_lo[8 * 68];                                                                            \
    threadgroup half Bs[64 * 68];                                                                              \
    qmm_gemm_m8_mma_body<BITS, true>(x, w, scales, biases, y, p, As, As_lo, Bs, tg_pos, t, sg);                \
}

QMM_M8_MMA_KERNEL(qmm_gemm_m8_q0, 0u)
QMM_M8_MMA_KERNEL(qmm_gemm_m8_q3, 3u)
QMM_M8_MMA_KERNEL(qmm_gemm_m8_q4, 4u)
QMM_M8_MMA_KERNEL(qmm_gemm_m8_q5, 5u)
QMM_M8_MMA_KERNEL(qmm_gemm_m8_q6, 6u)
QMM_M8_MMA_KERNEL(qmm_gemm_m8_q8, 8u)
QMM_M8_MMA_HILO_KERNEL(qmm_gemm_m8_hilo_q0, 0u)
QMM_M8_MMA_HILO_KERNEL(qmm_gemm_m8_hilo_q3, 3u)
QMM_M8_MMA_HILO_KERNEL(qmm_gemm_m8_hilo_q4, 4u)
QMM_M8_MMA_HILO_KERNEL(qmm_gemm_m8_hilo_q5, 5u)
QMM_M8_MMA_HILO_KERNEL(qmm_gemm_m8_hilo_q6, 6u)
QMM_M8_MMA_HILO_KERNEL(qmm_gemm_m8_hilo_q8, 8u)

// Split-K4 BN=16 MMA for M in 2..8: Grid ((N + 15) / 16, 1, 1), tg (128, 1, 1).
// 4 simdgroups independently process K/4 slices with simdgroup_barrier only (zero TG barriers in K loop).
template <uint BITS, bool HILO>
inline void qmm_gemm_m8_sk4_body(
    device const float* x,
    device const uint* w,
    device const uint* scales,
    device const uint* biases,
    device float* y,
    constant QmmParams& p,
    threadgroup half* As,      // [4][8 * 36]
    threadgroup half* As_lo,   // [4][8 * 36] (used when HILO)
    threadgroup half* Bs,      // [4][16 * 36]
    uint3 tg_pos,
    uint t,
    uint sg,
    uint lane)
{
    const uint n0 = tg_pos.x * 16u;
    const uint K = p.K;
    const uint nblk_k = K >> 5;
    const uint k_beg = ((nblk_k * sg) >> 2) << 5;
    const uint k_end = ((nblk_k * (sg + 1u)) >> 2) << 5;

    const uint bn = lane >> 1;      // 0..15
    const uint kh = lane & 1u;      // 0..1 -> 16 cols each within 32-element K chunk
    const uint gn = n0 + bn;
    const bool b_valid = (gn < p.N);
    const uint row = p.expert_offset_rows + gn;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;

    threadgroup half* As_sg = As + sg * (8u * 36u);
    threadgroup half* Alo_sg = As_lo + sg * (8u * 36u);
    threadgroup half* Bs_sg = Bs + sg * (16u * 36u);
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        for (uint i = 0; i < 2u; ++i) {
            const uint idx4 = lane + i * 32u;
            const uint ar = idx4 >> 3;
            const uint ac = (idx4 & 7u) * 4u;
            const float4 fv = (ar < p.M)
                ? *reinterpret_cast<device const float4*>(x + ar * K + k0 + ac)
                : float4(0.0f);
            const half4 hv = half4(clamp(fv, -65504.0f, 65504.0f));
            *reinterpret_cast<threadgroup half4*>(&As_sg[ar * 36u + ac]) = hv;
            if (HILO) {
                *reinterpret_cast<threadgroup half4*>(&Alo_sg[ar * 36u + ac]) =
                    half4(clamp(fv - float4(hv), -65504.0f, 65504.0f));
            }
        }
        if (b_valid) {
            mp_dequant_16_tg_f16<BITS>(w, p.w_rem, scales, p.s_rem, biases, p.b_rem,
                                       row_w, row_s, k0 + kh * 16u, p.gs_shift, &Bs_sg[bn * 36u + kh * 16u]);
        } else {
            for (uint i = 0; i < 4u; ++i) {
                *reinterpret_cast<threadgroup half4*>(&Bs_sg[bn * 36u + kh * 16u + i * 4u]) = half4(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint sk = 0; sk < 32u; sk += 8u) {
            simdgroup_matrix<half, 8, 8> a, b0, b1;
            simdgroup_load(a, &As_sg[sk], 36u, ulong2(0, 0), false);
            simdgroup_load(b0, &Bs_sg[0u * 36u + sk], 36u, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs_sg[8u * 36u + sk], 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, a, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a, b1, acc1);
            if (HILO) {
                simdgroup_matrix<half, 8, 8> alo;
                simdgroup_load(alo, &Alo_sg[sk], 36u, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(acc0, alo, b0, acc0);
                simdgroup_multiply_accumulate(acc1, alo, b1, acc1);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* Cs = reinterpret_cast<threadgroup float*>(Bs);  // 2304 halves = 1152 floats >= 4 * 136 = 544
    simdgroup_store(acc0, Cs + sg * 136u + 0u, 17u);
    simdgroup_store(acc1, Cs + sg * 136u + 8u, 17u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = t >> 4;
    const uint c = t & 15u;
    if (r < p.M && n0 + c < p.N) {
        y[r * p.N + n0 + c] = Cs[0u * 136u + r * 17u + c] + Cs[1u * 136u + r * 17u + c] +
                              Cs[2u * 136u + r * 17u + c] + Cs[3u * 136u + r * 17u + c];
    }
}

#define QMM_M8_SK4_KERNEL(NAME, BITS)                                                                          \
kernel void NAME(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],                      \
                 device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],             \
                 device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],                           \
                 uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],        \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {        \
    threadgroup half As[4 * 8 * 36];                                                                           \
    threadgroup half Bs[4 * 16 * 36];                                                                          \
    qmm_gemm_m8_sk4_body<BITS, false>(x, w, scales, biases, y, p, As, As, Bs, tg_pos, t, sg, lane);            \
}

#define QMM_M8_SK4_HILO_KERNEL(NAME, BITS)                                                                     \
kernel void NAME(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],                      \
                 device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],             \
                 device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],                           \
                 uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],        \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {        \
    threadgroup half As[4 * 8 * 36];                                                                           \
    threadgroup half As_lo[4 * 8 * 36];                                                                        \
    threadgroup half Bs[4 * 16 * 36];                                                                          \
    qmm_gemm_m8_sk4_body<BITS, true>(x, w, scales, biases, y, p, As, As_lo, Bs, tg_pos, t, sg, lane);          \
}

QMM_M8_SK4_KERNEL(qmm_gemm_m8_sk4_q0, 0u)
QMM_M8_SK4_KERNEL(qmm_gemm_m8_sk4_q3, 3u)
QMM_M8_SK4_KERNEL(qmm_gemm_m8_sk4_q4, 4u)
QMM_M8_SK4_KERNEL(qmm_gemm_m8_sk4_q5, 5u)
QMM_M8_SK4_KERNEL(qmm_gemm_m8_sk4_q6, 6u)
QMM_M8_SK4_KERNEL(qmm_gemm_m8_sk4_q8, 8u)
QMM_M8_SK4_HILO_KERNEL(qmm_gemm_m8_sk4_hilo_q0, 0u)
QMM_M8_SK4_HILO_KERNEL(qmm_gemm_m8_sk4_hilo_q3, 3u)
QMM_M8_SK4_HILO_KERNEL(qmm_gemm_m8_sk4_hilo_q4, 4u)
QMM_M8_SK4_HILO_KERNEL(qmm_gemm_m8_sk4_hilo_q5, 5u)
QMM_M8_SK4_HILO_KERNEL(qmm_gemm_m8_sk4_hilo_q6, 6u)
QMM_M8_SK4_HILO_KERNEL(qmm_gemm_m8_sk4_hilo_q8, 8u)

// FP16-MMA dense prefill GEMM (M >= 128, N >= 64, K % 64 == 0): BM=128, BN=64, BK=64, 256T.
template <uint BITS>
inline void qmm_gemm_prefill_bf16_128_body(
    device const float* x,
    device const uint* w,
    device const uint* scales,
    device const uint* biases,
    device float* y,
    constant QmmParams& p,
    threadgroup half* As,   // [128 * 68]
    threadgroup half* Bs,   // [64 * 68]
    uint3 tg_pos,
    uint t,
    uint sg)
{
    const uint m0 = tg_pos.x * 128u;
    const uint n0 = tg_pos.y * 64u;
    const uint K = p.K;
    const uint sg_r = sg >> 1;      // 0..3 -> 32 rows each
    const uint sg_c = sg & 1u;      // 0..1 -> 32 cols each

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint bn = t >> 2;
    const uint kq = t & 3u;
    const uint gn = n0 + bn;
    const bool b_valid = (gn < p.N);
    const uint row = p.expert_offset_rows + gn;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;

    for (uint k0 = 0; k0 < K; k0 += 64u) {
        for (uint i = 0; i < 8u; ++i) {
            const uint idx4 = t + i * 256u;
            const uint r = idx4 >> 4;
            const uint c = (idx4 & 15u) * 4u;
            const uint gm = m0 + r;
            const float4 fv = (gm < p.M)
                ? *reinterpret_cast<device const float4*>(x + gm * K + k0 + c)
                : float4(0.0f);
            *reinterpret_cast<threadgroup half4*>(&As[r * 68u + c]) = half4(clamp(fv, -65504.0f, 65504.0f));
        }
        if (b_valid) {
            mp_dequant_16_tg_f16<BITS>(w, p.w_rem, scales, p.s_rem, biases, p.b_rem,
                                       row_w, row_s, k0 + kq * 16u, p.gs_shift, &Bs[bn * 68u + kq * 16u]);
        } else {
            for (uint i = 0; i < 4u; ++i) *reinterpret_cast<threadgroup half4*>(&Bs[bn * 68u + kq * 16u + i * 4u]) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sk = 0; sk < 64u; sk += 8u) {
            simdgroup_matrix<half, 8, 8> a[4], bf;
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_load(a[i], &As[(sg_r * 32u + i * 8u) * 68u + sk], 68u, ulong2(0, 0), false);
            }
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_load(bf, &Bs[(sg_c * 32u + j * 8u) * 68u + sk], 68u, ulong2(0, 0), true);
                for (uint i = 0; i < 4u; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], bf, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m0 + 128u <= p.M && n0 + 64u <= p.N) {
        for (uint i = 0; i < 4u; ++i) {
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_store(acc[i][j], y + (m0 + sg_r * 32u + i * 8u) * p.N + n0 + sg_c * 32u + j * 8u, p.N);
            }
        }
    } else {
        threadgroup float* Cs = reinterpret_cast<threadgroup float*>(As);  // 4352 floats >= 64*65=4160
        for (uint pass = 0; pass < 2u; ++pass) {
            if ((sg_r >> 1) == pass) {
                for (uint i = 0; i < 4u; ++i) {
                    for (uint j = 0; j < 4u; ++j) {
                        simdgroup_store(acc[i][j], Cs + ((sg_r & 1u) * 32u + i * 8u) * 65u + sg_c * 32u + j * 8u, 65u);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 16u; ++i) {
                const uint idx = t + i * 256u;
                const uint r = idx >> 6;
                const uint c = idx & 63u;
                const uint gm = m0 + pass * 64u + r;
                const uint gc = n0 + c;
                if (gm < p.M && gc < p.N) y[gm * p.N + gc] = Cs[r * 65u + c];
            }
            if (pass == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void qmm_gemm_prefill_bf16_128_q0(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                         device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                         device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                         uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[128 * 68];
    threadgroup half Bs[64 * 68];
    qmm_gemm_prefill_bf16_128_body<0u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_bf16_128_q4(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                         device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                         device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                         uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[128 * 68];
    threadgroup half Bs[64 * 68];
    qmm_gemm_prefill_bf16_128_body<4u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_bf16_128_q5(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                         device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                         device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                         uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[128 * 68];
    threadgroup half Bs[64 * 68];
    qmm_gemm_prefill_bf16_128_body<5u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_bf16_128_q6(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                         device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                         device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                         uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[128 * 68];
    threadgroup half Bs[64 * 68];
    qmm_gemm_prefill_bf16_128_body<6u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}

kernel void qmm_gemm_prefill_bf16_128_q8(device const float* x [[buffer(0)]], device const uint* w [[buffer(1)]],
                                         device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                         device float* y [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                         uint3 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[128 * 68];
    threadgroup half Bs[64 * 68];
    qmm_gemm_prefill_bf16_128_body<8u>(x, w, scales, biases, y, p, As, Bs, tg_pos, t, sg);
}
// ---------------------------------------------------------------------------------------------
// 9. Vectorized float4 HyperConnection prefill kernels + fused hc_up_mix_prefill (no DRAM mix_up).
// ---------------------------------------------------------------------------------------------
struct MpHcParams {
    uint M;
    uint has_write;
    uint has_combine;
    uint hc_norm_rem;
};

struct MpHcWriteParams {
    uint M;
    uint K;
    uint S;
    uint _pad;
};
kernel void hc_apply_write_f4(
    device const float* hyper_in [[buffer(0)]],
    device const float* branch   [[buffer(1)]],
    device const float* inject_w [[buffer(2)]],
    device float* hyper_out      [[buffer(3)]],
    constant MpHcWriteParams& p  [[buffer(4)]],
    uint gid                     [[thread_position_in_grid]])
{
    const uint K4 = p.K >> 2;
    const uint SK4 = p.S * K4;
    if (gid >= p.M * SK4) return;
    const uint m = gid / SK4;
    const uint rem = gid % SK4;
    const uint s = rem / K4;
    const uint d4 = rem % K4;
    const float4 h = reinterpret_cast<device const float4*>(hyper_in)[gid];
    const float4 b = reinterpret_cast<device const float4*>(branch + m * p.K)[d4];
    reinterpret_cast<device float4*>(hyper_out)[gid] = h + b * inject_w[m * p.S + s];
}

// Dedicated pure-FP32 inject projection (N=4): raw_inj[M, 4] = normed[M, K] * W[4, K]^T.
// Grid (ceil(M/16), 1, 1), tg (128, 1, 1): 4 SGs -> 1 stream per SG, 256 cols/step across 32 lanes, BM=16 rows/TG.
template <uint BITS>
inline void hc_inject_prefill_body(
    device const float* normed,
    device const uint* w,
    device const uint* scales,
    device const uint* biases,
    device float* raw_inj,
    constant QmmParams& p,
    uint tg,
    uint sg,
    uint lane)
{
    const uint m0 = tg * 16u;
    const uint row_w = sg * p.w_stride_u32;
    const uint row_s = sg * p.s_stride_u16;
    float acc[16];
    for (uint r = 0; r < 16u; ++r) acc[r] = 0.0f;
    const bool full_tile = (m0 + 16u <= p.M);

    for (uint k0 = 0; k0 < p.K; k0 += 256u) {
        const uint c = k0 + lane * 8u;
        float4 w0, w1;
        mp_dequant_8_reg_f32<BITS>(w, p.w_rem, scales, p.s_rem, biases, p.b_rem, row_w, row_s, c, p.gs_shift, w0, w1);
        if (full_tile) {
            for (uint r = 0; r < 16u; ++r) {
                const device float4* xp = reinterpret_cast<const device float4*>(normed + (m0 + r) * p.K + c);
                acc[r] += dot(xp[0], w0) + dot(xp[1], w1);
            }
        } else {
            for (uint r = 0; r < 16u; ++r) {
                if (m0 + r < p.M) {
                    const device float4* xp = reinterpret_cast<const device float4*>(normed + (m0 + r) * p.K + c);
                    acc[r] += dot(xp[0], w0) + dot(xp[1], w1);
                }
            }
        }
    }

    for (uint r = 0; r < 16u; ++r) {
        const float ss = simd_sum(acc[r]);
        if (lane == 0u && m0 + r < p.M) {
            raw_inj[(m0 + r) * 4u + sg] = ss;
        }
    }
}

kernel void hc_inject_prefill_q4(device const float* normed [[buffer(0)]], device const uint* w [[buffer(1)]],
                                 device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                 device float* raw_inj [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    hc_inject_prefill_body<4u>(normed, w, scales, biases, raw_inj, p, tg, sg, lane);
}

kernel void hc_inject_prefill_q5(device const float* normed [[buffer(0)]], device const uint* w [[buffer(1)]],
                                 device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                 device float* raw_inj [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    hc_inject_prefill_body<5u>(normed, w, scales, biases, raw_inj, p, tg, sg, lane);
}

kernel void hc_inject_prefill_q6(device const float* normed [[buffer(0)]], device const uint* w [[buffer(1)]],
                                 device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                 device float* raw_inj [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    hc_inject_prefill_body<6u>(normed, w, scales, biases, raw_inj, p, tg, sg, lane);
}

kernel void hc_inject_prefill_q8(device const float* normed [[buffer(0)]], device const uint* w [[buffer(1)]],
                                 device const uint* scales [[buffer(2)]], device const uint* biases [[buffer(3)]],
                                 device float* raw_inj [[buffer(4)]], constant QmmParams& p [[buffer(5)]],
                                 uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    hc_inject_prefill_body<8u>(normed, w, scales, biases, raw_inj, p, tg, sg, lane);
}
// FP16-MMA fused hc_up_mix: BM=64, BN=64, BK=64, 256T, register Out (17.4 KiB TG). Grid ((M+63)/64, 32, 1), tg (256,1,1).
template <uint BITS>
inline void hc_up_mix_prefill_bf16_body(
    device const float* mix_act,
    device const float* normed,
    device const uint* w,
    device const uint* scales,
    device const uint* biases,
    device float* mixed_out,
    constant QmmParams& p,
    threadgroup half* As,   // [64 * 68]
    threadgroup half* Bs,   // [64 * 68]
    uint2 tg_pos,
    uint t,
    uint sg)
{
    threadgroup float* Cs = reinterpret_cast<threadgroup float*>(Bs);  // 2176 floats >= 32*65=2080

    const uint m0 = tg_pos.x * 64u;
    const uint c0 = tg_pos.y * 64u;
    const uint K = p.K;
    const uint sg_r = sg >> 1;      // 0..3 -> 16 rows
    const uint sg_c = sg & 1u;      // 0..1 -> 32 cols

    float4 out_r[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    const uint bn = t >> 2;
    const uint kq = t & 3u;

    for (uint s = 0; s < 4u; ++s) {
        simdgroup_float8x8 acc[2][4];
        for (uint i = 0; i < 2u; ++i) {
            for (uint j = 0; j < 4u; ++j) {
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        const uint row = s * 2048u + c0 + bn;
        const uint row_w = row * p.w_stride_u32;
        const uint row_s = row * p.s_stride_u16;

        for (uint k0 = 0; k0 < K; k0 += 64u) {
            for (uint i = 0; i < 4u; ++i) {
                const uint idx4 = t + i * 256u;
                const uint r = idx4 >> 4;
                const uint c = (idx4 & 15u) * 4u;
                const uint gm = m0 + r;
                const float4 fv = (gm < p.M)
                    ? *reinterpret_cast<device const float4*>(mix_act + gm * K + k0 + c)
                    : float4(0.0f);
                *reinterpret_cast<threadgroup half4*>(&As[r * 68u + c]) = half4(clamp(fv, -65504.0f, 65504.0f));
            }
            mp_dequant_16_tg_f16<BITS>(w, p.w_rem, scales, p.s_rem, biases, p.b_rem,
                                       row_w, row_s, k0 + kq * 16u, p.gs_shift, &Bs[bn * 68u + kq * 16u]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint sk = 0; sk < 64u; sk += 8u) {
                simdgroup_matrix<half, 8, 8> a_f[2], bf;
                simdgroup_load(a_f[0], &As[(sg_r * 16u + 0u) * 68u + sk], 68u, ulong2(0, 0), false);
                simdgroup_load(a_f[1], &As[(sg_r * 16u + 8u) * 68u + sk], 68u, ulong2(0, 0), false);
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_load(bf, &Bs[(sg_c * 32u + j * 8u) * 68u + sk], 68u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][j], a_f[0], bf, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], a_f[1], bf, acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint pass = 0; pass < 2u; ++pass) {
            if ((sg_r >> 1) == pass) {
                for (uint i = 0; i < 2u; ++i) {
                    for (uint j = 0; j < 4u; ++j) {
                        simdgroup_store(acc[i][j], Cs + ((sg_r & 1u) * 16u + i * 8u) * 65u + sg_c * 32u + j * 8u, 65u);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = 0; i < 2u; ++i) {
                const uint idx4 = t + i * 256u;
                const uint r = idx4 >> 4;
                const uint c = (idx4 & 15u) * 4u;
                const uint gm = m0 + pass * 32u + r;
                if (gm < p.M) {
                    const float4 v = float4(Cs[r * 65u + c + 0u], Cs[r * 65u + c + 1u],
                                            Cs[r * 65u + c + 2u], Cs[r * 65u + c + 3u]);
                    const float4 sig = 1.0f / (1.0f + exp(-v));
                    const float4 nv = *reinterpret_cast<device const float4*>(normed + gm * 8192u + s * 2048u + c0 + c);
                    out_r[pass * 2u + i] += sig * nv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint pass = 0; pass < 2u; ++pass) {
        for (uint i = 0; i < 2u; ++i) {
            const uint idx4 = t + i * 256u;
            const uint r = idx4 >> 4;
            const uint c = (idx4 & 15u) * 4u;
            const uint gm = m0 + pass * 32u + r;
            if (gm < p.M) {
                *reinterpret_cast<device float4*>(mixed_out + gm * 2048u + c0 + c) =
                    0.25f * out_r[pass * 2u + i];
            }
        }
    }
}

kernel void hc_up_mix_prefill_bf16_q4(device const float* mix_act [[buffer(0)]], device const float* normed [[buffer(1)]],
                                      device const uint* w [[buffer(2)]], device const uint* scales [[buffer(3)]],
                                      device const uint* biases [[buffer(4)]], device float* mixed_out [[buffer(5)]],
                                      constant QmmParams& p [[buffer(6)]],
                                      uint2 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bs[64 * 68];
    hc_up_mix_prefill_bf16_body<4u>(mix_act, normed, w, scales, biases, mixed_out, p, As, Bs, tg_pos, t, sg);
}

kernel void hc_up_mix_prefill_bf16_q5(device const float* mix_act [[buffer(0)]], device const float* normed [[buffer(1)]],
                                      device const uint* w [[buffer(2)]], device const uint* scales [[buffer(3)]],
                                      device const uint* biases [[buffer(4)]], device float* mixed_out [[buffer(5)]],
                                      constant QmmParams& p [[buffer(6)]],
                                      uint2 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bs[64 * 68];
    hc_up_mix_prefill_bf16_body<5u>(mix_act, normed, w, scales, biases, mixed_out, p, As, Bs, tg_pos, t, sg);
}

kernel void hc_up_mix_prefill_bf16_q6(device const float* mix_act [[buffer(0)]], device const float* normed [[buffer(1)]],
                                      device const uint* w [[buffer(2)]], device const uint* scales [[buffer(3)]],
                                      device const uint* biases [[buffer(4)]], device float* mixed_out [[buffer(5)]],
                                      constant QmmParams& p [[buffer(6)]],
                                      uint2 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bs[64 * 68];
    hc_up_mix_prefill_bf16_body<6u>(mix_act, normed, w, scales, biases, mixed_out, p, As, Bs, tg_pos, t, sg);
}

kernel void hc_up_mix_prefill_bf16_q8(device const float* mix_act [[buffer(0)]], device const float* normed [[buffer(1)]],
                                      device const uint* w [[buffer(2)]], device const uint* scales [[buffer(3)]],
                                      device const uint* biases [[buffer(4)]], device float* mixed_out [[buffer(5)]],
                                      constant QmmParams& p [[buffer(6)]],
                                      uint2 tg_pos [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bs[64 * 68];
    hc_up_mix_prefill_bf16_body<8u>(mix_act, normed, w, scales, biases, mixed_out, p, As, Bs, tg_pos, t, sg);
}

// -------------------------------------------------------------------------------------------------
// M = 5..8 MMA HC down+inject split-K8 & HC up-mix (eliminates scalar M=5..8 register/lane bottlenecks)
// -------------------------------------------------------------------------------------------------
struct HcUpMixMmaParams {
    uint K, group, bits, gs_shift, w_rem, s_rem, b_rem, w_stride_u32, s_stride_u16, has_combine, M, _p0;
};

struct HcDownInjMmaParams {
    uint M, K, N_down, N_inj, bits, gs_shift;
    uint d_w_rem, d_s_rem, d_b_rem, d_w_stride, d_s_stride, has_inj;
    uint i_w_rem, i_s_rem, i_b_rem, i_w_stride, i_s_stride, p0, p1, _p2;
};

// HC up-mix MMA for M <= 8: Grid (group / 8, 1, 1) = (256, 1, 1), tg (128, 1, 1).
template <uint BITS>
inline void hc_up_mix_mma_body(
    device const float* mix_down,
    device const float* raw_inj,
    device const float* normed,
    device const uint* up_w,
    device const uint* up_s,
    device const uint* up_b,
    device float* mixed_out,
    device float* inject_w_out,
    constant HcUpMixMmaParams& p,
    threadgroup half* sh_act,  // [8 * 260]
    threadgroup half* Bs,      // [4][8 * 68]
    uint tg,
    uint t,
    uint sg,
    uint lane)
{
    const uint c0 = tg * 8u;
    const uint K = p.K;  // 256
    for (uint m = 0; m < p.M; ++m) {
        for (uint k = t; k < K; k += 128u) {
            float v = mix_down[m * K + k];
            if (p._p0 == 0u) {
                const float z = v * 0.25f;
                v = z / (1.0f + exp(-z));
            }
            sh_act[m * 260u + k] = half(clamp(v, -65504.0f, 65504.0f));
        }
    }
    for (uint m = p.M; m < 8u; ++m) {
        for (uint k = t; k < K; k += 128u) sh_act[m * 260u + k] = 0.0h;
    }
    if (tg == 0u && p.has_combine != 0u && t < 4u) {
        for (uint m = 0; m < p.M; ++m) {
            inject_w_out[m * 4u + t] = 2.0f * (1.0f / (1.0f + precise::exp(-raw_inj[m * 4u + t] * 0.25f)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 simdgroups each process 1 HC stream (s = sg) over BN=8 cols using simdgroup_barrier only.
    const uint bn = lane >> 2;  // 0..7
    const uint kq = lane & 3u;  // 0..3 -> 16 cols each
    const uint row = sg * p.group + c0 + bn;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;
    threadgroup half* Bs_sg = Bs + sg * (8u * 68u);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < K; k0 += 64u) {
        mp_dequant_16_tg_f16<BITS>(up_w, p.w_rem, up_s, p.s_rem, up_b, p.b_rem,
                                   row_w, row_s, k0 + kq * 16u, p.gs_shift, &Bs_sg[bn * 68u + kq * 16u]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint sk = 0; sk < 64u; sk += 8u) {
            simdgroup_matrix<half, 8, 8> a, bf;
            simdgroup_load(a, &sh_act[k0 + sk], 260u, ulong2(0, 0), false);
            simdgroup_load(bf, &Bs_sg[sk], 68u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, bf, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* Cs = reinterpret_cast<threadgroup float*>(Bs);  // 2176 halves = 1088 floats >= 4 * 72 = 288
    simdgroup_store(acc, Cs + sg * 72u, 9u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t < 64u) {
        const uint r = t >> 3;
        const uint c = t & 7u;
        if (r < p.M) {
            float out_r = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 4u; ++s) {
                const float v = Cs[s * 72u + r * 9u + c];
                const float sig = 1.0f / (1.0f + exp(-v));
                out_r += sig * normed[(r * 4u + s) * p.group + c0 + c];
            }
            mixed_out[r * p.group + c0 + c] = 0.25f * out_r;
        }
    }
}

#define HC_UP_MMA_KERNEL(NAME, BITS)                                                                              \
kernel void NAME(device const float* mix_down [[buffer(0)]], device const float* raw_inj [[buffer(1)]],          \
                 device const float* normed [[buffer(2)]], device const uint* up_w [[buffer(3)]],                 \
                 device const uint* up_s [[buffer(4)]], device const uint* up_b [[buffer(5)]],                    \
                 device float* mixed_out [[buffer(6)]], device float* inject_w_out [[buffer(7)]],                 \
                 constant HcUpMixMmaParams& p [[buffer(8)]],                                                      \
                 uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],                \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {           \
    threadgroup half sh_act[8 * 260];                                                                             \
    threadgroup half Bs[4 * 8 * 68];                                                                              \
    hc_up_mix_mma_body<BITS>(mix_down, raw_inj, normed, up_w, up_s, up_b, mixed_out, inject_w_out, p, sh_act, Bs, \
                             tg, t, sg, lane);                                                                    \
}

HC_UP_MMA_KERNEL(hc_up_mix_mma_q0, 0u)
HC_UP_MMA_KERNEL(hc_up_mix_mma_q3, 3u)
HC_UP_MMA_KERNEL(hc_up_mix_mma_q4, 4u)
HC_UP_MMA_KERNEL(hc_up_mix_mma_q5, 5u)
HC_UP_MMA_KERNEL(hc_up_mix_mma_q6, 6u)
HC_UP_MMA_KERNEL(hc_up_mix_mma_q8, 8u)

inline void mp_dequant_16_tg_f16_bits(uint bits, device const uint* w, uint w_rem, device const uint* s, uint s_rem,
                                      device const uint* b, uint b_rem, uint row_w, uint row_sb, uint col0,
                                      uint gs_shift, threadgroup half* dst) {
    switch (bits) {
        case 0u: mp_dequant_16_tg_f16<0u>(w, w_rem, s, s_rem, b, b_rem, row_w, row_sb, col0, gs_shift, dst); break;
        case 3u: mp_dequant_16_tg_f16<3u>(w, w_rem, s, s_rem, b, b_rem, row_w, row_sb, col0, gs_shift, dst); break;
        case 4u: mp_dequant_16_tg_f16<4u>(w, w_rem, s, s_rem, b, b_rem, row_w, row_sb, col0, gs_shift, dst); break;
        case 5u: mp_dequant_16_tg_f16<5u>(w, w_rem, s, s_rem, b, b_rem, row_w, row_sb, col0, gs_shift, dst); break;
        case 6u: mp_dequant_16_tg_f16<6u>(w, w_rem, s, s_rem, b, b_rem, row_w, row_sb, col0, gs_shift, dst); break;
        default: mp_dequant_16_tg_f16<8u>(w, w_rem, s, s_rem, b, b_rem, row_w, row_sb, col0, gs_shift, dst); break;
    }
}

// HC down+inject split-K8 MMA BN=8 for M <= 8: Grid (N_down / 8 + (has_inj ? 1 : 0), 1, 1), tg (256, 1, 1).
// 8 simdgroups independently scan disjoint K/8 slices with zero inter-SG barriers inside the K loop.
template <uint BITS>
inline void hc_down_inj_mma_body(
    device const float* x,
    device const uint* d_w, device const uint* d_s, device const uint* d_b,
    device const uint* i_w, device const uint* i_s, device const uint* i_b,
    device float* y_down, device float* y_inj,
    constant HcDownInjMmaParams& p,
    threadgroup half* As,   // [8][8 * 36]
    threadgroup half* Bs,   // [8][8 * 36]
    uint tg, uint t, uint sg, uint lane)
{
    const uint n_down_tgs = p.N_down >> 3;
    const bool is_inj = (tg >= n_down_tgs);
    if (is_inj && p.has_inj == 0u) return;

    const uint K = p.K;
    const uint nblk_k = K >> 5;  // K / 32
    const uint k_beg = ((nblk_k * sg) >> 3) << 5;
    const uint k_end = ((nblk_k * (sg + 1u)) >> 3) << 5;

    const uint n0 = is_inj ? 0u : (tg * 8u);
    const uint cols = is_inj ? p.N_inj : 8u;
    const uint bn = lane >> 1;      // 0..15; only 0..7 map to Bs_sg[8 * 36]
    const uint kh = lane & 1u;      // 0..1 -> 16 cols each within 32-element K chunk
    const bool b_valid = (bn < cols);
    const uint w_rem = is_inj ? p.i_w_rem : p.d_w_rem;
    const uint s_rem = is_inj ? p.i_s_rem : p.d_s_rem;
    const uint b_rem = is_inj ? p.i_b_rem : p.d_b_rem;
    const uint row_w = (n0 + bn) * (is_inj ? p.i_w_stride : p.d_w_stride);
    const uint row_s = (n0 + bn) * (is_inj ? p.i_s_stride : p.d_s_stride);
    const uint ibits = (p.p0 != 0u) ? p.p0 : BITS;
    device const uint* wp = is_inj ? i_w : d_w;
    device const uint* sp = is_inj ? i_s : d_s;
    device const uint* bp = is_inj ? i_b : d_b;

    threadgroup half* As_sg = As + sg * (8u * 36u);
    threadgroup half* Bs_sg = Bs + sg * (8u * 36u);
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = k_beg; k0 < k_end; k0 += 32u) {
        for (uint i = 0; i < 2u; ++i) {
            const uint idx4 = lane + i * 32u;
            const uint r = idx4 >> 3;
            const uint c = (idx4 & 7u) * 4u;
            const float4 fv = (r < p.M)
                ? *reinterpret_cast<device const float4*>(x + r * K + k0 + c)
                : float4(0.0f);
            *reinterpret_cast<threadgroup half4*>(&As_sg[r * 36u + c]) = half4(clamp(fv, -65504.0f, 65504.0f));
        }
        if (bn < 8u) {
            if (b_valid) {
                if (is_inj) {
                    mp_dequant_16_tg_f16_bits(ibits, wp, w_rem, sp, s_rem, bp, b_rem,
                                              row_w, row_s, k0 + kh * 16u, p.gs_shift, &Bs_sg[bn * 36u + kh * 16u]);
                } else {
                    mp_dequant_16_tg_f16<BITS>(wp, w_rem, sp, s_rem, bp, b_rem,
                                               row_w, row_s, k0 + kh * 16u, p.gs_shift, &Bs_sg[bn * 36u + kh * 16u]);
                }
            } else {
                *reinterpret_cast<threadgroup half4*>(&Bs_sg[bn * 36u + kh * 16u + 0u]) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&Bs_sg[bn * 36u + kh * 16u + 4u]) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&Bs_sg[bn * 36u + kh * 16u + 8u]) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&Bs_sg[bn * 36u + kh * 16u + 12u]) = half4(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint sk = 0; sk < 32u; sk += 8u) {
            simdgroup_matrix<half, 8, 8> a, b0;
            simdgroup_load(a, &As_sg[sk], 36u, ulong2(0, 0), false);
            simdgroup_load(b0, &Bs_sg[0u * 36u + sk], 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a, b0, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* Cs = reinterpret_cast<threadgroup float*>(Bs);  // 2304 halves = 1152 floats >= 8 * 8 * 9 = 576
    simdgroup_store(acc, Cs + sg * 72u, 9u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t < 64u) {
        const uint r = t >> 3;
        const uint c = t & 7u;
        if (r < p.M && c < cols) {
            float val = 0.0f;
            #pragma unroll
            for (uint s = 0; s < 8u; ++s) val += Cs[s * 72u + r * 9u + c];
            if (!is_inj && p.p1 != 0u) {
                const float v = val * 0.25f;
                val = v / (1.0f + exp(-v));
            }
            if (is_inj) y_inj[r * p.N_inj + c] = val;
            else y_down[r * p.N_down + n0 + c] = val;
        }
    }
}

#define HC_DOWN_INJ_MMA_KERNEL(NAME, BITS)                                                                          \
kernel void NAME(device const float* x [[buffer(0)]],                                                               \
                 device const uint* d_w [[buffer(1)]], device const uint* d_s [[buffer(2)]],                        \
                 device const uint* d_b [[buffer(3)]], device const uint* i_w [[buffer(4)]],                        \
                 device const uint* i_s [[buffer(5)]], device const uint* i_b [[buffer(6)]],                        \
                 device float* y_down [[buffer(7)]], device float* y_inj [[buffer(8)]],                             \
                 constant HcDownInjMmaParams& p [[buffer(9)]],                                                      \
                 uint tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],                  \
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {             \
    threadgroup half As[8 * 8 * 36];                                                                                \
    threadgroup half Bs[8 * 8 * 36];                                                                                \
    hc_down_inj_mma_body<BITS>(x, d_w, d_s, d_b, i_w, i_s, i_b, y_down, y_inj, p, As, Bs, tg, t, sg, lane);         \
}

HC_DOWN_INJ_MMA_KERNEL(hc_down_inj_mma_q0, 0u)
HC_DOWN_INJ_MMA_KERNEL(hc_down_inj_mma_q3, 3u)
HC_DOWN_INJ_MMA_KERNEL(hc_down_inj_mma_q4, 4u)
HC_DOWN_INJ_MMA_KERNEL(hc_down_inj_mma_q5, 5u)
HC_DOWN_INJ_MMA_KERNEL(hc_down_inj_mma_q6, 6u)
HC_DOWN_INJ_MMA_KERNEL(hc_down_inj_mma_q8, 8u)
