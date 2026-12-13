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
