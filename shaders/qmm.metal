// qmm.metal - MLX-affine quantized matmul (GEMV M=1, GEMV M<=8, tiled GEMM) + 8-bit embed lookup.
// All weight/scale/bias reads go through *_rem helpers so unaligned tensor offsets are bit-exact.
#include "qmm_common.h"

// ---------------------------------------------------------------------------------------------
// Embedding lookup (8-bit, row = token_id). Grid-stride over groups of 4 elements, any launch shape.
// ---------------------------------------------------------------------------------------------
kernel void embed_lookup_q8(
    device const uint* w            [[buffer(0)]],
    device const uint* scales       [[buffer(1)]],
    device const uint* biases       [[buffer(2)]],
    device float* out               [[buffer(3)]],
    constant EmbedParams& p         [[buffer(4)]],
    uint tid                        [[thread_position_in_grid]],
    uint nthreads                   [[threads_per_grid]])
{
    const uint row_w = p.token_id * p.w_stride_u32;
    const uint row_s = p.token_id * p.s_stride_u16;
    const uint k4n = p.K >> 2;
    for (uint k4 = tid; k4 < k4n; k4 += nthreads) {
        uint packed = load_u32_rem(w, p.w_rem, row_w + k4);
        uint g = row_s + ((k4 << 2) >> p.gs_shift);
        float s = load_bf16_rem(scales, p.s_rem, g);
        float b = load_bf16_rem(biases, p.b_rem, g);
        float4 v = dequant_8b_4(packed, s, b);
        out[(k4 << 2) + 0] = v.x;
        out[(k4 << 2) + 1] = v.y;
        out[(k4 << 2) + 2] = v.z;
        out[(k4 << 2) + 3] = v.w;
        if (p.tile_hc == 1u) {
            for (uint c = 1; c < 4u; ++c) {
                device float* o = out + c * p.K + (k4 << 2);
                o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GEMV helpers
// ---------------------------------------------------------------------------------------------
template <uint BITS>
constexpr uint qblk_elems() {
    return (BITS == 3u || BITS == 5u) ? 32u : (BITS == 6u ? 16u : (BITS == 4u ? 8u : 4u));
}

template <uint BITS>
inline void qdequant_block(device const uint* w, uint w_rem, uint wi, float s, float b, thread float* out) {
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

// acc[m] += dot(W[row, :], x[min(m, M-1), :]) over this lane's strided blocks (before simd_sum).
template <uint BITS, uint MM>
inline void gemv_row_q(
    device const float* x, device const uint* w, device const uint* scales, device const uint* biases,
    constant QmmParams& p, uint row, uint lane, thread float* acc)
{
    constexpr uint E = qblk_elems<BITS>();
    constexpr uint WPB = (E * BITS) >> 5;
    const uint K = p.K;
    const uint nblk = K / E;
    const uint row_w = row * p.w_stride_u32;
    const uint row_s = row * p.s_stride_u16;
    for (uint blk = lane; blk < nblk; blk += 32u) {
        const uint k0 = blk * E;
        const uint g = row_s + (k0 >> p.gs_shift);
        const float s = load_bf16_rem(scales, p.s_rem, g);
        const float b = load_bf16_rem(biases, p.b_rem, g);
        float vals[E];
        qdequant_block<BITS>(w, p.w_rem, row_w + blk * WPB, s, b, vals);
        for (uint m = 0; m < MM; ++m) {
            uint mr = min(m, p.M - 1u);
            device const float4* xv = reinterpret_cast<device const float4*>(x + mr * K + k0);
            float a = 0.0f;
            for (uint i = 0; i < E / 4u; ++i) {
                a += dot(float4(vals[4u * i], vals[4u * i + 1u], vals[4u * i + 2u], vals[4u * i + 3u]), xv[i]);
            }
            acc[m] += a;
        }
    }
}

template <uint MM>
inline void gemv_row_bf16(
    device const float* x, device const uint* w, constant QmmParams& p, uint row, uint lane, thread float* acc)
{
    const uint K = p.K;
    const uint row_w = row * p.w_stride_u32;
    for (uint c = lane * 4u; c < K; c += 128u) {
        float4 wv = float4(load_bf16_rem(w, p.w_rem, row_w + c),
                           load_bf16_rem(w, p.w_rem, row_w + c + 1u),
                           load_bf16_rem(w, p.w_rem, row_w + c + 2u),
                           load_bf16_rem(w, p.w_rem, row_w + c + 3u));
        for (uint m = 0; m < MM; ++m) {
            uint mr = min(m, p.M - 1u);
            float4 xv = *reinterpret_cast<device const float4*>(x + mr * K + c);
            acc[m] += dot(wv, xv);
        }
    }
}

template <uint MM>
inline void gemv_dispatch(
    device const float* x, device const uint* w, device const uint* scales, device const uint* biases,
    device float* y, constant QmmParams& p, uint tg_idx, uint tid_in_tg, uint lane)
{
    const uint sg_id = tid_in_tg >> 5;
    const uint n = tg_idx * 4u + sg_id;
    if (n >= p.N) return;
    const uint row = p.expert_offset_rows + n;
    float acc[MM];
    for (uint m = 0; m < MM; ++m) acc[m] = 0.0f;
    switch (p.bits) {
        case 0u: gemv_row_bf16<MM>(x, w, p, row, lane, acc); break;
        case 3u: gemv_row_q<3u, MM>(x, w, scales, biases, p, row, lane, acc); break;
        case 4u: gemv_row_q<4u, MM>(x, w, scales, biases, p, row, lane, acc); break;
        case 5u: gemv_row_q<5u, MM>(x, w, scales, biases, p, row, lane, acc); break;
        case 6u: gemv_row_q<6u, MM>(x, w, scales, biases, p, row, lane, acc); break;
        default: gemv_row_q<8u, MM>(x, w, scales, biases, p, row, lane, acc); break;
    }
    for (uint m = 0; m < MM; ++m) {
        float r = simd_sum(acc[m]);
        if (lane == 0u && m < p.M) y[m * p.N + n] = r;
    }
}

kernel void qmm_gemv_m1(
    device const float* x           [[buffer(0)]],
    device const uint* w            [[buffer(1)]],
    device const uint* scales       [[buffer(2)]],
    device const uint* biases       [[buffer(3)]],
    device float* y                 [[buffer(4)]],
    constant QmmParams& p           [[buffer(5)]],
    uint3 tg_pos                    [[threadgroup_position_in_grid]],
    uint tid_in_tg                  [[thread_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    gemv_dispatch<1u>(x, w, scales, biases, y, p, tg_pos.x, tid_in_tg, lane);
}

kernel void qmm_gemv_m4(
    device const float* x           [[buffer(0)]],
    device const uint* w            [[buffer(1)]],
    device const uint* scales       [[buffer(2)]],
    device const uint* biases       [[buffer(3)]],
    device float* y                 [[buffer(4)]],
    constant QmmParams& p           [[buffer(5)]],
    uint3 tg_pos                    [[threadgroup_position_in_grid]],
    uint tid_in_tg                  [[thread_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    if (p.M <= 4u) {
        gemv_dispatch<4u>(x, w, scales, biases, y, p, tg_pos.x, tid_in_tg, lane);
    } else {
        gemv_dispatch<8u>(x, w, scales, biases, y, p, tg_pos.x, tid_in_tg, lane);
    }
}

// ---------------------------------------------------------------------------------------------
// Tiled GEMM for prefill: y[M,N] = x[M,K] * W[N,K]^T.
// Uses cooperative 32-element block dequantization + hardware simdgroup_float8x8 MMA.
// Launch: grid = (ceil(N/32), ceil(M/32), 1), tg = (128, 1, 1).
// K must be divisible by 32.
// ---------------------------------------------------------------------------------------------
kernel void qmm_gemm_tiled(
    device const float* x           [[buffer(0)]],
    device const uint* w            [[buffer(1)]],
    device const uint* scales       [[buffer(2)]],
    device const uint* biases       [[buffer(3)]],
    device float* y                 [[buffer(4)]],
    constant QmmParams& p           [[buffer(5)]],
    uint3 tg_pos                    [[threadgroup_position_in_grid]],
    uint t                          [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]])
{
    constexpr uint BM = 32, BN = 32, BK = 32;
    threadgroup float As[BM][BK + 1u];
    threadgroup float Bs[BN][BK + 1u];

    const uint n0 = tg_pos.x * BN;
    const uint m0 = tg_pos.y * BM;
    const uint K = p.K;

    const uint sg_y = sg_id >> 1;  // 0..1 -> 16 rows
    const uint sg_x = sg_id & 1u;  // 0..1 -> 16 cols

    simdgroup_float8x8 acc[2][2];
    for (uint r = 0; r < 2u; ++r) {
        for (uint c = 0; c < 2u; ++c) {
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < K; k0 += BK) {
        // Stage A: 128 threads x 8 floats = 32x32 tile
        for (uint i = 0; i < 8u; ++i) {
            uint idx = t + i * 128u;
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint gm = m0 + r;
            As[r][c] = (gm < p.M) ? x[gm * K + k0 + c] : 0.0f;
        }

        // Stage B: threads 0..31 each unpack one 32-element row of Bs[32][32]
        if (t < BN) {
            uint gn = n0 + t;
            if (gn < p.N) {
                uint row = p.expert_offset_rows + gn;
                uint row_w = row * p.w_stride_u32;
                uint row_s = row * p.s_stride_u16;
                float vals[32];
                if (p.bits == 0u) {
                    uint wbase = row_w + k0;
                    for (uint i = 0; i < 32u; ++i) {
                        vals[i] = load_bf16_rem(w, p.w_rem, wbase + i);
                    }
                } else {
                    uint g = row_s + (k0 >> p.gs_shift);
                    float s = load_bf16_rem(scales, p.s_rem, g);
                    float b = load_bf16_rem(biases, p.b_rem, g);
                    if (p.bits == 3u) {
                        uint wi = row_w + (k0 >> 5) * 3u;
                        dequant_3b_32(load_u32_rem(w, p.w_rem, wi),
                                      load_u32_rem(w, p.w_rem, wi + 1u),
                                      load_u32_rem(w, p.w_rem, wi + 2u), s, b, vals);
                    } else if (p.bits == 4u) {
                        uint wi = row_w + (k0 >> 3);
                        for (uint c4 = 0; c4 < 4u; ++c4) {
                            dequant_4b_8(load_u32_rem(w, p.w_rem, wi + c4), s, b, &vals[c4 * 8u]);
                        }
                    } else if (p.bits == 5u) {
                        uint wi = row_w + (k0 >> 5) * 5u;
                        dequant_5b_32(load_u32_rem(w, p.w_rem, wi),
                                      load_u32_rem(w, p.w_rem, wi + 1u),
                                      load_u32_rem(w, p.w_rem, wi + 2u),
                                      load_u32_rem(w, p.w_rem, wi + 3u),
                                      load_u32_rem(w, p.w_rem, wi + 4u), s, b, vals);
                    } else if (p.bits == 6u) {
                        uint wi = row_w + (k0 >> 4) * 3u;
                        dequant_6b_16(load_u32_rem(w, p.w_rem, wi),
                                      load_u32_rem(w, p.w_rem, wi + 1u),
                                      load_u32_rem(w, p.w_rem, wi + 2u), s, b, &vals[0]);
                        dequant_6b_16(load_u32_rem(w, p.w_rem, wi + 3u),
                                      load_u32_rem(w, p.w_rem, wi + 4u),
                                      load_u32_rem(w, p.w_rem, wi + 5u), s, b, &vals[16]);
                    } else {
                        uint wi = row_w + (k0 >> 2);
                        for (uint c8 = 0; c8 < 8u; ++c8) {
                            float4 v4 = dequant_8b_4(load_u32_rem(w, p.w_rem, wi + c8), s, b);
                            vals[c8 * 4u + 0u] = v4.x;
                            vals[c8 * 4u + 1u] = v4.y;
                            vals[c8 * 4u + 2u] = v4.z;
                            vals[c8 * 4u + 3u] = v4.w;
                        }
                    }
                }
                for (uint i = 0; i < 32u; ++i) Bs[t][i] = vals[i];
            } else {
                for (uint i = 0; i < 32u; ++i) Bs[t][i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sk = 0; sk < BK; sk += 8u) {
            simdgroup_float8x8 a_f[2], b_f[2];
            for (uint r = 0; r < 2u; ++r) {
                simdgroup_load(a_f[r], &As[sg_y * 16u + r * 8u][sk], BK + 1u, ulong2(0, 0), false);
            }
            for (uint c = 0; c < 2u; ++c) {
                simdgroup_load(b_f[c], &Bs[sg_x * 16u + c * 8u][sk], BK + 1u, ulong2(0, 0), true);
            }
            for (uint r = 0; r < 2u; ++r) {
                for (uint c = 0; c < 2u; ++c) {
                    simdgroup_multiply_accumulate(acc[r][c], a_f[r], b_f[c], acc[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store via As[32][33] staging for bounds-safe global writes.
    for (uint r = 0; r < 2u; ++r) {
        for (uint c = 0; c < 2u; ++c) {
            simdgroup_store(acc[r][c], &As[sg_y * 16u + r * 8u][sg_x * 16u + c * 8u], BK + 1u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < 8u; ++i) {
        uint idx = t + i * 128u;
        uint r = idx >> 5;
        uint c = idx & 31u;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            y[gm * p.N + gn] = As[r][c];
        }
    }
}
