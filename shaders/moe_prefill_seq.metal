#include "moe_prefill_common.h"

// ---------------------------------------------------------------------------------------------
// 7. Zero-spill FP16 FlashAttention-2 causal gated GQA (sparse == 0 only):
//    BQ=16, BK=32, 2x dh=128 halves (19.7 KiB TG, do_acc[8]). Grid (16, ceil(M/16), 1), tg (128,1,1).
//    Pure FP32 online softmax + half8x8 MMA -> FP32 acc.
// ---------------------------------------------------------------------------------------------
kernel void qsa_sdpa_prefill(device const float* Q          [[buffer(0)]],   // [M, 16, 256]
                             device const float* q_proj_out [[buffer(1)]],   // gate at [t, hq, 256..511]
                             device const half* k_cache     [[buffer(2)]],   // [2, cache_stride, 256] FP16
                             device const half* v_cache     [[buffer(3)]],
                             device float* gated_out        [[buffer(4)]],   // [M, 4096]
                             constant MoePrefillQsaParams& p [[buffer(5)]],
                             uint2 tg   [[threadgroup_position_in_grid]],
                             uint tid   [[thread_index_in_threadgroup]],
                             uint sg    [[simdgroup_index_in_threadgroup]],
                             uint lane  [[thread_index_in_simdgroup]]) {
    threadgroup half Qs[16][264];    //  8.25 KiB
    threadgroup half KV[32][132];    //  8.25 KiB (32*132*2 == 16*132*4 = 8448 B for float dO_f[16][132])
    threadgroup float S_sh[16][33];  //  2.06 KiB
    threadgroup half P_sh[16][36];   //  1.125 KiB

    const uint hq = tg.x;
    const uint hk = hq >> 3;
    const uint q_base = tg.y * 16u;
    const uint kv_total = p.offset + p.M;
    const uint max_k = min(p.offset + q_base + 16u, kv_total);
    const uint sg_r = sg >> 1;
    const uint sg_c = sg & 1u;

    device const half* kbase = k_cache + hk * p.cache_stride * 256u;
    device const half* vbase = v_cache + hk * p.cache_stride * 256u;

    // Preload Q tile [16, 256] as half4 (128 threads x 8 float4s = 1024 float4s).
    for (uint i = 0; i < 8u; ++i) {
        const uint idx4 = tid + i * 128u;
        const uint r = idx4 >> 6;
        const uint d4 = idx4 & 63u;
        const uint row = q_base + r;
        const float4 qv = (row < p.M)
            ? reinterpret_cast<device const float4*>(Q + (row * 16u + hq) * 256u)[d4]
            : float4(0.0f);
        *reinterpret_cast<threadgroup half4*>(&Qs[r][d4 * 4u]) = half4(clamp(qv, -65504.0f, 65504.0f));
    }

    float4 o0[4], o1[4];
    float m_run[4], l_run[4];
    for (uint r = 0; r < 4u; ++r) {
        o0[r] = float4(0.0f);
        o1[r] = float4(0.0f);
        m_run[r] = -INFINITY;
        l_run[r] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0; k0 < max_k; k0 += 32u) {
        // ---- S = Q @ K^T (16x32) streamed in 2 x 128-dim halves via half MMA -> FP32 acc ----
        simdgroup_float8x8 s_acc[2];
        s_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        s_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dh = 0; dh < 256u; dh += 128u) {
            for (uint i = 0; i < 8u; ++i) {
                const uint idx4 = tid + i * 128u;  // 1024 float4s -> 32 x 32 float4s
                const uint r = idx4 >> 5;
                const uint d4 = idx4 & 31u;
                const uint k = k0 + r;
                const half4 kv = (k < kv_total)
                    ? reinterpret_cast<device const half4*>(kbase + k * 256u + dh)[d4]
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&KV[r][d4 * 4u]) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint sk = 0; sk < 128u; sk += 8u) {
                simdgroup_matrix<half, 8, 8> q_m, k0_m, k1_m;
                simdgroup_load(q_m, &Qs[sg_r * 8u][dh + sk], 264u, ulong2(0, 0), false);
                simdgroup_load(k0_m, &KV[sg_c * 16u + 0u][sk], 132u, ulong2(0, 0), true);
                simdgroup_load(k1_m, &KV[sg_c * 16u + 8u][sk], 132u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc[0], q_m, k0_m, s_acc[0]);
                simdgroup_multiply_accumulate(s_acc[1], q_m, k1_m, s_acc[1]);
            }
            if (dh == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(s_acc[0], &S_sh[sg_r * 8u][sg_c * 16u + 0u], 33u);
        simdgroup_store(s_acc[1], &S_sh[sg_r * 8u][sg_c * 16u + 8u], 33u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- causal mask + FP32 blockwise online softmax across all 32 lanes (BK = 32) ----
        float row_corr[4];
        for (uint r = 0; r < 4u; ++r) {
            const uint row = q_base + sg * 4u + r;
            const uint qpos = p.offset + row;
            const uint k = k0 + lane;
            const bool valid = (row < p.M) && (k <= qpos);
            const float s = valid ? (S_sh[sg * 4u + r][lane] * 0.0625f) : -INFINITY;
            const float m_blk = simd_max(s);
            float corr = 1.0f;
            float pr = 0.0f;
            if (m_blk > -INFINITY) {
                const float m_new = max(m_run[r], m_blk);
                corr = (m_run[r] == -INFINITY) ? 0.0f : precise::exp(m_run[r] - m_new);
                pr = valid ? precise::exp(s - m_new) : 0.0f;
                const float l_blk = simd_sum(pr);
                l_run[r] = l_run[r] * corr + l_blk;
                m_run[r] = m_new;
            }
            row_corr[r] = corr;
            P_sh[sg * 4u + r][lane] = half(pr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- dO = P @ V (16x256) streamed in 2 x 128-dim halves via half MMA -> FP32 acc (do_acc[8], zero spill) ----
        threadgroup float* dO_f = reinterpret_cast<threadgroup float*>(&KV[0][0]);
        for (uint dh = 0; dh < 256u; dh += 128u) {
            for (uint i = 0; i < 8u; ++i) {
                const uint idx4 = tid + i * 128u;
                const uint r = idx4 >> 5;
                const uint d4 = idx4 & 31u;
                const uint k = k0 + r;
                const half4 vv = (k < kv_total)
                    ? reinterpret_cast<device const half4*>(vbase + k * 256u + dh)[d4]
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&KV[r][d4 * 4u]) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 do_acc[8];
            for (uint j = 0; j < 8u; ++j) do_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint sk = 0; sk < 32u; sk += 8u) {
                simdgroup_matrix<half, 8, 8> p_m;
                simdgroup_load(p_m, &P_sh[sg_r * 8u][sk], 36u, ulong2(0, 0), false);
                for (uint j = 0; j < 8u; ++j) {
                    simdgroup_matrix<half, 8, 8> v_m;
                    simdgroup_load(v_m, &KV[sk][sg_c * 64u + j * 8u], 132u, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(do_acc[j], p_m, v_m, do_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint j = 0; j < 8u; ++j) {
                simdgroup_store(do_acc[j], dO_f + (sg_r * 8u) * 132u + sg_c * 64u + j * 8u, 132u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((lane >> 4) == (dh >> 7)) {
                const uint d_loc = (lane & 15u) * 8u;
                for (uint r = 0; r < 4u; ++r) {
                    const threadgroup float4* dv = reinterpret_cast<const threadgroup float4*>(dO_f + (sg * 4u + r) * 132u + d_loc);
                    o0[r] = o0[r] * row_corr[r] + dv[0];
                    o1[r] = o1[r] * row_corr[r] + dv[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint r = 0; r < 4u; ++r) {
        const uint row = q_base + sg * 4u + r;
        if (row < p.M) {
            const float inv_l = l_run[r];
            device const float4* gp = reinterpret_cast<device const float4*>(
                q_proj_out + (row * 16u + hq) * 512u + 256u + lane * 8u);
            const float4 g0 = gp[0];
            const float4 g1 = gp[1];
            const float4 s0 = 1.0f / (1.0f + precise::exp(-g0));
            const float4 s1 = 1.0f / (1.0f + precise::exp(-g1));
            device float4* op = reinterpret_cast<device float4*>(gated_out + row * 4096u + hq * 256u + lane * 8u);
            op[0] = (o0[r] / inv_l) * s0;
            op[1] = (o1[r] / inv_l) * s1;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 7b. Zero-spill FP16 MMA sparse QSA prefill (GQA-8, BK = 32 = 8 selected blocks/iter).
//     Grid: M*2 TGs (tg = t*2 + hk), tg (128, 1, 1) = 4 simdgroups. 14.0 KiB TG memory.
//     All 8 Q heads of KV head hk share Qs[8][264] and KV[32][132] (half8x8 MMA -> FP32 acc).
// ---------------------------------------------------------------------------------------------
kernel void qsa_sdpa_sparse_gqa8_mma(device const float* Q          [[buffer(0)]],   // [M, 16, 256]
                                     device const float* q_proj_out [[buffer(1)]],   // gate at [t, hq, 256..511]
                                     device const half* k_cache     [[buffer(2)]],   // [2, cache_stride, 256] FP16
                                     device const half* v_cache     [[buffer(3)]],
                                     device const int* selected     [[buffer(4)]],   // [M, 512]
                                     device float* gated_out        [[buffer(5)]],   // [M, 4096]
                                     constant MoePrefillQsaParams& p [[buffer(6)]],
                                     uint tg   [[threadgroup_position_in_grid]],
                                     uint tid  [[thread_index_in_threadgroup]],
                                     uint sg   [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half Qs[8][264];     // 4.125 KiB
    threadgroup half KV[32][132];    // 8.25 KiB (reused as float dO_f[8][132] = 4.125 KiB)
    threadgroup float S_sh[8][33];   // 1.03 KiB
    threadgroup half P_sh[8][36];    // 0.56 KiB
    threadgroup int blk_sh[8];       // 32 B

    const uint t = tg >> 1;
    const uint hk = tg & 1u;
    const uint qpos = p.offset + t;
    const uint cc = (qpos + 1u) / 4u;
    const uint tail_base = cc * 4u;
    const uint tail_len = (qpos + 1u) - tail_base;
    device const int* sel = selected + t * 512u;
    device const half* kbase = k_cache + hk * p.cache_stride * 256u;
    device const half* vbase = v_cache + hk * p.cache_stride * 256u;

    for (uint i = 0; i < 4u; ++i) {
        const uint idx4 = tid + i * 128u;
        const uint r = idx4 >> 6;
        const uint d4 = idx4 & 63u;
        const float4 qv = reinterpret_cast<device const float4*>(Q + (t * 16u + hk * 8u + r) * 256u)[d4];
        *reinterpret_cast<threadgroup half4*>(&Qs[r][d4 * 4u]) = half4(clamp(qv, -65504.0f, 65504.0f));
    }

    float4 o0[2] = {float4(0.0f), float4(0.0f)};
    float4 o1[2] = {float4(0.0f), float4(0.0f)};
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint bi = 0u; bi < 512u; bi += 8u) {
        if (tid < 8u) {
            const int b = sel[bi + tid];
            blk_sh[tid] = (b >= 0 && uint(b) < cc) ? b : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint any_valid = 0u;
        for (uint j = 0; j < 8u; ++j) any_valid |= (blk_sh[j] >= 0) ? 1u : 0u;
        if (any_valid == 0u) continue;

        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dh = 0u; dh < 256u; dh += 128u) {
            for (uint i = 0; i < 8u; ++i) {
                const uint idx4 = tid + i * 128u;
                const uint r = idx4 >> 5;
                const uint d4 = idx4 & 31u;
                const int b = blk_sh[r >> 2];
                const half4 kv = (b >= 0)
                    ? reinterpret_cast<device const half4*>(kbase + (uint(b) * 4u + (r & 3u)) * 256u + dh)[d4]
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&KV[r][d4 * 4u]) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint sk = 0u; sk < 128u; sk += 8u) {
                simdgroup_matrix<half, 8, 8> q_m, k_m;
                simdgroup_load(q_m, &Qs[0][dh + sk], 264u, ulong2(0, 0), false);
                simdgroup_load(k_m, &KV[sg * 8u][sk], 132u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, q_m, k_m, s_acc);
            }
            if (dh == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(s_acc, &S_sh[0][sg * 8u], 33u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_corr[2];
        const bool lane_valid = (blk_sh[lane >> 2] >= 0);
        for (uint r = 0u; r < 2u; ++r) {
            const uint h = sg * 2u + r;
            const float s = lane_valid ? (S_sh[h][lane] * 0.0625f) : -INFINITY;
            const float m_blk = simd_max(s);
            float corr = 1.0f;
            float pr = 0.0f;
            if (m_blk > -INFINITY) {
                const float m_new = max(m_run[r], m_blk);
                corr = (m_run[r] == -INFINITY) ? 0.0f : precise::exp(m_run[r] - m_new);
                pr = lane_valid ? precise::exp(s - m_new) : 0.0f;
                const float l_blk = simd_sum(pr);
                l_run[r] = l_run[r] * corr + l_blk;
                m_run[r] = m_new;
            }
            row_corr[r] = corr;
            P_sh[h][lane] = half(pr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float* dO_f = reinterpret_cast<threadgroup float*>(&KV[0][0]);
        for (uint dh = 0u; dh < 256u; dh += 128u) {
            for (uint i = 0; i < 8u; ++i) {
                const uint idx4 = tid + i * 128u;
                const uint r = idx4 >> 5;
                const uint d4 = idx4 & 31u;
                const int b = blk_sh[r >> 2];
                const half4 vv = (b >= 0)
                    ? reinterpret_cast<device const half4*>(vbase + (uint(b) * 4u + (r & 3u)) * 256u + dh)[d4]
                    : half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(&KV[r][d4 * 4u]) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 do_acc[4];
            for (uint j = 0u; j < 4u; ++j) do_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint sk = 0u; sk < 32u; sk += 8u) {
                simdgroup_matrix<half, 8, 8> p_m;
                simdgroup_load(p_m, &P_sh[0][sk], 36u, ulong2(0, 0), false);
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<half, 8, 8> v_m;
                    simdgroup_load(v_m, &KV[sk][sg * 32u + j * 8u], 132u, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(do_acc[j], p_m, v_m, do_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(do_acc[j], dO_f + sg * 32u + j * 8u, 132u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((lane >> 4) == (dh >> 7)) {
                const uint d_loc = (lane & 15u) * 8u;
                for (uint r = 0u; r < 2u; ++r) {
                    const threadgroup float4* dv =
                        reinterpret_cast<const threadgroup float4*>(dO_f + (sg * 2u + r) * 132u + d_loc);
                    o0[r] = o0[r] * row_corr[r] + dv[0];
                    o1[r] = o1[r] * row_corr[r] + dv[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tail_len > 0u) {
        const uint d0 = lane * 8u;
        for (uint j = 0u; j < tail_len; ++j) {
            const uint k = tail_base + j;
            const float4 k0 = float4(*reinterpret_cast<device const half4*>(kbase + k * 256u + d0));
            const float4 k1 = float4(*reinterpret_cast<device const half4*>(kbase + k * 256u + d0 + 4u));
            const float4 v0 = float4(*reinterpret_cast<device const half4*>(vbase + k * 256u + d0));
            const float4 v1 = float4(*reinterpret_cast<device const half4*>(vbase + k * 256u + d0 + 4u));
            for (uint r = 0u; r < 2u; ++r) {
                const uint h = sg * 2u + r;
                const float4 q0 = float4(*reinterpret_cast<threadgroup const half4*>(&Qs[h][d0]));
                const float4 q1 = float4(*reinterpret_cast<threadgroup const half4*>(&Qs[h][d0 + 4u]));
                const float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * 0.0625f;
                const float m_new = max(m_run[r], s);
                const float corr = (m_run[r] == -INFINITY) ? 0.0f : precise::exp(m_run[r] - m_new);
                const float pr = precise::exp(s - m_new);
                l_run[r] = l_run[r] * corr + pr;
                o0[r] = o0[r] * corr + pr * v0;
                o1[r] = o1[r] * corr + pr * v1;
                m_run[r] = m_new;
            }
        }
    }

    for (uint r = 0u; r < 2u; ++r) {
        const uint hq = hk * 8u + sg * 2u + r;
        const float inv_l = (l_run[r] > 0.0f) ? (1.0f / l_run[r]) : 0.0f;
        device const float4* gp =
            reinterpret_cast<device const float4*>(q_proj_out + (t * 16u + hq) * 512u + 256u + lane * 8u);
        const float4 s0 = 1.0f / (1.0f + precise::exp(-gp[0]));
        const float4 s1 = 1.0f / (1.0f + precise::exp(-gp[1]));
        device float4* op = reinterpret_cast<device float4*>(gated_out + t * 4096u + hq * 256u + lane * 8u);
        op[0] = (o0[r] * inv_l) * s0;
        op[1] = (o1[r] * inv_l) * s1;
    }
}

// Q8/g64 KV-cache variant of qsa_sdpa_sparse_gqa8_mma.
kernel void qsa_sdpa_sparse_gqa8_q8_mma(device const float* Q          [[buffer(0)]],
                                        device const float* q_proj_out [[buffer(1)]],
                                        device const char* k_cache     [[buffer(2)]],
                                        device const char* v_cache     [[buffer(3)]],
                                        device const int* selected     [[buffer(4)]],
                                        device float* gated_out        [[buffer(5)]],
                                        device const half* k_scale     [[buffer(6)]],
                                        device const half* v_scale     [[buffer(7)]],
                                        constant MoePrefillQsaParams& p [[buffer(8)]],
                                        uint tg   [[threadgroup_position_in_grid]],
                                        uint tid  [[thread_index_in_threadgroup]],
                                        uint sg   [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half Qs[8][264];
    threadgroup half KV[32][132];
    threadgroup float S_sh[8][33];
    threadgroup half P_sh[8][36];
    threadgroup int blk_sh[8];

    const uint t = tg >> 1;
    const uint hk = tg & 1u;
    const uint qpos = p.offset + t;
    const uint cc = (qpos + 1u) / 4u;
    const uint tail_base = cc * 4u;
    const uint tail_len = (qpos + 1u) - tail_base;
    device const int* sel = selected + t * 512u;
    device const char* kbase = k_cache + hk * p.cache_stride * 256u;
    device const char* vbase = v_cache + hk * p.cache_stride * 256u;
    device const half* ksb = k_scale + hk * p.cache_stride * 4u;
    device const half* vsb = v_scale + hk * p.cache_stride * 4u;

    for (uint i = 0; i < 4u; ++i) {
        const uint idx4 = tid + i * 128u;
        const uint r = idx4 >> 6;
        const uint d4 = idx4 & 63u;
        const float4 qv = reinterpret_cast<device const float4*>(Q + (t * 16u + hk * 8u + r) * 256u)[d4];
        *reinterpret_cast<threadgroup half4*>(&Qs[r][d4 * 4u]) = half4(clamp(qv, -65504.0f, 65504.0f));
    }

    float4 o0[2] = {float4(0.0f), float4(0.0f)};
    float4 o1[2] = {float4(0.0f), float4(0.0f)};
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint bi = 0u; bi < 512u; bi += 8u) {
        if (tid < 8u) {
            const int b = sel[bi + tid];
            blk_sh[tid] = (b >= 0 && uint(b) < cc) ? b : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint any_valid = 0u;
        for (uint j = 0; j < 8u; ++j) any_valid |= (blk_sh[j] >= 0) ? 1u : 0u;
        if (any_valid == 0u) continue;

        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dh = 0u; dh < 256u; dh += 128u) {
            for (uint i = 0; i < 8u; ++i) {
                const uint idx4 = tid + i * 128u;
                const uint r = idx4 >> 5;
                const uint d4 = idx4 & 31u;
                const int b = blk_sh[r >> 2];
                half4 kv = half4(0.0h);
                if (b >= 0) {
                    const uint k = uint(b) * 4u + (r & 3u);
                    const half sc = ksb[k * 4u + ((dh + d4 * 4u) >> 6)];
                    const char4 q4 = reinterpret_cast<device const char4*>(kbase + k * 256u + dh)[d4];
                    kv = half4(q4) * sc;
                }
                *reinterpret_cast<threadgroup half4*>(&KV[r][d4 * 4u]) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint sk = 0u; sk < 128u; sk += 8u) {
                simdgroup_matrix<half, 8, 8> q_m, k_m;
                simdgroup_load(q_m, &Qs[0][dh + sk], 264u, ulong2(0, 0), false);
                simdgroup_load(k_m, &KV[sg * 8u][sk], 132u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, q_m, k_m, s_acc);
            }
            if (dh == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(s_acc, &S_sh[0][sg * 8u], 33u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_corr[2];
        const bool lane_valid = (blk_sh[lane >> 2] >= 0);
        for (uint r = 0u; r < 2u; ++r) {
            const uint h = sg * 2u + r;
            const float s = lane_valid ? (S_sh[h][lane] * 0.0625f) : -INFINITY;
            const float m_blk = simd_max(s);
            float corr = 1.0f;
            float pr = 0.0f;
            if (m_blk > -INFINITY) {
                const float m_new = max(m_run[r], m_blk);
                corr = (m_run[r] == -INFINITY) ? 0.0f : precise::exp(m_run[r] - m_new);
                pr = lane_valid ? precise::exp(s - m_new) : 0.0f;
                const float l_blk = simd_sum(pr);
                l_run[r] = l_run[r] * corr + l_blk;
                m_run[r] = m_new;
            }
            row_corr[r] = corr;
            P_sh[h][lane] = half(pr);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float* dO_f = reinterpret_cast<threadgroup float*>(&KV[0][0]);
        for (uint dh = 0u; dh < 256u; dh += 128u) {
            for (uint i = 0; i < 8u; ++i) {
                const uint idx4 = tid + i * 128u;
                const uint r = idx4 >> 5;
                const uint d4 = idx4 & 31u;
                const int b = blk_sh[r >> 2];
                half4 vv = half4(0.0h);
                if (b >= 0) {
                    const uint k = uint(b) * 4u + (r & 3u);
                    const half sc = vsb[k * 4u + ((dh + d4 * 4u) >> 6)];
                    const char4 q4 = reinterpret_cast<device const char4*>(vbase + k * 256u + dh)[d4];
                    vv = half4(q4) * sc;
                }
                *reinterpret_cast<threadgroup half4*>(&KV[r][d4 * 4u]) = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 do_acc[4];
            for (uint j = 0u; j < 4u; ++j) do_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint sk = 0u; sk < 32u; sk += 8u) {
                simdgroup_matrix<half, 8, 8> p_m;
                simdgroup_load(p_m, &P_sh[0][sk], 36u, ulong2(0, 0), false);
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_matrix<half, 8, 8> v_m;
                    simdgroup_load(v_m, &KV[sk][sg * 32u + j * 8u], 132u, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(do_acc[j], p_m, v_m, do_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_store(do_acc[j], dO_f + sg * 32u + j * 8u, 132u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if ((lane >> 4) == (dh >> 7)) {
                const uint d_loc = (lane & 15u) * 8u;
                for (uint r = 0u; r < 2u; ++r) {
                    const threadgroup float4* dv =
                        reinterpret_cast<const threadgroup float4*>(dO_f + (sg * 2u + r) * 132u + d_loc);
                    o0[r] = o0[r] * row_corr[r] + dv[0];
                    o1[r] = o1[r] * row_corr[r] + dv[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tail_len > 0u) {
        const uint d0 = lane * 8u;
        const uint grp = d0 >> 6;
        for (uint j = 0u; j < tail_len; ++j) {
            const uint k = tail_base + j;
            const float ks = float(ksb[k * 4u + grp]);
            const float vs = float(vsb[k * 4u + grp]);
            const float4 k0 = float4(*reinterpret_cast<device const char4*>(kbase + k * 256u + d0)) * ks;
            const float4 k1 = float4(*reinterpret_cast<device const char4*>(kbase + k * 256u + d0 + 4u)) * ks;
            const float4 v0 = float4(*reinterpret_cast<device const char4*>(vbase + k * 256u + d0)) * vs;
            const float4 v1 = float4(*reinterpret_cast<device const char4*>(vbase + k * 256u + d0 + 4u)) * vs;
            for (uint r = 0u; r < 2u; ++r) {
                const uint h = sg * 2u + r;
                const float4 q0 = float4(*reinterpret_cast<threadgroup const half4*>(&Qs[h][d0]));
                const float4 q1 = float4(*reinterpret_cast<threadgroup const half4*>(&Qs[h][d0 + 4u]));
                const float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * 0.0625f;
                const float m_new = max(m_run[r], s);
                const float corr = (m_run[r] == -INFINITY) ? 0.0f : precise::exp(m_run[r] - m_new);
                const float pr = precise::exp(s - m_new);
                l_run[r] = l_run[r] * corr + pr;
                o0[r] = o0[r] * corr + pr * v0;
                o1[r] = o1[r] * corr + pr * v1;
                m_run[r] = m_new;
            }
        }
    }

    for (uint r = 0u; r < 2u; ++r) {
        const uint hq = hk * 8u + sg * 2u + r;
        const float inv_l = (l_run[r] > 0.0f) ? (1.0f / l_run[r]) : 0.0f;
        device const float4* gp =
            reinterpret_cast<device const float4*>(q_proj_out + (t * 16u + hq) * 512u + 256u + lane * 8u);
        const float4 s0 = 1.0f / (1.0f + precise::exp(-gp[0]));
        const float4 s1 = 1.0f / (1.0f + precise::exp(-gp[1]));
        device float4* op = reinterpret_cast<device float4*>(gated_out + t * 4096u + hq * 256u + lane * 8u);
        op[0] = (o0[r] * inv_l) * s0;
        op[1] = (o1[r] * inv_l) * s1;
    }
}

// ---------------------------------------------------------------------------------------------
// 8. Chunked WY Parallel Gated DeltaNet prefill (C = 32, FP32 MMA).
// ---------------------------------------------------------------------------------------------
struct GdnWyParams {
    uint M;
    uint _p0;
    uint _p1;
    uint _p2;
};

// Grid (32, (M+31)/32, 1), tg (128,1,1): one TG per (hv, 32-token chunk).
kernel void gdn_wy_prep(device const float* k_norm   [[buffer(0)]],  // [M, 16, 128]
                        device const float* conv_out [[buffer(1)]],  // [M, 8192], v at +4096
                        device const float* g        [[buffer(2)]],  // [M, 32]
                        device const float* beta     [[buffer(3)]],  // [M, 32]
                        device float* w_out          [[buffer(4)]],  // [M, 32, 128]
                        device float* u_out          [[buffer(5)]],  // [M, 32, 128]
                        device float* l_out          [[buffer(6)]],  // [M, 32] (cum log g within chunk)
                        constant GdnWyParams& p      [[buffer(7)]],
                        uint2 tg   [[threadgroup_position_in_grid]],
                        uint tid   [[thread_index_in_threadgroup]],
                        uint sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float K_sh[32][129];  // also reused as V_sh
    threadgroup float A_sh[32][33];   // [i][j] + staging
    threadgroup float M_sh[32][33];   // (I + A)^{-1}
    threadgroup float L_sh[32];
    threadgroup float B_sh[32];

    const uint hv = tg.x;
    const uint hk = hv >> 1;
    const uint c0 = tg.y * 32u;
    const uint C = min(32u, p.M - c0);
    const uint sg_r = sg >> 1;  // 0..1 -> 16 rows
    const uint sg_c = sg & 1u;  // 0..1 -> 16 cols

    if (tid == 0u) {
        float cum = 0.0f;
        for (uint i = 0; i < 32u; ++i) {
            if (i < C) {
                const uint idx = (c0 + i) * 32u + hv;
                const float gv = max(g[idx], 1e-30f);
                cum += precise::log(gv);
                L_sh[i] = cum;
                B_sh[i] = beta[idx];
                l_out[idx] = cum;
            } else {
                L_sh[i] = cum;
                B_sh[i] = 0.0f;
            }
        }
    }
    // Load K_sh[32][128]: 128 threads x 32 floats (8 x float4).
    for (uint i = 0; i < 8u; ++i) {
        const uint idx4 = tid + i * 128u;  // 0..1023 -> row 0..31, d4 0..31
        const uint r = idx4 >> 5;
        const uint d = (idx4 & 31u) * 4u;
        const float4 kv = (r < C)
            ? *reinterpret_cast<device const float4*>(k_norm + ((c0 + r) * 16u + hk) * 128u + d)
            : float4(0.0f);
        K_sh[r][d + 0u] = kv.x;
        K_sh[r][d + 1u] = kv.y;
        K_sh[r][d + 2u] = kv.z;
        K_sh[r][d + 3u] = kv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // KK = K_sh @ K_sh^T ([32, 128] @ [128, 32]) using 4 SGs (2x2 -> 16x16 per SG).
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2u; ++i)
        for (uint j = 0; j < 2u; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint sk = 0; sk < 128u; sk += 8u) {
        simdgroup_float8x8 a_f[2], b_f[2];
        for (uint i = 0; i < 2u; ++i)
            simdgroup_load(a_f[i], &K_sh[sg_r * 16u + i * 8u][sk], 129u, ulong2(0, 0), false);
        for (uint j = 0; j < 2u; ++j)
            simdgroup_load(b_f[j], &K_sh[sg_c * 16u + j * 8u][sk], 129u, ulong2(0, 0), true);
        for (uint i = 0; i < 2u; ++i)
            for (uint j = 0; j < 2u; ++j)
                simdgroup_multiply_accumulate(acc[i][j], a_f[i], b_f[j], acc[i][j]);
    }
    for (uint i = 0; i < 2u; ++i)
        for (uint j = 0; j < 2u; ++j)
            simdgroup_store(acc[i][j], &A_sh[sg_r * 16u + i * 8u][sg_c * 16u + j * 8u], 33u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Build strict lower-triangular A[i][j] and identity M_sh[i][j].
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        A_sh[r][c] = (r > c && r < C) ? (B_sh[r] * precise::exp(L_sh[r] - L_sh[c]) * A_sh[r][c]) : 0.0f;
        M_sh[r][c] = (r == c) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Invert (I + A) in-place into M_sh by forward substitution over rows 1..C-1.
    for (uint r = 1u; r < C; ++r) {
        if (tid < r) {
            float s = 0.0f;
            for (uint k = tid; k < r; ++k) s += A_sh[r][k] * M_sh[k][tid];
            M_sh[r][tid] = -s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Scale K_sh[j][d] *= beta[j] * exp(L[j]) and compute W_out = M_sh @ K_sh (in 4 x 32-col blocks).
    for (uint i = 0; i < 8u; ++i) {
        const uint idx4 = tid + i * 128u;
        const uint r = idx4 >> 5;
        const uint d = (idx4 & 31u) * 4u;
        const float sc = (r < C) ? (B_sh[r] * precise::exp(L_sh[r])) : 0.0f;
        K_sh[r][d + 0u] *= sc;
        K_sh[r][d + 1u] *= sc;
        K_sh[r][d + 2u] *= sc;
        K_sh[r][d + 3u] *= sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint db = 0; db < 128u; db += 32u) {
        simdgroup_float8x8 aw[2][2];
        for (uint i = 0; i < 2u; ++i)
            for (uint j = 0; j < 2u; ++j)
                aw[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint sk = 0; sk < 32u; sk += 8u) {
            simdgroup_float8x8 m_f[2], k_f[2];
            for (uint i = 0; i < 2u; ++i)
                simdgroup_load(m_f[i], &M_sh[sg_r * 16u + i * 8u][sk], 33u, ulong2(0, 0), false);
            for (uint j = 0; j < 2u; ++j)
                simdgroup_load(k_f[j], &K_sh[sk][db + sg_c * 16u + j * 8u], 129u, ulong2(0, 0), false);
            for (uint i = 0; i < 2u; ++i)
                for (uint j = 0; j < 2u; ++j)
                    simdgroup_multiply_accumulate(aw[i][j], m_f[i], k_f[j], aw[i][j]);
        }
        for (uint i = 0; i < 2u; ++i)
            for (uint j = 0; j < 2u; ++j)
                simdgroup_store(aw[i][j], &A_sh[sg_r * 16u + i * 8u][sg_c * 16u + j * 8u], 33u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            if (r < C) w_out[((c0 + r) * 32u + hv) * 128u + db + c] = A_sh[r][c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Load beta * V into K_sh and compute U_out = M_sh @ V_sh.
    for (uint i = 0; i < 8u; ++i) {
        const uint idx4 = tid + i * 128u;
        const uint r = idx4 >> 5;
        const uint d = (idx4 & 31u) * 4u;
        const float sc = (r < C) ? B_sh[r] : 0.0f;
        const float4 vv = (r < C)
            ? *reinterpret_cast<device const float4*>(conv_out + (c0 + r) * 8192u + 4096u + hv * 128u + d)
            : float4(0.0f);
        K_sh[r][d + 0u] = vv.x * sc;
        K_sh[r][d + 1u] = vv.y * sc;
        K_sh[r][d + 2u] = vv.z * sc;
        K_sh[r][d + 3u] = vv.w * sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint db = 0; db < 128u; db += 32u) {
        simdgroup_float8x8 au[2][2];
        for (uint i = 0; i < 2u; ++i)
            for (uint j = 0; j < 2u; ++j)
                au[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint sk = 0; sk < 32u; sk += 8u) {
            simdgroup_float8x8 m_f[2], v_f[2];
            for (uint i = 0; i < 2u; ++i)
                simdgroup_load(m_f[i], &M_sh[sg_r * 16u + i * 8u][sk], 33u, ulong2(0, 0), false);
            for (uint j = 0; j < 2u; ++j)
                simdgroup_load(v_f[j], &K_sh[sk][db + sg_c * 16u + j * 8u], 129u, ulong2(0, 0), false);
            for (uint i = 0; i < 2u; ++i)
                for (uint j = 0; j < 2u; ++j)
                    simdgroup_multiply_accumulate(au[i][j], m_f[i], v_f[j], au[i][j]);
        }
        for (uint i = 0; i < 2u; ++i)
            for (uint j = 0; j < 2u; ++j)
                simdgroup_store(au[i][j], &A_sh[sg_r * 16u + i * 8u][sg_c * 16u + j * 8u], 33u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            if (r < C) u_out[((c0 + r) * 32u + hv) * 128u + db + c] = A_sh[r][c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grid (32, 4, 1), tg (128,1,1): one TG per (hv, 32-dim dv block), scans chunks c0 = 0..M step 32.
kernel void gdn_wy_scan(device const float* q_norm    [[buffer(0)]],  // [M, 16, 128]
                        device const float* k_norm    [[buffer(1)]],  // [M, 16, 128]
                        device const float* w_in      [[buffer(2)]],  // [M, 32, 128]
                        device const float* u_in      [[buffer(3)]],  // [M, 32, 128]
                        device const float* l_in      [[buffer(4)]],  // [M, 32]
                        device const float* state_in  [[buffer(5)]],  // [32, 128(dv), 128(dk)]
                        device float* state_out       [[buffer(6)]],
                        device float* y               [[buffer(7)]],  // [M, 32, 128]
                        constant GdnWyParams& p       [[buffer(8)]],
                        uint2 tg   [[threadgroup_position_in_grid]],
                        uint tid   [[thread_index_in_threadgroup]],
                        uint sg    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float S_sh[32][129];  // [dv_local][dk]
    threadgroup float X_sh[32][65];   // streaming tile [token][d]
    threadgroup float T1[32][33];     // VN [token][dv_local]
    threadgroup float L_sh[32];

    const uint hv = tg.x;
    const uint hk = hv >> 1;
    const uint dv0 = tg.y * 32u;
    const uint sg_r = sg >> 1;
    const uint sg_c = sg & 1u;

    for (uint i = 0; i < 8u; ++i) {
        const uint idx4 = tid + i * 128u;
        const uint r = idx4 >> 5;
        const uint c = (idx4 & 31u) * 4u;
        const float4 sv = *reinterpret_cast<device const float4*>(state_in + (hv * 128u + dv0 + r) * 128u + c);
        S_sh[r][c + 0u] = sv.x;
        S_sh[r][c + 1u] = sv.y;
        S_sh[r][c + 2u] = sv.z;
        S_sh[r][c + 3u] = sv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c0 = 0; c0 < p.M; c0 += 32u) {
        const uint C = min(32u, p.M - c0);
        if (tid < 32u) L_sh[tid] = (tid < C) ? l_in[(c0 + tid) * 32u + hv] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float l_end = L_sh[C - 1u];
        const float decay_end = precise::exp(l_end);

        // 1. WS = W_chunk @ S_sh^T ([32, 128] @ [128, 32]) -> V_new = U_chunk - WS -> T1
        simdgroup_float8x8 ws[2][2], oi[2][2], qk[2][2];
        for (uint i = 0; i < 2u; ++i) {
            for (uint j = 0; j < 2u; ++j) {
                ws[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                oi[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                qk[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        for (uint dh = 0; dh < 128u; dh += 64u) {
            for (uint i = 0; i < 4u; ++i) {
                const uint idx4 = tid + i * 128u;  // 512 float4s -> 32 x 64
                const uint r = idx4 >> 4;
                const uint d = (idx4 & 15u) * 4u;
                const float4 wv = (r < C)
                    ? *reinterpret_cast<device const float4*>(w_in + ((c0 + r) * 32u + hv) * 128u + dh + d)
                    : float4(0.0f);
                X_sh[r][d + 0u] = wv.x;
                X_sh[r][d + 1u] = wv.y;
                X_sh[r][d + 2u] = wv.z;
                X_sh[r][d + 3u] = wv.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sk = 0; sk < 64u; sk += 8u) {
                simdgroup_float8x8 a_f[2], b_f[2];
                for (uint i = 0; i < 2u; ++i)
                    simdgroup_load(a_f[i], &X_sh[sg_r * 16u + i * 8u][sk], 65u, ulong2(0, 0), false);
                for (uint j = 0; j < 2u; ++j)
                    simdgroup_load(b_f[j], &S_sh[sg_c * 16u + j * 8u][dh + sk], 129u, ulong2(0, 0), true);
                for (uint i = 0; i < 2u; ++i)
                    for (uint j = 0; j < 2u; ++j)
                        simdgroup_multiply_accumulate(ws[i][j], a_f[i], b_f[j], ws[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = 0; i < 2u; ++i)
            for (uint j = 0; j < 2u; ++j)
                simdgroup_store(ws[i][j], &T1[sg_r * 16u + i * 8u][sg_c * 16u + j * 8u], 33u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 2u; ++i) {
            const uint idx4 = tid + i * 128u;  // 256 float4s -> 32 x 32
            const uint r = idx4 >> 3;
            const uint c = (idx4 & 7u) * 4u;
            if (r < C) {
                const float4 uv = *reinterpret_cast<device const float4*>(
                    u_in + ((c0 + r) * 32u + hv) * 128u + dv0 + c);
                T1[r][c + 0u] = uv.x - T1[r][c + 0u];
                T1[r][c + 1u] = uv.y - T1[r][c + 1u];
                T1[r][c + 2u] = uv.z - T1[r][c + 2u];
                T1[r][c + 3u] = uv.w - T1[r][c + 3u];
            } else {
                T1[r][c + 0u] = 0.0f;
                T1[r][c + 1u] = 0.0f;
                T1[r][c + 2u] = 0.0f;
                T1[r][c + 3u] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. O_inter = Q @ S_sh^T (unscaled) and QK = Q @ K^T (unscaled/unmasked) across 4 x 32-dim dk steps.
        for (uint db = 0; db < 128u; db += 32u) {
            for (uint i = 0; i < 2u; ++i) {
                const uint idx4 = tid + i * 128u;
                const uint r = idx4 >> 3;
                const uint d = (idx4 & 7u) * 4u;
                float4 qv = float4(0.0f), kv = float4(0.0f);
                if (r < C) {
                    const uint qk_off = ((c0 + r) * 16u + hk) * 128u + db + d;
                    qv = *reinterpret_cast<device const float4*>(q_norm + qk_off);
                    kv = *reinterpret_cast<device const float4*>(k_norm + qk_off);
                }
                X_sh[r][d + 0u] = qv.x;
                X_sh[r][d + 1u] = qv.y;
                X_sh[r][d + 2u] = qv.z;
                X_sh[r][d + 3u] = qv.w;
                X_sh[r][32u + d + 0u] = kv.x;
                X_sh[r][32u + d + 1u] = kv.y;
                X_sh[r][32u + d + 2u] = kv.z;
                X_sh[r][32u + d + 3u] = kv.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sk = 0; sk < 32u; sk += 8u) {
                simdgroup_float8x8 q_f[2], k_f[2], s_f[2];
                for (uint i = 0; i < 2u; ++i)
                    simdgroup_load(q_f[i], &X_sh[sg_r * 16u + i * 8u][sk], 65u, ulong2(0, 0), false);
                for (uint j = 0; j < 2u; ++j) {
                    simdgroup_load(k_f[j], &X_sh[sg_c * 16u + j * 8u][32u + sk], 65u, ulong2(0, 0), true);
                    simdgroup_load(s_f[j], &S_sh[sg_c * 16u + j * 8u][db + sk], 129u, ulong2(0, 0), true);
                }
                for (uint i = 0; i < 2u; ++i) {
                    for (uint j = 0; j < 2u; ++j) {
                        simdgroup_multiply_accumulate(oi[i][j], q_f[i], s_f[j], oi[i][j]);
                        simdgroup_multiply_accumulate(qk[i][j], q_f[i], k_f[j], qk[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Apply exp(L[r]) to O_inter, causal exp(L[r] - L[c]) to QK, and accumulate QK @ T1.
        for (uint i = 0; i < 2u; ++i) {
            for (uint j = 0; j < 2u; ++j) {
                simdgroup_store(oi[i][j], &X_sh[sg_r * 16u + i * 8u][sg_c * 16u + j * 8u], 65u);
                simdgroup_store(qk[i][j], &X_sh[sg_r * 16u + i * 8u][32u + sg_c * 16u + j * 8u], 65u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            X_sh[r][c] *= precise::exp(L_sh[r]);
            X_sh[r][32u + c] = (r >= c && r < C) ? (precise::exp(L_sh[r] - L_sh[c]) * X_sh[r][32u + c]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 oy[2][2];
        for (uint i = 0; i < 2u; ++i)
            for (uint j = 0; j < 2u; ++j)
                simdgroup_load(oy[i][j], &X_sh[sg_r * 16u + i * 8u][sg_c * 16u + j * 8u], 65u, ulong2(0, 0), false);
        for (uint sk = 0; sk < 32u; sk += 8u) {
            simdgroup_float8x8 qk_f[2], vn_f[2];
            for (uint i = 0; i < 2u; ++i)
                simdgroup_load(qk_f[i], &X_sh[sg_r * 16u + i * 8u][32u + sk], 65u, ulong2(0, 0), false);
            for (uint j = 0; j < 2u; ++j)
                simdgroup_load(vn_f[j], &T1[sk][sg_c * 16u + j * 8u], 33u, ulong2(0, 0), false);
            for (uint i = 0; i < 2u; ++i)
                for (uint j = 0; j < 2u; ++j)
                    simdgroup_multiply_accumulate(oy[i][j], qk_f[i], vn_f[j], oy[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 2u; ++i)
            for (uint j = 0; j < 2u; ++j)
                simdgroup_store(oy[i][j], &X_sh[sg_r * 16u + i * 8u][sg_c * 16u + j * 8u], 65u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 2u; ++i) {
            const uint idx4 = tid + i * 128u;
            const uint r = idx4 >> 3;
            const uint c = (idx4 & 7u) * 4u;
            if (r < C) {
                *reinterpret_cast<device float4*>(y + ((c0 + r) * 32u + hv) * 128u + dv0 + c) =
                    float4(X_sh[r][c + 0u], X_sh[r][c + 1u], X_sh[r][c + 2u], X_sh[r][c + 3u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Update state: S_sh = decay_end * S_sh + T1^T @ K_dec (2 halves of 64 dk cols).
        for (uint dh = 0; dh < 128u; dh += 64u) {
            for (uint i = 0; i < 4u; ++i) {
                const uint idx4 = tid + i * 128u;
                const uint r = idx4 >> 4;
                const uint d = (idx4 & 15u) * 4u;
                float4 kv = float4(0.0f);
                if (r < C) {
                    const float sc = precise::exp(l_end - L_sh[r]);
                    kv = *reinterpret_cast<device const float4*>(
                             k_norm + ((c0 + r) * 16u + hk) * 128u + dh + d) * sc;
                }
                X_sh[r][d + 0u] = kv.x;
                X_sh[r][d + 1u] = kv.y;
                X_sh[r][d + 2u] = kv.z;
                X_sh[r][d + 3u] = kv.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 ds[2][4];
            for (uint i = 0; i < 2u; ++i)
                for (uint j = 0; j < 4u; ++j)
                    ds[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint sk = 0; sk < 32u; sk += 8u) {
                simdgroup_float8x8 t_f[2], k_f[4];
                for (uint i = 0; i < 2u; ++i)
                    simdgroup_load(t_f[i], &T1[sk][sg_r * 16u + i * 8u], 33u, ulong2(0, 0), true);
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_load(k_f[j], &X_sh[sk][sg_c * 32u + j * 8u], 65u, ulong2(0, 0), false);
                for (uint i = 0; i < 2u; ++i)
                    for (uint j = 0; j < 4u; ++j)
                        simdgroup_multiply_accumulate(ds[i][j], t_f[i], k_f[j], ds[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 2u; ++i)
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_store(ds[i][j], &X_sh[sg_r * 16u + i * 8u][sg_c * 32u + j * 8u], 65u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 16u; ++i) {
                const uint idx = tid + i * 128u;
                const uint r = idx >> 6;
                const uint c = idx & 63u;
                S_sh[r][dh + c] = decay_end * S_sh[r][dh + c] + X_sh[r][c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = 0; i < 8u; ++i) {
        const uint idx4 = tid + i * 128u;
        const uint r = idx4 >> 5;
        const uint c = (idx4 & 31u) * 4u;
        *reinterpret_cast<device float4*>(state_out + (hv * 128u + dv0 + r) * 128u + c) =
            float4(S_sh[r][c + 0u], S_sh[r][c + 1u], S_sh[r][c + 2u], S_sh[r][c + 3u]);
    }
}
// ---------------------------------------------------------------------------------------------
// Fast bit-exact GDN recurrence for prefill (caches 4 tokens in TG mem, 4 dv rows per SG).
// Grid (32, 8, 1), tg (128, 1, 1). Cuts global q_norm/k_norm loads by 16x vs gdn_recurrent_step.
// ---------------------------------------------------------------------------------------------
struct MpGdnParams {
    uint M;
    uint conv_w_rem;
    uint a_log_rem;
    uint dt_bias_rem;
    uint norm_w_rem;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

kernel void gdn_recurrent_prefill(
    device const float* q_norm      [[buffer(0)]],  // [M, 16, 128]
    device const float* k_norm      [[buffer(1)]],  // [M, 16, 128]
    device const float* conv_out    [[buffer(2)]],  // [M, 8192], v at +4096
    device const float* g           [[buffer(3)]],  // [M, 32]
    device const float* beta        [[buffer(4)]],  // [M, 32]
    device const float* state_in    [[buffer(5)]],  // [32, 128(dv), 128(dk)]
    device float* state_out         [[buffer(6)]],
    device float* y                 [[buffer(7)]],  // [M, 32, 128]
    constant MpGdnParams& p         [[buffer(8)]],
    uint2 tg_pos                    [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float k_sh[4][128];
    threadgroup float q_sh[4][128];
    threadgroup float g_sh[4];
    threadgroup float b_sh[4];

    const uint hv = tg_pos.x;
    const uint hk = hv >> 1;
    const uint dv_base = tg_pos.y * 16u + sg * 4u;

    float s[4][4];
    for (uint r = 0; r < 4u; ++r) {
        const uint s_base = (hv * 128u + dv_base + r) * 128u;
        for (uint i = 0; i < 4u; ++i) {
            s[r][i] = state_in[s_base + lane + 32u * i];
        }
    }

    for (uint tb = 0; tb < p.M; tb += 4u) {
        const uint ntok = min(4u, p.M - tb);
        for (uint b = 0; b < ntok; ++b) {
            const uint kq_off = ((tb + b) * 16u + hk) * 128u + tid;
            k_sh[b][tid] = k_norm[kq_off];
            q_sh[b][tid] = q_norm[kq_off];
        }
        if (tid < ntok) {
            g_sh[tid] = g[(tb + tid) * 32u + hv];
            b_sh[tid] = beta[(tb + tid) * 32u + hv];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0; b < ntok; ++b) {
            float kr[4], qr[4];
            for (uint i = 0; i < 4u; ++i) {
                kr[i] = k_sh[b][lane + 32u * i];
                qr[i] = q_sh[b][lane + 32u * i];
            }
            const float gt = g_sh[b];
            const float bt = b_sh[b];
            const uint t = tb + b;
            const float4 v4 = *reinterpret_cast<device const float4*>(conv_out + t * 8192u + 4096u + hv * 128u + dv_base);
            const float v_arr[4] = {v4.x, v4.y, v4.z, v4.w};
            float yv_arr[4];
            for (uint r = 0; r < 4u; ++r) {
                const float vt = v_arr[r];
                float part = 0.0f;
                for (uint i = 0; i < 4u; ++i) {
                    s[r][i] *= gt;
                    part += s[r][i] * kr[i];
                }
                const float kv_mem = simd_sum(part);
                const float delta = (vt - kv_mem) * bt;
                float part_y = 0.0f;
                for (uint i = 0; i < 4u; ++i) {
                    s[r][i] += kr[i] * delta;
                    part_y += s[r][i] * qr[i];
                }
                yv_arr[r] = simd_sum(part_y);
            }
            if (lane == 0u) {
                *reinterpret_cast<device float4*>(y + (t * 32u + hv) * 128u + dv_base) =
                    float4(yv_arr[0], yv_arr[1], yv_arr[2], yv_arr[3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0; r < 4u; ++r) {
        const uint s_base = (hv * 128u + dv_base + r) * 128u;
        for (uint i = 0; i < 4u; ++i) {
            state_out[s_base + lane + 32u * i] = s[r][i];
        }
    }
}
