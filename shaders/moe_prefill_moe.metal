#include "moe_prefill_common.h"

// ---------------------------------------------------------------------------------------------
// 2a. zero per-expert counters + tile total. Grid (1,1,1), tg (256,1,1).
// ---------------------------------------------------------------------------------------------
kernel void moe_prefill_zero(device uint* expert_counts [[buffer(0)]],
                             device uint* total_tiles   [[buffer(1)]],
                             uint tid [[thread_index_in_threadgroup]]) {
    expert_counts[tid] = 0u;
    if (tid < 7u) total_tiles[tid] = 0u;
}

// ---------------------------------------------------------------------------------------------
// 2a'. bit-exact BF16 router logits matching gemv_row_bf16<4u> reduction order.
// Grid (64, (M+3)/4, 1), tg (128,1,1): 4 SGs -> 4 experts x 4 rows.
// ---------------------------------------------------------------------------------------------
kernel void moe_prefill_router_bf16(device const float* x       [[buffer(0)]],
                                    device float* logits        [[buffer(1)]],
                                    constant MoePrefillParams& p [[buffer(2)]],
                                    uint2 tg   [[threadgroup_position_in_grid]],
                                    uint sg    [[simdgroup_index_in_threadgroup]],
                                    uint lane  [[thread_index_in_simdgroup]]) {
    const uint e = tg.x * 4u + sg;
    const uint m0 = tg.y * 4u;
    const uint row_w = e * MP_HID;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = lane * 4u; c < MP_HID; c += 128u) {
        const float4 wv = float4(
            load_bf16_rem(p.t[0].w, p.t[0].w_rem, row_w + c),
            load_bf16_rem(p.t[0].w, p.t[0].w_rem, row_w + c + 1u),
            load_bf16_rem(p.t[0].w, p.t[0].w_rem, row_w + c + 2u),
            load_bf16_rem(p.t[0].w, p.t[0].w_rem, row_w + c + 3u));
        for (uint i = 0; i < 4u; ++i) {
            const uint mr = min(m0 + i, p.M - 1u);
            const float4 xv = *reinterpret_cast<device const float4*>(x + mr * MP_HID + c);
            acc[i] += dot(wv, xv);
        }
    }
    for (uint i = 0; i < 4u; ++i) {
        const float r = simd_sum(acc[i]);
        if (lane == 0u && m0 + i < p.M) logits[(m0 + i) * MP_NEXP + e] = r;
    }
}

// ---------------------------------------------------------------------------------------------
// 2b. softmax + top-8 + normalization per token (one simdgroup per token) + per-expert counting.
// Grid ((M+3)/4,1,1), tg (128,1,1). Selection / tie-break / normalization identical to moe_select_union.
// ---------------------------------------------------------------------------------------------
kernel void moe_prefill_route_count(device const float* logits       [[buffer(0)]],
                                    device ushort* tok_e             [[buffer(1)]],
                                    device float* tok_w              [[buffer(2)]],
                                    device atomic_uint* expert_counts [[buffer(3)]],
                                    constant MoePrefillParams& p     [[buffer(4)]],
                                    uint tg   [[threadgroup_position_in_grid]],
                                    uint sg   [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint m = tg * 4u + sg;
    if (m >= p.M) return;  // whole simdgroup exits together; no threadgroup barriers below

    float ex[8];
    float mx = -INFINITY;
    for (uint j = 0; j < 8u; ++j) {
        ex[j] = logits[m * MP_NEXP + lane + 32u * j];
        mx = max(mx, ex[j]);
    }
    mx = simd_max(mx);
    for (uint j = 0; j < 8u; ++j) ex[j] = exp(ex[j] - mx);

    uint sel_i[MP_TOPK];
    float sel_w[MP_TOPK];
    for (uint k = 0; k < MP_TOPK; ++k) {
        float best = -1.0f;
        uint bi = 0xFFFFu;
        for (uint j = 0; j < 8u; ++j) {
            if (ex[j] > best) { best = ex[j]; bi = lane + 32u * j; }
        }
        float gb = simd_max(best);
        uint cand = (best == gb) ? bi : 0xFFFFu;
        uint gi = simd_min(cand);
        for (uint j = 0; j < 8u; ++j) {
            if (lane + 32u * j == gi) ex[j] = -1.0f;
        }
        sel_i[k] = gi;
        sel_w[k] = gb;
    }
    float sum = 0.0f;
    for (uint k = 0; k < MP_TOPK; ++k) sum += sel_w[k];
    if (lane < MP_TOPK) {
        // lane-indexed read of the (uniform) selections via a small select chain
        uint ei = sel_i[0];
        float wi = sel_w[0];
        for (uint k = 1; k < MP_TOPK; ++k) {
            if (lane == k) { ei = sel_i[k]; wi = sel_w[k]; }
        }
        tok_e[m * MP_TOPK + lane] = ushort(ei);
        tok_w[m * MP_TOPK + lane] = wi / sum;
        atomic_fetch_add_explicit(&expert_counts[ei], 1u, memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------------------------
// 2c. exclusive prefix sums (row offsets and tile offsets) + tile list. Grid (1,1,1), tg (256,1,1).
// ---------------------------------------------------------------------------------------------
kernel void moe_prefill_prefix_tiles(device const uint* expert_counts  [[buffer(0)]],
                                     device uint* expert_offsets       [[buffer(1)]],
                                     device uint* expert_cursor        [[buffer(2)]],
                                     device ushort* tile_expert        [[buffer(3)]],
                                     device uint* tile_m0              [[buffer(4)]],
                                     device ushort* tile_m_len         [[buffer(5)]],
                                     device uint* total_tiles          [[buffer(6)]],
                                     constant MoePrefillParams& p      [[buffer(7)]],
                                     uint tid  [[thread_index_in_threadgroup]],
                                     uint sg   [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sg_cnt[8];
    threadgroup uint sg_nt[8];

    const uint cnt = expert_counts[tid];
    const uint nt = (cnt + 31u) >> 5;
    const uint pc = simd_prefix_exclusive_sum(cnt);
    const uint pn = simd_prefix_exclusive_sum(nt);
    const uint tc = simd_sum(cnt);
    const uint tn = simd_sum(nt);
    if (lane == 0u) {
        sg_cnt[sg] = tc;
        sg_nt[sg] = tn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint bc = 0u;
    uint bn = 0u;
    for (uint i = 0; i < sg; ++i) {
        bc += sg_cnt[i];
        bn += sg_nt[i];
    }
    const uint t0 = bn + pn;
    expert_offsets[tid] = bc + pc;
    expert_cursor[tid] = 0u;
    for (uint lt = 0; lt < nt; ++lt) {
        if (t0 + lt >= p.max_tiles) break;
        tile_expert[t0 + lt] = ushort(tid);
        tile_m0[t0 + lt] = lt * 32u;
        tile_m_len[t0 + lt] = ushort(min(32u, cnt - lt * 32u));
    }
    if (tid == 255u) {
        const uint tt = min(p.max_tiles, t0 + nt);
        total_tiles[0] = tt;
        total_tiles[1] = 16u; total_tiles[2] = tt; total_tiles[3] = 1u;
        total_tiles[4] = 32u; total_tiles[5] = tt; total_tiles[6] = 1u;
    }
}

kernel void moe_prefill_prefix_tiles_64(device const uint* expert_counts  [[buffer(0)]],
                                        device uint* expert_offsets       [[buffer(1)]],
                                        device uint* expert_cursor        [[buffer(2)]],
                                        device ushort* tile_expert        [[buffer(3)]],
                                        device uint* tile_m0              [[buffer(4)]],
                                        device ushort* tile_m_len         [[buffer(5)]],
                                        device uint* total_tiles          [[buffer(6)]],
                                        constant MoePrefillParams& p      [[buffer(7)]],
                                        uint tid  [[thread_index_in_threadgroup]],
                                        uint sg   [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sg_cnt[8];
    threadgroup uint sg_nt[8];

    const uint cnt = expert_counts[tid];
    const uint nt = (cnt + 63u) >> 6;
    const uint pc = simd_prefix_exclusive_sum(cnt);
    const uint pn = simd_prefix_exclusive_sum(nt);
    const uint tc = simd_sum(cnt);
    const uint tn = simd_sum(nt);
    if (lane == 0u) {
        sg_cnt[sg] = tc;
        sg_nt[sg] = tn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint bc = 0u;
    uint bn = 0u;
    for (uint i = 0; i < sg; ++i) {
        bc += sg_cnt[i];
        bn += sg_nt[i];
    }
    const uint t0 = bn + pn;
    expert_offsets[tid] = bc + pc;
    expert_cursor[tid] = 0u;
    for (uint lt = 0; lt < nt; ++lt) {
        if (t0 + lt >= p.max_tiles) break;
        tile_expert[t0 + lt] = ushort(tid);
        tile_m0[t0 + lt] = lt * 64u;
        tile_m_len[t0 + lt] = ushort(min(64u, cnt - lt * 64u));
    }
    if (tid == 255u) {
        const uint tt = min(p.max_tiles, t0 + nt);
        total_tiles[0] = tt;
        total_tiles[1] = 8u;  total_tiles[2] = tt; total_tiles[3] = 1u;
        total_tiles[4] = 16u; total_tiles[5] = tt; total_tiles[6] = 1u;
    }
}

// ---------------------------------------------------------------------------------------------
// 2d. scatter (token, slot) pairs into expert-sorted order. Grid ((M*8+255)/256,1,1), tg (256,1,1).
// ---------------------------------------------------------------------------------------------
kernel void moe_prefill_scatter(device const ushort* tok_e          [[buffer(0)]],
                                device const uint* expert_offsets   [[buffer(1)]],
                                device atomic_uint* expert_cursor   [[buffer(2)]],
                                device ushort* sorted_tok           [[buffer(3)]],
                                device uint* tok_slot               [[buffer(4)]],
                                constant MoePrefillParams& p        [[buffer(5)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= p.M * MP_TOPK) return;
    const uint e = tok_e[gid];
    const uint pos = expert_offsets[e] + atomic_fetch_add_explicit(&expert_cursor[e], 1u, memory_order_relaxed);
    sorted_tok[pos] = ushort(gid >> 3);
    tok_slot[gid] = pos;
}
// ---------------------------------------------------------------------------------------------
// 3b/4b. BF16-MMA BM=64, BK=64 routed MoE (gate+up BM=64 BN=64 256T; down BM=64 BN=128 256T).
// ---------------------------------------------------------------------------------------------
template <uint BITS>
inline void mp_gate_up_bf16_body(device const float* x,
                                 device const ushort* tile_expert,
                                 device const uint* tile_m0,
                                 device const ushort* tile_m_len,
                                 device const uint* total_tiles,
                                 device const uint* expert_offsets,
                                 device const ushort* sorted_tok,
                                 device float* act,
                                 constant MoePrefillParams& p,
                                 threadgroup half* As,  // [64 * 68]
                                 threadgroup half* Bg,  // [64 * 68]
                                 threadgroup half* Bu,  // [64 * 68]
                                 uint2 tg, uint t, uint sg) {
    const uint tidx = tg.y;
    if (tidx >= total_tiles[0]) return;
    const uint e = tile_expert[tidx];
    const uint s0 = expert_offsets[e] + tile_m0[tidx];
    const uint m_len = tile_m_len[tidx];
    const uint n0 = tg.x * 64u;
    const uint sg_r = sg >> 1;    // 0..3 -> 16 rows each
    const uint sg_c = sg & 1u;    // 0..1 -> 32 cols each
    const bool row0_active = (sg_r * 16u < m_len);
    const bool row1_active = (sg_r * 16u + 8u < m_len);

    simdgroup_float8x8 acc_g[2][4], acc_u[2][4];
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint is_up = t >> 7;
    const uint bn = (t >> 1) & 63u;
    const uint kh = t & 1u;
    const uint row = e * MP_INTER + n0 + bn;
    const uint row_w = row * (64u * BITS);
    const uint row_s = row * 32u;
    device const uint* wb = is_up ? p.t[2].w : p.t[1].w;
    device const uint* sb = is_up ? p.t[2].s : p.t[1].s;
    device const uint* bb = is_up ? p.t[2].b : p.t[1].b;
    const uint w_rem = is_up ? p.t[2].w_rem : p.t[1].w_rem;
    const uint s_rem = is_up ? p.t[2].s_rem : p.t[1].s_rem;
    const uint b_rem = is_up ? p.t[2].b_rem : p.t[1].b_rem;
    threadgroup half* B_dst = (is_up ? Bu : Bg) + bn * 68u + kh * 32u;

    uint a_tok[4];
    bool a_valid[4];
    for (uint i = 0; i < 4u; ++i) {
        const uint ar = (t + i * 256u) >> 4;
        a_valid[i] = (ar < m_len);
        a_tok[i] = a_valid[i] ? uint(sorted_tok[s0 + ar]) : 0u;
    }

    for (uint k0 = 0; k0 < MP_HID; k0 += 64u) {
        for (uint i = 0; i < 4u; ++i) {
            const uint idx4 = t + i * 256u;
            const uint r = idx4 >> 4;
            const uint c = (idx4 & 15u) * 4u;
            const float4 fv = a_valid[i]
                ? *reinterpret_cast<device const float4*>(x + a_tok[i] * MP_HID + k0 + c)
                : float4(0.0f);
            *reinterpret_cast<threadgroup half4*>(&As[r * 68u + c]) = half4(clamp(fv, -65504.0f, 65504.0f));
        }
        mp_dequant_32_tg_f16<BITS>(wb, w_rem, sb, s_rem, bb, b_rem, row_w, row_s, k0 + kh * 32u, MP_GS_SHIFT, B_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0_active) {
            for (uint sk = 0; sk < 64u; sk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, a1;
                simdgroup_load(a0, As + (sg_r * 16u) * 68u + sk, 68u, ulong2(0, 0), false);
                if (row1_active) simdgroup_load(a1, As + (sg_r * 16u + 8u) * 68u + sk, 68u, ulong2(0, 0), false);
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_matrix<half, 8, 8> bg_f, bu_f;
                    const uint rb = (sg_c * 32u + j * 8u) * 68u + sk;
                    simdgroup_load(bg_f, Bg + rb, 68u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_g[0][j], a0, bg_f, acc_g[0][j]);
                    if (row1_active) simdgroup_multiply_accumulate(acc_g[1][j], a1, bg_f, acc_g[1][j]);
                    simdgroup_load(bu_f, Bu + rb, 68u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc_u[0][j], a0, bu_f, acc_u[0][j]);
                    if (row1_active) simdgroup_multiply_accumulate(acc_u[1][j], a1, bu_f, acc_u[1][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cg = reinterpret_cast<threadgroup float*>(Bg);  // 2176 floats >= 32*65=2080
    threadgroup float* Cu = reinterpret_cast<threadgroup float*>(Bu);
    if (sg_r < 2u && row0_active) {
        for (uint j = 0; j < 4u; ++j) {
            const uint off0 = (sg_r * 16u) * 65u + sg_c * 32u + j * 8u;
            simdgroup_store(acc_g[0][j], Cg + off0, 65u);
            simdgroup_store(acc_u[0][j], Cu + off0, 65u);
            if (row1_active) {
                const uint off1 = (sg_r * 16u + 8u) * 65u + sg_c * 32u + j * 8u;
                simdgroup_store(acc_g[1][j], Cg + off1, 65u);
                simdgroup_store(acc_u[1][j], Cu + off1, 65u);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 2u; ++i) {
        const uint idx4 = t + i * 256u;
        const uint r = idx4 >> 4;
        const uint c = (idx4 & 15u) * 4u;
        if (r < m_len) {
            const float4 v = float4(Cg[r * 65u + c + 0u], Cg[r * 65u + c + 1u],
                                    Cg[r * 65u + c + 2u], Cg[r * 65u + c + 3u]);
            const float4 u = float4(Cu[r * 65u + c + 0u], Cu[r * 65u + c + 1u],
                                    Cu[r * 65u + c + 2u], Cu[r * 65u + c + 3u]);
            *reinterpret_cast<device float4*>(act + (s0 + r) * MP_INTER + n0 + c) =
                (v / (1.0f + precise::exp(-v))) * u;
        }
    }

    if (m_len > 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_r >= 2u && row0_active) {
            for (uint j = 0; j < 4u; ++j) {
                const uint off0 = ((sg_r - 2u) * 16u) * 65u + sg_c * 32u + j * 8u;
                simdgroup_store(acc_g[0][j], Cg + off0, 65u);
                simdgroup_store(acc_u[0][j], Cu + off0, 65u);
                if (row1_active) {
                    const uint off1 = ((sg_r - 2u) * 16u + 8u) * 65u + sg_c * 32u + j * 8u;
                    simdgroup_store(acc_g[1][j], Cg + off1, 65u);
                    simdgroup_store(acc_u[1][j], Cu + off1, 65u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 2u; ++i) {
            const uint idx4 = t + i * 256u;
            const uint r = idx4 >> 4;
            const uint c = (idx4 & 15u) * 4u;
            const uint r_out = 32u + r;
            if (r_out < m_len) {
                const float4 v = float4(Cg[r * 65u + c + 0u], Cg[r * 65u + c + 1u],
                                        Cg[r * 65u + c + 2u], Cg[r * 65u + c + 3u]);
                const float4 u = float4(Cu[r * 65u + c + 0u], Cu[r * 65u + c + 1u],
                                        Cu[r * 65u + c + 2u], Cu[r * 65u + c + 3u]);
                *reinterpret_cast<device float4*>(act + (s0 + r_out) * MP_INTER + n0 + c) =
                    (v / (1.0f + precise::exp(-v))) * u;
            }
        }
    }
}

kernel void moe_prefill_gate_up_swiglu_bf16_q3(device const float* x            [[buffer(0)]],
                                               device const ushort* tile_expert  [[buffer(1)]],
                                               device const uint* tile_m0        [[buffer(2)]],
                                               device const ushort* tile_m_len   [[buffer(3)]],
                                               device const uint* total_tiles    [[buffer(4)]],
                                               device const uint* expert_offsets [[buffer(5)]],
                                               device const ushort* sorted_tok   [[buffer(6)]],
                                               device float* m_act_sorted        [[buffer(7)]],
                                               constant MoePrefillParams& p      [[buffer(8)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               uint t   [[thread_index_in_threadgroup]],
                                               uint sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bg[64 * 68];
    threadgroup half Bu[64 * 68];
    mp_gate_up_bf16_body<3u>(x, tile_expert, tile_m0, tile_m_len, total_tiles, expert_offsets, sorted_tok,
                             m_act_sorted, p, As, Bg, Bu, tg, t, sg);
}

kernel void moe_prefill_gate_up_swiglu_bf16_q4(device const float* x            [[buffer(0)]],
                                               device const ushort* tile_expert  [[buffer(1)]],
                                               device const uint* tile_m0        [[buffer(2)]],
                                               device const ushort* tile_m_len   [[buffer(3)]],
                                               device const uint* total_tiles    [[buffer(4)]],
                                               device const uint* expert_offsets [[buffer(5)]],
                                               device const ushort* sorted_tok   [[buffer(6)]],
                                               device float* m_act_sorted        [[buffer(7)]],
                                               constant MoePrefillParams& p      [[buffer(8)]],
                                               uint2 tg [[threadgroup_position_in_grid]],
                                               uint t   [[thread_index_in_threadgroup]],
                                               uint sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bg[64 * 68];
    threadgroup half Bu[64 * 68];
    mp_gate_up_bf16_body<4u>(x, tile_expert, tile_m0, tile_m_len, total_tiles, expert_offsets, sorted_tok,
                             m_act_sorted, p, As, Bg, Bu, tg, t, sg);
}

template <uint BITS>
inline void mp_down_bf16_body(device const float* act,
                              device const ushort* tile_expert,
                              device const uint* tile_m0,
                              device const ushort* tile_m_len,
                              device const uint* total_tiles,
                              device const uint* expert_offsets,
                              device float* down,
                              constant MoePrefillParams& p,
                              threadgroup half* As,  // [64 * 68]
                              threadgroup half* Bd,  // [128 * 68]
                              uint2 tg, uint t, uint sg) {
    const uint tidx = tg.y;
    if (tidx >= total_tiles[0]) return;
    const uint e = tile_expert[tidx];
    const uint s0 = expert_offsets[e] + tile_m0[tidx];
    const uint m_len = tile_m_len[tidx];
    const uint n0 = tg.x * 128u;
    const uint sg_r = sg >> 2;   // 0..1 -> 32 rows each
    const uint sg_c = sg & 3u;   // 0..3 -> 32 cols each
    const bool r0_act = (sg_r * 32u +  0u < m_len);
    const bool r1_act = (sg_r * 32u +  8u < m_len);
    const bool r2_act = (sg_r * 32u + 16u < m_len);
    const bool r3_act = (sg_r * 32u + 24u < m_len);

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint bn = t >> 1;            // 0..127
    const uint kh = t & 1u;            // 0..1 -> 32 cols each
    const uint row = e * MP_HID + n0 + bn;
    const uint row_w = row * (16u * BITS);
    const uint row_s = row * 8u;
    threadgroup half* B_dst = Bd + bn * 68u + kh * 32u;

    for (uint k0 = 0; k0 < MP_INTER; k0 += 64u) {
        for (uint i = 0; i < 4u; ++i) {
            const uint idx4 = t + i * 256u;
            const uint r = idx4 >> 4;
            const uint c = (idx4 & 15u) * 4u;
            const float4 fv = (r < m_len)
                ? *reinterpret_cast<device const float4*>(act + (s0 + r) * MP_INTER + k0 + c)
                : float4(0.0f);
            *reinterpret_cast<threadgroup half4*>(&As[r * 68u + c]) = half4(clamp(fv, -65504.0f, 65504.0f));
        }
        mp_dequant_32_tg_f16<BITS>(p.t[3].w, p.t[3].w_rem, p.t[3].s, p.t[3].s_rem, p.t[3].b, p.t[3].b_rem,
                                   row_w, row_s, k0 + kh * 32u, MP_GS_SHIFT, B_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r0_act) {
            for (uint sk = 0; sk < 64u; sk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, a1, a2, a3;
                simdgroup_load(a0, As + (sg_r * 32u +  0u) * 68u + sk, 68u, ulong2(0, 0), false);
                if (r1_act) simdgroup_load(a1, As + (sg_r * 32u +  8u) * 68u + sk, 68u, ulong2(0, 0), false);
                if (r2_act) simdgroup_load(a2, As + (sg_r * 32u + 16u) * 68u + sk, 68u, ulong2(0, 0), false);
                if (r3_act) simdgroup_load(a3, As + (sg_r * 32u + 24u) * 68u + sk, 68u, ulong2(0, 0), false);
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_matrix<half, 8, 8> bf;
                    simdgroup_load(bf, Bd + (sg_c * 32u + j * 8u) * 68u + sk, 68u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][j], a0, bf, acc[0][j]);
                    if (r1_act) simdgroup_multiply_accumulate(acc[1][j], a1, bf, acc[1][j]);
                    if (r2_act) simdgroup_multiply_accumulate(acc[2][j], a2, bf, acc[2][j]);
                    if (r3_act) simdgroup_multiply_accumulate(acc[3][j], a3, bf, acc[3][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m_len == 64u) {
        for (uint i = 0; i < 4u; ++i) {
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_store(acc[i][j], down + (s0 + sg_r * 32u + i * 8u) * MP_HID + n0 + sg_c * 32u + j * 8u, MP_HID);
            }
        }
    } else {
        threadgroup float* Cd = reinterpret_cast<threadgroup float*>(Bd);  // 4352 floats >= 32*129=4128
        if (sg_r == 0u && r0_act) {
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_store(acc[0][j], Cd +  0u * 129u + sg_c * 32u + j * 8u, 129u);
                if (r1_act) simdgroup_store(acc[1][j], Cd +  8u * 129u + sg_c * 32u + j * 8u, 129u);
                if (r2_act) simdgroup_store(acc[2][j], Cd + 16u * 129u + sg_c * 32u + j * 8u, 129u);
                if (r3_act) simdgroup_store(acc[3][j], Cd + 24u * 129u + sg_c * 32u + j * 8u, 129u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 4u; ++i) {
            const uint idx4 = t + i * 256u;
            const uint r = idx4 >> 5;
            const uint c = (idx4 & 31u) * 4u;
            if (r < m_len) {
                *reinterpret_cast<device float4*>(down + (s0 + r) * MP_HID + n0 + c) =
                    float4(Cd[r * 129u + c + 0u], Cd[r * 129u + c + 1u],
                           Cd[r * 129u + c + 2u], Cd[r * 129u + c + 3u]);
            }
        }
        if (m_len > 32u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_r == 1u && r0_act) {
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_store(acc[0][j], Cd +  0u * 129u + sg_c * 32u + j * 8u, 129u);
                    if (r1_act) simdgroup_store(acc[1][j], Cd +  8u * 129u + sg_c * 32u + j * 8u, 129u);
                    if (r2_act) simdgroup_store(acc[2][j], Cd + 16u * 129u + sg_c * 32u + j * 8u, 129u);
                    if (r3_act) simdgroup_store(acc[3][j], Cd + 24u * 129u + sg_c * 32u + j * 8u, 129u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 4u; ++i) {
                const uint idx4 = t + i * 256u;
                const uint r = idx4 >> 5;
                const uint c = (idx4 & 31u) * 4u;
                const uint r_out = 32u + r;
                if (r_out < m_len) {
                    *reinterpret_cast<device float4*>(down + (s0 + r_out) * MP_HID + n0 + c) =
                        float4(Cd[r * 129u + c + 0u], Cd[r * 129u + c + 1u],
                               Cd[r * 129u + c + 2u], Cd[r * 129u + c + 3u]);
                }
            }
        }
    }
}

kernel void moe_prefill_down_bf16_q3(device const float* m_act_sorted     [[buffer(0)]],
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
    threadgroup half As[64 * 68];
    threadgroup half Bd[128 * 68];
    mp_down_bf16_body<3u>(m_act_sorted, tile_expert, tile_m0, tile_m_len, total_tiles, expert_offsets,
                          m_down_sorted, p, As, Bd, tg, t, sg);
}

kernel void moe_prefill_down_bf16_q4(device const float* m_act_sorted     [[buffer(0)]],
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
    threadgroup half As[64 * 68];
    threadgroup half Bd[128 * 68];
    mp_down_bf16_body<4u>(m_act_sorted, tile_expert, tile_m0, tile_m_len, total_tiles, expert_offsets,
                          m_down_sorted, p, As, Bd, tg, t, sg);
}

// ---------------------------------------------------------------------------------------------
// 5. shared expert SwiGLU for one token per threadgroup + shared expert gate
// s_scale[m] = sigmoid(dot(x[m], sh_egate)); sh_egate is 8-bit / gs64 [1, 2048] (t[7]), NOT bf16.
// Grid (M,1,1), tg (256,1,1).
// ---------------------------------------------------------------------------------------------
kernel void moe_prefill_shared_swiglu(device const float* sg_buf   [[buffer(0)]],
                                      device const float* su_buf   [[buffer(1)]],
                                      device const float* x        [[buffer(2)]],
                                      device float* s_act          [[buffer(3)]],
                                      device float* s_scale        [[buffer(4)]],
                                      constant MoePrefillParams& p [[buffer(5)]],
                                      uint m    [[threadgroup_position_in_grid]],
                                      uint tid  [[thread_index_in_threadgroup]],
                                      uint sg   [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];

    for (uint i = tid; i < MP_INTER; i += 256u) {
        s_act[m * MP_INTER + i] = mp_silu_fast(sg_buf[m * MP_INTER + i]) * su_buf[m * MP_INTER + i];
    }

    float acc = 0.0f;
    for (uint h = 0; h < 2u; ++h) {
        const uint wi = tid * 2u + h;   // 512 words per row, 4 columns each
        const uint col = wi * 4u;
        const uint packed = load_u32_rem(p.t[7].w, p.t[7].w_rem, wi);
        const uint g = col >> 6;
        const float s = load_bf16_rem(p.t[7].s, p.t[7].s_rem, g);
        const float b = load_bf16_rem(p.t[7].b, p.t[7].b_rem, g);
        const float4 wv = dequant_8b_4(packed, s, b);
        const float4 xv = *reinterpret_cast<device const float4*>(x + m * MP_HID + col);
        acc += dot(wv, xv);
    }
    const float ss = simd_sum(acc);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float v = 0.0f;
        for (uint i = 0; i < 8u; ++i) v += red[i];
        s_scale[m] = 1.0f / (1.0f + exp(-v));
    }
}
kernel void moe_prefill_sh_egate(device const float* x        [[buffer(0)]],
                                 device float* s_scale        [[buffer(1)]],
                                 constant MoePrefillParams& p [[buffer(2)]],
                                 uint m    [[threadgroup_position_in_grid]],
                                 uint tid  [[thread_index_in_threadgroup]],
                                 uint sg   [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    float acc = 0.0f;
    for (uint h = 0; h < 2u; ++h) {
        const uint wi = tid * 2u + h;
        const uint col = wi * 4u;
        const uint packed = load_u32_rem(p.t[7].w, p.t[7].w_rem, wi);
        const uint g = col >> 6;
        const float s = load_bf16_rem(p.t[7].s, p.t[7].s_rem, g);
        const float b = load_bf16_rem(p.t[7].b, p.t[7].b_rem, g);
        const float4 wv = dequant_8b_4(packed, s, b);
        const float4 xv = *reinterpret_cast<device const float4*>(x + m * MP_HID + col);
        acc += dot(wv, xv);
    }
    const float ss = simd_sum(acc);
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float v = 0.0f;
        for (uint i = 0; i < 8u; ++i) v += red[i];
        s_scale[m] = 1.0f / (1.0f + exp(-v));
    }
}

// ---------------------------------------------------------------------------------------------
// 5c. Fused shared expert gate+up+SwiGLU (q8, gs=128) BF16-MMA BM=64, BN=64, BK=64, 256T.
//     M-major grid ((M+63)/64, 8, 1), tg (256, 1, 1).
// ---------------------------------------------------------------------------------------------
kernel void moe_prefill_sh_gate_up_swiglu_bf16_q8(device const float* x        [[buffer(0)]],
                                                  device float* s_act          [[buffer(1)]],
                                                  constant MoePrefillParams& p [[buffer(2)]],
                                                  uint2 tg [[threadgroup_position_in_grid]],
                                                  uint t   [[thread_index_in_threadgroup]],
                                                  uint sg  [[simdgroup_index_in_threadgroup]]) {
    threadgroup half As[64 * 68];
    threadgroup half Bg[64 * 68];
    threadgroup half Bu[64 * 68];

    const uint m0 = tg.x * 64u;
    const uint n0 = tg.y * 64u;
    const uint sg_r = sg >> 1;
    const uint sg_c = sg & 1u;

    simdgroup_float8x8 acc_g[2][4], acc_u[2][4];
    for (uint i = 0; i < 2u; ++i) {
        for (uint j = 0; j < 4u; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint is_up = t >> 7;
    const uint bn = (t >> 1) & 63u;
    const uint kh = t & 1u;
    const uint row = n0 + bn;
    const uint row_w = row * 512u;
    const uint row_s = row * 16u;
    device const uint* wb = is_up ? p.t[5].w : p.t[4].w;
    device const uint* sb = is_up ? p.t[5].s : p.t[4].s;
    device const uint* bb = is_up ? p.t[5].b : p.t[4].b;
    const uint w_rem = is_up ? p.t[5].w_rem : p.t[4].w_rem;
    const uint s_rem = is_up ? p.t[5].s_rem : p.t[4].s_rem;
    const uint b_rem = is_up ? p.t[5].b_rem : p.t[4].b_rem;
    threadgroup half* B_dst = (is_up ? Bu : Bg) + bn * 68u + kh * 32u;

    for (uint k0 = 0; k0 < MP_HID; k0 += 64u) {
        for (uint i = 0; i < 4u; ++i) {
            const uint idx4 = t + i * 256u;
            const uint r = idx4 >> 4;
            const uint c = (idx4 & 15u) * 4u;
            const uint gm = m0 + r;
            const float4 fv = (gm < p.M)
                ? *reinterpret_cast<device const float4*>(x + gm * MP_HID + k0 + c)
                : float4(0.0f);
            *reinterpret_cast<threadgroup half4*>(&As[r * 68u + c]) = half4(clamp(fv, -65504.0f, 65504.0f));
        }
        mp_dequant_32_tg_f16<8u>(wb, w_rem, sb, s_rem, bb, b_rem, row_w, row_s, k0 + kh * 32u, 7u, B_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint sk = 0; sk < 64u; sk += 8u) {
            simdgroup_matrix<half, 8, 8> a0, a1;
            simdgroup_load(a0, As + (sg_r * 16u) * 68u + sk, 68u, ulong2(0, 0), false);
            simdgroup_load(a1, As + (sg_r * 16u + 8u) * 68u + sk, 68u, ulong2(0, 0), false);
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_matrix<half, 8, 8> bg_f, bu_f;
                const uint rb = (sg_c * 32u + j * 8u) * 68u + sk;
                simdgroup_load(bg_f, Bg + rb, 68u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_g[0][j], a0, bg_f, acc_g[0][j]);
                simdgroup_multiply_accumulate(acc_g[1][j], a1, bg_f, acc_g[1][j]);
                simdgroup_load(bu_f, Bu + rb, 68u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_u[0][j], a0, bu_f, acc_u[0][j]);
                simdgroup_multiply_accumulate(acc_u[1][j], a1, bu_f, acc_u[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cg = reinterpret_cast<threadgroup float*>(Bg);
    threadgroup float* Cu = reinterpret_cast<threadgroup float*>(Bu);
    for (uint pass = 0; pass < 2u; ++pass) {
        if ((sg_r >> 1) == pass) {
            for (uint i = 0; i < 2u; ++i) {
                for (uint j = 0; j < 4u; ++j) {
                    const uint off_c = ((sg_r & 1u) * 16u + i * 8u) * 65u + sg_c * 32u + j * 8u;
                    simdgroup_store(acc_g[i][j], Cg + off_c, 65u);
                    simdgroup_store(acc_u[i][j], Cu + off_c, 65u);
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
                const float4 v = float4(Cg[r * 65u + c + 0u], Cg[r * 65u + c + 1u],
                                        Cg[r * 65u + c + 2u], Cg[r * 65u + c + 3u]);
                const float4 u = float4(Cu[r * 65u + c + 0u], Cu[r * 65u + c + 1u],
                                        Cu[r * 65u + c + 2u], Cu[r * 65u + c + 3u]);
                *reinterpret_cast<device float4*>(s_act + gm * MP_INTER + n0 + c) =
                    (v / (1.0f + exp(-v))) * u;
            }
        }
        if (pass == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------
// 6. weighted reduction of the 8 routed rows + scaled shared-expert output (float4 vectorized).
// Grid (M*2, 1, 1), tg (256,1,1): m = tg >> 1, c = ((tg & 1) * 256 + tid) * 4.
// ---------------------------------------------------------------------------------------------
kernel void moe_prefill_reduce_shared(device const float* tok_w          [[buffer(0)]],
                                      device const uint* tok_slot        [[buffer(1)]],
                                      device const float* m_down_sorted  [[buffer(2)]],
                                      device const float* shared_down    [[buffer(3)]],
                                      device const float* s_scale        [[buffer(4)]],
                                      device float* branch               [[buffer(5)]],
                                      constant MoePrefillParams& p       [[buffer(6)]],
                                      uint tg  [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    const uint m = tg >> 1;
    if (m >= p.M) return;
    const uint c = ((tg & 1u) * 256u + tid) * 4u;
    float tw[MP_TOPK];
    uint sl[MP_TOPK];
    for (uint k = 0; k < MP_TOPK; ++k) {
        tw[k] = tok_w[m * 8u + k];
        sl[k] = tok_slot[m * 8u + k];
    }
    float4 acc = float4(0.0f);
    for (uint k = 0; k < MP_TOPK; ++k) {
        acc += tw[k] * *reinterpret_cast<device const float4*>(m_down_sorted + sl[k] * MP_HID + c);
    }
    const float4 sh = *reinterpret_cast<device const float4*>(shared_down + m * MP_HID + c);
    *reinterpret_cast<device float4*>(branch + m * MP_HID + c) = acc + s_scale[m] * sh;
}
