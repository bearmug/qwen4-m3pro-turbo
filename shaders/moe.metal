// moe.metal - Qwen3.5-MoE sparse block (router + top-8 expert-union + 3-bit routed experts + 8-bit shared expert).
// All stages are encoded into ONE Metal 4 command buffer; the expert union (unique experts across the M rows)
// is built on the GPU and consumed by fixed-size grids (threadgroups with u >= num_unique return early),
// so there is zero CPU readback between router and experts. Fully deterministic (no atomics).
//
// Dispatch order (barrier between each numbered step):
//   1. moe_router_logits  (grid 32 x 128 thr)  || moe_shared_gate_up_q8 (grid 65 x 128 thr)
//   2. moe_select_union   (grid 1  x 256 thr)
//   3. moe_gate_up_swiglu_q3_union (grid (64, U_max) x 128 thr)
//   4. moe_down_accum_q3_union     (grid (256, U_max) x 128 thr)
//   5. moe_shared_down_reduce_q8   (grid 256 x 128 thr)   -> out[M, 2048]
#include "qmm_common.h"

constant constexpr uint MOE_HID = 2048;
constant constexpr uint MOE_NEXP = 256;
constant constexpr uint MOE_I = 512;     // routed expert + shared expert intermediate size
constant constexpr uint MOE_TOPK = 8;
constant constexpr uint MOE_MAXM = 8;    // rows per call (U_max = 8 * M <= 64)

// One quantized (or BF16) tensor: 4-byte aligned base pointers + residual byte offsets.
struct MoeQT {
    device const uint* w;
    device const uint* s;
    device const uint* b;
    uint w_rem;
    uint s_rem;
    uint b_rem;
    uint _pad;
};

struct MoeParams {
    MoeQT router;    // BF16 [256, 2048] (w only)
    MoeQT sw_gate;   // 3b/gs64 [256, 512, 192] words, scales [256, 512, 32]
    MoeQT sw_up;     // same as gate
    MoeQT sw_down;   // 3b/gs64 [256, 2048, 48] words, scales [256, 2048, 8]
    MoeQT sh_gate;   // 8b/gs128 [512, 512] words, scales [512, 16]
    MoeQT sh_up;
    MoeQT sh_down;   // 8b/gs128 [2048, 128] words, scales [2048, 4]
    MoeQT sh_egate;  // 8b/gs64 [1, 512] words, scales [1, 32]
    uint M;
    uint u_max;
    uint _p0;
    uint _p1;
};

inline float moe_silu(float v) { return v / (1.0f + exp(-v)); }

// ---------------------------------------------------------------------------------------------
// 1a. router logits: logits[m, e] = dot(x[m], gate_w[e]); 8 experts per TG (4 simdgroups x 2).
// ---------------------------------------------------------------------------------------------
kernel void moe_router_logits(device const float* x [[buffer(0)]],
                              device float* logits [[buffer(1)]],
                              constant MoeParams& p [[buffer(2)]],
                              uint tg [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint M = p.M;
    for (uint j = 0; j < 2u; ++j) {
        uint e = tg * 8u + sg * 2u + j;
        float acc[MOE_MAXM];
        for (uint m = 0; m < MOE_MAXM; ++m) acc[m] = 0.0f;
        if (p.router.w_rem == 0u) {
            device const uint* wrow = p.router.w + e * (MOE_HID / 2u);
            for (uint i = 0; i < MOE_HID / 64u; ++i) {
                uint wi = lane + 32u * i;
                uint wd = wrow[wi];
                float w0 = bf16_to_float(ushort(wd & 0xFFFFu));
                float w1 = bf16_to_float(ushort(wd >> 16));
                uint c = wi * 2u;
                for (uint m = 0; m < M; ++m) {
                    float2 xv = *reinterpret_cast<device const float2*>(x + m * MOE_HID + c);
                    acc[m] += w0 * xv.x + w1 * xv.y;
                }
            }
        } else {
            for (uint i = 0; i < MOE_HID / 32u; ++i) {
                uint c = lane + 32u * i;
                float wv = load_bf16_rem(p.router.w, p.router.w_rem, e * MOE_HID + c);
                for (uint m = 0; m < M; ++m) acc[m] += wv * x[m * MOE_HID + c];
            }
        }
        for (uint m = 0; m < M; ++m) {
            float s = simd_sum(acc[m]);
            if (lane == 0u) logits[m * MOE_NEXP + e] = s;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 2. softmax + top-8 per row + expert union. One threadgroup of 256 threads (8 simdgroups, one per row).
// union_w[u * 8 + m] = normalized routing weight of unique expert u for row m (0 if row m did not select it).
// ---------------------------------------------------------------------------------------------
kernel void moe_select_union(device const float* logits [[buffer(0)]],
                             device int* topk_idx [[buffer(1)]],
                             device float* topk_w [[buffer(2)]],
                             device uint* unique_experts [[buffer(3)]],
                             device float* union_w [[buffer(4)]],
                             device uint* num_unique [[buffer(5)]],
                             constant MoeParams& p [[buffer(6)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_idx[64];
    threadgroup float s_w[64];     // un-normalized exp(l - max) of the selected experts
    threadgroup float s_wn[64];    // normalized (and optionally MoDES-pruned) weights
    threadgroup uint s_keep[64];   // MoDES keep mask (1=keep, 0=prune)
    threadgroup uint s_first[64];
    threadgroup uint s_rank[64];
    threadgroup float s_uw[64 * 8];

    const uint M = p.M;
    const bool modes_on = (p._p0 != 0u);
    const float tau = modes_on ? as_type<float>(p._p0) : 0.0f;
    const uint min_k = modes_on ? min(p._p1 & 15u, MOE_TOPK) : MOE_TOPK;
    const bool renorm = modes_on && ((p._p1 & 16u) != 0u);
    for (uint i = tid; i < 64u * 8u; i += 256u) s_uw[i] = 0.0f;

    if (sg < M) {
        float ex[8];
        float mx = -INFINITY;
        for (uint j = 0; j < 8u; ++j) {
            ex[j] = logits[sg * MOE_NEXP + lane + 32u * j];
            mx = max(mx, ex[j]);
        }
        mx = simd_max(mx);
        for (uint j = 0; j < 8u; ++j) ex[j] = exp(ex[j] - mx);
        for (uint k = 0; k < MOE_TOPK; ++k) {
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
            if (lane == 0u) {
                s_idx[sg * 8u + k] = gi;
                s_w[sg * 8u + k] = gb;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nslots = M * MOE_TOPK;
    if (tid < nslots) {
        uint row = tid >> 3;
        uint kslot = tid & 7u;
        float sum = 0.0f;
        for (uint k = 0; k < MOE_TOPK; ++k) sum += s_w[row * 8u + k];
        float w = s_w[tid] / sum;
        uint keep = (!modes_on || (kslot < min_k) || (w >= tau)) ? 1u : 0u;
        s_keep[tid] = keep;
        s_wn[tid] = keep ? w : 0.0f;
        topk_idx[tid] = int(s_idx[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < nslots) {
        uint row = tid >> 3;
        float w = s_wn[tid];
        if (renorm) {
            float full_sum = 0.0f;
            float kept_sum = 0.0f;
            for (uint k = 0; k < MOE_TOPK; ++k) {
                float ek = s_w[row * 8u + k];
                full_sum += ek;
                if (s_keep[row * 8u + k] != 0u) kept_sum += ek;
            }
            float kept_norm = kept_sum / full_sum;
            w = (s_keep[tid] != 0u) ? ((s_w[tid] / full_sum) / max(kept_norm, 1e-12f)) : 0.0f;
            s_wn[tid] = w;
        }
        topk_w[tid] = w;
        uint first = 0u;
        if (s_keep[tid] != 0u) {
            uint e = s_idx[tid];
            first = 1u;
            for (uint j = 0; j < tid; ++j) {
                if (s_keep[j] != 0u && s_idx[j] == e) { first = 0u; break; }
            }
        }
        s_first[tid] = first;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < nslots) {
        uint r = 0u;
        for (uint j = 0; j < tid; ++j) r += s_first[j];
        s_rank[tid] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < nslots && s_keep[tid] != 0u) {
        uint e = s_idx[tid];
        uint u = 0u;
        for (uint j = 0; j <= tid; ++j) {
            if (s_keep[j] != 0u && s_idx[j] == e && s_first[j] != 0u) { u = s_rank[j]; break; }
        }
        if (s_first[tid] != 0u) unique_experts[u] = e;
        s_uw[u * 8u + (tid >> 3)] = s_wn[tid];
    }
    if (tid == 0u) {
        uint total = 0u;
        for (uint j = 0; j < nslots; ++j) total += s_first[j];
        num_unique[0] = total;
        num_unique[1] = 128u;
        num_unique[2] = total;
        num_unique[3] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 64u * 8u; i += 256u) union_w[i] = s_uw[i];
}

// ---------------------------------------------------------------------------------------------
// 3. routed gate+up (3-bit, gs64) + SwiGLU, per unique expert, all M rows.
// act[(u * M + m) * 512 + n]. TG = 4 simdgroups x 2 rows = 8 output rows; grid (64, U_max).
// ---------------------------------------------------------------------------------------------
inline void moe_q3_block_dot(constant MoeQT& q, uint word0, uint gidx, device const float* xb,
                             uint xstride, uint M, thread float* acc) {
    uint w0 = load_u32_rem(q.w, q.w_rem, word0);
    uint w1 = load_u32_rem(q.w, q.w_rem, word0 + 1u);
    uint w2 = load_u32_rem(q.w, q.w_rem, word0 + 2u);
    float s = load_bf16_rem(q.s, q.s_rem, gidx);
    float b = load_bf16_rem(q.b, q.b_rem, gidx);
    float wv[32];
    dequant_3b_32(w0, w1, w2, s, b, wv);
    for (uint m = 0; m < M; ++m) {
        device const float4* xp = reinterpret_cast<device const float4*>(xb + m * xstride);
        float a = 0.0f;
        for (uint i = 0; i < 8u; ++i) {
            float4 xv = xp[i];
            a += wv[4u * i] * xv.x + wv[4u * i + 1u] * xv.y + wv[4u * i + 2u] * xv.z + wv[4u * i + 3u] * xv.w;
        }
        acc[m] += a;
    }
}

kernel void moe_gate_up_swiglu_q3_union(device const uint* unique_experts [[buffer(0)]],
                                        device const uint* num_unique [[buffer(1)]],
                                        device const float* x [[buffer(2)]],
                                        device float* act [[buffer(3)]],
                                        constant MoeParams& p [[buffer(4)]],
                                        uint2 tgid [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint u = tgid.y;
    if (u >= num_unique[0]) return;
    const uint e = unique_experts[u];
    const uint M = p.M;
    for (uint j = 0; j < 2u; ++j) {
        uint row = tgid.x * 8u + sg * 2u + j;
        uint rglob = e * MOE_I + row;
        float ag[MOE_MAXM];
        float au[MOE_MAXM];
        for (uint m = 0; m < MOE_MAXM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
        for (uint i = 0; i < 2u; ++i) {
            uint blk = lane + 32u * i;  // 64 blocks of 32 columns
            uint word0 = rglob * 192u + blk * 3u;
            uint gidx = rglob * 32u + (blk >> 1);
            device const float* xb = x + blk * 32u;
            moe_q3_block_dot(p.sw_gate, word0, gidx, xb, MOE_HID, M, ag);
            moe_q3_block_dot(p.sw_up, word0, gidx, xb, MOE_HID, M, au);
        }
        for (uint m = 0; m < M; ++m) {
            float g = simd_sum(ag[m]);
            float uu = simd_sum(au[m]);
            if (lane == 0u) act[(u * M + m) * MOE_I + row] = moe_silu(g) * uu;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 4. routed down projection (3-bit, gs64): routed_tmp[(u * M + m) * 2048 + n] = union_w[u, m] * (act . down[e, n]).
// Each simdgroup handles 2 rows (16 lanes per row, 1 block of 32 columns per lane). Grid (256, U_max).
// ---------------------------------------------------------------------------------------------
kernel void moe_down_accum_q3_union(device const uint* unique_experts [[buffer(0)]],
                                    device const uint* num_unique [[buffer(1)]],
                                    device const float* union_w [[buffer(2)]],
                                    device const float* act [[buffer(3)]],
                                    device float* routed_tmp [[buffer(4)]],
                                    constant MoeParams& p [[buffer(5)]],
                                    uint2 tgid [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint u = tgid.y;
    if (u >= num_unique[0]) return;
    const uint e = unique_experts[u];
    const uint M = p.M;
    const uint half_id = lane >> 4;
    const uint blk = lane & 15u;  // 16 blocks of 32 columns = 512
    const uint row = tgid.x * 8u + sg * 2u + half_id;
    const uint rglob = e * MOE_HID + row;
    float acc[MOE_MAXM];
    for (uint m = 0; m < MOE_MAXM; ++m) acc[m] = 0.0f;
    moe_q3_block_dot(p.sw_down, rglob * 48u + blk * 3u, rglob * 8u + (blk >> 1),
                     act + (u * M) * MOE_I + blk * 32u, MOE_I, M, acc);
    for (uint m = 0; m < M; ++m) {
        float d = acc[m];
        d += simd_shuffle_xor(d, 8u);
        d += simd_shuffle_xor(d, 4u);
        d += simd_shuffle_xor(d, 2u);
        d += simd_shuffle_xor(d, 1u);
        if (blk == 0u) routed_tmp[(u * M + m) * MOE_HID + row] = d * union_w[u * 8u + m];
    }
}

// ---------------------------------------------------------------------------------------------
// 5a. shared expert gate+up (8-bit, gs128) + SwiGLU -> s_act[m, 512]; extra TG 64 computes
// s_scale[m] = sigmoid(dot(x[m], shared_expert_gate)) (8-bit, gs64, 1 row).
// ---------------------------------------------------------------------------------------------
kernel void moe_shared_gate_up_q8(device const float* x [[buffer(0)]],
                                  device float* s_act [[buffer(1)]],
                                  device float* s_scale [[buffer(2)]],
                                  constant MoeParams& p [[buffer(3)]],
                                  uint tg [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint M = p.M;
    if (tg == 64u) {
        if (sg != 0u) return;
        float acc[MOE_MAXM];
        for (uint m = 0; m < MOE_MAXM; ++m) acc[m] = 0.0f;
        for (uint i = 0; i < 16u; ++i) {
            uint wi = lane + 32u * i;
            uint col = wi * 4u;
            uint packed = load_u32_rem(p.sh_egate.w, p.sh_egate.w_rem, wi);
            uint g = col >> 6;
            float s = load_bf16_rem(p.sh_egate.s, p.sh_egate.s_rem, g);
            float b = load_bf16_rem(p.sh_egate.b, p.sh_egate.b_rem, g);
            float4 wv = dequant_8b_4(packed, s, b);
            for (uint m = 0; m < M; ++m) {
                float4 xv = *reinterpret_cast<device const float4*>(x + m * MOE_HID + col);
                acc[m] += dot(wv, xv);
            }
        }
        for (uint m = 0; m < M; ++m) {
            float v = simd_sum(acc[m]);
            if (lane == 0u) s_scale[m] = 1.0f / (1.0f + exp(-v));
        }
        return;
    }
    for (uint j = 0; j < 2u; ++j) {
        uint row = tg * 8u + sg * 2u + j;
        float ag[MOE_MAXM];
        float au[MOE_MAXM];
        for (uint m = 0; m < MOE_MAXM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
        for (uint i = 0; i < 16u; ++i) {
            uint wi = lane + 32u * i;
            uint col = wi * 4u;
            uint widx = row * 512u + wi;
            uint gidx = row * 16u + (col >> 7);
            uint pg = load_u32_rem(p.sh_gate.w, p.sh_gate.w_rem, widx);
            uint pu = load_u32_rem(p.sh_up.w, p.sh_up.w_rem, widx);
            float4 wg = dequant_8b_4(pg, load_bf16_rem(p.sh_gate.s, p.sh_gate.s_rem, gidx),
                                     load_bf16_rem(p.sh_gate.b, p.sh_gate.b_rem, gidx));
            float4 wu = dequant_8b_4(pu, load_bf16_rem(p.sh_up.s, p.sh_up.s_rem, gidx),
                                     load_bf16_rem(p.sh_up.b, p.sh_up.b_rem, gidx));
            for (uint m = 0; m < M; ++m) {
                float4 xv = *reinterpret_cast<device const float4*>(x + m * MOE_HID + col);
                ag[m] += dot(wg, xv);
                au[m] += dot(wu, xv);
            }
        }
        for (uint m = 0; m < M; ++m) {
            float g = simd_sum(ag[m]);
            float uu = simd_sum(au[m]);
            if (lane == 0u) s_act[m * MOE_I + row] = moe_silu(g) * uu;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 5b. shared down (8-bit, gs128) + deterministic reduction of routed_tmp[0..num_unique-1] + shared:
// out[m, n] = sum_u routed_tmp[u, m, n] + s_scale[m] * (s_act[m] . sh_down[n]).
// ---------------------------------------------------------------------------------------------
kernel void moe_shared_down_reduce_q8(device const float* s_act [[buffer(0)]],
                                      device const float* s_scale [[buffer(1)]],
                                      device const float* routed_tmp [[buffer(2)]],
                                      device const uint* num_unique [[buffer(3)]],
                                      device float* out [[buffer(4)]],
                                      constant MoeParams& p [[buffer(5)]],
                                      uint tg [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint M = p.M;
    const uint nu = num_unique[0];
    for (uint j = 0; j < 2u; ++j) {
        uint row = tg * 8u + sg * 2u + j;
        float acc[MOE_MAXM];
        for (uint m = 0; m < MOE_MAXM; ++m) acc[m] = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            uint wi = lane + 32u * i;  // 128 words per row
            uint col = wi * 4u;
            uint packed = load_u32_rem(p.sh_down.w, p.sh_down.w_rem, row * 128u + wi);
            uint gidx = row * 4u + (col >> 7);
            float4 wv = dequant_8b_4(packed, load_bf16_rem(p.sh_down.s, p.sh_down.s_rem, gidx),
                                     load_bf16_rem(p.sh_down.b, p.sh_down.b_rem, gidx));
            for (uint m = 0; m < M; ++m) {
                float4 av = *reinterpret_cast<device const float4*>(s_act + m * MOE_I + col);
                acc[m] += dot(wv, av);
            }
        }
        for (uint m = 0; m < M; ++m) {
            float sd = simd_sum(acc[m]);
            if (lane == 0u) {
                float r = 0.0f;
                for (uint u = 0; u < nu; ++u) r += routed_tmp[(u * M + m) * MOE_HID + row];
                out[m * MOE_HID + row] = r + s_scale[m] * sd;
            }
        }
    }
}
