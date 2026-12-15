// dflash.metal - DFlash2 parallel block-drafting kernels (5-layer gated-conv sliding-window GQA).
#include "qmm_common.h"

struct DfCaptureParams {
    uint M;
    uint slot;
    uint stride;   // num_target_layers * 2048 (10240)
    uint _pad;
};  // 16 B

struct DfRmsParams {
    uint M;
    uint D;
    uint w_rem;
    float eps;
};  // 16 B

struct DfConvParams {
    uint M;
    uint hidden;       // 2048
    uint dyn_stride;   // 512 (4 * 128)
    uint conv_groups;  // 128 (hidden / 16)
    uint base_rem;
    uint finish;       // 0 = prepare (tap 0/1), 1 = residual (stage 1 + add residual)
    uint _p0, _p1;
};  // 32 B

struct DfKvPrepParams {
    uint M;
    uint start_pos;
    uint window;     // 2048
    uint kv_heads;   // 2
    uint head_dim;   // 128
    uint k_norm_rem;
    uint _p0, _p1;
    float inv_freq[64];  // partial_rotary_factor=1.0, full NeoX half-split (64 pairs)
};  // 288 B

struct DfQkvPrepParams {
    uint M;
    uint ctx_len;
    uint q_heads;    // 16
    uint kv_heads;   // 2
    uint head_dim;   // 128
    uint qkv_stride; // 2560
    uint q_norm_rem;
    uint k_norm_rem;
    float inv_freq[64];
};  // 288 B

struct DfSdpaParams {
    uint M;
    uint ctx_len;
    uint window;     // 2048
    uint q_heads;    // 16
    uint kv_heads;   // 2
    uint head_dim;   // 128
    uint splits;     // 1, 4, or 8
    float scale;     // 1 / sqrt(128)
};  // 32 B

struct DfSwigluParams {
    uint M;
    uint inter;      // 6144
    uint _p0, _p1;
};  // 16 B

struct DfArgmaxBatchParams {
    uint M;
    uint N;
    uint parts;      // 256
    uint remap_cut;  // spec_count (276) if spec_first shortlist, else 0
    uint spec_base;  // 248044
    uint _p0, _p1, _p2;
};  // 32 B

struct DfTopKItem {
    float val;
    uint idx;
};  // 8 B

struct DfSelectorParams {
    uint draft_k;
    uint anchor_tok;
    uint vocab;
    uint top_k;
    float inv_temp;
    float top_p;
    float min_p;
    uint stochastic;
    float u[8];
};  // 64 B

// Copy trunk `mixed` [M, 2048] into `stage` [M, 5*2048] at column offset `slot * 2048`.
kernel void df_capture_slice(
    device const float* mixed [[buffer(0)]],
    device float* stage       [[buffer(1)]],
    constant DfCaptureParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    const uint total = p.M * 2048u;
    if (tid >= total) return;
    const uint row = tid >> 11;
    const uint col = tid & 2047u;
    stage[ulong(row) * p.stride + ulong(p.slot) * 2048u + col] = mixed[tid];
}

// Non-Gemma RMSNorm: y = x * rsqrt(mean(x^2) + eps) * w (no +1.0 offset).
// Grid (M, 1, 1), TG (256, 1, 1). Supports D multiple of 256 (e.g., 2048).
kernel void df_rmsnorm_bf16(
    device const float* x  [[buffer(0)]],
    device const uint* w   [[buffer(1)]],
    device float* y        [[buffer(2)]],
    constant DfRmsParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.M) return;
    threadgroup float sh_sum[8];
    const ulong base = ulong(row) * p.D;
    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += 256u) {
        const float v = x[base + d];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) sh_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) ss = sh_sum[tid];
    if (sg == 0u) {
        float tot = simd_sum(tid < 8u ? ss : 0.0f);
        if (lane == 0u) sh_sum[0] = precise::rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sh_sum[0];
    for (uint d = tid; d < p.D; d += 256u) {
        y[base + d] = x[base + d] * inv * load_bf16_rem(w, p.w_rem, d);
    }
}

// Dynamic grouped 2-tap causal convolution for DFlash2 parallel block drafting.
// base layout: [stage(2), tap(2), hidden(2048)] BF16.
// dyn layout:  [M, stage(2) * tap(2) * conv_groups(128)] float.
kernel void df_conv(
    device const float* input    [[buffer(0)]],
    device const float* dyn      [[buffer(1)]],
    device const uint* base_k    [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* output         [[buffer(4)]],
    constant DfConvParams& p     [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    const uint total = p.M * p.hidden;
    if (tid >= total) return;
    const uint row = tid / p.hidden;
    const uint ch = tid % p.hidden;
    const uint cg = ch >> 4;  // ch / 16
    const uint kind = (p.finish != 0u) ? 1u : 0u;
    const uint t0_base_idx = (kind * 2u) * p.hidden + ch;
    const uint t0_dyn_idx = row * p.dyn_stride + (kind * 2u) * p.conv_groups + cg;
    float val = input[tid] * (load_bf16_rem(base_k, p.base_rem, t0_base_idx) + dyn[t0_dyn_idx]);
    if (row > 0u) {
        const uint t1_base_idx = (kind * 2u + 1u) * p.hidden + ch;
        const uint t1_dyn_idx = row * p.dyn_stride + (kind * 2u + 1u) * p.conv_groups + cg;
        val += input[(row - 1u) * p.hidden + ch] *
               (load_bf16_rem(base_k, p.base_rem, t1_base_idx) + dyn[t1_dyn_idx]);
    }
    if (p.finish != 0u) val += residual[tid];
    output[tid] = val;
}

inline void df_neox_rope_128(threadgroup float* vec, uint tid, float pos, constant float* inv_freq,
                             device float* out_f32, device half* out_f16, bool write_f16)
{
    if (tid < 64u) {
        const float a = vec[tid];
        const float b = vec[tid + 64u];
        const float ang = pos * inv_freq[tid];
        const float c = precise::cos(ang);
        const float s = precise::sin(ang);
        const float y0 = a * c - b * s;
        const float y1 = b * c + a * s;
        if (write_f16) {
            out_f16[tid] = half(y0);
            out_f16[tid + 64u] = half(y1);
        } else {
            out_f32[tid] = y0;
            out_f32[tid + 64u] = y1;
        }
    }
}

// Context commit into ring [kv_heads(2), window(2048), head_dim(128)] FP16.
// Grid (M * kv_heads, 1, 1), TG (128, 1, 1).
kernel void df_context_kv_prep_rope(
    device const float* kv_packed [[buffer(0)]],  // [M, 512]: K[256] | V[256]
    device const uint* k_norm     [[buffer(1)]],  // BF16 [128]
    device half* k_ring           [[buffer(2)]],
    device half* v_ring           [[buffer(3)]],
    constant DfKvPrepParams& p    [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg / p.kv_heads;
    const uint kh = tg % p.kv_heads;
    if (row >= p.M) return;

    threadgroup float vec[128];
    threadgroup float sh_sum[4];
    const ulong kv_base = ulong(row) * (2u * p.kv_heads * p.head_dim);
    const float k_val = kv_packed[kv_base + kh * p.head_dim + tid];
    const float v_val = kv_packed[kv_base + p.kv_heads * p.head_dim + kh * p.head_dim + tid];

    float ss = simd_sum(k_val * k_val);
    if (lane == 0u) sh_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
        float tot = sh_sum[lane];
        tot += simd_shuffle_xor(tot, 1u);
        tot += simd_shuffle_xor(tot, 2u);
        if (lane == 0u) sh_sum[0] = precise::rsqrt(tot / float(p.head_dim) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vec[tid] = k_val * sh_sum[0] * load_bf16_rem(k_norm, p.k_norm_rem, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint abs_pos = p.start_pos + row;
    const uint slot = abs_pos % p.window;
    const ulong ring_off = (ulong(kh) * p.window + slot) * p.head_dim;
    v_ring[ring_off + tid] = half(v_val);
    df_neox_rope_128(vec, tid, float(abs_pos), p.inv_freq, nullptr, k_ring + ring_off, true);
}

// Draft block QKV prep: Q -> [M, 16, 128] f32, qK -> [2, M, 128] f32, qV -> [2, M, 128] f32.
// Grid (M * (q_heads + kv_heads), 1, 1), TG (128, 1, 1).
kernel void df_qkv_prep_rope(
    device const float* qkv     [[buffer(0)]],  // [M, 2560]: Q[2048] | K[256] | V[256]
    device const uint* q_norm   [[buffer(1)]],
    device const uint* k_norm   [[buffer(2)]],
    device float* Q             [[buffer(3)]],  // [M, 16, 128]
    device float* qK            [[buffer(4)]],  // [2, M, 128]
    device float* qV            [[buffer(5)]],  // [2, M, 128]
    constant DfQkvPrepParams& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint total_heads = p.q_heads + p.kv_heads;
    const uint row = tg / total_heads;
    const uint h = tg % total_heads;
    if (row >= p.M) return;

    threadgroup float vec[128];
    threadgroup float sh_sum[4];
    const bool is_q = (h < p.q_heads);
    const ulong row_base = ulong(row) * p.qkv_stride;
    const float x = is_q
        ? qkv[row_base + h * p.head_dim + tid]
        : qkv[row_base + p.q_heads * p.head_dim + (h - p.q_heads) * p.head_dim + tid];
    const float nw = is_q
        ? load_bf16_rem(q_norm, p.q_norm_rem, tid)
        : load_bf16_rem(k_norm, p.k_norm_rem, tid);

    if (!is_q) {
        const uint kh = h - p.q_heads;
        const float vv = qkv[row_base + (p.q_heads + p.kv_heads) * p.head_dim + kh * p.head_dim + tid];
        qV[(ulong(kh) * p.M + row) * p.head_dim + tid] = vv;
    }

    float ss = simd_sum(x * x);
    if (lane == 0u) sh_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
        float tot = sh_sum[lane];
        tot += simd_shuffle_xor(tot, 1u);
        tot += simd_shuffle_xor(tot, 2u);
        if (lane == 0u) sh_sum[0] = precise::rsqrt(tot / float(p.head_dim) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    vec[tid] = x * sh_sum[0] * nw;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float pos = float(p.ctx_len + row);
    device float* dst = is_q
        ? (Q + (ulong(row) * p.q_heads + h) * p.head_dim)
        : (qK + (ulong(h - p.q_heads) * p.M + row) * p.head_dim);
    df_neox_rope_128(vec, tid, pos, p.inv_freq, dst, nullptr, false);
}

// Sliding-window causal GQA SDPA (q_heads=16, kv_heads=2, D=128, M<=8, window=2048).
// Grid (q_heads * splits, 1, 1), TG (256, 1, 1): 8 simdgroups -> simdgroup sg owns query row m=sg.
// When splits == 1, writes directly to `out` [M, 16, 128]; else writes partials for df_sdpa_reduce.
kernel void df_sdpa_m8(
    device const float* Q    [[buffer(0)]],
    device const half* k_ring [[buffer(1)]],
    device const half* v_ring [[buffer(2)]],
    device const float* qK   [[buffer(3)]],
    device const float* qV   [[buffer(4)]],
    device float* part_o     [[buffer(5)]],  // [splits, M, 16, 128] or final out [M, 16, 128] when splits==1
    device float2* part_ms   [[buffer(6)]],  // [splits, M, 16] (unused when splits==1)
    constant DfSdpaParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint qh = tg % p.q_heads;
    const uint split = tg / p.q_heads;
    const uint kh = qh >> 3;  // 8 Q heads per KV head
    const uint m = sg;

    threadgroup half sh_k[16][128];
    threadgroup half sh_v[16][128];

    float q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (m < p.M) {
        const ulong q_off = (ulong(m) * p.q_heads + qh) * 128u + lane;
        q0 = Q[q_off];
        q1 = Q[q_off + 32u];
        q2 = Q[q_off + 64u];
        q3 = Q[q_off + 96u];
    }
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
    float rm = -INFINITY, rs = 0.0f;

    const uint min_start = (p.ctx_len >= (p.window - 1u)) ? (p.ctx_len - (p.window - 1u)) : 0u;
    const uint row_start = (p.ctx_len + m >= (p.window - 1u)) ? (p.ctx_len + m - (p.window - 1u)) : 0u;
    const uint u = tid >> 4;     // 0..15 key row in tile
    const uint d8 = (tid & 15u) * 8u;
    const ulong kv_ring_base = ulong(kh) * p.window * 128u;

    for (uint tile = min_start + split * 16u; tile < p.ctx_len; tile += p.splits * 16u) {
        const uint tpos = tile + u;
        if (tpos < p.ctx_len) {
            const uint slot = tpos % p.window;
            const ulong src = kv_ring_base + ulong(slot) * 128u + d8;
            const uint4 pk = *reinterpret_cast<device const uint4*>(k_ring + src);
            const uint4 pv = *reinterpret_cast<device const uint4*>(v_ring + src);
            *reinterpret_cast<threadgroup uint4*>(&sh_k[u][d8]) = pk;
            *reinterpret_cast<threadgroup uint4*>(&sh_v[u][d8]) = pv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (m < p.M) {
            const uint n_valid = min(16u, p.ctx_len - tile);
            for (uint i = 0; i < n_valid; ++i) {
                if (tile + i < row_start) continue;
                const float d = q0 * float(sh_k[i][lane]) + q1 * float(sh_k[i][lane + 32u]) +
                                q2 * float(sh_k[i][lane + 64u]) + q3 * float(sh_k[i][lane + 96u]);
                const float score = simd_sum(d) * p.scale;
                const float nm = max(rm, score);
                const float sc = (rm == -INFINITY) ? 0.0f : exp(rm - nm);
                const float prob = exp(score - nm);
                rm = nm;
                rs = rs * sc + prob;
                o0 = o0 * sc + prob * float(sh_v[i][lane]);
                o1 = o1 * sc + prob * float(sh_v[i][lane + 32u]);
                o2 = o2 * sc + prob * float(sh_v[i][lane + 64u]);
                o3 = o3 * sc + prob * float(sh_v[i][lane + 96u]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Current block causal attention [0..m].
    if (split + 1u == p.splits && m < p.M) {
        const ulong cur_base = ulong(kh) * p.M * 128u;
        for (uint j = 0; j <= m; ++j) {
            const ulong k_off = cur_base + ulong(j) * 128u + lane;
            const float d = q0 * qK[k_off] + q1 * qK[k_off + 32u] + q2 * qK[k_off + 64u] + q3 * qK[k_off + 96u];
            const float score = simd_sum(d) * p.scale;
            const float nm = max(rm, score);
            const float sc = (rm == -INFINITY) ? 0.0f : exp(rm - nm);
            const float prob = exp(score - nm);
            rm = nm;
            rs = rs * sc + prob;
            o0 = o0 * sc + prob * qV[k_off];
            o1 = o1 * sc + prob * qV[k_off + 32u];
            o2 = o2 * sc + prob * qV[k_off + 64u];
            o3 = o3 * sc + prob * qV[k_off + 96u];
        }
    }

    if (m >= p.M) return;

    if (p.splits == 1u) {
        const float inv = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
        const ulong out_off = (ulong(m) * p.q_heads + qh) * 128u + lane;
        part_o[out_off] = o0 * inv;
        part_o[out_off + 32u] = o1 * inv;
        part_o[out_off + 64u] = o2 * inv;
        part_o[out_off + 96u] = o3 * inv;
    } else {
        const ulong idx = (ulong(split) * p.M + m) * p.q_heads + qh;
        const ulong o_off = idx * 128u + lane;
        part_o[o_off] = o0;
        part_o[o_off + 32u] = o1;
        part_o[o_off + 64u] = o2;
        part_o[o_off + 96u] = o3;
        if (lane == 0u) part_ms[idx] = float2(rm, rs);
    }
}

// Grid (M * q_heads, 1, 1), TG (128, 1, 1): reduces split partials -> out [M, 16, 128].
kernel void df_sdpa_reduce(
    device const float* part_o  [[buffer(0)]],
    device const float2* part_ms [[buffer(1)]],
    device float* out           [[buffer(2)]],
    constant DfSdpaParams& p    [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint m = tg / p.q_heads;
    const uint qh = tg % p.q_heads;
    if (m >= p.M) return;

    float m_all = -INFINITY;
    for (uint s = 0; s < p.splits; ++s) {
        const ulong idx = (ulong(s) * p.M + m) * p.q_heads + qh;
        m_all = max(m_all, part_ms[idx].x);
    }
    float acc = 0.0f;
    float s_all = 0.0f;
    for (uint s = 0; s < p.splits; ++s) {
        const ulong idx = (ulong(s) * p.M + m) * p.q_heads + qh;
        const float2 ms = part_ms[idx];
        if (ms.x == -INFINITY || ms.y == 0.0f) continue;
        const float w = exp(ms.x - m_all);
        s_all += ms.y * w;
        acc += part_o[idx * 128u + tid] * w;
    }
    const float inv = (s_all > 0.0f) ? (1.0f / s_all) : 0.0f;
    out[(ulong(m) * p.q_heads + qh) * 128u + tid] = acc * inv;
}

// Concatenated [gate(inter) | up(inter)] -> act(inter) = silu(gate) * up.
kernel void df_swiglu(
    device const float* gate_up [[buffer(0)]],
    device float* act           [[buffer(1)]],
    constant DfSwigluParams& p  [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    const uint total = p.M * p.inter;
    if (tid >= total) return;
    const uint m = tid / p.inter;
    const uint c = tid % p.inter;
    const ulong base = ulong(m) * (2u * p.inter) + c;
    const float g = gate_up[base];
    const float u = gate_up[base + p.inter];
    act[tid] = (g / (1.0f + exp(-g))) * u;
}

// Stage-2 argmax with optional spec-first shortlist remap: grid (M, 1, 1), tg (256, 1, 1).
kernel void df_argmax_batch_specfirst(
    device const float* partial_val   [[buffer(0)]],
    device const int* partial_idx     [[buffer(1)]],
    device int* out_ids               [[buffer(2)]],
    constant DfArgmaxBatchParams& p   [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg >= p.M) return;
    threadgroup float sh_v[8];
    threadgroup int sh_i[8];
    threadgroup uint sh_has[8];

    float bv = partial_val[tg * 256u + tid];
    int bi = partial_idx[tg * 256u + tid];
    bool has = bi >= 0;

    auto merge = [](thread bool& ah, thread float& av, thread int& ai, bool bh, float bval, int bidx) {
        if (bh && (!ah || bval > av || (bval == av && bidx < ai))) {
            ah = true;
            av = bval;
            ai = bidx;
        }
    };

    for (ushort off = 16; off >= 1; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        const uint oh = simd_shuffle_xor(uint(has ? 1u : 0u), off);
        merge(has, bv, bi, oh != 0u, ov, oi);
    }
    if (lane == 0u) {
        sh_v[sg] = bv;
        sh_i[sg] = bi;
        sh_has[sg] = has ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        bool h = (lane < 8u) && (sh_has[lane] != 0u);
        float v = (lane < 8u) ? sh_v[lane] : 0.0f;
        int idx = (lane < 8u) ? sh_i[lane] : 0;
        for (ushort off = 4; off >= 1; off >>= 1) {
            const float ov = simd_shuffle_xor(v, off);
            const int oi = simd_shuffle_xor(idx, off);
            const uint oh = simd_shuffle_xor(uint(h ? 1u : 0u), off);
            merge(h, v, idx, oh != 0u, ov, oi);
        }
        if (tid == 0u) {
            idx = h ? idx : 0;
            if (p.remap_cut != 0u) {
                idx = (uint(idx) < p.remap_cut) ? int(p.spec_base + uint(idx)) : int(uint(idx) - p.remap_cut);
            }
            out_ids[tg] = idx;
        }
    }
}

// DFlash2 sequential path selector over Top-16 candidates per step (grid (1,1,1), tg (256,1,1)).
// Scores edges using per-row symmetric int8 codebooks: edge = dot(pred[prev] * sel_h[step], succ[cand]).
kernel void df_selector_path(
    device const DfTopKItem* top32_out [[buffer(0)]],
    device const float* sel_h          [[buffer(1)]],  // [draft_k, 256]
    device const char* pred_q          [[buffer(2)]],  // [vocab, 256]
    device const half* pred_s          [[buffer(3)]],  // [vocab]
    device const char* succ_q          [[buffer(4)]],  // [vocab, 256]
    device const half* succ_s          [[buffer(5)]],  // [vocab]
    device int* out_toks               [[buffer(6)]],  // [draft_k] -> dt[1..draft_k]
    device DfTopKItem* top32_saved     [[buffer(7)]],  // [draft_k, 32] when stochastic != 0
    constant DfSelectorParams& p       [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup uint sh_prev;
    threadgroup uint sh_tok[16];
    threadgroup float sh_val[16];
    threadgroup float sh_sval[32];
    threadgroup uint sh_stok[32];

    if (tid == 0u) sh_prev = p.anchor_tok;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < p.draft_k; ++step) {
        const uint prev = min(sh_prev, p.vocab - 1u);
        const float pscale = float(pred_s[prev]);
        float pctx[8];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint dim = lane + k * 32u;
            pctx[k] = float(pred_q[ulong(prev) * 256u + dim]) * pscale * sel_h[ulong(step) * 256u + dim];
        }

        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint j = pass * 8u + sg;
            const DfTopKItem it = top32_out[ulong(step) * 32u + j];
            const bool valid = (it.idx < p.vocab) && isfinite(it.val);
            const uint safe_tok = valid ? it.idx : 0u;
            float dot = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                dot += pctx[k] * float(succ_q[ulong(safe_tok) * 256u + lane + k * 32u]);
            }
            const float edge = valid ? (simd_sum(dot) * float(succ_s[safe_tok])) : 0.0f;
            if (lane == 0u) {
                sh_tok[j] = valid ? it.idx : 0xffffffffu;
                sh_val[j] = valid ? (it.val + edge) : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            if (lane < 16u) {
                const float cv = sh_val[lane];
                const uint ct = sh_tok[lane];
                const bool cf = (ct < p.vocab) && isfinite(cv);
                uint rank = 0u;
                for (uint m = 0u; m < 16u; ++m) {
                    const float mv = sh_val[m];
                    const uint mt = sh_tok[m];
                    const bool mf = (mt < p.vocab) && isfinite(mv);
                    const bool higher = (mf && !cf) ||
                                        (mf && cf && (mv > cv || (mv == cv && (mt < ct || (mt == ct && m < lane))))) ||
                                        (!mf && !cf && m < lane);
                    if (higher) ++rank;
                }
                sh_sval[rank] = cv;
                sh_stok[rank] = ct;
            } else {
                sh_sval[lane] = -INFINITY;
                sh_stok[lane] = 0xffffffffu;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (p.stochastic == 0u) {
                if (lane == 0u) {
                    uint ch = sh_stok[0];
                    if (ch >= p.vocab) ch = 0u;
                    out_toks[step] = int(ch);
                    sh_prev = ch;
                }
            } else {
                const float sv = sh_sval[lane];
                const uint st = sh_stok[lane];
                top32_saved[ulong(step) * 32u + lane] = DfTopKItem{sv, st};
                const bool valid = (lane < p.top_k) && (st < p.vocab) && isfinite(sv);
                const float mv = simd_max(valid ? sv : -INFINITY);
                float w = valid ? precise::exp((sv - mv) * p.inv_temp) : 0.0f;
                const float sum_w = simd_sum(w);
                float prob = (sum_w > 0.0f && isfinite(sum_w)) ? (w / sum_w) : 0.0f;
                const float max_p = simd_max(prob);
                if (p.min_p > 0.0f && lane > 0u && prob < p.min_p * max_p) prob = 0.0f;
                const float s1 = simd_sum(prob);
                if (s1 > 0.0f) prob /= s1;
                const float cum = simd_prefix_inclusive_sum(prob);
                const float prev_cum = cum - prob;
                if (p.top_p > 0.0f && p.top_p < 1.0f && lane > 0u && prev_cum >= p.top_p) prob = 0.0f;
                const float s2 = simd_sum(prob);
                const float q = (s2 > 0.0f) ? (prob / s2) : (lane == 0u ? 1.0f : 0.0f);
                const float cdf = simd_prefix_inclusive_sum(q);
                const uint hit = (q > 0.0f && cdf > p.u[step]) ? lane : 32u;
                uint chosen = simd_min(hit);
                if (chosen >= 32u) chosen = simd_max(q > 0.0f ? lane : 0u);
                uint tok = simd_shuffle(st, ushort(chosen));
                if (tok >= p.vocab) tok = 0u;
                if (lane == 0u) {
                    out_toks[step] = int(tok);
                    sh_prev = tok;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
