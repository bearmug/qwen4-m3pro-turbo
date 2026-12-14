// qsa.metal - Qwen Sparse Attention (QSA) + Lightning Indexer kernels (B2.4).
// Projections (q/k/v/o/index_qk) are done by qmm.metal; these kernels do everything in between.
// Every read from a weight tensor (norm weights) goes through load_bf16_rem (unaligned safetensors).
#include "qmm_common.h"

// Must match QsaParams in tests/test_qsa.mm (and the engine host code) byte-for-byte.
struct QsaParams {
    uint M;                 // query rows in this call
    uint offset;            // number of tokens already in the caches (position of row 0)
    uint cache_stride;      // tokens per KV head in k_cache / v_cache
    uint num_blocks;        // (offset + M) / 4 : complete pooled blocks after this call
    uint first_new_block;   // first block to (re)pool
    uint sparse;            // 1 => sparse QSA attention, 0 => dense causal
    uint score_stride;      // floats per row in scores buffer
    uint q_norm_rem;
    uint k_norm_rem;
    uint iq_norm_rem;
    uint ik_norm_rem;
    uint _pad;
    float inv_freq[32];     // 1 / 1e7^(2j/64), computed on host in double
};

constant uint QSA_D = 256;
constant uint QSA_HQ = 16;
constant uint QSA_ROT_HALF = 32;
constant uint QSA_IDX_D = 128;
constant uint QSA_BLOCK = 4;
constant uint QSA_TOPK = 512;
constant float QSA_EPS = 1e-6f;

// Block-wide sum over `nthreads` (multiple of 32, <= 256). `red` has >= 8 floats.
inline float qsa_tg_sum(float v, threadgroup float* red, uint tid, uint nthreads) {
    float s = simd_sum(v);
    if ((tid & 31u) == 0u) red[tid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < (nthreads >> 5); ++i) tot += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}

// Partial RoPE on the first 64 dims (rotate_half pairing d <-> d+/-32). `buf` holds the whole vector.
inline float qsa_rope_dim(threadgroup const float* buf, uint d, float pos, constant QsaParams& p) {
    float y = buf[d];
    if (d < 64u) {
        uint j = d & 31u;
        float ang = pos * p.inv_freq[j];
        float c = precise::cos(ang);
        float s = precise::sin(ang);
        if (d < QSA_ROT_HALF) y = buf[d] * c - buf[d + QSA_ROT_HALF] * s;
        else y = buf[d] * c + buf[d - QSA_ROT_HALF] * s;
    }
    return y;
}

// ---------------------------------------------------------------------------------------------
// Kernel 1: q/k RMSNorm(1+w) + partial RoPE, KV cache append. Grid: M*18 TGs, 256 threads.
//   tg = t*18 + h ; h<16 -> Q head, h>=16 -> K/V head (h-16).
// ---------------------------------------------------------------------------------------------
kernel void qsa_prep_qkv_rope(
    device const float* q_proj_out  [[buffer(0)]],   // [M, 16, 512] (Q | gate)
    device const float* k_raw       [[buffer(1)]],   // [M, 2, 256]
    device const float* v_raw       [[buffer(2)]],   // [M, 2, 256]
    device const uint* q_norm       [[buffer(3)]],   // bf16 [256]
    device const uint* k_norm       [[buffer(4)]],   // bf16 [256]
    device float* Q                 [[buffer(5)]],   // [M, 16, 256]
    device half* k_cache            [[buffer(6)]],   // [2, cache_stride, 256] FP16
    device half* v_cache            [[buffer(7)]],   // [2, cache_stride, 256] FP16
    constant QsaParams& p           [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    threadgroup float buf[256];
    threadgroup float red[8];
    const uint t = tg / 18u;
    const uint h = tg % 18u;
    const bool isq = h < QSA_HQ;
    const float pos = float(p.offset + t);

    float x;
    float w;
    if (isq) {
        x = q_proj_out[(t * QSA_HQ + h) * 512u + tid];
        w = load_bf16_rem(q_norm, p.q_norm_rem, tid);
    } else {
        x = k_raw[(t * 2u + (h - QSA_HQ)) * QSA_D + tid];
        w = load_bf16_rem(k_norm, p.k_norm_rem, tid);
    }
    float ss = qsa_tg_sum(x * x, red, tid, 256u);
    float y = x * precise::rsqrt(ss * (1.0f / 256.0f) + QSA_EPS) * (1.0f + w);
    buf[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = qsa_rope_dim(buf, tid, pos, p);

    if (isq) {
        Q[(t * QSA_HQ + h) * QSA_D + tid] = o;
    } else {
        const uint hk = h - QSA_HQ;
        const uint row = (hk * p.cache_stride + p.offset + t) * QSA_D + tid;
        k_cache[row] = half(o);
        v_cache[row] = half(v_raw[(t * 2u + hk) * QSA_D + tid]);
    }
}

// ---------------------------------------------------------------------------------------------
// Kernel 2a: indexer q RMSNorm(1+w)+RoPE; append raw indexer k + position. Grid: M*5 TGs, 128 threads.
// ---------------------------------------------------------------------------------------------
kernel void qsa_indexer_prep(
    device const float* idx_qk      [[buffer(0)]],   // [M, 5, 128]
    device const uint* iq_norm      [[buffer(1)]],   // bf16 [128]
    device float* idx_q             [[buffer(2)]],   // [M, 4, 128]
    device half* idx_k_cache        [[buffer(3)]],   // [cache_stride, 128] FP16
    device int* idx_pos_cache       [[buffer(4)]],   // [cache_stride]
    constant QsaParams& p           [[buffer(5)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    threadgroup float buf[128];
    threadgroup float red[8];
    const uint t = tg / 5u;
    const uint h = tg % 5u;
    const float x = idx_qk[(t * 5u + h) * QSA_IDX_D + tid];
    if (h == 4u) {
        idx_k_cache[(p.offset + t) * QSA_IDX_D + tid] = half(x);
        if (tid == 0u) idx_pos_cache[p.offset + t] = int(p.offset + t);
        return;
    }
    const float w = load_bf16_rem(iq_norm, p.iq_norm_rem, tid);
    float ss = qsa_tg_sum(x * x, red, tid, 128u);
    float y = x * precise::rsqrt(ss * (1.0f / 128.0f) + QSA_EPS) * (1.0f + w);
    buf[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    idx_q[(t * 4u + h) * QSA_IDX_D + tid] = qsa_rope_dim(buf, tid, float(p.offset + t), p);
}

// ---------------------------------------------------------------------------------------------
// Cache-only variants (MTP catch-up with DraftOutput::None): only what later tokens read.
// qsa_prep_kv_rope: K RMSNorm+RoPE and V append (identical math to the K/V branch of qsa_prep_qkv_rope).
// Grid: M*2 TGs, 256 threads. tg = t*2 + hk.
// ---------------------------------------------------------------------------------------------
kernel void qsa_prep_kv_rope(
    device const float* k_raw       [[buffer(0)]],   // [M, 2, 256]
    device const float* v_raw       [[buffer(1)]],   // [M, 2, 256]
    device const uint* k_norm       [[buffer(2)]],   // bf16 [256]
    device half* k_cache            [[buffer(3)]],   // [2, cache_stride, 256] FP16
    device half* v_cache            [[buffer(4)]],
    constant QsaParams& p           [[buffer(5)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    threadgroup float buf[256];
    threadgroup float red[8];
    const uint t = tg >> 1;
    const uint hk = tg & 1u;
    const float pos = float(p.offset + t);
    float x = k_raw[(t * 2u + hk) * QSA_D + tid];
    float w = load_bf16_rem(k_norm, p.k_norm_rem, tid);
    float ss = qsa_tg_sum(x * x, red, tid, 256u);
    float y = x * precise::rsqrt(ss * (1.0f / 256.0f) + QSA_EPS) * (1.0f + w);
    buf[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = qsa_rope_dim(buf, tid, pos, p);
    const uint row = (hk * p.cache_stride + p.offset + t) * QSA_D + tid;
    k_cache[row] = half(o);
    v_cache[row] = half(v_raw[(t * 2u + hk) * QSA_D + tid]);
}

// qsa_indexer_prep_k: raw indexer K + position append only (the h == 4 branch of qsa_indexer_prep).
// Grid: M TGs, 128 threads.
kernel void qsa_indexer_prep_k(
    device const float* idx_qk      [[buffer(0)]],   // [M, 5, 128]
    device half* idx_k_cache        [[buffer(1)]],   // [cache_stride, 128] FP16
    device int* idx_pos_cache       [[buffer(2)]],   // [cache_stride]
    constant QsaParams& p           [[buffer(3)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    idx_k_cache[(p.offset + tg) * QSA_IDX_D + tid] = half(idx_qk[(tg * 5u + 4u) * QSA_IDX_D + tid]);
    if (tid == 0u) idx_pos_cache[p.offset + tg] = int(p.offset + tg);
}

// ---------------------------------------------------------------------------------------------
// Kernel 2b: pool newly completed 4-token blocks. Grid: (num_blocks - first_new_block) TGs, 128 threads.
// Must run after qsa_indexer_prep (barrier) because a block may span old and new cache rows.
// ---------------------------------------------------------------------------------------------
kernel void qsa_indexer_pool_blocks(
    device const half* idx_k_cache  [[buffer(0)]],
    device const int* idx_pos_cache [[buffer(1)]],
    device const uint* ik_norm      [[buffer(2)]],   // bf16 [128]
    device half* idx_block_keys     [[buffer(3)]],   // [blocks, 128] FP16
    constant QsaParams& p           [[buffer(4)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    threadgroup float buf[128];
    threadgroup float red[8];
    const uint b = p.first_new_block + tg;
    if (b >= p.num_blocks) return;
    const uint base = b * QSA_BLOCK * QSA_IDX_D + tid;
    float m = 0.25f * (float(idx_k_cache[base]) + float(idx_k_cache[base + QSA_IDX_D]) +
                       float(idx_k_cache[base + 2u * QSA_IDX_D]) + float(idx_k_cache[base + 3u * QSA_IDX_D]));
    const float w = load_bf16_rem(ik_norm, p.ik_norm_rem, tid);
    float ss = qsa_tg_sum(m * m, red, tid, 128u);
    float y = m * precise::rsqrt(ss * (1.0f / 128.0f) + QSA_EPS) * (1.0f + w);
    buf[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float pos = float(idx_pos_cache[b * QSA_BLOCK]);
    idx_block_keys[b * QSA_IDX_D + tid] = half(qsa_rope_dim(buf, tid, pos, p));
}

// ---------------------------------------------------------------------------------------------
// Kernel 3a: block scores. Grid: (ceil(num_blocks/128), M) TGs, 128 threads; thread = (block, row).
// ---------------------------------------------------------------------------------------------
kernel void qsa_indexer_scores(
    device const float* idx_q       [[buffer(0)]],   // [M, 4, 128]
    device const half* block_keys   [[buffer(1)]],   // [blocks, 128] FP16
    device float* scores            [[buffer(2)]],   // [M, score_stride]
    constant QsaParams& p           [[buffer(3)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    const uint b = gid.x;
    const uint t = gid.y;
    if (b >= p.num_blocks || t >= p.M) return;
    const uint cc = (p.offset + t + 1u) / QSA_BLOCK;
    float r = -INFINITY;
    if (b < cc) {
        device const half4* kv = reinterpret_cast<device const half4*>(block_keys + b * QSA_IDX_D);
        float acc = 0.0f;
        for (uint h = 0; h < 4u; ++h) {
            device const float4* qv = reinterpret_cast<device const float4*>(idx_q + (t * 4u + h) * QSA_IDX_D);
            float d = 0.0f;
            for (uint i = 0; i < QSA_IDX_D / 4u; ++i) d += dot(qv[i], float4(kv[i]));
            acc += max(d, 0.0f);
        }
        r = acc * 0.08838834764831845f;  // 1/sqrt(128)
    }
    scores[t * p.score_stride + b] = r;
}

// ---------------------------------------------------------------------------------------------
// Kernel 3a': tiled block scores. Grid: (ceil(num_blocks/128), ceil(M/8)) TGs, 128 threads.
// Each thread owns one block: block_keys[b] is read from global memory ONCE per 8 query rows; the
// 8x4x128 idx_q tile is staged in threadgroup memory (16 KB). Bit-identical math to qsa_indexer_scores.
// ---------------------------------------------------------------------------------------------
constant uint QSA_TM = 8;
kernel void qsa_indexer_scores_tiled(
    device const float* idx_q       [[buffer(0)]],   // [M, 4, 128]
    device const half* block_keys   [[buffer(1)]],   // [blocks, 128] FP16
    device float* scores            [[buffer(2)]],   // [M, score_stride]
    constant QsaParams& p           [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    threadgroup float sh_q[QSA_TM * 4u * QSA_IDX_D];
    const uint t0 = tgid.y * QSA_TM;
    if (t0 >= p.M) return;
    const uint tm = min(QSA_TM, p.M - t0);
    const uint nq = tm * 4u * QSA_IDX_D;
    for (uint i = tid; i < nq; i += 128u) sh_q[i] = idx_q[t0 * 4u * QSA_IDX_D + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b = tgid.x * 128u + tid;
    if (b >= p.num_blocks) return;
    half4 kv[32];
    device const half4* kp = reinterpret_cast<device const half4*>(block_keys + b * QSA_IDX_D);
    for (uint i = 0; i < 32u; ++i) kv[i] = kp[i];
    for (uint lt = 0; lt < tm; ++lt) {
        const uint t = t0 + lt;
        const uint cc = (p.offset + t + 1u) / QSA_BLOCK;
        float r = -INFINITY;
        if (b < cc) {
            float acc = 0.0f;
            for (uint h = 0; h < 4u; ++h) {
                threadgroup const float4* qv =
                    reinterpret_cast<threadgroup const float4*>(sh_q + (lt * 4u + h) * QSA_IDX_D);
                float d = 0.0f;
                for (uint i = 0; i < 32u; ++i) d += dot(qv[i], float4(kv[i]));
                acc += max(d, 0.0f);
            }
            r = acc * 0.08838834764831845f;
        }
        scores[t * p.score_stride + b] = r;
    }
}

// ---------------------------------------------------------------------------------------------
// Kernel 3b: exact top-512 per row via 4-pass 8-bit radix select + tie fill. Grid: M TGs, 256 threads.
// Always emits exactly min(cc,512) distinct valid indices; remaining slots are -1.
// Equal-score ties at the threshold are filled deterministically in ascending index order via prefix sum.
// ---------------------------------------------------------------------------------------------
inline uint qsa_ordered_key(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void qsa_indexer_topk(
    device const float* scores      [[buffer(0)]],
    device int* selected            [[buffer(1)]],   // [M, 512]
    constant QsaParams& p           [[buffer(2)]],
    uint t                          [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint hist[256];
    threadgroup uint sh_sg_gt[8];
    threadgroup uint sh_sg_eq[8];
    threadgroup uint sh_prefix;
    threadgroup uint sh_k;
    threadgroup uint sh_gt_base;
    threadgroup uint sh_eq_base;

    const uint cc = (p.offset + t + 1u) / QSA_BLOCK;
    device const float* row = scores + t * p.score_stride;
    device int* out = selected + t * QSA_TOPK;

    if (cc <= QSA_TOPK) {
        for (uint i = tid; i < QSA_TOPK; i += 256u) out[i] = (i < cc) ? int(i) : -1;
        return;
    }
    if (tid == 0u) {
        sh_prefix = 0u;
        sh_k = QSA_TOPK;
        sh_gt_base = 0u;
        sh_eq_base = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0; pass < 4u; ++pass) {
        const uint shift = 24u - 8u * pass;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint prefix = sh_prefix;
        for (uint i = tid; i < cc; i += 256u) {
            uint key = qsa_ordered_key(row[i]);
            if (pass == 0u || (key >> (shift + 8u)) == prefix) {
                atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint cum = 0u;
            const uint kk = sh_k;
            for (int bin = 255; bin >= 0; --bin) {
                uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
                if (cum + c >= kk) {
                    sh_prefix = (prefix << 8) | uint(bin);
                    sh_k = kk - cum;
                    break;
                }
                cum += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr = sh_prefix;
    const uint need = sh_k;  // number of threshold-equal entries to take
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    for (uint base = 0u; base < cc; base += 256u) {
        uint i = base + tid;
        bool in_range = (i < cc);
        uint key = in_range ? qsa_ordered_key(row[i]) : 0u;
        uint is_gt = (in_range && key > thr) ? 1u : 0u;
        uint is_eq = (in_range && key == thr) ? 1u : 0u;
        uint gt_local = simd_prefix_exclusive_sum(is_gt);
        uint eq_local = simd_prefix_exclusive_sum(is_eq);
        uint gt_sg_sum = simd_sum(is_gt);
        uint eq_sg_sum = simd_sum(is_eq);
        if (lane == 0u) {
            sh_sg_gt[sg] = gt_sg_sum;
            sh_sg_eq[sg] = eq_sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gt_base_cur = sh_gt_base;
        uint eq_base_cur = sh_eq_base;
        uint sg_gt_off = 0u, sg_eq_off = 0u;
        for (uint g = 0u; g < sg; ++g) {
            sg_gt_off += sh_sg_gt[g];
            sg_eq_off += sh_sg_eq[g];
        }
        if (is_gt != 0u) {
            out[gt_base_cur + sg_gt_off + gt_local] = int(i);
        } else if (is_eq != 0u) {
            uint s = eq_base_cur + sg_eq_off + eq_local;
            if (s < need) out[QSA_TOPK - need + s] = int(i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint tot_gt = 0u, tot_eq = 0u;
            for (uint g = 0u; g < 8u; ++g) {
                tot_gt += sh_sg_gt[g];
                tot_eq += sh_sg_eq[g];
            }
            sh_gt_base += tot_gt;
            sh_eq_base += tot_eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------
// Kernel 4: gated GQA attention (dense causal or sparse QSA), online softmax in FP32.
// Grid: M*16 TGs (tg = t*16 + hq), 256 threads = 8 simdgroups; each simdgroup owns every 8th key.
// ---------------------------------------------------------------------------------------------
kernel void qsa_sdpa_gated(
    device const float* Q           [[buffer(0)]],   // [M, 16, 256]
    device const float* q_proj_out  [[buffer(1)]],   // gate at [t, hq, 256..511]
    device const half* k_cache      [[buffer(2)]],   // [2, cache_stride, 256] FP16
    device const half* v_cache      [[buffer(3)]],
    device const int* selected      [[buffer(4)]],   // [M, 512]
    device float* gated_out         [[buffer(5)]],   // [M, 4096]
    constant QsaParams& p           [[buffer(6)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float red_m[8];
    threadgroup float red_l[8];
    threadgroup float red_o[8][256];

    const uint t = tg >> 4;
    const uint hq = tg & 15u;
    const uint hk = hq >> 3;
    const uint qpos = p.offset + t;
    const bool sparse = p.sparse != 0u;
    const uint cc = (qpos + 1u) / QSA_BLOCK;
    const uint tail_base = sparse ? cc * QSA_BLOCK : 0u;
    const uint nsel = sparse ? QSA_TOPK * QSA_BLOCK : 0u;
    const uint total = nsel + (qpos + 1u - tail_base);

    device const float4* qv = reinterpret_cast<device const float4*>(Q + (t * QSA_HQ + hq) * QSA_D + lane * 8u);
    const float4 q0 = qv[0];
    const float4 q1 = qv[1];
    device const half* kbase = k_cache + hk * p.cache_stride * QSA_D + lane * 8u;
    device const half* vbase = v_cache + hk * p.cache_stride * QSA_D + lane * 8u;
    device const int* sel = selected + t * QSA_TOPK;

    float m = -INFINITY;
    float l = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);

    for (uint i = sg; i < total; i += 8u) {
        uint k;
        if (i < nsel) {
            int b = sel[i >> 2];
            if (b < 0 || uint(b) >= cc) continue;
            k = uint(b) * QSA_BLOCK + (i & 3u);
        } else {
            k = tail_base + (i - nsel);
        }
        device const half4* kv = reinterpret_cast<device const half4*>(kbase + k * QSA_D);
        float s = dot(q0, float4(kv[0])) + dot(q1, float4(kv[1]));
        s = simd_sum(s) * 0.0625f;
        float m_new = max(m, s);
        float corr = precise::exp(m - m_new);
        float pr = precise::exp(s - m_new);
        l = l * corr + pr;
        device const half4* vv = reinterpret_cast<device const half4*>(vbase + k * QSA_D);
        o0 = o0 * corr + pr * float4(vv[0]);
        o1 = o1 * corr + pr * float4(vv[1]);
        m = m_new;
    }

    if (lane == 0u) {
        red_m[sg] = m;
        red_l[sg] = l;
    }
    red_o[sg][lane * 8u + 0u] = o0.x;
    red_o[sg][lane * 8u + 1u] = o0.y;
    red_o[sg][lane * 8u + 2u] = o0.z;
    red_o[sg][lane * 8u + 3u] = o0.w;
    red_o[sg][lane * 8u + 4u] = o1.x;
    red_o[sg][lane * 8u + 5u] = o1.y;
    red_o[sg][lane * 8u + 6u] = o1.z;
    red_o[sg][lane * 8u + 7u] = o1.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = red_m[0];
    for (uint i = 1; i < 8u; ++i) gm = max(gm, red_m[i]);
    float L = 0.0f;
    float O = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        float w = (red_m[i] == -INFINITY) ? 0.0f : precise::exp(red_m[i] - gm);
        L += w * red_l[i];
        O += w * red_o[i][tid];
    }
    float res = O / L;
    float g = q_proj_out[(t * QSA_HQ + hq) * 512u + QSA_D + tid];
    float sig = 1.0f / (1.0f + precise::exp(-g));
    gated_out[t * (QSA_HQ * QSA_D) + hq * QSA_D + tid] = res * sig;
}

// ---------------------------------------------------------------------------------------------
// Kernel 4b: shared-KV gated GQA attention for M <= 4 (decode / spec-verify). Dense causal or sparse QSA.
// Grid: M*4 TGs (tg = t*4 + hk*2 + hg), 256 threads = 8 simdgroups. Each TG owns 4 Q heads
// (hq = hk*8 + hg*4 + 0..3) that share one KV head; every simdgroup walks every 8th key and loads each
// half8 K/V vector ONCE for all 4 heads. Dot products / softmax / V accumulators are FP32.
// ---------------------------------------------------------------------------------------------
kernel void qsa_sdpa_gated_m4(
    device const float* Q           [[buffer(0)]],   // [M, 16, 256]
    device const float* q_proj_out  [[buffer(1)]],   // gate at [t, hq, 256..511]
    device const half* k_cache      [[buffer(2)]],   // [2, cache_stride, 256]
    device const half* v_cache      [[buffer(3)]],
    device const int* selected      [[buffer(4)]],   // [M, 512]
    device float* gated_out         [[buffer(5)]],   // [M, 4096]
    constant QsaParams& p           [[buffer(6)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float red_m[8][4];
    threadgroup float red_l[8][4];
    threadgroup float red_o[8][256];

    const uint t = tg >> 2;
    const uint hk = (tg >> 1) & 1u;
    const uint hq0 = hk * 8u + (tg & 1u) * 4u;
    const uint qpos = p.offset + t;
    const bool sparse = p.sparse != 0u;
    const uint cc = (qpos + 1u) / QSA_BLOCK;
    const uint tail_base = sparse ? cc * QSA_BLOCK : 0u;
    const uint nsel = sparse ? QSA_TOPK * QSA_BLOCK : 0u;
    const uint total = nsel + (qpos + 1u - tail_base);

    float4 q0[4], q1[4];
    for (uint h = 0; h < 4u; ++h) {
        device const float4* qv =
            reinterpret_cast<device const float4*>(Q + (t * QSA_HQ + hq0 + h) * QSA_D + lane * 8u);
        q0[h] = qv[0];
        q1[h] = qv[1];
    }
    device const half* kbase = k_cache + hk * p.cache_stride * QSA_D + lane * 8u;
    device const half* vbase = v_cache + hk * p.cache_stride * QSA_D + lane * 8u;
    device const int* sel = selected + t * QSA_TOPK;

    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 o0[4], o1[4];
    for (uint h = 0; h < 4u; ++h) {
        o0[h] = float4(0.0f);
        o1[h] = float4(0.0f);
    }

    for (uint i = sg; i < total; i += 8u) {
        uint k;
        if (i < nsel) {
            int b = sel[i >> 2];
            if (b < 0 || uint(b) >= cc) continue;
            k = uint(b) * QSA_BLOCK + (i & 3u);
        } else {
            k = tail_base + (i - nsel);
        }
        device const half4* kv = reinterpret_cast<device const half4*>(kbase + k * QSA_D);
        device const half4* vv = reinterpret_cast<device const half4*>(vbase + k * QSA_D);
        const float4 k0 = float4(kv[0]);
        const float4 k1 = float4(kv[1]);
        const float4 v0 = float4(vv[0]);
        const float4 v1 = float4(vv[1]);
        float s[4];
        for (uint h = 0; h < 4u; ++h) s[h] = dot(q0[h], k0) + dot(q1[h], k1);
        for (uint h = 0; h < 4u; ++h) s[h] = simd_sum(s[h]) * 0.0625f;
        for (uint h = 0; h < 4u; ++h) {
            float m_new = max(m[h], s[h]);
            float corr = precise::exp(m[h] - m_new);
            float pr = precise::exp(s[h] - m_new);
            l[h] = l[h] * corr + pr;
            o0[h] = o0[h] * corr + pr * v0;
            o1[h] = o1[h] * corr + pr * v1;
            m[h] = m_new;
        }
    }

    if (lane == 0u) {
        for (uint h = 0; h < 4u; ++h) {
            red_m[sg][h] = m[h];
            red_l[sg][h] = l[h];
        }
    }
    for (uint h = 0; h < 4u; ++h) {
        red_o[sg][lane * 8u + 0u] = o0[h].x;
        red_o[sg][lane * 8u + 1u] = o0[h].y;
        red_o[sg][lane * 8u + 2u] = o0[h].z;
        red_o[sg][lane * 8u + 3u] = o0[h].w;
        red_o[sg][lane * 8u + 4u] = o1[h].x;
        red_o[sg][lane * 8u + 5u] = o1[h].y;
        red_o[sg][lane * 8u + 6u] = o1[h].z;
        red_o[sg][lane * 8u + 7u] = o1[h].w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = red_m[0][h];
        for (uint i = 1; i < 8u; ++i) gm = max(gm, red_m[i][h]);
        float L = 0.0f;
        float O = 0.0f;
        for (uint i = 0; i < 8u; ++i) {
            float w = (red_m[i][h] == -INFINITY) ? 0.0f : precise::exp(red_m[i][h] - gm);
            L += w * red_l[i][h];
            O += w * red_o[i][tid];
        }
        const uint hq = hq0 + h;
        float res = O / L;
        float g = q_proj_out[(t * QSA_HQ + hq) * 512u + QSA_D + tid];
        float sig = 1.0f / (1.0f + precise::exp(-g));
        gated_out[t * (QSA_HQ * QSA_D) + hq * QSA_D + tid] = res * sig;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------
// Kernel 4c: shared-KV sparse QSA prefill (GQA-8). Grid: M*2 TGs (tg = t*2 + hk), 256 threads = 8 simdgroups.
// Simdgroup sg owns Q head hq = hk*8 + sg; every K/V row of the selected blocks / tail is staged ONCE in
// threadgroup memory (8 rows per stage) and consumed by all 8 heads. Per-head FP32 online softmax, so no
// cross-simdgroup reduction is needed. Math identical to qsa_sdpa_gated (same selected-block + tail order
// semantics; softmax is order-invariant up to FP32 rounding).
// ---------------------------------------------------------------------------------------------
kernel void qsa_sdpa_sparse_gqa8(
    device const float* Q           [[buffer(0)]],   // [M, 16, 256]
    device const float* q_proj_out  [[buffer(1)]],   // gate at [t, hq, 256..511]
    device const half* k_cache      [[buffer(2)]],   // [2, cache_stride, 256]
    device const half* v_cache      [[buffer(3)]],
    device const int* selected      [[buffer(4)]],   // [M, 512]
    device float* gated_out         [[buffer(5)]],   // [M, 4096]
    constant QsaParams& p           [[buffer(6)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup half sh_k[8][256];
    threadgroup half sh_v[8][256];

    const uint t = tg >> 1;
    const uint hk = tg & 1u;
    const uint hq = hk * 8u + sg;
    const uint d0 = lane * 8u;
    const uint qpos = p.offset + t;
    const uint cc = (qpos + 1u) / QSA_BLOCK;
    const uint tail_base = cc * QSA_BLOCK;
    const uint tail_len = (qpos + 1u) - tail_base;
    device const int* sel = selected + t * QSA_TOPK;

    device const float4* qv = reinterpret_cast<device const float4*>(Q + (t * QSA_HQ + hq) * QSA_D + d0);
    const float4 q0 = qv[0];
    const float4 q1 = qv[1];
    device const half* kbase = k_cache + hk * p.cache_stride * QSA_D + d0;
    device const half* vbase = v_cache + hk * p.cache_stride * QSA_D + d0;

    float m = -INFINITY;
    float l = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);

    for (uint bi = 0u; bi < QSA_TOPK; bi += 2u) {
        const int b0 = sel[bi];
        const int b1 = sel[bi + 1u];
        const bool v0 = (b0 >= 0 && uint(b0) < cc);
        const bool v1 = (b1 >= 0 && uint(b1) < cc);
        if (!v0 && !v1) continue;  // threadgroup-uniform
        if (sg < 4u) {
            if (v0) {
                const uint k = uint(b0) * QSA_BLOCK + sg;
                *reinterpret_cast<threadgroup half4*>(&sh_k[sg][d0]) = *reinterpret_cast<device const half4*>(kbase + k * QSA_D);
                *reinterpret_cast<threadgroup half4*>(&sh_k[sg][d0 + 4u]) = *reinterpret_cast<device const half4*>(kbase + k * QSA_D + 4u);
                *reinterpret_cast<threadgroup half4*>(&sh_v[sg][d0]) = *reinterpret_cast<device const half4*>(vbase + k * QSA_D);
                *reinterpret_cast<threadgroup half4*>(&sh_v[sg][d0 + 4u]) = *reinterpret_cast<device const half4*>(vbase + k * QSA_D + 4u);
            }
        } else {
            if (v1) {
                const uint k = uint(b1) * QSA_BLOCK + (sg - 4u);
                *reinterpret_cast<threadgroup half4*>(&sh_k[sg][d0]) = *reinterpret_cast<device const half4*>(kbase + k * QSA_D);
                *reinterpret_cast<threadgroup half4*>(&sh_k[sg][d0 + 4u]) = *reinterpret_cast<device const half4*>(kbase + k * QSA_D + 4u);
                *reinterpret_cast<threadgroup half4*>(&sh_v[sg][d0]) = *reinterpret_cast<device const half4*>(vbase + k * QSA_D);
                *reinterpret_cast<threadgroup half4*>(&sh_v[sg][d0 + 4u]) = *reinterpret_cast<device const half4*>(vbase + k * QSA_D + 4u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint jlo = v0 ? 0u : 4u;
        const uint jhi = v1 ? 8u : 4u;
        for (uint j = jlo; j < jhi; ++j) {
            const float4 k0 = float4(*reinterpret_cast<threadgroup const half4*>(&sh_k[j][d0]));
            const float4 k1 = float4(*reinterpret_cast<threadgroup const half4*>(&sh_k[j][d0 + 4u]));
            float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * 0.0625f;
            const float m_new = max(m, s);
            const float corr = precise::exp(m - m_new);
            const float pr = precise::exp(s - m_new);
            l = l * corr + pr;
            o0 = o0 * corr + pr * float4(*reinterpret_cast<threadgroup const half4*>(&sh_v[j][d0]));
            o1 = o1 * corr + pr * float4(*reinterpret_cast<threadgroup const half4*>(&sh_v[j][d0 + 4u]));
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tail_len > 0u) {
        if (sg < tail_len) {
            const uint k = tail_base + sg;
            *reinterpret_cast<threadgroup half4*>(&sh_k[sg][d0]) = *reinterpret_cast<device const half4*>(kbase + k * QSA_D);
            *reinterpret_cast<threadgroup half4*>(&sh_k[sg][d0 + 4u]) = *reinterpret_cast<device const half4*>(kbase + k * QSA_D + 4u);
            *reinterpret_cast<threadgroup half4*>(&sh_v[sg][d0]) = *reinterpret_cast<device const half4*>(vbase + k * QSA_D);
            *reinterpret_cast<threadgroup half4*>(&sh_v[sg][d0 + 4u]) = *reinterpret_cast<device const half4*>(vbase + k * QSA_D + 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < tail_len; ++j) {
            const float4 k0 = float4(*reinterpret_cast<threadgroup const half4*>(&sh_k[j][d0]));
            const float4 k1 = float4(*reinterpret_cast<threadgroup const half4*>(&sh_k[j][d0 + 4u]));
            float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * 0.0625f;
            const float m_new = max(m, s);
            const float corr = precise::exp(m - m_new);
            const float pr = precise::exp(s - m_new);
            l = l * corr + pr;
            o0 = o0 * corr + pr * float4(*reinterpret_cast<threadgroup const half4*>(&sh_v[j][d0]));
            o1 = o1 * corr + pr * float4(*reinterpret_cast<threadgroup const half4*>(&sh_v[j][d0 + 4u]));
            m = m_new;
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device const float4* gv = reinterpret_cast<device const float4*>(q_proj_out + (t * QSA_HQ + hq) * 512u + QSA_D + d0);
    const float4 g0 = gv[0];
    const float4 g1 = gv[1];
    const float4 sig0 = 1.0f / (1.0f + precise::exp(-g0));
    const float4 sig1 = 1.0f / (1.0f + precise::exp(-g1));
    device float4* outv = reinterpret_cast<device float4*>(gated_out + t * (QSA_HQ * QSA_D) + hq * QSA_D + d0);
    outv[0] = o0 * inv_l * sig0;
    outv[1] = o1 * inv_l * sig1;
}

// =============================================================================================
// Experiment N3: Q8/g64 symmetric KV cache variants (trunk QSA layers only; opt-in via --kv-q8 / QWEN4_KV_Q8=1).
//   k_cache / v_cache : int8 [2, cache_stride, 256]
//   k_scale / v_scale : half [2, cache_stride, 4]   (one positive symmetric scale per 64-element group)
//   dequant: float(q) * float(scale[d >> 6]).
// The FP16 kernels above (and qsa_sdpa_prefill in moe_prefill_seq.metal) are untouched.
// =============================================================================================

// qsa_prep_q8: identical to qsa_prep_qkv_rope for Q; K (post norm+RoPE) and V are quantized per 64-group.
// Grid: M*18 TGs, 256 threads. Group g = tid >> 6 spans two simdgroups (2g, 2g+1).
kernel void qsa_prep_q8(
    device const float* q_proj_out  [[buffer(0)]],   // [M, 16, 512] (Q | gate)
    device const float* k_raw       [[buffer(1)]],   // [M, 2, 256]
    device const float* v_raw       [[buffer(2)]],   // [M, 2, 256]
    device const uint* q_norm       [[buffer(3)]],   // bf16 [256]
    device const uint* k_norm       [[buffer(4)]],   // bf16 [256]
    device float* Q                 [[buffer(5)]],   // [M, 16, 256]
    device char* k_cache            [[buffer(6)]],   // [2, cache_stride, 256] int8
    device char* v_cache            [[buffer(7)]],   // [2, cache_stride, 256] int8
    device half* k_scale            [[buffer(8)]],   // [2, cache_stride, 4]
    device half* v_scale            [[buffer(9)]],   // [2, cache_stride, 4]
    constant QsaParams& p           [[buffer(10)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    threadgroup float buf[256];
    threadgroup float red[8];
    threadgroup float red_k[8];
    threadgroup float red_v[8];
    const uint t = tg / 18u;
    const uint h = tg % 18u;
    const bool isq = h < QSA_HQ;
    const float pos = float(p.offset + t);

    float x;
    float w;
    if (isq) {
        x = q_proj_out[(t * QSA_HQ + h) * 512u + tid];
        w = load_bf16_rem(q_norm, p.q_norm_rem, tid);
    } else {
        x = k_raw[(t * 2u + (h - QSA_HQ)) * QSA_D + tid];
        w = load_bf16_rem(k_norm, p.k_norm_rem, tid);
    }
    float ss = qsa_tg_sum(x * x, red, tid, 256u);
    float y = x * precise::rsqrt(ss * (1.0f / 256.0f) + QSA_EPS) * (1.0f + w);
    buf[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = qsa_rope_dim(buf, tid, pos, p);

    if (isq) {
        Q[(t * QSA_HQ + h) * QSA_D + tid] = o;
        return;
    }
    const uint hk = h - QSA_HQ;
    const uint tok = hk * p.cache_stride + p.offset + t;
    const float vx = v_raw[(t * 2u + hk) * QSA_D + tid];
    const float ak = simd_max(fabs(o));
    const float av = simd_max(fabs(vx));
    if ((tid & 31u) == 0u) {
        red_k[tid >> 5] = ak;
        red_v[tid >> 5] = av;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint g = tid >> 6;
    const float amax_k = max(red_k[2u * g], red_k[2u * g + 1u]);
    const float amax_v = max(red_v[2u * g], red_v[2u * g + 1u]);
    const float sk_raw = (amax_k > 0.0f) ? min(amax_k / 127.0f, 65504.0f) : 0.0f;
    const float sv_raw = (amax_v > 0.0f) ? min(amax_v / 127.0f, 65504.0f) : 0.0f;
    const half sk_half = half(sk_raw);
    const half sv_half = half(sv_raw);
    const float sk = float(sk_half);
    const float sv = float(sv_half);
    if ((tid & 63u) == 0u) {
        k_scale[tok * 4u + g] = sk_half;
        v_scale[tok * 4u + g] = sv_half;
    }
    k_cache[tok * QSA_D + tid] = (sk > 0.0f) ? char(clamp(rint(o / sk), -127.0f, 127.0f)) : char(0);
    v_cache[tok * QSA_D + tid] = (sv > 0.0f) ? char(clamp(rint(vx / sv), -127.0f, 127.0f)) : char(0);
}

// Dequantizes 4 consecutive int8 values (one scale).
inline float4 qsa_dq4(device const char* p, float sc) {
    return float4(*reinterpret_cast<device const char4*>(p)) * sc;
}

// Q8 variant of qsa_sdpa_gated (per-head kernel; lane owns dims lane*8..+7 => group lane>>3).
kernel void qsa_sdpa_q8(
    device const float* Q           [[buffer(0)]],   // [M, 16, 256]
    device const float* q_proj_out  [[buffer(1)]],   // gate at [t, hq, 256..511]
    device const char* k_cache      [[buffer(2)]],   // [2, cache_stride, 256] int8
    device const char* v_cache      [[buffer(3)]],
    device const int* selected      [[buffer(4)]],   // [M, 512]
    device float* gated_out         [[buffer(5)]],   // [M, 4096]
    device const half* k_scale      [[buffer(6)]],   // [2, cache_stride, 4]
    device const half* v_scale      [[buffer(7)]],
    constant QsaParams& p           [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float red_m[8];
    threadgroup float red_l[8];
    threadgroup float red_o[8][256];

    const uint t = tg >> 4;
    const uint hq = tg & 15u;
    const uint hk = hq >> 3;
    const uint qpos = p.offset + t;
    const bool sparse = p.sparse != 0u;
    const uint cc = (qpos + 1u) / QSA_BLOCK;
    const uint tail_base = sparse ? cc * QSA_BLOCK : 0u;
    const uint nsel = sparse ? QSA_TOPK * QSA_BLOCK : 0u;
    const uint total = nsel + (qpos + 1u - tail_base);

    device const float4* qv = reinterpret_cast<device const float4*>(Q + (t * QSA_HQ + hq) * QSA_D + lane * 8u);
    const float4 q0 = qv[0];
    const float4 q1 = qv[1];
    device const char* kbase = k_cache + hk * p.cache_stride * QSA_D + lane * 8u;
    device const char* vbase = v_cache + hk * p.cache_stride * QSA_D + lane * 8u;
    device const half* ksb = k_scale + hk * p.cache_stride * 4u + (lane >> 3);
    device const half* vsb = v_scale + hk * p.cache_stride * 4u + (lane >> 3);
    device const int* sel = selected + t * QSA_TOPK;

    float m = -INFINITY;
    float l = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);

    for (uint i = sg; i < total; i += 8u) {
        uint k;
        if (i < nsel) {
            int b = sel[i >> 2];
            if (b < 0 || uint(b) >= cc) continue;
            k = uint(b) * QSA_BLOCK + (i & 3u);
        } else {
            k = tail_base + (i - nsel);
        }
        const float ks = float(ksb[k * 4u]);
        const float vs = float(vsb[k * 4u]);
        float s = dot(q0, qsa_dq4(kbase + k * QSA_D, ks)) + dot(q1, qsa_dq4(kbase + k * QSA_D + 4u, ks));
        s = simd_sum(s) * 0.0625f;
        float m_new = max(m, s);
        float corr = precise::exp(m - m_new);
        float pr = precise::exp(s - m_new);
        l = l * corr + pr;
        o0 = o0 * corr + pr * qsa_dq4(vbase + k * QSA_D, vs);
        o1 = o1 * corr + pr * qsa_dq4(vbase + k * QSA_D + 4u, vs);
        m = m_new;
    }

    if (lane == 0u) {
        red_m[sg] = m;
        red_l[sg] = l;
    }
    red_o[sg][lane * 8u + 0u] = o0.x;
    red_o[sg][lane * 8u + 1u] = o0.y;
    red_o[sg][lane * 8u + 2u] = o0.z;
    red_o[sg][lane * 8u + 3u] = o0.w;
    red_o[sg][lane * 8u + 4u] = o1.x;
    red_o[sg][lane * 8u + 5u] = o1.y;
    red_o[sg][lane * 8u + 6u] = o1.z;
    red_o[sg][lane * 8u + 7u] = o1.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = red_m[0];
    for (uint i = 1; i < 8u; ++i) gm = max(gm, red_m[i]);
    float L = 0.0f;
    float O = 0.0f;
    for (uint i = 0; i < 8u; ++i) {
        float w = (red_m[i] == -INFINITY) ? 0.0f : precise::exp(red_m[i] - gm);
        L += w * red_l[i];
        O += w * red_o[i][tid];
    }
    float res = O / L;
    float g = q_proj_out[(t * QSA_HQ + hq) * 512u + QSA_D + tid];
    float sig = 1.0f / (1.0f + precise::exp(-g));
    gated_out[t * (QSA_HQ * QSA_D) + hq * QSA_D + tid] = res * sig;
}

// Q8 variant of qsa_sdpa_gated_m4 (4 Q heads share each dequantized K/V vector).
kernel void qsa_sdpa_m4_q8(
    device const float* Q           [[buffer(0)]],   // [M, 16, 256]
    device const float* q_proj_out  [[buffer(1)]],   // gate at [t, hq, 256..511]
    device const char* k_cache      [[buffer(2)]],   // [2, cache_stride, 256] int8
    device const char* v_cache      [[buffer(3)]],
    device const int* selected      [[buffer(4)]],   // [M, 512]
    device float* gated_out         [[buffer(5)]],   // [M, 4096]
    device const half* k_scale      [[buffer(6)]],   // [2, cache_stride, 4]
    device const half* v_scale      [[buffer(7)]],
    constant QsaParams& p           [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float red_m[8][4];
    threadgroup float red_l[8][4];
    threadgroup float red_o[8][256];

    const uint t = tg >> 2;
    const uint hk = (tg >> 1) & 1u;
    const uint hq0 = hk * 8u + (tg & 1u) * 4u;
    const uint qpos = p.offset + t;
    const bool sparse = p.sparse != 0u;
    const uint cc = (qpos + 1u) / QSA_BLOCK;
    const uint tail_base = sparse ? cc * QSA_BLOCK : 0u;
    const uint nsel = sparse ? QSA_TOPK * QSA_BLOCK : 0u;
    const uint total = nsel + (qpos + 1u - tail_base);

    float4 q0[4], q1[4];
    for (uint h = 0; h < 4u; ++h) {
        device const float4* qv =
            reinterpret_cast<device const float4*>(Q + (t * QSA_HQ + hq0 + h) * QSA_D + lane * 8u);
        q0[h] = qv[0];
        q1[h] = qv[1];
    }
    device const char* kbase = k_cache + hk * p.cache_stride * QSA_D + lane * 8u;
    device const char* vbase = v_cache + hk * p.cache_stride * QSA_D + lane * 8u;
    device const half* ksb = k_scale + hk * p.cache_stride * 4u + (lane >> 3);
    device const half* vsb = v_scale + hk * p.cache_stride * 4u + (lane >> 3);
    device const int* sel = selected + t * QSA_TOPK;

    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 o0[4], o1[4];
    for (uint h = 0; h < 4u; ++h) {
        o0[h] = float4(0.0f);
        o1[h] = float4(0.0f);
    }

    for (uint i = sg; i < total; i += 8u) {
        uint k;
        if (i < nsel) {
            int b = sel[i >> 2];
            if (b < 0 || uint(b) >= cc) continue;
            k = uint(b) * QSA_BLOCK + (i & 3u);
        } else {
            k = tail_base + (i - nsel);
        }
        const float ks = float(ksb[k * 4u]);
        const float vs = float(vsb[k * 4u]);
        const float4 k0 = qsa_dq4(kbase + k * QSA_D, ks);
        const float4 k1 = qsa_dq4(kbase + k * QSA_D + 4u, ks);
        const float4 v0 = qsa_dq4(vbase + k * QSA_D, vs);
        const float4 v1 = qsa_dq4(vbase + k * QSA_D + 4u, vs);
        float s[4];
        for (uint h = 0; h < 4u; ++h) s[h] = dot(q0[h], k0) + dot(q1[h], k1);
        for (uint h = 0; h < 4u; ++h) s[h] = simd_sum(s[h]) * 0.0625f;
        for (uint h = 0; h < 4u; ++h) {
            float m_new = max(m[h], s[h]);
            float corr = precise::exp(m[h] - m_new);
            float pr = precise::exp(s[h] - m_new);
            l[h] = l[h] * corr + pr;
            o0[h] = o0[h] * corr + pr * v0;
            o1[h] = o1[h] * corr + pr * v1;
            m[h] = m_new;
        }
    }

    if (lane == 0u) {
        for (uint h = 0; h < 4u; ++h) {
            red_m[sg][h] = m[h];
            red_l[sg][h] = l[h];
        }
    }
    for (uint h = 0; h < 4u; ++h) {
        red_o[sg][lane * 8u + 0u] = o0[h].x;
        red_o[sg][lane * 8u + 1u] = o0[h].y;
        red_o[sg][lane * 8u + 2u] = o0[h].z;
        red_o[sg][lane * 8u + 3u] = o0[h].w;
        red_o[sg][lane * 8u + 4u] = o1[h].x;
        red_o[sg][lane * 8u + 5u] = o1[h].y;
        red_o[sg][lane * 8u + 6u] = o1[h].z;
        red_o[sg][lane * 8u + 7u] = o1[h].w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = red_m[0][h];
        for (uint i = 1; i < 8u; ++i) gm = max(gm, red_m[i][h]);
        float L = 0.0f;
        float O = 0.0f;
        for (uint i = 0; i < 8u; ++i) {
            float w = (red_m[i][h] == -INFINITY) ? 0.0f : precise::exp(red_m[i][h] - gm);
            L += w * red_l[i][h];
            O += w * red_o[i][tid];
        }
        const uint hq = hq0 + h;
        float res = O / L;
        float g = q_proj_out[(t * QSA_HQ + hq) * 512u + QSA_D + tid];
        float sig = 1.0f / (1.0f + precise::exp(-g));
        gated_out[t * (QSA_HQ * QSA_D) + hq * QSA_D + tid] = res * sig;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stages one int8 K/V row (+ its 4 group scales) into threadgroup memory. Lane owns dims d0..d0+7 (group lane>>3).
inline void qsa_q8_stage(threadgroup char* sh_k, threadgroup char* sh_v, threadgroup half* sh_ks,
                         threadgroup half* sh_vs, uint row, uint k, uint lane,
                         device const char* kbase, device const char* vbase,
                         device const half* ksb, device const half* vsb)
{
    const uint d0 = lane * 8u;
    *reinterpret_cast<threadgroup char4*>(&sh_k[row * 256u + d0]) = *reinterpret_cast<device const char4*>(kbase + k * QSA_D);
    *reinterpret_cast<threadgroup char4*>(&sh_k[row * 256u + d0 + 4u]) = *reinterpret_cast<device const char4*>(kbase + k * QSA_D + 4u);
    *reinterpret_cast<threadgroup char4*>(&sh_v[row * 256u + d0]) = *reinterpret_cast<device const char4*>(vbase + k * QSA_D);
    *reinterpret_cast<threadgroup char4*>(&sh_v[row * 256u + d0 + 4u]) = *reinterpret_cast<device const char4*>(vbase + k * QSA_D + 4u);
    if ((lane & 7u) == 0u) {
        sh_ks[row * 4u + (lane >> 3)] = ksb[k * 4u + (lane >> 3)];
        sh_vs[row * 4u + (lane >> 3)] = vsb[k * 4u + (lane >> 3)];
    }
}

// Consumes staged row j: online-softmax update of (m, l, o0, o1) for this lane's 8 dims (dequant int8 * half scale).
inline void qsa_q8_consume(threadgroup const char* sh_k, threadgroup const char* sh_v, threadgroup const half* sh_ks,
                           threadgroup const half* sh_vs, uint j, uint lane, float4 q0, float4 q1,
                           thread float& m, thread float& l, thread float4& o0, thread float4& o1)
{
    const uint d0 = lane * 8u;
    const float ks = float(sh_ks[j * 4u + (lane >> 3)]);
    const float vs = float(sh_vs[j * 4u + (lane >> 3)]);
    const float4 k0 = float4(*reinterpret_cast<threadgroup const char4*>(&sh_k[j * 256u + d0])) * ks;
    const float4 k1 = float4(*reinterpret_cast<threadgroup const char4*>(&sh_k[j * 256u + d0 + 4u])) * ks;
    const float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * 0.0625f;
    const float m_new = max(m, s);
    const float corr = precise::exp(m - m_new);
    const float pr = precise::exp(s - m_new);
    l = l * corr + pr;
    o0 = o0 * corr + pr * (float4(*reinterpret_cast<threadgroup const char4*>(&sh_v[j * 256u + d0])) * vs);
    o1 = o1 * corr + pr * (float4(*reinterpret_cast<threadgroup const char4*>(&sh_v[j * 256u + d0 + 4u])) * vs);
    m = m_new;
}

// Q8 variant of qsa_sdpa_sparse_gqa8: K/V rows (+ their 4 scales) are staged ONCE as int8 in threadgroup memory and
// dequantized at use (float(q) * float(scale[d >> 6])).
kernel void qsa_sdpa_sparse_gqa8_q8(
    device const float* Q           [[buffer(0)]],   // [M, 16, 256]
    device const float* q_proj_out  [[buffer(1)]],   // gate at [t, hq, 256..511]
    device const char* k_cache      [[buffer(2)]],   // [2, cache_stride, 256] int8
    device const char* v_cache      [[buffer(3)]],
    device const int* selected      [[buffer(4)]],   // [M, 512]
    device float* gated_out         [[buffer(5)]],   // [M, 4096]
    device const half* k_scale      [[buffer(6)]],   // [2, cache_stride, 4]
    device const half* v_scale      [[buffer(7)]],
    constant QsaParams& p           [[buffer(8)]],
    uint tg                         [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup char sh_k[8 * 256];
    threadgroup char sh_v[8 * 256];
    threadgroup half sh_ks[8 * 4];
    threadgroup half sh_vs[8 * 4];

    const uint t = tg >> 1;
    const uint hk = tg & 1u;
    const uint hq = hk * 8u + sg;
    const uint d0 = lane * 8u;
    const uint qpos = p.offset + t;
    const uint cc = (qpos + 1u) / QSA_BLOCK;
    const uint tail_base = cc * QSA_BLOCK;
    const uint tail_len = (qpos + 1u) - tail_base;
    device const int* sel = selected + t * QSA_TOPK;

    device const float4* qv = reinterpret_cast<device const float4*>(Q + (t * QSA_HQ + hq) * QSA_D + d0);
    const float4 q0 = qv[0];
    const float4 q1 = qv[1];
    device const char* kbase = k_cache + hk * p.cache_stride * QSA_D + d0;
    device const char* vbase = v_cache + hk * p.cache_stride * QSA_D + d0;
    device const half* ksb = k_scale + hk * p.cache_stride * 4u;
    device const half* vsb = v_scale + hk * p.cache_stride * 4u;

    float m = -INFINITY;
    float l = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);

    for (uint bi = 0u; bi < QSA_TOPK; bi += 2u) {
        const int b0 = sel[bi];
        const int b1 = sel[bi + 1u];
        const bool v0 = (b0 >= 0 && uint(b0) < cc);
        const bool v1 = (b1 >= 0 && uint(b1) < cc);
        if (!v0 && !v1) continue;  // threadgroup-uniform
        if (sg < 4u) {
            if (v0) qsa_q8_stage(sh_k, sh_v, sh_ks, sh_vs, sg, uint(b0) * QSA_BLOCK + sg, lane, kbase, vbase, ksb, vsb);
        } else {
            if (v1) qsa_q8_stage(sh_k, sh_v, sh_ks, sh_vs, sg, uint(b1) * QSA_BLOCK + (sg - 4u), lane, kbase, vbase, ksb, vsb);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint jlo = v0 ? 0u : 4u;
        const uint jhi = v1 ? 8u : 4u;
        for (uint j = jlo; j < jhi; ++j) qsa_q8_consume(sh_k, sh_v, sh_ks, sh_vs, j, lane, q0, q1, m, l, o0, o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tail_len > 0u) {
        if (sg < tail_len) qsa_q8_stage(sh_k, sh_v, sh_ks, sh_vs, sg, tail_base + sg, lane, kbase, vbase, ksb, vsb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < tail_len; ++j) qsa_q8_consume(sh_k, sh_v, sh_ks, sh_vs, j, lane, q0, q1, m, l, o0, o1);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device const float4* gv = reinterpret_cast<device const float4*>(q_proj_out + (t * QSA_HQ + hq) * 512u + QSA_D + d0);
    const float4 g0 = gv[0];
    const float4 g1 = gv[1];
    const float4 sig0 = 1.0f / (1.0f + precise::exp(-g0));
    const float4 sig1 = 1.0f / (1.0f + precise::exp(-g1));
    device float4* outv = reinterpret_cast<device float4*>(gated_out + t * (QSA_HQ * QSA_D) + hq * QSA_D + d0);
    outv[0] = o0 * inv_l * sig0;
    outv[1] = o1 * inv_l * sig1;
}

// Q8 variant of qsa_sdpa_prefill (dense causal FlashAttention-2 tile kernel, half MMA -> FP32 acc).
// Grid (16, ceil(M/16), 1), tg (128,1,1). K/V tiles are dequantized to half while staging into threadgroup memory
// (group = dim >> 6, so each staged float4/half4 lies in exactly one group).
kernel void qsa_sdpa_prefill_q8(
    device const float* Q           [[buffer(0)]],   // [M, 16, 256]
    device const float* q_proj_out  [[buffer(1)]],   // gate at [t, hq, 256..511]
    device const char* k_cache      [[buffer(2)]],   // [2, cache_stride, 256] int8
    device const char* v_cache      [[buffer(3)]],
    device float* gated_out         [[buffer(4)]],   // [M, 4096]
    device const half* k_scale      [[buffer(5)]],   // [2, cache_stride, 4]
    device const half* v_scale      [[buffer(6)]],
    constant QsaParams& p           [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup half Qs[16][264];
    threadgroup half KV[32][132];
    threadgroup float S_sh[16][33];
    threadgroup half P_sh[16][36];

    const uint hq = tg.x;
    const uint hk = hq >> 3;
    const uint q_base = tg.y * 16u;
    const uint kv_total = p.offset + p.M;
    const uint max_k = min(p.offset + q_base + 16u, kv_total);
    const uint sg_r = sg >> 1;
    const uint sg_c = sg & 1u;

    device const char* kbase = k_cache + hk * p.cache_stride * 256u;
    device const char* vbase = v_cache + hk * p.cache_stride * 256u;
    device const half* ksb = k_scale + hk * p.cache_stride * 4u;
    device const half* vsb = v_scale + hk * p.cache_stride * 4u;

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
        simdgroup_float8x8 s_acc[2];
        s_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        s_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dh = 0; dh < 256u; dh += 128u) {
            for (uint i = 0; i < 8u; ++i) {
                const uint idx4 = tid + i * 128u;
                const uint r = idx4 >> 5;
                const uint d4 = idx4 & 31u;
                const uint k = k0 + r;
                half4 kv = half4(0.0h);
                if (k < kv_total) {
                    const uint d = dh + d4 * 4u;
                    const float sc = float(ksb[k * 4u + (d >> 6)]);
                    kv = half4(clamp(qsa_dq4(kbase + k * 256u + d, sc), -65504.0f, 65504.0f));
                }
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

        threadgroup float* dO_f = reinterpret_cast<threadgroup float*>(&KV[0][0]);
        for (uint dh = 0; dh < 256u; dh += 128u) {
            for (uint i = 0; i < 8u; ++i) {
                const uint idx4 = tid + i * 128u;
                const uint r = idx4 >> 5;
                const uint d4 = idx4 & 31u;
                const uint k = k0 + r;
                half4 vv = half4(0.0h);
                if (k < kv_total) {
                    const uint d = dh + d4 * 4u;
                    const float sc = float(vsb[k * 4u + (d >> 6)]);
                    vv = half4(clamp(qsa_dq4(vbase + k * 256u + d, sc), -65504.0f, 65504.0f));
                }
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
