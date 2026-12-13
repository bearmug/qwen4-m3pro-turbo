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
