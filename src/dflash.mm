// dflash.mm - DFlash2 parallel block-drafting engine.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "dflash.h"
#include "json_mini.h"
#include "metal_ctx.h"
#include "safetensors.h"
#include "../shaders/qmm_common.h"

namespace qwen4 {

namespace {

constexpr uint32_t kHid = 2048u;
constexpr uint32_t kInter = 6144u;
constexpr uint32_t kQHeads = 16u;
constexpr uint32_t kKvHeads = 2u;
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kWindow = 2048u;
constexpr uint32_t kBlock = 8u;
constexpr uint32_t kCtxChunk = 512u;
constexpr uint32_t kMaxSplits = 8u;

struct DfCaptureParams { uint32_t M, slot, stride, _pad; };
struct DfRmsParams { uint32_t M, D, w_rem; float eps; };
struct DfConvParams { uint32_t M, hidden, dyn_stride, conv_groups, base_rem, finish, _p0, _p1; };
struct DfKvPrepParams {
    uint32_t M, start_pos, window, kv_heads, head_dim, k_norm_rem, _p0, _p1;
    float inv_freq[64];
};
struct DfQkvPrepParams {
    uint32_t M, ctx_len, q_heads, kv_heads, head_dim, qkv_stride, q_norm_rem, k_norm_rem;
    float inv_freq[64];
};
struct DfSdpaParams {
    uint32_t M, ctx_len, window, q_heads, kv_heads, head_dim, splits;
    float scale;
};
struct DfSwigluParams { uint32_t M, inter, _p0, _p1; };
struct DfArgmaxBatchParams { uint32_t M, N, parts, remap_cut, spec_base, _p0, _p1, _p2; };
struct ArgmaxBatchParams { uint32_t M, N, parts, pad; };
struct EmbedBatchParams {
    uint32_t M, K, bits, gs_shift, w_rem, s_rem, b_rem, w_stride_u32, s_stride_u16, tile_hc, p0, p1;
};
struct SampleTop32BatchParams {
    float inv_temp, top_p, min_p;
    uint32_t top_k, vocab, M, p0, p1;
    float u[8];
};
struct DfSelectorParams {
    uint32_t draft_k, anchor_tok, vocab, top_k;
    float inv_temp, top_p, min_p;
    uint32_t stochastic;
    float u[8];
};
static_assert(sizeof(DfSelectorParams) == 64, "DfSelectorParams");

inline uint64_t A(const GpuBuffer& b, size_t off_bytes = 0) { return b.gpu_address() + off_bytes; }

inline float bf16_f32(uint16_t v) {
    uint32_t u = uint32_t(v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

struct Q4Proj {
    uint32_t K = 0, N = 0, w_stride = 0, s_stride = 0;
    GpuBuffer w, s, b;
};

struct Q4ProjView {
    uint32_t bits = 4, gs_shift = 6, K = 0, N = 0, w_stride = 0, s_stride = 0;
    uint64_t w_addr = 0, s_addr = 0, b_addr = 0;
    uint32_t w_rem = 0, s_rem = 0, b_rem = 0;
};

Q4ProjView full_view(const Q4Proj& p) {
    return Q4ProjView{4u, 6u, p.K, p.N, p.w_stride, p.s_stride, A(p.w), A(p.s), A(p.b), 0u, 0u, 0u};
}

Q4ProjView slice_rows(const Q4Proj& p, uint32_t row_off, uint32_t row_cnt) {
    return Q4ProjView{
        4u, 6u, p.K, row_cnt, p.w_stride, p.s_stride,
        A(p.w, static_cast<size_t>(row_off) * p.w_stride * 4u),
        A(p.s, static_cast<size_t>(row_off) * p.s_stride * 2u),
        A(p.b, static_cast<size_t>(row_off) * p.s_stride * 2u),
        0u, 0u, 0u
    };
}

Q4ProjView view_from_draft_lm(const DraftLmView& v) {
    return Q4ProjView{
        v.bits, v.gs_shift, kHid, v.N, v.w_stride, v.s_stride,
        v.w.gpu_address, v.s.gpu_address, v.b.gpu_address,
        v.w.byte_rem, v.s.byte_rem, v.b.byte_rem
    };
}

struct DfLayer {
    GpuBuffer norm1, norm2, q_norm, k_norm, attn_conv_base, mlp_conv_base;
    Q4Proj attn_conv_proj, qkv, o_proj, mlp_conv_proj, gate_up, down;
    GpuBuffer k_ring, v_ring;  // [2, 2048, 128] FP16
};

}  // namespace

struct DFlashDraft::Impl {
    MetalCtx* ctx = nullptr;
    MtpSharedWeights sh;
    bool is_loaded = false;
    bool ok = true;
    std::string enc_err;

    uint32_t num_layers = 5;
    uint32_t hidden = kHid;
    uint32_t inter = kInter;
    uint32_t q_heads = kQHeads;
    uint32_t kv_heads = kKvHeads;
    uint32_t head_dim = kHeadDim;
    uint32_t window = kWindow;
    uint32_t mask_tok = 248077u;
    float eps = 1e-6f;
    float inv_freq[64]{};
    std::vector<uint32_t> target_layer_ids;
    std::vector<uint32_t> capture_trunk_layers;

    uint32_t ctx_pos = 0;
    bool prof_on = false;
    uint32_t prof_calls = 0;
    double prof_ctx_proj = 0.0, prof_ctx_kv = 0.0;
    double prof_emb = 0.0, prof_norm_conv = 0.0, prof_qkv_sdpa = 0.0, prof_qmm_layers = 0.0;
    double prof_lm = 0.0, prof_sel = 0.0;

    // Weights
    Q4Proj fc, sel_proj;
    GpuBuffer hidden_norm, final_norm;
    GpuBuffer sel_pred_q, sel_pred_s, sel_succ_q, sel_succ_s;
    bool has_selector = false;
    std::vector<DfLayer> layers;

    // Context + Decode scratch
    GpuBuffer ctx_proj, ctx_hid, ctx_kv;  // [kCtxChunk, 2048/2048/512]
    GpuBuffer draft_in_ids;               // [8] int32
    GpuBuffer cur_h, nxt_h, nrm_h, tmp_h, dyn_buf, conv_buf, qkv_buf, q_buf, qk_buf, qv_buf;
    GpuBuffer sdpa_part_o, sdpa_part_ms, mlp_gu, mlp_act, final_h, sel_h;
    GpuBuffer logits, part_val, part_idx, top32_partial, top32_out, top32_saved;

    // PSOs
    id<MTLComputePipelineState> pso_cap = nil, pso_rms = nil, pso_conv = nil, pso_kv_prep = nil;
    id<MTLComputePipelineState> pso_qkv_prep = nil, pso_sdpa = nil, pso_sdpa_red = nil, pso_swiglu = nil;
    id<MTLComputePipelineState> pso_embed = nil, pso_sel_path = nil;
    id<MTLComputePipelineState> pso_g1_q4 = nil, pso_g1_q4_any = nil, pso_g4_q4 = nil, pso_g1_q6 = nil, pso_g4_q6 = nil;
    id<MTLComputePipelineState> pso_g1_q3 = nil, pso_g1_gen = nil, pso_g4_gen = nil;
    id<MTLComputePipelineState> pso_m8_q4 = nil, pso_m8_q6 = nil, pso_m8_q3 = nil;
    id<MTLComputePipelineState> pso_m8_sk4_q4 = nil, pso_m8_sk4_q6 = nil, pso_m8_sk4_q3 = nil;
    uint32_t sk4_max_n = 262144u;
    uint32_t mma_min_m = 5u;
    id<MTLComputePipelineState> pso_gemm_tiled = nil, pso_pf_q4 = nil;
    id<MTLComputePipelineState> pso_amb1 = nil, pso_amb_sf = nil;
    id<MTLComputePipelineState> pso_top1 = nil, pso_top2 = nil, pso_top2_sf = nil, pso_sample_batch = nil;

    void fail(const std::string& m) {
        if (ok) enc_err = m;
        ok = false;
    }
    void barrier(Metal4Batch& b) {
        if (ok) b.barrier();
    }
    void prof_tick(Metal4Batch& b, double& accum) {
        if (!prof_on || !ok) return;
        double gms = 0.0;
        std::string ge;
        if (!b.end_and_wait(&gms, &ge)) { fail("dflash prof GPU: " + ge); return; }
        accum += gms;
        if (!b.begin(&ge)) fail("dflash prof begin: " + ge);
    }
    void disp(Metal4Batch& b, const char* what, id<MTLComputePipelineState> pso, std::initializer_list<uint64_t> bufs,
              const void* u, size_t ubytes, MTLSize grid, MTLSize tg) {
        if (!ok) return;
        const std::vector<uint64_t> vec(bufs);
        const bool good = u ? b.dispatch_with_uniform(pso, vec.data(), vec.size(), u, ubytes, grid, tg)
                            : b.dispatch(pso, vec.data(), vec.size(), grid, tg);
        if (!good) fail(std::string("dflash ") + what + " dispatch failed");
    }

    void qmm(Metal4Batch& b, uint32_t M, const Q4ProjView& w, uint64_t x, uint64_t y) {
        if (!ok) return;
        QmmParams q{};
        q.M = M; q.K = w.K; q.N = w.N; q.bits = w.bits; q.gs_shift = w.gs_shift;
        q.w_rem = w.w_rem; q.s_rem = w.s_rem; q.b_rem = w.b_rem;
        q.w_stride_u32 = w.w_stride; q.s_stride_u16 = w.s_stride;
        if (M >= 16u && w.bits == 4u && (w.K & 63u) == 0u) {
            disp(b, "qmm_pf_q4", pso_pf_q4, {x, w.w_addr, w.s_addr, w.b_addr, y}, &q, sizeof(q),
                 MTLSizeMake((M + 31u) / 32u, (w.N + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        } else if (M >= 9u) {
            disp(b, "qmm_tiled", pso_gemm_tiled, {x, w.w_addr, w.s_addr, w.b_addr, y}, &q, sizeof(q),
                 MTLSizeMake((w.N + 31u) / 32u, (M + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
        } else if (M >= mma_min_m && M <= 8u && (w.K & 63u) == 0u && w.gs_shift >= 5u) {
            if (sk4_max_n > 0u && w.K >= 2048u && w.N <= sk4_max_n) {
                id<MTLComputePipelineState> sk4 = (w.bits == 4u) ? pso_m8_sk4_q4 : (w.bits == 6u ? pso_m8_sk4_q6 : (w.bits == 3u ? pso_m8_sk4_q3 : nil));
                if (sk4) {
                    disp(b, "qmm_m8_sk4", sk4, {x, w.w_addr, w.s_addr, w.b_addr, y}, &q, sizeof(q),
                         MTLSizeMake((w.N + 15u) / 16u, 1, 1), MTLSizeMake(128, 1, 1));
                    return;
                }
            }
            id<MTLComputePipelineState> pso = (w.bits == 4u) ? pso_m8_q4 : (w.bits == 6u ? pso_m8_q6 : (w.bits == 3u ? pso_m8_q3 : nil));
            if (pso) {
                disp(b, "qmm_m8", pso, {x, w.w_addr, w.s_addr, w.b_addr, y}, &q, sizeof(q),
                     MTLSizeMake((w.N + 63u) / 64u, 1, 1), MTLSizeMake(128, 1, 1));
                return;
            }
            disp(b, "qmm_tiled_fallback", pso_gemm_tiled, {x, w.w_addr, w.s_addr, w.b_addr, y}, &q, sizeof(q),
                 MTLSizeMake((w.N + 31u) / 32u, (M + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
        } else if (M == 1u) {
            id<MTLComputePipelineState> pso = pso_g1_gen;
            uint32_t tg_rows = 4u;
            const bool k64 = (w.gs_shift == 6u) && ((w.K & 63u) == 0u);
            const bool fast2k_base =
                k64 && (w.K == 2048u) && (w.w_rem == 0u) && (w.s_rem == 0u) && (w.b_rem == 0u) &&
                (w.s_stride == 32u);
            if (w.bits == 4u && fast2k_base && (w.w_stride == 256u)) {
                pso = pso_g1_q4; tg_rows = 8u;
            } else if (w.bits == 4u && k64) {
                pso = pso_g1_q4_any; tg_rows = 4u;
            } else if (w.bits == 6u && k64) {
                pso = pso_g1_q6; tg_rows = 8u;
            } else if (w.bits == 3u && fast2k_base && (w.w_stride == 192u)) {
                pso = pso_g1_q3; tg_rows = 8u;
            }
            disp(b, "qmm_m1", pso, {x, w.w_addr, w.s_addr, w.b_addr, y}, &q, sizeof(q),
                 MTLSizeMake((w.N + tg_rows - 1u) / tg_rows, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            id<MTLComputePipelineState> pso = pso_g4_gen;
            uint32_t tg_rows = 4u;
            if (w.gs_shift == 6u && (w.K & 63u) == 0u) {
                if (w.bits == 4u) { pso = pso_g4_q4; tg_rows = 8u; }
                else if (w.bits == 6u) { pso = pso_g4_q6; tg_rows = 8u; }
            }
            disp(b, "qmm_m4", pso, {x, w.w_addr, w.s_addr, w.b_addr, y}, &q, sizeof(q),
                 MTLSizeMake((w.N + tg_rows - 1u) / tg_rows, 1, 1), MTLSizeMake(128, 1, 1));
        }
    }

    bool load_bf16(const SafetensorsModel& m, const std::string& name, size_t expected_elems, GpuBuffer* out, std::string* err) {
        const TensorInfo* ti = m.find(name);
        if (!ti) { *err = "dflash: missing tensor " + name; return false; }
        if (ti->dtype != "BF16") { *err = "dflash: expected BF16 for " + name + ", got " + ti->dtype; return false; }
        size_t ne = 1;
        for (int64_t d : ti->shape) ne *= static_cast<size_t>(d);
        if (ne != expected_elems || ti->nbytes != expected_elems * 2u) {
            *err = "dflash: unexpected shape/bytes for " + name;
            return false;
        }
        *out = ctx->alloc_buffer(ti->nbytes);
        if (!out->ok()) { *err = "dflash: alloc failed for " + name; return false; }
        std::memcpy(out->data(), ti->ptr, ti->nbytes);
        return true;
    }

    bool quantize_concat(const SafetensorsModel& m, const std::vector<std::string>& names,
                         const std::vector<uint32_t>& ns, uint32_t K, Q4Proj* out, std::string* err) {
        if ((K & 63u) != 0u) { *err = "dflash: K must be multiple of 64"; return false; }
        uint32_t sum_n = 0;
        std::vector<const uint16_t*> ptrs;
        ptrs.reserve(names.size());
        for (size_t i = 0; i < names.size(); ++i) {
            const TensorInfo* ti = m.find(names[i]);
            if (!ti) { *err = "dflash: missing tensor " + names[i]; return false; }
            if (ti->dtype != "BF16" || ti->shape.size() != 2 ||
                ti->shape[0] != static_cast<int64_t>(ns[i]) || ti->shape[1] != static_cast<int64_t>(K)) {
                *err = "dflash: bad tensor shape/dtype for " + names[i];
                return false;
            }
            ptrs.push_back(reinterpret_cast<const uint16_t*>(ti->ptr));
            sum_n += ns[i];
        }
        out->K = K;
        out->N = sum_n;
        out->w_stride = K / 8u;
        out->s_stride = K / 64u;
        out->w = ctx->alloc_buffer(static_cast<size_t>(sum_n) * out->w_stride * 4u);
        out->s = ctx->alloc_buffer(static_cast<size_t>(sum_n) * out->s_stride * 2u);
        out->b = ctx->alloc_buffer(static_cast<size_t>(sum_n) * out->s_stride * 2u);
        if (!out->w.ok() || !out->s.ok() || !out->b.ok()) {
            *err = "dflash: Q4 buffer alloc failed for " + names[0];
            return false;
        }
        uint32_t* dst_w = static_cast<uint32_t*>(out->w.data());
        uint16_t* dst_s = static_cast<uint16_t*>(out->s.data());
        uint16_t* dst_b = static_cast<uint16_t*>(out->b.data());
        const uint32_t gpr = out->s_stride;
        const uint32_t wpr = out->w_stride;

        for (size_t seg = 0, row_base = 0; seg < names.size(); row_base += ns[seg], ++seg) {
            const uint16_t* src = ptrs[seg];
            const uint32_t rows = ns[seg];
            const unsigned nthr = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
            std::vector<std::thread> thrs;
            thrs.reserve(nthr);
            for (unsigned ti = 0; ti < nthr; ++ti) {
                const uint32_t r0 = (rows * ti) / nthr;
                const uint32_t r1 = (rows * (ti + 1u)) / nthr;
                if (r0 == r1) continue;
                thrs.emplace_back([&, r0, r1, row_base, src]() {
                    float vals[64];
                    for (uint32_t r = r0; r < r1; ++r) {
                        const uint16_t* rsrc = src + static_cast<size_t>(r) * K;
                        uint32_t* rw = dst_w + static_cast<size_t>(row_base + r) * wpr;
                        uint16_t* rs = dst_s + static_cast<size_t>(row_base + r) * gpr;
                        uint16_t* rb = dst_b + static_cast<size_t>(row_base + r) * gpr;
                        for (uint32_t g = 0; g < gpr; ++g) {
                            const uint16_t* gp = rsrc + static_cast<size_t>(g) * 64u;
                            float vmin = bf16_f32(gp[0]);
                            float vmax = vmin;
                            vals[0] = vmin;
                            for (uint32_t k = 1; k < 64u; ++k) {
                                const float v = bf16_f32(gp[k]);
                                vals[k] = v;
                                if (v < vmin) vmin = v;
                                if (v > vmax) vmax = v;
                            }
                            const float span = vmax - vmin;
                            uint16_t sb = 0;
                            const uint16_t bb = f32_bf16_rn(vmin);
                            float inv_s = 0.0f;
                            const float bq = bf16_f32(bb);
                            if (span > 0.0f) {
                                sb = f32_bf16_rn(span / 15.0f);
                                const float sq = bf16_f32(sb);
                                if (sq > 0.0f) inv_s = 1.0f / sq;
                            }
                            rs[g] = sb;
                            rb[g] = bb;
                            for (uint32_t wi = 0; wi < 8u; ++wi) {
                                uint32_t word = 0u;
                                for (uint32_t j = 0; j < 8u; ++j) {
                                    const long qi = std::lrint((vals[wi * 8u + j] - bq) * inv_s);
                                    const uint32_t q = static_cast<uint32_t>(std::clamp<long>(qi, 0L, 15L));
                                    word |= (q << (j * 4u));
                                }
                                rw[g * 8u + wi] = word;
                            }
                        }
                    }
                });
            }
            for (auto& t : thrs) t.join();
        }
        return true;
    }

    bool quantize_codebook_q8(const SafetensorsModel& m, const std::string& name, uint32_t rows, uint32_t rank,
                              GpuBuffer* out_q, GpuBuffer* out_s, std::string* err) {
        const TensorInfo* ti = m.find(name);
        if (!ti) { *err = "dflash: missing tensor " + name; return false; }
        if (ti->dtype != "BF16" || ti->shape.size() != 2 ||
            ti->shape[0] != static_cast<int64_t>(rows) || ti->shape[1] != static_cast<int64_t>(rank)) {
            *err = "dflash: bad shape/dtype for " + name;
            return false;
        }
        *out_q = ctx->alloc_buffer(static_cast<size_t>(rows) * rank);
        *out_s = ctx->alloc_buffer(static_cast<size_t>(rows) * 2u);
        if (!out_q->ok() || !out_s->ok()) { *err = "dflash: codebook alloc failed for " + name; return false; }
        const uint16_t* src = reinterpret_cast<const uint16_t*>(ti->ptr);
        int8_t* dst_q = static_cast<int8_t*>(out_q->data());
        uint16_t* dst_s = static_cast<uint16_t*>(out_s->data());
        const unsigned nthr = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
        std::vector<std::thread> thrs;
        thrs.reserve(nthr);
        for (unsigned th = 0; th < nthr; ++th) {
            const uint32_t r0 = (rows * th) / nthr;
            const uint32_t r1 = (rows * (th + 1u)) / nthr;
            if (r0 == r1) continue;
            thrs.emplace_back([&, r0, r1]() {
                std::vector<float> buf(rank);
                for (uint32_t r = r0; r < r1; ++r) {
                    const uint16_t* rs = src + static_cast<size_t>(r) * rank;
                    float amax = 0.0f;
                    for (uint32_t d = 0; d < rank; ++d) {
                        const float v = bf16_f32(rs[d]);
                        buf[d] = v;
                        const float av = std::fabs(v);
                        if (av > amax) amax = av;
                    }
                    const __fp16 hs = static_cast<__fp16>(amax / 127.0f);
                    std::memcpy(&dst_s[r], &hs, 2);
                    const float sf = static_cast<float>(hs);
                    const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                    int8_t* rq = dst_q + static_cast<size_t>(r) * rank;
                    for (uint32_t d = 0; d < rank; ++d) {
                        const long qi = std::lrint(buf[d] * inv);
                        rq[d] = static_cast<int8_t>(std::clamp<long>(qi, -127L, 127L));
                    }
                }
            });
        }
        for (auto& t : thrs) t.join();
        return true;
    }
};

DFlashDraft::DFlashDraft() : p_(new Impl()) {}
DFlashDraft::~DFlashDraft() = default;

bool DFlashDraft::init(MetalCtx& ctx, const std::string& dflash_dir, const MtpSharedWeights& shared, std::string* err) {
    Impl& I = *p_;
    std::string local;
    std::string* e = err ? err : &local;
    I.is_loaded = false;
    I.has_selector = false;
    I.ctx = &ctx;
    I.sh = shared;
    I.target_layer_ids.clear();
    I.capture_trunk_layers.clear();
    I.layers.clear();

    I.ctx_pos = 0;
    const char* pe = std::getenv("QWEN4_DFLASH_PROF");
    I.prof_on = (pe && pe[0] && std::atoi(pe) != 0);
    I.prof_calls = 0;
    I.prof_ctx_proj = I.prof_ctx_kv = I.prof_emb = I.prof_norm_conv = 0.0;
    I.prof_qkv_sdpa = I.prof_qmm_layers = I.prof_lm = I.prof_sel = 0.0;
    if (dflash_dir.empty()) { *e = "dflash: empty directory"; return false; }
    std::string dir = dflash_dir;
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();

    std::string cfg_text;
    {
        std::ifstream cf(dir + "/config.json", std::ios::binary);
        if (!cf) { *e = "dflash: cannot open " + dir + "/config.json"; return false; }
        std::ostringstream ss;
        ss << cf.rdbuf();
        cfg_text = ss.str();
    }
    jm::Value cfg;
    try {
        cfg = jm::parse(cfg_text);
        I.num_layers = static_cast<uint32_t>(cfg.get("num_hidden_layers").as_int());
        I.hidden = static_cast<uint32_t>(cfg.get("hidden_size").as_int());
        I.inter = static_cast<uint32_t>(cfg.get("intermediate_size").as_int());
        I.q_heads = static_cast<uint32_t>(cfg.get("num_attention_heads").as_int());
        I.kv_heads = static_cast<uint32_t>(cfg.get("num_key_value_heads").as_int());
        I.head_dim = static_cast<uint32_t>(cfg.get("head_dim").as_int());
        I.window = static_cast<uint32_t>(cfg.get("sliding_window").as_int());
        I.eps = static_cast<float>(cfg.get("rms_norm_eps").as_double());
        if (const jm::Value* ug = cfg.find("use_gemma_norm"); ug && ug->type == jm::Value::Bool && ug->b) {
            *e = "dflash: use_gemma_norm=true not expected for DFlash2";
            return false;
        }
        double rope_theta = 10000000.0;
        if (const jm::Value* rp = cfg.find("rope_parameters")) {
            if (const jm::Value* rt = rp->find("rope_theta")) rope_theta = rt->as_double();
        }
        for (uint32_t j = 0; j < 64u; ++j) {
            I.inv_freq[j] = static_cast<float>(1.0 / std::pow(rope_theta, static_cast<double>(2u * j) / static_cast<double>(I.head_dim)));
        }
        const jm::Value& fc = cfg.get("dflash_config");
        const uint32_t blk = static_cast<uint32_t>(fc.get("block_size").as_int());
        I.mask_tok = static_cast<uint32_t>(fc.get("mask_token_id").as_int());
        bool reads_next_mix = true;
        if (const jm::Value* red = fc.find("target_hidden_reduction")) {
            if (red->as_str() == "next_layer_mix") reads_next_mix = true;
            else { *e = "dflash: unsupported target_hidden_reduction: " + red->as_str(); return false; }
        }
        for (const jm::Value& v : fc.get("target_layer_ids").arr) {
            const uint32_t tid = static_cast<uint32_t>(v.as_int());
            const uint32_t trunk_l = reads_next_mix ? (tid + 1u) : tid;
            if (trunk_l >= 40u) { *e = "dflash: target_layer_id out of trunk range"; return false; }
            I.target_layer_ids.push_back(tid);
            I.capture_trunk_layers.push_back(trunk_l);
        }
        if (I.num_layers == 0u || I.hidden != kHid || I.inter != kInter || I.q_heads != kQHeads ||
            I.kv_heads != kKvHeads || I.head_dim != kHeadDim || I.window != kWindow || blk != kBlock ||
            I.mask_tok >= shared.lm_N ||
            I.target_layer_ids.empty() || I.target_layer_ids.size() > kMaxTargetLayers) {
            *e = "dflash: geometry mismatch with DFlash2 kernels";
            return false;
        }
    } catch (const std::exception& ex) {
        *e = std::string("dflash config parse: ") + ex.what();
        return false;
    }

    SafetensorsModel sf;
    if (!sf.open_single_file(dir + "/model.safetensors", e)) return false;

    const std::vector<std::pair<std::string, std::string>> pspecs = {
        {"dflash.metal", "df_capture_slice"},
        {"dflash.metal", "df_rmsnorm_bf16"},
        {"dflash.metal", "df_conv"},
        {"dflash.metal", "df_context_kv_prep_rope"},
        {"dflash.metal", "df_qkv_prep_rope"},
        {"dflash.metal", "df_sdpa_m8"},
        {"dflash.metal", "df_sdpa_reduce"},
        {"dflash.metal", "df_swiglu"},
        {"dflash.metal", "df_argmax_batch_specfirst"},
        {"dflash.metal", "df_selector_path"},
        {"sampler.metal", "embed_lookup_q8_batch"},
        {"mtp_verify.metal", "qmm_gemv_q4_m1_g64"},
        {"mtp_verify.metal", "qmm_gemv_q4_m1"},
        {"mtp_verify.metal", "qmm_gemv_q4_m4"},
        {"mtp_verify.metal", "qmm_gemv_q6_m1"},
        {"mtp_verify.metal", "qmm_gemv_q6_m4"},
        {"mtp_verify.metal", "qmm_gemv_q3_m1"},
        {"qmm.metal", "qmm_gemv_m1"},
        {"qmm.metal", "qmm_gemv_m4"},
        {"qmm.metal", "qmm_gemm_tiled"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_q4"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_q6"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_q3"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q4"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q6"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q3"},
        {"moe_prefill_fp32.metal", "qmm_gemm_prefill_q4"},
        {"mtp_verify.metal", "argmax_batch_stage1"},
        {"mtp_verify.metal", "topk32_batch_stage1"},
        {"mtp_verify.metal", "topk32_batch_stage2"},
        {"mtp_verify.metal", "topk32_specfirst_batch_stage2"},
        {"mtp_verify.metal", "sample_top32_batch_gpu"},
    };
    if (!ctx.precompile_pipelines(pspecs, e)) return false;

    I.pso_cap = ctx.pipeline("dflash.metal", "df_capture_slice", e);
    I.pso_rms = ctx.pipeline("dflash.metal", "df_rmsnorm_bf16", e);
    I.pso_conv = ctx.pipeline("dflash.metal", "df_conv", e);
    I.pso_kv_prep = ctx.pipeline("dflash.metal", "df_context_kv_prep_rope", e);
    I.pso_qkv_prep = ctx.pipeline("dflash.metal", "df_qkv_prep_rope", e);
    I.pso_sdpa = ctx.pipeline("dflash.metal", "df_sdpa_m8", e);
    I.pso_sdpa_red = ctx.pipeline("dflash.metal", "df_sdpa_reduce", e);
    I.pso_swiglu = ctx.pipeline("dflash.metal", "df_swiglu", e);
    I.pso_amb_sf = ctx.pipeline("dflash.metal", "df_argmax_batch_specfirst", e);
    I.pso_sel_path = ctx.pipeline("dflash.metal", "df_selector_path", e);
    I.pso_embed = ctx.pipeline("sampler.metal", "embed_lookup_q8_batch", e);
    I.pso_g1_q4 = ctx.pipeline("mtp_verify.metal", "qmm_gemv_q4_m1_g64", e);
    I.pso_g1_q4_any = ctx.pipeline("mtp_verify.metal", "qmm_gemv_q4_m1", e);
    I.pso_g4_q4 = ctx.pipeline("mtp_verify.metal", "qmm_gemv_q4_m4", e);
    I.pso_g1_q6 = ctx.pipeline("mtp_verify.metal", "qmm_gemv_q6_m1", e);
    I.pso_g4_q6 = ctx.pipeline("mtp_verify.metal", "qmm_gemv_q6_m4", e);
    I.pso_g1_q3 = ctx.pipeline("mtp_verify.metal", "qmm_gemv_q3_m1", e);
    I.pso_g1_gen = ctx.pipeline("qmm.metal", "qmm_gemv_m1", e);
    I.pso_g4_gen = ctx.pipeline("qmm.metal", "qmm_gemv_m4", e);
    I.pso_gemm_tiled = ctx.pipeline("qmm.metal", "qmm_gemm_tiled", e);
    I.pso_m8_q4 = ctx.pipeline("moe_prefill_qmm.metal", "qmm_gemm_m8_q4", e);
    I.pso_m8_q6 = ctx.pipeline("moe_prefill_qmm.metal", "qmm_gemm_m8_q6", e);
    I.pso_m8_q3 = ctx.pipeline("moe_prefill_qmm.metal", "qmm_gemm_m8_q3", e);
    I.pso_m8_sk4_q4 = ctx.pipeline("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q4", e);
    I.pso_m8_sk4_q6 = ctx.pipeline("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q6", e);
    I.pso_m8_sk4_q3 = ctx.pipeline("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q3", e);
    if (!I.pso_m8_sk4_q4 || !I.pso_m8_sk4_q6 || !I.pso_m8_sk4_q3) return false;
    if (const char* sn = std::getenv("QWEN4_DFLASH_SK4_MAX_N"); sn && sn[0]) {
        I.sk4_max_n = static_cast<uint32_t>(std::max(0, std::atoi(sn)));
    }
    if (const char* mm = std::getenv("QWEN4_QMM_MMA_MIN_M"); mm && mm[0]) {
        I.mma_min_m = static_cast<uint32_t>(std::clamp(std::atoi(mm), 2, 16));
    }
    I.pso_pf_q4 = ctx.pipeline("moe_prefill_fp32.metal", "qmm_gemm_prefill_q4", e);
    I.pso_amb1 = ctx.pipeline("mtp_verify.metal", "argmax_batch_stage1", e);
    I.pso_top1 = ctx.pipeline("mtp_verify.metal", "topk32_batch_stage1", e);
    I.pso_top2 = ctx.pipeline("mtp_verify.metal", "topk32_batch_stage2", e);
    I.pso_top2_sf = ctx.pipeline("mtp_verify.metal", "topk32_specfirst_batch_stage2", e);
    I.pso_sample_batch = ctx.pipeline("mtp_verify.metal", "sample_top32_batch_gpu", e);

    // Load & quantize weights in parallel (~150 MiB total) before closing the 754 MiB BF16 mmap.
    const uint32_t fc_in = static_cast<uint32_t>(I.target_layer_ids.size()) * kHid;
    if (!I.quantize_concat(sf, {"fc.weight"}, {kHid}, fc_in, &I.fc, e)) return false;
    if (!I.load_bf16(sf, "hidden_norm.weight", kHid, &I.hidden_norm, e)) return false;
    if (!I.load_bf16(sf, "norm.weight", kHid, &I.final_norm, e)) return false;
    if (sf.find("candidate_selector.hidden_projection.weight") != nullptr) {
        if (!I.quantize_concat(sf, {"candidate_selector.hidden_projection.weight"}, {256u}, kHid, &I.sel_proj, e))
            return false;
        if (!I.quantize_codebook_q8(sf, "candidate_selector.predecessor_codebook", shared.lm_N, 256u,
                                    &I.sel_pred_q, &I.sel_pred_s, e))
            return false;
        if (!I.quantize_codebook_q8(sf, "candidate_selector.successor_codebook", shared.lm_N, 256u,
                                    &I.sel_succ_q, &I.sel_succ_s, e))
            return false;
        I.has_selector = true;
    }

    I.layers.resize(I.num_layers);
    const size_t ring_bytes = static_cast<size_t>(kKvHeads) * kWindow * kHeadDim * 2u;
    for (uint32_t l = 0; l < I.num_layers; ++l) {
        DfLayer& L = I.layers[l];
        const std::string pre = "layers." + std::to_string(l) + ".";
        if (!I.load_bf16(sf, pre + "input_layernorm.weight", kHid, &L.norm1, e)) return false;
        if (!I.load_bf16(sf, pre + "post_attention_layernorm.weight", kHid, &L.norm2, e)) return false;
        if (!I.load_bf16(sf, pre + "attention_conv.base_kernel", 4u * kHid, &L.attn_conv_base, e)) return false;
        if (!I.load_bf16(sf, pre + "mlp_conv.base_kernel", 4u * kHid, &L.mlp_conv_base, e)) return false;
        if (!I.load_bf16(sf, pre + "self_attn.q_norm.weight", kHeadDim, &L.q_norm, e)) return false;
        if (!I.load_bf16(sf, pre + "self_attn.k_norm.weight", kHeadDim, &L.k_norm, e)) return false;

        if (!I.quantize_concat(sf, {pre + "attention_conv.kernel_projection.weight"}, {512u}, kHid, &L.attn_conv_proj, e))
            return false;
        if (!I.quantize_concat(sf, {pre + "self_attn.q_proj.weight", pre + "self_attn.k_proj.weight", pre + "self_attn.v_proj.weight"},
                               {2048u, 256u, 256u}, kHid, &L.qkv, e))
            return false;
        if (!I.quantize_concat(sf, {pre + "self_attn.o_proj.weight"}, {kHid}, kHid, &L.o_proj, e)) return false;
        if (!I.quantize_concat(sf, {pre + "mlp_conv.kernel_projection.weight"}, {512u}, kHid, &L.mlp_conv_proj, e))
            return false;
        if (!I.quantize_concat(sf, {pre + "mlp.gate_proj.weight", pre + "mlp.up_proj.weight"}, {kInter, kInter}, kHid,
                               &L.gate_up, e))
            return false;
        if (!I.quantize_concat(sf, {pre + "mlp.down_proj.weight"}, {kHid}, kInter, &L.down, e)) return false;

        L.k_ring = ctx.alloc_buffer(ring_bytes);
        L.v_ring = ctx.alloc_buffer(ring_bytes);
        if (!L.k_ring.ok() || !L.v_ring.ok()) { *e = "dflash: ring alloc failed"; return false; }
    }
    sf.close();

    // Scratch buffers
    bool all_ok = true;
    auto fb = [&](GpuBuffer& b, size_t floats) {
        b = ctx.alloc_buffer(floats * 4u);
        all_ok = all_ok && b.ok();
    };
    fb(I.ctx_proj, kCtxChunk * kHid);
    fb(I.ctx_hid, kCtxChunk * kHid);
    fb(I.ctx_kv, kCtxChunk * 512u);
    I.draft_in_ids = ctx.alloc_buffer(kBlock * 4u);
    all_ok = all_ok && I.draft_in_ids.ok();
    fb(I.cur_h, kBlock * kHid);
    fb(I.nxt_h, kBlock * kHid);
    fb(I.nrm_h, kBlock * kHid);
    fb(I.tmp_h, kBlock * kHid);
    fb(I.dyn_buf, kBlock * 512u);
    fb(I.conv_buf, kBlock * kHid);
    fb(I.qkv_buf, kBlock * 2560u);
    fb(I.q_buf, kBlock * kQHeads * kHeadDim);
    fb(I.qk_buf, kKvHeads * kBlock * kHeadDim);
    fb(I.qv_buf, kKvHeads * kBlock * kHeadDim);
    fb(I.sdpa_part_o, kMaxSplits * kBlock * kQHeads * kHeadDim);
    fb(I.sdpa_part_ms, kMaxSplits * kBlock * kQHeads * 2u);
    fb(I.mlp_gu, kBlock * 2u * kInter);
    fb(I.mlp_act, kBlock * kInter);
    fb(I.final_h, kBlock * kHid);
    fb(I.sel_h, kMaxDraftK * 256u);
    fb(I.logits, kMaxDraftK * shared.lm_N);
    fb(I.part_val, kMaxDraftK * 256u);
    fb(I.part_idx, kMaxDraftK * 256u);
    I.top32_partial = ctx.alloc_buffer(kMaxDraftK * top32_parts(shared.lm_N) * kTop32PartialStride * sizeof(TopKItem));
    I.top32_out = ctx.alloc_buffer(kMaxDraftK * kTop32 * sizeof(TopKItem));
    I.top32_saved = ctx.alloc_buffer(kMaxDraftK * kTop32 * sizeof(TopKItem));
    all_ok = all_ok && I.top32_partial.ok() && I.top32_out.ok() && I.top32_saved.ok();
    if (!all_ok) { *e = "dflash: scratch alloc failed"; return false; }

    ctx.commit_residency();
    reset();
    I.is_loaded = true;
    std::fprintf(stderr, "[dflash] loaded %s: %u layers, block=%u, window=%u, mask=%u (Q4_g64 in RAM)\n",
                 dir.c_str(), I.num_layers, kBlock, I.window, I.mask_tok);
    return true;
}

bool DFlashDraft::loaded() const { return p_->is_loaded; }
void DFlashDraft::reset() { p_->ctx_pos = 0; }
uint32_t DFlashDraft::num_target_layers() const { return static_cast<uint32_t>(p_->target_layer_ids.size()); }
uint32_t DFlashDraft::num_draft_layers() const { return p_->num_layers; }
uint32_t DFlashDraft::sliding_window() const { return p_->window; }
uint32_t DFlashDraft::mask_token_id() const { return p_->mask_tok; }
uint32_t DFlashDraft::ctx_len() const { return p_->ctx_pos; }
void DFlashDraft::set_ctx_len(uint32_t len) { p_->ctx_pos = len; }
size_t DFlashDraft::stage_row_floats() const { return p_->target_layer_ids.size() * kHid; }

int DFlashDraft::capture_slot_for_trunk_layer(uint32_t trunk_layer) const {
    const Impl& I = *p_;
    for (size_t i = 0; i < I.capture_trunk_layers.size(); ++i) {
        if (I.capture_trunk_layers[i] == trunk_layer) return static_cast<int>(i);
    }
    return -1;
}

void DFlashDraft::encode_capture(Metal4Batch& batch, uint32_t M, uint32_t slot, uint64_t mixed_addr,
                                 uint64_t stage_addr) const {
    Impl& I = *p_;
    if (!I.is_loaded || M == 0 || slot >= I.target_layer_ids.size()) return;
    const DfCaptureParams cp{M, slot, static_cast<uint32_t>(I.target_layer_ids.size()) * kHid, 0u};
    const uint32_t total = M * kHid;
    const std::vector<uint64_t> bufs{mixed_addr, stage_addr};
    if (!batch.dispatch_with_uniform(I.pso_cap, bufs.data(), bufs.size(), &cp, sizeof(cp),
                                     MTLSizeMake((total + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1))) {
        I.fail("df_capture_slice dispatch failed");
    }
}

bool DFlashDraft::encode_context(Metal4Batch& batch, uint32_t start_pos, uint32_t rows, uint64_t stage_addr,
                                 std::string* err) {
    Impl& I = *p_;
    if (!I.is_loaded) { if (err) *err = "dflash: not loaded"; return false; }
    if (rows == 0) return true;
    I.ok = true;
    I.enc_err.clear();
    const size_t row_bytes = stage_row_floats() * sizeof(float);
    const Q4ProjView fc_v = full_view(I.fc);

    for (uint32_t off = 0; off < rows; off += kCtxChunk) {
        const uint32_t chunk = std::min(kCtxChunk, rows - off);
        I.qmm(batch, chunk, fc_v, stage_addr + static_cast<size_t>(off) * row_bytes, A(I.ctx_proj));
        I.barrier(batch);
        const DfRmsParams rp{chunk, kHid, 0u, I.eps};
        I.disp(batch, "df_ctx_rms", I.pso_rms, {A(I.ctx_proj), A(I.hidden_norm), A(I.ctx_hid)}, &rp, sizeof(rp),
               MTLSizeMake(chunk, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_ctx_proj);

        for (uint32_t l = 0; l < I.num_layers; ++l) {
            const DfLayer& L = I.layers[l];
            const Q4ProjView kv_v = slice_rows(L.qkv, 2048u, 512u);
            I.qmm(batch, chunk, kv_v, A(I.ctx_hid), A(I.ctx_kv));
            I.barrier(batch);
            DfKvPrepParams kp{};
            kp.M = chunk; kp.start_pos = start_pos + off; kp.window = I.window;
            kp.kv_heads = kKvHeads; kp.head_dim = kHeadDim; kp.k_norm_rem = 0u;
            std::memcpy(kp.inv_freq, I.inv_freq, sizeof(kp.inv_freq));
            I.disp(batch, "df_ctx_kv", I.pso_kv_prep, {A(I.ctx_kv), A(L.k_norm), A(L.k_ring), A(L.v_ring)},
                   &kp, sizeof(kp), MTLSizeMake(chunk * kKvHeads, 1, 1), MTLSizeMake(128, 1, 1));
            I.barrier(batch);
        }
        I.prof_tick(batch, I.prof_ctx_kv);
    }
    if (!I.ok) { if (err) *err = I.enc_err; return false; }
    I.ctx_pos = std::max(I.ctx_pos, start_pos + rows);
    return true;
}

bool DFlashDraft::encode_draft(Metal4Batch& batch, uint32_t draft_k, int32_t anchor_tok, uint32_t ctx_pos,
                               const DraftLmView* lm_override, uint64_t out_toks_addr, const SamplingParams* sp,
                               const float* u_draws, std::string* err) {
    Impl& I = *p_;
    if (!I.is_loaded) { if (err) *err = "dflash: not loaded"; return false; }
    if (draft_k == 0 || draft_k > kMaxDraftK || out_toks_addr == 0 ||
        anchor_tok < 0 || static_cast<uint32_t>(anchor_tok) >= I.sh.lm_N || ctx_pos != I.ctx_pos) {
        if (err) *err = "dflash::encode_draft: bad args";
        return false;
    }
    const uint32_t M = draft_k + 1u;  // anchor + draft_k mask tokens
    int32_t* in_ids = static_cast<int32_t*>(I.draft_in_ids.data());
    in_ids[0] = anchor_tok;
    for (uint32_t k = 1; k < M; ++k) in_ids[k] = static_cast<int32_t>(I.mask_tok);

    I.ok = true;
    I.enc_err.clear();

    // 1. Embed [anchor, mask * draft_k] using shared trunk embed_tokens
    {
        EmbedBatchParams ep{};
        ep.M = M; ep.K = kHid; ep.bits = I.sh.emb_bits; ep.gs_shift = I.sh.emb_gs_shift;
        ep.w_rem = I.sh.emb_w.byte_rem; ep.s_rem = I.sh.emb_s.byte_rem; ep.b_rem = I.sh.emb_b.byte_rem;
        ep.w_stride_u32 = I.sh.emb_w_stride; ep.s_stride_u16 = I.sh.emb_s_stride; ep.tile_hc = 0u;
        I.disp(batch, "df_embed", I.pso_embed,
               {I.sh.emb_w.gpu_address, I.sh.emb_s.gpu_address, I.sh.emb_b.gpu_address, A(I.draft_in_ids), A(I.cur_h)},
               &ep, sizeof(ep), MTLSizeMake((kHid / 4u + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_emb);
    }

    const uint32_t splits = (ctx_pos <= 128u) ? 1u : (ctx_pos <= 512u ? 4u : 8u);
    const DfSdpaParams sdp{M, ctx_pos, I.window, kQHeads, kKvHeads, kHeadDim, splits, 1.0f / std::sqrt(float(kHeadDim))};

    // 2. 5 DFlash2 layers
    for (uint32_t l = 0; l < I.num_layers; ++l) {
        const DfLayer& L = I.layers[l];
        const DfRmsParams r1{M, kHid, 0u, I.eps};
        I.disp(batch, "df_norm1", I.pso_rms, {A(I.cur_h), A(L.norm1), A(I.nrm_h)}, &r1, sizeof(r1),
               MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_norm_conv);

        I.qmm(batch, M, full_view(L.attn_conv_proj), A(I.nrm_h), A(I.dyn_buf));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_qmm_layers);

        const DfConvParams cp0{M, kHid, 512u, 128u, 0u, 0u, 0u, 0u};
        I.disp(batch, "df_conv_attn0", I.pso_conv,
               {A(I.nrm_h), A(I.dyn_buf), A(L.attn_conv_base), A(I.cur_h), A(I.conv_buf)}, &cp0, sizeof(cp0),
               MTLSizeMake((M * kHid + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_norm_conv);

        I.qmm(batch, M, full_view(L.qkv), A(I.conv_buf), A(I.qkv_buf));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_qmm_layers);

        DfQkvPrepParams qkp{};
        qkp.M = M; qkp.ctx_len = ctx_pos; qkp.q_heads = kQHeads; qkp.kv_heads = kKvHeads;
        qkp.head_dim = kHeadDim; qkp.qkv_stride = 2560u;
        std::memcpy(qkp.inv_freq, I.inv_freq, sizeof(qkp.inv_freq));
        I.disp(batch, "df_qkv_prep", I.pso_qkv_prep,
               {A(I.qkv_buf), A(L.q_norm), A(L.k_norm), A(I.q_buf), A(I.qk_buf), A(I.qv_buf)},
               &qkp, sizeof(qkp), MTLSizeMake(M * (kQHeads + kKvHeads), 1, 1), MTLSizeMake(128, 1, 1));
        I.barrier(batch);

        if (splits == 1u) {
            I.disp(batch, "df_sdpa1", I.pso_sdpa,
                   {A(I.q_buf), A(L.k_ring), A(L.v_ring), A(I.qk_buf), A(I.qv_buf), A(I.conv_buf), A(I.sdpa_part_ms)},
                   &sdp, sizeof(sdp), MTLSizeMake(kQHeads, 1, 1), MTLSizeMake(256, 1, 1));
            I.barrier(batch);
        } else {
            I.disp(batch, "df_sdpaN", I.pso_sdpa,
                   {A(I.q_buf), A(L.k_ring), A(L.v_ring), A(I.qk_buf), A(I.qv_buf), A(I.sdpa_part_o), A(I.sdpa_part_ms)},
                   &sdp, sizeof(sdp), MTLSizeMake(kQHeads * splits, 1, 1), MTLSizeMake(256, 1, 1));
            I.barrier(batch);
            I.disp(batch, "df_sdpa_red", I.pso_sdpa_red, {A(I.sdpa_part_o), A(I.sdpa_part_ms), A(I.conv_buf)},
                   &sdp, sizeof(sdp), MTLSizeMake(M * kQHeads, 1, 1), MTLSizeMake(128, 1, 1));
            I.barrier(batch);
        }
        I.prof_tick(batch, I.prof_qkv_sdpa);

        I.qmm(batch, M, full_view(L.o_proj), A(I.conv_buf), A(I.tmp_h));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_qmm_layers);

        const DfConvParams cp1{M, kHid, 512u, 128u, 0u, 1u, 0u, 0u};
        I.disp(batch, "df_conv_attn1", I.pso_conv,
               {A(I.tmp_h), A(I.dyn_buf), A(L.attn_conv_base), A(I.cur_h), A(I.nxt_h)}, &cp1, sizeof(cp1),
               MTLSizeMake((M * kHid + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);

        // MLP
        const DfRmsParams r2{M, kHid, 0u, I.eps};
        I.disp(batch, "df_norm2", I.pso_rms, {A(I.nxt_h), A(L.norm2), A(I.nrm_h)}, &r2, sizeof(r2),
               MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_norm_conv);

        I.qmm(batch, M, full_view(L.mlp_conv_proj), A(I.nrm_h), A(I.dyn_buf));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_qmm_layers);

        I.disp(batch, "df_conv_mlp0", I.pso_conv,
               {A(I.nrm_h), A(I.dyn_buf), A(L.mlp_conv_base), A(I.nxt_h), A(I.conv_buf)}, &cp0, sizeof(cp0),
               MTLSizeMake((M * kHid + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_norm_conv);

        I.qmm(batch, M, full_view(L.gate_up), A(I.conv_buf), A(I.mlp_gu));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_qmm_layers);

        const DfSwigluParams spw{M, kInter, 0u, 0u};
        I.disp(batch, "df_swiglu", I.pso_swiglu, {A(I.mlp_gu), A(I.mlp_act)}, &spw, sizeof(spw),
               MTLSizeMake((M * kInter + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_norm_conv);

        I.qmm(batch, M, full_view(L.down), A(I.mlp_act), A(I.tmp_h));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_qmm_layers);

        I.disp(batch, "df_conv_mlp1", I.pso_conv,
               {A(I.tmp_h), A(I.dyn_buf), A(L.mlp_conv_base), A(I.nxt_h), A(I.cur_h)}, &cp1, sizeof(cp1),
               MTLSizeMake((M * kHid + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
        I.prof_tick(batch, I.prof_norm_conv);
    }

    // 3. Final RMSNorm & lm_head ONLY on rows 1..draft_k (M_lm = draft_k <= 7)
    const DfRmsParams rf{draft_k, kHid, 0u, I.eps};
    I.disp(batch, "df_final_norm", I.pso_rms,
           {A(I.cur_h, static_cast<size_t>(kHid) * 4u), A(I.final_norm), A(I.final_h)}, &rf, sizeof(rf),
           MTLSizeMake(draft_k, 1, 1), MTLSizeMake(256, 1, 1));
    I.barrier(batch);

    Q4ProjView lm_v{};
    uint32_t remap_cut = 0u, spec_base = 248044u;
    if (lm_override && lm_override->N > 0u && lm_override->w.ok) {
        lm_v = view_from_draft_lm(*lm_override);
        remap_cut = lm_override->remap_cut;
        spec_base = lm_override->spec_base;
    } else {
        lm_v = Q4ProjView{I.sh.lm_bits, I.sh.lm_gs_shift, kHid, I.sh.lm_N, I.sh.lm_w_stride, I.sh.lm_s_stride,
                          I.sh.lm_w.gpu_address, I.sh.lm_s.gpu_address, I.sh.lm_b.gpu_address,
                          I.sh.lm_w.byte_rem, I.sh.lm_s.byte_rem, I.sh.lm_b.byte_rem};
    }

    const char* nse = std::getenv("QWEN4_DFLASH_NO_SELECTOR");
    const bool use_selector = I.has_selector && !(nse && nse[0] && std::atoi(nse) != 0) &&
                              (!sp || sp->temperature <= 0.0f || use_top32(*sp));
    if (use_selector) {
        I.qmm(batch, draft_k, full_view(I.sel_proj), A(I.final_h), A(I.sel_h));
    }
    I.qmm(batch, draft_k, lm_v, A(I.final_h), A(I.logits));
    I.barrier(batch);
    I.prof_tick(batch, I.prof_lm);

    const uint64_t dst_draft_toks = out_toks_addr + 4u;  // dt[1..draft_k]
    if (use_selector) {
        const TopKParams tp{lm_v.N, top32_parts(lm_v.N), remap_cut, spec_base};
        const MTLSize tg = MTLSizeMake(kTop32Threads, 1, 1);
        I.disp(batch, "df_top1", I.pso_top1, {A(I.logits), A(I.top32_partial)}, &tp, sizeof(tp),
               MTLSizeMake(tp.parts, draft_k, 1), tg);
        I.barrier(batch);
        I.disp(batch, "df_top2", (remap_cut != 0u) ? I.pso_top2_sf : I.pso_top2,
               {A(I.top32_partial), A(I.top32_out), A(I.logits)}, &tp, sizeof(tp),
               MTLSizeMake(draft_k, 1, 1), tg);
        I.barrier(batch);
        DfSelectorParams sp_sel{};
        sp_sel.draft_k = draft_k;
        sp_sel.anchor_tok = static_cast<uint32_t>(anchor_tok);
        sp_sel.vocab = I.sh.lm_N;
        sp_sel.stochastic = (sp && sp->temperature > 0.0f) ? 1u : 0u;
        if (sp_sel.stochastic) {
            sp_sel.inv_temp = 1.0f / sp->temperature;
            sp_sel.top_p = sp->top_p;
            sp_sel.min_p = sp->min_p;
            sp_sel.top_k = static_cast<uint32_t>(sp->top_k);
            for (uint32_t k = 0; k < draft_k; ++k) sp_sel.u[k] = u_draws ? u_draws[k] : 0.0f;
        }
        I.disp(batch, "df_selector_path", I.pso_sel_path,
               {A(I.top32_out), A(I.sel_h), A(I.sel_pred_q), A(I.sel_pred_s), A(I.sel_succ_q), A(I.sel_succ_s),
                dst_draft_toks, A(I.top32_saved)},
               &sp_sel, sizeof(sp_sel), MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
    } else if (!sp || sp->temperature <= 0.0f) {
        const ArgmaxBatchParams ab{draft_k, lm_v.N, 256u, 0u};
        I.disp(batch, "df_amb1", I.pso_amb1, {A(I.logits), A(I.part_val), A(I.part_idx)}, &ab, sizeof(ab),
               MTLSizeMake(256, draft_k, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
        const DfArgmaxBatchParams dfab{draft_k, lm_v.N, 256u, remap_cut, spec_base, 0u, 0u, 0u};
        I.disp(batch, "df_amb_sf", I.pso_amb_sf, {A(I.part_val), A(I.part_idx), dst_draft_toks}, &dfab, sizeof(dfab),
               MTLSizeMake(draft_k, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
    } else if (use_top32(*sp)) {
        const TopKParams tp{lm_v.N, top32_parts(lm_v.N), remap_cut, spec_base};
        const MTLSize tg = MTLSizeMake(kTop32Threads, 1, 1);
        I.disp(batch, "df_top1", I.pso_top1, {A(I.logits), A(I.top32_partial)}, &tp, sizeof(tp),
               MTLSizeMake(tp.parts, draft_k, 1), tg);
        I.barrier(batch);
        I.disp(batch, "df_top2", (remap_cut != 0u) ? I.pso_top2_sf : I.pso_top2,
               {A(I.top32_partial), A(I.top32_out), A(I.logits)}, &tp, sizeof(tp),
               MTLSizeMake(draft_k, 1, 1), tg);
        I.barrier(batch);
        SampleTop32BatchParams spb{};
        spb.inv_temp = 1.0f / sp->temperature;
        spb.top_p = sp->top_p;
        spb.min_p = sp->min_p;
        spb.top_k = static_cast<uint32_t>(sp->top_k);
        spb.vocab = I.sh.lm_N;
        spb.M = draft_k;
        for (uint32_t k = 0; k < draft_k; ++k) spb.u[k] = u_draws ? u_draws[k] : 0.0f;
        I.disp(batch, "df_sample_batch", I.pso_sample_batch,
               {A(I.top32_out), dst_draft_toks, A(I.top32_saved)}, &spb, sizeof(spb),
               MTLSizeMake(draft_k, 1, 1), MTLSizeMake(32, 1, 1));
        I.barrier(batch);
    }

    if (!I.ok) { if (err) *err = I.enc_err; return false; }
    if (I.prof_on) {
        I.prof_tick(batch, I.prof_sel);
        ++I.prof_calls;
        if ((I.prof_calls % 50u) == 0u) {
            const double d = static_cast<double>(I.prof_calls);
            std::fprintf(stderr,
                         "[dflash prof avg/%u] ctx_proj=%.2f ctx_kv=%.2f emb=%.2f nrm_conv=%.2f "
                         "qkv_sdpa=%.2f qmm_5L=%.2f lm=%.2f sel=%.2f (sum=%.2f ms)\n",
                         I.prof_calls, I.prof_ctx_proj / d, I.prof_ctx_kv / d, I.prof_emb / d,
                         I.prof_norm_conv / d, I.prof_qkv_sdpa / d, I.prof_qmm_layers / d,
                         I.prof_lm / d, I.prof_sel / d,
                         (I.prof_ctx_proj + I.prof_ctx_kv + I.prof_emb + I.prof_norm_conv +
                          I.prof_qkv_sdpa + I.prof_qmm_layers + I.prof_lm + I.prof_sel) / d);
        }
    }
    return true;
}

SparseDist DFlashDraft::read_saved_sparse(uint32_t slot, const SamplingParams& sp) const {
    const TopKItem* items = static_cast<const TopKItem*>(p_->top32_saved.data()) + size_t(slot) * kTop32;
    return build_sparse_distribution(items, kTop32, sp, p_->sh.lm_N);
}

CandidateDist DFlashDraft::read_full_distribution(uint32_t row, uint32_t N, uint32_t remap_cut, uint32_t spec_base,
                                                  const SamplingParams& sp) const {
    const float* row_logits = static_cast<const float*>(p_->logits.data()) + static_cast<size_t>(row) * N;
    CandidateDist d = build_distribution(row_logits, N, sp);
    if (remap_cut != 0u) {
        for (Candidate& c : d.items) {
            const uint32_t idx = static_cast<uint32_t>(c.id);
            c.id = (idx < remap_cut) ? static_cast<int32_t>(spec_base + idx) : static_cast<int32_t>(idx - remap_cut);
        }
    }
    return d;
}

bool DFlashDraft::has_selector() const {
    return p_->has_selector;
}

bool DFlashDraft::read_draft_probs(uint32_t draft_k, const int32_t* draft_toks, float* out_probs, float tau) const {
    if (!p_->is_loaded || !p_->has_selector || !draft_toks || !out_probs || draft_k < 1u || draft_k > kMaxDraftK) {
        return false;
    }
    const float inv_tau = (tau > 1e-4f) ? (1.0f / tau) : 1.0f;
    const TopKItem* items = static_cast<const TopKItem*>(p_->top32_out.data());
    for (uint32_t k = 0; k < draft_k; ++k) {
        const TopKItem* row = items + static_cast<size_t>(k) * kTop32;
        float mx = row[0].val;
        for (uint32_t j = 1; j < kTop32; ++j) {
            if (row[j].val > mx) mx = row[j].val;
        }
        const uint32_t want = static_cast<uint32_t>(draft_toks[k]);
        float hit_exp = 0.0f;
        float sum_exp = 0.0f;
        for (uint32_t j = 0; j < kTop32; ++j) {
            const float e = std::exp((row[j].val - mx) * inv_tau);
            sum_exp += e;
            if (row[j].idx == want) hit_exp = e;
        }
        const float p_hit = (sum_exp > 0.0f) ? (hit_exp / sum_exp) : 0.0f;
        const float p_top1 = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        // When DFlash2's learned candidate selector overrides raw top-32 argmax, avoid collapsing its acceptance prior.
        out_probs[k] = (want == row[0].idx) ? p_hit : std::max(p_hit, 0.65f * p_top1);
    }
    return true;
}

bool DFlashDraft::read_marginals(uint32_t draft_k, uint32_t lm_N, const int32_t* linear_toks, Marginals* out) const {
    if (!p_->is_loaded || !out || draft_k < 1 || draft_k > kMaxDraftK || lm_N == 0 || !linear_toks) return false;
    out->draft_k = draft_k;
    out->linear_toks.assign(linear_toks, linear_toks + draft_k);
    const TopKItem* items = static_cast<const TopKItem*>(p_->top32_out.data());
    out->top32_ids.resize(size_t(draft_k) * 32);
    out->top32_logits.resize(size_t(draft_k) * 32);
    for (size_t i = 0; i < size_t(draft_k) * 32; ++i) {
        out->top32_ids[i] = static_cast<int32_t>(items[i].idx);
        out->top32_logits[i] = items[i].val;
    }
    out->logsumexp.resize(draft_k);
    const float* logits = static_cast<const float*>(p_->logits.data());
    for (uint32_t k = 0; k < draft_k; ++k) {
        const float* row = logits + size_t(k) * lm_N;
        float mx = row[0];
        for (uint32_t j = 1; j < lm_N; ++j) {
            if (row[j] > mx) mx = row[j];
        }
        double sum = 0.0;
        for (uint32_t j = 0; j < lm_N; ++j) {
            sum += std::exp(static_cast<double>(row[j]) - mx);
        }
        out->logsumexp[k] = mx + static_cast<float>(std::log(sum));
    }
    if (p_->has_selector) {
        const float* sel = static_cast<const float*>(p_->sel_h.data());
        out->sel_h_f16.resize(size_t(draft_k) * 256);
        for (size_t i = 0; i < size_t(draft_k) * 256; ++i) {
            __fp16 f = static_cast<__fp16>(sel[i]);
            uint16_t h;
            std::memcpy(&h, &f, 2);
            out->sel_h_f16[i] = h;
        }
    } else {
        out->sel_h_f16.clear();
    }
    return true;
}

bool DFlashDraft::save_state(uint32_t* out_ctx_len, std::vector<uint16_t>* out_kc, std::vector<uint16_t>* out_vc,
                             std::string* err) const {
    const Impl& I = *p_;
    if (!I.is_loaded) {
        if (out_ctx_len) *out_ctx_len = 0;
        if (out_kc) out_kc->clear();
        if (out_vc) out_vc->clear();
        return true;
    }
    if (!out_ctx_len || !out_kc || !out_vc) { if (err) *err = "dflash save_state: null out"; return false; }
    const uint32_t len = I.ctx_pos;
    const uint32_t act = std::min(len, kWindow);
    const uint32_t start = len - act;
    *out_ctx_len = len;
    const size_t per_head = static_cast<size_t>(act) * kHeadDim;
    const size_t total = static_cast<size_t>(I.num_layers) * kKvHeads * per_head;
    out_kc->resize(total);
    out_vc->resize(total);
    for (uint32_t l = 0; l < I.num_layers; ++l) {
        const uint16_t* kr = static_cast<const uint16_t*>(I.layers[l].k_ring.data());
        const uint16_t* vr = static_cast<const uint16_t*>(I.layers[l].v_ring.data());
        for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
            const size_t rbase = static_cast<size_t>(kh) * kWindow * kHeadDim;
            const size_t dbase = (static_cast<size_t>(l) * kKvHeads + kh) * per_head;
            for (uint32_t i = 0; i < act; ++i) {
                const uint32_t slot = (start + i) % kWindow;
                std::memcpy(out_kc->data() + dbase + static_cast<size_t>(i) * kHeadDim,
                            kr + rbase + static_cast<size_t>(slot) * kHeadDim, kHeadDim * sizeof(uint16_t));
                std::memcpy(out_vc->data() + dbase + static_cast<size_t>(i) * kHeadDim,
                            vr + rbase + static_cast<size_t>(slot) * kHeadDim, kHeadDim * sizeof(uint16_t));
            }
        }
    }
    return true;
}

bool DFlashDraft::restore_state(uint32_t ctx_len, const std::vector<uint16_t>& kc, const std::vector<uint16_t>& vc,
                                std::string* err) {
    Impl& I = *p_;
    if (!I.is_loaded) return true;
    const uint32_t act = std::min(ctx_len, kWindow);
    const size_t per_head = static_cast<size_t>(act) * kHeadDim;
    const size_t need = static_cast<size_t>(I.num_layers) * kKvHeads * per_head;
    if (kc.size() != need || vc.size() != need) {
        if (err) *err = "dflash restore_state: size mismatch";
        return false;
    }
    const uint32_t start = ctx_len - act;
    for (uint32_t l = 0; l < I.num_layers; ++l) {
        uint16_t* kr = static_cast<uint16_t*>(I.layers[l].k_ring.data());
        uint16_t* vr = static_cast<uint16_t*>(I.layers[l].v_ring.data());
        for (uint32_t kh = 0; kh < kKvHeads; ++kh) {
            const size_t rbase = static_cast<size_t>(kh) * kWindow * kHeadDim;
            const size_t sbase = (static_cast<size_t>(l) * kKvHeads + kh) * per_head;
            for (uint32_t i = 0; i < act; ++i) {
                const uint32_t slot = (start + i) % kWindow;
                std::memcpy(kr + rbase + static_cast<size_t>(slot) * kHeadDim,
                            kc.data() + sbase + static_cast<size_t>(i) * kHeadDim, kHeadDim * sizeof(uint16_t));
                std::memcpy(vr + rbase + static_cast<size_t>(slot) * kHeadDim,
                            vc.data() + sbase + static_cast<size_t>(i) * kHeadDim, kHeadDim * sizeof(uint16_t));
            }
        }
    }
    I.ctx_pos = ctx_len;
    return true;
}

}  // namespace qwen4
