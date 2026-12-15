// mtp.mm - MtpHead: encodes one MTP draft step (M in 1..4 rows) into a caller-owned Metal4Batch.
// Loads ONLY the 76 mtp.* tensors (per-tensor views); embedding / lm_head views are shared from the engine.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <set>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

#include "mtp.h"
#include "metal_ctx.h"
#include "safetensors.h"
#include "../shaders/qmm_common.h"

namespace qwen4 {

namespace {

constexpr uint32_t kHid = 2048;
constexpr uint32_t kHyper = 8192;
constexpr uint32_t kMaxPrefillM = 512u;
constexpr uint32_t kMaxM = kMaxPrefillM;  // rows per encode_step (prefill-capable)
constexpr uint32_t kMoeMaxM = 8;          // legacy union-MoE scratch (M <= 8)
constexpr uint32_t kPfRows = kMaxPrefillM * 8u + 256u * 16u;  // sorted (token, expert) rows incl. tile slack
constexpr uint32_t kPfMaxTiles = 512u;
constexpr uint32_t kQsaHq = 16, kQsaD = 256, kIdxD = 128, kTopk = 512;
constexpr size_t kExpectedTensors = 76;

// ---- host mirrors of shader uniform structs (byte-for-byte) ----
struct HcParams { uint32_t M, has_write, has_combine, hc_norm_rem; };
struct QsaParams {
    uint32_t M, offset, cache_stride, num_blocks, first_new_block, sparse, score_stride;
    uint32_t q_norm_rem, k_norm_rem, iq_norm_rem, ik_norm_rem, _pad;
    float inv_freq[32];
};
static_assert(sizeof(QsaParams) == 48 + 128, "QsaParams layout");
struct EmbedBatchParams {
    uint32_t M, K, bits, gs_shift, w_rem, s_rem, b_rem, w_stride_u32, s_stride_u16, tile_hc, p0, p1;
};
static_assert(sizeof(EmbedBatchParams) == 48, "EmbedBatchParams layout");
struct HcWriteParams { uint32_t M, K, S, pad; };
struct HcUpMixParams {
    uint32_t K, group, bits, gs_shift, w_rem, s_rem, b_rem, w_stride_u32, s_stride_u16, has_combine, _p1, _p2;
};
static_assert(sizeof(HcUpMixParams) == 48, "HcUpMixParams layout");
struct HcUpMixM4Params {
    uint32_t K, group, bits, gs_shift, w_rem, s_rem, b_rem, w_stride_u32, s_stride_u16, has_combine, M, _p2;
};
static_assert(sizeof(HcUpMixM4Params) == 48, "HcUpMixM4Params layout");
struct ArgmaxParams { uint32_t N, row_offset, p0, p1; };
struct ArgmaxRemapParams { uint32_t remap_cut, spec_base, p0, p1; };
static_assert(sizeof(ArgmaxRemapParams) == 16, "ArgmaxRemapParams layout");
constexpr uint32_t kBpeSpecialBase = 248044u;
struct MtpNormParams { uint32_t M, D, w_rem, pad; };
struct HQT {
    uint64_t w, s, b;
    uint32_t w_rem, s_rem, b_rem, pad;
};
struct MoeHost {
    HQT t[8];  // router, sw_gate, sw_up, sw_down, sh_gate, sh_up, sh_down, sh_egate
    uint32_t M, u_max, p0, p1;
};
static_assert(sizeof(HQT) == 40, "HQT layout");
static_assert(sizeof(MoeHost) == 336, "MoeHost layout");

struct Proj {
    uint32_t bits = 0, gs_shift = 0, K = 0, N = 0, w_stride = 0, s_stride = 0;
    TensorGpuView w, s, b;
};
struct RequantLmParams { uint32_t N, K, w_rem, s_rem, b_rem, w_stride_u32, s_stride_u16, pad; };
static_assert(sizeof(RequantLmParams) == 32, "RequantLmParams layout");
struct HcW {
    TensorGpuView norm;
    Proj down, up, inject;
    bool has_inject = false;
};
struct QsaW {
    Proj q, k, v, o, qk;
    TensorGpuView qn, kn, iqn, ikn;
};

inline uint64_t A(const GpuBuffer& b, size_t off_bytes = 0) { return b.gpu_address() + off_bytes; }

}  // namespace

struct MtpHead::Impl {
    MetalCtx* ctx = nullptr;
    const SafetensorsModel* model = nullptr;
    MtpSharedWeights sh;
    uint32_t max_seq = 0;
    uint32_t offset = 0;
    size_t tensors_loaded = 0;
    // Optional override file (QWEN4_MTP_OVERRIDE): tensors found here win over the base model. The file is
    // copied into one shared MTLBuffer (tens of MB: page-alignment safe, ~ms).
    SafetensorsModel ov_model;
    GpuBuffer ov_buf;
    bool has_override = false;
    std::string ov_path;
    size_t overridden = 0;
    std::set<std::string> ov_used;
    bool load_override(const std::string& path, std::string* e);
    const TensorInfo* find_t(const std::string& name, bool* is_ov) {
        if (has_override) {
            if (const TensorInfo* t = ov_model.find(name)) {
                *is_ov = true;
                ov_used.insert(name);
                ++overridden;
                return t;
            }
        }
        *is_ov = false;
        return model->find(name);
    }
    TensorGpuView view_of(const TensorInfo& t, bool is_ov) {
        if (!is_ov) return ctx->tensor_view(*model, t);
        TensorGpuView v;
        if (!ov_buf.ok() || t.nbytes == 0) return v;
        const size_t off = static_cast<size_t>(t.data_offset);
        v.buf = ov_buf.buf;
        v.byte_offset = off;
        v.aligned_offset = off & ~size_t(3);
        v.byte_rem = static_cast<uint32_t>(off & size_t(3));
        v.gpu_address = ov_buf.gpu_address() + v.aligned_offset;
        v.nbytes = static_cast<size_t>(t.nbytes);
        v.ok = true;
        return v;
    }

    id<MTLComputePipelineState> pso_g1 = nil, pso_g4 = nil, pso_gemm = nil;
    id<MTLComputePipelineState> pso_hc_wn = nil, pso_hc_up_m1 = nil, pso_hc_up_m4 = nil;
    id<MTLComputePipelineState> pso_qprep = nil, pso_qiprep = nil, pso_qpool = nil, pso_qscores = nil,
                                pso_qscores_tiled = nil, pso_qtopk = nil, pso_qsdpa = nil, pso_qsdpa_m4 = nil;
    id<MTLComputePipelineState> pso_qprep_kv = nil, pso_qiprep_k = nil, pso_qsdpa_sparse8 = nil;
    bool no_cache_only = false;   // QWEN4_NO_MTP_CACHE_ONLY=1 -> full encode_step for DraftOutput::None
    bool no_sparse_gqa8 = false;  // QWEN4_NO_SPARSE_GQA8=1
    id<MTLComputePipelineState> pso_mrouter = nil, pso_mselect = nil, pso_mshgu = nil, pso_mgateup = nil,
                                pso_mdown = nil;
    id<MTLComputePipelineState> pso_embed = nil, pso_hcw = nil, pso_am1 = nil;
    id<MTLComputePipelineState> pso_rms = nil, pso_fuse = nil;
    // Step-2 specialized kernels (mtp_verify.metal): per-bit inline gemv + hc_up_mix.
    id<MTLComputePipelineState> pso_g1_q4 = nil, pso_g1_q6 = nil, pso_g1_q8 = nil;
    id<MTLComputePipelineState> pso_g4_q4 = nil, pso_g4_q5 = nil, pso_g4_q6 = nil, pso_g4_q8 = nil;
    id<MTLComputePipelineState> pso_hcup_q4 = nil, pso_hcup_q5 = nil, pso_hcup_q6 = nil, pso_hcup_q8 = nil;
    id<MTLComputePipelineState> pso_sk8_q4 = nil;
    id<MTLComputePipelineState> pso_requant_lm = nil, pso_g1_q4_g64 = nil;
    id<MTLComputePipelineState> pso_requant_lm_q3 = nil, pso_g1_q3 = nil;
    bool use_q4_lm = true;  // default 4-bit draft lm_head; QWEN4_DRAFT_LM_BITS=3 -> 3-bit
    id<MTLComputePipelineState> pso_am2_remap = nil;
    id<MTLComputePipelineState> pso_top1 = nil, pso_top2 = nil, pso_top2_sf = nil, pso_sample = nil;
    id<MTLComputePipelineState> pso_gemm_prefill = nil, pso_qsdpa_prefill = nil, pso_mrouter8 = nil;
    id<MTLComputePipelineState> pso_gemm_prefill_q0 = nil, pso_gemm_prefill_q4 = nil, pso_gemm_prefill_q5 = nil,
                                pso_gemm_prefill_q6 = nil, pso_gemm_prefill_q8 = nil;
    id<MTLComputePipelineState> pso_gemm_bf16_q0 = nil, pso_gemm_bf16_q4 = nil, pso_gemm_bf16_q5 = nil,
                                pso_gemm_bf16_q6 = nil, pso_gemm_bf16_q8 = nil;
    id<MTLComputePipelineState> pso_gemm_bf16_128_q0 = nil, pso_gemm_bf16_128_q4 = nil, pso_gemm_bf16_128_q5 = nil,
                                pso_gemm_bf16_128_q6 = nil, pso_gemm_bf16_128_q8 = nil;
    id<MTLComputePipelineState> pso_m_zero = nil, pso_m_router_bf16 = nil, pso_m_route = nil, pso_m_prefix = nil,
                                pso_m_prefix64 = nil, pso_m_scatter = nil, pso_m_gu_q4 = nil, pso_m_dn_q4 = nil,
                                pso_m_gu_bf16_q4 = nil, pso_m_dn_bf16_q4 = nil, pso_m_shsw = nil, pso_m_sh_gu_q8 = nil,
                                pso_m_sh_gu_bf16_q8 = nil, pso_m_sh_egate = nil, pso_m_red = nil;
    uint32_t draft_N = 0, remap_cut = 0, spec_count = 0;
    bool tier_auto = false, tier_pinned_full = false, using_full_trunk_lm = false;
    DraftVocabTier tier_init = DraftVocabTier::T64K;
    DraftVocabTier tier = DraftVocabTier::T64K;
    uint32_t vocab_switches = 0;
    uint8_t win[64]{};
    uint32_t win_pos = 0, win_len = 0, miss64 = 0, miss98 = 0;
    void apply_tier() {
        switch (tier) {
            case DraftVocabTier::T64K:
                draft_N = 65536u + spec_count;
                remap_cut = spec_count;
                using_full_trunk_lm = false;
                break;
            case DraftVocabTier::T98K:
                draft_N = 98304u + spec_count;
                remap_cut = spec_count;
                using_full_trunk_lm = false;
                break;
            case DraftVocabTier::TFull:
                draft_N = sh.lm_N;
                remap_cut = 0u;
                using_full_trunk_lm = !tier_pinned_full && (sh.lm_N > kBpeSpecialBase);
                break;
        }
    }
    void reset_vocab_monitor() {
        std::memset(win, 0, sizeof(win));
        win_pos = 0;
        win_len = 0;
        miss64 = 0;
        miss98 = 0;
        tier = tier_init;
        apply_tier();
    }
    GpuBuffer draft_lm_w, draft_lm_s, draft_lm_b;

    // weights
    TensorGpuView norm_emb_w, norm_hid_w;
    Proj fc_emb, fc_hid, lm_head;
    HcW attn_hc, mlp_hc, mixer;
    QsaW qsa;
    MoeHost moe{};
    Proj sh_gate_p, sh_up_p, sh_down_p;  // shared-expert 8-bit gs128 projections (prefill via qmm)

    // KV cache (own)
    GpuBuffer kc, vc, ikc, ipos, bkeys;

    // scratch
    GpuBuffer emb_out, norm_emb, norm_hid, proj_emb, proj_hid, hyper_a, hyper_b, normed, mix_down, raw_inj;
    GpuBuffer mixed, inject_w, branch, q_proj_out, k_raw, v_raw, idx_qk, Qb, idx_q, qgated, scores, selected;
    GpuBuffer m_logits, m_tkidx, m_tkw, m_uniq, m_unionw, m_nuniq, m_act, m_sact, m_sscale;
    GpuBuffer final_mixed, logits, part_val, part_idx, out_val;
    GpuBuffer top32_partial, top32_out, top32_saved;
    // grouped-MoE prefill scratch
    GpuBuffer pf_tok_e, pf_tok_w, pf_counts, pf_offsets, pf_cursor, pf_tile_e, pf_tile_m0, pf_tile_mlen;
    GpuBuffer pf_total_tiles, pf_sorted_tok, pf_tok_slot, pf_act_sorted, pf_down_sorted, pf_sh_g, pf_sh_u, pf_sh_d;

    // encode state
    bool ok = true;
    std::string enc_err;

    bool load_proj(const std::string& prefix, uint32_t K, uint32_t N, Proj* out, std::string* e);
    bool load_bf16(const std::string& name, size_t count, TensorGpuView* out, std::string* e);
    bool load_hc(const std::string& prefix, bool with_inject, HcW* out, std::string* e);
    bool moe_view(const std::string& name, const char* dtype, const std::vector<std::vector<int64_t>>& shapes,
                  uint64_t* addr, uint32_t* rem, std::string* e);
    bool load_moe(std::string* e);

    void fail(const char* what) {
        if (ok) enc_err = std::string("MtpHead dispatch failed: ") + what;
        ok = false;
    }
    void disp(Metal4Batch& batch, const char* what, id<MTLComputePipelineState> pso, std::initializer_list<uint64_t> a,
              const void* u, size_t ub, MTLSize grid, MTLSize tg) {
        if (!ok) return;
        uint64_t buf[16]{};
        if (a.size() + (u ? 1 : 0) > 16) {
            fail(what);
            return;
        }
        size_t n = 0;
        for (uint64_t x : a) buf[n++] = x;
        const bool r = u ? batch.dispatch_with_uniform(pso, buf, n, u, ub, grid, tg)
                         : batch.dispatch(pso, buf, n, grid, tg);
        if (!r) fail(what);
    }
    void disp_indirect(Metal4Batch& batch, const char* what, id<MTLComputePipelineState> pso,
                       std::initializer_list<uint64_t> a, uint64_t indirect_addr, MTLSize tg) {
        if (!ok) return;
        uint64_t buf[16]{};
        if (a.size() > 16) {
            fail(what);
            return;
        }
        size_t n = 0;
        for (uint64_t x : a) buf[n++] = x;
        if (!batch.dispatch_indirect(pso, buf, n, indirect_addr, tg)) fail(what);
    }
    void barrier(Metal4Batch& batch) {
        if (ok) batch.barrier();
    }
    // y[rows, N] = x[rows, K] * W^T. rows <= 8 -> gemv (m1 / m4); rows > 8 -> tiled GEMM.
    void qmm(Metal4Batch& batch, uint32_t rows, const Proj& p, uint64_t x, uint64_t y) {
        QmmParams q{};
        q.M = rows;
        q.K = p.K;
        q.N = p.N;
        q.bits = p.bits;
        q.gs_shift = p.gs_shift;
        q.w_rem = p.w.byte_rem;
        q.s_rem = p.s.byte_rem;
        q.b_rem = p.b.byte_rem;
        q.w_stride_u32 = p.w_stride;
        q.s_stride_u16 = p.s_stride;
        q.expert_offset_rows = 0;
        q._pad = 0;
        if (rows <= 4u) {
            const bool g64 = (p.gs_shift == 6u && (p.K % 64u) == 0u);
            id<MTLComputePipelineState> pso = (rows <= 1u) ? pso_g1 : pso_g4;
            MTLSize grid = MTLSizeMake((p.N + 3) / 4, 1, 1);
            MTLSize tg = MTLSizeMake(128, 1, 1);
            if (rows <= 1u) {
                if (p.bits == 4u) {
                    pso = pso_g1_q4;
                } else if (p.bits == 6u) {
                    pso = pso_g1_q6;
                    if (g64) grid = MTLSizeMake((p.N + 7) / 8, 1, 1);
                } else if (p.bits == 8u) {
                    pso = pso_g1_q8;
                }
            } else {
                id<MTLComputePipelineState> sp = nil;
                if (p.bits == 4u) sp = pso_g4_q4;
                else if (p.bits == 5u) sp = pso_g4_q5;
                else if (p.bits == 6u) sp = pso_g4_q6;
                else if (p.bits == 8u) sp = pso_g4_q8;
                if (g64 && p.bits == 4u && p.K >= 4096u && p.N <= 256u) {
                    pso = pso_sk8_q4;
                    grid = MTLSizeMake(p.N, 1, 1);
                    tg = MTLSizeMake(256, 1, 1);
                } else if (sp && g64) {
                    pso = sp;
                    grid = MTLSizeMake((p.N + 7) / 8, 1, 1);
                }
            }
            disp(batch, rows <= 1u ? "qmm_gemv_m1" : "qmm_gemv_m4", pso,
                 {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q, sizeof(q), grid, tg);
        } else if (rows <= 8u) {
            disp(batch, "qmm_gemv_m4", pso_g4, {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q,
                 sizeof(q), MTLSizeMake((p.N + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
        } else if (rows < 16u) {
            disp(batch, "qmm_gemm_tiled", pso_gemm, {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q,
                 sizeof(q), MTLSizeMake((p.N + 31) / 32, (rows + 31) / 32, 1), MTLSizeMake(128, 1, 1));
        } else {
            id<MTLComputePipelineState> pso = pso_gemm_prefill;
            MTLSize grid = MTLSizeMake((p.N + 63u) / 64u, (rows + 31u) / 32u, 1);
            MTLSize tg = MTLSizeMake(128, 1, 1);
            if (rows >= 128u && (p.K & 63u) == 0u && p.N >= 64u &&
                (p.bits == 0u || p.bits == 4u || p.bits == 5u || p.bits == 6u || p.bits == 8u)) {
                if (p.bits == 0u) pso = pso_gemm_bf16_128_q0;
                else if (p.bits == 4u) pso = pso_gemm_bf16_128_q4;
                else if (p.bits == 5u) pso = pso_gemm_bf16_128_q5;
                else if (p.bits == 6u) pso = pso_gemm_bf16_128_q6;
                else pso = pso_gemm_bf16_128_q8;
                grid = MTLSizeMake((rows + 127u) / 128u, (p.N + 63u) / 64u, 1);
                tg = MTLSizeMake(256, 1, 1);
            } else if (rows >= 64u && (p.K & 63u) == 0u && p.N >= 64u &&
                       (p.bits == 0u || p.bits == 4u || p.bits == 5u || p.bits == 6u || p.bits == 8u)) {
                if (p.bits == 0u) pso = pso_gemm_bf16_q0;
                else if (p.bits == 4u) pso = pso_gemm_bf16_q4;
                else if (p.bits == 5u) pso = pso_gemm_bf16_q5;
                else if (p.bits == 6u) pso = pso_gemm_bf16_q6;
                else pso = pso_gemm_bf16_q8;
                grid = MTLSizeMake((rows + 63u) / 64u, (p.N + 63u) / 64u, 1);
                tg = MTLSizeMake(128, 1, 1);
            } else if (p.bits == 0u || p.bits == 4u || p.bits == 5u || p.bits == 6u || p.bits == 8u) {
                if (p.bits == 0u) pso = pso_gemm_prefill_q0;
                else if (p.bits == 4u) pso = pso_gemm_prefill_q4;
                else if (p.bits == 5u) pso = pso_gemm_prefill_q5;
                else if (p.bits == 6u) pso = pso_gemm_prefill_q6;
                else pso = pso_gemm_prefill_q8;
                grid = MTLSizeMake((rows + 31u) / 32u, (p.N + 63u) / 64u, 1);
                tg = MTLSizeMake(128, 1, 1);
            }
            disp(batch, "qmm_gemm_prefill", pso,
                 {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q, sizeof(q), grid, tg);
        }
    }
    void enc_hc(Metal4Batch& batch, uint32_t M, const HcW& w, uint64_t in, uint64_t dummy_out, bool combine,
                uint64_t mixed_out);
    void enc_apply_write(Metal4Batch& batch, uint32_t M, uint64_t in, uint64_t out);
    void enc_qsa(Metal4Batch& batch, uint32_t M);
    void enc_qsa_cache_only(Metal4Batch& batch, uint32_t M);
    void enc_moe(Metal4Batch& batch, uint32_t M);
};

// ----------------------------------------------------------------------------------------------
// Weight loading (all 76 mtp.* tensors)
// ----------------------------------------------------------------------------------------------
bool MtpHead::Impl::load_proj(const std::string& prefix, uint32_t K, uint32_t N, Proj* out, std::string* e) {
    auto bad = [&](const std::string& m) {
        if (e) *e = prefix + ": " + m;
        return false;
    };
    bool ow = false, os = false, ob = false;
    const TensorInfo* wt = find_t(prefix + ".weight", &ow);
    const TensorInfo* st = find_t(prefix + ".scales", &os);
    const TensorInfo* bt = find_t(prefix + ".biases", &ob);
    if (!wt || !st || !bt) return bad("missing .weight/.scales/.biases");
    if (wt->shape.size() != 2 || wt->shape[0] != static_cast<int64_t>(N)) return bad("unexpected weight shape");
    const QuantInfo q = model->quant_for_module(prefix);
    if (!q.quantized()) return bad("module not quantized");
    const uint32_t bits = static_cast<uint32_t>(q.bits);
    const uint32_t gs = static_cast<uint32_t>(q.group_size);
    if (bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8) return bad("unsupported bits");
    if (gs == 0 || (gs & (gs - 1)) != 0 || (K % gs) != 0) return bad("unsupported group size");
    if (wt->dtype != "U32") return bad("weight dtype != U32");
    if ((static_cast<uint64_t>(K) * bits) % 32 != 0) return bad("K*bits not a multiple of 32");
    const uint64_t words = static_cast<uint64_t>(K) * bits / 32;
    if (static_cast<uint64_t>(wt->shape[1]) != words) return bad("weight words/row mismatch");
    if (wt->nbytes != static_cast<uint64_t>(N) * words * 4) return bad("weight nbytes mismatch");
    const std::vector<int64_t> sshape = {static_cast<int64_t>(N), static_cast<int64_t>(K / gs)};
    if (st->dtype != "BF16" || bt->dtype != "BF16" || st->shape != sshape || bt->shape != sshape)
        return bad("scales/biases dtype/shape mismatch");
    uint32_t sh_ = 0;
    while ((1u << sh_) < gs) ++sh_;
    out->K = K;
    out->N = N;
    out->bits = bits;
    out->gs_shift = sh_;
    out->w = view_of(*wt, ow);
    out->s = view_of(*st, os);
    out->b = view_of(*bt, ob);
    if (!out->w.ok || !out->s.ok || !out->b.ok) return bad("failed to wrap weight/scales/biases");
    out->w_stride = static_cast<uint32_t>(wt->shape[1]);
    out->s_stride = K >> sh_;
    tensors_loaded += 3;
    return true;
}

bool MtpHead::Impl::load_bf16(const std::string& name, size_t count, TensorGpuView* out, std::string* e) {
    bool is_ov = false;
    const TensorInfo* t = find_t(name, &is_ov);
    if (!t) {
        if (e) *e = "missing tensor " + name;
        return false;
    }
    if (t->dtype != "BF16" || t->shape.size() != 1 || static_cast<uint64_t>(t->shape[0]) != count ||
        t->nbytes != count * 2) {
        if (e) *e = "unexpected dtype/shape for " + name;
        return false;
    }
    *out = view_of(*t, is_ov);
    if (!out->ok) {
        if (e) *e = "failed to wrap " + name;
        return false;
    }
    ++tensors_loaded;
    return true;
}

bool MtpHead::Impl::load_hc(const std::string& prefix, bool with_inject, HcW* out, std::string* e) {
    if (!load_bf16(prefix + ".hc_norm.weight", kHyper, &out->norm, e)) return false;
    if (!load_proj(prefix + ".input_mix_weight_down", kHyper, 256, &out->down, e)) return false;  // [256,1024]
    if (!load_proj(prefix + ".input_mix_weight_up", 256, kHyper, &out->up, e)) return false;       // [8192,32]
    out->has_inject = with_inject;
    if (with_inject && !load_proj(prefix + ".block_inject_weight", kHyper, 4, &out->inject, e))  // [4,1024]
        return false;
    return true;
}

bool MtpHead::Impl::moe_view(const std::string& name, const char* dtype,
                             const std::vector<std::vector<int64_t>>& shapes, uint64_t* addr, uint32_t* rem,
                             std::string* e) {
    bool is_ov = false;
    const TensorInfo* ti = find_t(name, &is_ov);
    if (!ti) {
        if (e) *e = "missing tensor " + name;
        return false;
    }
    bool shape_ok = false;
    for (const auto& s : shapes) shape_ok = shape_ok || (ti->shape == s);
    if (ti->dtype != dtype || !shape_ok) {
        if (e) *e = "dtype/shape mismatch for " + name;
        return false;
    }
    const TensorGpuView v = view_of(*ti, is_ov);
    if (!v.ok) {
        if (e) *e = "failed to wrap " + name;
        return false;
    }
    *addr = v.gpu_address;
    *rem = v.byte_rem;
    ++tensors_loaded;
    return true;
}

bool MtpHead::Impl::load_moe(std::string* e) {
    std::memset(&moe, 0, sizeof(moe));
    const std::string pre = "mtp.layers.0.mlp.";
    if (!moe_view(pre + "gate.weight", "BF16", {{256, 2048}}, &moe.t[0].w, &moe.t[0].w_rem, e)) return false;
    struct Q {
        int slot;
        const char* mod;
        std::vector<int64_t> wshape;
        std::vector<std::vector<int64_t>> sshapes;  // accepted scales/biases shapes
    };
    const std::vector<Q> qs = {
        {1, "switch_mlp.gate_proj", {256, 512, 256}, {{256, 512, 32}}},
        {2, "switch_mlp.up_proj", {256, 512, 256}, {{256, 512, 32}}},
        {3, "switch_mlp.down_proj", {256, 2048, 64}, {{256, 2048, 8}}},
        {4, "shared_expert.gate_proj", {512, 512}, {{512, 16}}},
        {5, "shared_expert.up_proj", {512, 512}, {{512, 16}}},
        {6, "shared_expert.down_proj", {2048, 128}, {{2048, 4}}},
        {7, "shared_expert_gate", {1, 512}, {{1, 32}}},
    };
    for (const Q& q : qs) {
        const std::string base = pre + q.mod;
        HQT& t = moe.t[q.slot];
        if (!moe_view(base + ".weight", "U32", {q.wshape}, &t.w, &t.w_rem, e)) return false;
        if (!moe_view(base + ".scales", "BF16", q.sshapes, &t.s, &t.s_rem, e)) return false;
        if (!moe_view(base + ".biases", "BF16", q.sshapes, &t.b, &t.b_rem, e)) return false;
    }
    auto sh_proj = [&](const HQT& t, uint32_t K, uint32_t N, Proj* out) {
        out->bits = 8;
        out->gs_shift = 7;
        out->K = K;
        out->N = N;
        out->w_stride = K / 4u;
        out->s_stride = K >> 7;
        out->w.gpu_address = t.w;
        out->w.byte_rem = t.w_rem;
        out->w.ok = true;
        out->s.gpu_address = t.s;
        out->s.byte_rem = t.s_rem;
        out->s.ok = true;
        out->b.gpu_address = t.b;
        out->b.byte_rem = t.b_rem;
        out->b.ok = true;
    };
    sh_proj(moe.t[4], kHid, 512, &sh_gate_p);
    sh_proj(moe.t[5], kHid, 512, &sh_up_p);
    sh_proj(moe.t[6], 512, kHid, &sh_down_p);
    return true;
}

// Maps `path` (single .safetensors) and copies it into one shared MTLBuffer; find_t() then prefers its tensors.
bool MtpHead::Impl::load_override(const std::string& path, std::string* e) {
    std::string oe;
    if (!ov_model.open_single_file(path, &oe)) {
        *e = "MtpHead: QWEN4_MTP_OVERRIDE " + path + ": " + oe;
        return false;
    }
    const ShardInfo& si = ov_model.shards()[0];
    ov_buf = ctx->alloc_buffer(si.size);
    if (!ov_buf.ok()) {
        *e = "MtpHead: override buffer alloc failed (" + std::to_string(si.size) + " bytes)";
        return false;
    }
    std::memcpy(ov_buf.data(), si.base, si.size);
    ctx->commit_residency();
    has_override = true;
    ov_path = path;
    return true;
}

// ----------------------------------------------------------------------------------------------
// MtpHead public API
// ----------------------------------------------------------------------------------------------
MtpHead::MtpHead() : p_(new Impl()) {}
MtpHead::~MtpHead() = default;

bool MtpHead::init(MetalCtx& ctx, const SafetensorsModel& model, const MtpSharedWeights& shared,
                   uint32_t max_seq_len, std::string* err) {
    Impl& I = *p_;
    std::string local;
    std::string* e = err ? err : &local;
    if (max_seq_len == 0 || (max_seq_len % 4) != 0) {
        *e = "MtpHead: max_seq_len must be a positive multiple of 4";
        return false;
    }
    if (!shared.emb_w.ok || !shared.emb_s.ok || !shared.emb_b.ok || !shared.lm_w.ok || !shared.lm_s.ok ||
        !shared.lm_b.ok) {
        *e = "MtpHead: shared embedding/lm_head views not valid";
        return false;
    }
    I.ctx = &ctx;
    I.model = &model;
    I.sh = shared;
    I.max_seq = max_seq_len;
    I.offset = 0;
    I.tensors_loaded = 0;
    I.has_override = false;
    I.overridden = 0;
    I.ov_used.clear();
    I.ov_path.clear();
    I.ov_buf = GpuBuffer{};
    I.ov_model.close();
    if (const char* ov_env = std::getenv("QWEN4_MTP_OVERRIDE"); ov_env && *ov_env) {
        if (!I.load_override(ov_env, e)) return false;
    }
    const char* env_bits = std::getenv("QWEN4_DRAFT_LM_BITS");
    I.use_q4_lm = !(env_bits && std::strcmp(env_bits, "3") == 0);
    auto P = [&](const char* file, const char* fn) { return ctx.pipeline(file, fn, e); };
    I.pso_g1 = P("qmm.metal", "qmm_gemv_m1");
    I.pso_g4 = P("qmm.metal", "qmm_gemv_m4");
    I.pso_gemm = P("qmm.metal", "qmm_gemm_tiled");
    I.pso_hc_wn = P("hc_norm.metal", "hc_write_norm");
    I.pso_qprep = P("qsa.metal", "qsa_prep_qkv_rope");
    I.pso_qiprep = P("qsa.metal", "qsa_indexer_prep");
    I.pso_qpool = P("qsa.metal", "qsa_indexer_pool_blocks");
    I.pso_qscores = P("qsa.metal", "qsa_indexer_scores");
    I.pso_qtopk = P("qsa.metal", "qsa_indexer_topk");
    I.pso_qsdpa = P("qsa.metal", "qsa_sdpa_gated");
    I.pso_mrouter = P("mtp_verify.metal", "moe_router_logits_m4");
    I.pso_mselect = P("moe.metal", "moe_select_union");
    I.pso_mshgu = P("mtp_verify.metal", "moe_shared_gate_up_q8_m4");
    I.pso_mgateup = P("mtp_verify.metal", "moe_gate_up_swiglu_q4_m14");
    I.pso_mdown = P("mtp_verify.metal", "moe_down_fused_q4_m14");
    I.pso_hc_up_m4 = P("mtp_verify.metal", "hc_up_mix_m4");
    I.pso_embed = P("sampler.metal", "embed_lookup_q8_batch");
    I.pso_hcw = P("sampler.metal", "hc_apply_write");
    I.pso_am1 = P("sampler.metal", "argmax_stage1");
    I.pso_hc_up_m1 = P("sampler.metal", "hc_up_mix_m1");
    I.pso_rms = P("ple.metal", "mtp_rmsnorm_1p");
    I.pso_fuse = P("ple.metal", "mtp_fuse_add");
    I.pso_g1_q4 = P("mtp_verify.metal", "qmm_gemv_q4_m1");
    I.pso_g1_q6 = P("mtp_verify.metal", "qmm_gemv_q6_m1");
    I.pso_g1_q8 = P("mtp_verify.metal", "qmm_gemv_q8_m1");
    I.pso_g4_q4 = P("mtp_verify.metal", "qmm_gemv_q4_m4");
    I.pso_g4_q5 = P("mtp_verify.metal", "qmm_gemv_q5_m4");
    I.pso_g4_q6 = P("mtp_verify.metal", "qmm_gemv_q6_m4");
    I.pso_g4_q8 = P("mtp_verify.metal", "qmm_gemv_q8_m4");
    I.pso_sk8_q4 = P("mtp_verify.metal", "qmm_splitk8_q4_m4");
    I.pso_hcup_q4 = P("mtp_verify.metal", "hc_up_mix_q4_m4");
    I.pso_hcup_q5 = P("mtp_verify.metal", "hc_up_mix_q5_m4");
    I.pso_hcup_q6 = P("mtp_verify.metal", "hc_up_mix_q6_m4");
    I.pso_hcup_q8 = P("mtp_verify.metal", "hc_up_mix_q8_m4");
    I.pso_requant_lm = P("mtp_verify.metal", "requant_lm_q6_to_q4");
    I.pso_am2_remap = P("mtp_verify.metal", "argmax_stage2_remap");
    I.pso_top1 = P("mtp_verify.metal", "topk32_remap_stage1");
    I.pso_top2 = P("mtp_verify.metal", "topk32_remap_stage2");
    I.pso_top2_sf = P("mtp_verify.metal", "topk32_specfirst_stage2");
    I.pso_sample = P("mtp_verify.metal", "sample_top32_gpu");
    if (!I.pso_top1 || !I.pso_top2 || !I.pso_top2_sf || !I.pso_sample) return false;
    I.pso_g1_q4_g64 = P("mtp_verify.metal", "qmm_gemv_q4_m1_g64");
    I.pso_requant_lm_q3 = P("mtp_verify.metal", "requant_lm_q6_to_q3");
    I.pso_g1_q3 = P("mtp_verify.metal", "qmm_gemv_q3_m1");
    I.pso_gemm_prefill = P("moe_prefill_fp32.metal", "qmm_gemm_prefill");
    I.pso_gemm_prefill_q0 = P("moe_prefill_fp32.metal", "qmm_gemm_prefill_q0");
    I.pso_gemm_prefill_q4 = P("moe_prefill_fp32.metal", "qmm_gemm_prefill_q4");
    I.pso_gemm_prefill_q5 = P("moe_prefill_fp32.metal", "qmm_gemm_prefill_q5");
    I.pso_gemm_prefill_q6 = P("moe_prefill_fp32.metal", "qmm_gemm_prefill_q6");
    I.pso_gemm_prefill_q8 = P("moe_prefill_fp32.metal", "qmm_gemm_prefill_q8");
    I.pso_gemm_bf16_q0 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q0");
    I.pso_gemm_bf16_q4 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q4");
    I.pso_gemm_bf16_q5 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q5");
    I.pso_gemm_bf16_q6 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q6");
    I.pso_gemm_bf16_q8 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q8");
    I.pso_gemm_bf16_128_q0 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q0");
    I.pso_gemm_bf16_128_q4 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q4");
    I.pso_gemm_bf16_128_q5 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q5");
    I.pso_gemm_bf16_128_q6 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q6");
    I.pso_gemm_bf16_128_q8 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q8");
    I.pso_qsdpa_prefill = P("moe_prefill_seq.metal", "qsa_sdpa_prefill");
    I.pso_mrouter8 = P("moe.metal", "moe_router_logits");
    I.pso_m_zero = P("moe_prefill_moe.metal", "moe_prefill_zero");
    I.pso_m_router_bf16 = P("moe_prefill_moe.metal", "moe_prefill_router_bf16");
    I.pso_m_route = P("moe_prefill_moe.metal", "moe_prefill_route_count");
    I.pso_m_prefix = P("moe_prefill_moe.metal", "moe_prefill_prefix_tiles");
    I.pso_m_prefix64 = P("moe_prefill_moe.metal", "moe_prefill_prefix_tiles_64");
    I.pso_m_scatter = P("moe_prefill_moe.metal", "moe_prefill_scatter");
    I.pso_m_gu_q4 = P("moe_prefill_fp32.metal", "moe_prefill_gate_up_swiglu_q4");
    I.pso_m_dn_q4 = P("moe_prefill_fp32.metal", "moe_prefill_down_q4");
    I.pso_m_gu_bf16_q4 = P("moe_prefill_moe.metal", "moe_prefill_gate_up_swiglu_bf16_q4");
    I.pso_m_dn_bf16_q4 = P("moe_prefill_moe.metal", "moe_prefill_down_bf16_q4");
    I.pso_m_shsw = P("moe_prefill_moe.metal", "moe_prefill_shared_swiglu");
    I.pso_m_sh_gu_q8 = P("moe_prefill_fp32.metal", "moe_prefill_sh_gate_up_swiglu_q8");
    I.pso_m_sh_gu_bf16_q8 = P("moe_prefill_moe.metal", "moe_prefill_sh_gate_up_swiglu_bf16_q8");
    I.pso_m_sh_egate = P("moe_prefill_moe.metal", "moe_prefill_sh_egate");
    I.pso_m_red = P("moe_prefill_moe.metal", "moe_prefill_reduce_shared");
    I.pso_qsdpa_m4 = P("qsa.metal", "qsa_sdpa_gated_m4");
    I.pso_qscores_tiled = P("qsa.metal", "qsa_indexer_scores_tiled");
    I.pso_qprep_kv = P("qsa.metal", "qsa_prep_kv_rope");
    I.pso_qiprep_k = P("qsa.metal", "qsa_indexer_prep_k");
    I.pso_qsdpa_sparse8 = P("qsa.metal", "qsa_sdpa_sparse_gqa8");
    {
        auto env_true = [](const char* k) {
            const char* v = std::getenv(k);
            return v && v[0] && std::strcmp(v, "0") != 0;
        };
        I.no_cache_only = env_true("QWEN4_NO_MTP_CACHE_ONLY");
        I.no_sparse_gqa8 = env_true("QWEN4_NO_SPARSE_GQA8");
    }
    if (!I.pso_qsdpa_m4 || !I.pso_qscores_tiled || !I.pso_qprep_kv || !I.pso_qiprep_k || !I.pso_qsdpa_sparse8)
        return false;
    if (!I.pso_g1 || !I.pso_g4 || !I.pso_gemm || !I.pso_hc_wn || !I.pso_qprep || !I.pso_qiprep || !I.pso_qpool ||
        !I.pso_qscores || !I.pso_qtopk || !I.pso_qsdpa || !I.pso_mrouter || !I.pso_mselect || !I.pso_mshgu ||
        !I.pso_mgateup || !I.pso_mdown || !I.pso_hc_up_m4 || !I.pso_embed || !I.pso_hcw || !I.pso_am1 ||
        !I.pso_hc_up_m1 || !I.pso_rms || !I.pso_fuse) {
        if (e->empty()) *e = "MtpHead: pipeline creation failed";
        return false;
    }
    if (!I.pso_g1_q4 || !I.pso_g1_q6 || !I.pso_g1_q8 || !I.pso_g4_q4 || !I.pso_g4_q5 || !I.pso_g4_q6 ||
        !I.pso_g4_q8 || !I.pso_hcup_q4 || !I.pso_hcup_q5 || !I.pso_hcup_q6 || !I.pso_hcup_q8 || !I.pso_sk8_q4 ||
        !I.pso_requant_lm || !I.pso_g1_q4_g64 || !I.pso_requant_lm_q3 || !I.pso_g1_q3 || !I.pso_am2_remap) {
        if (e->empty()) *e = "MtpHead: specialized pipeline creation failed";
        return false;
    }
    if (!I.pso_gemm_prefill || !I.pso_gemm_prefill_q0 || !I.pso_gemm_prefill_q4 || !I.pso_gemm_prefill_q5 ||
        !I.pso_gemm_prefill_q6 || !I.pso_gemm_prefill_q8 || !I.pso_gemm_bf16_q0 || !I.pso_gemm_bf16_q4 ||
        !I.pso_gemm_bf16_q5 || !I.pso_gemm_bf16_q6 || !I.pso_gemm_bf16_q8 || !I.pso_gemm_bf16_128_q0 ||
        !I.pso_gemm_bf16_128_q4 || !I.pso_gemm_bf16_128_q5 || !I.pso_gemm_bf16_128_q6 ||
        !I.pso_gemm_bf16_128_q8 || !I.pso_qsdpa_prefill ||
        !I.pso_mrouter8 || !I.pso_m_zero || !I.pso_m_router_bf16 || !I.pso_m_route ||
        !I.pso_m_prefix || !I.pso_m_prefix64 || !I.pso_m_scatter || !I.pso_m_gu_q4 || !I.pso_m_dn_q4 ||
        !I.pso_m_gu_bf16_q4 || !I.pso_m_dn_bf16_q4 || !I.pso_m_shsw || !I.pso_m_sh_gu_q8 ||
        !I.pso_m_sh_gu_bf16_q8 || !I.pso_m_sh_egate || !I.pso_m_red) {
        if (e->empty()) *e = "MtpHead: prefill pipeline creation failed";
        return false;
    }

    // ---- 1. pre-FC norms and projections ----
    if (!I.load_bf16("mtp.pre_fc_norm_embedding.weight", kHid, &I.norm_emb_w, e)) return false;
    if (!I.load_bf16("mtp.pre_fc_norm_hidden.weight", kHyper, &I.norm_hid_w, e)) return false;
    if (!I.load_proj("mtp.fc_embedding", kHid, kHid, &I.fc_emb, e)) return false;
    if (!I.load_proj("mtp.fc_hidden", kHid, kHid, &I.fc_hid, e)) return false;
    // ---- 2. attention HyperConnection ----
    if (!I.load_hc("mtp.layers.0.attn_hyper_connection", true, &I.attn_hc, e)) return false;
    // ---- 3. self attention (QSA) ----
    {
        const std::string a = "mtp.layers.0.self_attn";
        QsaW& Q = I.qsa;
        if (!I.load_proj(a + ".q_proj", kHid, kQsaHq * kQsaD * 2, &Q.q, e)) return false;  // [8192,256]
        if (!I.load_proj(a + ".k_proj", kHid, 2 * kQsaD, &Q.k, e)) return false;           // [512,256]
        if (!I.load_proj(a + ".v_proj", kHid, 2 * kQsaD, &Q.v, e)) return false;           // [512,256]
        if (!I.load_proj(a + ".o_proj", kQsaHq * kQsaD, kHid, &Q.o, e)) return false;      // [2048,512]
        if (!I.load_proj(a + ".indexer.index_qk_proj", kHid, 5 * kIdxD, &Q.qk, e)) return false;  // [640,256]
        if (!I.load_bf16(a + ".q_norm.weight", kQsaD, &Q.qn, e)) return false;
        if (!I.load_bf16(a + ".k_norm.weight", kQsaD, &Q.kn, e)) return false;
        if (!I.load_bf16(a + ".indexer.q_layernorm.weight", kIdxD, &Q.iqn, e)) return false;
        if (!I.load_bf16(a + ".indexer.k_layernorm.weight", kIdxD, &Q.ikn, e)) return false;
    }
    // ---- 4. MLP HyperConnection + 5. MoE ----
    if (!I.load_hc("mtp.layers.0.mlp_hyper_connection", true, &I.mlp_hc, e)) return false;
    if (!I.load_moe(e)) return false;
    // ---- 6. final mixer ----
    if (!I.load_hc("mtp.hyper_connection_mixer", false, &I.mixer, e)) return false;

    if (I.tensors_loaded != kExpectedTensors) {
        *e = "MtpHead: loaded " + std::to_string(I.tensors_loaded) + " mtp.* tensors, expected " +
             std::to_string(kExpectedTensors);
        return false;
    }
    if (I.has_override) {
        size_t unused = 0;
        for (const TensorInfo& t : I.ov_model.tensors()) {
            if (!I.ov_used.count(t.name)) {
                if (unused++ < 8)
                    std::fprintf(stderr, "[mtp] WARNING: override tensor not consumed (ignored): %s\n", t.name.c_str());
            }
        }
        std::fprintf(stderr, "[mtp] loaded override %s: %zu tensors overridden (%zu ignored)\n", I.ov_path.c_str(),
                     I.ov_used.size(), unused);
    }

    // ---- lm_head Proj from shared views ----
    I.lm_head.bits = shared.lm_bits;
    I.lm_head.gs_shift = shared.lm_gs_shift;
    I.lm_head.K = kHid;
    I.lm_head.N = shared.lm_N;
    I.lm_head.w_stride = shared.lm_w_stride;
    I.lm_head.s_stride = shared.lm_s_stride;
    I.lm_head.w = shared.lm_w;
    I.lm_head.s = shared.lm_s;
    I.lm_head.b = shared.lm_b;

    // ---- draft-only low-bit (group 64) lm_head (requantized once from the exact 6-bit weights; main engine untouched) ----
    // BPE-frequency shortlist with specials FIRST: rows [0, spec_count) hold [kBpeSpecialBase, lm_N),
    // followed by BPE [0, max_cut). Packing specials first lets T64K and T98K share one 98K buffer,
    // while dynamic TFull escalation falls back to zero-copy trunk I.lm_head (`pso_g1_q6`).
    I.spec_count = (shared.lm_N > kBpeSpecialBase) ? (shared.lm_N - kBpeSpecialBase) : 0u;
    uint32_t alloc_draft_N = shared.lm_N;
    uint32_t alloc_pad = 0u;
    {
        const char* env_v = std::getenv("QWEN4_DRAFT_VOCAB");
        if (shared.lm_N <= kBpeSpecialBase || (env_v && std::strcmp(env_v, "full") == 0)) {
            I.tier_auto = false;
            I.tier_pinned_full = true;
            I.tier_init = DraftVocabTier::TFull;
            alloc_draft_N = shared.lm_N;
            alloc_pad = 0u;
        } else if (env_v && std::strcmp(env_v, "64k") == 0) {
            I.tier_auto = false;
            I.tier_pinned_full = false;
            I.tier_init = DraftVocabTier::T64K;
            alloc_draft_N = 65536u + I.spec_count;
            alloc_pad = I.spec_count;
        } else if (env_v && std::strcmp(env_v, "98k") == 0) {
            I.tier_auto = false;
            I.tier_pinned_full = false;
            I.tier_init = DraftVocabTier::T98K;
            alloc_draft_N = 98304u + I.spec_count;
            alloc_pad = I.spec_count;
        } else {
            I.tier_auto = true;
            I.tier_pinned_full = false;
            I.tier_init = (env_v && std::strcmp(env_v, "auto64") == 0) ? DraftVocabTier::T64K : DraftVocabTier::T98K;
            alloc_draft_N = 98304u + I.spec_count;
            alloc_pad = I.spec_count;
        }
        I.tier = I.tier_init;
        I.apply_tier();
    }
    if (shared.lm_bits != 6u || shared.lm_gs_shift != 6u || I.lm_head.K != 2048u) {
        *e = "MtpHead: draft lm_head requant requires 6-bit, group 64, K == 2048";
        return false;
    }
    {
        const size_t w_bytes = static_cast<size_t>(alloc_draft_N) * (I.use_q4_lm ? 256u : 192u) * 4u;
        I.draft_lm_w = ctx.alloc_buffer(w_bytes);
        I.draft_lm_s = ctx.alloc_buffer(static_cast<size_t>(alloc_draft_N) * 32 * 2);
        I.draft_lm_b = ctx.alloc_buffer(static_cast<size_t>(alloc_draft_N) * 32 * 2);
    }
    if (!I.draft_lm_w.ok() || !I.draft_lm_s.ok() || !I.draft_lm_b.ok()) {
        *e = "MtpHead: draft lm_head alloc failed";
        return false;
    }
    {
        RequantLmParams rp{};
        rp.N = alloc_draft_N;
        rp.K = I.lm_head.K;
        rp.w_rem = shared.lm_w.byte_rem;
        rp.s_rem = shared.lm_s.byte_rem;
        rp.b_rem = shared.lm_b.byte_rem;
        rp.w_stride_u32 = shared.lm_w_stride;
        rp.s_stride_u16 = shared.lm_s_stride;
        rp.pad = alloc_pad;
        Metal4Batch req_batch;
        if (!req_batch.init(&ctx, 4096, e)) return false;
        if (!req_batch.begin(e)) return false;
        I.ok = true;
        I.enc_err.clear();
        I.disp(req_batch, I.use_q4_lm ? "requant_lm_q6_to_q4" : "requant_lm_q6_to_q3",
               I.use_q4_lm ? I.pso_requant_lm : I.pso_requant_lm_q3,
               {shared.lm_w.gpu_address, shared.lm_s.gpu_address, shared.lm_b.gpu_address, A(I.draft_lm_w),
                A(I.draft_lm_s), A(I.draft_lm_b)},
               &rp, sizeof(rp), MTLSizeMake((static_cast<size_t>(alloc_draft_N) * 32u + 255u) / 256u, 1, 1),
               MTLSizeMake(256, 1, 1));
        if (!I.ok) {
            *e = I.enc_err;
            return false;
        }
        if (!req_batch.end_and_wait(nullptr, e)) return false;
    }

    // ---- own QSA KV cache ----
    const size_t S = max_seq_len;
    I.kc = ctx.alloc_buffer(2 * S * kQsaD * 2);  // FP16 KV cache
    I.vc = ctx.alloc_buffer(2 * S * kQsaD * 2);
    I.ikc = ctx.alloc_buffer(S * kIdxD * 2);  // FP16
    I.ipos = ctx.alloc_buffer(S * 4);
    I.bkeys = ctx.alloc_buffer((S / 4 + 1) * kIdxD * 2);  // FP16
    if (!I.kc.ok() || !I.vc.ok() || !I.ikc.ok() || !I.ipos.ok() || !I.bkeys.ok()) {
        *e = "MtpHead: KV cache alloc failed";
        return false;
    }

    // ---- scratch ----
    bool all_ok = true;
    auto fb = [&](GpuBuffer& b, size_t floats) {
        b = ctx.alloc_buffer(floats * 4);
        all_ok = all_ok && b.ok();
    };
    fb(I.emb_out, kMaxM * kHid);
    fb(I.norm_emb, kMaxM * kHid);
    fb(I.norm_hid, kMaxM * kHyper);
    fb(I.proj_emb, kMaxM * kHid);
    fb(I.proj_hid, kMaxM * kHyper);
    fb(I.hyper_a, kMaxM * kHyper);
    fb(I.hyper_b, kMaxM * kHyper);
    fb(I.normed, kMaxM * kHyper);
    fb(I.mix_down, kMaxM * 256);
    fb(I.raw_inj, kMaxM * 4);
    fb(I.mixed, kMaxM * kHid);
    fb(I.inject_w, kMaxM * 4);
    fb(I.branch, kMaxM * kHid);
    fb(I.q_proj_out, kMaxM * kQsaHq * 512);
    fb(I.k_raw, kMaxM * 512);
    fb(I.v_raw, kMaxM * 512);
    fb(I.idx_qk, kMaxM * 5 * kIdxD);
    fb(I.Qb, kMaxM * kQsaHq * kQsaD);
    fb(I.idx_q, kMaxM * 4 * kIdxD);
    fb(I.qgated, kMaxM * kQsaHq * kQsaD);
    fb(I.scores, static_cast<size_t>(kMaxM) * (max_seq_len / 4));
    fb(I.selected, kMaxM * kTopk);
    fb(I.m_logits, static_cast<size_t>(kMaxM) * 256);
    fb(I.m_tkidx, kMoeMaxM * 8);
    fb(I.m_tkw, kMoeMaxM * 8);
    fb(I.m_uniq, 64);
    fb(I.m_unionw, 64 * 8);
    fb(I.m_nuniq, 4);
    fb(I.m_act, 64ull * kMoeMaxM * 512);
    fb(I.m_sact, static_cast<size_t>(kMaxM) * 512);
    fb(I.m_sscale, kMaxM);
    fb(I.final_mixed, kHid);
    fb(I.logits, shared.lm_N);  // allocate full vocab so dynamic tier escalation to TFull is bounded
    I.top32_partial = ctx.alloc_buffer(top32_parts(shared.lm_N) * kTop32PartialStride * sizeof(TopKItem));
    I.top32_out = ctx.alloc_buffer(kTop32 * sizeof(TopKItem));
    I.top32_saved = ctx.alloc_buffer(8 * kTop32 * sizeof(TopKItem));  // one slot per draft step (K <= 5)
    all_ok = all_ok && I.top32_partial.ok() && I.top32_out.ok() && I.top32_saved.ok();
    fb(I.part_val, 256);
    fb(I.part_idx, 256);
    fb(I.out_val, 4);
    fb(I.pf_tok_e, static_cast<size_t>(kMaxM) * 8);
    fb(I.pf_tok_w, static_cast<size_t>(kMaxM) * 8);
    fb(I.pf_counts, 256);
    fb(I.pf_offsets, 260);
    fb(I.pf_cursor, 256);
    fb(I.pf_tile_e, kPfMaxTiles);
    fb(I.pf_tile_m0, kPfMaxTiles);
    fb(I.pf_tile_mlen, kPfMaxTiles);
    fb(I.pf_total_tiles, 8);
    fb(I.pf_sorted_tok, kPfRows);
    fb(I.pf_tok_slot, static_cast<size_t>(kMaxM) * 8);
    fb(I.pf_act_sorted, static_cast<size_t>(kPfRows) * 512);
    fb(I.pf_down_sorted, static_cast<size_t>(kPfRows) * kHid);
    fb(I.pf_sh_g, static_cast<size_t>(kMaxM) * 512);
    fb(I.pf_sh_u, static_cast<size_t>(kMaxM) * 512);
    fb(I.pf_sh_d, static_cast<size_t>(kMaxM) * kHid);
    if (!all_ok) {
        *e = "MtpHead: scratch buffer alloc failed";
        return false;
    }
    reset();
    return true;
}

void MtpHead::reset() {
    p_->offset = 0;
    p_->vocab_switches = 0;
    p_->reset_vocab_monitor();
}
uint32_t MtpHead::offset() const { return p_->offset; }
void MtpHead::set_offset(uint32_t off) { p_->offset = off; }
void MtpHead::reset_vocab_monitor() { p_->reset_vocab_monitor(); }
uint32_t MtpHead::active_draft_vocab() const { return p_->draft_N; }
uint32_t MtpHead::vocab_switches() const { return p_->vocab_switches; }
DraftLmView MtpHead::draft_lm_view() const {
    const Impl& I = *p_;
    DraftLmView v{};
    if (!I.ctx) return v;
    v.spec_base = kBpeSpecialBase;
    v.N = I.draft_N;
    v.remap_cut = I.remap_cut;
    v.gs_shift = 6u;
    if (I.using_full_trunk_lm) {
        v.w = I.lm_head.w;
        v.s = I.lm_head.s;
        v.b = I.lm_head.b;
        v.bits = I.lm_head.bits;
        v.gs_shift = I.lm_head.gs_shift;
        v.w_stride = I.lm_head.w_stride;
        v.s_stride = I.lm_head.s_stride;
    } else {
        auto view_of = [](const GpuBuffer& buf) {
            TensorGpuView tv{};
            tv.buf = buf.buf;
            tv.gpu_address = buf.gpu_address();
            tv.byte_rem = 0;
            tv.nbytes = buf.size;
            tv.ok = buf.ok();
            return tv;
        };
        v.w = view_of(I.draft_lm_w);
        v.s = view_of(I.draft_lm_s);
        v.b = view_of(I.draft_lm_b);
        v.bits = I.use_q4_lm ? 4u : 3u;
        v.w_stride = I.use_q4_lm ? 256u : 192u;
        v.s_stride = 32u;
    }
    return v;
}

void MtpHead::observe_tokens(const int32_t* toks, size_t n) {
    Impl& I = *p_;
    if (!toks || n == 0 || !I.tier_auto) return;
    for (size_t i = 0; i < n; ++i) {
        const int32_t t = toks[i];
        if (t < 0 || static_cast<uint32_t>(t) >= I.sh.lm_N) continue;
        const uint32_t u = static_cast<uint32_t>(t);
        const uint8_t f = (u < kBpeSpecialBase) ? static_cast<uint8_t>((u >= 65536u ? 1u : 0u) | (u >= 98304u ? 2u : 0u)) : 0u;
        if (I.win_len == 64u) {
            const uint8_t old = I.win[I.win_pos];
            I.miss64 -= (old & 1u);
            I.miss98 -= ((old >> 1) & 1u);
        } else {
            ++I.win_len;
        }
        I.win[I.win_pos] = f;
        I.win_pos = (I.win_pos + 1u) & 63u;
        I.miss64 += (f & 1u);
        I.miss98 += ((f >> 1) & 1u);
        const DraftVocabTier prev = I.tier;
        if (I.tier == DraftVocabTier::T64K) {
            if (I.miss98 >= 6u) I.tier = DraftVocabTier::TFull;
            else if (I.win_len >= 16u && I.miss64 >= 3u) I.tier = DraftVocabTier::T98K;
        } else if (I.tier == DraftVocabTier::T98K) {
            if (I.miss98 >= 6u) I.tier = DraftVocabTier::TFull;
            else if (I.tier_init == DraftVocabTier::T64K && I.win_len == 64u && I.miss64 == 0u) I.tier = DraftVocabTier::T64K;
        } else {
            if (I.tier_init == DraftVocabTier::T64K && I.win_len == 64u && I.miss64 == 0u) I.tier = DraftVocabTier::T64K;
            else if (I.win_len == 64u && I.miss98 <= 1u) I.tier = DraftVocabTier::T98K;
        }
        if (I.tier != prev) {
            ++I.vocab_switches;
            I.apply_tier();
        }
    }
}

MtpHead::VocabMonitorState MtpHead::save_vocab_monitor() const {
    const Impl& I = *p_;
    VocabMonitorState st;
    st.tier = I.tier;
    st.vocab_switches = I.vocab_switches;
    std::memcpy(st.win, I.win, sizeof(st.win));
    st.win_pos = I.win_pos;
    st.win_len = I.win_len;
    st.miss64 = I.miss64;
    st.miss98 = I.miss98;
    return st;
}

void MtpHead::restore_vocab_monitor(const VocabMonitorState& st) {
    Impl& I = *p_;
    I.tier = st.tier;
    I.vocab_switches = st.vocab_switches;
    std::memcpy(I.win, st.win, sizeof(I.win));
    I.win_pos = st.win_pos;
    I.win_len = st.win_len;
    I.miss64 = st.miss64;
    I.miss98 = st.miss98;
    I.apply_tier();
}

SparseDist MtpHead::read_sparse_distribution(const SamplingParams& sp) const {
    return build_sparse_distribution(static_cast<const TopKItem*>(p_->top32_out.data()), kTop32, sp, p_->sh.lm_N);
}

void MtpHead::read_top32_raw(int32_t* ids, float* vals) const {
    const TopKItem* it = static_cast<const TopKItem*>(p_->top32_out.data());
    for (uint32_t i = 0; i < kTop32; ++i) {
        ids[i] = it[i].idx == UINT32_MAX ? -1 : static_cast<int32_t>(it[i].idx);
        vals[i] = it[i].val;
    }
}

CandidateDist MtpHead::read_full_distribution(const SamplingParams& sp) const {
    auto dist = build_distribution(static_cast<const float*>(p_->logits.data()), p_->draft_N, sp);
    if (p_->remap_cut != 0u) {
        for (Candidate& c : dist.items) {
            const uint32_t u = static_cast<uint32_t>(c.id);
            c.id = (u < p_->remap_cut) ? static_cast<int32_t>(kBpeSpecialBase + u) : static_cast<int32_t>(u - p_->remap_cut);
        }
    }
    return dist;
}

bool MtpHead::save_state(MtpStateSnapshot* out, std::string* err) const {
    const Impl& I = *p_;
    if (!out || !I.ctx) {
        if (err) *err = "MtpHead::save_state: null output or not initialized";
        return false;
    }
    const size_t n = I.offset;
    if (n > I.max_seq) {
        if (err) *err = "MtpHead::save_state: offset exceeds max_seq";
        return false;
    }
    const size_t nb = n / 4;
    out->offset = I.offset;
    out->kc.resize(n * kQsaD);  // FP16 bits packed 2-per-float
    out->vc.resize(n * kQsaD);
    out->ikc.resize(n * kIdxD);
    out->bkeys.resize(nb * kIdxD);
    const uint16_t* kc = static_cast<const uint16_t*>(I.kc.data());
    const uint16_t* vc = static_cast<const uint16_t*>(I.vc.data());
    const uint16_t* ik = static_cast<const uint16_t*>(I.ikc.data());
    const uint16_t* bk = static_cast<const uint16_t*>(I.bkeys.data());
    uint16_t* ok_ = reinterpret_cast<uint16_t*>(out->kc.data());
    uint16_t* ov_ = reinterpret_cast<uint16_t*>(out->vc.data());
    for (size_t h = 0; h < 2; ++h) {
        if (n) {
            std::memcpy(ok_ + h * n * kQsaD, kc + h * I.max_seq * kQsaD, n * kQsaD * 2);
            std::memcpy(ov_ + h * n * kQsaD, vc + h * I.max_seq * kQsaD, n * kQsaD * 2);
        }
    }
    if (n) std::memcpy(out->ikc.data(), ik, n * kIdxD * sizeof(uint16_t));
    if (nb) std::memcpy(out->bkeys.data(), bk, nb * kIdxD * sizeof(uint16_t));
    return true;
}

bool MtpHead::restore_state(const MtpStateSnapshot& st, std::string* err) {
    Impl& I = *p_;
    auto bad = [&](const char* m) {
        if (err) *err = m;
        return false;
    };
    if (!I.ctx) return bad("MtpHead::restore_state: not initialized");
    const size_t n = st.offset;
    const size_t nb = n / 4;
    if (n > I.max_seq) return bad("MtpHead::restore_state: snapshot offset exceeds max_seq");
    // FP16 KV: snapshot kc/vc hold raw half bits packed into floats (2 halves per float) => n*kQsaD floats per tensor.
    if (st.kc.size() != n * kQsaD || st.vc.size() != n * kQsaD || st.ikc.size() != n * kIdxD ||
        st.bkeys.size() != nb * kIdxD)
        return bad("MtpHead::restore_state: snapshot size mismatch");
    uint16_t* kc = static_cast<uint16_t*>(I.kc.data());
    uint16_t* vc = static_cast<uint16_t*>(I.vc.data());
    uint16_t* ik = static_cast<uint16_t*>(I.ikc.data());
    uint16_t* bk = static_cast<uint16_t*>(I.bkeys.data());
    int32_t* ip = static_cast<int32_t*>(I.ipos.data());
    const uint16_t* sk = reinterpret_cast<const uint16_t*>(st.kc.data());
    const uint16_t* sv = reinterpret_cast<const uint16_t*>(st.vc.data());
    for (size_t h = 0; h < 2; ++h) {
        if (n) {
            std::memcpy(kc + h * I.max_seq * kQsaD, sk + h * n * kQsaD, n * kQsaD * 2);
            std::memcpy(vc + h * I.max_seq * kQsaD, sv + h * n * kQsaD, n * kQsaD * 2);
        }
    }
    if (n) std::memcpy(ik, st.ikc.data(), n * kIdxD * sizeof(uint16_t));
    if (nb) std::memcpy(bk, st.bkeys.data(), nb * kIdxD * sizeof(uint16_t));
    for (size_t i = 0; i < n; ++i) ip[i] = static_cast<int32_t>(i);  // ipos[i] == i by construction
    I.offset = st.offset;
    return true;
}

// ----------------------------------------------------------------------------------------------
// Encoders
// ----------------------------------------------------------------------------------------------
// write=false variant of the HyperConnection front half: normed -> down/inject -> up-mix -> mixed (+inject_w).
void MtpHead::Impl::enc_hc(Metal4Batch& batch, uint32_t M, const HcW& w, uint64_t in, uint64_t dummy_out,
                           bool combine, uint64_t mixed_out) {
    HcParams hp{M, 0u, combine ? 1u : 0u, w.norm.byte_rem};
    disp(batch, "hc_write_norm", pso_hc_wn, {in, A(branch), A(inject_w), w.norm.gpu_address, dummy_out, A(normed)}, &hp,
         sizeof(hp), MTLSizeMake(M * 4, 1, 1), MTLSizeMake(256, 1, 1));
    barrier(batch);
    qmm(batch, M, w.down, A(normed), A(mix_down));
    if (combine) qmm(batch, M, w.inject, A(normed), A(raw_inj));
    barrier(batch);
    if (M == 1u) {
        HcUpMixParams up{};
        up.K = w.up.K;
        up.group = kHid;
        up.bits = w.up.bits;
        up.gs_shift = w.up.gs_shift;
        up.w_rem = w.up.w.byte_rem;
        up.s_rem = w.up.s.byte_rem;
        up.b_rem = w.up.b.byte_rem;
        up.w_stride_u32 = w.up.w_stride;
        up.s_stride_u16 = w.up.s_stride;
        up.has_combine = combine ? 1u : 0u;
        disp(batch, "hc_up_mix_m1", pso_hc_up_m1,
             {A(mix_down), A(raw_inj), A(normed), w.up.w.gpu_address, w.up.s.gpu_address, w.up.b.gpu_address,
              mixed_out, A(inject_w)},
             &up, sizeof(up), MTLSizeMake(kHid / 4, 1, 1), MTLSizeMake(128, 1, 1));
    } else {
        HcUpMixM4Params up{};
        up.K = w.up.K;
        up.group = kHid;
        up.bits = w.up.bits;
        up.gs_shift = w.up.gs_shift;
        up.w_rem = w.up.w.byte_rem;
        up.s_rem = w.up.s.byte_rem;
        up.b_rem = w.up.b.byte_rem;
        up.w_stride_u32 = w.up.w_stride;
        up.s_stride_u16 = w.up.s_stride;
        up.has_combine = combine ? 1u : 0u;
        id<MTLComputePipelineState> hp4 = pso_hc_up_m4;
        if (up.bits == 4u) hp4 = pso_hcup_q4;
        else if (up.bits == 5u) hp4 = pso_hcup_q5;
        else if (up.bits == 6u) hp4 = pso_hcup_q6;
        else if (up.bits == 8u) hp4 = pso_hcup_q8;
        // The m4 kernel handles <= 4 rows per call: chunk larger M (never leaving a 1-row tail).
        for (uint32_t r = 0; r < M;) {
            const uint32_t left = M - r;
            const uint32_t n = (left <= 4u) ? left : ((left == 5u) ? 3u : 4u);
            up.M = n;
            disp(batch, "hc_up_mix_m4", hp4,
                 {A(mix_down, static_cast<size_t>(r) * 256u * 4u), A(raw_inj, static_cast<size_t>(r) * 4u * 4u),
                  A(normed, static_cast<size_t>(r) * kHyper * 4u), w.up.w.gpu_address, w.up.s.gpu_address,
                  w.up.b.gpu_address, mixed_out + static_cast<uint64_t>(r) * kHid * 4u,
                  A(inject_w, static_cast<size_t>(r) * 4u * 4u)},
                 &up, sizeof(up), MTLSizeMake(kHid / 4, 1, 1), MTLSizeMake(128, 1, 1));
            r += n;
        }
    }
    barrier(batch);
}

void MtpHead::Impl::enc_apply_write(Metal4Batch& batch, uint32_t M, uint64_t in, uint64_t out) {
    HcWriteParams p{M, kHid, 4, 0};
    disp(batch, "hc_apply_write", pso_hcw, {in, A(branch), A(inject_w), out}, &p, sizeof(p),
         MTLSizeMake((M * 4 * kHid + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    barrier(batch);
}

void MtpHead::Impl::enc_qsa(Metal4Batch& batch, uint32_t M) {
    const QsaW& Q = qsa;
    QsaParams p{};
    p.M = M;
    p.offset = offset;
    p.cache_stride = max_seq;
    p.num_blocks = (offset + M) / 4;
    p.first_new_block = offset / 4;
    p.sparse = (p.num_blocks > kTopk) ? 1u : 0u;
    p.score_stride = max_seq / 4;
    p.q_norm_rem = Q.qn.byte_rem;
    p.k_norm_rem = Q.kn.byte_rem;
    p.iq_norm_rem = Q.iqn.byte_rem;
    p.ik_norm_rem = Q.ikn.byte_rem;
    std::memcpy(p.inv_freq, sh.inv_freq, sizeof(p.inv_freq));

    qmm(batch, M, Q.q, A(mixed), A(q_proj_out));
    qmm(batch, M, Q.k, A(mixed), A(k_raw));
    qmm(batch, M, Q.v, A(mixed), A(v_raw));
    qmm(batch, M, Q.qk, A(mixed), A(idx_qk));
    barrier(batch);
    disp(batch, "qsa_prep", pso_qprep,
         {A(q_proj_out), A(k_raw), A(v_raw), Q.qn.gpu_address, Q.kn.gpu_address, A(Qb), A(kc), A(vc)}, &p, sizeof(p),
         MTLSizeMake(M * 18, 1, 1), MTLSizeMake(256, 1, 1));
    disp(batch, "qsa_indexer_prep", pso_qiprep, {A(idx_qk), Q.iqn.gpu_address, A(idx_q), A(ikc), A(ipos)}, &p,
         sizeof(p), MTLSizeMake(M * 5, 1, 1), MTLSizeMake(128, 1, 1));
    barrier(batch);
    if (p.num_blocks > p.first_new_block) {
        disp(batch, "qsa_pool", pso_qpool, {A(ikc), A(ipos), Q.ikn.gpu_address, A(bkeys)}, &p, sizeof(p),
             MTLSizeMake(p.num_blocks - p.first_new_block, 1, 1), MTLSizeMake(128, 1, 1));
        // sdpa does not read bkeys when sparse == 0 -> pool runs concurrently with sdpa; sparse scores read it.
        if (p.sparse == 1u) barrier(batch);
    }
    if (p.sparse) {
        disp(batch, "qsa_scores_tiled", pso_qscores_tiled, {A(idx_q), A(bkeys), A(scores)}, &p, sizeof(p),
             MTLSizeMake((p.num_blocks + 127) / 128, (M + 7) / 8, 1), MTLSizeMake(128, 1, 1));
        barrier(batch);
        disp(batch, "qsa_topk", pso_qtopk, {A(scores), A(selected)}, &p, sizeof(p), MTLSizeMake(M, 1, 1),
             MTLSizeMake(256, 1, 1));
        barrier(batch);
    }
    if (M >= 16u && p.sparse == 0u) {
        disp(batch, "qsa_sdpa_prefill", pso_qsdpa_prefill,
             {A(Qb), A(q_proj_out), A(kc), A(vc), A(qgated)}, &p, sizeof(p), MTLSizeMake(16, (M + 15u) / 16u, 1),
             MTLSizeMake(128, 1, 1));
    } else if (!no_sparse_gqa8 && M >= 8u && p.sparse == 1u) {
        disp(batch, "qsa_sdpa_sparse_gqa8", pso_qsdpa_sparse8,
             {A(Qb), A(q_proj_out), A(kc), A(vc), A(selected), A(qgated)}, &p, sizeof(p), MTLSizeMake(M * 2u, 1, 1),
             MTLSizeMake(256, 1, 1));
    } else {
        if (M <= 4u) {
            disp(batch, "qsa_sdpa_m4", pso_qsdpa_m4, {A(Qb), A(q_proj_out), A(kc), A(vc), A(selected), A(qgated)}, &p,
                 sizeof(p), MTLSizeMake(M * 4u, 1, 1), MTLSizeMake(256, 1, 1));
        } else {
            disp(batch, "qsa_sdpa", pso_qsdpa, {A(Qb), A(q_proj_out), A(kc), A(vc), A(selected), A(qgated)}, &p,
                 sizeof(p), MTLSizeMake(M * kQsaHq, 1, 1), MTLSizeMake(256, 1, 1));
        }
    }
    barrier(batch);
    qmm(batch, M, Q.o, A(qgated), A(branch));
    barrier(batch);
}

// Cache-only attention (DraftOutput::None catch-up): later tokens only read kc/vc/ikc/ipos/bkeys, so Q, indexer-q,
// top-k, SDPA and o_proj are skipped. Matches the cache side effects of enc_qsa bit-for-bit.
void MtpHead::Impl::enc_qsa_cache_only(Metal4Batch& batch, uint32_t M) {
    const QsaW& Q = qsa;
    QsaParams p{};
    p.M = M;
    p.offset = offset;
    p.cache_stride = max_seq;
    p.num_blocks = (offset + M) / 4;
    p.first_new_block = offset / 4;
    p.sparse = (p.num_blocks > kTopk) ? 1u : 0u;
    p.score_stride = max_seq / 4;
    p.q_norm_rem = Q.qn.byte_rem;
    p.k_norm_rem = Q.kn.byte_rem;
    p.iq_norm_rem = Q.iqn.byte_rem;
    p.ik_norm_rem = Q.ikn.byte_rem;
    std::memcpy(p.inv_freq, sh.inv_freq, sizeof(p.inv_freq));

    qmm(batch, M, Q.k, A(mixed), A(k_raw));
    qmm(batch, M, Q.v, A(mixed), A(v_raw));
    qmm(batch, M, Q.qk, A(mixed), A(idx_qk));
    barrier(batch);
    disp(batch, "qsa_prep_kv", pso_qprep_kv, {A(k_raw), A(v_raw), Q.kn.gpu_address, A(kc), A(vc)}, &p, sizeof(p),
         MTLSizeMake(M * 2u, 1, 1), MTLSizeMake(256, 1, 1));
    disp(batch, "qsa_indexer_prep_k", pso_qiprep_k, {A(idx_qk), A(ikc), A(ipos)}, &p, sizeof(p), MTLSizeMake(M, 1, 1),
         MTLSizeMake(128, 1, 1));
    barrier(batch);
    if (p.num_blocks > p.first_new_block) {
        disp(batch, "qsa_pool", pso_qpool, {A(ikc), A(ipos), Q.ikn.gpu_address, A(bkeys)}, &p, sizeof(p),
             MTLSizeMake(p.num_blocks - p.first_new_block, 1, 1), MTLSizeMake(128, 1, 1));
        barrier(batch);
    }
}

void MtpHead::Impl::enc_moe(Metal4Batch& batch, uint32_t M) {
    if (!ok) return;
    if (M >= 5u) {
        // ---- grouped-MoE prefill ----
        const bool use_bf16 = (M >= 64u);
        const uint32_t max_tiles = std::min(kPfMaxTiles, 256u + (M * 8u) / 32u);
        MoeHost hp = moe;
        hp.M = M;
        hp.u_max = max_tiles;
        hp.p0 = 0;
        hp.p1 = 0;
        const uint64_t up = batch.alloc_uniform(&hp, sizeof(hp));
        if (!up) {
            fail("moe prefill uniform alloc");
            return;
        }
        disp(batch, "moe_prefill_zero", pso_m_zero, {A(pf_counts), A(pf_total_tiles)}, nullptr, 0,
             MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        if (use_bf16) {
            Proj router_p{};
            router_p.bits = 0u;
            router_p.gs_shift = 0u;
            router_p.K = kHid;
            router_p.N = 256u;
            router_p.w_stride = kHid;
            router_p.s_stride = 0u;
            router_p.w.gpu_address = moe.t[0].w;
            router_p.w.byte_rem = moe.t[0].w_rem;
            router_p.s = router_p.w;
            router_p.b = router_p.w;
            qmm(batch, M, router_p, A(mixed), A(m_logits));
            disp(batch, "moe_prefill_sh_gate_up_swiglu_bf16_q8", pso_m_sh_gu_bf16_q8, {A(mixed), A(m_sact), up}, nullptr,
                 0, MTLSizeMake((M + 63u) / 64u, 8, 1), MTLSizeMake(256, 1, 1));
        } else {
            disp(batch, "moe_prefill_router_bf16", pso_m_router_bf16, {A(mixed), A(m_logits), up}, nullptr, 0,
                 MTLSizeMake(64, (M + 3u) / 4u, 1), MTLSizeMake(128, 1, 1));
            disp(batch, "moe_prefill_sh_gate_up_swiglu_q8", pso_m_sh_gu_q8, {A(mixed), A(m_sact), up}, nullptr, 0,
                 MTLSizeMake((M + 31u) / 32u, 16, 1), MTLSizeMake(128, 1, 1));
        }
        disp(batch, "moe_prefill_sh_egate", pso_m_sh_egate, {A(mixed), A(m_sscale), up}, nullptr, 0,
             MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        barrier(batch);
        disp(batch, "moe_prefill_route_count", pso_m_route, {A(m_logits), A(pf_tok_e), A(pf_tok_w), A(pf_counts), up},
             nullptr, 0, MTLSizeMake((M + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
        qmm(batch, M, sh_down_p, A(m_sact), A(pf_sh_d));
        barrier(batch);
        disp(batch, "moe_prefill_prefix_tiles", use_bf16 ? pso_m_prefix64 : pso_m_prefix,
             {A(pf_counts), A(pf_offsets), A(pf_cursor), A(pf_tile_e), A(pf_tile_m0), A(pf_tile_mlen),
              A(pf_total_tiles), up},
             nullptr, 0, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        barrier(batch);
        disp(batch, "moe_prefill_scatter", pso_m_scatter,
             {A(pf_tok_e), A(pf_offsets), A(pf_cursor), A(pf_sorted_tok), A(pf_tok_slot), up}, nullptr, 0,
             MTLSizeMake((M * 8u + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
        barrier(batch);
        disp_indirect(batch, "moe_prefill_gate_up_swiglu_q4", use_bf16 ? pso_m_gu_bf16_q4 : pso_m_gu_q4,
                      {A(mixed), A(pf_tile_e), A(pf_tile_m0), A(pf_tile_mlen), A(pf_total_tiles), A(pf_offsets),
                       A(pf_sorted_tok), A(pf_act_sorted), up},
                      A(pf_total_tiles, 4), MTLSizeMake(use_bf16 ? 256 : 128, 1, 1));
        barrier(batch);
        disp_indirect(batch, "moe_prefill_down_q4", use_bf16 ? pso_m_dn_bf16_q4 : pso_m_dn_q4,
                      {A(pf_act_sorted), A(pf_tile_e), A(pf_tile_m0), A(pf_tile_mlen), A(pf_total_tiles), A(pf_offsets),
                       A(pf_down_sorted), up},
                      A(pf_total_tiles, 16), MTLSizeMake(use_bf16 ? 256 : 128, 1, 1));
        barrier(batch);
        disp(batch, "moe_prefill_reduce_shared", pso_m_red,
             {A(pf_tok_w), A(pf_tok_slot), A(pf_down_sorted), A(pf_sh_d), A(m_sscale), A(branch), up}, nullptr, 0,
             MTLSizeMake(M * 2u, 1, 1), MTLSizeMake(256, 1, 1));
        barrier(batch);
        return;
    }
    MoeHost hp = moe;
    hp.M = M;
    hp.u_max = 8u * M;
    hp.p0 = 0;
    hp.p1 = 0;
    const uint64_t up = batch.alloc_uniform(&hp, sizeof(hp));
    if (!up) {
        fail("moe uniform alloc");
        return;
    }
    const uint32_t umax = hp.u_max;
    disp(batch, "moe_router", pso_mrouter, {A(mixed), A(m_logits), up}, nullptr, 0, MTLSizeMake(64, 1, 1),
         MTLSizeMake(128, 1, 1));
    disp(batch, "moe_shared_gate_up", pso_mshgu, {A(mixed), A(m_sact), A(m_sscale), up}, nullptr, 0,
         MTLSizeMake(129, 1, 1), MTLSizeMake(128, 1, 1));
    barrier(batch);
    disp(batch, "moe_select", pso_mselect, {A(m_logits), A(m_tkidx), A(m_tkw), A(m_uniq), A(m_unionw), A(m_nuniq), up},
         nullptr, 0, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    barrier(batch);
    disp(batch, "moe_gate_up_swiglu_q4_m14", pso_mgateup, {A(m_uniq), A(m_nuniq), A(mixed), A(m_act), up, A(m_unionw)},
         nullptr, 0, MTLSizeMake(64, umax, 1), MTLSizeMake(128, 1, 1));
    barrier(batch);
    disp(batch, "moe_down_fused_q4_m14", pso_mdown,
         {A(m_uniq), A(m_nuniq), A(m_unionw), A(m_act), A(m_sact), A(m_sscale), A(branch), up}, nullptr, 0,
         MTLSizeMake(512, 1, 1), MTLSizeMake(64, 1, 1));
    barrier(batch);
}

bool MtpHead::encode_step(Metal4Batch& batch, uint32_t M, uint64_t h_in_addr, uint64_t tok_ids_addr,
                          uint64_t h_out_addr, bool compute_argmax, uint64_t out_tok_addr, std::string* err) {
    return encode_step(batch, M, h_in_addr, tok_ids_addr, h_out_addr,
                       compute_argmax ? DraftOutput::Argmax : DraftOutput::None, out_tok_addr, err);
}

bool MtpHead::encode_step(Metal4Batch& batch, uint32_t M, uint64_t h_in_addr, uint64_t tok_ids_addr,
                          uint64_t h_out_addr, DraftOutput output, uint64_t out_tok_addr, std::string* err) {
    Impl& I = *p_;
    auto bad = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (!I.ctx) return bad("MtpHead: not initialized");
    if (M == 0 || M > kMaxM) return bad("MtpHead::encode_step: M must be in 1..512");
    if (output != DraftOutput::None && M != 1) return bad("MtpHead::encode_step: lm_head requires M == 1");
    if (output == DraftOutput::Argmax && out_tok_addr == 0) return bad("MtpHead::encode_step: out_tok_addr is null");
    if (I.offset + M > I.max_seq) return bad("MtpHead::encode_step: sequence exceeds max_seq_len");

    I.ok = true;
    I.enc_err.clear();

    // 1. embedding lookup (untiled) -> emb_out [M, 2048]
    {
        EmbedBatchParams ep{};
        ep.M = M;
        ep.K = kHid;
        ep.bits = I.sh.emb_bits;
        ep.gs_shift = I.sh.emb_gs_shift;
        ep.w_rem = I.sh.emb_w.byte_rem;
        ep.s_rem = I.sh.emb_s.byte_rem;
        ep.b_rem = I.sh.emb_b.byte_rem;
        ep.w_stride_u32 = I.sh.emb_w_stride;
        ep.s_stride_u16 = I.sh.emb_s_stride;
        ep.tile_hc = 0;
        I.disp(batch, "embed", I.pso_embed,
               {I.sh.emb_w.gpu_address, I.sh.emb_s.gpu_address, I.sh.emb_b.gpu_address, tok_ids_addr, A(I.emb_out)}, &ep,
               sizeof(ep), MTLSizeMake((kHid / 4 + 255) / 256, M, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
    }
    // 2. pre-FC RMSNorm(1+w)
    {
        MtpNormParams ne{M, kHid, I.norm_emb_w.byte_rem, 0};
        I.disp(batch, "mtp_rmsnorm_1p(emb)", I.pso_rms, {A(I.emb_out), I.norm_emb_w.gpu_address, A(I.norm_emb)}, &ne,
               sizeof(ne), MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        MtpNormParams nh{M, kHyper, I.norm_hid_w.byte_rem, 0};
        I.disp(batch, "mtp_rmsnorm_1p(hid)", I.pso_rms, {h_in_addr, I.norm_hid_w.gpu_address, A(I.norm_hid)}, &nh,
               sizeof(nh), MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
    }
    // 3./4. fc_embedding (M rows), fc_hidden (M*4 rows of 2048; > 8 rows -> tiled GEMM inside qmm)
    I.qmm(batch, M, I.fc_emb, A(I.norm_emb), A(I.proj_emb));
    if (M >= 8u) {
        // M*4 >= 32 rows: one tiled/prefill GEMM over all rows.
        I.qmm(batch, M * 4u, I.fc_hid, A(I.norm_hid), A(I.proj_hid));
    } else if (M >= 2u) {
        // 4-row chunks -> each hits the fast inline gemv_m4 kernel instead of the tiled GEMM.
        for (uint32_t r = 0; r < M * 4u; r += 4u)
            I.qmm(batch, 4u, I.fc_hid, A(I.norm_hid, static_cast<size_t>(r) * kHid * 4),
                  A(I.proj_hid, static_cast<size_t>(r) * kHid * 4));
    } else {
        I.qmm(batch, M * 4, I.fc_hid, A(I.norm_hid), A(I.proj_hid));
    }
    I.barrier(batch);
    // 5. fuse add -> hyper_a [M, 8192]
    {
        MtpNormParams fp{M, kHid, 0, 0};
        I.disp(batch, "mtp_fuse_add", I.pso_fuse, {A(I.proj_emb), A(I.proj_hid), A(I.hyper_a)}, &fp, sizeof(fp),
               MTLSizeMake((M * kHyper + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        I.barrier(batch);
    }
    // 6. attention block
    if (output == DraftOutput::None && !I.no_cache_only) {
        // catch-up / prime step: only the KV + indexer caches matter; h_out is never consumed (callers pass scratch).
        I.enc_hc(batch, M, I.attn_hc, A(I.hyper_a), A(I.hyper_b), false, A(I.mixed));
        I.enc_qsa_cache_only(batch, M);
        if (!I.ok) return bad(I.enc_err);
        I.offset += M;
        return true;
    }
    I.enc_hc(batch, M, I.attn_hc, A(I.hyper_a), A(I.hyper_b), true, A(I.mixed));
    I.enc_qsa(batch, M);
    I.enc_apply_write(batch, M, A(I.hyper_a), A(I.hyper_b));
    // 7. MLP block
    I.enc_hc(batch, M, I.mlp_hc, A(I.hyper_b), A(I.hyper_a), true, A(I.mixed));
    I.enc_moe(batch, M);
    I.enc_apply_write(batch, M, A(I.hyper_b), h_out_addr);
    // 8. optional logits, compact candidates, or greedy token
    if (output != DraftOutput::None) {
        I.enc_hc(batch, 1, I.mixer, h_out_addr, A(I.hyper_a), false, A(I.final_mixed));
        if (I.using_full_trunk_lm) {
            QmmParams q{};
            q.M = 1;
            q.K = kHid;
            q.N = I.lm_head.N;
            q.bits = I.lm_head.bits;
            q.gs_shift = I.lm_head.gs_shift;
            q.w_rem = I.lm_head.w.byte_rem;
            q.s_rem = I.lm_head.s.byte_rem;
            q.b_rem = I.lm_head.b.byte_rem;
            q.w_stride_u32 = I.lm_head.w_stride;
            q.s_stride_u16 = I.lm_head.s_stride;
            q.expert_offset_rows = 0;
            q._pad = 0;
            I.disp(batch, "qmm_gemv_q6_m1(full_lm)", I.pso_g1_q6,
                   {A(I.final_mixed), I.lm_head.w.gpu_address, I.lm_head.s.gpu_address, I.lm_head.b.gpu_address,
                    A(I.logits)},
                   &q, sizeof(q), MTLSizeMake((I.draft_N + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            QmmParams q{};
            q.M = 1;
            q.K = kHid;
            q.N = I.draft_N;
            q.bits = I.use_q4_lm ? 4u : 3u;
            q.gs_shift = 6;
            q.w_rem = 0;
            q.s_rem = 0;
            q.b_rem = 0;
            q.w_stride_u32 = I.use_q4_lm ? 256u : 192u;
            q.s_stride_u16 = 32;
            q.expert_offset_rows = 0;
            q._pad = 0;
            I.disp(batch, I.use_q4_lm ? "qmm_gemv_q4_m1_g64" : "qmm_gemv_q3_m1",
                   I.use_q4_lm ? I.pso_g1_q4_g64 : I.pso_g1_q3,
                   {A(I.final_mixed), A(I.draft_lm_w), A(I.draft_lm_s), A(I.draft_lm_b), A(I.logits)}, &q, sizeof(q),
                   MTLSizeMake((I.draft_N + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
        }
        if (output == DraftOutput::Argmax) {
            I.barrier(batch);
            ArgmaxParams ap{I.draft_N, 0, 0, 0};
            I.disp(batch, "argmax_stage1", I.pso_am1, {A(I.logits), A(I.part_val), A(I.part_idx)}, &ap, sizeof(ap),
                   MTLSizeMake(256, 1, 1), MTLSizeMake(256, 1, 1));
            I.barrier(batch);
            ArgmaxRemapParams rmp{I.remap_cut, kBpeSpecialBase, 1u, 0u};
            I.disp(batch, "argmax_stage2_remap", I.pso_am2_remap,
                   {A(I.part_val), A(I.part_idx), out_tok_addr, A(I.out_val)}, &rmp, sizeof(rmp),
                   MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            I.barrier(batch);
        } else if (output == DraftOutput::Top32) {
            const TopKParams tp{I.draft_N, top32_parts(I.draft_N), I.remap_cut, kBpeSpecialBase};
            const MTLSize tg = MTLSizeMake(kTop32Threads, 1, 1);
            I.barrier(batch);
            I.disp(batch, "topk32_remap_stage1", I.pso_top1, {A(I.logits), A(I.top32_partial)}, &tp, sizeof(tp),
                   MTLSizeMake(tp.parts, 1, 1), tg);
            I.barrier(batch);
            I.disp(batch, "topk32_specfirst_stage2", I.pso_top2_sf, {A(I.top32_partial), A(I.top32_out), A(I.logits)},
                   &tp, sizeof(tp), MTLSizeMake(1, 1, 1), tg);
        }
    }
    if (!I.ok) return bad(I.enc_err);
    // 9. advance KV offset
    I.offset += M;
    return true;
}

bool MtpHead::encode_step_sampled_gpu(Metal4Batch& batch, uint64_t h_in_addr, uint64_t tok_ids_addr,
                                      uint64_t h_out_addr, uint64_t out_tok_addr, uint32_t saved_slot,
                                      const SamplingParams& sp, float u, std::string* err) {
    Impl& I = *p_;
    if (saved_slot >= 8u || out_tok_addr == 0 || !I.pso_sample || !use_top32(sp) || sp.temperature <= 0.0f) {
        if (err) *err = "MtpHead::encode_step_sampled_gpu: bad arguments";
        return false;
    }
    if (!encode_step(batch, 1, h_in_addr, tok_ids_addr, h_out_addr, DraftOutput::Top32, 0, err)) return false;
    struct SampleTop32Params {
        float inv_temp, top_p, min_p, u;
        uint32_t top_k, vocab, p0, p1;
    } sparams{1.0f / sp.temperature, sp.top_p, sp.min_p, u, static_cast<uint32_t>(sp.top_k), I.sh.lm_N, 0u, 0u};
    static_assert(sizeof(SampleTop32Params) == 32, "SampleTop32Params layout");
    I.ok = true;
    I.enc_err.clear();
    I.barrier(batch);
    I.disp(batch, "sample_top32_gpu", I.pso_sample,
           {A(I.top32_out), out_tok_addr, A(I.top32_saved, static_cast<size_t>(saved_slot) * kTop32 * sizeof(TopKItem))},
           &sparams, sizeof(sparams), MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
    I.barrier(batch);  // next draft step consumes out_tok_addr; also protects top32_out reuse
    if (!I.ok) {
        if (err) *err = I.enc_err;
        return false;
    }
    return true;
}

SparseDist MtpHead::read_saved_sparse(uint32_t saved_slot, const SamplingParams& sp) const {
    const TopKItem* items = static_cast<const TopKItem*>(p_->top32_saved.data()) + size_t(saved_slot) * kTop32;
    return build_sparse_distribution(items, kTop32, sp, p_->sh.lm_N);
}

}  // namespace qwen4
