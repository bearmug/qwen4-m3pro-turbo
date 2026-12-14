// test_qsa.mm - B2.4 parity + microbenchmark for Qwen Sparse Attention + Lightning Indexer
// (shaders/qsa.metal + qmm.metal projections) in ONE Metal4Batch per attention block.
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "../shaders/qmm_common.h"
#include "../src/metal_ctx.h"
#include "../src/safetensors.h"
#include "npy_reader.h"
#include "test_paths.h"

using namespace qwen4;

static const char* kModelDir = qwen4::test_model_dir();
static const char* kGoldenDir =
    qwen4::test_golden_smoke_dir();

static int g_fail = 0;
#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            ++g_fail;                                                         \
            std::printf("FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond);     \
            std::printf(__VA_ARGS__);                                         \
            std::printf("\n");                                                \
        }                                                                     \
    } while (0)

// Must match QsaParams in shaders/qsa.metal byte-for-byte.
struct QsaParams {
    uint32_t M, offset, cache_stride, num_blocks, first_new_block, sparse, score_stride;
    uint32_t q_norm_rem, k_norm_rem, iq_norm_rem, ik_norm_rem, _pad;
    float inv_freq[32];
};
static_assert(sizeof(QsaParams) == 48 + 128, "QsaParams layout");

static constexpr uint32_t kHid = 2048, kHq = 16, kHkv = 2, kD = 256, kIdxD = 128, kTopk = 512;
static constexpr uint32_t kMaxM = 4, kCacheStride = 2688, kScoreStride = 8192;

// ------------------------------------------------------------------------------------------
// Weights
// ------------------------------------------------------------------------------------------
struct Proj {
    uint32_t bits = 0, gs_shift = 0, K = 0, N = 0;
    TensorGpuView w, s, b;
};

static bool load_proj(MetalCtx& ctx, const SafetensorsModel& model, const std::string& prefix, uint32_t K,
                      uint32_t N, Proj* out, std::string* err) {
    out->K = K;
    out->N = N;
    out->w = ctx.tensor_view_by_name(model, prefix + ".weight", err);
    if (!out->w.ok) return false;
    const TensorInfo* wt = model.find(prefix + ".weight");
    const TensorInfo* st = model.find(prefix + ".scales");
    const TensorInfo* bt = model.find(prefix + ".biases");
    if (st && bt) {
        QuantInfo q = model.quant_for_module(prefix);
        if (!q.quantized()) {
            if (err) *err = "scales present but module not quantized: " + prefix;
            return false;
        }
        out->bits = static_cast<uint32_t>(q.bits);
        uint32_t gs = static_cast<uint32_t>(q.group_size);
        uint32_t sh = 0;
        while ((1u << sh) < gs) ++sh;
        out->gs_shift = sh;
        out->s = ctx.tensor_view(model, *st);
        out->b = ctx.tensor_view(model, *bt);
        if (!out->s.ok || !out->b.ok) {
            if (err) *err = "failed to wrap scales/biases: " + prefix;
            return false;
        }
    } else {
        out->bits = 0;
        out->s = out->w;
        out->b = out->w;
    }
    if (wt->shape.size() != 2 || static_cast<uint32_t>(wt->shape[0]) != N) {
        if (err) *err = "unexpected weight shape for " + prefix;
        return false;
    }
    return true;
}

struct Layer {
    uint32_t idx = 0;
    Proj q, k, v, o, qk;
    TensorGpuView qn, kn, iqn, ikn;
};

static bool load_layer(MetalCtx& ctx, const SafetensorsModel& model, uint32_t l, Layer* L, std::string* err) {
    L->idx = l;
    const std::string a = "language_model.model.layers." + std::to_string(l) + ".self_attn";
    if (!load_proj(ctx, model, a + ".q_proj", kHid, kHq * kD * 2, &L->q, err)) return false;
    if (!load_proj(ctx, model, a + ".k_proj", kHid, kHkv * kD, &L->k, err)) return false;
    if (!load_proj(ctx, model, a + ".v_proj", kHid, kHkv * kD, &L->v, err)) return false;
    if (!load_proj(ctx, model, a + ".o_proj", kHq * kD, kHid, &L->o, err)) return false;
    if (!load_proj(ctx, model, a + ".indexer.index_qk_proj", kHid, 5 * kIdxD, &L->qk, err)) return false;
    L->qn = ctx.tensor_view_by_name(model, a + ".q_norm.weight", err);
    if (!L->qn.ok) return false;
    L->kn = ctx.tensor_view_by_name(model, a + ".k_norm.weight", err);
    if (!L->kn.ok) return false;
    L->iqn = ctx.tensor_view_by_name(model, a + ".indexer.q_layernorm.weight", err);
    if (!L->iqn.ok) return false;
    L->ikn = ctx.tensor_view_by_name(model, a + ".indexer.k_layernorm.weight", err);
    return L->ikn.ok;
}

// ------------------------------------------------------------------------------------------
// CPU FP32 reference (independent: dequantizes straight from the mmap'd safetensors bytes)
// ------------------------------------------------------------------------------------------
static float bf16f(const uint8_t* p) {
    uint32_t u = (uint32_t(p[0]) | (uint32_t(p[1]) << 8)) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static std::vector<float> cpu_dequant(const SafetensorsModel& m, const std::string& prefix, uint32_t N, uint32_t K) {
    const TensorInfo* wt = m.find(prefix + ".weight");
    const TensorInfo* st = m.find(prefix + ".scales");
    const TensorInfo* bt = m.find(prefix + ".biases");
    std::vector<float> W(size_t(N) * K);
    if (!st || !bt) {
        for (size_t i = 0; i < W.size(); ++i) W[i] = bf16f(wt->ptr + 2 * i);
        return W;
    }
    QuantInfo q = m.quant_for_module(prefix);
    const uint32_t bits = static_cast<uint32_t>(q.bits), gs = static_cast<uint32_t>(q.group_size);
    const size_t row_bytes = size_t(K) * bits / 8;
    const size_t groups = K / gs;
    const uint32_t mask = (1u << bits) - 1u;
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t c = 0; c < K; ++c) {
            size_t bitpos = size_t(c) * bits;
            size_t byte = size_t(n) * row_bytes + (bitpos >> 3);
            uint32_t v = wt->ptr[byte];
            if (byte + 1 < wt->nbytes) v |= uint32_t(wt->ptr[byte + 1]) << 8;
            uint32_t val = (v >> (bitpos & 7)) & mask;
            size_t g = size_t(n) * groups + c / gs;
            W[size_t(n) * K + c] = float(val) * bf16f(st->ptr + 2 * g) + bf16f(bt->ptr + 2 * g);
        }
    }
    return W;
}

static std::vector<float> cpu_bf16_vec(const SafetensorsModel& m, const std::string& name, size_t n) {
    const TensorInfo* t = m.find(name);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = bf16f(t->ptr + 2 * i);
    return v;
}

struct CpuLayer {
    std::vector<float> wq, wk, wv, wo, wqk, qn, kn, iqn, ikn;
};

static CpuLayer load_cpu_layer(const SafetensorsModel& m, uint32_t l) {
    const std::string a = "language_model.model.layers." + std::to_string(l) + ".self_attn";
    CpuLayer c;
    c.wq = cpu_dequant(m, a + ".q_proj", kHq * kD * 2, kHid);
    c.wk = cpu_dequant(m, a + ".k_proj", kHkv * kD, kHid);
    c.wv = cpu_dequant(m, a + ".v_proj", kHkv * kD, kHid);
    c.wo = cpu_dequant(m, a + ".o_proj", kHid, kHq * kD);
    c.wqk = cpu_dequant(m, a + ".indexer.index_qk_proj", 5 * kIdxD, kHid);
    c.qn = cpu_bf16_vec(m, a + ".q_norm.weight", kD);
    c.kn = cpu_bf16_vec(m, a + ".k_norm.weight", kD);
    c.iqn = cpu_bf16_vec(m, a + ".indexer.q_layernorm.weight", kIdxD);
    c.ikn = cpu_bf16_vec(m, a + ".indexer.k_layernorm.weight", kIdxD);
    return c;
}

static void matvec(const std::vector<float>& W, const float* x, uint32_t N, uint32_t K, float* y) {
    for (uint32_t n = 0; n < N; ++n) {
        const float* r = &W[size_t(n) * K];
        double s = 0;
        for (uint32_t k = 0; k < K; ++k) s += double(r[k]) * double(x[k]);
        y[n] = float(s);
    }
}

static void inv_freq_table(float* f) {
    for (int j = 0; j < 32; ++j) f[j] = float(1.0 / std::pow(1e7, 2.0 * j / 64.0));
}

static void cpu_rms1p(float* v, uint32_t n, const std::vector<float>& w) {
    double ss = 0;
    for (uint32_t i = 0; i < n; ++i) ss += double(v[i]) * v[i];
    float r = float(1.0 / std::sqrt(ss / n + 1e-6));
    for (uint32_t i = 0; i < n; ++i) v[i] = v[i] * r * (1.0f + w[i]);
}

static void cpu_rope(float* v, uint32_t pos, const float* inv) {
    for (int j = 0; j < 32; ++j) {
        float ang = float(pos) * inv[j];
        float c = float(std::cos(double(ang))), s = float(std::sin(double(ang)));
        float a = v[j], b = v[j + 32];
        v[j] = a * c - b * s;
        v[j + 32] = b * c + a * s;
    }
}

struct Caches {
    uint32_t n = 0;                // tokens
    std::vector<float> k, v;       // [2][n][256]
    std::vector<float> idxk;       // [n][128]
    std::vector<int32_t> pos;      // [n]
};

struct Ref {
    std::vector<float> attn_out;                 // [M, 2048]
    std::vector<float> block_keys;               // [nb, 128]
    std::vector<std::vector<float>> scores;      // [M][cc]
    std::vector<std::set<int>> sel;              // [M]
};

static Ref cpu_forward(const CpuLayer& W, const std::vector<float>& x, const Caches& c, uint32_t M, bool sparse,
                       bool want_idx) {
    float inv[32];
    inv_freq_table(inv);
    const uint32_t off = c.n;
    const uint32_t L = off + M;
    std::vector<float> K(size_t(2) * L * kD), V(size_t(2) * L * kD), IK(size_t(L) * kIdxD);
    std::vector<int32_t> IP(L);
    for (uint32_t h = 0; h < 2; ++h) {
        std::memcpy(&K[size_t(h) * L * kD], &c.k[size_t(h) * off * kD], size_t(off) * kD * 4);
        std::memcpy(&V[size_t(h) * L * kD], &c.v[size_t(h) * off * kD], size_t(off) * kD * 4);
    }
    std::memcpy(IK.data(), c.idxk.data(), size_t(off) * kIdxD * 4);
    std::memcpy(IP.data(), c.pos.data(), size_t(off) * 4);

    std::vector<float> Q(size_t(M) * kHq * kD), G(size_t(M) * kHq * kD), IQ(size_t(M) * 4 * kIdxD);
    std::vector<float> qp(kHq * kD * 2), kr(kHkv * kD), vr(kHkv * kD), iqk(5 * kIdxD);
    for (uint32_t t = 0; t < M; ++t) {
        const float* xt = &x[size_t(t) * kHid];
        matvec(W.wq, xt, kHq * kD * 2, kHid, qp.data());
        matvec(W.wk, xt, kHkv * kD, kHid, kr.data());
        matvec(W.wv, xt, kHkv * kD, kHid, vr.data());
        matvec(W.wqk, xt, 5 * kIdxD, kHid, iqk.data());
        for (uint32_t h = 0; h < kHq; ++h) {
            float* q = &Q[(size_t(t) * kHq + h) * kD];
            std::memcpy(q, &qp[size_t(h) * 512], kD * 4);
            std::memcpy(&G[(size_t(t) * kHq + h) * kD], &qp[size_t(h) * 512 + kD], kD * 4);
            cpu_rms1p(q, kD, W.qn);
            cpu_rope(q, off + t, inv);
        }
        for (uint32_t h = 0; h < kHkv; ++h) {
            float* k = &K[(size_t(h) * L + off + t) * kD];
            std::memcpy(k, &kr[size_t(h) * kD], kD * 4);
            cpu_rms1p(k, kD, W.kn);
            cpu_rope(k, off + t, inv);
            std::memcpy(&V[(size_t(h) * L + off + t) * kD], &vr[size_t(h) * kD], kD * 4);
        }
        for (uint32_t h = 0; h < 4; ++h) {
            float* q = &IQ[(size_t(t) * 4 + h) * kIdxD];
            std::memcpy(q, &iqk[size_t(h) * kIdxD], kIdxD * 4);
            cpu_rms1p(q, kIdxD, W.iqn);
            cpu_rope(q, off + t, inv);
        }
        std::memcpy(&IK[size_t(off + t) * kIdxD], &iqk[4 * kIdxD], kIdxD * 4);
        IP[off + t] = int32_t(off + t);
    }
    // KV caches are stored in FP16 on the GPU: round the reference K/V identically.
    for (float& x : K) x = static_cast<float>(static_cast<_Float16>(x));
    for (float& x : V) x = static_cast<float>(static_cast<_Float16>(x));

    Ref R;
    // Indexer k cache and pooled block keys are stored in FP16 on the GPU: round the reference identically.
    for (float& x : IK) x = static_cast<float>(static_cast<_Float16>(x));
    const uint32_t nb = L / 4;
    R.block_keys.assign(size_t(nb) * kIdxD, 0.0f);
    for (uint32_t b = 0; b < nb; ++b) {
        float* bk = &R.block_keys[size_t(b) * kIdxD];
        for (uint32_t d = 0; d < kIdxD; ++d) {
            bk[d] = 0.25f * (IK[size_t(4 * b) * kIdxD + d] + IK[size_t(4 * b + 1) * kIdxD + d] +
                             IK[size_t(4 * b + 2) * kIdxD + d] + IK[size_t(4 * b + 3) * kIdxD + d]);
        }
        cpu_rms1p(bk, kIdxD, W.ikn);
        cpu_rope(bk, uint32_t(IP[4 * b]), inv);
        for (uint32_t d = 0; d < kIdxD; ++d) bk[d] = static_cast<float>(static_cast<_Float16>(bk[d]));
    }
    R.scores.resize(M);
    R.sel.resize(M);
    const float iscale = 1.0f / std::sqrt(128.0f);
    for (uint32_t t = 0; t < M; ++t) {
        const uint32_t cc = (off + t + 1) / 4;
        if (want_idx || sparse) {
            R.scores[t].resize(cc);
            for (uint32_t b = 0; b < cc; ++b) {
                double acc = 0;
                for (uint32_t h = 0; h < 4; ++h) {
                    double d = 0;
                    for (uint32_t i = 0; i < kIdxD; ++i)
                        d += double(IQ[(size_t(t) * 4 + h) * kIdxD + i]) * R.block_keys[size_t(b) * kIdxD + i];
                    acc += std::max(d, 0.0);
                }
                R.scores[t][b] = float(acc) * iscale;
            }
            std::vector<int> order(cc);
            std::iota(order.begin(), order.end(), 0);
            const auto& sc = R.scores[t];
            std::sort(order.begin(), order.end(), [&](int a, int b) { return sc[a] != sc[b] ? sc[a] > sc[b] : a < b; });
            for (uint32_t i = 0; i < std::min(cc, kTopk); ++i) R.sel[t].insert(order[i]);
        }
    }

    std::vector<float> gated(size_t(M) * kHq * kD);
    for (uint32_t t = 0; t < M; ++t) {
        const uint32_t qpos = off + t;
        const uint32_t cc = (qpos + 1) / 4;
        std::vector<uint32_t> keys;
        if (!sparse) {
            for (uint32_t k = 0; k <= qpos; ++k) keys.push_back(k);
        } else {
            for (int b : R.sel[t])
                for (uint32_t r = 0; r < 4; ++r) keys.push_back(uint32_t(b) * 4 + r);
            for (uint32_t k = cc * 4; k <= qpos; ++k) keys.push_back(k);
        }
        for (uint32_t h = 0; h < kHq; ++h) {
            const uint32_t hk = h >> 3;
            const float* q = &Q[(size_t(t) * kHq + h) * kD];
            std::vector<double> s(keys.size());
            double mx = -1e300;
            for (size_t i = 0; i < keys.size(); ++i) {
                const float* k = &K[(size_t(hk) * L + keys[i]) * kD];
                double d = 0;
                for (uint32_t j = 0; j < kD; ++j) d += double(q[j]) * k[j];
                s[i] = d / 16.0;
                mx = std::max(mx, s[i]);
            }
            double den = 0;
            std::vector<double> o(kD, 0.0);
            for (size_t i = 0; i < keys.size(); ++i) {
                double e = std::exp(s[i] - mx);
                den += e;
                const float* v = &V[(size_t(hk) * L + keys[i]) * kD];
                for (uint32_t j = 0; j < kD; ++j) o[j] += e * v[j];
            }
            for (uint32_t j = 0; j < kD; ++j) {
                double g = G[(size_t(t) * kHq + h) * kD + j];
                gated[(size_t(t) * kHq + h) * kD + j] = float(o[j] / den / (1.0 + std::exp(-g)));
            }
        }
    }
    R.attn_out.resize(size_t(M) * kHid);
    for (uint32_t t = 0; t < M; ++t)
        matvec(W.wo, &gated[size_t(t) * kHq * kD], kHid, kHq * kD, &R.attn_out[size_t(t) * kHid]);
    return R;
}

// ------------------------------------------------------------------------------------------
// GPU runner
// ------------------------------------------------------------------------------------------
struct Runner {
    MetalCtx* ctx = nullptr;
    Metal4Batch batch;
    id<MTLComputePipelineState> pso_g1 = nil, pso_g4 = nil, pso_prep = nil, pso_iprep = nil, pso_pool = nil,
                                pso_scores = nil, pso_topk = nil, pso_sdpa = nil, pso_sdpa4 = nil;
    GpuBuffer x, q_proj_out, k_raw, v_raw, idx_qk, Q, k_cache, v_cache, idx_q, idx_k_cache, idx_pos, block_keys,
        scores, selected, gated, attn_out;

    bool init(MetalCtx* c, std::string* err) {
        ctx = c;
        pso_g1 = ctx->pipeline("qmm.metal", "qmm_gemv_m1", err);
        pso_g4 = ctx->pipeline("qmm.metal", "qmm_gemv_m4", err);
        pso_prep = ctx->pipeline("qsa.metal", "qsa_prep_qkv_rope", err);
        pso_iprep = ctx->pipeline("qsa.metal", "qsa_indexer_prep", err);
        pso_pool = ctx->pipeline("qsa.metal", "qsa_indexer_pool_blocks", err);
        pso_scores = ctx->pipeline("qsa.metal", "qsa_indexer_scores_tiled", err);
        pso_topk = ctx->pipeline("qsa.metal", "qsa_indexer_topk", err);
        pso_sdpa = ctx->pipeline("qsa.metal", "qsa_sdpa_gated", err);
        pso_sdpa4 = ctx->pipeline("qsa.metal", "qsa_sdpa_gated_m4", err);
        if (!pso_g1 || !pso_g4 || !pso_prep || !pso_iprep || !pso_pool || !pso_scores || !pso_topk || !pso_sdpa ||
            !pso_sdpa4)
            return false;
        auto fb = [&](size_t n) { return ctx->alloc_buffer(n * sizeof(float)); };
        x = fb(kMaxM * kHid);
        q_proj_out = fb(kMaxM * kHq * 512);
        k_raw = fb(kMaxM * 512);
        v_raw = fb(kMaxM * 512);
        idx_qk = fb(kMaxM * 5 * kIdxD);
        Q = fb(kMaxM * kHq * kD);
        k_cache = ctx->alloc_buffer(size_t(2) * kCacheStride * kD * 2);  // FP16
        v_cache = ctx->alloc_buffer(size_t(2) * kCacheStride * kD * 2);
        idx_q = fb(kMaxM * 4 * kIdxD);
        idx_k_cache = ctx->alloc_buffer(size_t(kCacheStride) * kIdxD * 2);  // FP16
        idx_pos = fb(kCacheStride);
        block_keys = ctx->alloc_buffer(size_t(kCacheStride / 4 + 1) * kIdxD * 2);  // FP16
        scores = fb(size_t(kMaxM) * kScoreStride);
        selected = fb(kMaxM * kTopk);
        gated = fb(kMaxM * kHq * kD);
        attn_out = fb(kMaxM * kHid);
        if (!x.ok() || !q_proj_out.ok() || !k_raw.ok() || !v_raw.ok() || !idx_qk.ok() || !Q.ok() || !k_cache.ok() ||
            !v_cache.ok() || !idx_q.ok() || !idx_k_cache.ok() || !idx_pos.ok() || !block_keys.ok() || !scores.ok() ||
            !selected.ok() || !gated.ok() || !attn_out.ok()) {
            if (err) *err = "buffer alloc failed";
            return false;
        }
        return batch.init(ctx, 256 * 1024, err);
    }

    void gemv(uint32_t M, const Proj& p, uint64_t xa, uint64_t y) {
        QmmParams q{};
        q.M = M;
        q.K = p.K;
        q.N = p.N;
        q.bits = p.bits;
        q.gs_shift = p.gs_shift;
        q.w_rem = p.w.byte_rem;
        q.s_rem = p.s.byte_rem;
        q.b_rem = p.b.byte_rem;
        q.w_stride_u32 = (p.bits == 0) ? p.K : (p.K * p.bits) / 32u;
        q.s_stride_u16 = (p.bits == 0) ? 0u : (p.K >> p.gs_shift);
        uint64_t addrs[5] = {xa, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y};
        bool ok = batch.dispatch_with_uniform(M == 1 ? pso_g1 : pso_g4, addrs, 5, &q, sizeof(q),
                                              MTLSizeMake((p.N + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
        CHECK(ok, "qmm dispatch failed");
    }

    void disp(id<MTLComputePipelineState> pso, std::vector<uint64_t> a, const QsaParams& p, MTLSize grid,
              MTLSize tg, const char* what) {
        bool ok = batch.dispatch_with_uniform(pso, a.data(), a.size(), &p, sizeof(p), grid, tg);
        CHECK(ok, "%s dispatch failed", what);
    }

    QsaParams params(const Layer& L, uint32_t M, uint32_t offset, bool sparse) const {
        QsaParams p{};
        p.M = M;
        p.offset = offset;
        p.cache_stride = kCacheStride;
        p.num_blocks = (offset + M) / 4;
        p.first_new_block = offset / 4;
        p.sparse = sparse ? 1u : 0u;
        p.score_stride = kScoreStride;
        p.q_norm_rem = L.qn.byte_rem;
        p.k_norm_rem = L.kn.byte_rem;
        p.iq_norm_rem = L.iqn.byte_rem;
        p.ik_norm_rem = L.ikn.byte_rem;
        inv_freq_table(p.inv_freq);
        return p;
    }

    // Pool blocks [0, nblocks) from the already-populated idx_k/idx_pos caches (cache setup step).
    void setup_pool(const Layer& L, uint32_t nblocks) {
        if (nblocks == 0) return;
        std::string err;
        CHECK(batch.begin(&err), "begin: %s", err.c_str());
        QsaParams p = params(L, 0, 0, false);
        p.first_new_block = 0;
        p.num_blocks = nblocks;
        disp(pso_pool, {idx_k_cache.gpu_address(), idx_pos.gpu_address(), L.ikn.gpu_address, block_keys.gpu_address()},
             p, MTLSizeMake(nblocks, 1, 1), MTLSizeMake(128, 1, 1), "pool(setup)");
        CHECK(batch.end_and_wait(nullptr, &err), "end_and_wait: %s", err.c_str());
    }

    // One full attention block in ONE Metal4Batch. Returns elapsed ms.
    double run(const Layer& L, uint32_t M, uint32_t offset, bool sparse, bool run_idx) {
        std::string err;
        if (!batch.begin(&err)) {
            CHECK(false, "begin: %s", err.c_str());
            return -1;
        }
        const QsaParams p = params(L, M, offset, sparse);
        gemv(M, L.q, x.gpu_address(), q_proj_out.gpu_address());
        gemv(M, L.k, x.gpu_address(), k_raw.gpu_address());
        gemv(M, L.v, x.gpu_address(), v_raw.gpu_address());
        gemv(M, L.qk, x.gpu_address(), idx_qk.gpu_address());
        batch.barrier();
        disp(pso_prep,
             {q_proj_out.gpu_address(), k_raw.gpu_address(), v_raw.gpu_address(), L.qn.gpu_address, L.kn.gpu_address,
              Q.gpu_address(), k_cache.gpu_address(), v_cache.gpu_address()},
             p, MTLSizeMake(M * 18, 1, 1), MTLSizeMake(256, 1, 1), "prep_qkv_rope");
        disp(pso_iprep,
             {idx_qk.gpu_address(), L.iqn.gpu_address, idx_q.gpu_address(), idx_k_cache.gpu_address(),
              idx_pos.gpu_address()},
             p, MTLSizeMake(M * 5, 1, 1), MTLSizeMake(128, 1, 1), "indexer_prep");
        batch.barrier();
        if (p.num_blocks > p.first_new_block) {
            disp(pso_pool, {idx_k_cache.gpu_address(), idx_pos.gpu_address(), L.ikn.gpu_address, block_keys.gpu_address()},
                 p, MTLSizeMake(p.num_blocks - p.first_new_block, 1, 1), MTLSizeMake(128, 1, 1), "pool_blocks");
            batch.barrier();
        }
        if (run_idx) {
            disp(pso_scores, {idx_q.gpu_address(), block_keys.gpu_address(), scores.gpu_address()}, p,
                 MTLSizeMake((p.num_blocks + 127) / 128, (M + 7) / 8, 1), MTLSizeMake(128, 1, 1), "scores_tiled");
            batch.barrier();
            disp(pso_topk, {scores.gpu_address(), selected.gpu_address()}, p, MTLSizeMake(M, 1, 1),
                 MTLSizeMake(256, 1, 1), "topk");
            batch.barrier();
        }
        if (M <= 4) {
            disp(pso_sdpa4,
                 {Q.gpu_address(), q_proj_out.gpu_address(), k_cache.gpu_address(), v_cache.gpu_address(),
                  selected.gpu_address(), gated.gpu_address()},
                 p, MTLSizeMake(M * 4, 1, 1), MTLSizeMake(256, 1, 1), "sdpa_gated_m4");
        } else {
            disp(pso_sdpa,
                 {Q.gpu_address(), q_proj_out.gpu_address(), k_cache.gpu_address(), v_cache.gpu_address(),
                  selected.gpu_address(), gated.gpu_address()},
                 p, MTLSizeMake(M * kHq, 1, 1), MTLSizeMake(256, 1, 1), "sdpa_gated");
        }
        batch.barrier();
        gemv(M, L.o, gated.gpu_address(), attn_out.gpu_address());
        double ms = 0;
        if (!batch.end_and_wait(&ms, &err)) {
            CHECK(false, "end_and_wait: %s", err.c_str());
            return -1;
        }
        return ms;
    }

    void fill_caches(const Caches& c) {
        _Float16* kc = static_cast<_Float16*>(k_cache.data());
        _Float16* vc = static_cast<_Float16*>(v_cache.data());
        for (uint32_t h = 0; h < 2; ++h) {
            for (size_t i = 0; i < size_t(c.n) * kD; ++i) {
                kc[size_t(h) * kCacheStride * kD + i] = static_cast<_Float16>(c.k[size_t(h) * c.n * kD + i]);
                vc[size_t(h) * kCacheStride * kD + i] = static_cast<_Float16>(c.v[size_t(h) * c.n * kD + i]);
            }
        }
    {
        _Float16* ikh = static_cast<_Float16*>(idx_k_cache.data());
        for (size_t i = 0; i < size_t(c.n) * kIdxD; ++i) ikh[i] = static_cast<_Float16>(c.idxk[i]);
    }
        std::memcpy(idx_pos.data(), c.pos.data(), size_t(c.n) * 4);
    }
};

// ------------------------------------------------------------------------------------------
// Test helpers
// ------------------------------------------------------------------------------------------
static float hrand(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t h = (a * 0x9E3779B1u) ^ ((b + 0x7F4A7C15u) * 0x85EBCA6Bu) ^ ((c + 0x165667B1u) * 0xC2B2AE35u);
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return float(h >> 8) * (1.0f / 8388608.0f) - 1.0f;
}

static Caches make_syn_caches(uint32_t n, uint32_t salt) {
    Caches c;
    c.n = n;
    c.k.resize(size_t(2) * n * kD);
    c.v.resize(size_t(2) * n * kD);
    c.idxk.resize(size_t(n) * kIdxD);
    c.pos.resize(n);
    for (uint32_t h = 0; h < 2; ++h)
        for (uint32_t t = 0; t < n; ++t)
            for (uint32_t d = 0; d < kD; ++d) {
                c.k[(size_t(h) * n + t) * kD + d] = 1.5f * hrand(salt + 1 + h, t, d);
                c.v[(size_t(h) * n + t) * kD + d] = hrand(salt + 11 + h, t, d);
            }
    for (uint32_t t = 0; t < n; ++t) {
        c.pos[t] = int32_t(t);
        for (uint32_t d = 0; d < kIdxD; ++d) c.idxk[size_t(t) * kIdxD + d] = 2.0f * hrand(salt + 21, t, d);
    }
    return c;
}

static std::vector<float> make_syn_x(uint32_t M, uint32_t salt) {
    std::vector<float> x(size_t(M) * kHid);
    for (uint32_t t = 0; t < M; ++t)
        for (uint32_t i = 0; i < kHid; ++i) x[size_t(t) * kHid + i] = hrand(salt + 31, t, i);
    return x;
}

static void upload(const GpuBuffer& b, const std::vector<float>& v) {
    std::memcpy(b.data(), v.data(), v.size() * sizeof(float));
}

static void check_parity(const char* label, const float* got, const float* ref, size_t n, double max_abs_lim,
                         double cos_lim) {
    ParityStats st = compute_parity(got, ref, n);
    bool ok = st.pass(max_abs_lim, cos_lim);
    std::printf("  %-34s n=%zu max_abs=%.3e (<%.0e) cos=%.8f (>%.6f) %s\n", label, n, st.max_abs_err, max_abs_lim,
                st.cos_sim, cos_lim, ok ? "ok" : "FAIL");
    CHECK(ok, "%s parity (max_abs=%g cos=%g idx=%zu)", label, st.max_abs_err, st.cos_sim, st.max_idx);
}

struct CaseSpec {
    const char* name;
    uint32_t M;
    bool sparse;
    bool run_idx;
    const float* golden = nullptr;  // optional [M, 2048]
    double g_abs = 2e-2, g_cos = 0.9999;
    double cpu_abs = 1e-4, cpu_cos = 0.999999;
};

static void run_case(Runner& R, const Layer& L, const CpuLayer& W, const std::vector<float>& x, const Caches& c,
                     const CaseSpec& cs) {
    std::printf("== %s (layer %u, M=%u, offset=%u, %s)\n", cs.name, L.idx, cs.M, c.n,
                cs.sparse ? "sparse" : "dense");
    std::printf("  byte_rem: q_norm=%u k_norm=%u iq_norm=%u ik_norm=%u q_proj.w=%u o_proj.w=%u qk.w=%u\n",
                L.qn.byte_rem, L.kn.byte_rem, L.iqn.byte_rem, L.ikn.byte_rem, L.q.w.byte_rem, L.o.w.byte_rem,
                L.qk.w.byte_rem);
    R.fill_caches(c);
    upload(R.x, x);
    std::memset(R.selected.data(), 0xFF, kMaxM * kTopk * sizeof(int));  // -1
    R.setup_pool(L, c.n / 4);
    double ms = R.run(L, cs.M, c.n, cs.sparse, cs.run_idx);
    std::printf("  gpu block time: %.3f ms\n", ms);
    Ref ref = cpu_forward(W, x, c, cs.M, cs.sparse, cs.run_idx);

    const float* out = static_cast<const float*>(R.attn_out.data());
    check_parity("attn_out vs CPU FP32", out, ref.attn_out.data(), size_t(cs.M) * kHid, cs.cpu_abs, cs.cpu_cos);
    if (cs.golden) check_parity("attn_out vs golden", out, cs.golden, size_t(cs.M) * kHid, cs.g_abs, cs.g_cos);

    const uint32_t nb = (c.n + cs.M) / 4;
    {
        const _Float16* bkh = static_cast<const _Float16*>(R.block_keys.data());
        std::vector<float> bkf(size_t(nb) * kIdxD);
        for (size_t i = 0; i < bkf.size(); ++i) bkf[i] = static_cast<float>(bkh[i]);
        // FP16 storage: reference is rounded to half identically; allow rare 1-ulp rounding flips.
        check_parity("idx_block_keys(fp16) vs CPU", bkf.data(), ref.block_keys.data(), size_t(nb) * kIdxD, 1e-2, 0.99999);
    }
    if (cs.run_idx) {
        const float* sc = static_cast<const float*>(R.scores.data());
        const int* sel = static_cast<const int*>(R.selected.data());
        for (uint32_t t = 0; t < cs.M; ++t) {
            const uint32_t cc = (c.n + t + 1) / 4;
            char lab[64];
            std::snprintf(lab, sizeof(lab), "scores row %u (cc=%u)", t, cc);
            check_parity(lab, sc + size_t(t) * kScoreStride, ref.scores[t].data(), cc, 2e-3, 0.99999);
            for (uint32_t b = cc; b < nb; ++b)
                CHECK(std::isinf(sc[size_t(t) * kScoreStride + b]) && sc[size_t(t) * kScoreStride + b] < 0,
                      "row %u block %u not -inf", t, b);
            std::set<int> got;
            size_t nneg = 0;
            for (uint32_t i = 0; i < kTopk; ++i) {
                int v = sel[size_t(t) * kTopk + i];
                if (v >= 0) got.insert(v);
                else ++nneg;
            }
            size_t expect = std::min<size_t>(cc, kTopk);
            size_t hit = 0;
            for (int v : ref.sel[t]) hit += got.count(v);
            std::printf("  row %u selected recall %zu/%zu (gpu distinct=%zu, pad=%zu)\n", t, hit, expect, got.size(),
                        nneg);
            CHECK(got.size() == expect && hit == expect && nneg == kTopk - expect, "row %u top-k set mismatch", t);
        }
    }
}

// Direct top-k stress with injected scores (ties, large block counts).
static void topk_stress(Runner& R, const Layer& L, const char* name, uint32_t offset, uint32_t M, int mode) {
    const uint32_t nb_max = (offset + M) / 4;
    float* sc = static_cast<float*>(R.scores.data());
    for (uint32_t t = 0; t < M; ++t)
        for (uint32_t b = 0; b < kScoreStride; ++b) {
            float v;
            if (b >= (offset + t + 1) / 4) v = 1e30f;  // poison: must never be read
            else if (mode == 0) v = float(int(hrand(77, t, b) * 4.0f + 4.0f) & 7);  // 8 levels -> huge ties
            else if (mode == 1) v = 1.25f;                                           // all equal
            else v = hrand(88, t, b) * 3.0f;                                         // continuous
            sc[size_t(t) * kScoreStride + b] = v;
        }
    std::memset(R.selected.data(), 0x7F, kMaxM * kTopk * sizeof(int));
    std::string err;
    CHECK(R.batch.begin(&err), "begin: %s", err.c_str());
    QsaParams p = R.params(L, M, offset, true);
    R.disp(R.pso_topk, {R.scores.gpu_address(), R.selected.gpu_address()}, p, MTLSizeMake(M, 1, 1),
           MTLSizeMake(256, 1, 1), "topk(stress)");
    CHECK(R.batch.end_and_wait(nullptr, &err), "end_and_wait: %s", err.c_str());
    const int* sel = static_cast<const int*>(R.selected.data());
    bool all_ok = true;
    for (uint32_t t = 0; t < M; ++t) {
        const uint32_t cc = (offset + t + 1) / 4;
        std::set<int> got;
        bool valid = true;
        for (uint32_t i = 0; i < kTopk; ++i) {
            int v = sel[size_t(t) * kTopk + i];
            if (v < 0 || uint32_t(v) >= cc) valid = false;
            else got.insert(v);
        }
        float min_sel = INFINITY, max_unsel = -INFINITY;
        for (uint32_t b = 0; b < cc; ++b) {
            float v = sc[size_t(t) * kScoreStride + b];
            if (got.count(int(b))) min_sel = std::min(min_sel, v);
            else max_unsel = std::max(max_unsel, v);
        }
        bool ok = valid && got.size() == kTopk && min_sel >= max_unsel;
        all_ok = all_ok && ok;
        CHECK(ok, "%s row %u: valid=%d distinct=%zu min_sel=%g max_unsel=%g", name, t, int(valid), got.size(),
              min_sel, max_unsel);
    }
    std::printf("  topk stress %-22s cc up to %u: %s\n", name, nb_max, all_ok ? "ok" : "FAIL");
}

using Npz = std::unordered_map<std::string, NpyArray>;

static bool npz_floats(const Npz& z, const std::string& k, std::vector<float>* out) {
    auto it = z.find(k);
    if (it == z.end()) {
        CHECK(false, "missing npz key %s", k.c_str());
        return false;
    }
    const NpyArray& a = it->second;
    size_t n = a.numel();
    out->assign(n, 0.0f);
    if (a.descr == "<i8" || a.descr == "i8") {
        for (size_t i = 0; i < n; ++i) (*out)[i] = float(a.as_i64()[i]);
    } else {
        *out = a.to_f32_vec();
        if (!out->empty() && std::isnan((*out)[0])) {
            CHECK(false, "key %s unsupported dtype %s", k.c_str(), a.descr.c_str());
            return false;
        }
    }
    return true;
}

static bool load_golden_case(const Npz& z, uint32_t M, std::vector<float>* x, Caches* c, std::vector<float>* out) {
    std::vector<float> kb, vb, ik, ip, off;
    if (!npz_floats(z, "l3_attn_hc_mixed", x) || !npz_floats(z, "l3_qsa_k_before", &kb) ||
        !npz_floats(z, "l3_qsa_v_before", &vb) || !npz_floats(z, "l3_qsa_idx_k_before", &ik) ||
        !npz_floats(z, "l3_qsa_idx_pos_before", &ip) || !npz_floats(z, "l3_qsa_offset_before", &off) ||
        !npz_floats(z, "l3_attn_out", out))
        return false;
    uint32_t n = uint32_t(off.at(0));
    CHECK(x->size() == size_t(M) * kHid, "x numel %zu", x->size());
    CHECK(kb.size() == size_t(2) * n * kD && vb.size() == kb.size(), "k/v numel %zu (n=%u)", kb.size(), n);
    CHECK(ik.size() == size_t(n) * kIdxD && ip.size() == n, "idx cache numel");
    CHECK(out->size() == size_t(M) * kHid, "attn_out numel");
    if (g_fail) return false;
    c->n = n;
    c->k = kb;
    c->v = vb;
    c->idxk = ik;
    c->pos.resize(n);
    for (uint32_t i = 0; i < n; ++i) c->pos[i] = int32_t(ip[i]);
    return true;
}

static void bench(Runner& R, const Layer& L, const char* name, uint32_t M, uint32_t offset, bool sparse) {
    Caches c = make_syn_caches(offset, 5);
    std::vector<float> x = make_syn_x(M, 5);
    R.fill_caches(c);
    upload(R.x, x);
    R.setup_pool(L, offset / 4);
    for (int i = 0; i < 10; ++i) R.run(L, M, offset, sparse, sparse);
    double tot = 0, mn = 1e30;
    const int iters = 50;
    for (int i = 0; i < iters; ++i) {
        double ms = R.run(L, M, offset, sparse, sparse);
        tot += ms;
        mn = std::min(mn, ms);
    }
    std::printf("bench %-34s M=%u offset=%4u %-6s avg_ms=%.3f min_ms=%.3f\n", name, M, offset,
                sparse ? "sparse" : "dense", tot / iters, mn);
}

// ------------------------------------------------------------------------------------------
// Turbo sparse-QSA GQA-8 prefill kernel + MTP cache-only prep kernels (kernel-level parity).
// ------------------------------------------------------------------------------------------
static void test_gqa8_and_cache_only(Runner& R, const Layer& L, uint32_t M, uint32_t offset, bool holes) {
    MetalCtx& ctx = *R.ctx;
    std::string err;
    auto pso_gqa8 = ctx.pipeline("qsa.metal", "qsa_sdpa_sparse_gqa8", &err);
    auto pso_kv = ctx.pipeline("qsa.metal", "qsa_prep_kv_rope", &err);
    auto pso_ik = ctx.pipeline("qsa.metal", "qsa_indexer_prep_k", &err);
    CHECK(pso_gqa8 && pso_kv && pso_ik, "pipelines: %s", err.c_str());
    if (!pso_gqa8 || !pso_kv || !pso_ik) return;
    std::printf("== gqa8 / cache-only parity (M=%u offset=%u holes=%d)\n", M, offset, int(holes));
    auto fb = [&](size_t n) { return ctx.alloc_buffer(n * sizeof(float)); };
    GpuBuffer Qb = fb(size_t(M) * kHq * kD), qpo = fb(size_t(M) * kHq * 512), sel = fb(size_t(M) * kTopk),
              o_ref = fb(size_t(M) * kHq * kD), o_new = fb(size_t(M) * kHq * kD);
    GpuBuffer kc = ctx.alloc_buffer(size_t(2) * kCacheStride * kD * 2), vc = ctx.alloc_buffer(size_t(2) * kCacheStride * kD * 2);
    CHECK(Qb.ok() && qpo.ok() && sel.ok() && o_ref.ok() && o_new.ok() && kc.ok() && vc.ok(), "alloc");
    if (g_fail) return;
    float* qf = static_cast<float*>(Qb.data());
    for (size_t i = 0; i < size_t(M) * kHq * kD; ++i) qf[i] = 0.8f * hrand(901, uint32_t(i >> 8), uint32_t(i & 255));
    float* gf = static_cast<float*>(qpo.data());
    for (size_t i = 0; i < size_t(M) * kHq * 512; ++i) gf[i] = 2.0f * hrand(902, uint32_t(i >> 9), uint32_t(i & 511));
    _Float16* kh = static_cast<_Float16*>(kc.data());
    _Float16* vh = static_cast<_Float16*>(vc.data());
    const uint32_t n = offset + M;
    for (uint32_t h = 0; h < 2; ++h)
        for (uint32_t t = 0; t < n; ++t)
            for (uint32_t d = 0; d < kD; ++d) {
                kh[(size_t(h) * kCacheStride + t) * kD + d] = static_cast<_Float16>(1.5f * hrand(903 + h, t, d));
                vh[(size_t(h) * kCacheStride + t) * kD + d] = static_cast<_Float16>(hrand(913 + h, t, d));
            }
    int* sp = static_cast<int*>(sel.data());
    for (uint32_t t = 0; t < M; ++t) {
        const uint32_t cc = (offset + t + 1) / 4;
        const uint32_t cnt = std::min<uint32_t>(cc, kTopk);
        // distinct valid blocks: stride-permute [0, cc) deterministically
        for (uint32_t i = 0; i < kTopk; ++i) sp[size_t(t) * kTopk + i] = -1;
        for (uint32_t i = 0; i < cnt; ++i) sp[size_t(t) * kTopk + i] = int((i * 7u + t) % cc);
        // (i*7 mod cc is a bijection when gcd(7,cc)==1; otherwise duplicates would double-count in both kernels equally.)
        if (holes && (t % 3u == 0u)) {
            sp[size_t(t) * kTopk + 5] = -1;
            sp[size_t(t) * kTopk + 100] = -1;
        }
    }
    const QsaParams p = R.params(L, M, offset, true);
    CHECK(R.batch.begin(&err), "begin: %s", err.c_str());
    R.disp(R.pso_sdpa, {Qb.gpu_address(), qpo.gpu_address(), kc.gpu_address(), vc.gpu_address(), sel.gpu_address(), o_ref.gpu_address()},
           p, MTLSizeMake(M * kHq, 1, 1), MTLSizeMake(256, 1, 1), "sdpa_gated(ref)");
    R.batch.barrier();
    R.disp(pso_gqa8, {Qb.gpu_address(), qpo.gpu_address(), kc.gpu_address(), vc.gpu_address(), sel.gpu_address(), o_new.gpu_address()},
           p, MTLSizeMake(M * 2, 1, 1), MTLSizeMake(256, 1, 1), "sdpa_sparse_gqa8");
    CHECK(R.batch.end_and_wait(nullptr, &err), "end_and_wait: %s", err.c_str());
    check_parity("gqa8 vs qsa_sdpa_gated", static_cast<const float*>(o_new.data()), static_cast<const float*>(o_ref.data()),
                 size_t(M) * kHq * kD, 1e-4, 0.999999);

    // ---- cache-only prep vs full prep: bit-identical cache rows ----
    GpuBuffer kraw = fb(size_t(M) * 512), vraw = fb(size_t(M) * 512), iqk = fb(size_t(M) * 5 * kIdxD),
              Qdump = fb(size_t(M) * kHq * kD), iq = fb(size_t(M) * 4 * kIdxD);
    GpuBuffer kcA = ctx.alloc_buffer(size_t(2) * kCacheStride * kD * 2), vcA = ctx.alloc_buffer(size_t(2) * kCacheStride * kD * 2),
              kcB = ctx.alloc_buffer(size_t(2) * kCacheStride * kD * 2), vcB = ctx.alloc_buffer(size_t(2) * kCacheStride * kD * 2),
              ikA = ctx.alloc_buffer(size_t(kCacheStride) * kIdxD * 2), ikB = ctx.alloc_buffer(size_t(kCacheStride) * kIdxD * 2),
              ipA = fb(kCacheStride), ipB = fb(kCacheStride);
    CHECK(kraw.ok() && vraw.ok() && iqk.ok() && Qdump.ok() && iq.ok() && kcA.ok() && vcA.ok() && kcB.ok() && vcB.ok() &&
              ikA.ok() && ikB.ok() && ipA.ok() && ipB.ok(), "alloc2");
    if (g_fail) return;
    float* kr = static_cast<float*>(kraw.data());
    float* vr = static_cast<float*>(vraw.data());
    for (size_t i = 0; i < size_t(M) * 512; ++i) {
        kr[i] = 1.3f * hrand(931, uint32_t(i >> 8), uint32_t(i & 255));
        vr[i] = hrand(932, uint32_t(i >> 8), uint32_t(i & 255));
    }
    float* iqf = static_cast<float*>(iqk.data());
    for (size_t i = 0; i < size_t(M) * 5 * kIdxD; ++i) iqf[i] = 2.0f * hrand(933, uint32_t(i >> 7), uint32_t(i & 127));
    std::memset(kcA.data(), 0, kcA.size); std::memset(vcA.data(), 0, vcA.size);
    std::memset(kcB.data(), 0, kcB.size); std::memset(vcB.data(), 0, vcB.size);
    std::memset(ikA.data(), 0, ikA.size); std::memset(ikB.data(), 0, ikB.size);
    std::memset(ipA.data(), 0, ipA.size); std::memset(ipB.data(), 0, ipB.size);
    const QsaParams p2 = R.params(L, M, offset, false);
    CHECK(R.batch.begin(&err), "begin: %s", err.c_str());
    R.disp(R.pso_prep, {qpo.gpu_address(), kraw.gpu_address(), vraw.gpu_address(), L.qn.gpu_address, L.kn.gpu_address,
                        Qdump.gpu_address(), kcA.gpu_address(), vcA.gpu_address()}, p2, MTLSizeMake(M * 18, 1, 1), MTLSizeMake(256, 1, 1), "prep_full");
    R.disp(R.pso_iprep, {iqk.gpu_address(), L.iqn.gpu_address, iq.gpu_address(), ikA.gpu_address(), ipA.gpu_address()}, p2,
           MTLSizeMake(M * 5, 1, 1), MTLSizeMake(128, 1, 1), "iprep_full");
    R.disp(pso_kv, {kraw.gpu_address(), vraw.gpu_address(), L.kn.gpu_address, kcB.gpu_address(), vcB.gpu_address()}, p2,
           MTLSizeMake(M * 2, 1, 1), MTLSizeMake(256, 1, 1), "prep_kv");
    R.disp(pso_ik, {iqk.gpu_address(), ikB.gpu_address(), ipB.gpu_address()}, p2, MTLSizeMake(M, 1, 1), MTLSizeMake(128, 1, 1), "iprep_k");
    CHECK(R.batch.end_and_wait(nullptr, &err), "end_and_wait: %s", err.c_str());
    const bool kv_same = std::memcmp(kcA.data(), kcB.data(), kcA.size) == 0 && std::memcmp(vcA.data(), vcB.data(), vcA.size) == 0;
    const bool ik_same = std::memcmp(ikA.data(), ikB.data(), ikA.size) == 0 && std::memcmp(ipA.data(), ipB.data(), ipA.size) == 0;
    std::printf("  cache-only K/V bit-identical: %s, indexer K/pos bit-identical: %s\n", kv_same ? "yes" : "NO", ik_same ? "yes" : "NO");
    CHECK(kv_same, "qsa_prep_kv_rope differs from qsa_prep_qkv_rope K/V");
    CHECK(ik_same, "qsa_indexer_prep_k differs from qsa_indexer_prep K/pos");
}

// ------------------------------------------------------------------------------------------
// N3: Q8/g64 symmetric KV cache (qsa_prep_q8 + the 4 Q8 SDPA read kernels) vs the FP16 kernels.
// ------------------------------------------------------------------------------------------
static void test_kv_q8(Runner& R, const Layer& L) {
    MetalCtx& ctx = *R.ctx;
    std::string err;
    auto pso_prep_q8 = ctx.pipeline("qsa.metal", "qsa_prep_q8", &err);
    auto pso_pf_q8 = ctx.pipeline("qsa.metal", "qsa_sdpa_prefill_q8", &err);
    auto pso_g8_q8 = ctx.pipeline("qsa.metal", "qsa_sdpa_sparse_gqa8_q8", &err);
    auto pso_m4_q8 = ctx.pipeline("qsa.metal", "qsa_sdpa_m4_q8", &err);
    auto pso_s_q8 = ctx.pipeline("qsa.metal", "qsa_sdpa_q8", &err);
    CHECK(pso_prep_q8 && pso_pf_q8 && pso_g8_q8 && pso_m4_q8 && pso_s_q8, "q8 pipelines: %s", err.c_str());
    if (!pso_prep_q8 || !pso_pf_q8 || !pso_g8_q8 || !pso_m4_q8 || !pso_s_q8) return;
    auto fb = [&](size_t n) { return ctx.alloc_buffer(n * sizeof(float)); };
    const size_t kvh = size_t(2) * kCacheStride * kD;  // elements per K or V cache
    const size_t scn = size_t(2) * kCacheStride * 4;   // scales per K or V cache

    // ---- (A) qsa_prep_q8 vs qsa_prep_qkv_rope: identical Q, K/V within the Q8/g64 quantization bound ----
    {
        const uint32_t M = 16, offset = 24;
        std::printf("== kv-q8 prep parity (M=%u offset=%u)\n", M, offset);
        GpuBuffer qpo = fb(size_t(M) * kHq * 512), kraw = fb(size_t(M) * 512), vraw = fb(size_t(M) * 512);
        GpuBuffer Qa = fb(size_t(M) * kHq * kD), Qb = fb(size_t(M) * kHq * kD);
        GpuBuffer kc16 = ctx.alloc_buffer(kvh * 2), vc16 = ctx.alloc_buffer(kvh * 2);
        GpuBuffer kc8 = ctx.alloc_buffer(kvh), vc8 = ctx.alloc_buffer(kvh);
        GpuBuffer ks = ctx.alloc_buffer(scn * 2), vs = ctx.alloc_buffer(scn * 2);
        CHECK(qpo.ok() && kraw.ok() && vraw.ok() && Qa.ok() && Qb.ok() && kc16.ok() && vc16.ok() && kc8.ok() &&
                  vc8.ok() && ks.ok() && vs.ok(), "q8 prep alloc");
        if (g_fail) return;
        float* qf = static_cast<float*>(qpo.data());
        for (size_t i = 0; i < size_t(M) * kHq * 512; ++i) qf[i] = hrand(951, uint32_t(i >> 9), uint32_t(i & 511));
        float* kr = static_cast<float*>(kraw.data());
        float* vr = static_cast<float*>(vraw.data());
        for (size_t i = 0; i < size_t(M) * 512; ++i) {
            kr[i] = 1.3f * hrand(952, uint32_t(i >> 8), uint32_t(i & 255));
            vr[i] = hrand(953, uint32_t(i >> 8), uint32_t(i & 255));
        }
        for (uint32_t d = 0; d < 64; ++d) vr[d] = 0.0f;  // token 0 / head 0 / group 0 all-zero V => scale 0, q 0
        std::memset(kc16.data(), 0, kc16.size); std::memset(vc16.data(), 0, vc16.size);
        std::memset(kc8.data(), 0, kc8.size); std::memset(vc8.data(), 0, vc8.size);
        std::memset(ks.data(), 0, ks.size); std::memset(vs.data(), 0, vs.size);
        const QsaParams p = R.params(L, M, offset, false);
        CHECK(R.batch.begin(&err), "begin: %s", err.c_str());
        R.disp(R.pso_prep, {qpo.gpu_address(), kraw.gpu_address(), vraw.gpu_address(), L.qn.gpu_address, L.kn.gpu_address,
                            Qa.gpu_address(), kc16.gpu_address(), vc16.gpu_address()}, p, MTLSizeMake(M * 18, 1, 1),
               MTLSizeMake(256, 1, 1), "prep_fp16");
        R.disp(pso_prep_q8, {qpo.gpu_address(), kraw.gpu_address(), vraw.gpu_address(), L.qn.gpu_address, L.kn.gpu_address,
                             Qb.gpu_address(), kc8.gpu_address(), vc8.gpu_address(), ks.gpu_address(), vs.gpu_address()}, p,
               MTLSizeMake(M * 18, 1, 1), MTLSizeMake(256, 1, 1), "prep_q8");
        CHECK(R.batch.end_and_wait(nullptr, &err), "end_and_wait: %s", err.c_str());
        CHECK(std::memcmp(Qa.data(), Qb.data(), Qa.size) == 0, "qsa_prep_q8 Q differs from qsa_prep_qkv_rope");
        const int8_t* k8 = static_cast<const int8_t*>(kc8.data());
        const int8_t* v8 = static_cast<const int8_t*>(vc8.data());
        const _Float16* ksh = static_cast<const _Float16*>(ks.data());
        const _Float16* vsh = static_cast<const _Float16*>(vs.data());
        const _Float16* k16 = static_cast<const _Float16*>(kc16.data());
        const _Float16* v16 = static_cast<const _Float16*>(vc16.data());
        std::vector<float> dqk, rfk, dqv, rfv;
        size_t bad = 0, zero_ok = 0;
        for (uint32_t h = 0; h < 2; ++h)
            for (uint32_t t = 0; t < M; ++t) {
                const size_t tok = size_t(h) * kCacheStride + offset + t;
                for (uint32_t d = 0; d < kD; ++d) {
                    const float sk = float(ksh[tok * 4 + (d >> 6)]);
                    const float sv = float(vsh[tok * 4 + (d >> 6)]);
                    const int qk = k8[tok * kD + d], qv = v8[tok * kD + d];
                    if (qk < -127 || qk > 127 || qv < -127 || qv > 127 || sk < 0.0f || sv < 0.0f) ++bad;
                    const float dk = float(qk) * sk, dv = float(qv) * sv;
                    const float rk = float(k16[tok * kD + d]), rv = float(v16[tok * kD + d]);
                    // |x - dq| <= scale/2 (+ FP16 rounding of the reference / half-rounded scale)
                    if (std::fabs(dk - rk) > 0.51f * sk + 2e-3f * std::fabs(rk) + 1e-6f) ++bad;
                    if (std::fabs(dv - rv) > 0.51f * sv + 2e-3f * std::fabs(rv) + 1e-6f) ++bad;
                    dqk.push_back(dk); rfk.push_back(rk); dqv.push_back(dv); rfv.push_back(rv);
                }
            }
        {
            const size_t tok0 = size_t(0) * kCacheStride + offset + 0;  // zero V group => scale 0, q 0
            bool z = float(vsh[tok0 * 4 + 0]) == 0.0f;
            for (uint32_t d = 0; d < 64; ++d) z = z && v8[tok0 * kD + d] == 0;
            zero_ok = z ? 1 : 0;
        }
        CHECK(bad == 0, "qsa_prep_q8 quantization bound violated %zu times", bad);
        CHECK(zero_ok == 1, "all-zero V group must have scale 0 and q 0");
        check_parity("prep_q8 dequant K vs fp16", dqk.data(), rfk.data(), dqk.size(), 5e-2, 0.999);
        check_parity("prep_q8 dequant V vs fp16", dqv.data(), rfv.data(), dqv.size(), 2e-2, 0.999);
    }

    // ---- (B) the 4 Q8 SDPA read kernels vs the FP16 qsa_sdpa_gated reference ----
    struct SdpaCase { const char* name; uint32_t M, offset; bool sparse, holes; };
    const SdpaCase cases[] = {
        {"dense M=1 off=40", 1, 40, false, false},
        {"dense M=4 off=37", 4, 37, false, false},
        {"dense M=64 off=0 (prefill)", 64, 0, false, false},
        {"dense M=40 off=24 (prefill)", 40, 24, false, false},
        {"sparse M=16 off=2400 holes", 16, 2400, true, true},
        {"sparse M=9 off=2100", 9, 2100, true, false},
        {"sparse M=4 off=2556", 4, 2556, true, false},
    };
    for (const SdpaCase& c : cases) {
        const uint32_t M = c.M, offset = c.offset;
        std::printf("== kv-q8 sdpa parity: %s\n", c.name);
        GpuBuffer Qb = fb(size_t(M) * kHq * kD), qpo = fb(size_t(M) * kHq * 512), sel = fb(size_t(M) * kTopk),
                  o_ref = fb(size_t(M) * kHq * kD), o_new = fb(size_t(M) * kHq * kD);
        GpuBuffer kc = ctx.alloc_buffer(kvh * 2), vc = ctx.alloc_buffer(kvh * 2);
        GpuBuffer kc8 = ctx.alloc_buffer(kvh), vc8 = ctx.alloc_buffer(kvh);
        GpuBuffer ks = ctx.alloc_buffer(scn * 2), vs = ctx.alloc_buffer(scn * 2);
        CHECK(Qb.ok() && qpo.ok() && sel.ok() && o_ref.ok() && o_new.ok() && kc.ok() && vc.ok() && kc8.ok() && vc8.ok() &&
                  ks.ok() && vs.ok(), "alloc");
        if (g_fail) return;
        float* qf = static_cast<float*>(Qb.data());
        for (size_t i = 0; i < size_t(M) * kHq * kD; ++i) qf[i] = 0.8f * hrand(961, uint32_t(i >> 8), uint32_t(i & 255));
        float* gf = static_cast<float*>(qpo.data());
        for (size_t i = 0; i < size_t(M) * kHq * 512; ++i) gf[i] = 2.0f * hrand(962, uint32_t(i >> 9), uint32_t(i & 511));
        _Float16* kh = static_cast<_Float16*>(kc.data());
        _Float16* vh = static_cast<_Float16*>(vc.data());
        int8_t* k8 = static_cast<int8_t*>(kc8.data());
        int8_t* v8 = static_cast<int8_t*>(vc8.data());
        _Float16* ksh = static_cast<_Float16*>(ks.data());
        _Float16* vsh = static_cast<_Float16*>(vs.data());
        const uint32_t n = offset + M;
        // FP16 reference cache = the exact values; Q8 cache = CPU Q8/g64 quantization of the same values.
        auto quant = [&](const float* x, int8_t* q, _Float16* sc) {
            for (uint32_t g = 0; g < 4; ++g) {
                float amax = 0.0f;
                for (uint32_t i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(x[g * 64 + i]));
                const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
                sc[g] = static_cast<_Float16>(s);
                for (uint32_t i = 0; i < 64; ++i)
                    q[g * 64 + i] = s > 0.0f ? static_cast<int8_t>(std::min(127.0f, std::max(-127.0f, std::rint(x[g * 64 + i] / s)))) : 0;
            }
        };
        float kt[kD], vt[kD];
        for (uint32_t h = 0; h < 2; ++h)
            for (uint32_t t = 0; t < n; ++t) {
                const size_t tok = size_t(h) * kCacheStride + t;
                for (uint32_t d = 0; d < kD; ++d) {
                    kt[d] = 1.5f * hrand(963 + h, t, d);
                    vt[d] = hrand(973 + h, t, d);
                    kh[tok * kD + d] = static_cast<_Float16>(kt[d]);
                    vh[tok * kD + d] = static_cast<_Float16>(vt[d]);
                }
                quant(kt, k8 + tok * kD, ksh + tok * 4);
                quant(vt, v8 + tok * kD, vsh + tok * 4);
            }
        int* sp = static_cast<int*>(sel.data());
        for (uint32_t t = 0; t < M; ++t) {
            for (uint32_t i = 0; i < kTopk; ++i) sp[size_t(t) * kTopk + i] = -1;
            if (!c.sparse) continue;
            const uint32_t cc = (offset + t + 1) / 4;
            const uint32_t cnt = std::min<uint32_t>(cc, kTopk);
            for (uint32_t i = 0; i < cnt; ++i) sp[size_t(t) * kTopk + i] = int((i * 7u + t) % cc);
            if (c.holes && (t % 3u == 0u)) {
                sp[size_t(t) * kTopk + 5] = -1;
                sp[size_t(t) * kTopk + 100] = -1;
            }
        }
        const QsaParams p = R.params(L, M, offset, c.sparse);
        auto run = [&](id<MTLComputePipelineState> pso, MTLSize grid, MTLSize tg, const char* what, bool with_sel) {
            std::memset(o_new.data(), 0, o_new.size);
            CHECK(R.batch.begin(&err), "begin: %s", err.c_str());
            if (with_sel)
                R.disp(pso, {Qb.gpu_address(), qpo.gpu_address(), kc8.gpu_address(), vc8.gpu_address(), sel.gpu_address(),
                             o_new.gpu_address(), ks.gpu_address(), vs.gpu_address()}, p, grid, tg, what);
            else
                R.disp(pso, {Qb.gpu_address(), qpo.gpu_address(), kc8.gpu_address(), vc8.gpu_address(), o_new.gpu_address(),
                             ks.gpu_address(), vs.gpu_address()}, p, grid, tg, what);
            CHECK(R.batch.end_and_wait(nullptr, &err), "end_and_wait: %s", err.c_str());
            check_parity(what, static_cast<const float*>(o_new.data()), static_cast<const float*>(o_ref.data()),
                         size_t(M) * kHq * kD, 2e-2, 0.999);
        };
        CHECK(R.batch.begin(&err), "begin: %s", err.c_str());
        R.disp(R.pso_sdpa, {Qb.gpu_address(), qpo.gpu_address(), kc.gpu_address(), vc.gpu_address(), sel.gpu_address(),
                            o_ref.gpu_address()}, p, MTLSizeMake(M * kHq, 1, 1), MTLSizeMake(256, 1, 1), "sdpa_gated(ref)");
        CHECK(R.batch.end_and_wait(nullptr, &err), "end_and_wait: %s", err.c_str());
        run(pso_s_q8, MTLSizeMake(M * kHq, 1, 1), MTLSizeMake(256, 1, 1), "qsa_sdpa_q8", true);
        run(pso_m4_q8, MTLSizeMake(M * 4, 1, 1), MTLSizeMake(256, 1, 1), "qsa_sdpa_m4_q8", true);
        if (c.sparse && M >= 7)
            run(pso_g8_q8, MTLSizeMake(M * 2, 1, 1), MTLSizeMake(256, 1, 1), "qsa_sdpa_sparse_gqa8_q8", true);
        if (!c.sparse && M >= 16)
            run(pso_pf_q8, MTLSizeMake(16, (M + 15) / 16, 1), MTLSizeMake(128, 1, 1), "qsa_sdpa_prefill_q8", false);
    }
}

int main() {
    @autoreleasepool {
        std::string err;
        MetalCtx ctx;
        CHECK(ctx.init("", false, &err), "metal init: %s", err.c_str());
        if (g_fail) return 1;
        CHECK(ctx.metal4_queue_ok(), "native Metal 4 queue required: %s", ctx.metal4_status().c_str());
        if (g_fail) return 1;

        SafetensorsModel model;
        CHECK(model.open(kModelDir, &err), "model open: %s", err.c_str());
        if (g_fail) return 1;

        Runner R;
        CHECK(R.init(&ctx, &err), "runner init: %s", err.c_str());
        if (g_fail) return 1;

        Layer L3, L39;
        CHECK(load_layer(ctx, model, 3, &L3, &err), "layer 3: %s", err.c_str());
        CHECK(load_layer(ctx, model, 39, &L39, &err), "layer 39: %s", err.c_str());
        if (g_fail) return 1;
        std::printf("layer 3 q_norm byte_rem=%u; layer 39 q_norm=%u k_norm=%u iq_norm=%u ik_norm=%u\n",
                    L3.qn.byte_rem, L39.qn.byte_rem, L39.kn.byte_rem, L39.iqn.byte_rem, L39.ikn.byte_rem);

        std::printf("loading CPU FP32 reference weights...\n");
        CpuLayer W3 = load_cpu_layer(model, 3);
        CpuLayer W39 = load_cpu_layer(model, 39);

        // 1+2. Layer 3 golden parity, M=1 and M=4 (dense causal).
        for (uint32_t M : {1u, 4u}) {
            Npz z;
            std::string zp = std::string(kGoldenDir) + (M == 1 ? "/subblocks_m1.npz" : "/subblocks_m4.npz");
            CHECK(load_npz_file(zp, &z, &err), "%s", err.c_str());
            if (g_fail) return 1;
            std::vector<float> x, gold;
            Caches c;
            if (!load_golden_case(z, M, &x, &c, &gold)) return 1;
            CaseSpec cs{M == 1 ? "L3 golden M=1" : "L3 golden M=4", M, false, true};
            cs.golden = gold.data();
            cs.g_abs = (M == 1) ? 2e-2 : 3e-2;
            run_case(R, L3, W3, x, c, cs);
        }

        // 3. Layer 39 (byte_rem==3 shard) M=1, synthetic, dense + full indexer path.
        {
            Caches c = make_syn_caches(40, 100);
            CaseSpec cs{"L39 synthetic", 1, false, true};
            run_case(R, L39, W39, make_syn_x(1, 100), c, cs);
        }

        // 4. Sparse Lightning Indexer at key_len=2560 (640 blocks > 512).
        {
            Caches c = make_syn_caches(2556, 200);
            CaseSpec cs{"L3 sparse offset=2556", 4, true, true};
            cs.cpu_cos = 0.99999;
            run_case(R, L3, W3, make_syn_x(4, 200), c, cs);
        }
        {
            Caches c = make_syn_caches(2559, 300);
            CaseSpec cs{"L3 sparse offset=2559", 1, true, true};
            cs.cpu_cos = 0.99999;
            run_case(R, L3, W3, make_syn_x(1, 300), c, cs);
        }
        {
            Caches c = make_syn_caches(2556, 400);
            CaseSpec cs{"L39 sparse offset=2556", 4, true, true};
            cs.cpu_cos = 0.99999;
            run_case(R, L39, W39, make_syn_x(4, 400), c, cs);
        }

        // Turbo: sparse GQA-8 prefill kernel + MTP cache-only prep kernels.
        test_gqa8_and_cache_only(R, L3, 16, 2400, true);   // tail_len covers 0..3, all 512 slots valid + holes
        test_gqa8_and_cache_only(R, L3, 16, 2100, false);  // cc ~ 525..529 (barely sparse)
        test_gqa8_and_cache_only(R, L39, 9, 1996, true);   // cc < 512 -> trailing -1 sentinels (kernel-level)
        test_gqa8_and_cache_only(R, L3, 64, 2500, false);
        if (g_fail) return 1;

        // N3: Q8/g64 symmetric KV cache kernels (qsa_prep_q8 + 4 Q8 SDPA kernels) vs the FP16 kernels.
        test_kv_q8(R, L3);
        if (g_fail) return 1;

        // Top-k stress: ties / all-equal / 8K blocks.
        std::printf("== top-k stress\n");
        topk_stress(R, L3, "8-level ties cc=3000", 11999, 2, 0);
        topk_stress(R, L3, "all-equal cc=1000", 3999, 2, 1);
        topk_stress(R, L3, "continuous cc=8192", 32765, 3, 2);
        topk_stress(R, L3, "8-level ties cc=8192", 32765, 4, 0);
        topk_stress(R, L3, "cc=513 boundary", 2051, 2, 0);

        // 5. Microbenchmarks.
        std::printf("== microbench (one Metal4Batch per attention block, incl. commit/wait; 10 warmup + 50 timed)\n");
        bench(R, L3, "L3 qsa block", 1, 40, false);
        bench(R, L3, "L3 qsa block", 4, 40, false);
        bench(R, L3, "L3 qsa block", 1, 2559, true);
        bench(R, L3, "L3 qsa block", 4, 2556, true);

        std::printf(g_fail ? "test_qsa: FAILED (%d)\n" : "test_qsa: PASS\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
