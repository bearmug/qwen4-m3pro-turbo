// test_ple.mm - B2.6 parity + benchmark: host PLE hash/gather (async SSD prefetch), GPU gated dilated conv,
// MTP fuse_inputs. PLE shards stay CPU-mmap only (never wrapped for the GPU).
#import <Foundation/Foundation.h>
#include <mach/mach.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "../shaders/qmm_common.h"
#include "../src/metal_ctx.h"
#include "../src/ple_prefetch.h"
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

// Must match PleParams / MtpNormParams in shaders/ple.metal byte-for-byte.
struct PleParams {
    uint32_t M, nk_rem, nq_rem, nc_rem, conv_rem, p0, p1, p2;
};
struct MtpNormParams {
    uint32_t M, D, w_rem, pad;
};

static constexpr uint32_t kPleDim = 2048, kHid = 8192, kState = 9;
static const std::string P = "language_model.model.layers.1.ple.";
static const std::string MTP = "mtp.";

using Npz = std::unordered_map<std::string, NpyArray>;

// ------------------------------------------------------------------------------------------------
// helpers
// ------------------------------------------------------------------------------------------------
static float bf16_f(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint32_t u32_at(const uint8_t* base, size_t idx) {
    uint32_t v;
    std::memcpy(&v, base + idx * 4, 4);
    return v;
}

static std::string resolve(const SafetensorsModel& m, std::initializer_list<std::string> cands) {
    for (const auto& c : cands)
        if (m.find(c)) return c;
    return std::string();
}

static std::vector<float> read_bf16_vec(const SafetensorsModel& m, const std::string& name, size_t n) {
    std::vector<float> v;
    const TensorInfo* t = m.find(name);
    if (!t || t->dtype != "BF16" || t->nbytes < n * 2) {
        CHECK(false, "bad bf16 tensor %s", name.c_str());
        return v;
    }
    v.resize(n);
    for (size_t i = 0; i < n; ++i) v[i] = bf16_f(t->ptr + i * 2);
    return v;
}

static std::vector<int64_t> to_i64(const NpyArray& a) {
    size_t n = a.numel();
    std::vector<int64_t> out(n, 0);
    if (a.descr == "<i8" || a.descr == "i8" || a.descr == "|i8") {
        std::memcpy(out.data(), a.raw.data(), n * 8);
    } else if (a.descr == "<i4" || a.descr == "i4" || a.descr == "|i4") {
        for (size_t i = 0; i < n; ++i) {
            int32_t v;
            std::memcpy(&v, a.raw.data() + i * 4, 4);
            out[i] = v;
        }
    } else if (a.descr == "<u4" || a.descr == "u4") {
        for (size_t i = 0; i < n; ++i) {
            uint32_t v;
            std::memcpy(&v, a.raw.data() + i * 4, 4);
            out[i] = v;
        }
    } else {
        CHECK(false, "unsupported int descr %s", a.descr.c_str());
    }
    return out;
}

static bool get(const Npz& z, const std::string& k, std::vector<float>* out, size_t expect) {
    auto it = z.find(k);
    if (it == z.end()) { CHECK(false, "missing npz key %s", k.c_str()); return false; }
    *out = it->second.to_f32_vec();
    if (out->size() != expect) { CHECK(false, "key %s numel=%zu expected %zu", k.c_str(), out->size(), expect); return false; }
    return true;
}

static bool get_ints(const Npz& z, const std::string& k, std::vector<int64_t>* out, size_t expect) {
    auto it = z.find(k);
    if (it == z.end()) { CHECK(false, "missing npz key %s", k.c_str()); return false; }
    *out = to_i64(it->second);
    if (out->size() != expect) { CHECK(false, "key %s numel=%zu expected %zu", k.c_str(), out->size(), expect); return false; }
    return true;
}

static void report(const char* label, const float* got, const float* ref, size_t n, double abs_lim, double cos_lim) {
    ParityStats st = compute_parity(got, ref, n);
    bool ok = std::isfinite(st.max_abs_err) && st.max_abs_err < abs_lim && st.cos_sim >= cos_lim;
    std::printf("  %-34s n=%zu max_abs=%.3e (<%.0e) cos=%.8f (>=%.6f) %s\n", label, n, st.max_abs_err, abs_lim,
                st.cos_sim, cos_lim, ok ? "ok" : "FAIL");
    CHECK(ok, "%s parity (max_abs=%g cos=%g idx=%zu)", label, st.max_abs_err, st.cos_sim, st.max_idx);
}

static std::vector<float> to_f(const std::vector<double>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = float(v[i]);
    return o;
}

static void upload(const GpuBuffer& b, const void* src, size_t bytes) { std::memcpy(b.data(), src, bytes); }

static double rss_mib() {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &cnt) != KERN_SUCCESS)
        return -1.0;
    return double(info.resident_size) / (1024.0 * 1024.0);
}

// ------------------------------------------------------------------------------------------------
// GPU projections
// ------------------------------------------------------------------------------------------------
struct Proj {
    uint32_t bits = 0, gs_shift = 0, K = 0, N = 0;
    TensorGpuView w, s, b;
};

static bool load_proj(MetalCtx& ctx, const SafetensorsModel& model, const std::string& prefix, uint32_t K, uint32_t N,
                      Proj* out, std::string* err) {
    out->K = K;
    out->N = N;
    out->w = ctx.tensor_view_by_name(model, prefix + ".weight", err);
    if (!out->w.ok) return false;
    const TensorInfo* st = model.find(prefix + ".scales");
    const TensorInfo* bt = model.find(prefix + ".biases");
    if (!st || !bt) {
        if (err) *err = "missing scales/biases: " + prefix;
        return false;
    }
    QuantInfo q = model.quant_for_module(prefix);
    out->bits = q.quantized() ? uint32_t(q.bits) : 4u;
    uint32_t gs = q.quantized() ? uint32_t(q.group_size) : 64u;
    uint32_t sh = 0;
    while ((1u << sh) < gs) ++sh;
    out->gs_shift = sh;
    out->s = ctx.tensor_view(model, *st);
    out->b = ctx.tensor_view(model, *bt);
    if (!out->s.ok || !out->b.ok) {
        if (err) *err = "failed to wrap scales/biases: " + prefix;
        return false;
    }
    return true;
}

struct Gpu {
    MetalCtx* ctx = nullptr;
    Metal4Batch batch;
    id<MTLComputePipelineState> g1 = nil, g4 = nil, tiled = nil, norm_gate = nil, conv = nil, mnorm = nil, mfuse = nil;

    bool init(MetalCtx* c, std::string* err) {
        ctx = c;
        g1 = ctx->pipeline("qmm.metal", "qmm_gemv_m1", err);
        g4 = ctx->pipeline("qmm.metal", "qmm_gemv_m4", err);
        tiled = ctx->pipeline("qmm.metal", "qmm_gemm_tiled", err);
        norm_gate = ctx->pipeline("ple.metal", "ple_norm_gate", err);
        conv = ctx->pipeline("ple.metal", "ple_dilated_conv_add", err);
        mnorm = ctx->pipeline("ple.metal", "mtp_rmsnorm_1p", err);
        mfuse = ctx->pipeline("ple.metal", "mtp_fuse_add", err);
        if (!g1 || !g4 || !tiled || !norm_gate || !conv || !mnorm || !mfuse) return false;
        return batch.init(ctx, 256 * 1024, err);
    }

    void qmm(uint32_t M, const Proj& p, uint64_t x, uint64_t y) {
        QmmParams q{};
        q.M = M;
        q.K = p.K;
        q.N = p.N;
        q.bits = p.bits;
        q.gs_shift = p.gs_shift;
        q.w_rem = p.w.byte_rem;
        q.s_rem = p.s.byte_rem;
        q.b_rem = p.b.byte_rem;
        q.w_stride_u32 = (p.K * p.bits) / 32u;
        q.s_stride_u16 = p.K >> p.gs_shift;
        uint64_t addrs[5] = {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y};
        bool ok;
        if (M <= 8) {
            ok = batch.dispatch_with_uniform(M == 1 ? g1 : g4, addrs, 5, &q, sizeof(q),
                                             MTLSizeMake((p.N + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            ok = batch.dispatch_with_uniform(tiled, addrs, 5, &q, sizeof(q),
                                             MTLSizeMake((p.N + 31) / 32, (M + 31) / 32, 1), MTLSizeMake(128, 1, 1));
        }
        CHECK(ok, "qmm dispatch failed");
    }
};

struct PleGpu {
    Gpu* g = nullptr;
    Proj key, val;
    TensorGpuView nk, nq, nc, cw;
    GpuBuffer emb, keys, vals, hidden, gated, normed, conv_in, conv_out, ple_out, post;

    bool init(Gpu* gpu, MetalCtx& ctx, const SafetensorsModel& model, std::string* err) {
        g = gpu;
        if (!load_proj(ctx, model, P + "key_proj", kPleDim, kHid, &key, err)) return false;
        if (!load_proj(ctx, model, P + "value_proj", kPleDim, kPleDim, &val, err)) return false;
        std::string nkn = resolve(model, {P + "norm_key.weight", P + "norm_key"});
        std::string nqn = resolve(model, {P + "norm_query.weight", P + "norm_query"});
        std::string ncn = resolve(model, {P + "norm_conv.weight", P + "norm_conv"});
        std::string cwn = resolve(model, {P + "conv1d.weight", P + "conv.conv1d.weight"});
        if (nkn.empty() || nqn.empty() || ncn.empty() || cwn.empty()) {
            if (err) *err = "PLE norm/conv weight names not found";
            return false;
        }
        nk = ctx.tensor_view_by_name(model, nkn, err);
        nq = ctx.tensor_view_by_name(model, nqn, err);
        nc = ctx.tensor_view_by_name(model, ncn, err);
        cw = ctx.tensor_view_by_name(model, cwn, err);
        if (!nk.ok || !nq.ok || !nc.ok || !cw.ok) return false;
        auto fb = [&](size_t n) { return ctx.alloc_buffer(n * sizeof(float)); };
        emb = fb(4 * kPleDim);
        keys = fb(4 * kHid);
        vals = fb(4 * kPleDim);
        hidden = fb(4 * kHid);
        gated = fb(4 * kHid);
        normed = fb(4 * kHid);
        conv_in = fb(kState * kHid);
        conv_out = fb(kState * kHid);
        ple_out = fb(4 * kHid);
        post = fb(4 * kHid);
        if (!emb.ok() || !keys.ok() || !vals.ok() || !hidden.ok() || !gated.ok() || !normed.ok() || !conv_in.ok() ||
            !conv_out.ok() || !ple_out.ok() || !post.ok()) {
            if (err) *err = "alloc failed";
            return false;
        }
        return true;
    }

    // One Metal4Batch for the whole PLE block. emb/hidden/conv_in must be uploaded already.
    double run(uint32_t M) {
        std::string err;
        Metal4Batch& b = g->batch;
        if (!b.begin(&err)) { CHECK(false, "begin: %s", err.c_str()); return -1; }
        g->qmm(M, key, emb.gpu_address(), keys.gpu_address());
        g->qmm(M, val, emb.gpu_address(), vals.gpu_address());
        b.barrier();
        PleParams pp{M, nk.byte_rem, nq.byte_rem, nc.byte_rem, cw.byte_rem, 0, 0, 0};
        {
            uint64_t a[8] = {keys.gpu_address(), vals.gpu_address(), hidden.gpu_address(), nk.gpu_address,
                             nq.gpu_address, nc.gpu_address, gated.gpu_address(), normed.gpu_address()};
            bool ok = b.dispatch_with_uniform(g->norm_gate, a, 8, &pp, sizeof(pp), MTLSizeMake(4, M, 1),
                                              MTLSizeMake(256, 1, 1));
            CHECK(ok, "ple_norm_gate dispatch failed");
        }
        b.barrier();
        {
            uint64_t a[8] = {conv_in.gpu_address(), normed.gpu_address(), gated.gpu_address(), hidden.gpu_address(),
                             cw.gpu_address, ple_out.gpu_address(), post.gpu_address(), conv_out.gpu_address()};
            bool ok = b.dispatch_with_uniform(g->conv, a, 8, &pp, sizeof(pp), MTLSizeMake(kHid / 256, 1, 1),
                                              MTLSizeMake(256, 1, 1));
            CHECK(ok, "ple_dilated_conv_add dispatch failed");
        }
        double ms = 0;
        if (!b.end_and_wait(&ms, &err)) { CHECK(false, "end_and_wait: %s", err.c_str()); return -1; }
        return ms;
    }
};

// ------------------------------------------------------------------------------------------------
// Independent CPU references
// ------------------------------------------------------------------------------------------------
// Dequantizes row-by-row straight from the mmap (memcpy-only reads) and multiplies: out[m,n]=sum_k x[m,k]*W[n,k].
static std::vector<double> cpu_qmatmul(const SafetensorsModel& model, const std::string& prefix, uint32_t M, uint32_t K,
                                       uint32_t N, const std::vector<float>& x) {
    std::vector<double> out(size_t(M) * N, 0.0);
    const TensorInfo* w = model.find(prefix + ".weight");
    const TensorInfo* s = model.find(prefix + ".scales");
    const TensorInfo* b = model.find(prefix + ".biases");
    QuantInfo q = model.quant_for_module(prefix);
    if (!w || !s || !b) { CHECK(false, "cpu_qmatmul missing %s", prefix.c_str()); return out; }
    const uint32_t bits = q.quantized() ? uint32_t(q.bits) : 4u;
    const uint32_t gs = q.quantized() ? uint32_t(q.group_size) : 64u;
    const size_t row_words = size_t(K) * bits / 32u;
    const size_t row_groups = K / gs;
    std::vector<double> wrow(K);
    for (uint32_t n = 0; n < N; ++n) {
        const uint8_t* rw = w->ptr + size_t(n) * row_words * 4;
        for (uint32_t k = 0; k < K; ++k) {
            uint64_t bp = uint64_t(k) * bits;
            size_t wi = size_t(bp >> 5);
            uint32_t bo = uint32_t(bp & 31u);
            uint64_t v = uint64_t(u32_at(rw, wi)) >> bo;
            if (bo + bits > 32u) v |= uint64_t(u32_at(rw, wi + 1)) << (32u - bo);
            v &= (1ull << bits) - 1ull;
            size_t gi = size_t(n) * row_groups + k / gs;
            float sc = bf16_f(s->ptr + gi * 2), bi = bf16_f(b->ptr + gi * 2);
            wrow[k] = double(v) * double(sc) + double(bi);
        }
        for (uint32_t m = 0; m < M; ++m) {
            double a = 0;
            for (uint32_t k = 0; k < K; ++k) a += wrow[k] * double(x[size_t(m) * K + k]);
            out[size_t(m) * N + n] = a;
        }
    }
    return out;
}

// Reference n-gram ids: O(L^2) direct transcription of _shift_right_ignore_eos.
static std::vector<int64_t> ref_ngram_ids(const NgramParams& np, const std::vector<int64_t>& hist,
                                          const std::vector<int32_t>& toks, int64_t new_hist[2]) {
    const int64_t EOS = 248044;
    std::vector<int64_t> seq(hist.begin(), hist.end());
    for (int32_t t : toks) seq.push_back(t);
    const int64_t L = int64_t(seq.size());
    auto shifted = [&](int64_t i, int64_t shift) -> int64_t {
        int64_t prev = -1;
        for (int64_t j = 0; j < i; ++j)
            if (seq[size_t(j)] == EOS) prev = j;
        int64_t pis = i - (prev + 1);
        bool valid = (pis >= shift) && (i - shift >= 0);
        return valid ? seq[size_t(i - shift)] : EOS;
    };
    auto pymod = [](int64_t a, int64_t b) {
        __int128 r = ((__int128)a) % b;
        if (r < 0) r += b;
        return int64_t(r);
    };
    auto wmul = [](int64_t a, int64_t b) { return int64_t(uint64_t(a) * uint64_t(b)); };
    std::vector<int64_t> ids;
    for (int64_t i = 2; i < L; ++i) {
        int64_t a0 = wmul(shifted(i, 0), np.mult[0]);
        int64_t a1 = wmul(shifted(i, 1), np.mult[1]);
        int64_t a2 = wmul(shifted(i, 2), np.mult[2]);
        for (int h = 0; h < 16; ++h) {
            int64_t mixed = (h < 8) ? (a0 ^ a1) : (a0 ^ a1 ^ a2);
            ids.push_back(pymod(mixed, np.sizes[h]) + np.offsets[h]);
        }
    }
    new_hist[0] = seq[size_t(L - 2)];
    new_hist[1] = seq[size_t(L - 1)];
    return ids;
}

// Reference embedding rows for given ids (independent shard lookup + dequant).
static std::vector<float> ref_emb_rows(const SafetensorsModel& model, const std::vector<int64_t>& ids, float wscale) {
    std::vector<float> out(ids.size() * 128);
    for (size_t i = 0; i < ids.size(); ++i) {
        int64_t rem = ids[i];
        int s = 0;
        for (; s < 128; ++s) {
            const TensorInfo* w = model.find(P + "ple_embedding.ngram_embedding.shards." + std::to_string(s) + ".weight");
            if (rem < w->shape[0]) break;
            rem -= w->shape[0];
        }
        if (s == 128) { CHECK(false, "ref id out of range"); continue; }
        std::string base = P + "ple_embedding.ngram_embedding.shards." + std::to_string(s);
        const TensorInfo* w = model.find(base + ".weight");
        const TensorInfo* sc = model.find(base + ".scales");
        const TensorInfo* bi = model.find(base + ".biases");
        for (int k = 0; k < 128; ++k) {
            uint32_t word = u32_at(w->ptr + size_t(rem) * 64, size_t(k / 8));
            uint32_t nib = (word >> ((k % 8) * 4)) & 0xFu;
            size_t gi = size_t(rem) * 4 + size_t(k / 32);
            float scv = bf16_f(sc->ptr + gi * 2), biv = bf16_f(bi->ptr + gi * 2);
            out[i * 128 + size_t(k)] = (float(nib) * scv + biv) * wscale;
        }
    }
    return out;
}

struct PleRef {
    std::vector<double> ple_out, post;
};

static PleRef ple_cpu_ref(const SafetensorsModel& model, uint32_t M, const std::vector<float>& emb,
                          const std::vector<float>& hidden, const std::vector<float>& conv_in) {
    PleRef r;
    std::vector<double> keys = cpu_qmatmul(model, P + "key_proj", M, kPleDim, kHid, emb);
    std::vector<double> vals = cpu_qmatmul(model, P + "value_proj", M, kPleDim, kPleDim, emb);
    std::vector<float> nk = read_bf16_vec(model, resolve(model, {P + "norm_key.weight", P + "norm_key"}), kHid);
    std::vector<float> nq = read_bf16_vec(model, resolve(model, {P + "norm_query.weight", P + "norm_query"}), kHid);
    std::vector<float> nc = read_bf16_vec(model, resolve(model, {P + "norm_conv.weight", P + "norm_conv"}), kHid);
    std::vector<float> cw = read_bf16_vec(model, resolve(model, {P + "conv1d.weight", P + "conv.conv1d.weight"}), size_t(kHid) * 4);
    r.ple_out.assign(size_t(M) * kHid, 0.0);
    r.post.assign(size_t(M) * kHid, 0.0);
    if (nk.empty() || nq.empty() || nc.empty() || cw.empty()) return r;

    std::vector<double> gated(size_t(M) * kHid), ngv(size_t(M) * kHid);
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t s = 0; s < 4; ++s) {
            size_t base = size_t(t) * kHid + size_t(s) * kPleDim;
            size_t wb = size_t(s) * kPleDim;
            double sk = 0, sq = 0;
            for (uint32_t d = 0; d < kPleDim; ++d) {
                sk += keys[base + d] * keys[base + d];
                sq += double(hidden[base + d]) * double(hidden[base + d]);
            }
            double ik = 1.0 / std::sqrt(sk / 2048.0 + 1e-6), iq = 1.0 / std::sqrt(sq / 2048.0 + 1e-6);
            double dot = 0;
            for (uint32_t d = 0; d < kPleDim; ++d) {
                double kn = keys[base + d] * ik * (1.0 + nk[wb + d]);
                double qn = double(hidden[base + d]) * iq * (1.0 + nq[wb + d]);
                dot += kn * qn;
            }
            double g = dot / std::sqrt(2048.0);
            double sgn = g > 0 ? 1.0 : (g < 0 ? -1.0 : 0.0);
            double gs = sgn * std::sqrt(std::max(std::fabs(g), 1e-6));
            double sig = 1.0 / (1.0 + std::exp(-gs));
            double s2 = 0;
            for (uint32_t d = 0; d < kPleDim; ++d) {
                double gv = sig * vals[size_t(t) * kPleDim + d];
                gated[base + d] = gv;
                s2 += gv * gv;
            }
            double igv = 1.0 / std::sqrt(s2 / 2048.0 + 1e-6);
            for (uint32_t d = 0; d < kPleDim; ++d) ngv[base + d] = gated[base + d] * igv * (1.0 + nc[wb + d]);
        }
    }
    auto seq = [&](uint32_t idx, uint32_t c) -> double {
        return idx < kState ? double(conv_in[size_t(idx) * kHid + c]) : ngv[size_t(idx - kState) * kHid + c];
    };
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t c = 0; c < kHid; ++c) {
            double acc = 0;
            for (uint32_t tap = 0; tap < 4; ++tap) acc += seq(t + tap * 3, c) * double(cw[size_t(c) * 4 + tap]);
            double po = gated[size_t(t) * kHid + c] + acc / (1.0 + std::exp(-acc));
            r.ple_out[size_t(t) * kHid + c] = po;
            r.post[size_t(t) * kHid + c] = double(hidden[size_t(t) * kHid + c]) + po;
        }
    }
    return r;
}

static std::vector<double> rmsnorm1p_cpu(const std::vector<float>& x, const std::vector<float>& w, uint32_t rows,
                                         uint32_t D) {
    std::vector<double> o(size_t(rows) * D);
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0;
        for (uint32_t d = 0; d < D; ++d) ss += double(x[size_t(r) * D + d]) * double(x[size_t(r) * D + d]);
        double inv = 1.0 / std::sqrt(ss / D + 1e-6);
        for (uint32_t d = 0; d < D; ++d) o[size_t(r) * D + d] = double(x[size_t(r) * D + d]) * inv * (1.0 + w[d]);
    }
    return o;
}

// ------------------------------------------------------------------------------------------------
// tests
// ------------------------------------------------------------------------------------------------
static void test_ple_parity(PleGpu& pg, PlePrefetcher& pf, const SafetensorsModel& model, const Npz& z, uint32_t M,
                            double golden_abs, double cpu_abs, double cpu_cos, double bench[2]) {
    std::printf("== PLE parity M=%u\n", M);
    std::vector<int64_t> hist, ids;
    std::vector<float> hidden, conv_in, g_out, g_post;
    if (!get_ints(z, "l1_ple_hist_before", &hist, 2) || !get_ints(z, "l1_ple_input_ids", &ids, M) ||
        !get(z, "l1_ple_conv_before", &conv_in, size_t(kState) * kHid) || !get(z, "l1_in", &hidden, size_t(M) * kHid) ||
        !get(z, "l1_ple_out", &g_out, size_t(M) * kHid) || !get(z, "l1_post_ple", &g_post, size_t(M) * kHid))
        return;
    std::vector<int32_t> tok(M);
    for (uint32_t i = 0; i < M; ++i) tok[i] = int32_t(ids[i]);

    upload(pg.hidden, hidden.data(), hidden.size() * 4);
    upload(pg.conv_in, conv_in.data(), conv_in.size() * 4);

    // sync path
    int64_t nh_sync[2], nh_async[2];
    std::string err;
    CHECK(pf.gather_sync(hist.data(), tok.data(), M, static_cast<float*>(pg.emb.data()), nh_sync, &err), "gather_sync: %s",
          err.c_str());
    std::vector<float> emb_sync(static_cast<float*>(pg.emb.data()), static_cast<float*>(pg.emb.data()) + size_t(M) * kPleDim);
    pg.run(M);
    std::vector<float> out_sync(static_cast<float*>(pg.ple_out.data()), static_cast<float*>(pg.ple_out.data()) + size_t(M) * kHid);
    std::vector<float> post_sync(static_cast<float*>(pg.post.data()), static_cast<float*>(pg.post.data()) + size_t(M) * kHid);

    // async path (into zeroed buffer)
    std::memset(pg.emb.data(), 0, 4 * kPleDim * 4);
    double pf_ms = 0;
    CHECK(pf.start_prefetch(hist.data(), tok.data(), M, static_cast<float*>(pg.emb.data())), "start_prefetch");
    tok.assign(M, 0);  // caller storage need not outlive start_prefetch
    CHECK(pf.wait_prefetch(nh_async, &pf_ms), "wait_prefetch: %s", pf.last_error().c_str());
    for (uint32_t i = 0; i < M; ++i) tok[i] = int32_t(ids[i]);
    CHECK(std::memcmp(emb_sync.data(), pg.emb.data(), emb_sync.size() * 4) == 0, "async emb != sync emb");
    CHECK(nh_sync[0] == nh_async[0] && nh_sync[1] == nh_async[1], "new_hist mismatch");
    pg.run(M);
    float* ao = static_cast<float*>(pg.ple_out.data());
    float* ap = static_cast<float*>(pg.post.data());
    ParityStats d1 = compute_parity(ao, out_sync.data(), out_sync.size());
    ParityStats d2 = compute_parity(ap, post_sync.data(), post_sync.size());
    std::printf("  sync-vs-async gpu diff: ple_out %.1f post %.1f (prefetch %.3f ms)\n", d1.max_abs_err, d2.max_abs_err, pf_ms);
    CHECK(d1.max_abs_err == 0.0 && d2.max_abs_err == 0.0, "sync/async GPU outputs differ");
    CHECK(std::memcmp(ao, out_sync.data(), out_sync.size() * 4) == 0, "ple_out bitwise");

    // golden
    report("ple_out vs golden", ao, g_out.data(), g_out.size(), golden_abs, 0.9999);
    report("post_ple vs golden", ap, g_post.data(), g_post.size(), golden_abs, 0.9999);

    // CPU reference (independent hash + row dequant + fp64 math)
    std::vector<int64_t> nh_ref(2);
    std::vector<int32_t> tk(M);
    for (uint32_t i = 0; i < M; ++i) tk[i] = int32_t(ids[i]);
    std::vector<int64_t> rids = ref_ngram_ids(pf.params(), hist, tk, nh_ref.data());
    CHECK(nh_ref[0] == nh_sync[0] && nh_ref[1] == nh_sync[1], "ref new_hist mismatch");
    std::vector<float> remb = ref_emb_rows(model, rids, pf.weight_scale());
    CHECK(remb.size() == emb_sync.size(), "ref emb size");
    if (remb.size() == emb_sync.size()) {
        CHECK(std::memcmp(remb.data(), emb_sync.data(), remb.size() * 4) == 0, "host emb != independent ref emb");
        PleRef ref = ple_cpu_ref(model, M, remb, hidden, conv_in);
        std::vector<float> rf_o = to_f(ref.ple_out), rf_p = to_f(ref.post);
        report("ple_out vs CPU fp32", ao, rf_o.data(), rf_o.size(), cpu_abs, cpu_cos);
        report("post_ple vs CPU fp32", ap, rf_p.data(), rf_p.size(), cpu_abs, cpu_cos);
        // conv_state_out == last 9 rows of [conv_in(9); normed_gv(M)]
        const float* cs = static_cast<const float*>(pg.conv_out.data());
        std::vector<float> exp_state(size_t(kState) * kHid);
        const float* ng = static_cast<const float*>(pg.normed.data());
        for (uint32_t s = 0; s < kState; ++s) {
            uint32_t idx = M + s;
            for (uint32_t c = 0; c < kHid; ++c)
                exp_state[size_t(s) * kHid + c] =
                    idx < kState ? conv_in[size_t(idx) * kHid + c] : ng[size_t(idx - kState) * kHid + c];
        }
        CHECK(std::memcmp(cs, exp_state.data(), exp_state.size() * 4) == 0, "conv_state_out mismatch");
    }

    // benchmark: 10 warmup + 50 iters, host prefetch vs GPU batch
    {
        double pf_tot = 0, gpu_tot = 0;
        for (int i = 0; i < 60; ++i) {
            double pm = 0;
            int64_t nh[2];
            pf.start_prefetch(hist.data(), tok.data(), M, static_cast<float*>(pg.emb.data()));
            pf.wait_prefetch(nh, &pm);
            double gm = pg.run(M);
            if (i >= 10) { pf_tot += pm; gpu_tot += gm; }
        }
        bench[0] = pf_tot / 50.0;
        bench[1] = gpu_tot / 50.0;
    }
}

static void test_eos(const PlePrefetcher& pf) {
    std::printf("== EOS segment boundary / negative-mod hash\n");
    const int32_t E = 248044;
    struct C {
        std::vector<int64_t> hist;
        std::vector<int32_t> toks;
    };
    std::vector<C> cases = {
        {{5, E}, {7, E, 9, 11}},
        {{E, 3}, {E, E, 4, 5, E}},
        {{E, E}, {E, 1}},
        {{1, 2}, {3, 4, 5, 6, 7, 8}},
        {{9, 8}, {E}},
        {{0, E}, {0, 0, 0, 0}},
        {{123456, 789012}, {248043, 248045, 17, 0, 1, 2}},
    };
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (int c = 0; c < 6; ++c) {
        C x;
        x.hist = {int64_t(rng % 250000), int64_t((rng >> 20) % 250000)};
        for (int i = 0; i < 24; ++i) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            x.toks.push_back((rng >> 33) % 5 == 0 ? E : int32_t((rng >> 40) % 248000));
        }
        cases.push_back(x);
    }
    // Also a synthetic NgramParams guaranteed to produce negative mixed values.
    NgramParams neg = pf.params();
    neg.mult[0] = int64_t(0x9E3779B97F4A7C15ull);
    neg.mult[1] = int64_t(0xC2B2AE3D27D4EB4Full);
    neg.mult[2] = int64_t(0x165667B19E3779F9ull);
    size_t checked = 0;
    for (const NgramParams* np : {&pf.params(), static_cast<const NgramParams*>(&neg)}) {
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const C& c = cases[ci];
            std::vector<int64_t> got;
            int64_t nh[2], rh[2];
            PlePrefetcher::compute_ngram_ids(*np, c.hist.data(), c.toks.data(), uint32_t(c.toks.size()), &got, nh);
            std::vector<int64_t> ref = ref_ngram_ids(*np, c.hist, c.toks, rh);
            CHECK(got == ref, "ngram ids mismatch case %zu", ci);
            CHECK(nh[0] == rh[0] && nh[1] == rh[1], "new_hist mismatch case %zu", ci);
            for (size_t i = 0; i < got.size(); ++i)
                CHECK(got[i] >= np->offsets[i % 16] && got[i] < np->offsets[i % 16] + np->sizes[i % 16], "id range");
            checked += got.size();
        }
    }
    std::printf("  %zu ids matched reference exactly\n", checked);
}

static void test_mtp(Gpu& gpu, MetalCtx& ctx, const SafetensorsModel& model, const Npz& z, uint32_t M,
                     const std::string& gdir) {
    std::printf("== MTP fuse_inputs M=%u\n", M);
    std::string err;
    Proj fe, fh;
    if (!load_proj(ctx, model, MTP + "fc_embedding", kPleDim, kPleDim, &fe, &err) ||
        !load_proj(ctx, model, MTP + "fc_hidden", kPleDim, kPleDim, &fh, &err)) {
        CHECK(false, "mtp proj: %s", err.c_str());
        return;
    }
    TensorGpuView ne = ctx.tensor_view_by_name(model, MTP + "pre_fc_norm_embedding.weight", &err);
    TensorGpuView nh = ctx.tensor_view_by_name(model, MTP + "pre_fc_norm_hidden.weight", &err);
    if (!ne.ok || !nh.ok) { CHECK(false, "mtp norm view: %s", err.c_str()); return; }
    std::vector<float> wne = read_bf16_vec(model, MTP + "pre_fc_norm_embedding.weight", kPleDim);
    std::vector<float> wnh = read_bf16_vec(model, MTP + "pre_fc_norm_hidden.weight", kHid);

    std::vector<float> hid;
    if (!get(z, "l3_out", &hid, size_t(M) * kHid)) return;
    std::vector<float> emb(size_t(M) * kPleDim);
    NpyArray ea;
    std::string e2;
    const char* src = "synthetic";
    if (load_npy_file(gdir + "/step0_embed.npy", &ea, &e2)) {
        std::vector<float> ev = ea.to_f32_vec();
        if (ev.size() == kPleDim) {
            for (uint32_t m = 0; m < M; ++m) std::copy(ev.begin(), ev.end(), emb.begin() + size_t(m) * kPleDim);
            src = "step0_embed (repeated)";
        } else if (ev.size() >= emb.size() && !std::isnan(ev[0])) {
            std::copy(ev.begin(), ev.begin() + long(emb.size()), emb.begin());
            src = "step0_embed";
        }
    }
    if (std::string(src) == "synthetic")
        for (size_t i = 0; i < emb.size(); ++i) emb[i] = 0.05f * std::sin(0.37f * float(i)) + 0.01f * float(i % 7);
    std::printf("  embedding source: %s\n", src);

    auto fb = [&](size_t n) { return ctx.alloc_buffer(n * 4); };
    GpuBuffer b_emb = fb(size_t(M) * kPleDim), b_hid = fb(size_t(M) * kHid), n_emb = fb(size_t(M) * kPleDim),
              n_hid = fb(size_t(M) * kHid), p_emb = fb(size_t(M) * kPleDim), p_hid = fb(size_t(M) * 4 * kPleDim),
              fused = fb(size_t(M) * 4 * kPleDim);
    upload(b_emb, emb.data(), emb.size() * 4);
    upload(b_hid, hid.data(), hid.size() * 4);

    Metal4Batch& b = gpu.batch;
    CHECK(b.begin(&err), "begin: %s", err.c_str());
    MtpNormParams pe{M, kPleDim, ne.byte_rem, 0}, ph{M, kHid, nh.byte_rem, 0}, pa{M, kPleDim, 0, 0};
    {
        uint64_t a[3] = {b_emb.gpu_address(), ne.gpu_address, n_emb.gpu_address()};
        CHECK(b.dispatch_with_uniform(gpu.mnorm, a, 3, &pe, sizeof(pe), MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1)), "norm emb");
        uint64_t a2[3] = {b_hid.gpu_address(), nh.gpu_address, n_hid.gpu_address()};
        CHECK(b.dispatch_with_uniform(gpu.mnorm, a2, 3, &ph, sizeof(ph), MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1)), "norm hid");
    }
    b.barrier();
    gpu.qmm(M, fe, n_emb.gpu_address(), p_emb.gpu_address());
    gpu.qmm(M * 4, fh, n_hid.gpu_address(), p_hid.gpu_address());  // [M,8192] viewed as [M*4,2048]
    b.barrier();
    {
        uint64_t a[3] = {p_emb.gpu_address(), p_hid.gpu_address(), fused.gpu_address()};
        uint32_t total = M * 4 * kPleDim;
        CHECK(b.dispatch_with_uniform(gpu.mfuse, a, 3, &pa, sizeof(pa), MTLSizeMake((total + 255) / 256, 1, 1),
                                      MTLSizeMake(256, 1, 1)), "fuse add");
    }
    CHECK(b.end_and_wait(nullptr, &err), "end_and_wait: %s", err.c_str());

    // CPU reference
    std::vector<double> ne_c = rmsnorm1p_cpu(emb, wne, M, kPleDim);
    std::vector<double> nh_c = rmsnorm1p_cpu(hid, wnh, M, kHid);
    std::vector<float> ne_f = to_f(ne_c), nh_f = to_f(nh_c);
    std::vector<double> pe_c = cpu_qmatmul(model, MTP + "fc_embedding", M, kPleDim, kPleDim, ne_f);
    std::vector<double> ph_c = cpu_qmatmul(model, MTP + "fc_hidden", M * 4, kPleDim, kPleDim, nh_f);
    std::vector<double> fu(size_t(M) * 4 * kPleDim);
    for (uint32_t r = 0; r < M * 4; ++r)
        for (uint32_t d = 0; d < kPleDim; ++d)
            fu[size_t(r) * kPleDim + d] = pe_c[size_t(r / 4) * kPleDim + d] + ph_c[size_t(r) * kPleDim + d];
    std::vector<float> fu_f = to_f(fu);
    report("mtp norm_emb", static_cast<float*>(n_emb.data()), ne_f.data(), ne_f.size(), 1e-4, 0.999999);
    report("mtp norm_hid (D=8192)", static_cast<float*>(n_hid.data()), nh_f.data(), nh_f.size(), 1e-4, 0.999999);
    report("mtp fuse_inputs", static_cast<float*>(fused.data()), fu_f.data(), fu_f.size(), 1e-4, 0.999999);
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

        PlePrefetcher pf;
        CHECK(pf.init(model, &err), "ple prefetch init: %s", err.c_str());
        if (g_fail) return 1;

        Gpu gpu;
        CHECK(gpu.init(&ctx, &err), "gpu init: %s", err.c_str());
        if (g_fail) return 1;
        PleGpu pg;
        CHECK(pg.init(&gpu, ctx, model, &err), "ple gpu init: %s", err.c_str());
        if (g_fail) return 1;
        std::printf("norm_key/query/conv byte_rem: %u %u %u conv_w %u\n", pg.nk.byte_rem, pg.nq.byte_rem, pg.nc.byte_rem,
                    pg.cw.byte_rem);

        const std::string gdir = kGoldenDir;
        double bench[2][2] = {{0, 0}, {0, 0}};
        for (uint32_t M : {1u, 4u}) {
            Npz z;
            CHECK(load_npz_file(gdir + (M == 1 ? "/subblocks_m1.npz" : "/subblocks_m4.npz"), &z, &err), "%s", err.c_str());
            if (g_fail) return 1;
            if (M == 1)
                test_ple_parity(pg, pf, model, z, 1, 2e-2, 1e-4, 0.999999, bench[0]);
            else
                test_ple_parity(pg, pf, model, z, 4, 2e-2, 1e-4, 0.999999, bench[1]);
            test_mtp(gpu, ctx, model, z, M, gdir);
        }
        test_eos(pf);

        double rss = rss_mib();
        std::printf("== memory: RSS = %.1f MiB (limit 200 MiB; 128 PLE shards ~14 GB never wrapped for GPU)\n", rss);
        CHECK(rss > 0 && rss < 200.0, "RSS %.1f MiB exceeds 200 MiB", rss);

        std::printf("benchmark (10 warmup + 50 iters): M=1 host prefetch %.3f ms, GPU PLE batch %.3f ms | "
                    "M=4 host prefetch %.3f ms, GPU PLE batch %.3f ms\n",
                    bench[0][0], bench[0][1], bench[1][0], bench[1][1]);

        std::printf(g_fail ? "test_ple: FAILED (%d)\n" : "test_ple: PASS\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
