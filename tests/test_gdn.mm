// test_gdn.mm - B2.3 Gated DeltaNet (layer 0 linear_attn): golden parity (M=1, M=4), independent CPU FP32
// reference, M=2048 prefill parity + latency, and M=1/M=4 microbenchmarks. One Metal4Batch per block.
#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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

// Must match GdnParams in shaders/gdn.metal byte-for-byte.
struct GdnParams {
    uint32_t M;
    uint32_t conv_w_rem;
    uint32_t a_log_rem;
    uint32_t dt_bias_rem;
    uint32_t norm_w_rem;
    uint32_t _pad0, _pad1, _pad2;
};

static constexpr uint32_t HID = 2048, HK = 16, HV = 32, DK = 128, DV = 128, CONV_DIM = 8192, K_CONV = 4,
                          CONV_STATE_LEN = 3, VDIM = HV * DV, STATE_ELEMS = HV * DV * DK, MAX_M = 2048;

struct Proj {
    uint32_t bits = 0, gs_shift = 0, K = 0, N = 0;
    TensorGpuView w, s, b;
    const TensorInfo *wi = nullptr, *si = nullptr, *bi = nullptr;
};

static bool load_proj(MetalCtx& ctx, const SafetensorsModel& model, const std::string& prefix, uint32_t K,
                      uint32_t N, Proj* out, std::string* err) {
    out->K = K;
    out->N = N;
    out->w = ctx.tensor_view_by_name(model, prefix + ".weight", err);
    if (!out->w.ok) return false;
    out->wi = model.find(prefix + ".weight");
    out->si = model.find(prefix + ".scales");
    out->bi = model.find(prefix + ".biases");
    if (out->si && out->bi) {
        QuantInfo q = model.quant_for_module(prefix);
        if (!q.quantized()) {
            if (err) *err = "scales present but module not quantized: " + prefix;
            return false;
        }
        out->bits = static_cast<uint32_t>(q.bits);
        uint32_t gs = static_cast<uint32_t>(q.group_size), sh = 0;
        while ((1u << sh) < gs) ++sh;
        out->gs_shift = sh;
        out->s = ctx.tensor_view(model, *out->si);
        out->b = ctx.tensor_view(model, *out->bi);
        if (!out->s.ok || !out->b.ok) {
            if (err) *err = "failed to wrap scales/biases: " + prefix;
            return false;
        }
    } else {
        out->bits = 0;
        out->s = out->w;
        out->b = out->w;
    }
    if (out->wi->shape.size() != 2 || static_cast<uint32_t>(out->wi->shape[0]) != N) {
        if (err) *err = "unexpected weight shape for " + prefix;
        return false;
    }
    return true;
}

static float host_bf16(const uint8_t* p, size_t idx) {
    uint16_t v;
    std::memcpy(&v, p + idx * 2, 2);
    uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// CPU FP32 dequant + matmul: out[M,N] = x[M,K] * W[N,K]^T for rows listed in `rows` (x/out indexed by position
// in `rows`).
static void cpu_qmm(const Proj& p, const float* x, uint32_t M, float* out) {
    const uint32_t K = p.K, N = p.N;
    const uint8_t* wp = p.wi->ptr;
    std::vector<float> row(K);
    for (uint32_t n = 0; n < N; ++n) {
        if (p.bits == 0) {
            for (uint32_t c = 0; c < K; ++c) row[c] = host_bf16(wp, size_t(n) * K + c);
        } else {
            const size_t row_w = size_t(n) * ((size_t(K) * p.bits) / 32u);
            const size_t row_s = size_t(n) * (K >> p.gs_shift);
            for (uint32_t c = 0; c < K; ++c) {
                size_t bp = size_t(c) * p.bits;
                size_t wi = row_w + (bp >> 5);
                uint32_t bo = static_cast<uint32_t>(bp & 31u);
                uint32_t v0, v1 = 0;
                std::memcpy(&v0, wp + wi * 4, 4);
                uint32_t v = v0 >> bo;
                if (bo + p.bits > 32u) {
                    std::memcpy(&v1, wp + (wi + 1) * 4, 4);
                    v |= v1 << (32u - bo);
                }
                v &= (1u << p.bits) - 1u;
                size_t g = row_s + (c >> p.gs_shift);
                row[c] = float(v) * host_bf16(p.si->ptr, g) + host_bf16(p.bi->ptr, g);
            }
        }
        for (uint32_t m = 0; m < M; ++m) {
            const float* xr = x + size_t(m) * K;
            float acc = 0.0f;
            for (uint32_t c = 0; c < K; ++c) acc += row[c] * xr[c];
            out[size_t(m) * N + n] = acc;
        }
    }
}

struct GdnHost {
    std::vector<float> conv_w;  // [8192*4]
    std::vector<float> a_log, dt_bias, norm_w;
};

struct GdnRef {
    std::vector<float> conv_out, conv_state, gated, state_out;
};

// Independent CPU FP32 reference of conv1d+silu, qk-l2norm, gates, recurrence, and gated RMSNorm.
// gated / state_out are filled only for heads in `hvs`.
static void cpu_gdn(const GdnHost& W, uint32_t M, const float* mixed, const float* z, const float* a, const float* b,
                    const float* conv_in, const float* S_in, const std::vector<uint32_t>& hvs, GdnRef* r) {
    r->conv_out.assign(size_t(M) * CONV_DIM, 0.0f);
    r->conv_state.assign(size_t(CONV_STATE_LEN) * CONV_DIM, 0.0f);
    r->gated.assign(size_t(M) * VDIM, 0.0f);
    r->state_out.assign(STATE_ELEMS, 0.0f);
    for (uint32_t c = 0; c < CONV_DIM; ++c) {
        auto seq = [&](uint32_t i) { return i < CONV_STATE_LEN ? conv_in[size_t(i) * CONV_DIM + c]
                                                                : mixed[size_t(i - CONV_STATE_LEN) * CONV_DIM + c]; };
        for (uint32_t t = 0; t < M; ++t) {
            float acc = 0.0f;
            for (uint32_t tap = 0; tap < K_CONV; ++tap) acc += seq(t + tap) * W.conv_w[size_t(c) * K_CONV + tap];
            r->conv_out[size_t(t) * CONV_DIM + c] = acc / (1.0f + std::exp(-acc));
        }
        for (uint32_t s = 0; s < CONV_STATE_LEN; ++s) r->conv_state[size_t(s) * CONV_DIM + c] = seq(M + s);
    }
    std::vector<float> S(size_t(DV) * DK), q(DK), k(DK), y(DV);
    for (uint32_t hv : hvs) {
        const uint32_t hk = hv >> 1;
        std::memcpy(S.data(), S_in + size_t(hv) * DV * DK, S.size() * sizeof(float));
        for (uint32_t t = 0; t < M; ++t) {
            const float* co = r->conv_out.data() + size_t(t) * CONV_DIM;
            float qs = 0, ks = 0;
            for (uint32_t d = 0; d < DK; ++d) {
                qs += co[hk * DK + d] * co[hk * DK + d];
                ks += co[2048 + hk * DK + d] * co[2048 + hk * DK + d];
            }
            const float qn = (1.0f / std::sqrt(qs + 1e-6f)) * (1.0f / std::sqrt(128.0f));
            const float kn = 1.0f / std::sqrt(ks + 1e-6f);
            for (uint32_t d = 0; d < DK; ++d) {
                q[d] = co[hk * DK + d] * qn;
                k[d] = co[2048 + hk * DK + d] * kn;
            }
            const float x = a[size_t(t) * HV + hv] + W.dt_bias[hv];
            const float sp = (x > 20.0f) ? x : std::log(1.0f + std::exp(x));
            const float g = std::exp(-std::exp(W.a_log[hv]) * sp);
            const float beta = 1.0f / (1.0f + std::exp(-b[size_t(t) * HV + hv]));
            float ss = 0.0f;
            for (uint32_t dv = 0; dv < DV; ++dv) {
                float* Sr = S.data() + size_t(dv) * DK;
                float kv = 0.0f;
                for (uint32_t d = 0; d < DK; ++d) {
                    Sr[d] *= g;
                    kv += Sr[d] * k[d];
                }
                const float delta = (co[4096 + hv * DV + dv] - kv) * beta;
                float yy = 0.0f;
                for (uint32_t d = 0; d < DK; ++d) {
                    Sr[d] += k[d] * delta;
                    yy += Sr[d] * q[d];
                }
                y[dv] = yy;
                ss += yy * yy;
            }
            const float inv = 1.0f / std::sqrt(ss / 128.0f + 1e-6f);
            for (uint32_t d = 0; d < DV; ++d) {
                const float zz = z[size_t(t) * VDIM + hv * DV + d];
                r->gated[size_t(t) * VDIM + hv * DV + d] =
                    y[d] * inv * W.norm_w[d] * (1.0f / (1.0f + std::exp(-zz)));
            }
        }
        std::memcpy(r->state_out.data() + size_t(hv) * DV * DK, S.data(), S.size() * sizeof(float));
    }
}

struct GdnBlock {
    MetalCtx* ctx = nullptr;
    Metal4Batch batch;
    id<MTLComputePipelineState> pso_g1 = nil, pso_g4 = nil, pso_gemm = nil, pso_conv = nil, pso_l2 = nil,
                                pso_gates = nil, pso_rec = nil, pso_norm = nil;
    Proj qkv, zp, ap, bp, outp;
    TensorGpuView conv_w, a_log, dt_bias, norm_w;
    GdnHost host;
    GpuBuffer x, mixed, z, a, b, conv_out, conv_in, conv_state_out, qn, kn, g, beta, s_in, s_out, y, gated, attn_out;

    bool init(MetalCtx* c, const SafetensorsModel& model, const std::string& prefix, std::string* err) {
        ctx = c;
        pso_g1 = ctx->pipeline("qmm.metal", "qmm_gemv_m1", err);
        pso_g4 = ctx->pipeline("qmm.metal", "qmm_gemv_m4", err);
        pso_gemm = ctx->pipeline("qmm.metal", "qmm_gemm_tiled", err);
        pso_conv = ctx->pipeline("gdn.metal", "gdn_conv1d_silu_update", err);
        pso_l2 = ctx->pipeline("gdn.metal", "gdn_qk_l2norm", err);
        pso_gates = ctx->pipeline("gdn.metal", "gdn_gates", err);
        pso_rec = ctx->pipeline("gdn.metal", "gdn_recurrent_step", err);
        pso_norm = ctx->pipeline("gdn.metal", "gdn_rmsnorm_gated", err);
        if (!pso_g1 || !pso_g4 || !pso_gemm || !pso_conv || !pso_l2 || !pso_gates || !pso_rec || !pso_norm)
            return false;
        if (!load_proj(*ctx, model, prefix + ".in_proj_qkv", HID, CONV_DIM, &qkv, err)) return false;
        if (!load_proj(*ctx, model, prefix + ".in_proj_z", HID, VDIM, &zp, err)) return false;
        if (!load_proj(*ctx, model, prefix + ".in_proj_a", HID, HV, &ap, err)) return false;
        if (!load_proj(*ctx, model, prefix + ".in_proj_b", HID, HV, &bp, err)) return false;
        if (!load_proj(*ctx, model, prefix + ".out_proj", VDIM, HID, &outp, err)) return false;
        const char* names[4] = {".conv1d.weight", ".A_log", ".dt_bias", ".norm.weight"};
        TensorGpuView* views[4] = {&conv_w, &a_log, &dt_bias, &norm_w};
        const size_t counts[4] = {size_t(CONV_DIM) * K_CONV, HV, HV, DV};
        std::vector<float>* hosts[4] = {&host.conv_w, &host.a_log, &host.dt_bias, &host.norm_w};
        for (int i = 0; i < 4; ++i) {
            *views[i] = ctx->tensor_view_by_name(model, prefix + names[i], err);
            if (!views[i]->ok) return false;
            const TensorInfo* ti = model.find(prefix + names[i]);
            if (!ti || ti->dtype != "BF16" || ti->nbytes != counts[i] * 2) {
                if (err) *err = std::string("unexpected dtype/size for ") + names[i];
                return false;
            }
            hosts[i]->resize(counts[i]);
            for (size_t j = 0; j < counts[i]; ++j) (*hosts[i])[j] = host_bf16(ti->ptr, j);
        }
        auto fb = [&](size_t n) { return ctx->alloc_buffer(n * sizeof(float)); };
        x = fb(size_t(MAX_M) * HID);
        mixed = fb(size_t(MAX_M) * CONV_DIM);
        z = fb(size_t(MAX_M) * VDIM);
        a = fb(size_t(MAX_M) * HV);
        b = fb(size_t(MAX_M) * HV);
        conv_out = fb(size_t(MAX_M) * CONV_DIM);
        conv_in = fb(size_t(CONV_STATE_LEN) * CONV_DIM);
        conv_state_out = fb(size_t(CONV_STATE_LEN) * CONV_DIM);
        qn = fb(size_t(MAX_M) * HK * DK);
        kn = fb(size_t(MAX_M) * HK * DK);
        g = fb(size_t(MAX_M) * HV);
        beta = fb(size_t(MAX_M) * HV);
        s_in = fb(STATE_ELEMS);
        s_out = fb(STATE_ELEMS);
        y = fb(size_t(MAX_M) * VDIM);
        gated = fb(size_t(MAX_M) * VDIM);
        attn_out = fb(size_t(MAX_M) * HID);
        if (!x.ok() || !mixed.ok() || !z.ok() || !a.ok() || !b.ok() || !conv_out.ok() || !conv_in.ok() ||
            !conv_state_out.ok() || !qn.ok() || !kn.ok() || !g.ok() || !beta.ok() || !s_in.ok() || !s_out.ok() ||
            !y.ok() || !gated.ok() || !attn_out.ok()) {
            if (err) *err = "buffer alloc failed";
            return false;
        }
        return batch.init(ctx, 256 * 1024, err);
    }

    void proj(uint32_t M, const Proj& p, uint64_t xa, uint64_t ya) {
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
        q.expert_offset_rows = 0;
        q._pad = 0;
        uint64_t addrs[5] = {xa, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, ya};
        id<MTLComputePipelineState> pso;
        MTLSize grid;
        if (M == 1) {
            pso = pso_g1;
            grid = MTLSizeMake((p.N + 3) / 4, 1, 1);
        } else if (M <= 8) {
            pso = pso_g4;
            grid = MTLSizeMake((p.N + 3) / 4, 1, 1);
        } else {
            pso = pso_gemm;
            grid = MTLSizeMake((p.N + 31) / 32, (M + 31) / 32, 1);
        }
        bool ok = batch.dispatch_with_uniform(pso, addrs, 5, &q, sizeof(q), grid, MTLSizeMake(128, 1, 1));
        CHECK(ok, "qmm dispatch failed");
    }

    // Whole GDN block in ONE Metal4Batch. Returns elapsed ms (or -1).
    double run(uint32_t M) {
        std::string err;
        if (!batch.begin(&err)) { CHECK(false, "begin: %s", err.c_str()); return -1; }
        GdnParams gp{M, conv_w.byte_rem, a_log.byte_rem, dt_bias.byte_rem, norm_w.byte_rem, 0, 0, 0};
        proj(M, qkv, x.gpu_address(), mixed.gpu_address());
        proj(M, zp, x.gpu_address(), z.gpu_address());
        proj(M, ap, x.gpu_address(), a.gpu_address());
        proj(M, bp, x.gpu_address(), b.gpu_address());
        batch.barrier();
        {
            uint64_t ad[5] = {conv_in.gpu_address(), mixed.gpu_address(), conv_w.gpu_address,
                              conv_out.gpu_address(), conv_state_out.gpu_address()};
            CHECK(batch.dispatch_with_uniform(pso_conv, ad, 5, &gp, sizeof(gp), MTLSizeMake(CONV_DIM / 128, 1, 1),
                                              MTLSizeMake(128, 1, 1)),
                  "conv dispatch failed");
            uint64_t ag[6] = {a.gpu_address(), b.gpu_address(), a_log.gpu_address, dt_bias.gpu_address,
                              g.gpu_address(), beta.gpu_address()};
            CHECK(batch.dispatch_with_uniform(pso_gates, ag, 6, &gp, sizeof(gp),
                                              MTLSizeMake((M * HV + 127) / 128, 1, 1), MTLSizeMake(128, 1, 1)),
                  "gates dispatch failed");
        }
        batch.barrier();
        {
            uint64_t ad[3] = {conv_out.gpu_address(), qn.gpu_address(), kn.gpu_address()};
            CHECK(batch.dispatch_with_uniform(pso_l2, ad, 3, &gp, sizeof(gp), MTLSizeMake((M * HK + 3) / 4, 1, 1),
                                              MTLSizeMake(128, 1, 1)),
                  "l2norm dispatch failed");
        }
        batch.barrier();
        {
            uint64_t ad[8] = {qn.gpu_address(), kn.gpu_address(), conv_out.gpu_address(), g.gpu_address(),
                              beta.gpu_address(), s_in.gpu_address(), s_out.gpu_address(), y.gpu_address()};
            CHECK(batch.dispatch_with_uniform(pso_rec, ad, 8, &gp, sizeof(gp), MTLSizeMake(HV, DV / 4, 1),
                                              MTLSizeMake(128, 1, 1)),
                  "recurrent dispatch failed");
        }
        batch.barrier();
        {
            uint64_t ad[4] = {y.gpu_address(), z.gpu_address(), norm_w.gpu_address, gated.gpu_address()};
            CHECK(batch.dispatch_with_uniform(pso_norm, ad, 4, &gp, sizeof(gp), MTLSizeMake((M * HV + 3) / 4, 1, 1),
                                              MTLSizeMake(128, 1, 1)),
                  "rmsnorm dispatch failed");
        }
        batch.barrier();
        proj(M, outp, gated.gpu_address(), attn_out.gpu_address());
        double ms = 0;
        if (!batch.end_and_wait(&ms, &err)) { CHECK(false, "end_and_wait: %s", err.c_str()); return -1; }
        return ms;
    }
};

using Npz = std::unordered_map<std::string, NpyArray>;

static bool get(const Npz& zz, const std::string& k, std::vector<float>* out, size_t expect) {
    auto it = zz.find(k);
    if (it == zz.end()) { CHECK(false, "missing npz key %s", k.c_str()); return false; }
    *out = it->second.to_f32_vec();
    if (out->size() != expect) { CHECK(false, "key %s numel=%zu expected %zu", k.c_str(), out->size(), expect); return false; }
    return true;
}

static void upload(const GpuBuffer& b, const std::vector<float>& v) {
    std::memcpy(b.data(), v.data(), v.size() * sizeof(float));
}

static void compare(const char* label, const float* got, const float* ref, size_t n, double err_lim, double cos_lim) {
    ParityStats st = compute_parity(got, ref, n);
    bool ok = st.pass(err_lim, cos_lim);
    std::printf("  %-34s n=%zu max_abs=%.3e (lim %.1e) cos=%.8f (lim %.6f) %s\n", label, n, st.max_abs_err, err_lim,
                st.cos_sim, cos_lim, ok ? "ok" : "FAIL");
    CHECK(ok, "%s parity (max_abs=%g cos=%g idx=%zu)", label, st.max_abs_err, st.cos_sim, st.max_idx);
}

static void compare_bf16_golden(const char* label, const float* got, const float* ref, size_t n, double base_lim,
                                double cos_lim) {
    ParityStats st = compute_parity(got, ref, n);
    float ref_at_max = ref[st.max_idx];
    double ref_abs = std::fabs(double(ref_at_max));
    double bf16_ulp = (ref_abs > 0.0) ? std::ldexp(1.0, int(std::floor(std::log2(ref_abs))) - 7) : 0.0;
    double lim = std::max(base_lim, 2.5 * bf16_ulp);  // MLX stores/computes GDN states from BF16 q,k,v,mixed_qkv
    bool ok = st.pass(lim, cos_lim);
    std::printf("  %-34s n=%zu max_abs=%.3e (lim %.2e, ref=%.3f, ulp=%.3e) cos=%.8f (lim %.6f) %s\n", label, n,
                st.max_abs_err, lim, ref_at_max, bf16_ulp, st.cos_sim, cos_lim, ok ? "ok" : "FAIL");
    CHECK(ok, "%s parity (max_abs=%g cos=%g idx=%zu)", label, st.max_abs_err, st.cos_sim, st.max_idx);
}

static std::vector<float> slice_head(const float* base, uint32_t M, uint32_t hv, size_t row_stride) {
    std::vector<float> out(size_t(M) * DV);
    for (uint32_t t = 0; t < M; ++t)
        std::memcpy(out.data() + size_t(t) * DV, base + size_t(t) * row_stride + size_t(hv) * DV, DV * sizeof(float));
    return out;
}

static void golden_case(GdnBlock& B, uint32_t M, const std::string& gdir) {
    std::string err;
    Npz zz;
    std::string zp = gdir + (M == 1 ? "/subblocks_m1.npz" : "/subblocks_m4.npz");
    CHECK(load_npz_file(zp, &zz, &err), "%s", err.c_str());
    if (g_fail) return;
    std::printf("== golden M=%u (%s)\n", M, zp.c_str());
    std::vector<float> x, cb, rb, attn, ca, ra;
    if (!get(zz, "l0_attn_hc_mixed", &x, size_t(M) * HID) || !get(zz, "l0_gdn_conv_before", &cb, size_t(3) * CONV_DIM) ||
        !get(zz, "l0_gdn_rec_before", &rb, STATE_ELEMS) || !get(zz, "l0_attn_out", &attn, size_t(M) * HID) ||
        !get(zz, "l0_gdn_conv_after", &ca, size_t(3) * CONV_DIM) || !get(zz, "l0_gdn_rec_after", &ra, STATE_ELEMS))
        return;
    upload(B.x, x);
    upload(B.conv_in, cb);
    upload(B.s_in, rb);
    double ms = B.run(M);
    std::printf("[gdn block M=%u] %.3f ms\n", M, ms);
    const double lim = (M == 1) ? 2e-2 : 5e-2;
    const double rec_lim = (M == 1) ? 5e-3 : 3e-2;
    compare_bf16_golden("attn_out vs golden", static_cast<const float*>(B.attn_out.data()), attn.data(), attn.size(),
                        lim, 0.9999);
    compare_bf16_golden("conv_after vs golden", static_cast<const float*>(B.conv_state_out.data()), ca.data(),
                        ca.size(), lim, 0.9999);
    compare_bf16_golden("rec_after vs golden", static_cast<const float*>(B.s_out.data()), ra.data(), ra.size(),
                        rec_lim, 0.9999);

    // Independent CPU FP32 reference (full pipeline incl. dequantized projections).
    std::vector<float> mixed(size_t(M) * CONV_DIM), zc(size_t(M) * VDIM), ac(size_t(M) * HV), bc(size_t(M) * HV);
    cpu_qmm(B.qkv, x.data(), M, mixed.data());
    cpu_qmm(B.zp, x.data(), M, zc.data());
    cpu_qmm(B.ap, x.data(), M, ac.data());
    cpu_qmm(B.bp, x.data(), M, bc.data());
    std::vector<uint32_t> all(HV);
    for (uint32_t i = 0; i < HV; ++i) all[i] = i;
    GdnRef r;
    cpu_gdn(B.host, M, mixed.data(), zc.data(), ac.data(), bc.data(), cb.data(), rb.data(), all, &r);
    std::vector<float> ref_attn(size_t(M) * HID);
    cpu_qmm(B.outp, r.gated.data(), M, ref_attn.data());
    compare("attn_out vs CPU fp32", static_cast<const float*>(B.attn_out.data()), ref_attn.data(), ref_attn.size(),
            1e-4, 0.999999);
    compare("conv_after vs CPU fp32", static_cast<const float*>(B.conv_state_out.data()), r.conv_state.data(),
            r.conv_state.size(), 1e-4, 0.999999);
    compare("rec_after vs CPU fp32", static_cast<const float*>(B.s_out.data()), r.state_out.data(),
            r.state_out.size(), 1e-4, 0.999999);
}

static double tol_for(const std::vector<float>& ref, double rel) {
    double mx = 1.0;
    for (float v : ref) mx = std::max(mx, double(std::fabs(v)));
    return rel * mx;
}

static void prefill_case(GdnBlock& B) {
    const uint32_t M = 2048;
    std::printf("== prefill M=%u (synthetic)\n", M);
    std::vector<float> x(size_t(M) * HID), cb(size_t(3) * CONV_DIM), sb(STATE_ELEMS);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t k = 0; k < HID; ++k)
            x[size_t(m) * HID + k] = 0.5f * std::sin(0.0137f * float((m * 131u + k * 7u) % 4099u));
    for (size_t i = 0; i < cb.size(); ++i) cb[i] = 0.3f * std::sin(0.011f * float(i % 9973u));
    for (size_t i = 0; i < sb.size(); ++i) sb[i] = 0.02f * std::sin(0.0007f * float(i % 65521u) + 0.3f);
    upload(B.x, x);
    upload(B.conv_in, cb);
    upload(B.s_in, sb);
    B.run(M);  // warm-up (pipeline/page-in)
    double ms = B.run(M);
    std::printf("[gdn block M=%u] GPU batch time: %.3f ms\n", M, ms);

    const float* mixed = static_cast<const float*>(B.mixed.data());
    const float* zg = static_cast<const float*>(B.z.data());
    const float* ag = static_cast<const float*>(B.a.data());
    const float* bg = static_cast<const float*>(B.b.data());
    const float* gated = static_cast<const float*>(B.gated.data());
    const float* attn = static_cast<const float*>(B.attn_out.data());

    // Projections on sampled rows (CPU dequant + FP32 matmul).
    const uint32_t rows[4] = {0, 511, 1023, 2047};
    std::vector<float> xs(size_t(4) * HID);
    for (int i = 0; i < 4; ++i) std::memcpy(&xs[size_t(i) * HID], &x[size_t(rows[i]) * HID], HID * sizeof(float));
    struct PC { const char* name; const Proj* p; const float* got; uint32_t N; };
    PC pcs[4] = {{"proj qkv rows", &B.qkv, mixed, CONV_DIM},
                 {"proj z rows", &B.zp, zg, VDIM},
                 {"proj a rows", &B.ap, ag, HV},
                 {"proj b rows", &B.bp, bg, HV}};
    for (const PC& pc : pcs) {
        std::vector<float> ref(size_t(4) * pc.N), got(size_t(4) * pc.N);
        cpu_qmm(*pc.p, xs.data(), 4, ref.data());
        for (int i = 0; i < 4; ++i)
            std::memcpy(&got[size_t(i) * pc.N], pc.got + size_t(rows[i]) * pc.N, pc.N * sizeof(float));
        compare(pc.name, got.data(), ref.data(), ref.size(), tol_for(ref, 1e-4) + 1e-4, 0.99999);
    }
    {
        std::vector<float> gs(size_t(4) * VDIM), ref(size_t(4) * HID), got(size_t(4) * HID);
        for (int i = 0; i < 4; ++i) {
            std::memcpy(&gs[size_t(i) * VDIM], gated + size_t(rows[i]) * VDIM, VDIM * sizeof(float));
            std::memcpy(&got[size_t(i) * HID], attn + size_t(rows[i]) * HID, HID * sizeof(float));
        }
        cpu_qmm(B.outp, gs.data(), 4, ref.data());
        compare("out_proj rows", got.data(), ref.data(), ref.size(), tol_for(ref, 1e-4) + 1e-4, 0.99999);
    }

    // GDN kernels vs CPU FP32 on the GPU projection outputs (all 2048 steps for sampled heads).
    const std::vector<uint32_t> hvs = {0, 15, 16, 31};
    auto t0 = std::chrono::steady_clock::now();
    GdnRef r;
    cpu_gdn(B.host, M, mixed, zg, ag, bg, cb.data(), sb.data(), hvs, &r);
    double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  CPU fp32 reference time: %.1f ms\n", cpu_ms);
    compare("conv_out (all 2048 rows)", static_cast<const float*>(B.conv_out.data()), r.conv_out.data(),
            r.conv_out.size(), 5e-4, 0.99999);
    compare("conv_state_out", static_cast<const float*>(B.conv_state_out.data()), r.conv_state.data(),
            r.conv_state.size(), 5e-4, 0.99999);
    const float* sout = static_cast<const float*>(B.s_out.data());
    for (uint32_t hv : hvs) {
        char lbl[64];
        std::vector<float> got = slice_head(gated, M, hv, VDIM), ref = slice_head(r.gated.data(), M, hv, VDIM);
        std::snprintf(lbl, sizeof(lbl), "gated hv=%u (2048 steps)", hv);
        compare(lbl, got.data(), ref.data(), got.size(), 5e-4, 0.99999);
        std::snprintf(lbl, sizeof(lbl), "state_out hv=%u", hv);
        compare(lbl, sout + size_t(hv) * DV * DK, r.state_out.data() + size_t(hv) * DV * DK, size_t(DV) * DK, 5e-4,
                0.99999);
    }
}

static void microbench(GdnBlock& B, uint32_t M) {
    std::vector<float> x(size_t(M) * HID), cb(size_t(3) * CONV_DIM), sb(STATE_ELEMS);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.5f * std::sin(0.0137f * float(i % 4099u));
    for (size_t i = 0; i < cb.size(); ++i) cb[i] = 0.3f * std::sin(0.011f * float(i % 9973u));
    for (size_t i = 0; i < sb.size(); ++i) sb[i] = 0.02f * std::sin(0.0007f * float(i % 65521u) + 0.3f);
    upload(B.x, x);
    upload(B.conv_in, cb);
    upload(B.s_in, sb);
    for (int i = 0; i < 10; ++i) B.run(M);
    const int iters = 50;
    double tot = 0, mn = 1e30;
    for (int i = 0; i < iters; ++i) {
        double ms = B.run(M);
        tot += ms;
        mn = std::min(mn, ms);
    }
    std::printf("microbench GDN layer 0 M=%u (10 warmup + %d timed, one Metal4Batch each): avg_ms=%.3f min_ms=%.3f\n",
                M, iters, tot / iters, mn);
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

        GdnBlock B;
        CHECK(B.init(&ctx, model, "language_model.model.layers.0.linear_attn", &err), "gdn init: %s", err.c_str());
        if (g_fail) return 1;
        std::printf("byte_rem: conv_w=%u A_log=%u dt_bias=%u norm_w=%u qkv.w=%u out.w=%u\n", B.conv_w.byte_rem,
                    B.a_log.byte_rem, B.dt_bias.byte_rem, B.norm_w.byte_rem, B.qkv.w.byte_rem, B.outp.w.byte_rem);

        const std::string gdir = kGoldenDir;
        golden_case(B, 1, gdir);
        golden_case(B, 4, gdir);
        if (g_fail) return 1;
        prefill_case(B);
        microbench(B, 1);
        microbench(B, 4);

        std::printf(g_fail ? "test_gdn: FAILED (%d)\n" : "test_gdn: PASS\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
