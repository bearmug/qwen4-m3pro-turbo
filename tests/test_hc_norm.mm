// test_hc_norm.mm - B2.1 parity + microbenchmark for the fused HyperConnection block
// (shaders/hc_norm.metal + qmm.metal gemv projections) in ONE Metal4Batch per block.
#import <Foundation/Foundation.h>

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

// Must match HcParams in shaders/hc_norm.metal byte-for-byte.
struct HcParams {
    uint32_t M;
    uint32_t has_write;
    uint32_t has_combine;
    uint32_t hc_norm_rem;
};

static constexpr uint32_t kGroup = 2048, kStreams = 4, kHyper = kGroup * kStreams, kMix = 256, kMaxM = 4;

struct Proj {
    uint32_t bits = 0, gs_shift = 0, K = 0, N = 0;
    TensorGpuView w, s, b;
};

struct HcBlockWeights {
    TensorGpuView hc_norm;
    Proj down, up, inject;
    bool has_inject = false;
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

static bool load_block(MetalCtx& ctx, const SafetensorsModel& model, const std::string& prefix, bool with_inject,
                       HcBlockWeights* out, std::string* err) {
    out->hc_norm = ctx.tensor_view_by_name(model, prefix + ".hc_norm.weight", err);
    if (!out->hc_norm.ok) return false;
    if (!load_proj(ctx, model, prefix + ".input_mix_weight_down", kHyper, kMix, &out->down, err)) return false;
    if (!load_proj(ctx, model, prefix + ".input_mix_weight_up", kMix, kHyper, &out->up, err)) return false;
    out->has_inject = with_inject;
    if (with_inject && !load_proj(ctx, model, prefix + ".block_inject_weight", kHyper, kStreams, &out->inject, err))
        return false;
    return true;
}

struct Runner {
    MetalCtx* ctx = nullptr;
    Metal4Batch batch;
    id<MTLComputePipelineState> pso_wn = nil, pso_silu = nil, pso_mix = nil, pso_g1 = nil, pso_g4 = nil;
    GpuBuffer hyper_in, branch, inject_w, hyper_out, normed, mix_down, raw_inj, mix_act, mix_up, mixed_out, inject_out;

    bool init(MetalCtx* c, std::string* err) {
        ctx = c;
        pso_wn = ctx->pipeline("hc_norm.metal", "hc_write_norm", err);
        pso_silu = ctx->pipeline("hc_norm.metal", "hc_silu_div4", err);
        pso_mix = ctx->pipeline("hc_norm.metal", "hc_mix_streams", err);
        pso_g1 = ctx->pipeline("qmm.metal", "qmm_gemv_m1", err);
        pso_g4 = ctx->pipeline("qmm.metal", "qmm_gemv_m4", err);
        if (!pso_wn || !pso_silu || !pso_mix || !pso_g1 || !pso_g4) return false;
        auto fb = [&](size_t n) { return ctx->alloc_buffer(n * sizeof(float)); };
        hyper_in = fb(kMaxM * kHyper);
        branch = fb(kMaxM * kGroup);
        inject_w = fb(kMaxM * kStreams);
        hyper_out = fb(kMaxM * kHyper);
        normed = fb(kMaxM * kHyper);
        mix_down = fb(kMaxM * kMix);
        raw_inj = fb(kMaxM * kStreams);
        mix_act = fb(kMaxM * kMix);
        mix_up = fb(kMaxM * kHyper);
        mixed_out = fb(kMaxM * kGroup);
        inject_out = fb(kMaxM * kStreams);
        if (!hyper_in.ok() || !branch.ok() || !inject_w.ok() || !hyper_out.ok() || !normed.ok() || !mix_down.ok() ||
            !raw_inj.ok() || !mix_act.ok() || !mix_up.ok() || !mixed_out.ok() || !inject_out.ok()) {
            if (err) *err = "buffer alloc failed";
            return false;
        }
        return batch.init(ctx, 256 * 1024, err);
    }

    void gemv(uint32_t M, const Proj& p, uint64_t x, uint64_t y) {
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
        uint64_t addrs[5] = {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y};
        bool ok = batch.dispatch_with_uniform(M == 1 ? pso_g1 : pso_g4, addrs, 5, &q, sizeof(q),
                                              MTLSizeMake((p.N + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
        CHECK(ok, "qmm dispatch failed");
    }

    // Encodes + runs the whole HC block in ONE command buffer. Returns elapsed ms (or -1 on failure).
    double run(uint32_t M, bool has_write, bool has_combine, const HcBlockWeights& w) {
        std::string err;
        if (!batch.begin(&err)) { CHECK(false, "begin: %s", err.c_str()); return -1; }
        HcParams hp{M, has_write ? 1u : 0u, has_combine ? 1u : 0u, w.hc_norm.byte_rem};
        {
            uint64_t a[6] = {hyper_in.gpu_address(), branch.gpu_address(), inject_w.gpu_address(),
                             w.hc_norm.gpu_address, hyper_out.gpu_address(), normed.gpu_address()};
            bool ok = batch.dispatch_with_uniform(pso_wn, a, 6, &hp, sizeof(hp), MTLSizeMake(M * kStreams, 1, 1),
                                                  MTLSizeMake(256, 1, 1));
            CHECK(ok, "hc_write_norm dispatch failed");
        }
        batch.barrier();
        gemv(M, w.down, normed.gpu_address(), mix_down.gpu_address());
        if (has_combine) gemv(M, w.inject, normed.gpu_address(), raw_inj.gpu_address());
        batch.barrier();
        {
            uint64_t a[4] = {mix_down.gpu_address(), raw_inj.gpu_address(), mix_act.gpu_address(),
                             inject_out.gpu_address()};
            bool ok = batch.dispatch_with_uniform(pso_silu, a, 4, &hp, sizeof(hp),
                                                  MTLSizeMake((M * kMix + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
            CHECK(ok, "hc_silu_div4 dispatch failed");
        }
        batch.barrier();
        gemv(M, w.up, mix_act.gpu_address(), mix_up.gpu_address());
        batch.barrier();
        {
            uint64_t a[3] = {mix_up.gpu_address(), normed.gpu_address(), mixed_out.gpu_address()};
            bool ok = batch.dispatch_with_uniform(pso_mix, a, 3, &hp, sizeof(hp),
                                                  MTLSizeMake((M * kGroup + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
            CHECK(ok, "hc_mix_streams dispatch failed");
        }
        double ms = 0;
        if (!batch.end_and_wait(&ms, &err)) { CHECK(false, "end_and_wait: %s", err.c_str()); return -1; }
        return ms;
    }
};

static void upload(const GpuBuffer& b, const std::vector<float>& v) {
    std::memcpy(b.data(), v.data(), v.size() * sizeof(float));
}

static void compare(const char* label, const GpuBuffer& got, const std::vector<float>& ref) {
    ParityStats st = compute_parity(static_cast<const float*>(got.data()), ref.data(), ref.size());
    float ref_at_max = ref[st.max_idx];
    double ref_abs = std::fabs(double(ref_at_max));
    double bf16_ulp = (ref_abs > 0.0) ? std::ldexp(1.0, int(std::floor(std::log2(ref_abs))) - 7) : 0.0;
    double lim = std::max(1e-2, 1.5 * bf16_ulp);  // account for MLX BF16 intermediates & output (7-bit mantissa)
    bool ok = st.pass(lim, 0.9999);
    std::printf("  %-28s n=%zu max_abs_err=%.3e (lim=%.2e, ref=%.3f) cos_sim=%.7f %s\n", label, ref.size(),
                st.max_abs_err, lim, ref_at_max, st.cos_sim, ok ? "ok" : "FAIL");
    CHECK(ok, "%s parity (max_abs_err=%g cos=%g idx=%zu)", label, st.max_abs_err, st.cos_sim, st.max_idx);
}

using Npz = std::unordered_map<std::string, NpyArray>;

static bool get(const Npz& z, const std::string& k, std::vector<float>* out, size_t expect) {
    auto it = z.find(k);
    if (it == z.end()) { CHECK(false, "missing npz key %s", k.c_str()); return false; }
    *out = it->second.to_f32_vec();
    if (out->size() != expect) { CHECK(false, "key %s numel=%zu expected %zu", k.c_str(), out->size(), expect); return false; }
    return true;
}

struct Case {
    const char* name;
    uint32_t layer;
    bool mlp;
};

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

        HcBlockWeights l0_attn, l0_mlp, l3_attn, root;
        const std::string lp = "language_model.model.layers.";
        CHECK(load_block(ctx, model, lp + "0.attn_hyper_connection", true, &l0_attn, &err), "%s", err.c_str());
        CHECK(load_block(ctx, model, lp + "0.mlp_hyper_connection", true, &l0_mlp, &err), "%s", err.c_str());
        CHECK(load_block(ctx, model, lp + "3.attn_hyper_connection", true, &l3_attn, &err), "%s", err.c_str());
        CHECK(load_block(ctx, model, "language_model.model.hyper_connection_mixer", false, &root, &err), "%s",
              err.c_str());
        if (g_fail) return 1;
        std::printf("hc_norm.weight byte_rem: l0_attn=%u l0_mlp=%u l3_attn=%u root=%u\n", l0_attn.hc_norm.byte_rem,
                    l0_mlp.hc_norm.byte_rem, l3_attn.hc_norm.byte_rem, root.hc_norm.byte_rem);

        const std::string gdir = kGoldenDir;
        double bench_ms[2] = {0, 0};

        for (uint32_t M : {1u, 4u}) {
            Npz z;
            std::string zp = gdir + (M == 1 ? "/subblocks_m1.npz" : "/subblocks_m4.npz");
            CHECK(load_npz_file(zp, &z, &err), "%s", err.c_str());
            if (g_fail) return 1;
            std::printf("== M=%u (%s)\n", M, zp.c_str());

            // 1. Layer 0 attn HC (no write, with combine)
            {
                std::vector<float> in, mixed, wout;
                if (get(z, "l0_in", &in, M * kHyper) && get(z, "l0_attn_hc_mixed", &mixed, M * kGroup) &&
                    get(z, "l0_attn_hc_w", &wout, M * kStreams)) {
                    upload(R.hyper_in, in);
                    double ms = R.run(M, false, true, l0_attn);
                    std::printf("[l0 attn_hc M=%u] %.3f ms\n", M, ms);
                    compare("l0_attn_hc_mixed", R.mixed_out, mixed);
                    compare("l0_attn_hc_w", R.inject_out, wout);
                }
            }
            // 2. Layer 0 mlp HC (write + combine)
            {
                std::vector<float> hin, br, wa, mixed, hyper, wout;
                if (get(z, "l0_attn_hc_hyper", &hin, M * kHyper) && get(z, "l0_attn_out", &br, M * kGroup) &&
                    get(z, "l0_attn_hc_w", &wa, M * kStreams) && get(z, "l0_mlp_hc_mixed", &mixed, M * kGroup) &&
                    get(z, "l0_mlp_hc_hyper", &hyper, M * kHyper) && get(z, "l0_mlp_hc_w", &wout, M * kStreams)) {
                    upload(R.hyper_in, hin);
                    upload(R.branch, br);
                    upload(R.inject_w, wa);
                    double ms = R.run(M, true, true, l0_mlp);
                    std::printf("[l0 mlp_hc write M=%u] %.3f ms\n", M, ms);
                    compare("l0_mlp_hc_mixed", R.mixed_out, mixed);
                    compare("l0_mlp_hc_hyper", R.hyper_out, hyper);
                    compare("l0_mlp_hc_w", R.inject_out, wout);
                }
            }
            // 3. Layer 3 attn HC (no write, with combine)
            {
                std::vector<float> in, mixed, wout;
                if (get(z, "l3_in", &in, M * kHyper) && get(z, "l3_attn_hc_mixed", &mixed, M * kGroup) &&
                    get(z, "l3_attn_hc_w", &wout, M * kStreams)) {
                    upload(R.hyper_in, in);
                    double ms = R.run(M, false, true, l3_attn);
                    std::printf("[l3 attn_hc M=%u] %.3f ms\n", M, ms);
                    compare("l3_attn_hc_mixed", R.mixed_out, mixed);
                    compare("l3_attn_hc_w", R.inject_out, wout);
                }
            }
            // Microbench: layer-0 attn HC block, whole batch (encode + commit + wait), warm.
            {
                std::vector<float> in;
                if (get(z, "l0_in", &in, M * kHyper)) {
                    upload(R.hyper_in, in);
                    for (int i = 0; i < 5; ++i) R.run(M, false, true, l0_attn);
                    const int iters = 50;
                    double tot = 0;
                    for (int i = 0; i < iters; ++i) tot += R.run(M, false, true, l0_attn);
                    bench_ms[M == 1 ? 0 : 1] = tot / iters;
                }
            }
        }

        // 4. Root mixer (no write, no combine), M=1
        {
            NpyArray a, b;
            CHECK(load_npy_file(gdir + "/step0_layer_out_39.npy", &a, &err), "%s", err.c_str());
            CHECK(load_npy_file(gdir + "/step0_final_mixed.npy", &b, &err), "%s", err.c_str());
            if (g_fail) return 1;
            std::vector<float> in = a.to_f32_vec(), ref = b.to_f32_vec();
            CHECK(in.size() == kHyper, "step0_layer_out_39 numel=%zu", in.size());
            CHECK(ref.size() == kGroup, "step0_final_mixed numel=%zu", ref.size());
            if (!g_fail) {
                upload(R.hyper_in, in);
                double ms = R.run(1, false, false, root);
                std::printf("== root hyper_connection_mixer M=1: %.3f ms\n", ms);
                compare("root_final_mixed", R.mixed_out, ref);
            }
        }

        std::printf("microbench (avg of 50, one Metal4Batch per HC block, incl. commit/wait): M=1 %.3f ms/block, "
                    "M=4 %.3f ms/block\n", bench_ms[0], bench_ms[1]);

        std::printf(g_fail ? "test_hc_norm: FAILED (%d)\n" : "test_hc_norm: PASS\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
