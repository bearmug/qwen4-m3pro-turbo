// test_qmm.mm - B2.2 parity + microbenchmarks for qmm.metal (embed_lookup_q8, qmm_gemv_m1/m4, qmm_gemm_tiled).
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../shaders/qmm_common.h"
#include "../src/metal_ctx.h"
#include "../src/safetensors.h"
#include "npy_reader.h"
#include "test_paths.h"

using namespace qwen4;

static const char* kModelDir = qwen4::test_model_dir();
static const char* kGoldenDir =
    qwen4::test_golden_smoke_slash_dir();
static const char* kShader = "qmm.metal";

static int g_fail = 0;

static void report(const char* label, const ParityStats& s) {
    bool ok = s.pass(1e-2, 0.9999);
    std::printf("  [%s] %-58s max_abs_err=%.3e cos_sim=%.8f\n", ok ? "PASS" : "FAIL", label, s.max_abs_err, s.cos_sim);
    if (!ok) ++g_fail;
}

static void fail(const std::string& msg) {
    std::printf("  [FAIL] %s\n", msg.c_str());
    ++g_fail;
}

// ------------------------------------------------------------------------------------------
// Quantized tensor description (GPU views + CPU pointers)
// ------------------------------------------------------------------------------------------
struct QTensor {
    std::string prefix;
    const TensorInfo* tw = nullptr;
    const TensorInfo* ts = nullptr;
    const TensorInfo* tb = nullptr;
    TensorGpuView w, s, b;
    uint32_t bits = 0;       // 0 => BF16
    uint32_t gs_shift = 0;
    uint32_t N = 0;          // rows per expert / dense matrix
    uint32_t K = 0;
    uint32_t w_stride = 0;   // u32 words per row (bits>0) or bf16 elems per row (bits==0)
    uint32_t s_stride = 0;   // groups per row
};

static bool load_qtensor(MetalCtx& ctx, const SafetensorsModel& model, const std::string& prefix, QTensor* q,
                         std::string* err) {
    q->prefix = prefix;
    q->tw = model.find(prefix + ".weight");
    if (!q->tw) { *err = "missing tensor " + prefix + ".weight"; return false; }
    q->ts = model.find(prefix + ".scales");
    q->tb = model.find(prefix + ".biases");
    const std::vector<int64_t>& sh = q->tw->shape;
    if (sh.size() < 2) { *err = "bad weight rank for " + prefix; return false; }
    q->N = static_cast<uint32_t>(sh[sh.size() - 2]);
    q->w = ctx.tensor_view(model, *q->tw);
    if (!q->w.ok) { *err = "wrap failed " + prefix; return false; }
    if (q->ts && q->tb) {
        QuantInfo qi = model.quant_for_module(prefix);
        if (!qi.quantized()) { *err = "no quant info for " + prefix; return false; }
        q->bits = static_cast<uint32_t>(qi.bits);
        uint32_t gs = static_cast<uint32_t>(qi.group_size);
        uint32_t sh_ = 0;
        while ((1u << sh_) < gs) ++sh_;
        if ((1u << sh_) != gs) { *err = "group size not pow2 for " + prefix; return false; }
        q->gs_shift = sh_;
        q->w_stride = static_cast<uint32_t>(sh.back());
        q->s_stride = static_cast<uint32_t>(q->ts->shape.back());
        q->K = q->s_stride * gs;
        q->s = ctx.tensor_view(model, *q->ts);
        q->b = ctx.tensor_view(model, *q->tb);
        if (!q->s.ok || !q->b.ok) { *err = "wrap failed scales/biases " + prefix; return false; }
        if (q->w_stride * 32u != q->K * q->bits) { *err = "w_stride mismatch for " + prefix; return false; }
    } else {
        if (q->tw->dtype != "BF16") { *err = prefix + ": unquantized but not BF16"; return false; }
        q->bits = 0;
        q->K = static_cast<uint32_t>(sh.back());
        q->w_stride = q->K;
        q->s_stride = 0;
        q->s = q->w;
        q->b = q->w;
    }
    return true;
}

static QmmParams make_params(const QTensor& q, uint32_t M, uint32_t expert_offset_rows) {
    QmmParams p{};
    p.M = M; p.K = q.K; p.N = q.N; p.bits = q.bits; p.gs_shift = q.gs_shift;
    p.w_rem = q.w.byte_rem; p.s_rem = q.s.byte_rem; p.b_rem = q.b.byte_rem;
    p.w_stride_u32 = q.w_stride; p.s_stride_u16 = q.s_stride;
    p.expert_offset_rows = expert_offset_rows;
    return p;
}

// ------------------------------------------------------------------------------------------
// CPU reference dequantization (independent byte-level bit extraction)
// ------------------------------------------------------------------------------------------
static float bf16_cpu(const uint8_t* p) {
    uint32_t u = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
    u <<= 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void cpu_dequant_row(const QTensor& q, uint32_t row /*flat row incl. expert offset*/, float* out) {
    if (q.bits == 0) {
        const uint8_t* base = q.tw->ptr + static_cast<size_t>(row) * q.K * 2;
        for (uint32_t k = 0; k < q.K; ++k) out[k] = bf16_cpu(base + 2 * static_cast<size_t>(k));
        return;
    }
    const uint8_t* wbase = q.tw->ptr + static_cast<size_t>(row) * q.w_stride * 4;
    const uint8_t* sbase = q.ts->ptr + static_cast<size_t>(row) * q.s_stride * 2;
    const uint8_t* bbase = q.tb->ptr + static_cast<size_t>(row) * q.s_stride * 2;
    const uint32_t mask = (1u << q.bits) - 1u;
    for (uint32_t k = 0; k < q.K; ++k) {
        size_t bitoff = static_cast<size_t>(k) * q.bits;
        size_t byte = bitoff >> 3;
        uint32_t sh = static_cast<uint32_t>(bitoff & 7);
        uint32_t v = static_cast<uint32_t>(wbase[byte]) | (static_cast<uint32_t>(wbase[byte + 1 < q.w_stride * 4u ? byte + 1 : byte]) << 8);
        uint32_t qv = (v >> sh) & mask;
        uint32_t g = k >> q.gs_shift;
        float s = bf16_cpu(sbase + 2 * static_cast<size_t>(g));
        float b = bf16_cpu(bbase + 2 * static_cast<size_t>(g));
        out[k] = static_cast<float>(qv) * s + b;
    }
}

// ------------------------------------------------------------------------------------------
// GPU run helpers
// ------------------------------------------------------------------------------------------
struct Env {
    MetalCtx* ctx;
    Metal4Batch* batch;
};

static bool run_matmul(Env& env, const char* kernel, const GpuBuffer& x, const QTensor& q, const GpuBuffer& y,
                       const QmmParams& p, int iters, double* ms_total) {
    std::string err;
    const bool is_sk4 = (std::strncmp(kernel, "qmm_gemm_m8_sk4", 15) == 0);
    const char* shader = is_sk4 ? "moe_prefill_qmm.metal" : kShader;
    id<MTLComputePipelineState> pso = env.ctx->pipeline(shader, kernel, &err);
    if (!pso) { fail(std::string("pipeline ") + kernel + ": " + err); return false; }
    uint64_t addrs[5] = {x.gpu_address(), q.w.gpu_address, q.s.gpu_address, q.b.gpu_address, y.gpu_address()};
    MTLSize grid, tg;
    if (std::strcmp(kernel, "qmm_gemm_tiled") == 0) {
        grid = MTLSizeMake((p.N + 31) / 32, (p.M + 31) / 32, 1);
    } else if (is_sk4) {
        grid = MTLSizeMake((p.N + 15) / 16, 1, 1);
    } else {
        grid = MTLSizeMake((p.N + 3) / 4, 1, 1);
    }
    tg = MTLSizeMake(128, 1, 1);
    if (!env.batch->begin(&err)) { fail("batch begin: " + err); return false; }
    for (int i = 0; i < iters; ++i) {
        if (!env.batch->dispatch_with_uniform(pso, addrs, 5, &p, sizeof(p), grid, tg)) {
            fail("dispatch failed");
            return false;
        }
    }
    double ms = 0.0;
    if (!env.batch->end_and_wait(&ms, &err)) { fail("end_and_wait: " + err); return false; }
    if (ms_total) *ms_total = ms;
    return true;
}

static void fill_random(float* x, size_t n, uint32_t seed) {
    uint32_t s = seed * 2654435761u + 12345u;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        x[i] = (static_cast<float>(s >> 8) / 16777216.0f - 0.5f) * 2.0f;  // [-1, 1)
    }
}

// ------------------------------------------------------------------------------------------
// Check 3: real-weight CPU reference
// ------------------------------------------------------------------------------------------
static const char* sk4_kernel_name(uint32_t bits, bool hilo) {
    switch (bits) {
        case 0: return hilo ? "qmm_gemm_m8_sk4_hilo_q0" : "qmm_gemm_m8_sk4_q0";
        case 3: return hilo ? "qmm_gemm_m8_sk4_hilo_q3" : "qmm_gemm_m8_sk4_q3";
        case 4: return hilo ? "qmm_gemm_m8_sk4_hilo_q4" : "qmm_gemm_m8_sk4_q4";
        case 5: return hilo ? "qmm_gemm_m8_sk4_hilo_q5" : "qmm_gemm_m8_sk4_q5";
        case 6: return hilo ? "qmm_gemm_m8_sk4_hilo_q6" : "qmm_gemm_m8_sk4_q6";
        case 8: return hilo ? "qmm_gemm_m8_sk4_hilo_q8" : "qmm_gemm_m8_sk4_q8";
        default: return nullptr;
    }
}

static void check_tensor(Env& env, const SafetensorsModel& model, const std::string& prefix, const char* label,
                         uint32_t expert, bool is_expert, bool do_m2048) {
    QTensor q;
    std::string err;
    if (!load_qtensor(*env.ctx, model, prefix, &q, &err)) { fail(std::string(label) + ": " + err); return; }
    const uint32_t off = is_expert ? expert * q.N : 0;
    std::printf("%s (bits=%u gs=%u N=%u K=%u expert_off_rows=%u w_rem=%u s_rem=%u b_rem=%u)\n", label, q.bits,
                1u << q.gs_shift, q.N, q.K, off, q.w.byte_rem, q.s.byte_rem, q.b.byte_rem);

    std::vector<float> Wd(static_cast<size_t>(q.N) * q.K);
    for (uint32_t n = 0; n < q.N; ++n) cpu_dequant_row(q, off + n, &Wd[static_cast<size_t>(n) * q.K]);

    struct Case { const char* kernel; uint32_t M; };
    std::vector<Case> cases = {{"qmm_gemv_m1", 1}, {"qmm_gemv_m4", 4}};
    if ((q.K % 32u) == 0u) {
        if (const char* k = sk4_kernel_name(q.bits, false)) cases.push_back({k, 8});
        if (const char* k = sk4_kernel_name(q.bits, true)) cases.push_back({k, 8});
    }
    if (do_m2048) cases.push_back({"qmm_gemm_tiled", 2048});

    for (const Case& c : cases) {
        const uint32_t M = c.M;
        GpuBuffer xb = env.ctx->alloc_buffer(static_cast<size_t>(M) * q.K * 4);
        GpuBuffer yb = env.ctx->alloc_buffer(static_cast<size_t>(M) * q.N * 4);
        if (!xb.ok() || !yb.ok()) { fail("alloc failed"); return; }
        float* x = static_cast<float*>(xb.data());
        fill_random(x, static_cast<size_t>(M) * q.K, 7u + M);
        std::memset(yb.data(), 0xFF, yb.size);
        QmmParams p = make_params(q, M, off);
        if (!run_matmul(env, c.kernel, xb, q, yb, p, 1, nullptr)) return;
        double ms_gemm = 0.0;
        if (M == 2048) {
            run_matmul(env, c.kernel, xb, q, yb, p, 1, &ms_gemm);
        }

        std::vector<uint32_t> rows;
        if (M <= 8) {
            for (uint32_t m = 0; m < M; ++m) rows.push_back(m);
        } else {
            for (uint32_t m : {0u, 1u, 2u, 31u, 32u, 33u, 1000u, 1024u, 2040u, 2041u, 2042u, 2043u, 2044u, 2045u, 2046u, 2047u})
                if (m < M) rows.push_back(m);
        }
        std::vector<float> got, ref;
        const float* y = static_cast<const float*>(yb.data());
        for (uint32_t m : rows) {
            for (uint32_t n = 0; n < q.N; ++n) {
                double acc = 0.0;
                const float* wr = &Wd[static_cast<size_t>(n) * q.K];
                const float* xr = x + static_cast<size_t>(m) * q.K;
                for (uint32_t k = 0; k < q.K; ++k) acc += static_cast<double>(wr[k]) * xr[k];
                ref.push_back(static_cast<float>(acc));
                got.push_back(y[static_cast<size_t>(m) * q.N + n]);
            }
        }
        char lab[160];
        if (M == 2048) {
            std::snprintf(lab, sizeof(lab), "%s M=%u %s (%.2f ms)", c.kernel, M,
                          is_expert ? ("expert" + std::to_string(expert)).c_str() : "", ms_gemm);
        } else {
            std::snprintf(lab, sizeof(lab), "%s M=%u %s", c.kernel, M,
                          is_expert ? ("expert" + std::to_string(expert)).c_str() : "");
        }
        report(lab, compute_parity(got.data(), ref.data(), got.size()));
    }
}

static const TensorInfo* find_first(const SafetensorsModel& m, std::initializer_list<const char*> names,
                                    std::string* chosen) {
    for (const char* n : names) {
        if (const TensorInfo* t = m.find(n)) { *chosen = n; return t; }
    }
    return nullptr;
}

static std::vector<float> load_f32(const std::string& file, std::string* err) {
    NpyArray a;
    if (!load_npy_file(std::string(kGoldenDir) + file, &a, err)) return {};
    if (a.descr != "<f4" && a.descr != "f4") { *err = file + ": unsupported dtype " + a.descr; return {}; }
    return a.to_f32_vec();
}

int main() {
    @autoreleasepool {
        std::string err;
        MetalCtx ctx;
        if (!ctx.init("", true, &err)) { std::printf("metal init: %s\n", err.c_str()); return 1; }
        if (!ctx.metal4_queue_ok()) { std::printf("Metal 4 queue unavailable: %s\n", ctx.metal4_status().c_str()); return 1; }
        SafetensorsModel model;
        if (!model.open(kModelDir, &err)) { std::printf("open model: %s\n", err.c_str()); return 1; }
        Metal4Batch batch;
        if (!batch.init(&ctx, 256 * 1024, &err)) { std::printf("batch init: %s\n", err.c_str()); return 1; }
        Env env{&ctx, &batch};

        // ---------------- 1. embed_lookup_q8 ----------------
        std::printf("== embed_lookup_q8 ==\n");
        {
            NpyArray ids;
            std::string chosen;
            if (!load_npy_file(std::string(kGoldenDir) + "generated_ids.npy", &ids, &err) || ids.numel() == 0) {
                fail("generated_ids.npy: " + err);
            } else {
                uint32_t token = 0;
                if (ids.descr == "<i8" || ids.descr == "i8") token = static_cast<uint32_t>(ids.as_i64()[0]);
                else token = static_cast<uint32_t>(ids.as_i32()[0]);
                std::vector<float> ref = load_f32("step0_embed.npy", &err);
                std::string base;
                const TensorInfo* tw = find_first(model, {"language_model.model.embed_tokens.weight",
                                                          "language_model.embed_tokens.weight",
                                                          "model.embed_tokens.weight"}, &base);
                if (ref.empty()) fail("step0_embed: " + err);
                else if (!tw) fail("embed_tokens.weight not found");
                else {
                    base = base.substr(0, base.size() - 7);
                    QTensor q;
                    if (!load_qtensor(ctx, model, base, &q, &err)) fail("embed: " + err);
                    else {
                        const uint32_t K = q.K;
                        const bool tile = (ref.size() == static_cast<size_t>(4) * K);
                        EmbedParams ep{};
                        ep.token_id = token; ep.K = K; ep.bits = q.bits; ep.gs_shift = q.gs_shift;
                        ep.w_rem = q.w.byte_rem; ep.s_rem = q.s.byte_rem; ep.b_rem = q.b.byte_rem;
                        ep.w_stride_u32 = q.w_stride; ep.s_stride_u16 = q.s_stride; ep.tile_hc = tile ? 1u : 0u;
                        GpuBuffer ob = ctx.alloc_buffer(static_cast<size_t>(4) * K * 4);
                        std::memset(ob.data(), 0xFF, ob.size);
                        id<MTLComputePipelineState> pso = ctx.pipeline(kShader, "embed_lookup_q8", &err);
                        if (!pso) fail("pipeline embed: " + err);
                        else if (ref.size() != K && ref.size() != static_cast<size_t>(4) * K) fail("unexpected embed golden size");
                        else {
                            uint64_t addrs[4] = {q.w.gpu_address, q.s.gpu_address, q.b.gpu_address, ob.gpu_address()};
                            batch.begin(&err);
                            bool ok = batch.dispatch_with_uniform(pso, addrs, 4, &ep, sizeof(ep),
                                                                  MTLSizeMake((K / 4 + 127) / 128, 1, 1), MTLSizeMake(128, 1, 1));
                            if (!ok || !batch.end_and_wait(nullptr, &err)) fail("embed dispatch: " + err);
                            else {
                                std::printf("  token_id=%u bits=%u tile_hc=%u\n", token, q.bits, ep.tile_hc);
                                report("embed_lookup_q8 vs step0_embed", compute_parity(static_cast<const float*>(ob.data()), ref.data(), ref.size()));
                            }
                        }
                    }
                }
            }
        }

        // ---------------- 2. lm_head ----------------
        std::printf("== lm_head (qmm_gemv_m1 / m4) ==\n");
        {
            std::vector<float> xin = load_f32("step0_final_mixed.npy", &err);
            std::vector<float> ref = xin.empty() ? std::vector<float>() : load_f32("step0_logits.npy", &err);
            std::string base;
            const TensorInfo* tw = find_first(model, {"language_model.lm_head.weight", "lm_head.weight"}, &base);
            if (xin.empty() || ref.empty()) fail("golden load: " + err);
            else if (!tw) fail("lm_head.weight not found");
            else {
                base = base.substr(0, base.size() - 7);
                QTensor q;
                if (!load_qtensor(ctx, model, base, &q, &err)) fail("lm_head: " + err);
                else if (xin.size() != q.K || ref.size() != q.N) {
                    fail("lm_head golden size mismatch: x=" + std::to_string(xin.size()) + " logits=" + std::to_string(ref.size()));
                } else {
                    std::printf("  bits=%u gs=%u N=%u K=%u w_rem=%u\n", q.bits, 1u << q.gs_shift, q.N, q.K, q.w.byte_rem);
                    const double bytes_w = static_cast<double>(q.tw->nbytes + q.ts->nbytes + q.tb->nbytes);
                    for (uint32_t M : {1u, 4u}) {
                        const char* kernel = (M == 1) ? "qmm_gemv_m1" : "qmm_gemv_m4";
                        GpuBuffer xb = ctx.alloc_buffer(static_cast<size_t>(M) * q.K * 4);
                        GpuBuffer yb = ctx.alloc_buffer(static_cast<size_t>(M) * q.N * 4);
                        float* x = static_cast<float*>(xb.data());
                        for (uint32_t m = 0; m < M; ++m) std::memcpy(x + static_cast<size_t>(m) * q.K, xin.data(), q.K * 4);
                        std::memset(yb.data(), 0xFF, yb.size);
                        QmmParams p = make_params(q, M, 0);
                        if (!run_matmul(env, kernel, xb, q, yb, p, 1, nullptr)) continue;
                        const float* y = static_cast<const float*>(yb.data());
                        size_t ref_arg = std::max_element(ref.begin(), ref.end()) - ref.begin();
                        // Verify GPU FP32 lm_head against CPU FP32 reference on row 0 (sample 256 cols incl. argmax)
                        {
                            std::vector<float> wr(q.K), sg, sr;
                            for (size_t idx = 0; idx < q.N; idx += q.N / 255u) {
                                cpu_dequant_row(q, static_cast<uint32_t>(idx), wr.data());
                                double dot = 0.0;
                                for (uint32_t k = 0; k < q.K; ++k) dot += double(wr[k]) * double(xin[k]);
                                sr.push_back(float(dot));
                                sg.push_back(y[idx]);
                            }
                            cpu_dequant_row(q, static_cast<uint32_t>(ref_arg), wr.data());
                            double dot = 0.0;
                            for (uint32_t k = 0; k < q.K; ++k) dot += double(wr[k]) * double(xin[k]);
                            sr.push_back(float(dot));
                            sg.push_back(y[ref_arg]);
                            report(M == 1 ? "lm_head qmm_gemv_m1 vs cpu_f32 (257 sample)" : "lm_head qmm_gemv_m4 vs cpu_f32 (257 sample)",
                                   compute_parity(sg.data(), sr.data(), sg.size()));
                        }
                        auto round_bf16 = [](float f) -> float {
                            uint32_t u;
                            std::memcpy(&u, &f, 4);
                            uint32_t lsb = (u >> 16) & 1u;
                            u = (u + 0x7FFFu + lsb) & 0xFFFF0000u;
                            float out;
                            std::memcpy(&out, &u, 4);
                            return out;
                        };
                        std::vector<float> ym_bf16(q.N);
                        for (uint32_t m = 0; m < M; ++m) {
                            const float* ym = y + static_cast<size_t>(m) * q.N;
                            for (uint32_t i = 0; i < q.N; ++i) ym_bf16[i] = round_bf16(ym[i]);
                            ParityStats ps = compute_parity(ym_bf16.data(), ref.data(), q.N);
                            double r_at_max = std::fabs(double(ref[ps.max_idx]));
                            double bf16_ulp = (r_at_max > 0.0) ? std::ldexp(1.0, int(std::floor(std::log2(r_at_max))) - 7) : 0.0;
                            double lim = std::max(1e-2, 1.05 * bf16_ulp);
                            bool ok = ps.pass(lim, 0.99999);
                            char lab[96];
                            std::snprintf(lab, sizeof(lab), "lm_head %s row%u (bf16) vs step0_logits", kernel, m);
                            std::printf("  [%s] %-58s max_abs_err=%.3e (lim=%.2e) cos_sim=%.8f\n",
                                        ok ? "PASS" : "FAIL", lab, ps.max_abs_err, lim, ps.cos_sim);
                            if (!ok) ++g_fail;
                            size_t gpu_arg = std::max_element(ym, ym + q.N) - ym;
                            bool am = (gpu_arg == ref_arg);
                            std::printf("  [%s] argmax gpu=%zu ref=%zu\n", am ? "PASS" : "FAIL", gpu_arg, ref_arg);
                            if (!am) ++g_fail;
                        }
                        // benchmark: warmup, then 20 timed dispatches in one batch
                        double ms_w = 0.0, ms_t = 0.0;
                        run_matmul(env, kernel, xb, q, yb, p, 3, &ms_w);
                        if (!run_matmul(env, kernel, xb, q, yb, p, 20, &ms_t)) continue;
                        double ms = ms_t / 20.0;
                        double bytes = bytes_w + static_cast<double>(M) * (q.K + q.N) * 4.0;
                        std::printf("  BENCH lm_head M=%u: %.3f ms/iter (20 iters), %.1f GB/s effective (target M=1 <= 2.4 ms: %s)\n",
                                    M, ms, bytes / (ms * 1e-3) / 1e9, (M == 1) ? (ms <= 2.4 ? "met" : "NOT met") : "n/a");
                    }
                }
            }
        }

        // ---------------- 3. real-weight CPU reference ----------------
        std::printf("== real-weight CPU reference ==\n");
        check_tensor(env, model, "language_model.model.layers.0.linear_attn.in_proj_qkv", "(8,64) linear_attn.in_proj_qkv", 0, false, true);
        check_tensor(env, model, "language_model.model.layers.0.mlp.shared_expert.gate_proj", "(8,128) shared_expert.gate_proj", 0, false, true);
        check_tensor(env, model, "language_model.model.layers.3.self_attn.indexer.index_qk_proj", "(5,64) indexer.index_qk_proj", 0, false, true);
        check_tensor(env, model, "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down", "(6,64) hyper_connection.input_mix_weight_down", 0, false, true);
        check_tensor(env, model, "mtp.fc_embedding", "(4,64) mtp.fc_embedding", 0, false, true);
        check_tensor(env, model, "language_model.model.layers.0.mlp.switch_mlp.gate_proj", "(3,64) switch_mlp.gate_proj expert 0", 0, true, true);
        check_tensor(env, model, "language_model.model.layers.0.mlp.switch_mlp.gate_proj", "(3,64) switch_mlp.gate_proj expert 7", 7, true, true);
        check_tensor(env, model, "language_model.model.layers.39.mlp.switch_mlp.down_proj", "(3,64) layer39 switch_mlp.down_proj (shard6 rem)", 0, true, false);
        check_tensor(env, model, "language_model.model.layers.0.mlp.gate", "(0,BF16) mlp.gate", 0, false, false);

        if (g_fail) { std::printf("test_qmm: FAILED (%d)\n", g_fail); return 1; }
        std::printf("test_qmm: PASS\n");
        return 0;
    }
}
