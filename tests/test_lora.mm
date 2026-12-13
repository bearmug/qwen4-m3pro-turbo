// test_lora.mm - standalone parity tests for shaders/lora.metal (unmerged FP16 LoRA) + prefix-cache fingerprint.
// No model weights needed: only MetalCtx + lora.metal + DiskPrefixCache::compute_model_fingerprint.
#import <Foundation/Foundation.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "../src/metal_ctx.h"
#include "../src/prefix_cache_disk.h"

using namespace qwen4;

namespace {

struct LoraParams {
    uint32_t M, K, N, r;
    float scale;
    uint32_t p0, p1, p2;
};
static_assert(sizeof(LoraParams) == 32, "LoraParams layout");

int g_fail = 0;

void check(bool ok, const std::string& label, const std::string& detail = "") {
    std::printf("  [%s] %s %s\n", ok ? "PASS" : "FAIL", label.c_str(), detail.c_str());
    if (!ok) ++g_fail;
}

uint16_t to_half(float f) {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
float from_half(uint16_t u) {
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

struct Run {
    MetalCtx* ctx;
    Metal4Batch* batch;
    id<MTLComputePipelineState> a_m6, b_m6, a_pf, b_pf;
};

// Runs stage A + barrier + stage B on the GPU; returns y.
bool run_lora(Run& R, uint32_t M, uint32_t K, uint32_t N, uint32_t r, float scale, const std::vector<float>& x,
              const std::vector<uint16_t>& A, const std::vector<uint16_t>& B, const std::vector<float>& y0,
              std::vector<float>* y_out, bool force_prefill = false) {
    GpuBuffer xb = R.ctx->alloc_buffer(x.size() * 4);
    GpuBuffer ab = R.ctx->alloc_buffer(A.size() * 2);
    GpuBuffer bb = R.ctx->alloc_buffer(B.size() * 2);
    GpuBuffer zb = R.ctx->alloc_buffer(static_cast<size_t>(M) * r * 4);
    GpuBuffer yb = R.ctx->alloc_buffer(y0.size() * 4);
    if (!xb.ok() || !ab.ok() || !bb.ok() || !zb.ok() || !yb.ok()) return false;
    std::memcpy(xb.data(), x.data(), x.size() * 4);
    std::memcpy(ab.data(), A.data(), A.size() * 2);
    std::memcpy(bb.data(), B.data(), B.size() * 2);
    std::memset(zb.data(), 0xFF, zb.size);
    std::memcpy(yb.data(), y0.data(), y0.size() * 4);
    R.ctx->commit_residency();
    const LoraParams lp{M, K, N, r, scale, 0, 0, 0};
    const bool small = (M <= 6u) && !force_prefill;
    std::string err;
    if (!R.batch->begin(&err)) return false;
    uint64_t a_addrs[3] = {xb.gpu_address(), ab.gpu_address(), zb.gpu_address()};
    uint64_t b_addrs[3] = {zb.gpu_address(), bb.gpu_address(), yb.gpu_address()};
    bool ok = true;
    if (small) {
        ok = ok && R.batch->dispatch_with_uniform(R.a_m6, a_addrs, 3, &lp, sizeof(lp),
                                                  MTLSizeMake((r + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
        R.batch->barrier();
        ok = ok && R.batch->dispatch_with_uniform(R.b_m6, b_addrs, 3, &lp, sizeof(lp),
                                                  MTLSizeMake((N + 127u) / 128u, 1, 1), MTLSizeMake(128, 1, 1));
    } else {
        ok = ok && R.batch->dispatch_with_uniform(R.a_pf, a_addrs, 3, &lp, sizeof(lp),
                                                  MTLSizeMake((r + 3u) / 4u, (M + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
        R.batch->barrier();
        ok = ok && R.batch->dispatch_with_uniform(R.b_pf, b_addrs, 3, &lp, sizeof(lp),
                                                  MTLSizeMake((N + 63u) / 64u, (M + 15u) / 16u, 1), MTLSizeMake(64, 1, 1));
    }
    if (!R.batch->end_and_wait(nullptr, &err)) {
        std::printf("  GPU error: %s\n", err.c_str());
        return false;
    }
    if (!ok) return false;
    y_out->assign(static_cast<const float*>(yb.data()), static_cast<const float*>(yb.data()) + y0.size());
    return true;
}

void case_parity(Run& R, std::mt19937& rng, uint32_t M, uint32_t K, uint32_t N, uint32_t r, bool force_prefill) {
    std::uniform_real_distribution<float> dx(-1.f, 1.f), dw(-0.05f, 0.05f), dy(-2.f, 2.f);
    std::vector<float> x(static_cast<size_t>(M) * K), y0(static_cast<size_t>(M) * N);
    std::vector<uint16_t> A(static_cast<size_t>(r) * K), B(static_cast<size_t>(N) * r);
    for (auto& v : x) v = dx(rng);
    for (auto& v : y0) v = dy(rng);
    for (auto& v : A) v = to_half(dw(rng));
    for (auto& v : B) v = to_half(dw(rng));
    const float scale = 0.75f;
    std::vector<float> y;
    char label[160];
    const bool small = (M <= 6u) && !force_prefill;
    std::snprintf(label, sizeof(label), "%s M=%u K=%u N=%u r=%u", small ? "m6     " : "prefill", M, K, N, r);
    if (!run_lora(R, M, K, N, r, scale, x, A, B, y0, &y, force_prefill)) {
        check(false, label, "(dispatch failed)");
        return;
    }
    // FP64 reference of the exact FP32-accumulation formula.
    std::vector<double> z(static_cast<size_t>(M) * r);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t k = 0; k < r; ++k) {
            double s = 0.0;
            for (uint32_t i = 0; i < K; ++i)
                s += static_cast<double>(x[static_cast<size_t>(m) * K + i]) *
                     static_cast<double>(from_half(A[static_cast<size_t>(k) * K + i]));
            z[static_cast<size_t>(m) * r + k] = s;
        }
    double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t n = 0; n < N; ++n) {
            double s = 0.0;
            for (uint32_t k = 0; k < r; ++k)
                s += z[static_cast<size_t>(m) * r + k] * static_cast<double>(from_half(B[static_cast<size_t>(n) * r + k]));
            const double ref_delta = static_cast<double>(scale) * s;
            const size_t idx = static_cast<size_t>(m) * N + n;
            const double ref = static_cast<double>(y0[idx]) + ref_delta;
            max_err = std::max(max_err, std::fabs(ref - static_cast<double>(y[idx])));
            const double gd = static_cast<double>(y[idx]) - static_cast<double>(y0[idx]);
            dot += gd * ref_delta;
            na += gd * gd;
            nb += ref_delta * ref_delta;
        }
    const double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-300);
    char det[96];
    std::snprintf(det, sizeof(det), "max_abs_err=%.3e cos=%.9f", max_err, cos);
    check(max_err < 5e-4 && cos > 0.999999, label, det);
}

void case_zero_b(Run& R, std::mt19937& rng, uint32_t M, bool force_prefill) {
    const uint32_t K = 2048, N = 2048, r = 16;
    std::uniform_real_distribution<float> dx(-1.f, 1.f), dw(-0.05f, 0.05f), dy(-2.f, 2.f);
    std::vector<float> x(static_cast<size_t>(M) * K), y0(static_cast<size_t>(M) * N);
    std::vector<uint16_t> A(static_cast<size_t>(r) * K), B(static_cast<size_t>(N) * r, 0);
    for (auto& v : x) v = dx(rng);
    for (auto& v : y0) v = dy(rng);
    for (auto& v : A) v = to_half(dw(rng));
    std::vector<float> y;
    char label[96];
    std::snprintf(label, sizeof(label), "zero-B identity M=%u (%s)", M, (M <= 6u && !force_prefill) ? "m6" : "prefill");
    if (!run_lora(R, M, K, N, r, 1.25f, x, A, B, y0, &y, force_prefill)) {
        check(false, label, "(dispatch failed)");
        return;
    }
    double max_err = 0.0;
    for (size_t i = 0; i < y.size(); ++i) max_err = std::max(max_err, std::fabs(double(y[i]) - double(y0[i])));
    char det[64];
    std::snprintf(det, sizeof(det), "max_abs_err=%.1f", max_err);
    check(max_err == 0.0, label, det);
}

void write_file(const std::filesystem::path& p, const std::string& content) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << content;
}

void test_fingerprint() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("test_lora_fp_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    write_file(dir / "config.json", "{}");
    const std::string la = (dir / "a.safetensors").string(), lb = (dir / "b.safetensors").string();
    const std::string lc = (dir / "c.safetensors").string();
    std::string big(200000, 'a');
    write_file(la, big);
    write_file(lb, std::string(200000, 'b'));
    big[100000] = 'x';
    write_file(lc, big);
    const std::string md = dir.string();
    const uint64_t base = DiskPrefixCache::compute_model_fingerprint(md, "");
    const uint64_t base_explicit = DiskPrefixCache::compute_model_fingerprint(md, "", "", 1.0f);
    const uint64_t fa1 = DiskPrefixCache::compute_model_fingerprint(md, "", la, 1.0f);
    const uint64_t fa1b = DiskPrefixCache::compute_model_fingerprint(md, "", la, 1.0f);
    const uint64_t fa2 = DiskPrefixCache::compute_model_fingerprint(md, "", la, 2.0f);
    const uint64_t fb1 = DiskPrefixCache::compute_model_fingerprint(md, "", lb, 1.0f);
    const uint64_t fc1 = DiskPrefixCache::compute_model_fingerprint(md, "", lc, 1.0f);
    std::printf("== fingerprint ==\n");
    check(base == base_explicit, "default args keep legacy fingerprint");
    check(fa1 == fa1b, "fingerprint deterministic");
    check(fa1 != base, "lora_path changes fingerprint vs none");
    check(fa2 != fa1, "lora_scale changes fingerprint");
    check(fb1 != fa1, "different lora file changes fingerprint");
    check(fc1 != fa1, "middle-changed same-size lora changes fingerprint");
    fs::remove_all(dir);
}

}  // namespace

int main() {
    @autoreleasepool {
        std::string err;
        MetalCtx ctx;
        if (!ctx.init(QWEN4_SHADERS_DIR, false, &err)) {
            std::printf("metal init: %s\n", err.c_str());
            return 1;
        }
        if (!ctx.metal4_queue_ok()) {
            std::printf("Metal 4 queue unavailable: %s\n", ctx.metal4_status().c_str());
            return 1;
        }
        Metal4Batch batch;
        if (!batch.init(&ctx, 256 * 1024, &err)) {
            std::printf("batch init: %s\n", err.c_str());
            return 1;
        }
        Run R{&ctx, &batch, nil, nil, nil, nil};
        R.a_m6 = ctx.pipeline("lora.metal", "lora_a_m6", &err);
        R.b_m6 = ctx.pipeline("lora.metal", "lora_b_add_m6", &err);
        R.a_pf = ctx.pipeline("lora.metal", "lora_a_prefill", &err);
        R.b_pf = ctx.pipeline("lora.metal", "lora_b_add_prefill", &err);
        if (!R.a_m6 || !R.b_m6 || !R.a_pf || !R.b_pf) {
            std::printf("pipeline: %s\n", err.c_str());
            return 1;
        }
        std::mt19937 rng(12345);
        const uint32_t Ks[] = {2048, 4096}, Ns[] = {512, 2048, 8192}, rs[] = {16, 32};
        std::printf("== lora_a_m6 + lora_b_add_m6 ==\n");
        for (uint32_t M : {1u, 4u, 6u})
            for (uint32_t r : rs)
                for (uint32_t K : Ks)
                    for (uint32_t N : Ns) case_parity(R, rng, M, K, N, r, false);
        std::printf("== lora_a_prefill + lora_b_add_prefill ==\n");
        for (uint32_t M : {17u, 64u, 512u})
            for (uint32_t r : rs)
                for (uint32_t K : Ks)
                    for (uint32_t N : Ns) case_parity(R, rng, M, K, N, r, false);
        std::printf("== extra shapes (odd r, prefill kernels at small/full M) ==\n");
        case_parity(R, rng, 4, 2048, 8192, 1, false);
        case_parity(R, rng, 6, 4096, 2048, 64, false);
        case_parity(R, rng, 7, 2048, 2048, 16, false);
        case_parity(R, rng, 15, 4096, 512, 16, false);
        case_parity(R, rng, 33, 2048, 4096, 7, false);
        case_parity(R, rng, 4, 2048, 512, 16, true);
        case_parity(R, rng, 2048, 2048, 512, 16, false);
        std::printf("== zero-B identity ==\n");
        for (uint32_t M : {1u, 4u, 6u}) case_zero_b(R, rng, M, false);
        for (uint32_t M : {17u, 512u}) case_zero_b(R, rng, M, false);
        test_fingerprint();
        if (g_fail) {
            std::printf("test_lora: FAILED (%d)\n", g_fail);
            return 1;
        }
        std::printf("test_lora: PASS\n");
        return 0;
    }
}
