#import <Foundation/Foundation.h>

#include <mach/mach.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/metal_ctx.h"
#include "../src/safetensors.h"
#include "test_paths.h"

static const char* kModelDir = qwen4::test_model_dir();
static int g_fail = 0;
#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            ++g_fail;                                       \
            std::printf("FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
        }                                                   \
    } while (0)

static double rss_bytes() {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &cnt) != KERN_SUCCESS) return -1.0;
    return (double)info.resident_size;
}

static float run_add_case(qwen4::MetalCtx& ctx, bool m4, const char* label) {
    const uint32_t N = 4096;
    std::vector<float> a(N), b(N), out(N, -1.f);
    for (uint32_t i = 0; i < N; ++i) { a[i] = (float)i * 0.5f - 100.f; b[i] = (float)(i % 17) * 1.25f + 3.f; }
    std::string err;
    if (!ctx.run_probe_add(m4, a.data(), b.data(), out.data(), N, &err)) {
        std::printf("%s probe_add: dispatch failed: %s\n", label, err.c_str());
        return -1.f;
    }
    float mx = 0.f;
    for (uint32_t i = 0; i < N; ++i) mx = std::fmax(mx, std::fabs(out[i] - (a[i] + b[i])));
    std::printf("%s probe_add N=%u max_abs_err=%.1f\n", label, N, mx);
    return mx;
}

int main() {
    @autoreleasepool {
        using namespace qwen4;
        std::string err;
        MetalCtx ctx;
        CHECK(ctx.init("", true, &err), "metal init: %s", err.c_str());
        if (g_fail) return 1;

        // ---- Metal 3 probe_add ----
        float e3 = run_add_case(ctx, false, "[metal3]");
        CHECK(e3 == 0.0f, "metal3 max_abs_err=%f", e3);

        // ---- Metal 4 probe_add (reported, not required to be supported) ----
        std::printf("[metal4] family=%s queue=%s mtl4compiler=%s\n", ctx.metal4_family_supported() ? "yes" : "no",
                    ctx.metal4_queue_ok() ? "yes" : "no", ctx.metal4_compiler_ok() ? "yes" : "no");
        if (ctx.metal4_queue_ok()) {
            float e4 = run_add_case(ctx, true, "[metal4]");
            if (e4 == 0.0f) std::printf("METAL4 PROBE: native Metal 4 compute dispatch SUCCEEDED (max_abs_err=0.0)\n");
            else std::printf("METAL4 PROBE: objects created but dispatch FAILED/incorrect (err=%f)\n", e4);
            CHECK(e4 == 0.0f, "metal4 max_abs_err=%f", e4);
        } else {
            std::printf("METAL4 PROBE: native Metal 4 UNAVAILABLE: %s (Metal 3 fallback used)\n", ctx.metal4_status().c_str());
        }

        // ---- zero-copy mmap -> MTLBuffer ----
        SafetensorsModel model;
        CHECK(model.open(kModelDir, &err), "open: %s", err.c_str());
        if (g_fail) return 1;
        size_t shard0 = model.shards()[0].size;
        std::printf("maxBufferLength=%zu shard0_size=%zu (%s)\n", ctx.max_buffer_length(), shard0,
                    shard0 <= ctx.max_buffer_length() ? "whole shard fits" : "exceeds -> windowed wrap");

        const TensorInfo* t = model.find("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight");
        if (!t || t->shard_idx != 0 || t->dtype != "U32" || (reinterpret_cast<uintptr_t>(t->ptr) % 4) != 0 || t->nbytes < 256) {
            t = nullptr;
            for (const TensorInfo& c : model.tensors())
                if (c.shard_idx == 0 && c.dtype == "U32" && c.nbytes >= 256 && (reinterpret_cast<uintptr_t>(c.ptr) % 4) == 0) { t = &c; break; }
        }
        CHECK(t != nullptr, "no shard-0 U32 tensor");
        if (!t) return 1;
        std::printf("zero-copy tensor: %s (%llu bytes)\n", t->name.c_str(), (unsigned long long)t->nbytes);

        const uint32_t kCount = 64;
        const uint32_t* cpu = reinterpret_cast<const uint32_t*>(t->ptr);

        // (a) whole shard (or windowed fallback inside wrap_tensor_nocopy)
        MmapBuf tb = ctx.wrap_tensor_nocopy(model, *t);
        CHECK(tb.ok, "wrap_tensor_nocopy failed");
        std::printf("wrap_tensor_nocopy: ok=%d whole_shard=%d buffer_length=%zu byte_offset=%zu\n", tb.ok, tb.whole_shard,
                    tb.buffer_length, tb.byte_offset);
        // (b) explicit page-aligned window around the tensor head
        MmapBuf wb = ctx.wrap_mmap_range_nocopy(t->ptr, kCount * 4);
        CHECK(wb.ok, "window wrap failed");
        std::printf("wrap_mmap_range_nocopy window: ok=%d buffer_length=%zu byte_offset=%zu\n", wb.ok, wb.buffer_length,
                    wb.byte_offset);

        for (int pass = 0; pass < 2; ++pass) {
            const MmapBuf& mb = pass == 0 ? tb : wb;
            const char* label = pass == 0 ? "shard/tensor wrap" : "window wrap";
            if (!mb.ok) continue;
            for (int m4 = 0; m4 < 2; ++m4) {
                if (m4 && !ctx.metal4_queue_ok()) continue;
                uint32_t gpu[kCount];
                std::memset(gpu, 0, sizeof(gpu));
                // for the whole-shard buffer, byte_offset already points at the tensor start
                bool ok = ctx.run_probe_read_u32(m4 != 0, mb, mb.byte_offset, gpu, kCount, &err);
                CHECK(ok, "probe_read_u32 failed: %s", err.c_str());
                if (!ok) continue;
                int mismatches = 0;
                for (uint32_t i = 0; i < kCount; ++i) mismatches += (gpu[i] != cpu[i]);
                std::printf("%s via %s: probe_read_u32 first %u words mismatches=%d (w0=0x%08x)\n", label,
                            m4 ? "Metal4" : "Metal3", kCount, mismatches, gpu[0]);
                CHECK(mismatches == 0, "mismatches=%d", mismatches);
            }
        }

        double rss = rss_bytes();
        std::printf("RSS: %.1f MiB (limit 1024)\n", rss / (1024.0 * 1024.0));
        CHECK(rss > 0 && rss < 1024.0 * 1024.0 * 1024.0, "rss=%.0f", rss);

        std::printf(g_fail ? "test_metal_runtime: FAILED (%d)\n" : "test_metal_runtime: PASS\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
