#import <Foundation/Foundation.h>

#include <mach/mach.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "metal_ctx.h"
#include "model_config.h"
#include "prefix_cache_radix.h"
#include "safetensors.h"
#include "server.h"
#include "think_guard.h"

static double rss_mib() {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &cnt) != KERN_SUCCESS) return -1.0;
    return (double)info.resident_size / (1024.0 * 1024.0);
}

static void print_usage() {
    std::printf(
        "usage:\n"
        "  qwen4_engine --model <dir> --probe\n"
        "  qwen4_engine --model <dir> --serve [--host 127.0.0.1] [--port 8000] [--max-seq 8192]\n"
        "               [--shaders <dir>] [--python <path>] [--helper <path>] [--model-id <id>]\n"
        "               [--mtp-override <path.safetensors>]   (same as env QWEN4_MTP_OVERRIDE)\n"
        "               [--attn-override <path.safetensors>]   (replacement attention projections, zero-copy; env QWEN4_ATTN_OVERRIDE)\n"
        "               [--lora <path.safetensors>] [--lora-scale <float>]   (unmerged FP16 LoRA; env QWEN4_LORA_PATH / QWEN4_LORA_SCALE)\n"
        "               [--kv-q8]   (trunk QSA K/V cache as Q8/g64 symmetric, saves ~9.92 KB/tok; env QWEN4_KV_Q8=1)\n"
        "               [--dflash <dir>]   (DFlash2 parallel block-8 drafter dir; env QWEN4_DFLASH_DIR)\n"
        "               [--modes <path.json>]   (MoDES decode dynamic top-k threshold policy; env QWEN4_MODES_PATH)\n"
        "               [--deer-lambda <float>] (DEER early-exit confidence threshold during <think>; env QWEN4_DEER_LAMBDA)\n"
        "               [--think-budget-reserve <N>] [--max-thinking-tokens <N>]   (in-flight </think> budget forcing, default 0 / OFF; env QWEN4_THINK_BUDGET_RESERVE / _MAX_THINKING_TOKENS)\n"
        "               [--think-loop-min-tokens <N>] [--think-loop-repeat-12gram <K>] [--think-loop-window <N>] [--think-loop-min-span <N>]   (windowed 12-gram loop guard, default 0 / OFF; env QWEN4_THINK_LOOP_*)\n"
        "               [--radix-gdn-codec <fp32|fp16|bf16>]   (RAM only; env QWEN4_RADIX_GDN_CODEC, default fp32)\n"
        "               [--prefix-cache-dir <dir>] [--prefix-cache-disk-mib <N>]   (env QWEN4_PREFIX_CACHE_DIR / _DISK_MIB, default 4096)\n");
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string model_dir;
        bool probe = false;
        bool serve = false;
        qwen4::ServerConfig scfg;
#ifdef QWEN4_SHADERS_DIR
        scfg.shaders_dir = QWEN4_SHADERS_DIR;
#endif
#ifdef QWEN4_SOURCE_DIR
        scfg.helper_script = std::string(QWEN4_SOURCE_DIR) + "/tools/qwen4_chat_helper.py";
#else
        scfg.helper_script = "tools/qwen4_chat_helper.py";
#endif
        const char* kOmlxPy = "/opt/homebrew/Cellar/omlx/0.8.6rc1/libexec/bin/python";
        scfg.python_bin = (::access(kOmlxPy, X_OK) == 0) ? kOmlxPy : "python3";
        if (const char* pd = std::getenv("QWEN4_PREFIX_CACHE_DIR")) scfg.prefix_cache_dir = pd;
        if (const char* pm = std::getenv("QWEN4_PREFIX_CACHE_DISK_MIB")) {
            const unsigned long v = std::strtoul(pm, nullptr, 10);
            if (v > 0) scfg.prefix_cache_disk_mib = static_cast<uint32_t>(v);
        }

        for (int i = 1; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--model") && i + 1 < argc) {
                model_dir = argv[++i];
                scfg.model_dir = model_dir;
            } else if (!std::strcmp(argv[i], "--probe")) {
                probe = true;
            } else if (!std::strcmp(argv[i], "--serve")) {
                serve = true;
            } else if (!std::strcmp(argv[i], "--host") && i + 1 < argc) {
                scfg.host = argv[++i];
            } else if (!std::strcmp(argv[i], "--port") && i + 1 < argc) {
                scfg.port = static_cast<uint16_t>(std::strtoul(argv[++i], nullptr, 10));
            } else if (!std::strcmp(argv[i], "--max-seq") && i + 1 < argc) {
                scfg.max_seq_len = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            } else if (!std::strcmp(argv[i], "--shaders") && i + 1 < argc) {
                scfg.shaders_dir = argv[++i];
            } else if (!std::strcmp(argv[i], "--python") && i + 1 < argc) {
                scfg.python_bin = argv[++i];
            } else if (!std::strcmp(argv[i], "--helper") && i + 1 < argc) {
                scfg.helper_script = argv[++i];
            } else if (!std::strcmp(argv[i], "--model-id") && i + 1 < argc) {
                scfg.model_id = argv[++i];
            } else if (!std::strcmp(argv[i], "--mtp-override") && i + 1 < argc) {
                ::setenv("QWEN4_MTP_OVERRIDE", argv[++i], 1);
            } else if (!std::strcmp(argv[i], "--attn-override") && i + 1 < argc) {
                ::setenv("QWEN4_ATTN_OVERRIDE", argv[++i], 1);
            } else if (!std::strcmp(argv[i], "--kv-q8")) {
                ::setenv("QWEN4_KV_Q8", "1", 1);
            } else if (!std::strcmp(argv[i], "--dflash") && i + 1 < argc) {
                ::setenv("QWEN4_DFLASH_DIR", argv[++i], 1);
            } else if (!std::strcmp(argv[i], "--modes") && i + 1 < argc) {
                ::setenv("QWEN4_MODES_PATH", argv[++i], 1);
            } else if (!std::strcmp(argv[i], "--deer-lambda") && i + 1 < argc) {
                ::setenv("QWEN4_DEER_LAMBDA", argv[++i], 1);
            } else if (!std::strcmp(argv[i], "--think-budget-reserve") && i + 1 < argc) {
                ::setenv("QWEN4_THINK_BUDGET_RESERVE", argv[++i], 1);
            } else if (!std::strcmp(argv[i], "--max-thinking-tokens") && i + 1 < argc) {
                ::setenv("QWEN4_MAX_THINKING_TOKENS", argv[++i], 1);
            } else if (!std::strcmp(argv[i], "--think-loop-min-tokens") && i + 1 < argc) {
                ::setenv("QWEN4_THINK_LOOP_MIN_TOKENS", argv[++i], 1);
            } else if (!std::strcmp(argv[i], "--think-loop-repeat-12gram") && i + 1 < argc) {
                ::setenv("QWEN4_THINK_LOOP_REPEAT_12GRAM", argv[++i], 1);
            } else if (!std::strcmp(argv[i], "--think-loop-window") && i + 1 < argc) {
                char* endp = nullptr;
                const char* raw = argv[++i];
                errno = 0;
                const unsigned long v = std::strtoul(raw, &endp, 10);
                if (!endp || endp == raw || *endp != '\0' || errno == ERANGE ||
                    raw[0] == '-' || v > qwen4::ThinkBudget::kMaxLoopWindow) {
                    std::fprintf(stderr, "invalid --think-loop-window: %s (expected 0..%u)\n",
                                 raw, qwen4::ThinkBudget::kMaxLoopWindow);
                    return 2;
                }
                ::setenv("QWEN4_THINK_LOOP_WINDOW", raw, 1);
            } else if (!std::strcmp(argv[i], "--think-loop-min-span") && i + 1 < argc) {
                char* endp = nullptr;
                const char* raw = argv[++i];
                errno = 0;
                const unsigned long v = std::strtoul(raw, &endp, 10);
                if (!endp || endp == raw || *endp != '\0' || errno == ERANGE ||
                    raw[0] == '-' || v > static_cast<unsigned long>(INT32_MAX)) {
                    std::fprintf(stderr, "invalid --think-loop-min-span: %s (expected nonnegative integer)\n", raw);
                    return 2;
                }
                ::setenv("QWEN4_THINK_LOOP_MIN_SPAN", raw, 1);
            } else if (!std::strcmp(argv[i], "--lora") && i + 1 < argc) {
                ::setenv("QWEN4_LORA_PATH", argv[++i], 1);
            } else if (!std::strcmp(argv[i], "--lora-scale") && i + 1 < argc) {
                char* endp = nullptr;
                const char* raw = argv[++i];
                errno = 0;
                const float v = std::strtof(raw, &endp);
                if (!endp || endp == raw || *endp != '\0' || errno == ERANGE || !std::isfinite(v)) {
                    std::fprintf(stderr, "invalid --lora-scale: %s (must be a finite float)\n", raw);
                    return 2;
                }
                ::setenv("QWEN4_LORA_SCALE", raw, 1);
            } else if (!std::strcmp(argv[i], "--radix-gdn-codec")) {
                if (++i == argc || !qwen4::parse_gdn_rec_codec(argv[i])) {
                    std::fprintf(stderr, "invalid --radix-gdn-codec: expected fp32, fp16 or bf16\n");
                    return 2;
                }
                ::setenv("QWEN4_RADIX_GDN_CODEC", argv[i], 1);
            } else if (!std::strcmp(argv[i], "--prefix-cache-dir") && i + 1 < argc) {
                scfg.prefix_cache_dir = argv[++i];
            } else if (!std::strcmp(argv[i], "--prefix-cache-disk-mib") && i + 1 < argc) {
                char* endp = nullptr;
                const char* raw = argv[++i];
                const unsigned long v = std::strtoul(raw, &endp, 10);
                if (!endp || *endp != '\0' || v == 0) {
                    std::fprintf(stderr, "invalid --prefix-cache-disk-mib: %s (must be positive integer)\n", raw);
                    return 2;
                }
                scfg.prefix_cache_disk_mib = static_cast<uint32_t>(v);
            } else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
                print_usage();
                return 0;
            } else {
                std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
                print_usage();
                return 2;
            }
        }

        if (serve) {
            if (model_dir.empty()) {
                print_usage();
                return 2;
            }
            return qwen4::run_server(scfg);
        }

        if (model_dir.empty() || !probe) {
            print_usage();
            return 2;
        }

        auto t0 = std::chrono::steady_clock::now();
        qwen4::SafetensorsModel model;
        std::string err;
        if (!model.open(model_dir, &err)) { std::fprintf(stderr, "open failed: %s\n", err.c_str()); return 1; }
        double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        qwen4::ModelConfig cfg;
        bool cfg_ok = cfg.parse(model.config(), &err) && cfg.validate(&err);

        std::printf("== Safetensors ==\n");
        std::printf("tensors: %zu\nshards: %zu\ntotal_mapped_bytes: %llu (%.3f GB / %.3f GiB)\n", model.tensor_count(),
                    model.shard_count(), (unsigned long long)model.total_mapped_bytes(),
                    (double)model.total_mapped_bytes() / 1e9,
                    (double)model.total_mapped_bytes() / (1024.0 * 1024.0 * 1024.0));
        for (size_t s = 0; s < model.shard_count(); ++s)
            std::printf("  shard %zu: %zu bytes, header_len %llu\n", s, model.shards()[s].size,
                        (unsigned long long)model.shards()[s].header_len);
        std::printf("quant default: bits=%d group_size=%d mode=%s\n", model.default_quant().bits,
                    model.default_quant().group_size, model.default_quant().mode.c_str());
        std::printf("config validate: %s%s\n", cfg_ok ? "OK" : "FAIL ", cfg_ok ? "" : err.c_str());
        std::printf("load+index: %.1f ms, RSS %.1f MiB\n", load_ms, rss_mib());

        std::printf("== Metal ==\n");
        qwen4::MetalCtx ctx;
        if (!ctx.init("", true, &err)) { std::fprintf(stderr, "metal init failed: %s\n", err.c_str()); return 1; }
        if (model.shard_count() > 0) {
            size_t s0 = model.shards()[0].size;
            std::printf("[metal] maxBufferLength=%zu shard0_size=%zu -> %s\n", ctx.max_buffer_length(), s0,
                        s0 <= ctx.max_buffer_length() ? "whole shard fits" : "needs windowed wrap");
            qwen4::MmapBuf w = ctx.wrap_shard_nocopy(model, 0);
            std::printf("[metal] wrap_shard_nocopy(0): %s (buffer_length=%zu)\n", w.ok ? "OK" : "not whole",
                        w.buffer_length);
            std::printf("RSS after wrap: %.1f MiB\n", rss_mib());
        }
        std::printf("metal4 native: %s\n", ctx.metal4_queue_ok() ? "available" : "unavailable");
        return cfg_ok ? 0 : 1;
    }
}
