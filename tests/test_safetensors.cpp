#include <mach/mach.h>

#include <chrono>
#include <cstdio>
#include <string>

#include "../src/model_config.h"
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

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

int main() {
    using namespace qwen4;
    auto t0 = std::chrono::steady_clock::now();
    SafetensorsModel m;
    std::string err;
    bool opened = m.open(kModelDir, &err);
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(opened, "open: %s", err.c_str());
    if (!opened) return 1;

    CHECK(m.tensor_count() == 2927, "tensor_count=%zu", m.tensor_count());
    CHECK(m.shard_count() == 7, "shard_count=%zu", m.shard_count());
    CHECK(m.total_mapped_bytes() == 29962662415ull, "total_mapped_bytes=%llu", (unsigned long long)m.total_mapped_bytes());

    size_t bad_bounds = 0, bad_size = 0, bad_ptr = 0;
    for (const TensorInfo& t : m.tensors()) {
        const ShardInfo& s = m.shards()[(size_t)t.shard_idx];
        if (t.data_offset + t.nbytes > s.size) ++bad_bounds;
        size_t eb = dtype_bytes(t.dtype);
        unsigned long long prod = 1;
        for (int64_t d : t.shape) prod *= (unsigned long long)d;
        if (eb == 0 || prod * eb != t.nbytes) { ++bad_size; if (bad_size < 4) std::printf("size mismatch: %s %s\n", t.name.c_str(), t.dtype.c_str()); }
        if (t.ptr != s.base + t.data_offset) ++bad_ptr;
    }
    CHECK(bad_bounds == 0, "bad_bounds=%zu", bad_bounds);
    CHECK(bad_size == 0, "bad_size=%zu", bad_size);
    CHECK(bad_ptr == 0, "bad_ptr=%zu", bad_ptr);

    // config + layer_types
    ModelConfig cfg;
    CHECK(cfg.parse(m.config(), &err), "cfg parse: %s", err.c_str());
    CHECK(cfg.validate(&err), "cfg validate: %s", err.c_str());
    CHECK(cfg.layer_is_full.size() == 40, "layer_types size");
    int full_count = 0;
    for (int l = 0; l < kNumHiddenLayers && l < (int)cfg.layer_is_full.size(); ++l) {
        CHECK(cfg.layer_is_full[(size_t)l] == is_full_attention_layer(l), "layer %d", l);
        full_count += is_full_attention_layer(l);
    }
    CHECK(full_count == 10, "full_count=%d", full_count);

    // quantization lookups
    auto check_q = [&](const std::string& mod, const char* what) {
        QuantInfo q = m.quant_for_module(mod);
        std::printf("quant %-6s %s: bits=%d group=%d mode=%s\n", what, mod.c_str(), q.bits, q.group_size, q.mode.c_str());
        CHECK(q.bits > 0 && q.group_size > 0 && q.mode == "affine", "%s", what);
        const TensorInfo* w = m.find(mod + ".weight");
        CHECK(w && w->dtype == "U32", "%s weight dtype", what);
        if (w) CHECK(w->quant.bits == q.bits && w->quant.group_size == q.group_size, "%s per-tensor quant", what);
    };
    check_q("language_model.model.layers.0.linear_attn.in_proj_qkv", "GDN");
    check_q("language_model.model.layers.0.mlp.switch_mlp.gate_proj", "MoE");
    check_q("language_model.lm_head", "LMHEAD");
    // QSA: find any quantized .weight in layer 3 attention
    {
        std::string qsa;
        for (const TensorInfo& t : m.tensors())
            if (t.name.rfind("language_model.model.layers.3.", 0) == 0 && ends_with(t.name, ".weight") &&
                t.name.find("attn") != std::string::npos && t.dtype == "U32") { qsa = t.name.substr(0, t.name.size() - 7); break; }
        CHECK(!qsa.empty(), "no QSA quantized weight in layer 3");
        if (!qsa.empty()) check_q(qsa, "QSA");
    }
    // PLE per-module override (4-bit / group 32)
    {
        QuantInfo q = m.quant_for_module("language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0");
        CHECK(q.bits == 4 && q.group_size == 32, "PLE override bits=%d group=%d", q.bits, q.group_size);
    }
    // an unquantized tensor
    {
        const TensorInfo* g = m.find("language_model.model.layers.0.mlp.gate.weight");
        CHECK(g && !g->quant.quantized(), "mlp.gate should be unquantized");
    }

    double rss = rss_bytes();
    std::printf("tensors=%zu shards=%zu total_mapped_bytes=%llu\n", m.tensor_count(), m.shard_count(),
                (unsigned long long)m.total_mapped_bytes());
    std::printf("load+index time: %.3f s (limit 2.0)\n", load_s);
    std::printf("RSS: %.1f MiB (limit 1024)\n", rss / (1024.0 * 1024.0));
    CHECK(load_s < 2.0, "load_s=%.3f", load_s);
    CHECK(rss > 0 && rss < 1024.0 * 1024.0 * 1024.0, "rss=%.0f", rss);

    std::printf(g_fail ? "test_safetensors: FAILED (%d)\n" : "test_safetensors: PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
