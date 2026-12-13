// dump_moe_calib.mm - dump per-layer switch_mlp inputs + router selections for 2-bit expert calibration.
//
// usage: dump_moe_calib --prompts <prompts.jsonl> --out <moe_calib_pack.bin> [--model <dir>] [--max-seq 2048]
//                       [--max-tokens 3072] [--stride 1]
// prompts.jsonl: one object per line: {"id": "...", "prompt_ids": [int, ...]}
//
// Each prompt is prefilled (reset_cache, chunks of M=4) through the exact non-fused MoE path; for every recorded token
// position (index % stride == 0) and every layer l = 0..39 the post-HC-norm switch_mlp input x_in, the top-8 expert ids
// and the (normalized) router weights are stored. Prompts are clamped to max_seq - 4 tokens; if the total number of
// recordable tokens exceeds --max-tokens, each prompt gets a proportional share (>= 1) taken from its start.
//
// Q4MC v1 (little-endian, layer-major):
//   header (24 B): char magic[4]="Q4MC"; u32 version=1; u32 n_layers=40; u32 n_tokens; u32 hidden=2048; u32 top_k=8
//   for l in 0..39: u16 x_in[n_tokens*2048] (fp16); u8 topk_ids[n_tokens*8]; u16 topk_w[n_tokens*8] (fp16)
#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "engine.h"
#include "json_mini.h"
#include "../tests/test_paths.h"

namespace {

constexpr uint32_t kLayers = 40, kHid = 2048, kTopK = 8;

void usage() {
    std::printf(
        "usage: dump_moe_calib --prompts <prompts.jsonl> --out <moe_calib_pack.bin> [--model <dir>]\n"
        "                      [--max-seq 2048] [--max-tokens 3072] [--stride 1]\n"
        "prompts.jsonl lines: {\"id\": \"...\", \"prompt_ids\": [int, ...]}\n"
        "Q4MC v1 (LE, layer-major): header {char[4] \"Q4MC\", u32 version=1, u32 n_layers=40, u32 n_tokens,\n"
        "  u32 hidden=2048, u32 top_k=8}; per layer: u16 x_in[n_tokens*2048] fp16, u8 topk_ids[n_tokens*8],\n"
        "  u16 topk_w[n_tokens*8] fp16.\n");
}

uint16_t to_fp16(float f) {
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

struct Prompt {
    std::string id;
    std::vector<int32_t> ids;
};

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string prompts_path, out_path;
        std::string model_dir = qwen4::test_model_dir();
        uint32_t max_seq = 2048, stride = 1;
        uint64_t max_tokens = 3072;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const bool more = i + 1 < argc;
            if (a == "--help" || a == "-h") {
                usage();
                return 0;
            } else if (a == "--prompts" && more) {
                prompts_path = argv[++i];
            } else if (a == "--out" && more) {
                out_path = argv[++i];
            } else if (a == "--model" && more) {
                model_dir = argv[++i];
            } else if (a == "--max-seq" && more) {
                max_seq = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            } else if (a == "--max-tokens" && more) {
                max_tokens = std::strtoull(argv[++i], nullptr, 10);
            } else if (a == "--stride" && more) {
                stride = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            } else {
                std::fprintf(stderr, "unknown/incomplete argument: %s\n", a.c_str());
                usage();
                return 2;
            }
        }
        if (prompts_path.empty() || out_path.empty()) {
            usage();
            return 2;
        }
        if (max_seq < 8 || max_seq % 4 != 0 || stride == 0 || max_tokens == 0) {
            std::fprintf(stderr, "--max-seq must be a multiple of 4 (>= 8); --stride and --max-tokens must be > 0\n");
            return 2;
        }

        std::vector<Prompt> prompts;
        {
            std::ifstream in(prompts_path);
            if (!in) {
                std::fprintf(stderr, "cannot open %s\n", prompts_path.c_str());
                return 1;
            }
            std::string line;
            size_t ln = 0;
            while (std::getline(in, line)) {
                ++ln;
                if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
                try {
                    const jm::Value v = jm::parse(line);
                    Prompt p;
                    if (const jm::Value* id = v.find("id"))
                        p.id = id->is_string() ? id->as_str() : std::to_string(id->as_int());
                    else
                        p.id = std::to_string(prompts.size());
                    if (const jm::Value* a = v.find("prompt_ids"))
                        for (const jm::Value& t : a->arr) p.ids.push_back(static_cast<int32_t>(t.as_int()));
                    if (p.ids.empty()) {
                        std::fprintf(stderr, "[warn] %s:%zu empty prompt_ids, skipped\n", prompts_path.c_str(), ln);
                        continue;
                    }
                    if (p.ids.size() > max_seq - 4) p.ids.resize(max_seq - 4);
                    prompts.push_back(std::move(p));
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "%s:%zu: %s\n", prompts_path.c_str(), ln, ex.what());
                    return 1;
                }
            }
        }
        if (prompts.empty()) {
            std::fprintf(stderr, "no prompts in %s\n", prompts_path.c_str());
            return 1;
        }

        // ---- per-prompt quotas (recorded tokens) ----
        std::vector<uint64_t> rec(prompts.size()), quota(prompts.size());
        uint64_t total_rec = 0;
        for (size_t i = 0; i < prompts.size(); ++i) {
            rec[i] = (prompts[i].ids.size() + stride - 1) / stride;
            total_rec += rec[i];
        }
        uint64_t assigned = 0;
        for (size_t i = 0; i < prompts.size(); ++i) {
            quota[i] = total_rec <= max_tokens ? rec[i]
                                               : std::min<uint64_t>(rec[i], std::max<uint64_t>(1, max_tokens * rec[i] / total_rec));
            assigned += quota[i];
        }
        for (size_t i = prompts.size(); i-- > 0 && assigned > max_tokens;) {  // trim overshoot (the >= 1 floors)
            while (quota[i] > 0 && assigned > max_tokens) {
                --quota[i];
                --assigned;
            }
        }
        for (size_t i = 0; i < prompts.size() && assigned < max_tokens; ++i) {  // distribute rounding slack
            const uint64_t add = std::min<uint64_t>(rec[i] - quota[i], max_tokens - assigned);
            quota[i] += add;
            assigned += add;
        }

        std::string err;
        qwen4::Qwen4Engine eng;
        if (!eng.init(model_dir, std::string(QWEN4_SHADERS_DIR), max_seq, &err)) {
            std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
            return 1;
        }

        std::vector<std::vector<uint16_t>> X(kLayers), W(kLayers);
        std::vector<std::vector<uint8_t>> I(kLayers);
        bool bad = false;
        uint64_t n_tokens = 0, bad_vals = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t pi = 0; pi < prompts.size(); ++pi) {
            if (quota[pi] == 0) continue;
            const Prompt& p = prompts[pi];
            const size_t n_run = std::min<size_t>(p.ids.size(), (quota[pi] - 1) * stride + 1);
            uint32_t rec_count = 0;
            qwen4::Qwen4Engine::MoeCalibCallback cb;
            size_t chunk_base = 0;  // token index of the current chunk's first row
            cb.fn = [&](uint32_t l, uint32_t M, const float* x, const int32_t* ids, const float* w) {
                for (uint32_t m = 0; m < M; ++m) {
                    const size_t t = chunk_base + m;
                    if (t % stride != 0) continue;
                    const float* xr = x + static_cast<size_t>(m) * kHid;
                    for (uint32_t k = 0; k < kHid; ++k) {
                        if (!std::isfinite(xr[k])) ++bad_vals;
                        X[l].push_back(to_fp16(xr[k]));
                    }
                    for (uint32_t k = 0; k < kTopK; ++k) {
                        const int32_t id = ids[m * kTopK + k];
                        const float wk = w[m * kTopK + k];
                        if (id < 0 || id >= 256 || !std::isfinite(wk)) {
                            ++bad_vals;
                            bad = true;
                        }
                        I[l].push_back(static_cast<uint8_t>(id & 0xff));
                        W[l].push_back(to_fp16(wk));
                    }
                }
                if (l + 1 == kLayers) {
                    for (uint32_t m = 0; m < M; ++m)
                        if ((chunk_base + m) % stride == 0) ++rec_count;
                    chunk_base += M;
                }
            };
            if (!eng.run_prefill_with_moe_calib(p.ids.data(), n_run, cb, &err)) {
                std::fprintf(stderr, "prompt %s: run_prefill_with_moe_calib failed: %s\n", p.id.c_str(), err.c_str());
                return 1;
            }
            n_tokens += rec_count;
            std::printf("[%zu/%zu] id=%s run=%zu recorded=%u total=%llu\n", pi + 1, prompts.size(), p.id.c_str(), n_run,
                        rec_count, static_cast<unsigned long long>(n_tokens));
            std::fflush(stdout);
        }
        if (bad) {
            std::fprintf(stderr, "invalid router ids (outside 0..255) or non-finite weights encountered\n");
            return 1;
        }
        if (n_tokens == 0) {
            std::fprintf(stderr, "no tokens recorded\n");
            return 1;
        }

        FILE* fo = std::fopen(out_path.c_str(), "wb");
        if (!fo) {
            std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
            return 1;
        }
        const char magic[4] = {'Q', '4', 'M', 'C'};
        const uint32_t hdr[5] = {1u, kLayers, static_cast<uint32_t>(n_tokens), kHid, kTopK};
        bool io_ok = std::fwrite(magic, 1, 4, fo) == 4 && std::fwrite(hdr, 4, 5, fo) == 5;
        for (uint32_t l = 0; l < kLayers && io_ok; ++l) {
            io_ok = std::fwrite(X[l].data(), 2, X[l].size(), fo) == X[l].size() &&
                    std::fwrite(I[l].data(), 1, I[l].size(), fo) == I[l].size() &&
                    std::fwrite(W[l].data(), 2, W[l].size(), fo) == W[l].size();
        }
        const long fsize = io_ok ? std::ftell(fo) : -1;
        io_ok = (std::fclose(fo) == 0) && io_ok;
        if (!io_ok) {
            std::fprintf(stderr, "I/O error writing %s\n", out_path.c_str());
            return 1;
        }

        std::vector<uint32_t> uniq(kLayers);
        for (uint32_t l = 0; l < kLayers; ++l) {
            bool seen[256] = {};
            uint32_t c = 0;
            for (uint8_t id : I[l])
                if (!seen[id]) {
                    seen[id] = true;
                    ++c;
                }
            uniq[l] = c;
        }
        std::vector<uint32_t> su = uniq;
        std::sort(su.begin(), su.end());
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("wrote %s (Q4MC v1)\n", out_path.c_str());
        std::printf("n_tokens=%llu file=%.2f MiB wall=%.1f s non_finite_x=%llu\n",
                    static_cast<unsigned long long>(n_tokens), fsize / (1024.0 * 1024.0), sec,
                    static_cast<unsigned long long>(bad_vals));
        std::printf("unique active experts per layer: min=%u median=%u max=%u (of 256)\n", su.front(),
                    su[su.size() / 2], su.back());
        return bad_vals == 0 ? 0 : 1;
    }
}
