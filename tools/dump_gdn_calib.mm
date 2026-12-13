// Capture naked oQ3e GDN activations into a layer-major safetensors file, streaming to disk.
#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

#include "engine.h"
#include "json_mini.h"
#include "../tests/test_paths.h"

namespace {
using qwen4::Qwen4Engine;
constexpr uint32_t kLayers = 40, kX = 2048, kY = 4096, kD = 128;
constexpr uint32_t kSamples = 32, kRows = 128 * kSamples;
constexpr bool gdn(uint32_t l) { return l % 4 != 3; }

void usage() {
    std::puts("usage: dump_gdn_calib --prompts <jsonl> --out <activations.safetensors> [--model <naked-oQ3e-dir>]\n"
              "                     [--max-seq 4096] [--continuation-tokens 32]\n"
              "Input from make_gdn_calib_prompts.py; output: 3072 train followed by 1024 validation rows per layer.");
}

struct Prompt {
    std::string id;
    std::vector<int32_t> ids;
    uint32_t row;
};

std::vector<Prompt> read_prompts(const std::string& path, uint32_t max_seq, uint32_t continuation) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<Prompt> prompts;
    std::set<std::string> ids;
    std::map<std::string, std::array<uint32_t, 2>> counts{
        {"code", {}}, {"reasoning", {}}, {"tool-calling", {}}, {"long-context", {}}};
    uint32_t train = 0, val = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        const auto v = jm::parse(line);
        const auto field = [&](const char* name) -> const jm::Value& {
            const auto* f = v.find(name);
            if (!f) throw std::runtime_error(std::string("missing JSON field ") + name);
            return *f;
        };
        const std::string id = field("id").as_str();
        const std::string split = field("split").as_str();
        if (id.empty() || !ids.insert(id).second || (split != "train" && split != "val"))
            throw std::runtime_error("invalid/duplicate id or invalid split: " + id);
        const bool validation = split == "val";
        auto& n = counts.at(field("category").as_str())[validation];
        if (++n > (validation ? 8u : 24u)) throw std::runtime_error("too many prompts in a category/split");
        Prompt p{id, {}, (validation ? 96 + val++ : train++) * kSamples};
        const auto& tokens = field("prompt_ids");
        if (!tokens.is_array()) throw std::runtime_error("expected prompt_ids array: " + id);
        for (const auto& tok : tokens.arr) {
            if (!tok.is_int()) throw std::runtime_error("non-integer token in " + id);
            const auto t = tok.as_int();
            if (t < 0 || t >= 248320) throw std::runtime_error("invalid token in " + id);
            p.ids.push_back(static_cast<int32_t>(t));
        }
        if (p.ids.size() < kSamples || p.ids.size() > max_seq - continuation)
            throw std::runtime_error("prompt length outside capture bounds: " + id);
        prompts.push_back(std::move(p));
    }
    if (train != 96 || val != 32 || in.bad()) throw std::runtime_error("expected 96 train and 32 val prompts");
    return prompts;
}

struct CaptureFile {
    std::string temp;
    FILE* file = nullptr;
    uint64_t data = 0;
    std::array<uint64_t, kLayers> x{}, y{}, norm{};

    ~CaptureFile() {
        if (file) std::fclose(file);
        if (!temp.empty()) ::unlink(temp.c_str());
    }

    void open(const std::string& path, uint32_t continuation) {
        std::string name = path + ".tmp.XXXXXX";
        const int fd = ::mkstemp(name.data());
        if (fd < 0) throw std::runtime_error("cannot create temp file for " + path);
        temp = name;
        file = ::fdopen(fd, "wb");
        if (!file) { ::close(fd); throw std::runtime_error("fdopen failed"); }
        std::ostringstream h;
        h << "{\"__metadata__\":{\"schema\":\"gdn_calib_v1\",\"train_rows\":\"3072\",\"val_rows\":\"1024\","
          << "\"samples_per_prompt\":\"32\",\"max_continuation_tokens\":\"" << continuation << "\"}";
        uint64_t off = 0;
        auto tensor = [&](uint32_t l, const char* key, const char* dtype, const std::string& shape, uint64_t n) {
            const auto start = off;
            off += n * sizeof(uint16_t);
            h << ",\"layers." << l << '.' << key << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[" << shape
              << "],\"data_offsets\":[" << start << ',' << off << "]}";
            return start;
        };
        for (uint32_t l = 0; l < kLayers; ++l) {
            if (!gdn(l)) continue;
            x[l] = tensor(l, "x", "F16", "4096,2048", uint64_t(kRows) * kX);
            y[l] = tensor(l, "y", "F16", "4096,32,128", uint64_t(kRows) * kY);
            norm[l] = tensor(l, "norm_w", "BF16", "128", kD);
        }
        h << '}';
        auto header = h.str();
        header.append((8 - header.size() % 8) % 8, ' ');
        const uint64_t n = header.size();  // Metal host and safetensors are both little-endian.
        if (std::fwrite(&n, 8, 1, file) != 1 || std::fwrite(header.data(), 1, n, file) != n)
            throw std::runtime_error("failed to write safetensors header");
        data = 8 + n;
    }

    void write(uint64_t off, const void* values, size_t count) {
        if (::fseeko(file, static_cast<off_t>(data + off), SEEK_SET) != 0 ||
            std::fwrite(values, sizeof(uint16_t), count, file) != count)
            throw std::runtime_error("failed to write capture tensor data");
    }

    void finish(const std::string& path) {
        const int rc = std::fclose(file);
        file = nullptr;
        if (rc != 0 || std::rename(temp.c_str(), path.c_str()) != 0)
            throw std::runtime_error("failed to publish " + path);
        temp.clear();
    }
};

int run(int argc, char** argv) {
    std::string prompts_path, out, model = qwen4::test_model_dir(), err;
    uint32_t max_seq = 4096, continuation = 32;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") { usage(); return 0; }
        if (++i == argc) throw std::runtime_error("missing argument for " + arg);
        const std::string value = argv[i];
        if (arg == "--prompts") prompts_path = value;
        else if (arg == "--out") out = value;
        else if (arg == "--model") model = value;
        else if (arg == "--max-seq" || arg == "--continuation-tokens") {
            size_t end = 0;
            const auto n = std::stoul(value, &end);
            if (end != value.size() || n > 65536) throw std::runtime_error("invalid " + arg);
            (arg == "--max-seq" ? max_seq : continuation) = static_cast<uint32_t>(n);
        } else throw std::runtime_error("unknown argument: " + arg);
    }
    if (prompts_path.empty() || out.empty()) { usage(); return 2; }
    if (max_seq % 4 || continuation > 256 || max_seq < kSamples + continuation)
        throw std::runtime_error("max-seq must be a multiple of 4 and fit the samples and continuation (0..256)");
    for (auto name : {"QWEN4_LORA_PATH", "QWEN4_ATTN_OVERRIDE", "QWEN4_MTP_OVERRIDE"})
        if (const char* value = std::getenv(name); value && *value)
            throw std::runtime_error(std::string("unset ") + name + " to capture naked oQ3e");
    const auto prompts = read_prompts(prompts_path, max_seq, continuation);
    Qwen4Engine eng;
    if (!eng.init(model, QWEN4_SHADERS_DIR, max_seq, &err)) throw std::runtime_error(err);
    CaptureFile file;
    file.open(out, continuation);
    std::vector<_Float16> fp16(kSamples * kY);

    for (size_t pi = 0; pi < prompts.size(); ++pi) @autoreleasepool {
        const auto& p = prompts[pi];
        auto seq = p.ids;
        if (continuation != 0) {
            eng.reset_cache();
            int32_t tok = 0;
            if (!eng.prefill(seq.data(), seq.size(), &tok, nullptr, &err)) throw std::runtime_error(err);
            for (uint32_t j = 0; j < continuation && !Qwen4Engine::is_eos_token(tok); ++j) {
                seq.push_back(tok);
                if (j + 1 < continuation && !eng.decode_one(tok, &tok, nullptr, &err))
                    throw std::runtime_error(err);
            }
        }
        // Replay generated continuations with M>1 so their recurrence outputs are materialized as well.
        if (seq.size() % Qwen4Engine::kGdnCalibChunk == 1) seq.pop_back();
        std::array<uint32_t, kSamples> positions{};
        for (uint32_t i = 0; i < kSamples; ++i) positions[i] = i * (seq.size() - 1) / (kSamples - 1);
        std::array<uint32_t, kLayers> counts{};
        Qwen4Engine::GdnCalibCallback cb{[&](uint32_t l, uint32_t base, uint32_t m,
                                             const float* x, const float* y, const uint16_t* norm) {
            if (pi == 0 && base == 0) {
                for (uint32_t d = 0; d < kD; ++d)
                    if ((norm[d] & 0x7f80u) == 0x7f80u) throw std::runtime_error("nonfinite norm_w");
                file.write(file.norm[l], norm, kD);
            }
            const auto begin = std::lower_bound(positions.begin(), positions.end(), base);
            const auto end = std::lower_bound(begin, positions.end(), base + m);
            if (begin == end) return;
            const uint32_t start = static_cast<uint32_t>(begin - positions.begin());
            if (start != counts[l]) throw std::runtime_error("out-of-order GDN samples");
            auto save = [&](const float* src, uint32_t width, uint64_t offset) {
                size_t n = 0;
                for (auto it = begin; it != end; ++it) {
                    const float* row = src + (*it - base) * width;
                    for (uint32_t j = 0; j < width; ++j) {
                        if (!std::isfinite(row[j]) || std::abs(row[j]) > 65504.f)
                            throw std::runtime_error("nonfinite/overflow FP16 activation in " + p.id);
                        fp16[n++] = static_cast<_Float16>(row[j]);
                    }
                }
                file.write(offset + uint64_t(p.row + start) * width * sizeof(uint16_t), fp16.data(), n);
            };
            save(x, kX, file.x[l]);
            save(y, kY, file.y[l]);
            counts[l] += static_cast<uint32_t>(end - begin);
        }};
        if (!eng.run_prefill_with_gdn_calib(seq.data(), seq.size(), cb, &err)) throw std::runtime_error(err);
        for (uint32_t l = 0; l < kLayers; ++l)
            if (counts[l] != (gdn(l) ? kSamples : 0)) throw std::runtime_error("wrong sample count: " + p.id);
        std::printf("[%zu/128] %s: %zu prefill rows, %u sampled\n", pi + 1, p.id.c_str(), seq.size(), kSamples);
        std::fflush(stdout);
    }
    file.finish(out);
    std::printf("wrote %s (30 layers, 3072 train + 1024 val rows/layer)\n", out.c_str());
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try { return run(argc, argv); }
        catch (const std::exception& e) { std::fprintf(stderr, "dump_gdn_calib: %s\n", e.what()); return 1; }
    }
}
