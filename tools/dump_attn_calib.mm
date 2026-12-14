// Stream the N1 production attention inputs to attn_calib_v1 safetensors.
#import <Foundation/Foundation.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

#include "engine.h"
#include "json_mini.h"
#include "../tests/test_paths.h"

namespace {
using qwen4::Qwen4Engine;
constexpr uint32_t kLayers = 40, kMixed = 2048, kQgated = 4096, kMaxSeq = 4096;
constexpr uint32_t kSamples = Qwen4Engine::AttnCalibPositions{}.size();
constexpr uint32_t kTrain = 96, kVal = 32, kRows = (kTrain + kVal) * kSamples;
constexpr uint32_t kGdnLayers[] = {0, 4, 10, 12, 13, 14, 16, 17, 18, 21, 22, 24, 25, 26, 29, 33, 36};
constexpr uint32_t kQsaLayers[] = {11, 15, 19, 23, 39};
static_assert(sizeof(_Float16) == 2);

void usage() {
    std::puts("usage: dump_attn_calib --out <activations.safetensors> [--model <oQ3e-dir>]\n"
              "                       [--prompts artifacts/gdn_gate_qat/prompts.jsonl]\n"
              "Set QWEN4_ATTN_OVERRIDE and QWEN4_LORA_PATH (QWEN4_LORA_SCALE=1.0).\n"
              "Samples 32 token positions per prompt: 3072 train rows then 1024 validation rows.");
}

struct Prompt {
    std::string id;
    std::vector<int32_t> tokens;
    uint32_t index;
};

std::vector<Prompt> read_prompts(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<Prompt> prompts;
    std::set<std::string> ids;
    std::set<std::vector<int32_t>> token_sequences;
    uint32_t train = 0, val = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        const auto v = jm::parse(line);
        const auto field = [&](const char* name) -> const jm::Value& {
            const auto* f = v.find(name);
            if (!f) throw std::runtime_error(std::string("missing JSON field ") + name);
            return *f;
        };
        const std::string id = field("id").as_str(), split = field("split").as_str();
        if (id.empty() || !ids.insert(id).second) throw std::runtime_error("invalid/duplicate prompt id: " + id);
        uint32_t index;
        if (split == "train" && train < kTrain) index = train++;
        else if (split == "val" && val < kVal) index = kTrain + val++;
        else throw std::runtime_error("invalid split or too many prompts: " + id);
        const auto& tokens = field("prompt_ids");
        if (!tokens.is_array() || tokens.arr.size() < kSamples || tokens.arr.size() > kMaxSeq)
            throw std::runtime_error("prompt_ids must contain 32..4096 tokens: " + id);
        Prompt p{id, {}, index};
        for (const auto& tok : tokens.arr) {
            if (!tok.is_int() || tok.as_int() < 0 || tok.as_int() >= 248320)
                throw std::runtime_error("invalid prompt token: " + id);
            p.tokens.push_back(static_cast<int32_t>(tok.as_int()));
        }
        if (!token_sequences.insert(p.tokens).second) throw std::runtime_error("duplicate token sequence: " + id);
        prompts.push_back(std::move(p));
    }
    if (train != kTrain || val != kVal || in.bad()) throw std::runtime_error("expected 96 train and 32 val prompts");
    return prompts;
}

struct CaptureFile {
    std::string temp;
    FILE* file = nullptr;
    uint64_t data = 0;
    std::array<uint64_t, kLayers> mixed{}, qgated{};

    ~CaptureFile() {
        if (file) std::fclose(file);
        if (!temp.empty()) ::unlink(temp.c_str());
    }

    void open(const std::string& path) {
        std::string name = path + ".tmp.XXXXXX";
        const int fd = ::mkstemp(name.data());
        if (fd < 0) throw std::runtime_error("cannot create temp file for " + path);
        temp = std::move(name);
        file = ::fdopen(fd, "wb");
        if (!file) { ::close(fd); throw std::runtime_error("fdopen failed"); }

        std::ostringstream h;
        const uint64_t ids_bytes = uint64_t(kRows) * sizeof(int32_t);
        h << "{\"__metadata__\":{\"schema\":\"attn_calib_v1\",\"train_rows\":\"" << kTrain * kSamples
          << "\",\"val_rows\":\"" << kVal * kSamples << "\"},\"prompt_ids\":{\"dtype\":\"I32\",\"shape\":["
          << kRows << "],\"data_offsets\":[0," << ids_bytes << "]}";
        uint64_t off = ids_bytes;
        auto tensor = [&](uint32_t l, const char* key, uint32_t width) {
            const uint64_t start = off;
            off += uint64_t(kRows) * width * sizeof(_Float16);
            h << ",\"layers." << l << '.' << key << "\":{\"dtype\":\"F16\",\"shape\":[" << kRows << ',' << width
              << "],\"data_offsets\":[" << start << ',' << off << "]}";
            return start;
        };
        for (uint32_t l : kGdnLayers) mixed[l] = tensor(l, "mixed", kMixed);
        for (uint32_t l : kQsaLayers) {
            mixed[l] = tensor(l, "mixed", kMixed);
            qgated[l] = tensor(l, "qgated", kQgated);
        }
        h << '}';
        auto header = h.str();
        header.append((8 - header.size() % 8) % 8, ' ');
        const uint64_t n = header.size();  // Safetensors and the Metal host are little-endian.
        if (std::fwrite(&n, sizeof(n), 1, file) != 1 || std::fwrite(header.data(), 1, n, file) != n)
            throw std::runtime_error("failed to write safetensors header");
        data = sizeof(n) + n;

        std::array<int32_t, kRows> ids{};
        for (uint32_t i = 0; i < kRows; ++i) ids[i] = static_cast<int32_t>(i / kSamples);
        write(0, ids.data(), ids_bytes);
    }

    void write(uint64_t off, const void* values, size_t bytes) {
        if (::fseeko(file, static_cast<off_t>(data + off), SEEK_SET) != 0 ||
            std::fwrite(values, 1, bytes, file) != bytes)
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
    std::string prompts_path = "artifacts/gdn_gate_qat/prompts.jsonl", out, model = qwen4::test_model_dir(), err;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") { usage(); return 0; }
        if (++i == argc) throw std::runtime_error("missing argument for " + arg);
        if (arg == "--out") out = argv[i];
        else if (arg == "--model") model = argv[i];
        else if (arg == "--prompts") prompts_path = argv[i];
        else throw std::runtime_error("unknown argument: " + arg);
    }
    if (out.empty()) { usage(); return 2; }
    for (const auto* name : {"QWEN4_ATTN_OVERRIDE", "QWEN4_LORA_PATH"})
        if (const char* value = std::getenv(name); !value || !*value)
            throw std::runtime_error(std::string("set ") + name + " for production capture");

    const auto prompts = read_prompts(prompts_path);
    Qwen4Engine eng;
    if (!eng.init(model, QWEN4_SHADERS_DIR, kMaxSeq, &err)) throw std::runtime_error(err);
    CaptureFile file;
    file.open(out);
    std::vector<_Float16> fp16(kSamples * kQgated);

    for (size_t pi = 0; pi < prompts.size(); ++pi) @autoreleasepool {
        const Prompt& p = prompts[pi];
        Qwen4Engine::AttnCalibPositions positions{};
        // Evenly spaced distinct positions across the whole prompt, including both endpoints.
        for (uint32_t i = 0; i < kSamples; ++i) positions[i] = i * (p.tokens.size() - 1) / (kSamples - 1);
        std::array<bool, kLayers> seen{};
        const auto cb = [&](uint32_t l, const float* mixed, const float* qgated) {
            if (l >= kLayers || seen[l] || bool(mixed) != bool(file.mixed[l]) || bool(qgated) != bool(file.qgated[l]))
                throw std::runtime_error("unexpected N1 attention inventory at layer " + std::to_string(l));
            seen[l] = true;
            const auto save = [&](const float* src, uint32_t width, uint64_t offset) {
                if (!src) return;
                const size_t n = kSamples * width;
                for (size_t i = 0; i < n; ++i) {
                    if (!std::isfinite(src[i]) || std::abs(src[i]) > 65504.f)
                        throw std::runtime_error("nonfinite/overflow FP16 activation in " + p.id +
                                                 " at layer " + std::to_string(l));
                    fp16[i] = static_cast<_Float16>(src[i]);
                }
                const size_t bytes = n * sizeof(_Float16);
                file.write(offset + p.index * uint64_t(bytes), fp16.data(), bytes);
            };
            save(mixed, kMixed, file.mixed[l]);
            save(qgated, kQgated, file.qgated[l]);
        };
        if (!eng.run_prefill_with_attn_calib(p.tokens.data(), p.tokens.size(), positions, cb, &err))
            throw std::runtime_error(err);
        for (uint32_t l = 0; l < kLayers; ++l)
            if (seen[l] != bool(file.mixed[l] || file.qgated[l]))
                throw std::runtime_error("missing N1 attention target at layer " + std::to_string(l));
        std::printf("[%zu/%zu] %s: %zu prefill rows, %u sampled\n", pi + 1, prompts.size(), p.id.c_str(),
                    p.tokens.size(), kSamples);
        std::fflush(stdout);
    }
    file.finish(out);
    std::printf("wrote %s (22 mixed + 5 qgated tensors, 3072 train + 1024 val rows each)\n", out.c_str());
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try { return run(argc, argv); }
        catch (const std::exception& e) { std::fprintf(stderr, "dump_attn_calib: %s\n", e.what()); return 1; }
    }
}
