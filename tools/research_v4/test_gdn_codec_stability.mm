// Experiment 2b: measure decoded GDN perturbations through production Q4PC restore.
#import <Foundation/Foundation.h>

#include "engine.h"
#include "model_config.h"
#include "prefix_cache_disk.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace qwen4;
namespace fs = std::filesystem;
using Tokens = std::vector<int32_t>;
using State = decltype(PrefixSnapData::rec);
using std::runtime_error;
using std::string;
constexpr size_t headSize = kLinearKeyHeadDim * kLinearValueHeadDim;
// <|im_start|>user\nDescribe this worker in detail instead.<|im_end|>\n<|im_start|>assistant\n<think>
constexpr int32_t suffix[] = {248045, 846, 198, 72240, 411, 11525, 303, 7472, 4370, 13,
                              248046, 198, 248045, 74455, 198, 248068};
static_assert(std::size(suffix) == 16);
constexpr char usage[] =
    "Usage: test_gdn_codec_stability --model <dir> --snap <child.q4pc> [--parent-snap <parent.q4pc>] [--steps 128] --out <results.json>\n"
    "Run from repo root. Restores each codec from disk, prefills 16 tokens, then generates greedy tokens past EOS.\n";

struct Options {
    string model, snap, parent, out;
    uint32_t steps = 128;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        string key = argv[i];
        if (++i == argc || std::string_view(argv[i]).starts_with("--")) throw runtime_error("Missing value: " + key);
        string val = argv[i];
        if (key == "--model") o.model = val;
        else if (key == "--snap") o.snap = val;
        else if (key == "--parent-snap") o.parent = val;
        else if (key == "--out") o.out = val;
        else if (key == "--steps") {
            auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(), o.steps);
            if (ec != std::errc{} || end != val.data() + val.size() || !o.steps) throw runtime_error("Invalid --steps");
        } else throw runtime_error("Unknown option: " + key);
    }
    if (o.model.empty() || o.snap.empty() || o.out.empty()) throw runtime_error(usage);
    if (fs::exists(o.out) && (fs::equivalent(o.snap, o.out) || (!o.parent.empty() && fs::equivalent(o.parent, o.out))))
        throw runtime_error("Output would overwrite an input checkpoint");
    return o;
}

struct TempCache {
    char dir[64] = "/tmp/gdn-stability.XXXXXX";
    TempCache() { if (!::mkdtemp(dir)) throw runtime_error("mkdtemp failed"); }
    ~TempCache() { std::error_code ec; fs::remove_all(dir, ec); }
};

PrefixSnapData load(const string& path, uint64_t fp) {
    // init can evict files; load_entry updates mtime and unlinks corrupt entries. Never index the source directory.
    TempCache tmp;
    fs::copy_file(path, fs::path(tmp.dir) / "input.q4pc");
    DiskPrefixCache disk;
    PrefixSnapData s;
    string err;
    if (!disk.init(tmp.dir, fp, SIZE_MAX, &err) || disk.entry_count() != 1 ||
        !disk.load_entry(0, &s, nullptr, nullptr, &err))
        throw runtime_error(path + ": " + (err.empty() ? "invalid Q4PC or fingerprint mismatch" : err));
    if (!s.pos || s.pos != s.toks.size() || s.rec.size() != kNumHiddenLayers) throw runtime_error("Bad snapshot shape");
    for (int l = 0; l < kNumHiddenLayers; ++l) {
        size_t expected = is_full_attention_layer(l) ? 0 : kLinearNumValueHeads * headSize;
        if (s.rec[l].size() != expected || !std::all_of(s.rec[l].begin(), s.rec[l].end(),
                                                       [](float x) { return std::isfinite(x); }))
            throw runtime_error("Invalid GDN state: " + path);
    }
    return s;
}

void configure(const string& model, uint64_t fp, const PrefixSnapData& s) {
    // Disable inherited disk directories and RAM promotion before constructing the engine.
    if (unsetenv("QWEN4_PREFIX_CACHE_DIR") || setenv("QWEN4_PREFIX_CACHE_MIB", "0", 1) ||
        setenv("QWEN4_KV_Q8", s.kv_q8 ? "1" : "0", 1)) throw runtime_error("Cache environment setup failed");
    auto env = [](const char* name) { const char* v = getenv(name); return v ? v : ""; };
    auto matches = [&] {
        const char* scale = env("QWEN4_LORA_SCALE");
        return fp == DiskPrefixCache::compute_model_fingerprint(model, env("QWEN4_MTP_OVERRIDE"),
            env("QWEN4_LORA_PATH"), *scale ? std::stof(scale) : 1.f, env("QWEN4_ATTN_OVERRIDE"),
            s.kv_q8, env("QWEN4_DFLASH_DIR"));
    };
    if (matches()) return;
    // Track 2A used the v3 stack. The literal DFlash directory name participates in the fingerprint.
    if (s.dflash_ctx_len) {
        setenv("QWEN4_MTP_OVERRIDE", "artifacts/distill_r5/mtp_override.safetensors", 0);
        setenv("QWEN4_LORA_PATH", "artifacts/shorter_think_lora/lora_r16.safetensors", 0);
        setenv("QWEN4_ATTN_OVERRIDE", "artifacts/gdn_gate_qat/gdn_z5_o5_g64.safetensors", 0);
        setenv("QWEN4_DFLASH_DIR", "artifacts/dflash2_qwen4_v3_r2", 0);
        if (matches()) return;
    }
    throw runtime_error("Model fingerprint mismatch: check model and QWEN4_{MTP_OVERRIDE,LORA_PATH,LORA_SCALE,ATTN_OVERRIDE,DFLASH_DIR}");
}

struct Codec { const char* name; int bits; bool residual = false; bool bf16 = false; };
constexpr Codec codecs[] = {{"fp32_exact", 32}, {"fp16", 16}, {"bf16", 16, false, true},
                            {"int8_per_head", 8}, {"res_int8_per_head", 8, true}, {"int4_per_head", 4}};

void roundTrip(float* x, const float* p, Codec c) {
    if (c.bits == 32) return;
    if (c.bits == 16) {
        for (size_t i = 0; i < headSize; ++i) {
            if (c.bf16) {
                uint32_t u = std::bit_cast<uint32_t>(x[i]);
                u += 0x7fffu + ((u >> 16) & 1u);  // nearest, ties to even
                x[i] = std::bit_cast<float>(u & 0xffff0000u);
            } else x[i] = float(_Float16(x[i]));
        }
        return;
    }
    float alpha = 0;
    if (p) {
        double xp = 0, pp = 0;
        for (size_t i = 0; i < headSize; ++i) {
            xp += double(x[i]) * p[i];
            pp += double(p[i]) * p[i];
        }
        alpha = pp ? float(xp / pp) : 0;
        for (size_t i = 0; i < headSize; ++i) x[i] -= alpha * p[i];
    }
    float peak = 0;
    for (size_t i = 0; i < headSize; ++i) peak = std::max(peak, std::abs(x[i]));
    const int limit = (1 << (c.bits - 1)) - 1;
    // Use the stored FP16 scale for both encoding and decoding, including near-zero residuals.
    const float scale = float(_Float16(std::max(peak / limit, 0x1p-24f)));
    if (!std::isfinite(scale)) throw runtime_error("FP16 scale overflow");
    auto code = [&](float v) { return int(std::clamp(std::nearbyint(v / scale), -float(limit), float(limit))); };
    if (c.bits == 4) {
        for (size_t i = 0; i < headSize; i += 2) {
            uint8_t pair = (code(x[i]) + 7) | ((code(x[i + 1]) + 7) << 4);
            x[i] = ((pair & 15) - 7) * scale;
            x[i + 1] = ((pair >> 4) - 7) * scale;
        }
    } else {
        for (size_t i = 0; i < headSize; ++i) {
            int8_t q = int8_t(code(x[i]));
            x[i] = q * scale + (p ? alpha * p[i] : 0.f);
        }
    }
}

double perturb(State& rec, const State& exact, const State& parent, Codec c) {
    rec = exact;  // independent copies of only the mutable component; no cumulative quantization
    double diff2 = 0, norm2 = 0;
    for (size_t l = 0; l < rec.size(); ++l) {
        for (size_t j = 0; j < rec[l].size(); j += headSize)
            roundTrip(rec[l].data() + j, c.residual ? parent[l].data() + j : nullptr, c);
        for (size_t i = 0; i < rec[l].size(); ++i) {
            const double x = exact[l][i], d = rec[l][i] - x;
            norm2 += x * x;
            diff2 += d * d;
        }
    }
    if (!norm2 || !std::isfinite(diff2)) throw runtime_error("Undefined GDN relative error");
    return std::sqrt(diff2 / norm2);
}

Tokens generate(Qwen4Engine& engine, const PrefixSnapData& s, uint64_t fp, uint32_t steps) {
    TempCache tmp;
    DiskPrefixCache disk;
    string err;
    size_t bytes = 0;
    if (!disk.init(tmp.dir, fp, SIZE_MAX, &err) || !disk.save(s, nullptr, &bytes, &err) || !bytes)
        throw runtime_error("Disk save: " + err);
    engine.clear_prefix_cache();
    engine.reset_cache();
    if (!engine.enable_disk_prefix_cache(tmp.dir, (bytes + 1048575) >> 20, &err) || engine.disk_prefix_cache_entries() != 1)
        throw runtime_error("Expected one matching disk entry: " + err);
    Tokens prompt = s.toks;
    prompt.insert(prompt.end(), std::begin(suffix), std::end(suffix));
    const size_t n = engine.restore_prefix(prompt.data(), prompt.size(), nullptr, &err);
    if (n != s.pos || engine.position() != n || std::string_view(engine.last_prefix_restore_source()) != "disk")
        throw runtime_error("Full disk restore required: " + err);
    // prefill produces greedy token zero. Never stop at EOS: all comparisons have the same denominator.
    Tokens ids(steps);
    if (!engine.prefill(prompt.data() + n, prompt.size() - n, &ids[0], nullptr, &err) || engine.position() != prompt.size())
        throw runtime_error("Suffix prefill: " + err);
    for (size_t i = 1; i < steps; ++i)
        if (!engine.decode_one(ids[i - 1], &ids[i], nullptr, &err)) throw runtime_error("Decode: " + err);
    if (engine.position() != prompt.size() + steps - 1) throw runtime_error("Unexpected decode position");
    return ids;
}

NSArray* tokenArray(const auto& ids) {
    NSMutableArray* a = [NSMutableArray array];
    for (int32_t id : ids) [a addObject:@(id)];
    return a;
}

void run(const Options& o) {
    uint64_t fp = 0;
    // Q4PC0001 fingerprint offset (prefix_cache_disk.cpp:45); load_entry checks header and both hashes.
    std::ifstream input(o.snap, std::ios::binary);
    if (!input.seekg(16).read(reinterpret_cast<char*>(&fp), sizeof(fp))) throw runtime_error("Cannot read " + o.snap);
    PrefixSnapData snap = load(o.snap, fp);
    State parent;
    size_t parentLen = 0;
    if (!o.parent.empty()) {
        auto p = load(o.parent, fp);
        if (p.kv_q8 != snap.kv_q8 || p.pos >= snap.pos || !std::equal(p.toks.begin(), p.toks.end(), snap.toks.begin()))
            throw runtime_error("Parent is not a strict matching prefix");
        parentLen = p.pos;
        parent = std::move(p.rec);
    }
    const size_t capacity = (snap.toks.size() + std::size(suffix) + o.steps + 3) & ~size_t(3);
    if (capacity > UINT32_MAX) throw runtime_error("Sequence too long");
    configure(o.model, fp, snap);
    Qwen4Engine engine;
    string err;
    if (!engine.init(o.model, "", uint32_t(capacity), &err)) throw runtime_error("Engine init: " + err);
    const State exact = std::move(snap.rec);
    Tokens ref;
    NSMutableDictionary* results = [NSMutableDictionary dictionary];
    for (Codec c : codecs) {
        if (c.residual && parent.empty()) continue;
        std::fprintf(stderr, "[stability] %s\n", c.name);
        double error = perturb(snap.rec, exact, parent, c);
        Tokens ids = generate(engine, snap, fp, o.steps);
        if (ref.empty()) ref = ids;
        size_t prefix = 0, matched = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] != ref[i]) continue;
            ++matched;
            if (prefix == i) ++prefix;
        }
        const size_t bytesPerHead = headSize * c.bits / 8 + (c.bits <= 8 ? 2 : 0) + (c.residual ? 4 : 0);
        results[@(c.name)] = @{
            @"gdn_rec_relative_frobenius_error": @(error), @"gdn_rec_compression_ratio": @(4.0 * headSize / bytesPerHead),
            @"restore_source": @(engine.last_prefix_restore_source()), @"restored_tokens": @(snap.pos),
            @"matched_prefix_tokens": @(prefix), @"matched_prefix_rate": @(double(prefix) / o.steps),
            @"matched_tokens": @(matched), @"token_agreement_rate": @(double(matched) / o.steps), @"tokens": tokenArray(ids)
        };
    }
    NSDictionary* report = @{
        @"model": @(o.model.c_str()), @"model_fingerprint": [NSString stringWithFormat:@"%016llx", (unsigned long long)fp],
        @"snap": @(o.snap.c_str()), @"prefix_tokens": @(snap.pos), @"parent_snap": @(o.parent.c_str()),
        @"parent_tokens": @(parentLen), @"suffix_tokens": tokenArray(suffix), @"steps": @(o.steps),
        @"temperature": @0.0, @"stop_on_eos": @NO, @"reference": @"fp32_exact", @"codecs": results
    };
    NSError* e = nil;
    NSData* json = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&e];
    if (!json || ![json writeToFile:@(o.out.c_str()) options:NSDataWritingAtomic error:&e])
        throw runtime_error(e.localizedDescription.UTF8String);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") { std::fputs(usage, stdout); return 0; }
    @autoreleasepool {
        try { run(parse(argc, argv)); }
        catch (const std::exception& e) { std::fprintf(stderr, "Error: %s\n", e.what()); return 1; }
    }
    return 0;
}
