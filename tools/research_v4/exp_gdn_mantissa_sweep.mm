// One real Q4PC checkpoint per prompt; only PrefixSnapData::rec is perturbed.
// A standalone, CPU-only input generator is documented at the end of this file.
#import <Foundation/Foundation.h>

#include "engine.h"
#include "model_config.h"
#include "prefix_cache_disk.h"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string_view>

namespace {
using namespace qwen4;
namespace fs = std::filesystem;
using std::runtime_error;
using std::string;
using Tokens = std::vector<int32_t>;
using State = decltype(PrefixSnapData::rec);
constexpr size_t headSize = kLinearKeyHeadDim * kLinearValueHeadDim;
constexpr size_t suffixLen = 16;
constexpr char usage[] =
    "exp_gdn_mantissa_sweep --model DIR --prompts-json FILE [--steps 64] --out FILE\n"
    "  JSON: [{id,domain,tokens:[...],suffix_tokens:[16 IDs]}, ...] or {prompts:[...]}.\n"
    "  If suffix_tokens is absent, hold out the last 16 tokens of the encoded query.\n"
    "  --check-prompts reads JSON from stdin and checks CPU math and inputs only.\n";

struct Options {
    string model, prompts, out;
    uint32_t steps = 64;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        string key = argv[i];
        if (++i == argc || std::string_view(argv[i]).starts_with("--")) throw runtime_error("Missing value: " + key);
        string val = argv[i];
        if (key == "--model") o.model = val;
        else if (key == "--prompts-json") o.prompts = val;
        else if (key == "--out") o.out = val;
        else if (key == "--steps") {
            auto [end, ec] = std::from_chars(val.data(), val.data() + val.size(), o.steps);
            if (ec != std::errc{} || end != val.data() + val.size() || !o.steps) throw runtime_error("Invalid --steps");
        } else throw runtime_error("Unknown option: " + key);
    }
    if (o.model.empty() || o.prompts.empty() || o.out.empty()) throw runtime_error(usage);
    if (fs::exists(o.out) && fs::equivalent(o.prompts, o.out)) throw runtime_error("Would overwrite input prompts");
    return o;
}

struct Prompt {
    NSString *name, *domain;
    Tokens prefix, suffix;
};

Tokens readTokens(NSArray* values) {
    if (![values isKindOfClass:NSArray.class] || !values.count) throw runtime_error("Expected a nonempty token array");
    Tokens ids;
    for (NSNumber* v in values) {
        if (![v isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)v) == CFBooleanGetTypeID() ||
            v.doubleValue != v.intValue || v.intValue < 0 || v.intValue >= kVocabSize)
            throw runtime_error("Invalid token ID");
        ids.push_back(v.intValue);
    }
    return ids;
}

std::vector<Prompt> readPrompts(NSData* data) {
    if (!data) throw runtime_error("Cannot read prompts JSON");
    NSError* error = nil;
    id root = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
    if (!root) throw runtime_error(error.localizedDescription.UTF8String);
    NSDictionary* wrapper = [root isKindOfClass:NSDictionary.class] ? root : nil;
    NSArray* rows = wrapper ? wrapper[@"prompts"] : root;
    if (![rows isKindOfClass:NSArray.class] || !rows.count) throw runtime_error("Expected an array of prompts");
    std::vector<Prompt> prompts;
    for (NSDictionary* row in rows) {
        if (![row isKindOfClass:NSDictionary.class]) throw runtime_error("Expected prompt object");
        NSString* name = [row[@"id"] description] ?: [NSString stringWithFormat:@"prompt_%zu", prompts.size()];
        NSString* domain = row[@"domain"];
        if (![domain isKindOfClass:NSString.class] || !domain.length) throw runtime_error("Missing prompt domain");
        Tokens prefix = readTokens(row[@"tokens"] ?: row[@"prefix_tokens"] ?: row[@"ids"] ?: row[@"input_ids"] ?: row[@"prompt_ids"]);
        NSArray* tail = row[@"suffix_tokens"] ?: row[@"suffix_ids"] ?: wrapper[@"suffix_tokens"];
        Tokens suffix;
        if (tail) suffix = readTokens(tail);
        else {
            if (prefix.size() <= suffixLen) throw runtime_error("No checkpoint before query suffix");
            suffix.assign(prefix.end() - suffixLen, prefix.end());
            prefix.resize(prefix.size() - suffixLen);
        }
        if (suffix.size() != suffixLen) throw runtime_error("Expected 16 suffix tokens");
        for (const Prompt& p : prompts)
            if ([p.name isEqual:name] || p.prefix == prefix) throw runtime_error("Duplicate prompt ID or checkpoint");
        std::fprintf(stderr, "%s %s: %zu + %zu tokens\n", name.UTF8String, domain.UTF8String, prefix.size(), suffix.size());
        prompts.push_back({name, domain, std::move(prefix), std::move(suffix)});
    }
    return prompts;
}

NSArray* numbers(const auto& values) {
    NSMutableArray* a = [NSMutableArray arrayWithCapacity:values.size()];
    for (auto v : values) [a addObject:@(v)];
    return a;
}

// Round the magnitude's discarded bits, with a carry into the exponent if needed.
// Works unchanged for negative values and FP32 subnormals. Inputs are finite.
float roundMantissa(float x, unsigned m) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    const unsigned shift = 23 - m;
    const uint32_t half = 1u << (shift - 1);
    u += (half - 1) + ((u >> shift) & 1u);
    return std::bit_cast<float>(u & ~(2 * half - 1));
}

enum class Format { Exact, Mantissa, Half, Int8 };
struct Codec { const char* name; Format format; unsigned m = 0; };
constexpr Codec codecs[] = {
    {"fp32_exact", Format::Exact}, // independent replay, not a comparison of the reference with itself
    {"m6", Format::Mantissa, 6}, {"m7", Format::Mantissa, 7}, {"m8", Format::Mantissa, 8},
    {"m9", Format::Mantissa, 9}, {"m10", Format::Mantissa, 10}, {"m11", Format::Mantissa, 11},
    {"m12", Format::Mantissa, 12}, {"fp16", Format::Half}, {"int8_per_head", Format::Int8}
};

struct Errors {
    double rel = 0, maxAbs = 0;
    size_t overflow = 0, flushed = 0, halfSubnormal = 0, differsM10 = 0;
};

Errors perturb(State& rec, const State& exact, Codec c) {
    rec = exact;
    Errors stats;
    double diff2 = 0, norm2 = 0;
    for (size_t l = 0; l < rec.size(); ++l) {
        for (size_t h = 0; h < rec[l].size(); h += headSize) {
            const float* src = exact[l].data() + h;
            float scale = 1;
            if (c.format == Format::Int8) {
                float peak = 0;
                for (size_t i = 0; i < headSize; ++i) peak = std::max(peak, std::abs(src[i]));
                // Match test_gdn_codec_stability.mm: signed symmetric codes with one stored FP16 scale.
                scale = float(_Float16(std::max(peak / 127.f, 0x1p-24f)));
                if (!std::isfinite(scale)) throw runtime_error("INT8 scale overflow");
            }
            for (size_t i = 0; i < headSize; ++i) {
                const float x = src[i];
                float y = x;
                switch (c.format) {
                    case Format::Exact: break;
                    case Format::Mantissa: y = roundMantissa(x, c.m); break;
                    case Format::Half:
                        y = float(_Float16(x));
                        stats.halfSubnormal += y != 0 && std::abs(y) < 0x1p-14f;
                        stats.differsM10 += y != roundMantissa(x, 10);
                        break;
                    case Format::Int8:
                        y = std::clamp(std::nearbyint(x / scale), -127.f, 127.f) * scale;
                        break;
                }
                rec[l][h + i] = y;
                if (!std::isfinite(y)) { ++stats.overflow; continue; }
                stats.flushed += x != 0 && y == 0;
                const double d = double(y) - x;
                stats.maxAbs = std::max(stats.maxAbs, std::abs(d));
                diff2 += d * d;
                norm2 += double(x) * x;
            }
        }
    }
    if (!stats.overflow) {
        if (!norm2) throw runtime_error("Zero GDN norm");
        stats.rel = std::sqrt(diff2 / norm2);
    }
    return stats;
}

struct TempCache {
    char dir[64] = "/tmp/gdn-mantissa.XXXXXX";
    TempCache() { if (!::mkdtemp(dir)) throw runtime_error("mkdtemp failed"); }
    ~TempCache() { std::error_code ec; fs::remove_all(dir, ec); }
};

uint64_t checkpoint(Qwen4Engine& engine, const Prompt& p, const char* dir, DiskPrefixCache& disk, PrefixSnapData& s) {
    string err;
    engine.clear_prefix_cache();
    engine.reset_cache();
    if (!engine.enable_disk_prefix_cache(dir, 4096, &err) || engine.disk_prefix_cache_entries() != 0 ||
        !engine.prefill(p.prefix.data(), p.prefix.size(), nullptr, nullptr, &err) ||
        !engine.save_prefix(p.prefix.data(), p.prefix.size(), &err) || engine.disk_prefix_cache_entries() != 1)
        throw runtime_error("Failed to prefill and save one disk checkpoint: " + err);
    // Use the engine's actual fingerprint (including any adapter metadata). Q4PC0001: prefix_cache_disk.cpp:45.
    uint64_t fp = 0;
    std::ifstream input;
    for (const auto& entry : fs::directory_iterator(dir))
        if (entry.path().extension() == ".q4pc") input.open(entry.path(), std::ios::binary);
    if (!input.seekg(16).read(reinterpret_cast<char*>(&fp), sizeof(fp)) || !disk.init(dir, fp, SIZE_MAX, &err) ||
        disk.entry_count() != 1 || !disk.load_entry(0, &s, nullptr, nullptr, &err))
        throw runtime_error("Failed to read saved checkpoint: " + err);
    if (s.toks != p.prefix || s.pos != p.prefix.size() || s.rec.size() != kNumHiddenLayers)
        throw runtime_error("Checkpoint does not match prompt");
    for (int l = 0; l < kNumHiddenLayers; ++l) {
        const size_t n = is_full_attention_layer(l) ? 0 : kLinearNumValueHeads * headSize;
        if (s.rec[l].size() != n || !std::all_of(s.rec[l].begin(), s.rec[l].end(), [](float x) { return std::isfinite(x); }))
            throw runtime_error("Invalid GDN layer " + std::to_string(l));
    }
    return fp;
}

// At t=0 the suffix produces logits for y[0]. At t>0 consume exactly the preceding
// reference token (teacher forced) or preceding prediction (greedy). Never stop at EOS.
template<class Observe>
Tokens rollout(Qwen4Engine& engine, const Prompt& p, size_t steps, const Tokens* teacher, Observe observe) {
    string err;
    engine.clear_prefix_cache();
    engine.reset_cache();
    const size_t n = engine.restore_prefix(p.prefix.data(), p.prefix.size(), nullptr, &err);
    if (n != p.prefix.size() || engine.position() != n || std::string_view(engine.last_prefix_restore_source()) != "disk")
        throw runtime_error("Expected full disk restore: " + err);
    Tokens ids(steps);
    if (!engine.prefill(p.suffix.data(), suffixLen, &ids[0], nullptr, &err)) throw runtime_error("Suffix: " + err);
    for (size_t t = 0; t < steps; ++t) {
        if (t && !engine.decode_one((teacher ? *teacher : ids)[t - 1], &ids[t], nullptr, &err))
            throw runtime_error("Decode: " + err);
        if (engine.position() != n + suffixLen + t || ids[t] < 0 || size_t(ids[t]) >= engine.vocab_size())
            throw runtime_error("Unexpected decode position or ID");
        observe(t, ids[t], std::span<const float>(engine.last_logits(), engine.vocab_size()));
    }
    return ids;
}

struct Score { double kl, deltaNll; };

// Preserve tails far below the leading softmax weight when KL is very small.
struct Sum {
    double value = 0, correction = 0;
    void add(double x) {
        const double y = x - correction, next = value + y;
        correction = (next - value) - y;
        value = next;
    }
};

// Full-vocabulary softmax at T=1. Shift each logit row by its own maximum;
// the normalizer difference also enters KL as a constant under P_ref.
Score score(std::span<const float> ref, std::span<const float> q, size_t target, size_t best) {
    const double rmax = ref[target], qmax = q[best];
    Sum zr, zq, weighted;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i] - rmax, b = q[i] - qmax;
        if (a > 0 || b > 0) throw runtime_error("Engine argmax disagrees with logits");
        const double w = std::exp(a);
        zr.add(w);
        zq.add(std::exp(b));
        weighted.add(w * (a - b));
    }
    const double dz = std::log(zq.value) - std::log(zr.value);
    const double kl = weighted.value / zr.value + dz, dnll = dz + (qmax - q[target]);
    if (!std::isfinite(kl) || !std::isfinite(dnll) || kl < -1e-13) throw runtime_error("Invalid distribution score");
    return {std::max(0., kl), dnll};
}

NSDictionary* evaluate(Qwen4Engine& engine, const Prompt& p, size_t steps) {
    TempCache tmp;
    DiskPrefixCache disk;
    PrefixSnapData snap;
    const uint64_t fp = checkpoint(engine, p, tmp.dir, disk, snap);
    const State exact = std::move(snap.rec);
    std::vector<std::vector<float>> logits(steps);
    std::vector<double> margin(steps);
    const Tokens ref = rollout(engine, p, steps, nullptr, [&](size_t t, int32_t y, std::span<const float> row) {
        logits[t].assign(row.begin(), row.end()); // last_logits() is invalidated on the next step
        float runnerUp = -INFINITY;
        for (size_t i = 0; i < row.size(); ++i)
            if (i != size_t(y)) runnerUp = std::max(runnerUp, row[i]);
        margin[t] = double(row[y]) - runnerUp;
    });
    NSMutableDictionary* results = [NSMutableDictionary dictionary];
    for (Codec c : codecs) @autoreleasepool {
        std::fprintf(stderr, "[sweep] %s %s\n", p.name.UTF8String, c.name);
        const Errors e = perturb(snap.rec, exact, c);
        NSMutableDictionary* result = [@{@"overflow_count": @(e.overflow), @"nonzero_to_zero_count": @(e.flushed)} mutableCopy];
        results[@(c.name)] = result;
        if (c.format == Format::Half) {
            result[@"subnormal_count"] = @(e.halfSubnormal);
            result[@"different_from_m10_count"] = @(e.differsM10);
        }
        if (e.overflow) {
            result[@"error"] = @"Nonfinite checkpoint after rounding; inference skipped";
            continue;
        }
        result[@"rel_frob_err"] = @(e.rel);
        result[@"max_abs_err"] = @(e.maxAbs);
        // Same tokens and fingerprint replace the single Q4PC file atomically. Reindex before restoring.
        if (c.format != Format::Exact) {
            string err;
            size_t bytes = 0;
            if (!disk.save(snap, nullptr, &bytes, &err) || !bytes || !engine.enable_disk_prefix_cache(tmp.dir, 4096, &err) ||
                engine.disk_prefix_cache_entries() != 1) throw runtime_error("Codec disk save/index: " + err);
        }
        std::vector<double> kl(steps), dnll(steps);
        double sumKl = 0, sumDnll = 0;
        size_t top1 = 0;
        const Tokens forced = rollout(engine, p, steps, &ref, [&](size_t t, int32_t y, std::span<const float> row) {
            auto s = score(logits[t], row, ref[t], y);
            sumKl += (kl[t] = s.kl);
            sumDnll += (dnll[t] = s.deltaNll);
            top1 += y == ref[t];
        });
        // No separate replay is necessary if every token consumed was already greedy.
        const bool branched = !std::equal(forced.begin(), forced.end() - 1, ref.begin());
        const Tokens greedy = branched ? rollout(engine, p, steps, nullptr, [](auto...) {}) : forced;
        const size_t prefix = std::mismatch(greedy.begin(), greedy.end(), ref.begin()).first - greedy.begin();
        // Through the first greedy mismatch, both histories must have been identical.
        if (!std::equal(greedy.begin(), greedy.begin() + std::min(prefix + 1, steps), forced.begin()))
            throw runtime_error("Greedy and teacher-forced replay disagree before branching");
        size_t matches = 0;
        for (size_t t = 0; t < steps; ++t) matches += greedy[t] == ref[t];
        result[@"teacher_forced"] = @{
            @"mean_kl_nats": @(sumKl / steps), @"mean_delta_nll_nats": @(sumDnll / steps),
            @"top1_agreement": @(double(top1) / steps), @"top1_matches": @(top1), @"top1_tokens": numbers(forced),
            @"kl_nats": numbers(kl), @"delta_nll_nats": numbers(dnll)
        };
        result[@"free_running"] = @{
            @"matched_prefix_tokens": @(prefix), @"matched_tokens": @(matches),
            @"token_agreement": @(double(matches) / steps), @"tokens": numbers(greedy)
        };
    }
    return @{@"id": p.name, @"domain": p.domain, @"prefix_tokens": @(p.prefix.size()), @"suffix_tokens": numbers(p.suffix),
             @"model_fingerprint": [NSString stringWithFormat:@"%016llx", (unsigned long long)fp],
             @"y_ref": numbers(ref), @"ref_top1_top2_logit_margin": numbers(margin), @"codecs": results};
}

void run(const Options& o) {
    auto prompts = readPrompts([NSData dataWithContentsOfFile:@(o.prompts.c_str())]);
    size_t longest = 0;
    for (const Prompt& p : prompts) longest = std::max(longest, p.prefix.size());
    const size_t capacity = (longest + suffixLen + o.steps + 3) & ~size_t(3);
    if (capacity > UINT32_MAX) throw runtime_error("Sequence too long");
    // Ordinary prefill doesn't prime DFlash. Isolate both disk and RAM from any inherited server configuration.
    if (unsetenv("QWEN4_PREFIX_CACHE_DIR") || setenv("QWEN4_PREFIX_CACHE_MIB", "0", 1) ||
        unsetenv("QWEN4_DFLASH_DIR") || setenv("QWEN4_PF_FP32", "1", 1)) throw runtime_error("Environment setup failed");
    Qwen4Engine engine;
    string err;
    if (!engine.init(o.model, "", uint32_t(capacity), &err)) throw runtime_error("Engine init: " + err);
    NSMutableArray* rows = [NSMutableArray array];
    for (const Prompt& p : prompts) @autoreleasepool {
        [rows addObject:evaluate(engine, p, o.steps)];
        NSDictionary* report = @{
            @"model": @(o.model.c_str()), @"prompts_json": @(o.prompts.c_str()), @"steps": @(o.steps),
            @"expected_prompts": @(prompts.size()), @"complete": @(rows.count == prompts.size()), @"prompts": rows,
            @"vocab_size": @(engine.vocab_size()), @"pf_fp32": @YES, @"kv_q8": @(engine.kv_q8()), @"stop_on_eos": @NO,
            @"teacher_forcing": @"Full softmax T=1; KL(fp32 || codec), delta NLL = codec - fp32 on y_ref, nats/token",
            @"checkpoint": @"disk Q4PC, rec only; mN = E8MN RNE, int8_per_head = symmetric +/-127 with FP16 scale"
        };
        NSError* error = nil;
        NSData* json = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingSortedKeys error:&error];
        if (!json || ![json writeToFile:@(o.out.c_str()) options:NSDataWritingAtomic error:&error])
            throw runtime_error(error.localizedDescription.UTF8String);
    }
}

void checkMath() {
    for (int m = 6; m <= 12; ++m) {
        const float ulp = std::ldexp(1.f, -m);
        for (float sign : {-1.f, 1.f}) {
            if (roundMantissa(sign * (1 + ulp / 2), m) != sign ||
                roundMantissa(sign * (1 + 1.5f * ulp), m) != sign * (1 + 2 * ulp) ||
                roundMantissa(sign * (2 - ulp / 2), m) != sign * 2) throw runtime_error("RNE test failed");
        }
    }
    State src(1, std::vector<float>(2 * headSize)), decoded;
    src[0][0] = 127.f;
    src[0][headSize] = 127.f / 1024;
    src[0][1] = 0x1p-24f;
    src[0][2] = 0x1p-25f;
    const Errors h = perturb(decoded, src, {"fp16", Format::Half});
    if (h.flushed != 1 || h.halfSubnormal != 1 || h.differsM10 != 1 || h.maxAbs != 0x1p-25)
        throw runtime_error("FP16 range test failed");
    perturb(decoded, src, {"int8_per_head", Format::Int8});
    if (decoded[0][0] != src[0][0] || decoded[0][headSize] != src[0][headSize] || decoded[0][1] != 0)
        throw runtime_error("Per-head scale test failed");
    const float p[] = {1000, 1000}, q[] = {-1001, -1000};
    auto s = score(p, q, 0, 1);
    if (std::abs(s.kl - std::log(std::cosh(0.5))) > 1e-14 || std::abs(s.deltaNll - s.kl - 0.5) > 1e-14 ||
        score(p, p, 0, 0).kl != 0 || float(_Float16(0x1p-24f)) != 0x1p-24f) throw runtime_error("CPU math test failed");
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") { std::fputs(usage, stdout); return 0; }
    @autoreleasepool {
        try {
            if (std::fesetround(FE_TONEAREST)) throw runtime_error("Cannot set rounding mode");
            checkMath();
            if (argc == 2 && std::string_view(argv[1]) == "--check-prompts") {
                auto prompts = readPrompts([NSFileHandle.fileHandleWithStandardInput readDataToEndOfFile]);
                std::printf("CPU math OK; %zu unique checkpoints, 16-token suffixes\n", prompts.size());
                return 0;
            }
            run(parse(argc, argv));
        } catch (const std::exception& e) { std::fprintf(stderr, "Error: %s\n", e.what()); return 1; }
    }
    return 0;
}

/*
Standalone CPU fixture recipe from repo root (stdout is the prompts JSON):
  awk '/^# make_10_diverse_prompts.py$/{p=1} /^\*\//{p=0} p' tools/research_v4/exp_gdn_mantissa_sweep.mm | \
    TIKTOKEN_CACHE_DIR='' .venv/bin/python -B - "$MODEL"

# make_10_diverse_prompts.py
import json, sys
from pathlib import Path
from tools.qwen4_chat_helper import load_encoding

tok, encoder = load_encoding(Path(sys.argv[1]))
rows = []
def add(name, domain, text):
    segments = encoder(tok).encode([dict(role='user', content=text)], add_generation_prompt=True, reasoning_effort='high')
    ids = [i for s in segments for i in tok.tokenize_segment(s.text, allow_special=s.allow_special)]
    rows.append(dict(id=name, domain=domain, tokens=ids[:-16], suffix_tokens=ids[-16:]))

tasks = json.loads(Path('evals/dev_hard_200.json').read_text())['tasks']
for domain, cats, sizes in [('math', ('aime','math500'), [1024,1024,4096]),
                            ('code', ('livecodebench','humaneval_plus'), [1024,4096,4096])]:
    # Use disjoint sets of complete train questions as context, never answers or validation tasks.
    pool = [(t['id'], t['messages'][0]['content']) for t in tasks if t['split']=='train' and t['category'] in cats]
    pool.sort(key=lambda pair: -len(tok.tokenize_segment(pair[1])))
    for size in sizes:
        name, query = pool.pop(0)
        context = 'Archive of related exercises for context only. Answer only the final problem.\n'
        for item in pool.copy():
            trial = context + '\n' + item[1] + '\n'
            if len(tok.tokenize_segment(trial + query)) <= size - 14:
                context = trial
                pool.remove(item)
        add(name, domain, context + '\nFinal problem:\n' + query)

for path, size in [('docs/TECHNICAL_REPORT.md',1024), ('docs/HF_MODEL_CARD.md',4096)]:
    text = Path(path).read_text()
    end = tok._enc.decode(tok.tokenize_segment(text)[:size-26], errors='ignore').rfind('\n')
    add(path, 'prose', text[:end] + '\n\nExplain the key engineering tradeoffs and distinguish measurements from claims.')

for seed, depth, label, name, field in [(17,125,'Record','Raven','validation key'), (43,390,'Parcel','Cedar','tracking number')]:
    lines = [f'{label} {seed}-{i:03}: {field} {(7919*i+seed)%1000000:06}.' for i in range(511)]
    lines[depth] = f'{label} {name}-{seed}: {field} {983741-seed:06}.'
    add(f'needle-{seed}', 'longctx', '\n'.join(lines) + f'\nWhat is the {field} for {name}-{seed}?')
print(json.dumps(rows))
*/
