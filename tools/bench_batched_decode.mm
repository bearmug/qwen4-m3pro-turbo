// Build: cmake --build build --target bench_batched_decode
// Run with an idle GPU: build/bench_batched_decode --model <dir> --json <out.json>
// The model's chat tokenizer is used (Python with tiktoken; override with --python).
#import <Foundation/Foundation.h>

#include "engine.h"
#include "tokenizer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <sys/sysctl.h>

namespace {
using qwen4::Qwen4Engine;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<int32_t>;
constexpr uint32_t kLanes = 8, kCapacity = 4608, kParitySteps = 256, kSteps = 64, kWarmSteps = 8, kRuns = 5;
constexpr std::array<uint32_t, 2> kLengths{256, 4096};
constexpr double kMiB = 1024.0 * 1024.0;
using Prompts = std::array<Tokens, kLanes>;

const char* env_or(const char* key, const char* fallback) {
    const char* v = std::getenv(key);
    return v && *v ? v : fallback;
}

void check(bool ok, std::string_view where, const std::string& err) {
    if (!ok) throw std::runtime_error(std::string(where) + ": " + err);
}

void json_string(std::ostream& out, std::string_view s) {
    out << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
        else if (c < 32) {
            constexpr char hex[] = "0123456789abcdef";
            out << "\\u00" << hex[c >> 4] << hex[c & 15];
        } else out << static_cast<char>(c);
    }
    out << '"';
}

void json_number(std::ostream& out, double x) {
    if (std::isfinite(x)) out << x;
    else out << "null";
}

std::string read_text(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("could not read " + path);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

Prompts tokenize_prompts(const std::string& model, const std::string& python) {
    // Real document text and distinct user tasks, not synthetic token IDs or repeated padding IDs.
    const std::string root = QWEN4_SOURCE_DIR;
    const std::array docs{read_text(root + "/README.md"), read_text(root + "/docs/TECHNICAL_REPORT.md"),
                          read_text(root + "/docs/HF_MODEL_CARD.md")};
    constexpr std::array tasks{
        "Explain the architecture to an engineer who is familiar with transformers but new to this model.",
        "Draft a reproducibility checklist for a colleague benchmarking a local inference runtime.",
        "Propose an experiment to tell whether generation is limited by memory bandwidth or arithmetic.",
        "Translate the main trade-offs into Spanish for a university hardware lab.",
        "Write a deployment guide for a laptop user who cares about memory use and time to first token.",
        "Compare the evidence for long-context accuracy with the evidence for short-prompt speed.",
        "Explain how to interpret a speculative decoding acceptance rate, with a worked example.",
        "Write a skeptical peer review of the performance claims and suggest three follow-up tests."
    };
    qwen4::ChatTokenizerBridge bridge;
    std::string err;
    check(bridge.start(python, root + "/tools/qwen4_chat_helper.py", model, &err), "start tokenizer", err);
    check(bridge.wait_ready(&err), "tokenizer ready (install tiktoken in --python's environment)", err);
    Prompts prompts;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        std::string text = "Use the following source material as context.\n\n";
        for (size_t d = 0; d < docs.size(); ++d) text += docs[(d + lane) % docs.size()] + "\n\n";
        text += "Task: ";
        text += tasks[lane];
        std::ostringstream req;
        req << "{\"messages\":[{\"role\":\"user\",\"content\":";
        json_string(req, text);
        req << "}],\"reasoning_effort\":\"low\"}";
        size_t boundary = 0;
        bool thinking = false;
        check(bridge.encode_chat(req.str(), &prompts[lane], &boundary, &thinking, &err), "tokenize prompt", err);
        if (prompts[lane].size() < kLengths.back()) throw std::runtime_error("tokenized document is too short");
    }
    return prompts;
}

Prompts for_context(const Prompts& full, uint32_t length) {
    Prompts out;
    constexpr uint32_t keep_header = 32;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        // Trim the middle of the document context, keeping the chat header and actual task + generation marker.
        const auto& src = full[lane];
        auto& dst = out[lane];
        dst.assign(src.begin(), src.begin() + keep_header);
        dst.insert(dst.end(), src.end() - (length - keep_header), src.end());
        for (uint32_t earlier = 0; earlier < lane; ++earlier)
            if (out[earlier] == dst) throw std::runtime_error("duplicate prompt IDs at L=" + std::to_string(length));
    }
    return out;
}

struct Reference {
    Tokens tokens;  // [prefill argmax, 256 decode argmaxes]
    std::vector<float> prefill_logits;
};
using References = std::array<Reference, kLanes>;

int32_t prefill_one(Qwen4Engine& engine, const Tokens& ids, std::string& err) {
    int32_t tok;
    engine.reset_cache();
    check(engine.prefill(ids.data(), ids.size(), &tok, nullptr, &err), "prefill B1", err);
    return tok;
}

References references(Qwen4Engine& engine, const Prompts& prompts) {
    References refs;
    std::string err;
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        auto& ref = refs[lane];
        ref.tokens.resize(kParitySteps + 1);
        ref.tokens[0] = prefill_one(engine, prompts[lane], err);
        const auto* logits = engine.last_logits();
        ref.prefill_logits.assign(logits, logits + engine.vocab_size());
        for (uint32_t s = 0; s < kParitySteps; ++s) {
            @autoreleasepool {
                check(engine.decode_one(ref.tokens[s], &ref.tokens[s + 1], nullptr, &err), "reference decode", err);
            }
        }
        std::printf("reference L=%zu lane=%u complete\n", prompts[lane].size(), lane);
    }
    return refs;
}

struct Mismatch {
    uint32_t lane, row;
    int step;  // -1 = prefill; otherwise zero-based decode step
    int32_t expected, actual;
    float batch_at_expected, batch_at_actual, ref_at_expected, ref_at_actual;
    int32_t first_different_logit = -1;  // prefill-only bit comparison
    float batch_at_first_diff = 0, ref_at_first_diff = 0;
};

struct Parity {
    uint32_t length, width;
    bool reversed;
    uint32_t compared = 0, token_mismatches = 0, prefill_logit_mismatches = 0;
    std::vector<Mismatch> diagnostics;
};

bool valid_id(int32_t id, size_t vocab) { return id >= 0 && static_cast<size_t>(id) < vocab; }
float get_logit(const float* logits, int32_t id, size_t vocab) {
    return logits && valid_id(id, vocab) ? logits[id] : NAN;
}

Parity parity(Qwen4Engine& engine, const Prompts& prompts, const References& refs, uint32_t B, bool reverse) {
    Parity result{static_cast<uint32_t>(prompts[0].size()), B, reverse, 0, 0, 0, {}};
    const size_t vocab = engine.vocab_size();
    std::string err;
    Tokens input(B), output;
    std::vector<float> prefill_logits;
    std::vector<uint32_t> lanes(B);
    for (uint32_t base = 0; base < kLanes; base += B) {
        std::iota(lanes.begin(), lanes.end(), base);
        if (reverse) std::reverse(lanes.begin(), lanes.end());
        for (uint32_t row = 0; row < B; ++row) {
            const uint32_t lane = lanes[row];
            const auto& ref = refs[lane];
            int32_t tok;
            check(engine.prefill_batch_slot(lane, prompts[lane], &tok, &prefill_logits, &err), "prefill slot", err);
            const auto diff = std::mismatch(prefill_logits.begin(), prefill_logits.end(), ref.prefill_logits.begin(),
                                            [](float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); });
            const bool logits_differ = diff.first != prefill_logits.end();
            ++result.compared;
            result.token_mismatches += tok != ref.tokens[0];
            result.prefill_logit_mismatches += logits_differ;
            if (tok != ref.tokens[0] || logits_differ) {
                const int32_t expected = ref.tokens[0];
                Mismatch m{lane, row, -1, expected, tok, get_logit(prefill_logits.data(), expected, vocab),
                           get_logit(prefill_logits.data(), tok, vocab), get_logit(ref.prefill_logits.data(), expected, vocab),
                           get_logit(ref.prefill_logits.data(), tok, vocab)};
                if (logits_differ) {
                    m.first_different_logit = static_cast<int32_t>(diff.first - prefill_logits.begin());
                    m.batch_at_first_diff = *diff.first;
                    m.ref_at_first_diff = *diff.second;
                }
                result.diagnostics.push_back(m);
            }
        }
        for (uint32_t step = 0; step < kParitySteps; ++step) {
            @autoreleasepool {
                // Match free-running greedy until any mismatch. Feed the reference token thereafter
                // so further logit comparisons are still at the same token prefix, not cascaded errors.
                for (uint32_t row = 0; row < B; ++row) input[row] = refs[lanes[row]].tokens[step];
                check(engine.decode_batch_step(lanes, input, output, &err), "batched parity decode", err);
                result.compared += B;
                for (uint32_t row = 0; row < B; ++row) {
                    const uint32_t lane = lanes[row];
                    const int32_t expected = refs[lane].tokens[step + 1], actual = output[row];
                    if (actual == expected) continue;
                    const float* logits = engine.last_batch_logits(row);
                    ++result.token_mismatches;
                    result.diagnostics.push_back({lane, row, static_cast<int>(step), expected, actual,
                                                  get_logit(logits, expected, vocab), get_logit(logits, actual, vocab), NAN, NAN});
                }
            }
        }
    }

    // Replay only failing lanes, collecting the two reference logits for every mismatch without
    // keeping ~2 GiB of full-vocabulary reference logits or doing any extra GPU work on a pass.
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
        std::vector<Mismatch*> pending;
        for (auto& m : result.diagnostics)
            if (m.lane == lane && m.step >= 0) pending.push_back(&m);
        if (pending.empty()) continue;
        prefill_one(engine, prompts[lane], err);
        int step = -1;
        for (auto* m : pending) {
            while (step < m->step) {
                @autoreleasepool {
                    ++step;
                    check(engine.decode_one(refs[lane].tokens[step], nullptr, nullptr, &err), "replay reference", err);
                }
            }
            const float* logits = engine.last_logits();
            m->ref_at_expected = get_logit(logits, m->expected, vocab);
            m->ref_at_actual = get_logit(logits, m->actual, vocab);
        }
    }
    for (const auto& m : result.diagnostics) {
        std::fprintf(stderr, "L=%u B=%u reversed=%d lane=%u row=%u step=%d expected=%d actual=%d "
                     "ref_logits=(%.9g,%.9g) batch_logits=(%.9g,%.9g) deltas_batch_minus_ref=(%.9g,%.9g)\n",
                     result.length, B, reverse, m.lane, m.row, m.step, m.expected, m.actual, m.ref_at_expected,
                     m.ref_at_actual, m.batch_at_expected, m.batch_at_actual,
                     double(m.batch_at_expected) - m.ref_at_expected, double(m.batch_at_actual) - m.ref_at_actual);
        if (m.first_different_logit >= 0)
            std::fprintf(stderr, "  first differing prefill logit: id=%d ref=%.9g batch=%.9g delta=%.9g\n",
                         m.first_different_logit, m.ref_at_first_diff, m.batch_at_first_diff,
                         double(m.batch_at_first_diff) - m.ref_at_first_diff);
    }
    std::printf("parity L=%u B=%u reversed=%d: %u/%u token mismatches, %u non-bit-exact prefills\n",
                result.length, B, reverse, result.token_mismatches, result.compared, result.prefill_logit_mismatches);
    return result;
}

struct Memory {
    size_t rss, footprint, metal;
};
Memory memory(const Qwen4Engine& engine) {
    return {engine.rss_bytes(), engine.phys_footprint_bytes(), engine.metal_allocated_bytes()};
}

struct Perf {
    uint32_t length, width;
    bool batch_api;
    double step_ms, aggregate_tps, per_lane_tps, speedup;
    double ple_gather_ms, cpu_encode_ms, stateful_encode_ms, stateful_dispatches, submit_wait_ms;
    Memory mem;
};

template <class T> T median(std::array<T, kRuns> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[kRuns / 2];
}

Perf benchmark(Qwen4Engine& engine, const Prompts& prompts, uint32_t B, bool batch_api, double baseline) {
    std::string err;
    std::vector<uint32_t> lanes(B);
    std::iota(lanes.begin(), lanes.end(), 0);
    Tokens input(B), output(B);
    auto prepare = [&] {
        @autoreleasepool {
            if (!batch_api) input[0] = prefill_one(engine, prompts[0], err);
            else for (uint32_t lane : lanes)
                check(engine.prefill_batch_slot(lane, prompts[lane], &input[lane], nullptr, &err), "warm slot", err);
        }
    };
    auto decode = [&](uint32_t steps, Qwen4Engine::BatchStepTiming* totals) {
        for (uint32_t s = 0; s < steps; ++s) {
            @autoreleasepool {
                Qwen4Engine::BatchStepTiming timing;
                if (batch_api) {
                    check(engine.decode_batch_step(lanes, input, output, &err, totals ? &timing : nullptr), "timed batch", err);
                    if (totals) {
                        totals->ple_gather_ms += timing.ple_gather_ms;
                        totals->encode_ms += timing.encode_ms;
                        totals->stateful_encode_ms += timing.stateful_encode_ms;
                        totals->stateful_dispatches += timing.stateful_dispatches;
                        totals->submit_wait_ms += timing.submit_wait_ms;
                    }
                } else check(engine.decode_one(input[0], &output[0], nullptr, &err), "timed B1", err);
                input.swap(output);
            }
        }
    };
    prepare();
    decode(kWarmSteps, nullptr);
    std::array<double, kRuns> step_ms{}, ple{}, encode{}, stateful{}, dispatches{}, wait{};
    std::array<size_t, kRuns> rss{}, footprint{}, metal{};
    for (uint32_t run = 0; run < kRuns; ++run) {
        prepare();  // Every timed run starts at exactly L, not L + warmup tokens.
        Qwen4Engine::BatchStepTiming totals{};
        const auto t0 = Clock::now();
        decode(kSteps, batch_api ? &totals : nullptr);
        step_ms[run] = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / kSteps;
        ple[run] = totals.ple_gather_ms / kSteps;
        encode[run] = totals.encode_ms / kSteps;
        stateful[run] = totals.stateful_encode_ms / kSteps;
        dispatches[run] = double(totals.stateful_dispatches) / kSteps;
        wait[run] = totals.submit_wait_ms / kSteps;
        const auto mem = memory(engine);
        rss[run] = mem.rss;
        footprint[run] = mem.footprint;
        metal[run] = mem.metal;
    }
    const double ms = median(step_ms), per_lane = 1000.0 / ms, aggregate = per_lane * B;
    Perf p{static_cast<uint32_t>(prompts[0].size()), B, batch_api, ms, aggregate, per_lane,
           baseline > 0 ? aggregate / baseline : 1.0, median(ple), median(encode), median(stateful),
           median(dispatches), median(wait), {median(rss), median(footprint), median(metal)}};
    std::printf("L=%u B=%u %-10s %8.2f tok/s aggregate %7.2f tok/s/lane %7.2f ms/step %5.2fx vs decode_one "
                "RSS %.1f MiB Metal %.1f MiB footprint %.1f MiB\n",
                p.length, B, batch_api ? "batch" : "decode_one", p.aggregate_tps, p.per_lane_tps, p.step_ms, p.speedup,
                p.mem.rss / kMiB, p.mem.metal / kMiB, p.mem.footprint / kMiB);
    if (batch_api)
        std::printf("  CPU PLE %.3f ms | encode %.3f ms (%.3f ms in %.2f lane-state dispatches) | submit+wait %.3f ms\n",
                    p.ple_gather_ms, p.cpu_encode_ms, p.stateful_encode_ms, p.stateful_dispatches, p.submit_wait_ms);
    return p;
}

std::string chip_name() {
    char buf[128]{};
    size_t size = sizeof(buf);
    if (sysctlbyname("machdep.cpu.brand_string", buf, &size, nullptr, 0) != 0) return "unknown";
    return buf;
}

void json_memory(std::ostream& out, const Memory& m) {
    out << "{\"rss_bytes\":" << m.rss << ",\"phys_footprint_bytes\":" << m.footprint << ",\"metal_bytes\":" << m.metal << '}';
}

void write_json(const std::string& path, const std::string& model, bool kv_q8, const char* verdict, Memory legacy, Memory slots,
                const std::vector<Parity>& parity_results, const std::vector<Perf>& perf_results) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << std::setprecision(17) << "{\n  \"model\":";
    json_string(out, model);
    out << ",\n  \"chip\":";
    json_string(out, chip_name());
    out << ",\n  \"verdict\":\"" << verdict << "\",\"kv_q8\":" << (kv_q8 ? "true" : "false")
        << ",\"batch_capacity\":" << kCapacity << ",\"allocated_slots\":" << kLanes
        << ",\n  \"parity_steps\":" << kParitySteps << ",\"timed_steps\":" << kSteps << ",\"warmup_steps\":" << kWarmSteps
        << ",\"runs\":" << kRuns << ",\n  \"memory_before_slots\":";
    json_memory(out, legacy);
    out << ",\n  \"memory_after_slots\":";
    json_memory(out, slots);
    out << ",\n  \"parity\":[";
    const char* sep = "";
    for (const auto& p : parity_results) {
        out << sep << "\n    {\"context\":" << p.length << ",\"batch\":" << p.width
            << ",\"reversed\":" << (p.reversed ? "true" : "false") << ",\"tokens_compared\":" << p.compared
            << ",\"token_mismatches\":" << p.token_mismatches << ",\"prefill_logit_mismatches\":" << p.prefill_logit_mismatches
            << ",\"diagnostics\":[";
        sep = ",";
        const char* diag_sep = "";
        for (const auto& m : p.diagnostics) {
            out << diag_sep << "\n      {\"lane\":" << m.lane << ",\"row\":" << m.row << ",\"step\":" << m.step
                << ",\"expected\":" << m.expected << ",\"actual\":" << m.actual << ",\"reference_logits\":[";
            json_number(out, m.ref_at_expected); out << ','; json_number(out, m.ref_at_actual);
            out << "],\"batch_logits\":[";
            json_number(out, m.batch_at_expected); out << ','; json_number(out, m.batch_at_actual);
            out << "],\"batch_minus_reference\":[";
            json_number(out, double(m.batch_at_expected) - m.ref_at_expected); out << ',';
            json_number(out, double(m.batch_at_actual) - m.ref_at_actual); out << ']';
            if (m.first_different_logit >= 0) {
                out << ",\"first_different_logit\":" << m.first_different_logit << ",\"prefill_reference\":";
                json_number(out, m.ref_at_first_diff); out << ",\"prefill_batch\":"; json_number(out, m.batch_at_first_diff);
            }
            out << '}';
            diag_sep = ",";
        }
        out << "]}";
    }
    out << "\n  ],\n  \"throughput\":[";
    sep = "";
    for (const auto& p : perf_results) {
        out << sep << "\n    {\"context\":" << p.length << ",\"batch\":" << p.width
            << ",\"api\":\"" << (p.batch_api ? "decode_batch_step" : "decode_one")
            << "\",\"aggregate_tok_s\":" << p.aggregate_tps << ",\"per_lane_tok_s\":" << p.per_lane_tps
            << ",\"step_ms\":" << p.step_ms << ",\"speedup_vs_decode_one\":" << p.speedup;
        if (p.batch_api)
            out << ",\"ple_gather_ms_per_step\":" << p.ple_gather_ms << ",\"cpu_encode_ms_per_step\":" << p.cpu_encode_ms
                << ",\"cpu_stateful_encode_ms_per_step\":" << p.stateful_encode_ms
                << ",\"stateful_dispatches_per_step\":" << p.stateful_dispatches << ",\"host_submit_wait_ms_per_step\":" << p.submit_wait_ms;
        out << ",\"memory\":";
        json_memory(out, p.mem);
        out << '}';
        sep = ",";
    }
    out << "\n  ]\n}\n";
    out.close();
}

int run(int argc, char** argv) {
    std::string model = env_or("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp");
    std::string python = env_or("QWEN4_PYTHON", "python3"), json;
    bool only_l4096 = false, only_l256 = false, skip_parity = false, skip_perf = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view opt = argv[i];
        if (opt == "--help" || opt == "-h") {
            std::puts("Usage: bench_batched_decode [--model <dir>] [--json <out.json>] [--python <path>]"
                      " [--only-l4096] [--only-l256] [--skip-parity] [--skip-perf]");
            return 0;
        }
        if (opt == "--only-l4096") { only_l4096 = true; continue; }
        if (opt == "--only-l256") { only_l256 = true; continue; }
        if (opt == "--skip-parity") { skip_parity = true; continue; }
        if (opt == "--skip-perf") { skip_perf = true; continue; }
        if (i + 1 >= argc) throw std::runtime_error("missing argument for " + std::string(opt));
        if (opt == "--model") model = argv[++i];
        else if (opt == "--json") json = argv[++i];
        else if (opt == "--python") python = argv[++i];
        else throw std::runtime_error("unknown option: " + std::string(opt));
    }
    if (*env_or("QWEN4_DFLASH_DIR", "")) throw std::runtime_error("unset QWEN4_DFLASH_DIR for a non-speculative baseline");
    const auto full = tokenize_prompts(model, python);
    Qwen4Engine engine;
    std::string err;
    check(engine.init(model, QWEN4_SHADERS_DIR, kCapacity, &err), "engine init", err);
    const Memory legacy = memory(engine);
    check(engine.init_batch_slots(kLanes, kCapacity, &err), "batch slot init", err);
    const Memory slots = memory(engine);
    std::printf("%s | %s KV | %u slots x %u tokens | Metal before/after slots: %.1f/%.1f MiB\n",
                chip_name().c_str(), engine.kv_q8() ? "Q8" : "FP16", kLanes, kCapacity, legacy.metal / kMiB, slots.metal / kMiB);
    std::puts("All throughput runs share the same 8-slot allocation. Timings are host wall time; submit+wait is not GPU-only.");
    std::vector<Parity> parity_results;
    std::vector<Perf> perf_results;
    bool go = true;
    for (uint32_t L : kLengths) {
        if (only_l4096 && L != 4096) continue;
        if (only_l256 && L != 256) continue;
        const auto prompts = for_context(full, L);
        if (!skip_parity) {
            const auto refs = references(engine, prompts);
            for (uint32_t B : {4u, 8u}) {
                for (bool reverse : {false, true}) {
                    auto p = parity(engine, prompts, refs, B, reverse);
                    go &= p.token_mismatches == 0 && p.prefill_logit_mismatches == 0;
                    parity_results.push_back(std::move(p));
                }
            }
        }
        if (!skip_perf) {
            perf_results.push_back(benchmark(engine, prompts, 1, false, 0));
            const double baseline = perf_results.back().aggregate_tps;
            for (uint32_t B : {1u, 2u, 4u, 8u}) {
                const auto p = benchmark(engine, prompts, B, true, baseline);
                if (B == 4) go &= p.speedup >= 2.0;
                if (B == 8) go &= p.speedup >= 3.0;
                perf_results.push_back(p);
            }
        }
    }
    const bool targeted = only_l4096 || only_l256 || skip_parity || skip_perf;
    const char* verdict = targeted ? (go ? "PASS" : "FAIL") : (go ? "GO" : "KILL");
    if (targeted)
        std::printf("%s (targeted run: %s, parity %s)\n", verdict,
                    only_l4096 ? "L=4096 only" : "both lengths", skip_parity ? "skipped" : "checked");
    else
        std::printf("%s (requires exact token parity, bit-exact prefills, B4 >= 2x and B8 >= 3x vs decode_one at both lengths)\n",
                    verdict);
    if (!json.empty()) write_json(json, model, engine.kv_q8(), verdict, legacy, slots, parity_results, perf_results);
    return go ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        try {
            return run(argc, argv);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "bench_batched_decode: %s\n", e.what());
            return 2;
        }
    }
}
