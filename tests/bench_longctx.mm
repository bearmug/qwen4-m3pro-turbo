// bench_longctx.mm - long-context (128K-160K+) speed benchmark + needle-in-a-haystack driver.
//   bench_longctx [--ctx N] [--model DIR] [--mtp-override PATH] [--decode N] [--kv-q8]
//                 (--synthetic LEN | --prompt-json FILE.jsonl)
// Synthetic mode prints one "RESULT" line + key=value lines. JSONL mode (one object per line:
// {"id": "...", "prompt_ids": [...], "needle": "...", "max_new": 64}) prefills each prompt via
// prefill_with_mtp, decodes greedily (temp 0) via decode_speculative_ex and prints the generated token ids so an
// external driver can detokenize and check the needle. multi-chunk prefill is handled inside prefill_with_mtp
// (chunks of pf_chunk_override rows; 512 when max_seq >= 65536).
#import <Foundation/Foundation.h>

#include <sys/resource.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../src/engine.h"
#include "test_paths.h"

using namespace qwen4;

static const char* kDefaultModel = qwen4::test_model_dir();

static double peak_rss_mib() {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);  // macOS: bytes
}

static double swap_used_mib() {
    struct xsw_usage sw;
    size_t sz = sizeof(sw);
    if (sysctlbyname("vm.swapusage", &sw, &sz, nullptr, 0) != 0) return -1.0;
    return static_cast<double>(sw.xsu_used) / (1024.0 * 1024.0);
}

// Approximate KV / indexer cache allocation: 10 QSA layers + the MTP head, FP16 K/V (2 heads x 256), FP16 ikc/bkeys.
// With --kv-q8 the 10 trunk QSA layers store int8 K/V + FP16 per-64-group scales (1056 B/tok vs 2048); the MTP head
// cache stays FP16.
static bool g_kv_q8 = false;
static double kv_alloc_mib(uint32_t S) {
    const double idx = double(S) * 128 * 2 + (double(S) / 4 + 1) * 128 * 2 + double(S) * 4;
    const double kv_fp16 = 2.0 * S * 256 * 2 * 2;
    const double kv_q8 = 2.0 * S * 256 * 2 * 1 + 2.0 * S * 4 * 2 * 2;
    return (10.0 * ((g_kv_q8 ? kv_q8 : kv_fp16) + idx) + (kv_fp16 + idx)) / (1024.0 * 1024.0);
}

static std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            o += ' ';
        } else {
            o += c;
        }
    }
    return o;
}

struct Job {
    std::string id, needle;
    std::vector<int32_t> ids;
    uint32_t max_new = 64;
};

// Minimal field extraction for the fixed JSONL schema (no nested objects).
static size_t find_key(const std::string& line, const char* key) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t p = line.find(pat);
    if (p == std::string::npos) return p;
    p = line.find(':', p + pat.size());
    return p == std::string::npos ? p : p + 1;
}

static std::string parse_string(const std::string& line, const char* key) {
    size_t p = find_key(line, key);
    if (p == std::string::npos) return "";
    p = line.find('"', p);
    if (p == std::string::npos) return "";
    std::string out;
    for (++p; p < line.size() && line[p] != '"'; ++p) {
        if (line[p] == '\\' && p + 1 < line.size()) {
            ++p;
            switch (line[p]) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'u':
                    out += '?';
                    p = std::min(line.size() - 1, p + 4);
                    break;
                default: out += line[p]; break;
            }
        } else {
            out += line[p];
        }
    }
    return out;
}

static bool parse_job(const std::string& line, Job* j) {
    j->id = parse_string(line, "id");
    j->needle = parse_string(line, "needle");
    size_t p = find_key(line, "max_new");
    if (p != std::string::npos) {
        const long v = std::strtol(line.c_str() + p, nullptr, 10);
        if (v > 0) j->max_new = static_cast<uint32_t>(v);
    }
    p = find_key(line, "prompt_ids");
    if (p == std::string::npos) return false;
    p = line.find('[', p);
    if (p == std::string::npos) return false;
    ++p;
    j->ids.clear();
    const char* s = line.c_str();
    while (p < line.size()) {
        while (p < line.size() && (s[p] == ' ' || s[p] == ',')) ++p;
        if (p >= line.size() || s[p] == ']') break;
        char* end = nullptr;
        const long v = std::strtol(s + p, &end, 10);
        if (end == s + p) return false;
        j->ids.push_back(static_cast<int32_t>(v));
        p = static_cast<size_t>(end - s);
    }
    return !j->ids.empty();
}

static std::vector<int32_t> synthetic_ids(size_t len) {
    // Repeating-but-not-degenerate: a 4096-token pseudo-random "document" whose tokens drift each repetition.
    std::vector<int32_t> v(len);
    for (size_t i = 0; i < len; ++i) {
        uint32_t x = static_cast<uint32_t>(i % 4096) * 2654435761u;
        x ^= x >> 15;
        x *= 0x85EBCA6Bu;
        x ^= x >> 13;
        x += static_cast<uint32_t>(i / 4096) * 131u;
        v[i] = 1000 + static_cast<int32_t>(x % 8001u);
    }
    return v;
}

struct RunOut {
    double prefill_ms = 0, decode_s = 0, accept_pct = 0;
    std::vector<int32_t> toks;
    int32_t first = -1;
    bool ok = false;
};

static bool run_one(Qwen4Engine& eng, const std::vector<int32_t>& ids, uint32_t max_new, RunOut* r, std::string* err) {
    eng.reset_cache();
    int32_t first = -1;
    double ms = 0.0;
    if (!eng.prefill_with_mtp(ids.data(), ids.size(), &first, &ms, err)) return false;
    r->prefill_ms = ms;
    r->first = first;
    SamplingParams greedy;  // temperature 0
    std::mt19937_64 rng(0);
    SpecStats st;
    const auto t0 = std::chrono::steady_clock::now();
    if (!eng.decode_speculative_ex(first, max_new, greedy, rng, &r->toks, &st, err, false)) return false;
    r->decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    r->accept_pct = st.drafts_proposed ? 100.0 * st.drafts_accepted / st.drafts_proposed : 0.0;
    r->ok = true;
    return true;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        uint32_t ctx = 131072;
        uint32_t decode = 64;
        long synth = 0;
        std::string model = kDefaultModel, prompt_json, mtp_override;
        for (int i = 1; i < argc; ++i) {
            auto need = [&](const char* f) -> const char* {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "missing value for %s\n", f);
                    std::exit(2);
                }
                return argv[++i];
            };
            if (!std::strcmp(argv[i], "--ctx")) ctx = static_cast<uint32_t>(std::strtoul(need("--ctx"), nullptr, 10));
            else if (!std::strcmp(argv[i], "--decode")) decode = static_cast<uint32_t>(std::strtoul(need("--decode"), nullptr, 10));
            else if (!std::strcmp(argv[i], "--synthetic")) synth = std::strtol(need("--synthetic"), nullptr, 10);
            else if (!std::strcmp(argv[i], "--prompt-json")) prompt_json = need("--prompt-json");
            else if (!std::strcmp(argv[i], "--model")) model = need("--model");
            else if (!std::strcmp(argv[i], "--mtp-override")) mtp_override = need("--mtp-override");
            else if (!std::strcmp(argv[i], "--kv-q8")) g_kv_q8 = true;
            else {
                std::fprintf(stderr, "unknown flag %s\n", argv[i]);
                return 2;
            }
        }
        ctx = (ctx + 3u) & ~3u;
        if (prompt_json.empty() && synth <= 0) synth = std::min<long>(ctx / 2, 8192);
        if (!mtp_override.empty()) setenv("QWEN4_MTP_OVERRIDE", mtp_override.c_str(), 1);
        if (g_kv_q8) setenv("QWEN4_KV_Q8", "1", 1);

        std::string err;
        Qwen4Engine eng;
        const auto tl0 = std::chrono::steady_clock::now();
        if (!eng.init(model, std::string(QWEN4_SHADERS_DIR), ctx, &err)) {
            std::printf("init failed: %s\n", err.c_str());
            return 1;
        }
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        g_kv_q8 = eng.kv_q8();  // also honors QWEN4_KV_Q8=1 from the environment
        std::printf("ctx=%u load_s=%.2f kv_alloc_mib=%.1f rss_after_load_mib=%.1f swap_mib=%.1f\n", ctx, load_s,
                    kv_alloc_mib(ctx), Qwen4Engine::rss_mib(), swap_used_mib());

        std::vector<Job> jobs;
        if (!prompt_json.empty()) {
            std::ifstream f(prompt_json);
            if (!f) {
                std::printf("cannot open %s\n", prompt_json.c_str());
                return 1;
            }
            std::string line;
            while (std::getline(f, line)) {
                if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
                Job j;
                if (!parse_job(line, &j)) {
                    std::printf("bad JSONL line (id=%s)\n", parse_string(line, "id").c_str());
                    return 1;
                }
                jobs.push_back(std::move(j));
            }
        } else {
            Job j;
            j.id = "synthetic";
            j.ids = synthetic_ids(static_cast<size_t>(synth));
            j.max_new = decode;
            jobs.push_back(std::move(j));
        }

        int rc = 0;
        for (const Job& j : jobs) {
            if (j.ids.size() + j.max_new + 8 > ctx) {
                std::printf("job %s: prompt %zu + max_new %u exceeds --ctx %u\n", j.id.c_str(), j.ids.size(),
                            j.max_new, ctx);
                rc = 1;
                continue;
            }
            RunOut r;
            if (!run_one(eng, j.ids, j.max_new, &r, &err)) {
                std::printf("job %s failed: %s\n", j.id.c_str(), err.c_str());
                rc = 1;
                continue;
            }
            const double pf_tps = r.prefill_ms > 0 ? j.ids.size() / (r.prefill_ms / 1000.0) : 0.0;
            const double dec_tps = r.decode_s > 0 ? r.toks.size() / r.decode_s : 0.0;
            std::printf(
                "id=%s prompt_tokens=%zu load_s=%.2f kv_alloc_mib=%.1f prefill_tok_s=%.1f ttft_s=%.3f "
                "decode_tok_s=%.2f mtp_accept_pct=%.1f peak_rss_mib=%.1f swap_mib=%.1f first_token=%d\n",
                j.id.c_str(), j.ids.size(), load_s, kv_alloc_mib(ctx), pf_tps, r.prefill_ms / 1000.0, dec_tps,
                r.accept_pct, peak_rss_mib(), swap_used_mib(), r.first);
            std::string gen = "[" + std::to_string(r.first);
            for (int32_t t : r.toks) gen += "," + std::to_string(t);
            gen += "]";
            std::printf("{\"id\": \"%s\", \"needle\": \"%s\", \"generated_ids\": %s}\n", json_escape(j.id).c_str(),
                        json_escape(j.needle).c_str(), gen.c_str());
            std::fflush(stdout);
        }
        return rc;
    }
}
