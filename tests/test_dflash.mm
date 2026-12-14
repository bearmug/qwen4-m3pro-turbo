// test_dflash.mm - Parity, prefix-cache, sampling, and warm speed validation for --dflash (DFlash2).
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/engine.h"
#include "npy_reader.h"
#include "test_paths.h"

using namespace qwen4;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            ++g_fail;                                                     \
            std::printf("FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
            std::printf(__VA_ARGS__);                                     \
            std::printf("\n");                                            \
        }                                                                 \
    } while (0)

bool load_ids(const std::string& path, std::vector<int32_t>* out, std::string* err) {
    NpyArray a;
    if (!load_npy_file(path, &a, err)) return false;
    const size_t n = a.numel();
    out->resize(n);
    if (a.descr == "<i4" || a.descr == "i4") {
        std::memcpy(out->data(), a.raw.data(), n * 4);
    } else if (a.descr == "<i8" || a.descr == "i8") {
        for (size_t i = 0; i < n; ++i) {
            int64_t v = 0;
            std::memcpy(&v, a.raw.data() + i * 8, 8);
            (*out)[i] = static_cast<int32_t>(v);
        }
    } else {
        if (err) *err = "unsupported id dtype " + a.descr;
        return false;
    }
    return true;
}

bool run_baseline(Qwen4Engine& eng, const std::vector<int32_t>& ids, int n, std::vector<int32_t>* got) {
    std::string err;
    eng.reset_cache();
    got->assign(static_cast<size_t>(n), -1);
    int32_t tok = -1;
    double ms = 0.0;
    if (!eng.prefill(ids.data(), ids.size(), &tok, &ms, &err)) {
        std::printf("  baseline prefill failed: %s\n", err.c_str());
        return false;
    }
    (*got)[0] = tok;
    for (int s = 1; s < n; ++s) {
        int32_t nx = -1;
        if (!eng.decode_one((*got)[static_cast<size_t>(s - 1)], &nx, &ms, &err)) {
            std::printf("  baseline decode_one(%d) failed: %s\n", s, err.c_str());
            return false;
        }
        (*got)[static_cast<size_t>(s)] = nx;
    }
    return true;
}

bool run_dflash(Qwen4Engine& eng, const std::vector<int32_t>& ids, uint32_t n, std::vector<int32_t>* got,
                SpecStats* st, double* prefill_ms) {
    std::string err;
    eng.reset_cache();
    int32_t first = -1;
    if (!eng.prefill_with_mtp(ids.data(), ids.size(), &first, prefill_ms, &err)) {
        std::printf("  dflash prefill_with_mtp failed: %s\n", err.c_str());
        return false;
    }
    std::vector<int32_t> rest;
    if (!eng.decode_speculative(first, n - 1u, &rest, st, &err, false)) {
        std::printf("  dflash decode_speculative failed: %s\n", err.c_str());
        return false;
    }
    got->clear();
    got->push_back(first);
    got->insert(got->end(), rest.begin(), rest.end());
    return true;
}

}  // namespace

int main() {
    @autoreleasepool {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        const char* env_df = std::getenv("QWEN4_DFLASH_DIR");
        if (!env_df || !env_df[0]) {
#ifdef QWEN4_SOURCE_DIR
            const std::string fallback = std::string(QWEN4_SOURCE_DIR) + "/artifacts/dflash2_qwen4";
#else
            const std::string fallback = "artifacts/dflash2_qwen4";
#endif
            ::setenv("QWEN4_DFLASH_DIR", fallback.c_str(), 1);
        }
        std::string err;
        Qwen4Engine eng;
        std::printf("loading engine with QWEN4_DFLASH_DIR=%s...\n", std::getenv("QWEN4_DFLASH_DIR"));
        if (!eng.init(test_model_dir(), QWEN4_SHADERS_DIR, 4096, &err)) {
            std::printf("FAIL init: %s\n", err.c_str());
            return 1;
        }
        std::printf("engine ready, RSS %.1f MiB\n", Qwen4Engine::rss_mib());

        const char* names[4] = {"short_smoke_01", "reason_1k_01", "code_1k_01", "tool_1k_01"};
        constexpr int kSteps = 64;
        int total_match = 0;
        std::vector<int32_t> prompt0, ref0;

        std::printf("== DFlash2 greedy parity vs M=1 baseline (%d steps/prompt)\n", kSteps);
        for (int p = 0; p < 4; ++p) {
            std::vector<int32_t> ids;
            const std::string path = std::string("./golden_ref/") + names[p] + "/prompt_ids.npy";
            if (!load_ids(path, &ids, &err)) {
                std::printf("FAIL load %s: %s\n", path.c_str(), err.c_str());
                return 1;
            }
            std::vector<int32_t> ref, got;
            SpecStats st;
            double pf_ms = 0.0;
            CHECK(run_baseline(eng, ids, kSteps, &ref), "baseline %s", names[p]);
            CHECK(run_dflash(eng, ids, kSteps, &got, &st, &pf_ms), "dflash %s", names[p]);
            int m = 0;
            while (m < kSteps && m < static_cast<int>(got.size()) && ref[m] == got[m]) ++m;
            total_match += m;
            if (p == 1) {
                prompt0 = ids;
                ref0 = ref;
            }
            const double accept_pct = st.drafts_proposed ? 100.0 * st.drafts_accepted / st.drafts_proposed : 0.0;
            const double tps = st.total_ms > 0.0 ? 1000.0 * st.tokens_emitted / st.total_ms : 0.0;
            std::printf("[%-14s] match=%2d/%d | %.1f tok/s | accept %.1f%% (%u/%u) | %.2f tok/rnd | "
                        "df %.2fms/rnd ver %.2fms/rnd | prefill %.1fms\n",
                        names[p], m, kSteps, tps, accept_pct, st.drafts_accepted, st.drafts_proposed,
                        st.rounds ? double(st.tokens_emitted) / st.rounds : 0.0,
                        st.rounds ? st.draft_ms / st.rounds : 0.0,
                        st.rounds ? st.verify_ms / st.rounds : 0.0, pf_ms);
            CHECK(m == kSteps, "%s parity mismatch at step %d", names[p], m);
        }
        std::printf("  exact greedy parity: %d/%d\n", total_match, 4 * kSteps);

        // 2. Prefix cache save -> reset -> restore -> tail prefill + DFlash decode parity.
        if (prompt0.size() > 32) {
            const size_t cut = prompt0.size() - 24;
            eng.reset_cache();
            int32_t f_pre = -1;
            CHECK(eng.prefill_with_mtp(prompt0.data(), cut, &f_pre, nullptr, &err), "prefix prefill: %s", err.c_str());
            CHECK(eng.save_prefix(prompt0.data(), cut, &err), "save_prefix: %s", err.c_str());
            eng.reset_cache();
            int32_t f_rest = -1;
            const size_t hit = eng.restore_prefix(prompt0.data(), prompt0.size(), &f_rest, &err);
            CHECK(hit == cut && f_rest == f_pre, "restore_prefix hit=%zu cut=%zu", hit, cut);
            int32_t f_tail = -1;
            CHECK(eng.prefill_with_mtp(prompt0.data() + cut, prompt0.size() - cut, &f_tail, nullptr, &err),
                  "tail prefill: %s", err.c_str());
            CHECK(f_tail == ref0[0], "tail first_tok=%d vs ref=%d", f_tail, ref0[0]);
            std::vector<int32_t> rest;
            SpecStats st_pc;
            CHECK(eng.decode_speculative(f_tail, 32, &rest, &st_pc, &err, false), "prefix-cached decode: %s",
                  err.c_str());
            int pm = 0;
            while (pm < 32 && pm < static_cast<int>(rest.size()) && rest[pm] == ref0[pm + 1]) ++pm;
            std::printf("[prefix_cache ] match=%d/32 | accept=%.1f%% (%u/%u)\n", pm,
                        st_pc.drafts_proposed ? 100.0 * st_pc.drafts_accepted / st_pc.drafts_proposed : 0.0,
                        st_pc.drafts_accepted, st_pc.drafts_proposed);
            CHECK(pm == 32, "prefix cache parity mismatch at %d", pm);
        }

        // 3. Seeded stochastic lossless rejection sampling (compact top-k <= 32 AND full distribution top_k=0).
        for (int32_t tk : {20, 0}) {
            eng.reset_cache();
            int32_t f_s = -1;
            CHECK(eng.prefill_with_mtp(prompt0.data(), prompt0.size(), &f_s, nullptr, &err), "stoch prefill");
            SamplingParams sp{0.8f, 0.95f, tk, 0.0f, 318u, true};
            std::mt19937_64 rng(sp.seed);
            std::vector<int32_t> stoks;
            SpecStats ss;
            CHECK(eng.decode_speculative_ex(f_s, 128, sp, rng, &stoks, &ss, &err, false), "stoch tk=%d: %s", tk,
                  err.c_str());
            CHECK(stoks.size() == 128 && ss.tokens_emitted == 128, "stoch emitted mismatch");
            const double tps = ss.total_ms > 0.0 ? 1000.0 * ss.tokens_emitted / ss.total_ms : 0.0;
            std::printf("[stoch tk=%2d   ] %.1f tok/s | accept %.1f%% (%u/%u) | df %.2fms/rnd\n", tk, tps,
                        ss.drafts_proposed ? 100.0 * ss.drafts_accepted / ss.drafts_proposed : 0.0,
                        ss.drafts_accepted, ss.drafts_proposed, ss.rounds ? ss.draft_ms / ss.rounds : 0.0);
        }

        // 4. Warm 256-token decode benchmark on reason_1k_01 and code_1k_01.
        std::printf("== Warm 256-token DFlash2 decode (1 warmup + 2 runs)\n");
        for (int pi : {2, 1}) {
            std::vector<int32_t> ids;
            const std::string path = std::string("./golden_ref/") + names[pi] + "/prompt_ids.npy";
            if (!load_ids(path, &ids, &err)) return 1;
            for (int r = -1; r < 2; ++r) {
                std::vector<int32_t> got;
                SpecStats st;
                double pf_ms = 0.0;
                CHECK(run_dflash(eng, ids, 257, &got, &st, &pf_ms), "warm %s", names[pi]);
                if (r >= 0) {
                    const double tps = st.total_ms > 0.0 ? 1000.0 * st.tokens_emitted / st.total_ms : 0.0;
                    const double acc = st.drafts_proposed ? 100.0 * st.drafts_accepted / st.drafts_proposed : 0.0;
                    std::printf("[%-14s run %d] %.2f tok/s | %.2f tok/rnd | accept %.1f%% | "
                                "df %.2fms/rnd ver %.2fms/rnd (total %.1f ms, RSS %.1f MiB)\n",
                                names[pi], r, tps, st.rounds ? double(st.tokens_emitted) / st.rounds : 0.0, acc,
                                st.rounds ? st.draft_ms / st.rounds : 0.0,
                                st.rounds ? st.verify_ms / st.rounds : 0.0, st.total_ms, Qwen4Engine::rss_mib());
                }
            }
        }

        std::printf("%s (%d failure%s)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail, g_fail == 1 ? "" : "s");
        return g_fail == 0 ? 0 : 1;
    }
}
