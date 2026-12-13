// bench_prefill.mm - fast 512-row chunked prefill benchmark + prefix-cache parity.
//   1. Cold + warm prefill of code_1k_01 / reason_1k_01: tok/s, total ms, prefill_last_logits cosine vs FP32 golden.
//   2. prefill_with_mtp on both prompts (tok/s, mtp offset sanity via decode_speculative smoke of 8 tokens).
//   3. save_prefix / restore_prefix: prefix = len-16, restore, prefill the remaining 16 tokens, compare against the
//      cold full prefill (token, argmax, cosine >= 0.99999, bit-exact info).
// Gates: prefill >= 600 tok/s, cos >= 0.9999, prefix restore parity, RSS < 2048 MiB.
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/resource.h>
#include <vector>

#include "../src/engine.h"
#include "npy_reader.h"
#include "test_paths.h"

using namespace qwen4;

static const char* kModelDir = qwen4::test_model_dir();
static const char* kRoot = qwen4::test_repo_root();

static constexpr double kMinPrefillTps = 600.0;
static constexpr double kMinShortCos = 0.9999;
static constexpr double kMinLongCos = 0.975;
static constexpr double kMinRestoreCos = 0.99999;
static constexpr double kMaxRssMiB = 2048.0;

static int g_fail = 0;
static void gate(bool pass, const char* what, const char* detail) {
    std::printf("  [%s] %s (%s)\n", pass ? "PASS" : "FAIL", what, detail);
    if (!pass) ++g_fail;
}

static bool load_ids(const std::string& path, std::vector<int32_t>* out, std::string* err) {
    NpyArray a;
    if (!load_npy_file(path, &a, err)) return false;
    const size_t n = a.numel();
    out->resize(n);
    if (a.descr == "<i4" || a.descr == "i4") {
        std::memcpy(out->data(), a.raw.data(), n * 4);
    } else if (a.descr == "<i8" || a.descr == "i8") {
        for (size_t i = 0; i < n; ++i) {
            int64_t v;
            std::memcpy(&v, a.raw.data() + i * 8, 8);
            (*out)[i] = static_cast<int32_t>(v);
        }
    } else {
        if (err) *err = "unsupported id dtype " + a.descr;
        return false;
    }
    return true;
}

static size_t argmax_of(const float* v, size_t n) {
    size_t b = 0;
    for (size_t i = 1; i < n; ++i)
        if (v[i] > v[b]) b = i;
    return b;
}

static double peak_rss_mib() {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);  // macOS: bytes
}

struct Prompt {
    std::string name;
    std::vector<int32_t> ids;
    std::vector<float> ref;  // FP32 prefill_last_logits
};

static bool load_prompt(const char* name, Prompt* p) {
    std::string err;
    p->name = name;
    const std::string root(kRoot);
    if (!load_ids(root + "/golden_ref/" + name + "/prompt_ids.npy", &p->ids, &err)) {
        std::printf("load %s prompt_ids: %s\n", name, err.c_str());
        return false;
    }
    NpyArray a;
    if (!load_npy_file(root + "/golden_ref_fp32/" + name + "/prefill_last_logits.npy", &a, &err)) {
        std::printf("load %s prefill_last_logits: %s\n", name, err.c_str());
        return false;
    }
    p->ref = a.to_f32_vec();
    if (p->ref.size() != 248320) {
        std::printf("%s: unexpected reference logits size %zu\n", name, p->ref.size());
        return false;
    }
    return true;
}

static double cosine(const float* a, const float* b, size_t n) {
    double d = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        d += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0 && nb > 0) ? d / std::sqrt(na * nb) : -1.0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        bool profile_only = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--profile-only") == 0) profile_only = true;
        }
        std::string err;
        Qwen4Engine eng;
        if (!eng.init(kModelDir, std::string(QWEN4_SHADERS_DIR), 4096, &err)) {
            std::printf("init failed: %s\n", err.c_str());
            return 1;
        }
        const size_t V = eng.vocab_size();
        if (profile_only) {
            Prompt p;
            if (!load_prompt("code_1k_01", &p)) return 1;
            std::printf("== bench_prefill --profile-only (%s, %zu tokens)\n", p.name.c_str(), p.ids.size());
            for (int run = 0; run < 2; ++run) {
                eng.reset_cache();
                int32_t tok = -1;
                double ms = 0.0;
                if (!eng.prefill(p.ids.data(), p.ids.size(), &tok, &ms, &err)) {
                    std::printf("prefill failed: %s\n", err.c_str());
                    return 1;
                }
                const double tps = static_cast<double>(p.ids.size()) / (ms / 1000.0);
                const double cs = cosine(eng.last_logits(), p.ref.data(), V);
                std::printf("  %s total: %.1f ms (%.1f tok/s) first_tok=%d cos=%.7f\n",
                            run == 0 ? "cold" : "warm", ms, tps, tok, cs);
            }
            return 0;
        }
        std::vector<Prompt> prompts(2);
        if (!load_prompt("code_1k_01", &prompts[0]) || !load_prompt("reason_1k_01", &prompts[1])) return 1;
        std::printf("== bench_prefill (kPrefillChunk=%u)\n", Qwen4Engine::kPrefillChunk);

        // ---- 0. short_smoke_01 numerical parity (single-chunk M=40 cos >= 0.9999 vs FP32 golden) ----
        {
            Prompt sp;
            if (!load_prompt("short_smoke_01", &sp)) return 1;
            eng.reset_cache();
            int32_t tok = -1;
            double ms = 0.0;
            if (!eng.prefill(sp.ids.data(), sp.ids.size(), &tok, &ms, &err)) {
                std::printf("short_smoke_01 prefill failed: %s\n", err.c_str());
                return 1;
            }
            const double cs = cosine(eng.last_logits(), sp.ref.data(), V);
            const size_t ref_ag = argmax_of(sp.ref.data(), V);
            std::printf("[prefill] short_smoke_01 (%zu tokens): %.1f ms  first_tok=%d (fp32_argmax %zu)  cos_vs_fp32=%.7f\n",
                        sp.ids.size(), ms, tok, ref_ag, cs);
            char d[96];
            std::snprintf(d, sizeof(d), "cos=%.7f", cs);
            gate(cs >= kMinShortCos, "short_smoke_01 prefill_last_logits cos >= 0.9999", d);
            gate(static_cast<size_t>(tok) == ref_ag, "short_smoke_01 first_tok == fp32_argmax", "");
        }

        // ---- 1. plain prefill: cold (first run) and warm (second run) ----
        std::vector<float> cold_logits;  // code_1k_01 cold logits (restore parity reference)
        int32_t cold_tok = -1;
        for (size_t pi = 0; pi < prompts.size(); ++pi) {
            const Prompt& p = prompts[pi];
            const size_t ref_ag = argmax_of(p.ref.data(), V);
            std::printf("[prefill] %s (%zu tokens)\n", p.name.c_str(), p.ids.size());
            double tps_cold = 0.0;
            for (int run = 0; run < 2; ++run) {
                eng.reset_cache();
                int32_t tok = -1;
                double ms = 0.0;
                if (!eng.prefill(p.ids.data(), p.ids.size(), &tok, &ms, &err)) {
                    std::printf("prefill failed: %s\n", err.c_str());
                    return 1;
                }
                const double tps = static_cast<double>(p.ids.size()) / (ms / 1000.0);
                const double cs = cosine(eng.last_logits(), p.ref.data(), V);
                const size_t ag = argmax_of(eng.last_logits(), V);
                std::printf("  %s: %.1f ms  %.1f tok/s  first_tok=%d (argmax %zu, fp32_argmax %zu)  cos_vs_fp32=%.7f  RSS %.1f MiB\n",
                            run == 0 ? "cold" : "warm", ms, tps, tok, ag, ref_ag, cs, Qwen4Engine::rss_mib());
                if (run == 0) {
                    tps_cold = tps;
                    char d[96];
                    std::snprintf(d, sizeof(d), "%.1f tok/s", tps);
                    gate(tps >= kMinPrefillTps, "prefill >= 600 tok/s (cold)", d);
                    std::snprintf(d, sizeof(d), "cos=%.7f", cs);
                    gate(cs >= kMinLongCos, "prefill_last_logits cos >= 0.975 (FP32 oracle)", d);
                    gate(static_cast<size_t>(tok) == ref_ag, "first_tok == fp32_argmax", "");
                    gate(static_cast<size_t>(tok) == ag, "returned token == logits argmax", "");
                    if (pi == 0) {
                        cold_logits.assign(eng.last_logits(), eng.last_logits() + V);
                        cold_tok = tok;
                    }
                }
            }
            (void)tps_cold;
        }

        // ---- 2. prefill_with_mtp ----
        for (const Prompt& p : prompts) {
            const size_t ref_ag = argmax_of(p.ref.data(), V);
            eng.reset_cache();
            int32_t tok = -1;
            double ms = 0.0;
            if (!eng.prefill_with_mtp(p.ids.data(), p.ids.size(), &tok, &ms, &err)) {
                std::printf("prefill_with_mtp(%s) failed: %s\n", p.name.c_str(), err.c_str());
                return 1;
            }
            const double tps = static_cast<double>(p.ids.size()) / (ms / 1000.0);
            const double cs = cosine(eng.last_logits(), p.ref.data(), V);
            std::printf("[prefill_with_mtp] %s: %.1f ms  %.1f tok/s  first_tok=%d (fp32_argmax %zu)  cos_vs_fp32=%.7f\n",
                        p.name.c_str(), ms, tps, tok, ref_ag, cs);
            char d[96];
            std::snprintf(d, sizeof(d), "cos=%.7f", cs);
            gate(cs >= kMinLongCos, "prefill_with_mtp last-logits cos >= 0.975", d);
            gate(static_cast<size_t>(tok) == ref_ag, "prefill_with_mtp first_tok == fp32_argmax", "");
            std::vector<int32_t> out;
            SpecStats st;
            if (!eng.decode_speculative(tok, 8, &out, &st, &err)) {
                std::printf("decode_speculative after prefill_with_mtp failed: %s\n", err.c_str());
                return 1;
            }
            std::printf("  decode_speculative smoke: %zu tokens, %u rounds, accepted %u/%u\n", out.size(), st.rounds,
                        st.drafts_accepted, st.drafts_proposed);
            gate(out.size() == 8, "decode_speculative after prefill_with_mtp emits 8 tokens", "");
            // Deferred-MTP-prime parity: token 0 first, prime flushed lazily by decode_speculative -> same tokens.
            {
                eng.reset_cache();
                int32_t tok2 = -1;
                double ms2 = 0.0;
                if (!eng.prefill_with_mtp(p.ids.data(), p.ids.size(), &tok2, &ms2, &err, true)) {
                    std::printf("prefill_with_mtp(defer) failed: %s\n", err.c_str());
                    return 1;
                }
                std::vector<int32_t> out2;
                SpecStats st2;
                if (!eng.decode_speculative(tok2, 8, &out2, &st2, &err)) {
                    std::printf("decode_speculative after deferred prime failed: %s\n", err.c_str());
                    return 1;
                }
                std::printf("  deferred prime: token0 ready after %.1f ms (vs %.1f ms eager)\n", ms2, ms);
                gate(tok2 == tok && out2 == out, "deferred MTP prime: token0 + 8 spec tokens identical to eager", "");
            }
            // Deferred prime then save_prefix (must flush) -> restore -> identical spec tokens.
            {
                eng.clear_prefix_cache();
                eng.reset_cache();
                int32_t tok3 = -1;
                if (!eng.prefill_with_mtp(p.ids.data(), p.ids.size(), &tok3, nullptr, &err, true) ||
                    !eng.save_prefix(p.ids.data(), p.ids.size(), &err)) {
                    std::printf("deferred prefill/save failed: %s\n", err.c_str());
                    return 1;
                }
                eng.reset_cache();
                int32_t lt = -1;
                const size_t got3 = eng.restore_prefix(p.ids.data(), p.ids.size(), &lt, &err);
                std::vector<int32_t> out3;
                SpecStats st3;
                const bool ok3 = got3 == p.ids.size() && eng.decode_speculative(lt, 8, &out3, &st3, &err);
                gate(ok3 && lt == tok && out3 == out, "deferred prime -> save_prefix -> restore: spec tokens identical",
                     "");
                eng.clear_prefix_cache();
            }
        }

        // ---- 3. prefix cache: save at len-16, restore, prefill the last 16 tokens ----
        {
            const Prompt& p = prompts[0];
            const size_t len = p.ids.size();
            const size_t split = len - 16;
            eng.clear_prefix_cache();
            eng.reset_cache();
            int32_t t = -1;
            if (!eng.prefill(p.ids.data(), split, &t, nullptr, &err) || !eng.save_prefix(p.ids.data(), split, &err)) {
                std::printf("prefix save failed: %s\n", err.c_str());
                return 1;
            }
            eng.reset_cache();  // wipe live state: only the snapshot may supply the prefix
            int32_t last = -1;
            const size_t got = eng.restore_prefix(p.ids.data(), len, &last, &err);
            char d[128];
            std::snprintf(d, sizeof(d), "restored %zu of %zu (expected %zu)", got, len, split);
            gate(got == split && eng.position() == split, "restore_prefix matched the saved prefix", d);
            int32_t tok = -1;
            double ms = 0.0;
            if (got != split || !eng.prefill(p.ids.data() + got, len - got, &tok, &ms, &err)) {
                std::printf("prefill after restore failed: %s\n", err.c_str());
                return 1;
            }
            const float* lg = eng.last_logits();
            const double cs = cosine(lg, cold_logits.data(), V);
            const bool exact = std::memcmp(lg, cold_logits.data(), V * sizeof(float)) == 0;
            std::snprintf(d, sizeof(d), "tok %d vs cold %d, argmax %zu vs %zu", tok, cold_tok, argmax_of(lg, V),
                          argmax_of(cold_logits.data(), V));
            gate(tok == cold_tok && argmax_of(lg, V) == argmax_of(cold_logits.data(), V),
                 "prefix restore token/argmax parity", d);
            std::snprintf(d, sizeof(d), "cos=%.8f bit_exact=%s, tail prefill %.1f ms", cs, exact ? "yes" : "no", ms);
            gate(cs >= kMinRestoreCos, "prefix restore cos >= 0.99999", d);

            // Full-length snapshot: restore returns len and the saved logits without any prefill.
            if (!eng.save_prefix(p.ids.data(), len, &err)) {
                std::printf("save full prefix failed: %s\n", err.c_str());
                return 1;
            }
            eng.reset_cache();
            const size_t full = eng.restore_prefix(p.ids.data(), len, &last, &err);
            const double cs2 = cosine(eng.last_logits(), cold_logits.data(), V);
            std::snprintf(d, sizeof(d), "restored %zu, last_tok %d, cos=%.8f", full, last, cs2);
            gate(full == len && last == cold_tok && cs2 >= kMinRestoreCos, "full-length prefix restore", d);
            eng.clear_prefix_cache();
        }

        // ---- 3b. warm-tail prefill timing: restore len-320, prefill the 320-token tail (3 runs) ----
        {
            const Prompt& p = prompts[0];
            const size_t len = p.ids.size();
            const size_t split = len - 320;
            eng.clear_prefix_cache();
            eng.reset_cache();
            int32_t t = -1;
            if (!eng.prefill(p.ids.data(), split, &t, nullptr, &err) || !eng.save_prefix(p.ids.data(), split, &err)) {
                std::printf("tail prefix save failed: %s\n", err.c_str());
                return 1;
            }
            for (int run = 0; run < 3; ++run) {
                eng.reset_cache();
                int32_t last = -1;
                const size_t got = eng.restore_prefix(p.ids.data(), len, &last, &err);
                int32_t tok = -1;
                double ms = 0.0;
                if (got != split || !eng.prefill(p.ids.data() + got, len - got, &tok, &ms, &err)) {
                    std::printf("tail prefill failed: %s\n", err.c_str());
                    return 1;
                }
                const double cs = cosine(eng.last_logits(), cold_logits.data(), V);
                std::printf("[warm_tail M=320] run %d: %.1f ms  %.1f tok/s  tok=%d cos_vs_cold=%.8f\n", run, ms,
                            320.0 / (ms / 1000.0), tok, cs);
            }
            eng.clear_prefix_cache();
        }

        // ---- RSS ----
        {
            const double rss = Qwen4Engine::rss_mib();
            char d[96];
            std::snprintf(d, sizeof(d), "current %.1f MiB, peak %.1f MiB", rss, peak_rss_mib());
            gate(std::max(rss, peak_rss_mib()) < kMaxRssMiB, "RSS < 2048 MiB", d);
        }
        std::printf("== bench_prefill %s (%d failed gate(s))\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
        return g_fail == 0 ? 0 : 1;
    }
}
