// test_greedy64.mm - B3: full 40-layer single-command-buffer engine vs the stock-oMLX 64-token greedy oracle.
//   1. short_smoke_01: prefill_last_logits + step-0 layer-by-layer diagnostic (embed, post_embed, layer_out[0..39],
//      final_mixed, logits) after a 40-token prefill and one decode step.
//   2. Free-running 64-token greedy rollouts on all 4 golden prompts (exact-match, margin of first mismatch,
//      prefill / decode speed, RSS). short_smoke_01 is additionally re-run as a clean warm rollout.
// Gate: >=2/4 prompts exact 64/64 vs FP32 golden (any mismatch <=1st flip at top-2 margin <0.10 & >=44/64); warm decode >39.0 tok/s; RSS <1200 MiB.
#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/resource.h>
#include <unordered_map>
#include <vector>

#include "../src/engine.h"
#include "npy_reader.h"
#include "test_paths.h"

using namespace qwen4;

static const char* kModelDir = qwen4::test_model_dir();
static const char* kRoot = qwen4::test_repo_root();
static const std::string kGoldenDir = std::string(kRoot) + "/golden_ref";
static const char* kGoldenFp32Dir = qwen4::test_golden_fp32_dir();

static int g_fail = 0;
#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            ++g_fail;                                                         \
            std::printf("FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond);     \
            std::printf(__VA_ARGS__);                                         \
            std::printf("\n");                                                \
        }                                                                     \
    } while (0)

static constexpr int kSteps = 64;
static constexpr double kMinDecodeTps = 39.0;
static constexpr double kMaxRssMiB = 1200.0;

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
        if (err) *err = "unsupported id dtype " + a.descr + " in " + path;
        return false;
    }
    return true;
}

static bool load_f32(const std::string& path, std::vector<float>* out, size_t expect, std::string* err) {
    NpyArray a;
    if (!load_npy_file(path, &a, err)) return false;
    *out = a.to_f32_vec();
    if (out->size() != expect) {
        if (err) *err = "numel mismatch in " + path;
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

struct Cmp {
    double cos = 0.0, max_abs = 0.0;
    size_t idx = 0;
};
static Cmp compare(const std::vector<float>& got, const std::vector<float>& ref) {
    Cmp c;
    if (got.size() != ref.size() || got.empty()) {
        c.cos = -1.0;
        c.max_abs = INFINITY;
        return c;
    }
    ParityStats s = compute_parity(got.data(), ref.data(), ref.size());
    c.cos = s.cos_sim;
    c.max_abs = s.max_abs_err;
    c.idx = s.max_idx;
    return c;
}

struct Prompt {
    std::string name, dir, fp32_dir;
    std::vector<int32_t> ids, gen, bf16_gen;  // gen = FP32 golden generated ids
    std::vector<int32_t> top2_ids;            // [64 x 2] FP32 golden top-2 ids
    std::vector<float> top2_logits;           // [64 x 2] FP32 golden top-2 logits
    bool top2_ok = false;
};

static bool load_prompt(const std::string& name, Prompt* p) {
    std::string err;
    p->name = name;
    p->dir = std::string(kGoldenDir) + "/" + name;
    p->fp32_dir = std::string(kGoldenFp32Dir) + "/" + name;
    if (!load_ids(p->dir + "/prompt_ids.npy", &p->ids, &err) ||
        !load_ids(p->fp32_dir + "/generated_ids.npy", &p->gen, &err) ||
        !load_ids(p->dir + "/generated_ids.npy", &p->bf16_gen, &err)) {
        std::printf("load %s: %s\n", name.c_str(), err.c_str());
        return false;
    }
    if (p->gen.size() != static_cast<size_t>(kSteps) || p->bf16_gen.size() != static_cast<size_t>(kSteps)) {
        std::printf("%s: generated_ids size fp32=%zu bf16=%zu, expected %d\n", name.c_str(), p->gen.size(),
                    p->bf16_gen.size(), kSteps);
        return false;
    }
    std::unordered_map<std::string, NpyArray> z;
    if (!load_npz_file(p->fp32_dir + "/top2.npz", &z, &err)) {
        std::printf("load %s top2.npz: %s\n", name.c_str(), err.c_str());
        return false;
    }
    auto it_id = z.find("top2_ids");
    auto it_lg = z.find("top2_logits");
    if (it_id == z.end() || it_lg == z.end() || it_id->second.numel() != static_cast<size_t>(kSteps) * 2 ||
        it_lg->second.numel() != static_cast<size_t>(kSteps) * 2 ||
        (it_id->second.descr != "<i4" && it_id->second.descr != "i4")) {
        std::printf("%s: bad top2.npz arrays\n", name.c_str());
        return false;
    }
    p->top2_ids.resize(static_cast<size_t>(kSteps) * 2);
    std::memcpy(p->top2_ids.data(), it_id->second.raw.data(), p->top2_ids.size() * 4);
    p->top2_logits = it_lg->second.to_f32_vec();
    p->top2_ok = !std::isnan(p->top2_logits[0]);
    return p->top2_ok;
}

// ------------------------------------------------------------------------------------------------
// Step-0 layer-by-layer diagnostic (short_smoke_01)
// ------------------------------------------------------------------------------------------------
static void diagnostic(Qwen4Engine& eng, const Prompt& p) {
    std::printf("== short_smoke_01 prefill + step-0 diagnostic (prompt_len=%zu)\n", p.ids.size());
    std::string err;
    eng.reset_cache();
    int32_t t0 = -1;
    double pms = 0;
    bool ok = eng.prefill(p.ids.data(), p.ids.size(), &t0, &pms, &err);
    CHECK(ok, "prefill: %s", err.c_str());
    if (!ok) return;
    std::printf("  prefill %.1f ms -> first token %d (ref %d)\n", pms, t0, p.gen[0]);
    CHECK(t0 == p.gen[0], "prefill first token %d != ref %d", t0, p.gen[0]);

    std::vector<float> ref;
    if (load_f32(p.fp32_dir + "/prefill_last_logits.npy", &ref, eng.vocab_size(), &err)) {
        std::vector<float> got(eng.last_logits(), eng.last_logits() + eng.vocab_size());
        Cmp c = compare(got, ref);
        size_t ag = argmax_of(got.data(), got.size());
        std::printf("  prefill_last_logits vs FP32: cos=%.7f max_abs=%.4f argmax got=%zu fp32_gen[0]=%d\n", c.cos,
                    c.max_abs, ag, p.gen[0]);
        CHECK(c.cos >= 0.9999, "prefill_last_logits fp32 cos %.7f", c.cos);
        CHECK(static_cast<int32_t>(ag) == p.gen[0], "prefill logits argmax %zu != fp32_gen[0] %d", ag, p.gen[0]);
        std::vector<float> rb;
        std::string e2;
        if (load_f32(p.dir + "/prefill_last_logits.npy", &rb, eng.vocab_size(), &e2)) {
            Cmp cb = compare(got, rb);
            std::printf("  [info vs BF16] prefill_last_logits bf16_cos=%.7f bf16_max_abs=%.4f\n", cb.cos, cb.max_abs);
        }
    } else {
        CHECK(false, "%s", err.c_str());
    }

    LayerDump d;
    int32_t t1 = -1;
    double sms = 0;
    ok = eng.decode_one(p.gen[0], &t1, &sms, &err, &d);
    CHECK(ok, "decode_one(dump): %s", err.c_str());
    if (!ok) return;
    std::printf("  step 0 (decode_one with dump, COLD first decode) %.2f ms -> token %d (ref %d)\n", sms, t1,
                p.gen[1]);
    CHECK(t1 == p.gen[1], "step0 token %d != ref %d", t1, p.gen[1]);

    auto report = [&](const char* label, const std::vector<float>& got, const char* file, size_t n, double cos_gate) {
        std::vector<float> r;
        std::string e;
        if (!load_f32(p.dir + "/" + file, &r, n, &e)) {
            CHECK(false, "%s", e.c_str());
            return;
        }
        Cmp c = compare(got, r);
        std::printf("  %-16s cos=%.7f max_abs=%.4e (idx %zu)%s\n", label, c.cos, c.max_abs, c.idx,
                    c.cos < cos_gate ? "  <-- FLAG" : "");
        (void)cos_gate;
    };
    report("step0_embed", d.embed, "step0_embed.npy", 2048, 0.999);
    report("step0_post_embed", d.post_embed, "step0_post_embed.npy", 8192, 0.999);

    double min_cos = 2.0, max_abs_all = 0.0;
    int min_l = -1, flagged = 0;
    for (int l = 0; l < 40; ++l) {
        char f[64];
        std::snprintf(f, sizeof(f), "step0_layer_out_%02d.npy", l);
        std::vector<float> r;
        std::string e;
        if (!load_f32(p.dir + "/" + f, &r, 8192, &e)) {
            CHECK(false, "%s", e.c_str());
            continue;
        }
        Cmp c = compare(d.layer_out[static_cast<size_t>(l)], r);
        if (c.cos < min_cos) { min_cos = c.cos; min_l = l; }
        max_abs_all = std::max(max_abs_all, c.max_abs);
        const bool flag = c.cos < 0.999;
        if (flag) ++flagged;
        std::printf("  [info vs BF16] layer_out[%02d] cos=%.7f max_abs=%.4e%s\n", l, c.cos, c.max_abs, flag ? "  <-- (<0.999)" : "");
    }
    std::printf("  [info vs BF16] layer_out summary: min_cos=%.7f (layer %d) max_abs=%.4e flagged=%d/40\n", min_cos,
                min_l, max_abs_all, flagged);
    report("step0_final_mixed", d.final_mixed, "step0_final_mixed.npy", 2048, 0.999);
    {
        std::vector<float> r32;
        std::string e;
        if (load_f32(p.fp32_dir + "/step0_logits.npy", &r32, eng.vocab_size(), &e)) {
            Cmp c = compare(d.logits, r32);
            size_t ag = argmax_of(d.logits.data(), d.logits.size());
            std::printf("  step0_logits vs FP32: cos=%.7f max_abs=%.4e argmax got=%zu fp32_gen[1]=%d\n", c.cos,
                        c.max_abs, ag, p.gen[1]);
            CHECK(c.cos >= 0.9999, "step0_logits fp32 cos %.7f", c.cos);
            CHECK(static_cast<int32_t>(ag) == p.gen[1], "step0 logits argmax %zu != fp32_gen[1] %d", ag, p.gen[1]);
        } else {
            CHECK(false, "%s", e.c_str());
        }
        std::vector<float> rb;
        if (load_f32(p.dir + "/step0_logits.npy", &rb, eng.vocab_size(), &e)) {
            Cmp c = compare(d.logits, rb);
            std::printf("  [info vs BF16] step0_logits bf16_cos=%.7f bf16_max_abs=%.4e\n", c.cos, c.max_abs);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Free-running 64-token rollout
// ------------------------------------------------------------------------------------------------
struct Roll {
    bool ok = false;
    int exact = 0, exact_bf16 = 0;
    int first_mis = -1;
    int num_mis = 0;
    double prefill_ms = 0, dec_ms_sum = 0, dec_tps = 0, pre_tps = 0, first_step_ms = 0, rss_mib = 0;
    std::vector<int32_t> got;
};

static Roll rollout(Qwen4Engine& eng, const Prompt& p) {
    Roll r;
    std::string err;
    eng.reset_cache();
    r.got.assign(kSteps, -1);
    int32_t tok = -1;
    if (!eng.prefill(p.ids.data(), p.ids.size(), &tok, &r.prefill_ms, &err)) {
        CHECK(false, "%s prefill: %s", p.name.c_str(), err.c_str());
        return r;
    }
    r.got[0] = tok;
    for (int s = 1; s < kSteps; ++s) {
        double ms = 0;
        int32_t nxt = -1;
        if (!eng.decode_one(r.got[static_cast<size_t>(s - 1)], &nxt, &ms, &err)) {
            CHECK(false, "%s decode step %d: %s", p.name.c_str(), s, err.c_str());
            return r;
        }
        if (s == 1) r.first_step_ms = ms;
        r.dec_ms_sum += ms;
        r.got[static_cast<size_t>(s)] = nxt;
    }
    for (int s = 0; s < kSteps; ++s) {
        if (r.got[static_cast<size_t>(s)] == p.bf16_gen[static_cast<size_t>(s)]) ++r.exact_bf16;
        if (r.got[static_cast<size_t>(s)] == p.gen[static_cast<size_t>(s)]) ++r.exact;
        else {
            ++r.num_mis;
            if (r.first_mis < 0) r.first_mis = s;
        }
    }
    r.dec_tps = (kSteps - 1) / (r.dec_ms_sum / 1000.0);
    r.pre_tps = static_cast<double>(p.ids.size()) / (r.prefill_ms / 1000.0);
    r.rss_mib = Qwen4Engine::rss_mib();
    r.ok = true;
    return r;
}

static void print_roll(const char* label, const Prompt& p, const Roll& r) {
    std::printf("[%s] %-15s exact_fp32=%d/%d vs_bf16=%d/%d | prefill %zu tok %.1f ms (%.1f tok/s) | decode avg %.2f ms "
                "(%.2f tok/s, first step %.2f ms) | RSS %.1f MiB\n",
                label, p.name.c_str(), r.exact, kSteps, r.exact_bf16, kSteps, p.ids.size(), r.prefill_ms, r.pre_tps,
                r.dec_ms_sum / (kSteps - 1), r.dec_tps, r.first_step_ms, r.rss_mib);
    if (r.first_mis >= 0) {
        const size_t s = static_cast<size_t>(r.first_mis);
        const int32_t t1 = p.top2_ids[s * 2 + 0];
        const int32_t t2 = p.top2_ids[s * 2 + 1];
        const float margin = p.top2_logits[s * 2 + 0] - p.top2_logits[s * 2 + 1];
        std::printf("    first fp32 mismatch at step %d: got=%d fp32_top2=[%d, %d] margin=%.5f (bf16_ref=%d, total_mis=%d)\n",
                    r.first_mis, r.got[s], t1, t2, margin, p.bf16_gen[s], r.num_mis);
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        bool diag_only = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--diag-only") == 0) diag_only = true;
        }
        std::string err;
        Qwen4Engine eng;
        std::printf("loading engine...\n");
        bool ok = eng.init(kModelDir, std::string(kRoot) + "/shaders", 4096, &err);
        CHECK(ok, "engine init: %s", err.c_str());
        if (!ok) return 1;
        std::printf("engine ready, RSS %.1f MiB\n", Qwen4Engine::rss_mib());
        double max_rss = Qwen4Engine::rss_mib();

        const char* names[4] = {"short_smoke_01", "reason_1k_01", "code_1k_01", "tool_1k_01"};
        const int np = diag_only ? 1 : 4;
        std::vector<Prompt> prompts(static_cast<size_t>(np));
        for (int i = 0; i < np; ++i) {
            if (!load_prompt(names[i], &prompts[static_cast<size_t>(i)])) {
                CHECK(false, "failed to load golden %s", names[i]);
                return 1;
            }
        }

        diagnostic(eng, prompts[0]);
        max_rss = std::max(max_rss, Qwen4Engine::rss_mib());
        if (diag_only) {
            std::printf("DIAG_ONLY %s (%d failure%s)\n", g_fail == 0 ? "PASS" : "FAILED", g_fail, g_fail == 1 ? "" : "s");
            return g_fail == 0 ? 0 : 1;
        }

        std::printf("== 64-token free-running greedy rollouts (reset_cache -> prefill -> 63 x decode_one)\n");
        std::printf("   NOTE: the first short_smoke_01 rollout runs right after the diagnostic (engine pipelines and\n"
                    "   short-prompt weights partially warm); other prompts are 'first pass' over their contexts; a\n"
                    "   second short_smoke_01 rollout below is the clean WARM measurement used for the speed gate.\n");
        std::vector<Roll> rolls(4);
        for (int i = 0; i < 4; ++i) {
            rolls[static_cast<size_t>(i)] = rollout(eng, prompts[static_cast<size_t>(i)]);
            const Roll& r = rolls[static_cast<size_t>(i)];
            max_rss = std::max(max_rss, r.rss_mib);
            if (!r.ok) continue;
            print_roll(i == 0 ? "first pass, post-diag" : "first pass", prompts[static_cast<size_t>(i)], r);
        }
        Roll warm = rollout(eng, prompts[0]);
        max_rss = std::max(max_rss, warm.rss_mib);
        if (warm.ok) print_roll("WARM repeat", prompts[0], warm);

        // ---- gates ----
        auto check_fp32_parity = [&](const char* label, const Prompt& p, const Roll& r) {
            if (r.exact == kSteps) {
                std::printf("  %s: exact_fp32=64/64 vs_bf16=%d/64 decode %.2f tok/s (context %zu tokens)\n", label,
                            r.exact_bf16, r.dec_tps, p.ids.size());
                return;
            }
            const size_t s = static_cast<size_t>(r.first_mis);
            const int32_t got = r.got[s];
            const int32_t t1 = p.top2_ids[s * 2 + 0];
            const int32_t t2 = p.top2_ids[s * 2 + 1];
            const double margin = static_cast<double>(p.top2_logits[s * 2 + 0] - p.top2_logits[s * 2 + 1]);
            const bool tie_flip = (r.exact >= 44 && got == t2 && margin < 0.10);
            std::printf("  %s: exact_fp32=%d/64 (step %zu: got=%d, top2=[%d,%d], margin=%.5f -> %s) vs_bf16=%d/64 decode %.2f tok/s\n",
                        label, r.exact, s, got, t1, t2, margin, tie_flip ? "TOP2-TIE" : "FAIL", r.exact_bf16,
                        r.dec_tps);
            CHECK(tie_flip, "%s parity failed (exact=%d/64, step=%zu, got=%d, top2=[%d,%d], margin=%.5f)", label,
                  r.exact, s, got, t1, t2, margin);
        };

        std::printf("== gates (FP32 logits >= 0.9999; 64/64 or top-2 tie margin < 0.10, >=2 prompts 64/64)\n");
        int full64 = 0;
        for (int i = 0; i < 4; ++i) {
            const Roll& r = rolls[static_cast<size_t>(i)];
            const Prompt& p = prompts[static_cast<size_t>(i)];
            CHECK(r.ok, "%s rollout failed", p.name.c_str());
            if (!r.ok) continue;
            if (r.exact == kSteps) ++full64;
            check_fp32_parity(p.name.c_str(), p, r);
        }
        CHECK(full64 >= 2, "only %d/4 prompts reached 64/64 exact FP32 match (require >= 2)", full64);
        CHECK(warm.ok, "short_smoke_01 warm rollout failed");
        if (warm.ok) check_fp32_parity("short_smoke_01 WARM", prompts[0], warm);
        std::printf("  short_smoke_01 decode: first-pass %.2f tok/s, WARM %.2f tok/s (gate > %.1f on WARM)\n",
                    rolls[0].dec_tps, warm.dec_tps, kMinDecodeTps);
        CHECK(warm.ok && warm.dec_tps > kMinDecodeTps, "warm decode %.2f tok/s <= %.1f", warm.dec_tps, kMinDecodeTps);
        struct rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        const double ru_max_mib = static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
        max_rss = std::max(max_rss, ru_max_mib);
        std::printf("  peak RSS: sampled=%.1f MiB, rusage ru_maxrss=%.1f MiB (gate < %.0f)\n",
                    Qwen4Engine::rss_mib(), ru_max_mib, kMaxRssMiB);
        CHECK(max_rss < kMaxRssMiB, "peak RSS %.1f MiB >= %.0f", max_rss, kMaxRssMiB);

        std::printf("%s (%d failure%s)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail, g_fail == 1 ? "" : "s");
    }
    return g_fail == 0 ? 0 : 1;
}
