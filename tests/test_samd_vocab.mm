// test_samd_vocab.mm - Unit + end-to-end test for SAMD LookupIndex, LookupAcceptance,
// dynamic 64K<->98K<->full draft vocabulary switching, and MTP catch-up parity.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "engine.h"
#include "lookup_index.h"
#include "test_paths.h"

using namespace qwen4;

namespace {
int g_fail = 0;
#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%d]: " fmt "\n", __LINE__, ##__VA_ARGS__); \
            ++g_fail;                                                              \
        }                                                                          \
    } while (0)
}  // namespace

static void test_cpu_samd() {
    LookupIndex idx;
    const int32_t seq[] = {10, 20, 30, 40, 50, 60, 99, 10, 20, 30, 77, 88, 10, 20, 30};
    idx.append(seq, std::size(seq));
    const auto m = idx.match();
    CHECK(m.length == 3, "expected match length 3, got %u", m.length);
    CHECK(m.end == 9, "expected most recent match end=9, got %u", m.end);
    int32_t prop[4]{};
    const uint32_t np = idx.copy_proposals(prop, 4);
    CHECK(np == 4, "expected 4 proposals, got %u", np);
    CHECK(prop[0] == 77 && prop[1] == 88 && prop[2] == 10 && prop[3] == 20, "unexpected proposals");

    // Repeated single token must cap cleanly at kLongestMatch (64) without OOM/hang.
    idx.clear();
    std::vector<int32_t> run(200, 7);
    idx.append(run.data(), run.size());
    CHECK(idx.match().length == LookupIndex::kLongestMatch, "expected capped length 64, got %u", idx.match().length);
    CHECK(idx.match().end == 198, "expected match end=198, got %u", idx.match().end);

    LookupAcceptance acc;
    const double e3 = acc.expected_emitted(3, 3);
    const double e64 = acc.expected_emitted(64, 5);
    CHECK(e3 > 2.0 && e3 < 4.0, "unexpected e3=%.3f", e3);
    CHECK(e64 > 5.5 && e64 <= 6.01, "unexpected e64=%.3f", e64);
    acc.observe(16, 4, 4);
    CHECK(acc.rate(16, 0) > 0.85f, "observed rate should remain high");
}

int main() {
    @autoreleasepool {
        test_cpu_samd();

        ::setenv("QWEN4_DRAFT_VOCAB", "auto", 1);
        ::setenv("QWEN4_SAMD", "1", 1);
        Qwen4Engine eng;
        std::string err;
        if (!eng.init(test_model_dir(), QWEN4_SHADERS_DIR, 1024, &err)) {
            std::fprintf(stderr, "engine init skipped/failed: %s\n", err.c_str());
            return 1;
        }
        eng.reset_cache();

        // 1. Repetitive prompt where SAMD should fire + match exact baseline greedy tokens.
        std::vector<int32_t> prompt;
        const int32_t pattern[] = {198, 220, 755, 279, 892, 315, 279, 2106, 374, 220, 16, 17, 18, 19, 20,
                                   21,  22,  23,  24,  25,  198, 220, 755, 279, 892, 315, 279, 2106};
        for (int r = 0; r < 6; ++r) {
            for (int32_t t : pattern) prompt.push_back(t);
        }
        int32_t first = 0;
        CHECK(eng.prefill_with_mtp(prompt.data(), prompt.size(), &first, nullptr, &err), "prefill: %s", err.c_str());
        std::vector<int32_t> samd_toks;
        SpecStats st_samd;
        CHECK(eng.decode_speculative(first, 64, &samd_toks, &st_samd, &err, false), "decode samd: %s", err.c_str());
        CHECK(st_samd.active_draft_vocab == 98580u, "expected default auto98 shortlist (98580) on ASCII prompt, got %u",
              st_samd.active_draft_vocab);
        std::printf("[samd_gpu] rounds=%u lookup_rounds=%u (%u/%u) vocab=%u sw=%u\n", st_samd.rounds,
                    st_samd.lookup_rounds, st_samd.lookup_accepted, st_samd.lookup_proposed, st_samd.active_draft_vocab,
                    st_samd.vocab_switches);

        // Compare against QWEN4_SAMD=0 fixed-K greedy exactness.
        ::setenv("QWEN4_SAMD", "0", 1);
        eng.reset_cache();
        int32_t first_ref = 0;
        CHECK(eng.prefill_with_mtp(prompt.data(), prompt.size(), &first_ref, nullptr, &err), "prefill ref: %s",
              err.c_str());
        CHECK(first == first_ref, "first token mismatch: %d vs %d", first, first_ref);
        std::vector<int32_t> ref_toks;
        SpecStats st_ref;
        CHECK(eng.decode_speculative(first_ref, 64, &ref_toks, &st_ref, &err, false), "decode ref: %s", err.c_str());
        CHECK(samd_toks == ref_toks, "SAMD greedy output must be 100%% bit-exact with baseline");

        // 2. Dynamic CJK escalation (>98304 tokens) -> 248320, then ASCII recovery -> 98580.
        ::setenv("QWEN4_SAMD", "1", 1);
        eng.reset_cache();
        std::vector<int32_t> cjk(32, 120000);
        int32_t cfirst = 0;
        CHECK(eng.prefill_with_mtp(cjk.data(), cjk.size(), &cfirst, nullptr, &err), "prefill cjk: %s", err.c_str());
        std::vector<int32_t> ctoks;
        SpecStats st_cjk;
        SamplingParams sp{0.8f, 0.95f, 20, 0.0f, 77, true};
        std::mt19937_64 rng(77);
        CHECK(eng.decode_speculative_ex(cfirst, 80, sp, rng, &ctoks, &st_cjk, &err, false), "decode cjk: %s",
              err.c_str());
        std::printf("[vocab_cjk] end_vocab=%u switches=%u (toks=%zu)\n", st_cjk.active_draft_vocab,
                    st_cjk.vocab_switches, ctoks.size());
        CHECK(st_cjk.vocab_switches >= 1u, "expected dynamic vocab switch on >98K token prompt");
        std::vector<int32_t> ascii_tail(64, 220);
        int32_t afirst = 0;
        CHECK(eng.prefill_with_mtp(ascii_tail.data(), ascii_tail.size(), &afirst, nullptr, &err), "prefill ascii tail: %s",
              err.c_str());
        SpecStats st_rec;
        CHECK(eng.decode_speculative(afirst, 8, &ctoks, &st_rec, &err, false), "decode ascii tail: %s", err.c_str());
        CHECK(st_rec.active_draft_vocab == 98580u, "expected recovery back to 98580 after 64 ASCII tokens, got %u",
              st_rec.active_draft_vocab);

        std::printf("%s (%d failure%s)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail, g_fail == 1 ? "" : "s");
        return g_fail == 0 ? 0 : 1;
    }
}
