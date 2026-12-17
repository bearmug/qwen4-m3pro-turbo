// test_think_guard.cpp - Pure-CPU unit & randomized fuzz tests for ThinkBudget (src/think_guard.h).
#include <cstdio>
#include <cstdlib>
#include <random>
#include <tuple>
#include <vector>

#include "think_guard.h"

#define REQUIRE(cond)                                                                                   \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

using qwen4::ThinkBudget;

namespace {

constexpr int32_t kOpen = 248068;
constexpr int32_t kClose = 248069;

void test_effective_reserve() {
    REQUIRE(ThinkBudget::effective_reserve(4096, 0) == 0u);
    REQUIRE(ThinkBudget::effective_reserve(4096, 1024) == 1024u);
    REQUIRE(ThinkBudget::effective_reserve(4096, 512) == 512u);
    REQUIRE(ThinkBudget::effective_reserve(2048, 1024) == 512u);
    REQUIRE(ThinkBudget::effective_reserve(1536, 1024) == 384u);
    REQUIRE(ThinkBudget::effective_reserve(512, 1024) == 128u);
    REQUIRE(ThinkBudget::effective_reserve(1, 1024) == 0u);
    REQUIRE(ThinkBudget::effective_reserve(2, 1024) == 1u);
}

void test_no_historical_latch() {
    // Regression test for gpqa_128: a 12-gram repeating 3x BEFORE min_tokens (1024)
    // must NOT latch permanently once normal reasoning resumes and crosses min_tokens.
    ThinkBudget tb{/*in_t=*/true, /*cap=*/0, /*reserve=*/0, /*lm=*/100, /*lr=*/3, /*lw=*/64, /*ls=*/1, kOpen, kClose};
    // Emit a 12-gram 3 times at positions 0..35 (< min_tokens=100).
    for (int rep = 0; rep < 3; ++rep) {
        for (int i = 0; i < 12; ++i) {
            tb.observe(1000 + i);
            REQUIRE(!tb.due(5000));
        }
    }
    // Now emit 120 unique tokens crossing min_tokens=100; must NOT trigger!
    for (int i = 0; i < 120; ++i) {
        tb.observe(5000 + i);
        REQUIRE(!tb.due(5000));
    }
    // Verify legacy unbounded mode (lw=0) preserves legacy latch behavior when explicitly requested.
    ThinkBudget legacy{true, 0, 0, 100, 3, /*lw=*/0, 1, kOpen, kClose};
    for (int rep = 0; rep < 3; ++rep) {
        for (int i = 0; i < 12; ++i) legacy.observe(1000 + i);
    }
    for (int i = 0; i < 63; ++i) legacy.observe(5000 + i);
    REQUIRE(!legacy.due(5000));  // 36 + 63 = 99 < 100
    legacy.observe(5999);       // 100 >= 100
    REQUIRE(legacy.due(5000));
}

void test_rolling_window_eviction() {
    // A 12-gram repeated twice early, then evicted from window W=40, then appearing a 3rd time
    // must NOT trigger because its in-window count is only 1 (or 2), not 3.
    ThinkBudget tb{true, 0, 0, 50, 3, /*lw=*/40, 1, kOpen, kClose};
    for (int rep = 0; rep < 2; ++rep) {
        for (int i = 0; i < 12; ++i) tb.observe(100 + i);
    }
    // Push 50 unique tokens so both early occurrences are evicted from the 40-slot ring.
    for (int i = 0; i < 50; ++i) tb.observe(2000 + i);
    REQUIRE(!tb.due(5000));
    // Re-emit the same 12-gram twice in-window: still < 3.
    for (int rep = 0; rep < 2; ++rep) {
        for (int i = 0; i < 12; ++i) {
            tb.observe(100 + i);
            REQUIRE(!tb.due(5000));
        }
    }
    // Third occurrence inside the rolling window triggers on its 12th token!
    for (int i = 0; i < 11; ++i) {
        tb.observe(100 + i);
        REQUIRE(!tb.due(5000));
    }
    tb.observe(111);
    REQUIRE(tb.due(5000));
}

void test_min_span_math_safety() {
    // A 14-token algebraic expression repeated 3x produces only 3 consecutive repeated 12-grams.
    // With loop_min_span=8 (19-token repeated span), it must NOT trigger.
    // A 20-token verbatim loop repeated 3x produces 9 consecutive repeated 12-grams -> MUST trigger.
    ThinkBudget tb{true, 0, 0, 20, 3, /*lw=*/256, /*ls=*/8, kOpen, kClose};
    for (int rep = 0; rep < 3; ++rep) {
        for (int i = 0; i < 14; ++i) {
            tb.observe(700 + i);
            REQUIRE(!tb.due(5000));
        }
        tb.observe(9000 + rep);  // separator
    }
    // Now emit a 20-token verbatim block 3 times.
    bool triggered = false;
    for (int rep = 0; rep < 3; ++rep) {
        for (int i = 0; i < 20; ++i) {
            tb.observe(800 + i);
            if (tb.due(5000)) triggered = true;
        }
        tb.observe(9500 + rep);
    }
    REQUIRE(triggered);
}

void test_preview_bit_exact_fuzz() {
    // Fuzz preview_force_row against an exact step-by-step clone over up to 24,000 random rounds
    // covering rolling windows (small & normal), min_span (1 & 4), legacy mode, cap, reserve,
    // and <think>/<\/think> transitions inside draft blocks.
    std::mt19937_64 rng(20261217ULL);
    const std::vector<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>> configs = {
        {0, 0, 14, 3, 4, 1},      // true tiny rolling window (lw=4 < M=10) rollover stress test!
        {0, 0, 16, 3, 24, 1},     // small rolling window
        {0, 0, 32, 3, 64, 1},     // standard rolling window, span=1
        {0, 0, 32, 3, 64, 4},     // rolling window, span=4
        {0, 0, 32, 3, 0, 1},      // legacy unbounded, span=1
        {50, 12, 20, 3, 32, 2},   // combined cap + reserve + loop
    };

    for (const auto& [cap, res, lm, lr, lw, ls] : configs) {
        for (int trial = 0; trial < 200; ++trial) {
            ThinkBudget tb{true, cap, res, lm, lr, lw, ls, kOpen, kClose};
            uint32_t remaining = 120;
            for (int round = 0; round < 20 && remaining > 8; ++round) {
                const uint32_t M = 2u + static_cast<uint32_t>(rng() % 9u);  // M in [2..10]
                int32_t d[16]{};
                d[0] = 42;  // anchor (already observed)
                for (uint32_t i = 1; i < M; ++i) {
                    const uint64_t r = rng() % 100u;
                    if (r < 3u) d[i] = kOpen;
                    else if (r < 6u) d[i] = kClose;
                    else if (r < 55u) d[i] = 10 + static_cast<int32_t>(i % 4u);  // high-collision loop tokens
                    else d[i] = 10 + static_cast<int32_t>(rng() % 5u);
                }

                // Reference: clone ThinkBudget and step token-by-token.
                ThinkBudget ref = tb;
                uint32_t expected_row = M;
                for (uint32_t i = 1; i < M; ++i) {
                    ref.observe(d[i]);
                    const uint32_t rem_i = remaining > i ? (remaining - i) : 0u;
                    if (ref.due(rem_i)) {
                        expected_row = i;
                        break;
                    }
                }

                const uint32_t got_row = tb.preview_force_row(d, M, remaining);
                if (got_row != expected_row) {
                    std::fprintf(stderr,
                                 "MISMATCH cap=%u res=%u lm=%u lr=%u lw=%u ls=%u trial=%d round=%d M=%u got=%u exp=%u\n",
                                 cap, res, lm, lr, lw, ls, trial, round, M, got_row, expected_row);
                    REQUIRE(got_row == expected_row);
                }

                // Advance actual state by random accepted prefix (1..min(M-1, expected_row)).
                const uint32_t adv = 1u + static_cast<uint32_t>(rng() % std::max<uint32_t>(1u, std::min(M - 1u, expected_row)));
                for (uint32_t i = 1; i <= adv && i < M; ++i) {
                    tb.observe(d[i]);
                    if (remaining > 0) --remaining;
                }
            }
        }
    }
}

void test_window_cap() {
    REQUIRE(ThinkBudget::resolve_window(-1) == ThinkBudget::kDefaultLoopWindow);
    REQUIRE(ThinkBudget::resolve_window(0) == 0u);
    REQUIRE(ThinkBudget::resolve_window(512) == 512u);
    REQUIRE(ThinkBudget::resolve_window(100000000) == ThinkBudget::kMaxLoopWindow);
    ThinkBudget tb{true, 0, 0, 100, 3, 9999999u, 1, kOpen, kClose};
    REQUIRE(tb.loop_window == ThinkBudget::kMaxLoopWindow);
    REQUIRE(tb.hash_ring.size() == ThinkBudget::kMaxLoopWindow);
}

void test_max_window_counter_no_overflow() {
    // Regression test: with kMaxLoopWindow == 65536, a single repeated 12-gram across the full
    // window reaches count == 65536 (would wrap uint16_t to 0 and break preview equivalence).
    const uint32_t W = ThinkBudget::kMaxLoopWindow;
    ThinkBudget tb{true, 0, 0, W + 20u, 3u, W, 1u, kOpen, kClose};
    // Feed 11 warm-up tokens + (W - 1) copies of the same 12-gram => count == 65535.
    for (uint32_t i = 0; i < ThinkBudget::kLoopN - 1u + (W - 1u); ++i) {
        tb.observe(7);
    }
    REQUIRE(tb.ring_size == W - 1u);
    REQUIRE(tb.g12_counts.size() == 1u);
    REQUIRE(tb.g12_counts.begin()->second == W - 1u);

    // Step across the 65535 -> 65536 boundary via both preview_force_row and observe().
    tb.loop_min_tokens = tb.think_tokens_emitted + 2u;  // due on 2nd draft token (row 2)
    int32_t draft[6] = {7, 7, 7, 7, 7, 7};
    ThinkBudget ref = tb;
    uint32_t expected = 6u;
    for (uint32_t i = 1; i < 6u; ++i) {
        ref.observe(draft[i]);
        if (ref.due(1000u - i)) {
            expected = i;
            break;
        }
    }
    REQUIRE(expected == 2u);
    REQUIRE(tb.preview_force_row(draft, 6u, 1000u) == expected);

    // Observe past W (ring full + evict/re-insert same hash) and confirm count stays exactly W (65536).
    for (int i = 0; i < 16; ++i) tb.observe(7);
    REQUIRE(tb.ring_size == W);
    REQUIRE(tb.g12_counts.size() == 1u);
    REQUIRE(tb.g12_counts.begin()->second == W);
    REQUIRE(tb.loop_due_now());
}

}  // namespace

int main() {
    test_effective_reserve();
    test_window_cap();
    test_max_window_counter_no_overflow();
    test_no_historical_latch();
    test_rolling_window_eviction();
    test_min_span_math_safety();
    test_preview_bit_exact_fuzz();
    std::printf("test_think_guard: ALL PASSED\n");
    return 0;
}
