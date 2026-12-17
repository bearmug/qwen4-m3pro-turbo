// test_batch_quorum.cpp - Pure-CPU unit tests for LaneConfidence & QuorumState (src/batch_quorum.h).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "batch_quorum.h"

#define REQUIRE(cond)                                                                                   \
    do {                                                                                                \
        if (!(cond)) {                                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                        \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)

using namespace qwen4;

namespace {

void test_deepconf_ordering_and_windows() {
    TopKItem peaked[kTop32]{};
    TopKItem flat[kTop32]{};
    for (uint32_t i = 0; i < kTop32; ++i) {
        peaked[i] = {i == 0 ? 12.0f : 0.0f, i};
        flat[i] = {1.0f, i};
    }
    const float c_peaked = LaneConfidence::compute_topk_confidence(peaked, kTop32, 0.6f);
    const float c_flat = LaneConfidence::compute_topk_confidence(flat, kTop32, 0.6f);
    REQUIRE(c_peaked > c_flat + 5.0f);  // Peaked distribution must yield much higher DeepConf C_i

    LaneConfidence lc;
    for (int i = 0; i < 100; ++i) lc.observe(peaked, kTop32, 0.6f, 0.99f);
    const double high_min64 = lc.conf_min_win64();
    // Inject a 64-token uncertain dip; min_win64 must drop to ~c_flat while mean stays higher.
    for (int i = 0; i < 64; ++i) lc.observe(flat, kTop32, 0.6f, 0.05f);
    for (int i = 0; i < 128; ++i) lc.observe(peaked, kTop32, 0.6f, 0.99f);

    REQUIRE(lc.n_tokens == 292u);
    REQUIRE(lc.conf_min_win64() < c_flat + 0.1);
    REQUIRE(lc.conf_min_win64() < high_min64 - 5.0);
    REQUIRE(lc.conf_tail128() > c_peaked - 0.1);
    REQUIRE(lc.conf_mean() > lc.conf_min_win64());
}

void test_answer_extractors() {
    REQUIRE(extract_quorum_answer(QuorumMode::Mcq, "After deriving, the final answer is (C).") == "C");
    REQUIRE(extract_quorum_answer(QuorumMode::Mcq, "Therefore:\n\n**B**") == "B");
    REQUIRE(extract_quorum_answer(QuorumMode::Mcq, "Answer: option D\n") == "D");
    REQUIRE(extract_quorum_answer(QuorumMode::Mcq, "Result is \\boxed{A}") == "A");
    REQUIRE(extract_quorum_answer(QuorumMode::Mcq, "Still reasoning with no choice") == "");

    REQUIRE(extract_quorum_answer(QuorumMode::Boxed, "Thus \\boxed{\\frac{3}{4}}.") == "\\frac{3}{4}");
    REQUIRE(extract_quorum_answer(QuorumMode::Boxed, "Final: \\boxed{\\text{42}}") == "42");
    REQUIRE(extract_quorum_answer(QuorumMode::Boxed, "Answer: \\boxed{019}") == "19");
    REQUIRE(extract_quorum_answer(QuorumMode::Boxed, "Answer: \\boxed{000}") == "0");
    REQUIRE(extract_quorum_answer(QuorumMode::Auto, "So \\boxed{(B)}") == "B");
    REQUIRE(extract_quorum_answer(QuorumMode::Auto, "The correct answer is E.") == "E");
}

void test_irreversible_plurality_n4() {
    // n = 4: 3 agree on B, 1 active -> c1=3 > c2=0 + active=1 -> IRREVERSIBLE!
    QuorumState q{QuorumMode::Mcq, 4};
    q.record_finished_lane(true, "Answer: B");
    REQUIRE(!q.check_irreversible(3));
    q.record_finished_lane(true, "Final answer is (B).");
    REQUIRE(!q.check_irreversible(2));  // 2 vs 0+2 -> tie still possible!
    q.record_finished_lane(true, "\\boxed{B}");
    REQUIRE(q.check_irreversible(1));   // 3 > 0+1 -> mathematical certainty!
    REQUIRE(q.triggered && q.winner == "B" && q.winner_votes == 3u);

    // n = 4: 2 agree on B, 1 on A, 1 active -> 2 vs 1+1=2 -> tie possible -> DO NOT STOP!
    QuorumState q2{QuorumMode::Mcq, 4};
    q2.record_finished_lane(true, "Answer: B");
    q2.record_finished_lane(true, "Answer: B");
    q2.record_finished_lane(true, "Answer: A");
    REQUIRE(!q2.check_irreversible(1));

    // n = 4: 2 agree on B, 1 hits length cap (no vote), 1 active -> 2 > 0+1 -> IRREVERSIBLE!
    QuorumState q3{QuorumMode::Mcq, 4};
    q3.record_finished_lane(true, "Answer: B");
    q3.record_finished_lane(true, "Answer: B");
    q3.record_finished_lane(false, "Answer: A");  // truncated -> does NOT vote
    REQUIRE(q3.check_irreversible(1));
    REQUIRE(q3.winner == "B" && q3.winner_votes == 2u);
}

void test_irreversible_plurality_n8() {
    // n = 8: 4 B, 1 A, 1 C, 2 active -> c1=4 > c2=1 + active=2 (4 > 3) -> IRREVERSIBLE!
    QuorumState q{QuorumMode::Mcq, 8};
    q.record_finished_lane(true, "Answer: B");
    q.record_finished_lane(true, "Answer: B");
    q.record_finished_lane(true, "Answer: B");
    q.record_finished_lane(true, "Answer: A");
    REQUIRE(!q.check_irreversible(4));  // 3 vs 1+4
    q.record_finished_lane(true, "Answer: C");
    REQUIRE(!q.check_irreversible(3));  // 3 vs 1+3
    q.record_finished_lane(true, "Answer: B");
    REQUIRE(q.check_irreversible(2));   // 4 > 1+2 -> STOP 2 stragglers!
    REQUIRE(q.winner == "B" && q.winner_votes == 4u);

    // Respect optional min_agree floor
    QuorumState q_floor{QuorumMode::Mcq, 8, /*min_a=*/5};
    for (int i = 0; i < 4; ++i) q_floor.record_finished_lane(true, "Answer: B");
    q_floor.record_finished_lane(true, "Answer: A");
    q_floor.record_finished_lane(true, "Answer: C");
    REQUIRE(!q_floor.check_irreversible(2));  // c1=4 < min_agree=5
    q_floor.record_finished_lane(true, "Answer: B");
    REQUIRE(q_floor.check_irreversible(1));   // c1=5 >= 5 && 5 > 1+1
}

}  // namespace

int main() {
    test_deepconf_ordering_and_windows();
    test_answer_extractors();
    test_irreversible_plurality_n4();
    test_irreversible_plurality_n8();
    std::printf("test_batch_quorum: ALL PASSED\n");
    return 0;
}
