// Unit tests for src/batch_expert_plan.h (exact CSR grouping + OEA/XShare/BASE union capping).
#include "../src/batch_expert_plan.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <set>
#include <vector>

int main() {
    using namespace qwen4;
    const uint32_t B = 8, E = 256, K = 8;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> logits(B * E);
    for (float& x : logits) x = nd(rng);

    auto exact = plan_batch_experts_exact(logits.data(), B, E, K);
    assert(exact.token_expert_ids.size() == B * K);
    assert(exact.csr_offsets.back() == B * K);
    assert(exact.unique_experts.size() > K);

    auto shared = plan_batch_experts_shared(logits.data(), B, E, K, 0.75f, 4, nullptr);
    assert(shared.unique_experts.size() <= exact.unique_experts.size());
    assert(shared.csr_offsets.back() == B * K);

    // Every token must keep K distinct experts and weights summing to 1.0.
    for (uint32_t b = 0; b < B; ++b) {
        std::set<uint16_t> uniq;
        float wsum = 0.0f;
        for (uint32_t j = 0; j < K; ++j) {
            uniq.insert(shared.token_expert_ids[b * K + j]);
            wsum += shared.token_expert_weights[b * K + j];
        }
        assert(uniq.size() == K);
        assert(std::abs(wsum - 1.0f) < 1e-4f);
    }

    // Verify BASE norm-weighted mode also works cleanly.
    std::vector<float> norms(E, 1.0f);
    for (uint32_t e = 0; e < E; ++e) norms[e] = 0.5f + (e % 7) * 0.25f;
    auto base_plan = plan_batch_experts_shared(logits.data(), B, E, K, 0.75f, 3, norms.data());
    assert(base_plan.unique_experts.size() < exact.unique_experts.size());

    std::cout << "Exact U=" << exact.unique_experts.size()
              << " | XShare U=" << shared.unique_experts.size()
              << " | BASE U=" << base_plan.unique_experts.size() << "\n";
    std::cout << "test_batch_expert_plan PASS\n";
    return 0;
}
