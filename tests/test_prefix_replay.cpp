// Unit tests for src/prefix_replay.h (exact split-free GDN checkpoint replay).
#include "../src/prefix_replay.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

int main() {
    using namespace qwen4;
    GdnReplayDims dims{4, 16, 16};
    const size_t T = 96;
    const size_t split = 40;
    const size_t H = dims.n_heads, DK = dims.d_k, DV = dims.d_v;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> ud_b(0.05f, 0.95f);
    std::uniform_real_distribution<float> ud_g(-0.25f, -0.005f);

    std::vector<float> k(T * H * DK), v(T * H * DV), beta(T * H), glog(T * H);
    for (size_t t = 0; t < T; ++t) {
        for (size_t h = 0; h < H; ++h) {
            float norm2 = 0.0f;
            for (size_t i = 0; i < DK; ++i) {
                float val = nd(rng);
                k[(t * H + h) * DK + i] = val;
                norm2 += val * val;
            }
            float inv = 1.0f / std::sqrt(norm2 + 1e-6f);
            for (size_t i = 0; i < DK; ++i) k[(t * H + h) * DK + i] *= inv;
            for (size_t j = 0; j < DV; ++j) v[(t * H + h) * DV + j] = nd(rng);
            beta[t * H + h] = ud_b(rng);
            glog[t * H + h] = ud_g(rng);
        }
    }

    // 1. Exact full replay [0..T)
    std::vector<float> S_full(H * DK * DV, 0.0f);
    replay_gdn_state_exact_fp32(S_full.data(), k.data(), v.data(), beta.data(), glog.data(), T, dims);

    // 2. FrontierReplay: checkpoint at `split`, then state-only replay [split..T)
    std::vector<float> S_split(H * DK * DV, 0.0f);
    replay_gdn_state_exact_fp32(S_split.data(), k.data(), v.data(), beta.data(), glog.data(), split, dims);
    replay_gdn_state_exact_fp32(
        S_split.data(),
        k.data() + split * H * DK,
        v.data() + split * H * DV,
        beta.data() + split * H,
        glog.data() + split * H,
        T - split,
        dims
    );

    double err_exact = gdn_state_rel_frob_error(S_full.data(), S_split.data(), S_full.size());
    std::cout << "FrontierReplay exact checkpoint rel_err = " << err_exact << "\n";
    assert(err_exact < 1e-6);

    // 3. Verify suffix-only replay from S=0 has nonzero error when decay is small
    std::vector<float> S_suffix(H * DK * DV, 0.0f);
    replay_gdn_state_exact_fp32(
        S_suffix.data(),
        k.data() + split * H * DK,
        v.data() + split * H * DV,
        beta.data() + split * H,
        glog.data() + split * H,
        T - split,
        dims
    );
    double err_suffix = gdn_state_rel_frob_error(S_full.data(), S_suffix.data(), S_full.size());
    std::cout << "Suffix-only replay rel_err = " << err_suffix << "\n";
    assert(err_suffix > 1e-5);

    // 4. Verify stack fast-path (DV=128, Qwen4 native) and heap fallback (DV=192 > 128)
    for (uint32_t dv_test : {128u, 192u}) {
        GdnReplayDims d2{2, 16, dv_test};
        const size_t T2 = 17, split2 = 7;
        std::vector<float> k2(T2 * d2.n_heads * d2.d_k), v2(T2 * d2.n_heads * d2.d_v);
        std::vector<float> b2(T2 * d2.n_heads), g2(T2 * d2.n_heads);
        for (auto& x : k2) x = nd(rng);
        for (auto& x : v2) x = nd(rng);
        for (auto& x : b2) x = ud_b(rng);
        for (auto& x : g2) x = ud_g(rng);
        std::vector<float> sf(d2.n_heads * d2.d_k * d2.d_v, 0.0f);
        std::vector<float> ss(d2.n_heads * d2.d_k * d2.d_v, 0.0f);
        replay_gdn_state_exact_fp32(sf.data(), k2.data(), v2.data(), b2.data(), g2.data(), T2, d2);
        replay_gdn_state_exact_fp32(ss.data(), k2.data(), v2.data(), b2.data(), g2.data(), split2, d2);
        replay_gdn_state_exact_fp32(
            ss.data(),
            k2.data() + split2 * d2.n_heads * d2.d_k,
            v2.data() + split2 * d2.n_heads * d2.d_v,
            b2.data() + split2 * d2.n_heads,
            g2.data() + split2 * d2.n_heads,
            T2 - split2,
            d2
        );
        double e2 = gdn_state_rel_frob_error(sf.data(), ss.data(), sf.size());
        assert(e2 < 1e-6);
    }

    std::cout << "test_prefix_replay PASS\n";
    return 0;
}
