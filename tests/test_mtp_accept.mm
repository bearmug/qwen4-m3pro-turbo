// test_mtp_accept.mm - B4: MTP speculative decoding (prefill_with_mtp + decode_speculative) vs the B3 greedy path.
//   1. Parity + acceptance on 4 golden prompts (64 tokens each; token 0 = prefill output, 63 follow).
//   2. Warm speed benchmark (128 new tokens on code_1k_01 / reason_1k_01; 1 untimed warmup + 2 timed runs each).
//   3. Compact GPU Top-32 + lossless sampler tests and seeded stochastic A/B (one mode per invocation).
// Gates: exact greedy parity; avg acceptance >= 40%; warm speed >= 75 tok/s; RSS < 1200 MiB.
#import <Foundation/Foundation.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/engine.h"
#include "../src/metal_ctx.h"
#include "npy_reader.h"
#include "test_paths.h"

using namespace qwen4;

static const char* kModelDir = qwen4::test_model_dir();
static const char* kGoldenDir = "./golden_ref";

static int g_fail = 0;
#define CHECK(cond, ...)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            ++g_fail;                                                     \
            std::printf("FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
            std::printf(__VA_ARGS__);                                     \
            std::printf("\n");                                            \
        }                                                                 \
    } while (0)

static constexpr int kSteps = 64;
static constexpr double kMinAccept = 40.0;
static constexpr double kMinTps = 75.0;
static constexpr double kMaxRssMiB = 1200.0;

static std::vector<TopKItem> cpu_top32(const float* logits, uint32_t n) {
    std::vector<TopKItem> out;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isnan(logits[i])) out.push_back({logits[i], i});
    }
    const size_t k = std::min<size_t>(out.size(), kTop32);
    std::partial_sort(out.begin(), out.begin() + k, out.end(), [](const TopKItem& a, const TopKItem& b) {
        return a.val != b.val ? a.val > b.val : a.idx < b.idx;
    });
    out.resize(k);
    return out;
}

static double compare_distribution(const float* logits, uint32_t n, const TopKItem* top, int count,
                                   const SamplingParams& sp, uint32_t cut = 0, uint32_t special = 0) {
    const auto full = build_distribution(logits, n, sp);
    const auto sparse = build_sparse_distribution(top, count, sp, n);
    CHECK(full.items.size() == sparse.items.size(), "support sizes: %zu vs %zu", full.items.size(),
          sparse.items.size());
    double error = 0.0;
    for (size_t j = 0; j < std::min(full.items.size(), sparse.items.size()); ++j) {
        const auto& c = full.items[j];
        const int32_t id = cut && uint32_t(c.id) >= cut ? int32_t(special + c.id - cut) : c.id;
        CHECK(id == sparse.items[j].id, "support ID %d != %d", id, sparse.items[j].id);
        error = std::max(error, std::abs(double(c.val) - sparse.items[j].val));
    }
    CHECK(error < 1e-5, "probability parity error %.7g", error);
    return error;
}

static void check_sampler() {
    std::mt19937_64 rng(318);
    std::normal_distribution<float> normal(0, 3);
    float logits[511];
    double max_error = 0.0;
    for (int j = 0; j < 100; ++j) {
        for (auto& v : logits) v = normal(rng);
        const auto items = cpu_top32(logits, 511);
        max_error = std::max(max_error, compare_distribution(logits, 511, items.data(), kTop32, {1, .95f, 20}));
        max_error = std::max(max_error, compare_distribution(logits, 511, items.data(), kTop32, {.7f, .8f, 32, .03f}));
        max_error = std::max(max_error, compare_distribution(logits, 511, items.data(), kTop32, {2, 1, 1}));
    }
    std::printf("sparse/full distribution parity: max error %.7g\n", max_error);

    constexpr int draws = 50000;
    const Candidate q_items[] = {{0, .70f}, {1, .14f}, {2, .09f}, {4, .07f}};
    SparseDist q;
    CandidateDist full_q;
    for (Candidate c : q_items) {
        q.items.push_back(c);
        full_q.items.push_back(c);
    }
    std::uniform_real_distribution<double> uniform(0, 1);
    for (bool skewed : {false, true}) {
        SparseDist p;
        CandidateDist full_p;
        const float probs[4] = {.25f, skewed ? .05f : .25f, skewed ? .02f : .25f, skewed ? .68f : .25f};
        for (int i = 0; i < 4; ++i) {
            p.items.push_back({i, probs[i]});
            full_p.items.push_back({i, probs[i]});
        }
        std::mt19937_64 trial_rng(318), full_rng(318);
        int counts[5]{};
        int accepted = 0;
        bool paths_match = true;
        for (int i = 0; i < draws; ++i) {
            const auto [id, q_prob] = sample_sparse(q, trial_rng);
            const bool accept = uniform(trial_rng) < speculative_alpha(p, q, id);
            accepted += accept;
            const int32_t token = accept ? id : sample_residual_sparse(p, q, trial_rng);
            if (token >= 0 && token < 5) ++counts[token];
            else paths_match = false;
            const int32_t full_id = draw_distribution(full_q, distribution_mass(full_q), full_rng).id;
            const bool full_accept = uniform(full_rng) < speculative_alpha(full_p, full_q, full_id);
            const int32_t full_token = full_accept ? full_id : sample_residual_full(full_p, full_q, 5, full_rng);
            paths_match &= id == full_id && q_prob > 0 && accept == full_accept && token == full_token;
        }
        double l1 = 0.0, overlap = 0.0;
        for (int id = 0; id < 5; ++id) {
            const double pd = p.prob_of(id) / distribution_mass(p);
            l1 += std::abs(double(counts[id]) / draws - pd);
            overlap += std::min(pd, q.prob_of(id) / distribution_mass(q));
        }
        std::printf("lossless MC (%s, %d draws): L1 %.6f | TV %.6f | accept %.4f%% (expected %.4f%%)\n",
                    skewed ? "skewed" : "uniform", draws, l1, l1 / 2, 100.0 * accepted / draws, 100 * overlap);
        CHECK(l1 < .01 && counts[4] == 0, "empirical target mismatch L1=%.6f", l1);
        CHECK(std::abs(double(accepted) / draws - overlap) < .01, "empirical acceptance mismatch");
        CHECK(paths_match, "sparse and full rejection samplers differ");
    }
    CHECK(speculative_alpha(q, q, 0) == 1 && speculative_alpha(q, q, 3) == 0, "identical and zero-mass cases");
    SparseDist disjoint;
    disjoint.items.push_back({3, 1.f});
    CHECK(speculative_alpha(disjoint, q, 0) == 0 && sample_residual_sparse(disjoint, q, rng) == 3,
          "disjoint supports must reject and emit from p");
}

// Fixed-u CPU reference: build_sparse_distribution + the same CDF walk as sample_sparse (u in [0, 1) scaled by mass).
static int32_t cpu_sample_fixed_u(const TopKItem* items, const SamplingParams& sp, size_t vocab, double u) {
    const SparseDist d = build_sparse_distribution(items, kTop32, sp, vocab);
    if (d.items.size() == 1) return d.items[0].id;
    const double target = u * distribution_mass(d);
    double cum = 0.0;
    Candidate last{};
    for (const Candidate& c : d.items) {
        if (c.val <= 0.0f) continue;
        cum += c.val;
        if (target < cum) return c.id;
        last = c;
    }
    return last.id;
}

static bool check_gpu_sampler(MetalCtx& ctx) {
    std::string err;
    const auto pso = ctx.pipeline("mtp_verify.metal", "sample_top32_gpu", &err);
    if (!pso) {
        CHECK(false, "sample_top32_gpu pipeline: %s", err.c_str());
        return false;
    }
    struct Params { float inv_temp, top_p, min_p, u; uint32_t top_k, vocab, p0, p1; };
    static_assert(sizeof(Params) == 32);
    const auto in = ctx.alloc_buffer(kTop32 * sizeof(TopKItem));
    const auto out_copy = ctx.alloc_buffer(kTop32 * sizeof(TopKItem));
    const auto out_tok = ctx.alloc_buffer(sizeof(int32_t));
    if (!in.ok() || !out_copy.ok() || !out_tok.ok()) {
        CHECK(false, "sampler test buffer allocation failed");
        return false;
    }
    std::mt19937_64 rng(2718);
    std::normal_distribution<float> normal(0, 3);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const SamplingParams sps[] = {{1, .95f, 20, 0.f, 318, true}, {.7f, .8f, 32, .03f, 1, true},
                                  {2, 1, 1, 0.f, 1, true}, {1, .5f, 8, .1f, 1, true}};
    constexpr uint32_t vocab = 511;
    int mismatches = 0, total = 0;
    for (int j = 0; j < 100; ++j) {
        float logits[vocab];
        for (auto& v : logits) v = normal(rng);
        const auto items = cpu_top32(logits, vocab);
        std::memcpy(in.data(), items.data(), kTop32 * sizeof(TopKItem));
        const SamplingParams& sp = sps[j % 4];
        const double ud = uni(rng);
        const float u = static_cast<float>(ud);
        const Params p{1.0f / sp.temperature, sp.top_p, sp.min_p, u, uint32_t(sp.top_k), vocab, 0, 0};
        id<MTLCommandBuffer> cb = [ctx.queue3() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:in.buf offset:0 atIndex:0];
        [enc setBuffer:out_tok.buf offset:0 atIndex:1];
        [enc setBuffer:out_copy.buf offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            CHECK(false, "sample_top32_gpu command failed");
            return false;
        }
        const int32_t got = *static_cast<const int32_t*>(out_tok.data());
        const int32_t want = cpu_sample_fixed_u(items.data(), sp, vocab, double(u));
        ++total;
        if (got != want) {
            ++mismatches;
            std::printf("  sampler mismatch draw %d: gpu=%d cpu=%d u=%.9f\n", j, got, want, double(u));
        }
        CHECK(std::memcmp(out_copy.data(), in.data(), kTop32 * sizeof(TopKItem)) == 0, "out_copy differs");
    }
    std::printf("GPU sample_top32_gpu vs CPU build_sparse_distribution+sample: %d/%d identical tokens\n",
                total - mismatches, total);
    CHECK(mismatches == 0, "%d GPU/CPU sampler mismatches", mismatches);
    return true;
}

static bool check_gpu_top32() {
    MetalCtx ctx;
    std::string err;
    if (!ctx.init(QWEN4_SHADERS_DIR, false, &err)) {
        CHECK(false, "Top-32 Metal init: %s", err.c_str());
        return false;
    }
    std::mt19937_64 rng(318);
    std::normal_distribution<float> normal(1, 4);
    auto run = [&](uint32_t m, uint32_t n, uint32_t cut, bool remap) {
        const auto s1 = ctx.pipeline("mtp_verify.metal", remap ? "topk32_remap_stage1" : "topk32_batch_stage1", &err);
        const auto s2 = ctx.pipeline("mtp_verify.metal", remap ? "topk32_remap_stage2" : "topk32_batch_stage2", &err);
        if (!s1 || !s2) {
            CHECK(false, "Top-32 pipelines: %s", err.c_str());
            return false;
        }
        const TopKParams p{n, top32_parts(n), cut, Qwen4Engine::kEosEndoftext};
        const auto logits = ctx.alloc_buffer(size_t(m) * n * sizeof(float));
        const auto partial = ctx.alloc_buffer(m * p.parts * kTop32PartialStride * sizeof(TopKItem));
        const auto out = ctx.alloc_buffer(m * kTop32 * sizeof(TopKItem));
        if (!logits.ok() || !partial.ok() || !out.ok()) {
            CHECK(false, "Top-32 test buffer allocation failed");
            return false;
        }
        auto* in = static_cast<float*>(logits.data());
        for (uint32_t i = 0; i < m * n; ++i) in[i] = normal(rng);
        if (m >= 4) {
            // Make row 1's cutoff a tie and put row 2's winners in one tile.
            for (uint32_t i = 0; i < 64; ++i) {
                in[n + 1001 * i] = 100.f;
                in[2 * n + n - 128 + i] = 100.f + i;
            }
            in[2 * n - 1] = NAN;
            in[3 * n] = INFINITY;
        }
        if (cut) {
            for (uint32_t i = 0; i < 48; ++i) in[n - 1 - i] = 100.f + i;
            in[cut - 1] = 200.f;
        }
        if (n < kTop32) {
            in[0] = NAN;
            in[1] = -0.f;
            in[2] = 0.f;
            in[3] = -INFINITY;
        }
        const MTLSize tg = MTLSizeMake(kTop32Threads, 1, 1);
        double gpu_ms = 0;
        for (int i = 0; i < 12; ++i) @autoreleasepool {
            // Timestamp only these two GPU dispatches (no model, CPU sampling or queue wait time).
            id<MTLCommandBuffer> cb = [ctx.queue3() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:s1];
            [enc setBuffer:logits.buf offset:0 atIndex:0];
            [enc setBuffer:partial.buf offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(p.parts, m, 1) threadsPerThreadgroup:tg];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:s2];
            [enc setBuffer:partial.buf offset:0 atIndex:0];
            [enc setBuffer:out.buf offset:0 atIndex:1];
            [enc setBuffer:logits.buf offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(m, 1, 1) threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                CHECK(false, "Top-32 GPU command failed: %s", cb.error.localizedDescription.UTF8String);
                return false;
            }
            if (i >= 2) gpu_ms += 1000.0 * (cb.GPUEndTime - cb.GPUStartTime) / 10;
        }
        const auto* got = static_cast<const TopKItem*>(out.data());
        for (uint32_t r = 0; r < m; ++r) {
            auto want = cpu_top32(in + size_t(r) * n, n);
            for (uint32_t j = 0; j < kTop32; ++j) {
                auto exp = j < want.size() ? want[j] : TopKItem{-INFINITY, UINT32_MAX};
                if (cut && exp.idx >= cut && exp.idx != UINT32_MAX) exp.idx = p.special_base + exp.idx - cut;
                const auto& a = got[r * kTop32 + j];
                CHECK(a.idx == exp.idx && std::bit_cast<uint32_t>(a.val) == std::bit_cast<uint32_t>(exp.val),
                      "Top-32 row %u rank %u: got (%u, %.8g), expected (%u, %.8g)",
                      r, j, a.idx, a.val, exp.idx, exp.val);
            }
            compare_distribution(in + size_t(r) * n, n, got + r * kTop32, kTop32, {1, .95f, 20}, cut, p.special_base);
        }
        std::printf("GPU Top-32 vs partial_sort (%s M=%u N=%u cut=%u): %.4f ms (2 dispatches)\n",
                    remap ? "draft" : "target", m, n, cut, gpu_ms);
        return true;
    };
    return run(4, 248320, 0, false) && run(1, 98304 + 276, 98304, true) &&
           run(1, 248320, 0, true) && run(1, 17, 0, false) && check_gpu_sampler(ctx);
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
        if (err) *err = "unsupported id dtype " + a.descr + " in " + path;
        return false;
    }
    return true;
}

static double top2_margin(const float* lg, size_t n) {
    float b1 = -INFINITY, b2 = -INFINITY;
    for (size_t i = 0; i < n; ++i) {
        const float v = lg[i];
        if (v > b1) {
            b2 = b1;
            b1 = v;
        } else if (v > b2) {
            b2 = v;
        }
    }
    return static_cast<double>(b1) - static_cast<double>(b2);
}

// B3 baseline: reset + prefill + (n-1) decode_one. When replay_logits != null, also records the logits margin that
// produced each token (margin[i] = top1-top2 of the logits that chose got[i]).
static bool run_b3(Qwen4Engine& eng, const std::vector<int32_t>& ids, int n, std::vector<int32_t>* got,
                   std::vector<double>* margin) {
    std::string err;
    eng.reset_cache();
    got->assign(static_cast<size_t>(n), -1);
    margin->assign(static_cast<size_t>(n), 0.0);
    int32_t tok = -1;
    double ms = 0;
    if (!eng.prefill(ids.data(), ids.size(), &tok, &ms, &err)) {
        std::printf("  b3 prefill: %s\n", err.c_str());
        return false;
    }
    (*got)[0] = tok;
    (*margin)[0] = top2_margin(eng.last_logits(), eng.vocab_size());
    for (int s = 1; s < n; ++s) {
        int32_t nx = -1;
        if (!eng.decode_one((*got)[static_cast<size_t>(s - 1)], &nx, &ms, &err)) {
            std::printf("  b3 decode %d: %s\n", s, err.c_str());
            return false;
        }
        (*got)[static_cast<size_t>(s)] = nx;
        (*margin)[static_cast<size_t>(s)] = top2_margin(eng.last_logits(), eng.vocab_size());
    }
    return true;
}

// B4: reset + prefill_with_mtp + decode_speculative(n-1); result[0] is the prefill token.
static bool run_b4(Qwen4Engine& eng, const std::vector<int32_t>& ids, uint32_t n, std::vector<int32_t>* got,
                   SpecStats* st, double* prefill_ms) {
    std::string err;
    eng.reset_cache();
    int32_t first = -1;
    if (!eng.prefill_with_mtp(ids.data(), ids.size(), &first, prefill_ms, &err)) {
        std::printf("  b4 prefill_with_mtp: %s\n", err.c_str());
        return false;
    }
    std::vector<int32_t> rest;
    if (!eng.decode_speculative(first, n - 1, &rest, st, &err)) {
        std::printf("  b4 decode_speculative: %s\n", err.c_str());
        return false;
    }
    got->clear();
    got->push_back(first);
    got->insert(got->end(), rest.begin(), rest.end());
    return true;
}

static bool run_stochastic(Qwen4Engine& eng, const std::vector<int32_t>& ids, const SamplingParams& sp,
                           uint32_t n, SpecStats* st) {
    std::string err;
    eng.reset_cache();
    int32_t first = -1;
    std::vector<int32_t> tokens;
    if (!eng.prefill_with_mtp(ids.data(), ids.size(), &first, nullptr, &err)) {
        CHECK(false, "stochastic prefill: %s", err.c_str());
        return false;
    }
    std::mt19937_64 rng(sp.seed);
    if (!eng.decode_speculative_ex(first, n, sp, rng, &tokens, st, &err, false)) {
        CHECK(false, "stochastic decode: %s", err.c_str());
        return false;
    }
    CHECK(tokens.size() == n && st->tokens_emitted == n && eng.position() == ids.size() + n,
          "stochastic state mismatch: %zu outputs, %u emitted, pos=%u", tokens.size(), st->tokens_emitted,
          eng.position());
    CHECK(std::all_of(tokens.begin(), tokens.end(), [&](int32_t id) { return id >= 0 && size_t(id) < eng.vocab_size(); }),
          "stochastic decode returned out-of-vocab ID");
    CHECK(n == 1 ? st->rounds == 0 : st->drafts_proposed > 0, "unexpected stochastic round count");
    return true;
}

int main() {
    @autoreleasepool {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        check_sampler();
        if (!check_gpu_top32() || g_fail) return 1;
        std::string err;
        Qwen4Engine eng;
        std::printf("loading engine...\n");
        bool ok = eng.init(kModelDir, QWEN4_SHADERS_DIR, 4096, &err);
        CHECK(ok, "engine init: %s", err.c_str());
        if (!ok) return 1;
        std::printf("engine ready, RSS %.1f MiB\n", Qwen4Engine::rss_mib());
        double max_rss = Qwen4Engine::rss_mib();

        const char* names[4] = {"short_smoke_01", "reason_1k_01", "code_1k_01", "tool_1k_01"};
        std::vector<std::vector<int32_t>> prompts(4);
        for (int i = 0; i < 4; ++i) {
            if (!load_ids(std::string(kGoldenDir) + "/" + names[i] + "/prompt_ids.npy", &prompts[static_cast<size_t>(i)],
                          &err)) {
                std::printf("load %s: %s\n", names[i], err.c_str());
                return 1;
            }
        }

        // ---- 1. parity + acceptance ----
        std::printf("== B4 parity vs B3 (64 tokens: prefill token + 63 generated)\n");
        double acc_sum = 0.0;
        int acc_n = 0;
        int total_matches = 0;
        for (int i = 0; i < 4; ++i) {
            const std::vector<int32_t>& ids = prompts[static_cast<size_t>(i)];
            std::vector<int32_t> b3, b4;
            std::vector<double> margin;
            SpecStats st;
            double pms = 0;
            if (!run_b3(eng, ids, kSteps, &b3, &margin)) {
                CHECK(false, "%s B3 run failed", names[i]);
                continue;
            }
            if (!run_b4(eng, ids, kSteps, &b4, &st, &pms) || b4.size() != static_cast<size_t>(kSteps)) {
                CHECK(false, "%s B4 run failed (got %zu tokens)", names[i], b4.size());
                continue;
            }
            int match = 0;
            for (int s = 0; s < kSteps; ++s) {
                if (b3[static_cast<size_t>(s)] == b4[static_cast<size_t>(s)]) {
                    ++match;
                } else {
                    std::printf("    mismatch step %d: b3=%d b4=%d b3_margin=%.5f\n", s, b3[static_cast<size_t>(s)],
                                b4[static_cast<size_t>(s)], margin[static_cast<size_t>(s)]);
                }
            }
            const double acc = st.drafts_proposed ? 100.0 * st.drafts_accepted / st.drafts_proposed : 0.0;
            const double tpr = st.rounds ? static_cast<double>(st.tokens_emitted) / st.rounds : 0.0;
            std::printf("[%-15s] match=%d/%d | accept %.1f%% (%u/%u) | %.2f tok/round (%u rounds) | draft %.1f verify "
                        "%.1f rollback %.1f ms total %.1f ms | prefill %.1f ms\n",
                        names[i], match, kSteps, acc, st.drafts_accepted, st.drafts_proposed, tpr, st.rounds,
                        st.draft_ms, st.verify_ms, st.rollback_ms, st.total_ms, pms);
            total_matches += match;
            CHECK(match == kSteps, "%s: only %d/%d tokens match", names[i], match, kSteps);
            if (st.drafts_proposed) {
                acc_sum += acc;
                ++acc_n;
            }
            max_rss = std::max(max_rss, Qwen4Engine::rss_mib());
        }
        std::printf("  exact greedy parity: %d/%d\n", total_matches, 4 * kSteps);
        const double avg_acc = acc_n ? acc_sum / acc_n : 0.0;
        std::printf("  average acceptance: %.1f%% (gate >= %.0f%%)\n", avg_acc, kMinAccept);
        CHECK(avg_acc >= kMinAccept, "average acceptance %.1f%% < %.0f%%", avg_acc, kMinAccept);

        // ---- 2. warm speed ----
        std::printf("== warm speed (128 new tokens; 1 untimed warmup + 2 timed runs per prompt)\n");
        const int bench_idx[2] = {2, 1};  // code_1k_01, reason_1k_01
        double tps_sum = 0.0;
        int tps_n = 0;
        for (int bi = 0; bi < 2; ++bi) {
            const int pi = bench_idx[bi];
            const std::vector<int32_t>& ids = prompts[static_cast<size_t>(pi)];
            std::vector<int32_t> got;
            SpecStats st;
            double pms = 0;
            if (!run_b4(eng, ids, 129, &got, &st, &pms)) {  // warmup (prefill token + 128 new)
                CHECK(false, "%s warmup failed", names[pi]);
                continue;
            }
            for (int r = 0; r < 2; ++r) {
                SpecStats s2;
                if (!run_b4(eng, ids, 129, &got, &s2, &pms)) {
                    CHECK(false, "%s timed run %d failed", names[pi], r);
                    continue;
                }
                const double tps = s2.total_ms > 0 ? s2.tokens_emitted / (s2.total_ms / 1000.0) : 0.0;
                const double acc = s2.drafts_proposed ? 100.0 * s2.drafts_accepted / s2.drafts_proposed : 0.0;
                const double tpr = s2.rounds ? static_cast<double>(s2.tokens_emitted) / s2.rounds : 0.0;
                std::printf("[%-15s run %d] %.2f tok/s | %.2f tok/round | accept %.1f%% | draft %.1f verify %.1f "
                            "rollback %.1f total %.1f ms | RSS %.1f MiB\n",
                            names[pi], r, tps, tpr, acc, s2.draft_ms, s2.verify_ms, s2.rollback_ms, s2.total_ms,
                            Qwen4Engine::rss_mib());
                tps_sum += tps;
                ++tps_n;
                max_rss = std::max(max_rss, Qwen4Engine::rss_mib());
            }
        }
        const double avg_tps = tps_n ? tps_sum / tps_n : 0.0;
        std::printf("  average warm decode: %.2f tok/s (gate >= %.1f)\n", avg_tps, kMinTps);
        CHECK(avg_tps >= kMinTps, "average warm decode %.2f tok/s < %.1f", avg_tps, kMinTps);

        const char* mode = std::getenv("QWEN4_SAMPLED_DRAFT");
        const bool sampled = !mode || std::strcmp(mode, "0") != 0;
        const SamplingParams sp{1.f, .95f, 20, 0.f, 318, true};
        constexpr uint32_t n = 512;
        std::printf("== stochastic A/B: QWEN4_SAMPLED_DRAFT=%d temp=1.0 top_p=0.95 top_k=20 seed=318 (%u tokens)\n",
                    sampled, n);
        for (const int pi : bench_idx) {
            SpecStats st;
            if (!run_stochastic(eng, prompts[pi], sp, n, &st)) continue;
            std::printf("[%s draft=%d] accept %.6f%% (%u/%u) | %.4f tok/s | host sampling %.6f ms/round | "
                        "draft %.4f ms/round (%.1f ms total) verify %.4f ms/round (%.1f ms total)\n",
                        names[pi], sampled, 100.0 * st.drafts_accepted / st.drafts_proposed,
                        st.drafts_accepted, st.drafts_proposed,
                        1000.0 * st.tokens_emitted / st.total_ms, st.sampling_ms / st.rounds,
                        st.draft_ms / st.rounds, st.draft_ms, st.verify_ms / st.rounds, st.verify_ms);
            max_rss = std::max(max_rss, Qwen4Engine::rss_mib());
        }
        for (const int k : {0, 33, 32}) {
            const SamplingParams edge{.7f, .9f, k, .02f, 318, true};
            const uint32_t count = k == 32 ? 1 : 12;
            SpecStats st;
            if (run_stochastic(eng, prompts[0], edge, count, &st))
                std::printf("sampling edge: top_k=%d, emitted %u/%u\n", k, st.tokens_emitted, count);
        }
        std::printf("  peak RSS: %.1f MiB (gate < %.0f)\n", max_rss, kMaxRssMiB);
        CHECK(Qwen4Engine::rss_mib() < kMaxRssMiB && max_rss < kMaxRssMiB, "RSS %.1f MiB >= %.0f", max_rss, kMaxRssMiB);

        std::printf("%s (%d failure%s)\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail, g_fail == 1 ? "" : "s");
    }
    return g_fail == 0 ? 0 : 1;
}
