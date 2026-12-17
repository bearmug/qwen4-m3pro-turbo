// engine.mm - Qwen4 40-layer engine: one Metal 4 command buffer per decode/prefill-chunk step.
// See engine.h. All kernels live in shaders/*.metal; this file owns weight binding, buffer layout,
// dispatch order + barriers, per-layer state ping-pong, and the HyperConnection write schedule.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "engine.h"
#include "json_mini.h"
#include "prefix_cache_disk.h"
#include "prefix_cache_radix.h"
#include "metal_ctx.h"
#include "ple_prefetch.h"
#include "safetensors.h"
#include "think_guard.h"
#include "mtp.h"
#include "dflash.h"
#include "lookup_index.h"
#include "tokenizer.h"
#include "../shaders/qmm_common.h"

namespace qwen4 {

namespace {

constexpr uint32_t kLayers = 40;
constexpr uint32_t kHid = 2048;
constexpr uint32_t kHyper = 8192;  // 4 streams x 2048
constexpr uint32_t kMaxK = 7;  // max speculative draft depth K; verify / rollback rows M = K + 1 <= 8
constexpr uint32_t kMaxM = kMaxK + 1;  // speculative-verify / rollback rows only
constexpr uint32_t kCatchupStageRows = 64;  // host-staged MTP catch-up window across SAMD streaks
constexpr uint32_t kVocab = 248320;
constexpr uint32_t kConvDim = 8192, kHk = 16, kHv = 32, kDk = 128;
constexpr uint32_t kVdim = 4096;
constexpr uint32_t kQsaHq = 16, kQsaD = 256, kIdxD = 128, kTopk = 512;
constexpr uint32_t kQsaGroups = 4;  // Q8/g64: 256 / 64 scale groups per K/V head row
constexpr uint32_t kPleState = 9;
constexpr int32_t kEos = 248044;
constexpr uint32_t kLmHeadN = kVocab;

// ---- host mirrors of the shader uniform structs (byte-for-byte) ----
struct HcParams { uint32_t M, has_write, has_combine, hc_norm_rem; };
struct GdnParams { uint32_t M, conv_w_rem, a_log_rem, dt_bias_rem, norm_w_rem, p0, p1, p2; };
struct QsaParams {
    uint32_t M, offset, cache_stride, num_blocks, first_new_block, sparse, score_stride;
    uint32_t q_norm_rem, k_norm_rem, iq_norm_rem, ik_norm_rem, _pad;
    float inv_freq[32];
};
static_assert(sizeof(QsaParams) == 48 + 128, "QsaParams layout");
struct PleParams { uint32_t M, nk_rem, nq_rem, nc_rem, conv_rem, p0, p1, p2; };
struct EmbedBatchParams {
    uint32_t M, K, bits, gs_shift, w_rem, s_rem, b_rem, w_stride_u32, s_stride_u16, tile_hc, p0, p1;
};
static_assert(sizeof(EmbedBatchParams) == 48, "EmbedBatchParams layout");
struct HcWriteParams { uint32_t M, K, S, pad; };
struct HcUpMixParams {
    uint32_t K, group, bits, gs_shift, w_rem, s_rem, b_rem, w_stride_u32, s_stride_u16, has_combine, _p1, _p2;
};
static_assert(sizeof(HcUpMixParams) == 48, "HcUpMixParams layout");
struct ArgmaxParams { uint32_t N, row_offset, p0, p1; };
struct HQT {
    uint64_t w, s, b;
    uint32_t w_rem, s_rem, b_rem, pad;
};
struct MoeHost {
    HQT t[8];  // router, sw_gate, sw_up, sw_down, sh_gate, sh_up, sh_down, sh_egate
    uint32_t M, u_max, p0, p1;
};
static_assert(sizeof(HQT) == 40, "HQT layout");
static_assert(sizeof(MoeHost) == 336, "MoeParams layout");
struct RollbackParams { uint32_t a, p0, p1, p2; };
struct SliceCopyParams { uint32_t src_off, dst_off, count, p0; };
struct ArgmaxBatchParams { uint32_t M, N, parts, p0; };
struct AttnCalib {
    const Qwen4Engine::AttnCalibPositions& positions;
    // Offsets in floats; zero means this projection is not a target.
    std::array<uint32_t, kLayers> mixed{}, qgated{};
};
enum class VerifyOutput { Argmax, Top32, Logits };
static_assert(sizeof(RollbackParams) == 16, "RollbackParams layout");
static_assert(sizeof(SliceCopyParams) == 16, "SliceCopyParams layout");
static_assert(sizeof(ArgmaxBatchParams) == 16, "ArgmaxBatchParams layout");
static_assert(offsetof(HcUpMixParams, _p1) == 40, "HcUpMixParams M slot");
struct HcDownInjParams {
    uint32_t M, K, N_down, N_inj, bits, gs_shift;
    uint32_t d_w_rem, d_s_rem, d_b_rem, d_w_stride, d_s_stride, has_inj;
    uint32_t i_w_rem, i_s_rem, i_b_rem, i_w_stride, i_s_stride, p0, p1, p2;
};
static_assert(sizeof(HcDownInjParams) == 80, "HcDownInjParams layout");

// ---- weights ----
struct Proj {
    uint32_t bits = 0, gs_shift = 0, K = 0, N = 0, w_stride = 0, s_stride = 0;
    TensorGpuView w, s, b;
};
struct HcW {
    TensorGpuView norm;
    Proj down, up, inject;
    bool has_inject = false;
};
struct GdnW {
    Proj qkv, z, a, b, out;
    TensorGpuView conv_w, a_log, dt_bias, norm_w;
};
struct QsaW {
    Proj q, k, v, o, qk;
    TensorGpuView qn, kn, iqn, ikn;
};
// Unmerged FP16 LoRA adapter bound to one trunk linear (a/b = GPU addresses of FP16 [r,K] / [N,r]).
struct LoraAd {
    uint64_t a = 0, b = 0;
    uint32_t r = 0, K = 0, N = 0;
    bool on = false;
};
struct LoraParams {
    uint32_t M, K, N, r;
    float scale;
    uint32_t p0, p1, p2;
};
static_assert(sizeof(LoraParams) == 32, "LoraParams layout");
struct LayerState {
    // GDN state (ping-pong)
    GpuBuffer conv[2], rec[2];
    // QSA caches
    GpuBuffer kc, vc, ikc, ipos, bkeys;
    // N3 (--kv-q8): kc/vc are int8 [2,S,256]; kc_s/vc_s are FP16 per-64-group scales [2,S,4]. Empty when kv_q8 == false.
    GpuBuffer kc_s, vc_s;
};
struct Layer : LayerState {
    HcW attn_hc, mlp_hc;
    bool is_qsa = false;
    GdnW gdn;
    QsaW qsa;
    MoeHost moe{};
    uint32_t modes_p0 = 0, modes_p1 = 0;  // MoDES per-layer pruning policy (decode only)
    // Spec-verify capture (GDN layers only): inputs needed to replay the first `a` tokens on rollback.
    GpuBuffer rb_mixed, rb_qn, rb_kn, rb_conv, rb_g, rb_beta;
    // Unmerged LoRA adapters (all `on == false` unless --lora is given).
    LoraAd lq, lk, lv, lo;         // QSA: q/k/v/o_proj
    LoraAd lqkv, lz, lout;         // GDN: in_proj_qkv / in_proj_z / out_proj
};
struct PleW {
    Proj key, val;
    TensorGpuView nk, nq, nc, cw;
};

GdnRecCodec prefix_gdn_codec() {
    if (const char* raw = std::getenv("QWEN4_RADIX_GDN_CODEC")) {
        if (auto codec = parse_gdn_rec_codec(raw)) return *codec;
        std::fprintf(stderr, "[prefix-radix] invalid QWEN4_RADIX_GDN_CODEC=%s; using fp32\n", raw);
    }
    return GdnRecCodec::kFp32;
}

size_t prefix_ram_budget_bytes() {
    // Zero disables RAM admission without disabling the optional disk tier.
    if (const char* raw = std::getenv("QWEN4_PREFIX_CACHE_MIB")) {
        char* end = nullptr;
        const long long mib = std::strtoll(raw, &end, 10);
        if (end != raw && !*end && mib >= 0 && static_cast<uint64_t>(mib) <= (SIZE_MAX >> 20))
            return static_cast<size_t>(mib) << 20;
    }
    return size_t{1024} << 20;
}

inline uint64_t A(const GpuBuffer& b, size_t off_bytes = 0) { return b.gpu_address() + off_bytes; }
inline uint64_t row_addr(const GpuBuffer& b, uint32_t row, uint32_t width) {
    return A(b, size_t{row} * width * sizeof(float));
}

constexpr uint32_t kMaxBatch = 8;
static_assert(kMaxBatch <= kMaxM);  // shared row-batched decode/MoE scratch
struct BatchSlot {
    std::array<LayerState, kLayers> layers;
    GpuBuffer ple_conv[2];
    uint32_t pos = 0, bank = 0;
    int64_t ple_hist[2] = {kEos, kEos};
    bool valid = true;

    void reset() {
        // Only bank 0 needs initializing; every M=1 state kernel fully writes its output bank.
        for (auto& s : layers) {
            if (!s.conv[0].ok()) continue;
            std::memset(s.conv[0].data(), 0, s.conv[0].size);
            std::memset(s.rec[0].data(), 0, s.rec[0].size);
        }
        std::memset(ple_conv[0].data(), 0, ple_conv[0].size);
        pos = bank = 0;
        ple_hist[0] = ple_hist[1] = kEos;
        valid = true;
    }
};
using BatchRows = std::array<BatchSlot*, kMaxBatch>;
using BatchTiming = Qwen4Engine::BatchStepTiming;
using BatchClock = std::chrono::steady_clock;
double batch_ms_since(BatchClock::time_point start) {
    return std::chrono::duration<double, std::milli>(BatchClock::now() - start).count();
}
struct StatefulEncode {
    BatchTiming* timing;
    BatchClock::time_point start = timing ? BatchClock::now() : BatchClock::time_point{};
    uint32_t dispatches = 0;
    ~StatefulEncode() {
        if (!timing) return;
        timing->stateful_encode_ms += batch_ms_since(start);
        timing->stateful_dispatches += dispatches;
    }
};

struct PrefillProfile {
    double t_embed = 0, t_ple_gpu = 0;
    double t_hc_norm = 0, t_hc_qmm = 0;
    double t_gdn_qmm = 0, t_gdn_other = 0, t_gdn_rec = 0;
    double t_qsa_qmm = 0, t_qsa_prep = 0, t_qsa_sdpa = 0;
    double t_moe_route_sh = 0, t_moe_gu = 0, t_moe_dn = 0, t_moe_red = 0;
    double t_tail = 0;
    double ple_cpu_ms = 0;
    uint64_t sum_tiles = 0;
    uint32_t min_tiles = UINT32_MAX, max_tiles = 0, layers_counted = 0;
};

}  // namespace

struct Qwen4Engine::Impl {
    MetalCtx ctx;
    SafetensorsModel model;
    PlePrefetcher ple;
    Metal4Batch batch;
    uint32_t max_seq = 0;
    std::vector<BatchSlot> batch_slots;
    uint32_t batch_max_seq = 0, batch_logits_rows = 0;
    GpuBuffer batch_logits, batch_ple_normed;
    bool independent_rows = false;  // allow generic M=5..8 qmm fallback without splitting the batch

    // pipelines
    id<MTLComputePipelineState> pso_g1 = nil, pso_g4 = nil, pso_gemm = nil;
    id<MTLComputePipelineState> pso_hc_wn = nil, pso_hc_silu = nil, pso_hc_mix = nil;
    id<MTLComputePipelineState> pso_gconv = nil, pso_gl2 = nil, pso_ggates = nil, pso_grec = nil, pso_gnorm = nil;
    id<MTLComputePipelineState> pso_qprep = nil, pso_qiprep = nil, pso_qpool = nil, pso_qscores = nil,
                                pso_qscores_tiled = nil, pso_qtopk = nil, pso_qsdpa = nil, pso_qsdpa_m4 = nil,
                                pso_qsdpa_sparse8 = nil, pso_qsdpa_sparse8_mma = nil;
    // N3 Q8/g64 KV-cache variants (created only when kv_q8).
    id<MTLComputePipelineState> pso_qprep_q8 = nil, pso_qsdpa_q8 = nil, pso_qsdpa_m4_q8 = nil,
                                pso_qsdpa_sparse8_q8 = nil, pso_qsdpa_sparse8_q8_mma = nil, pso_qsdpa_prefill_q8 = nil;
    id<MTLComputePipelineState> pso_mrouter = nil, pso_mselect = nil, pso_mgateup = nil, pso_mdown = nil,
                                pso_mshgu = nil, pso_mfin = nil;
    id<MTLComputePipelineState> pso_pnorm = nil, pso_pconv = nil;
    id<MTLComputePipelineState> pso_embed = nil, pso_hcw = nil, pso_am1 = nil, pso_am2 = nil;
    id<MTLComputePipelineState> pso_hc_up_mix = nil, pso_moe_down_m1 = nil;
    id<MTLComputePipelineState> pso_mgateup_m1 = nil, pso_gconv_l2_m1 = nil, pso_grec_rms_m1 = nil;
    id<MTLComputePipelineState> pso_hc_up_mix_m4 = nil, pso_mgateup_m4 = nil, pso_mdown_m4 = nil;
    id<MTLComputePipelineState> pso_gconv_replay = nil, pso_pconv_adv = nil, pso_slice = nil, pso_slice_u32 = nil,
                                pso_amb1 = nil, pso_amb2 = nil;
    id<MTLComputePipelineState> pso_top1 = nil, pso_top2 = nil;
    // Step-2 specialized kernels (mtp_verify.metal).
    id<MTLComputePipelineState> pso_g4_q4 = nil, pso_g4_q5 = nil, pso_g4_q6 = nil, pso_g4_q8 = nil;
    id<MTLComputePipelineState> pso_hcup_q4 = nil, pso_hcup_q5 = nil, pso_hcup_q6 = nil, pso_hcup_q8 = nil;
    id<MTLComputePipelineState> pso_mrouter_m4 = nil, pso_mshgu_m4 = nil;
    id<MTLComputePipelineState> pso_sk8_q4 = nil, pso_sk8_q5 = nil, pso_sk8_q6 = nil, pso_sk8_q8 = nil;
    id<MTLComputePipelineState> pso_gconv_l2_m4 = nil;
    id<MTLComputePipelineState> pso_hc_di_q4 = nil, pso_hc_di_q5 = nil, pso_hc_di_q6 = nil, pso_hc_di_q8 = nil;
    // M = 5..8 (K = 4..7) fused speculative-verify variants (mtp_verify.metal *_m6/_m8 & moe_prefill_qmm.metal qmm_gemm_m8_*).
    id<MTLComputePipelineState> pso_g6_q4 = nil, pso_g6_q5 = nil, pso_g6_q6 = nil, pso_g6_q8 = nil;
    id<MTLComputePipelineState> pso_hcup6_q4 = nil, pso_hcup6_q5 = nil, pso_hcup6_q6 = nil, pso_hcup6_q8 = nil;
    id<MTLComputePipelineState> pso_sk8_6_q4 = nil, pso_sk8_6_q5 = nil, pso_sk8_6_q6 = nil, pso_sk8_6_q8 = nil;
    id<MTLComputePipelineState> pso_hc_di6_q4 = nil, pso_hc_di6_q5 = nil, pso_hc_di6_q6 = nil, pso_hc_di6_q8 = nil;
    id<MTLComputePipelineState> pso_mrouter_m6 = nil, pso_mshgu_m6 = nil, pso_mgateup_m6 = nil, pso_mdown_m6 = nil;
    id<MTLComputePipelineState> pso_g8_q4 = nil, pso_g8_q5 = nil, pso_g8_q6 = nil, pso_g8_q8 = nil;
    id<MTLComputePipelineState> pso_g8_mma_q0 = nil, pso_g8_mma_q3 = nil, pso_g8_mma_q4 = nil, pso_g8_mma_q5 = nil,
                                pso_g8_mma_q6 = nil, pso_g8_mma_q8 = nil;
    id<MTLComputePipelineState> pso_g8_hilo_q0 = nil, pso_g8_hilo_q3 = nil, pso_g8_hilo_q4 = nil,
                                pso_g8_hilo_q5 = nil, pso_g8_hilo_q6 = nil, pso_g8_hilo_q8 = nil;
    id<MTLComputePipelineState> pso_g8_sk4_q0 = nil, pso_g8_sk4_q3 = nil, pso_g8_sk4_q4 = nil,
                                pso_g8_sk4_q5 = nil, pso_g8_sk4_q6 = nil, pso_g8_sk4_q8 = nil;
    id<MTLComputePipelineState> pso_g8_sk4_hilo_q0 = nil, pso_g8_sk4_hilo_q3 = nil, pso_g8_sk4_hilo_q4 = nil,
                                pso_g8_sk4_hilo_q5 = nil, pso_g8_sk4_hilo_q6 = nil, pso_g8_sk4_hilo_q8 = nil;
    uint32_t qmm_sk4_max_n = 262144u;
    id<MTLComputePipelineState> pso_hcup_m8 = nil, pso_hcup8_q4 = nil, pso_hcup8_q5 = nil, pso_hcup8_q6 = nil,
                                pso_hcup8_q8 = nil;
    id<MTLComputePipelineState> pso_sk8_8_q4 = nil, pso_sk8_8_q5 = nil, pso_sk8_8_q6 = nil, pso_sk8_8_q8 = nil;
    id<MTLComputePipelineState> pso_hc_di8_q4 = nil, pso_hc_di8_q5 = nil, pso_hc_di8_q6 = nil, pso_hc_di8_q8 = nil;
    id<MTLComputePipelineState> pso_mrouter_m8 = nil, pso_mshgu_m8 = nil, pso_mgateup_m8 = nil, pso_mdown_m8 = nil;
    id<MTLComputePipelineState> pso_mdown_split_m8 = nil, pso_mdown_red_m8 = nil;
    uint32_t moe_down_split = 4u;  // 0: legacy fused_m8, 1: hoisted fused_m8, 2/4/8: 2-row <=28-VGPR split-U + shared slice + reduce
    bool moe_use_m6 = false;       // QWEN4_MOE_USE_M6=1: test existing _m6 gate_up/down for M=5..6
    id<MTLComputePipelineState> pso_grec_rms_m4 = nil, pso_grec_rms_m8 = nil;
    id<MTLComputePipelineState> pso_hc_up_mma_q0 = nil, pso_hc_up_mma_q3 = nil, pso_hc_up_mma_q4 = nil,
                                pso_hc_up_mma_q5 = nil, pso_hc_up_mma_q6 = nil, pso_hc_up_mma_q8 = nil;
    id<MTLComputePipelineState> pso_hc_di_mma_q0 = nil, pso_hc_di_mma_q3 = nil, pso_hc_di_mma_q4 = nil,
                                pso_hc_di_mma_q5 = nil, pso_hc_di_mma_q6 = nil, pso_hc_di_mma_q8 = nil;
    uint32_t qmm_mma_min_m = 5u;
    uint32_t qmm_hilo_mode = 2u;  // 0: fast f16, 1: lm_head only, 2: all (256/256 FP32 greedy parity)
    bool qmm_m8_gemm = true;
    // Prefill kernels (moe_prefill.metal): tiled GEMM, grouped MoE, dense-causal QSA SDPA.
    id<MTLComputePipelineState> pso_gemm_prefill = nil, pso_qsdpa_prefill = nil, pso_gdn_wy_prep = nil,
                                pso_gdn_wy_scan = nil;
    id<MTLComputePipelineState> pso_gemm_prefill_q0 = nil, pso_gemm_prefill_q4 = nil, pso_gemm_prefill_q5 = nil,
                                pso_gemm_prefill_q6 = nil, pso_gemm_prefill_q8 = nil;
    id<MTLComputePipelineState> pso_gemm_bf16_q0 = nil, pso_gemm_bf16_q4 = nil, pso_gemm_bf16_q5 = nil,
                                pso_gemm_bf16_q6 = nil, pso_gemm_bf16_q8 = nil;
    id<MTLComputePipelineState> pso_gemm_bf16_128_q0 = nil, pso_gemm_bf16_128_q4 = nil, pso_gemm_bf16_128_q5 = nil,
                                pso_gemm_bf16_128_q6 = nil, pso_gemm_bf16_128_q8 = nil;
    id<MTLComputePipelineState> pso_hcup_pf_q4 = nil, pso_hcup_pf_q5 = nil, pso_hcup_pf_q6 = nil, pso_hcup_pf_q8 = nil;
    id<MTLComputePipelineState> pso_hcup_bf16_q4 = nil, pso_hcup_bf16_q5 = nil, pso_hcup_bf16_q6 = nil,
                                pso_hcup_bf16_q8 = nil, pso_hcw_f4 = nil;
    id<MTLComputePipelineState> pso_hc_inj_q4 = nil, pso_hc_inj_q5 = nil, pso_hc_inj_q6 = nil, pso_hc_inj_q8 = nil;
    id<MTLComputePipelineState> pso_m_zero = nil, pso_m_router_bf16 = nil, pso_m_route = nil, pso_m_prefix = nil,
                                pso_m_prefix64 = nil, pso_m_scatter = nil, pso_m_gu_q3 = nil, pso_m_dn_q3 = nil,
                                pso_m_gu_bf16_q3 = nil, pso_m_dn_bf16_q3 = nil, pso_m_shsw = nil, pso_m_sh_gu_q8 = nil,
                                pso_m_sh_gu_bf16_q8 = nil, pso_m_sh_egate = nil, pso_m_red = nil, pso_grec_pf = nil;
    // Unmerged FP16 LoRA (lora.metal). lora_loaded == false => zero dispatches/barriers added.
    id<MTLComputePipelineState> pso_lora_a_m6 = nil, pso_lora_b_m6 = nil, pso_lora_a_pf = nil, pso_lora_b_pf = nil;
    bool lora_loaded = false;
    float lora_scale = 1.0f;
    std::string lora_path;
    SafetensorsModel lora_model;
    GpuBuffer lora_buf, lora_z[3];


    // Profile-only non-blocking per-layer MoE capture (active only inside profile_b4()).
    struct MoeProfCapture {
        GpuBuffer nuniq, uniq, unionw, tkidx, tkw, pf_counts;
        uint32_t M = 0;
    };
    const MoeProfCapture* prof_cap = nullptr;
    uint32_t prof_cap_layer = 0;

    // weights
    TensorGpuView emb_w, emb_s, emb_b;
    uint32_t emb_bits = 0, emb_gs_shift = 0, emb_w_stride = 0, emb_s_stride = 0;
    HcW mixer;
    Proj lm_head;
    PleW pw;
    std::vector<Layer> layers;
    float inv_freq[32];

    // activations (all fp32 unless noted)
    GpuBuffer hyper_a, hyper_b, normed, mix_down, raw_inj, mix_act, mix_up, mixed, inject_w, branch;
    GpuBuffer gmixed, gz, ga, gb, gconv_out, gqn, gkn, gg, gbeta, gy, ggated;
    GpuBuffer q_proj_out, k_raw, v_raw, idx_qk, Qb, idx_q, qgated, scores, selected;
    GpuBuffer m_logits, m_tkidx, m_tkw, m_uniq, m_unionw, m_nuniq, m_act, m_sact, m_sscale, m_routed;
    GpuBuffer ple_emb, ple_emb_alt, ple_keys, ple_vals, ple_gated, ple_normed, ple_out, ple_conv[2];
    GpuBuffer tok_buf, final_mixed, logits, part_val, part_idx, out_id, out_val;
    GpuBuffer dump_embed, dump_layers;
    // B4 buffers
    GpuBuffer h_main_ring, last_h_main, prev_h_main, prev_acc_toks, scratch_mtp_h, mtp_h_chain[kMaxK], draft_toks,
        verify_out_ids;
    GpuBuffer top32_partial, top32_out;
    // Grouped-MoE & GDN-WY prefill scratch (M <= kPrefillChunk)
    GpuBuffer pf_tok_e, pf_tok_w, pf_counts, pf_offsets, pf_cursor, pf_tile_e, pf_tile_m0, pf_tile_mlen,
        pf_total_tiles, pf_sorted_tok, pf_tok_slot, pf_act_sorted, pf_down_sorted, pf_sh_g, pf_sh_u, pf_sh_d,
        pf_gdn_w, pf_gdn_u, pf_gdn_logg;

    // state
    uint32_t pos = 0;
    uint32_t cur_slot = 0, ple_slot = 0;
    int64_t ple_hist[2] = {kEos, kEos};
    uint32_t logits_row = 0;
    bool fused4 = false;  // fused M in 2..4 kernels (spec path only)
    bool modes_loaded = false;
    std::string modes_path;
    bool modes_step = false;  // decode-only MoDES activation for current run_chunk_ex call
    int32_t last_tok = 0;  // greedy token of the most recent want_tok step
    bool prefill_ready = false;
    // Deferred GDN/PLE rollback (encoded at the head of the next draft CB instead of its own sync CB).
    uint32_t pending_rb_a = 0, pending_rb_in_s = 0, pending_rb_ple_in = 0;
    MtpHead mtp;
    MtpSharedWeights mtp_shared{};
    DFlashDraft dflash;
    std::string dflash_dir;
    GpuBuffer dflash_stage;
    int dflash_cap_slot[kLayers]{};
    uint32_t pending_df_a = 0, pending_df_start = 0;
    size_t pending_df_stage_off = 0;
    Metal4Batch mtp_batch, rb_batch;
    const size_t prefix_budget = prefix_ram_budget_bytes();
    const GdnRecCodec prefix_codec = prefix_gdn_codec();
    RadixPrefixCache prefix_cache{prefix_budget, prefix_codec};

    void log_prefix_stats(const char* event) const {
        std::fprintf(stderr, "[prefix-radix] %s budget_mib=%zu gdn_codec=%s {\"radix_prefix_cache_nodes\":%zu,"
                             "\"radix_prefix_cache_bytes\":%zu,\"radix_shared_bytes_saved\":%zu}\n",
                     event, prefix_budget >> 20, gdn_rec_codec_name(prefix_codec), prefix_cache.node_count(),
                     prefix_cache.total_bytes(), prefix_cache.shared_bytes_saved());
    }

    // Disk prefix cache (optional).
    DiskPrefixCache disk;
    size_t disk_max_bytes = 0;
    std::string model_dir, mtp_override;
    // Optional attention-projection override (QWEN4_ATTN_OVERRIDE): replacement quantized tensors, zero-copy wrapped.
    SafetensorsModel attn_ov_model;
    MmapBuf attn_ov_buf;
    std::string attn_override;
    bool attn_ov_loaded = false;
    uint32_t attn_ov_applied = 0;
    const char* last_restore_source = "none";
    double last_disk_restore_ms = 0.0, last_disk_save_ms = 0.0;
    // Deferred MTP priming of the LAST prefill chunk (h_main_ring must stay intact until flushed).
    struct DeferredPrime {
        bool active = false;
        uint32_t chunk_pos = 0;
        std::vector<int32_t> toks;  // prompt tokens [off+1, off+1+n)
    } dprime;
    // Deferred MTP KV catch-up queue (accumulates accepted tokens across MTP / SAMD lookup rounds).
    std::vector<float> mtp_catchup_h;
    std::vector<int32_t> mtp_catchup_toks;
    LookupIndex lookup;
    LookupAcceptance lookup_acc;
    bool flush_pending_df(std::string* err) {
        if (!dflash.loaded() || pending_df_a == 0u) {
            pending_df_a = 0;
            pending_df_stage_off = 0;
            return true;
        }
        const uint32_t a = pending_df_a;
        const uint32_t sp = pending_df_start;
        const size_t off = pending_df_stage_off;
        const uint32_t prev_ctx = dflash.ctx_len();
        std::string e;
        if (!mtp_batch.begin(&e)) {
            if (err) *err = "mtp_batch.begin (dflash ctx): " + e;
            return false;
        }
        const bool enc_ok = dflash.encode_context(mtp_batch, sp, a, dflash_stage.gpu_address() + off, &e);
        std::string ge;
        const bool gpu_ok = mtp_batch.end_and_wait(nullptr, &ge);
        if (!enc_ok || !gpu_ok) {
            dflash.set_ctx_len(prev_ctx);
            if (err) *err = enc_ok ? ("dflash ctx GPU: " + ge) : e;
            return false;
        }
        pending_df_a = 0;
        pending_df_stage_off = 0;
        return true;
    }
    bool flush_mtp_catchup(std::string* err, size_t leave_max = 0) {
        if (mtp_catchup_toks.size() <= leave_max) return true;
        const size_t total = mtp_catchup_toks.size();
        const size_t todo = total - leave_max;
        if (pos > 0u) mtp.set_offset(static_cast<uint32_t>(pos - 1u - total));
        size_t off = 0;
        std::string e;
        while (off < todo) {
            const uint32_t mn = static_cast<uint32_t>(std::min<size_t>(kCatchupStageRows, todo - off));
            std::memcpy(prev_h_main.data(), mtp_catchup_h.data() + off * kHyper, static_cast<size_t>(mn) * kHyper * 4);
            std::memcpy(prev_acc_toks.data(), mtp_catchup_toks.data() + off, static_cast<size_t>(mn) * 4);
            if (!mtp_batch.begin(&e)) {
                if (err) *err = "mtp_batch.begin (catchup): " + e;
                return false;
            }
            const bool enc_ok = mtp.encode_step(mtp_batch, mn, A(prev_h_main), A(prev_acc_toks), A(scratch_mtp_h),
                                                MtpHead::DraftOutput::None, 0, &e);
            std::string ge;
            const bool gpu_ok = mtp_batch.end_and_wait(nullptr, &ge);
            if (!enc_ok) {
                if (err) *err = "mtp catchup encode: " + e;
                return false;
            }
            if (!gpu_ok) {
                if (err) *err = "mtp catchup GPU: " + ge;
                return false;
            }
            off += mn;
        }
        if (todo == total) {
            mtp_catchup_h.clear();
            mtp_catchup_toks.clear();
        } else {
            mtp_catchup_h.erase(mtp_catchup_h.begin(), mtp_catchup_h.begin() + static_cast<ptrdiff_t>(todo * kHyper));
            mtp_catchup_toks.erase(mtp_catchup_toks.begin(), mtp_catchup_toks.begin() + static_cast<ptrdiff_t>(todo));
        }
        return true;
    }
    bool flush_deferred_mtp(std::string* err) {
        if (!dprime.active) return true;
        dprime.active = false;
        std::string e;
        const uint32_t n = static_cast<uint32_t>(dprime.toks.size());
        for (uint32_t mo = 0; mo < n; mo += 512u) {
            const uint32_t mn = std::min(512u, n - mo);
            std::memcpy(prev_acc_toks.data(), dprime.toks.data() + mo, static_cast<size_t>(mn) * 4);
            mtp.set_offset(dprime.chunk_pos + mo);
            if (!mtp_batch.begin(&e)) {
                if (err) *err = "mtp_batch.begin (deferred prime): " + e;
                return false;
            }
            const bool enc_ok = mtp.encode_step(mtp_batch, mn, A(h_main_ring, static_cast<size_t>(mo) * kHyper * 4),
                                                A(prev_acc_toks), A(scratch_mtp_h), false, 0, &e);
            double gms = 0.0;
            std::string ge;
            const bool gpu_ok = mtp_batch.end_and_wait(&gms, &ge);
            if (!enc_ok) {
                if (err) *err = "mtp deferred prime encode: " + e;
                return false;
            }
            if (!gpu_ok) {
                if (err) *err = "mtp deferred prime GPU: " + ge;
                return false;
            }
        }
        return true;
    }

    // encode state
    bool ok = true;
    std::string enc_err;

    // diagnostic / profiling env toggles
    bool pf_no_qmm = false;
    bool pf_no_moe = false;
    bool pf_no_qsa = false;
    bool pf_no_gdn_wy = false;
    bool pf_fp32 = false;
    bool no_sparse_gqa8 = false;  // QWEN4_NO_SPARSE_GQA8=1 -> legacy qsa_sdpa_gated for sparse prefill
    bool kv_q8 = false;           // QWEN4_KV_Q8=1 / --kv-q8: trunk QSA K/V cached as Q8/g64 symmetric (default FP16)
    uint32_t pf_chunk_override = kPrefillChunk;
    uint32_t scores_rows = kPrefillChunk;  // rows allocated in `scores` (512 at max_seq >= 65536)
    bool pf_profile = false;
    PrefillProfile* active_prof = nullptr;
    // MoE calibration capture (run_prefill_with_moe_calib); nullptr => zero extra work.
    const Qwen4Engine::MoeCalibCallback* calib_cb = nullptr;
    const Qwen4Engine::GdnCalibCallback* gdn_calib_cb = nullptr;
    GpuBuffer gdn_calib_stage;
    const AttnCalib* attn_calib = nullptr;
    GpuBuffer attn_calib_stage;
    std::vector<uint8_t> deer_token_flags;

    bool prof_flush(double& bucket_ms) {
        if (!active_prof || !ok) return ok;
        double gms = 0.0;
        std::string ge;
        if (!batch.end_and_wait(&gms, &ge)) {
            ok = false;
            enc_err = "profile GPU: " + ge;
            return false;
        }
        bucket_ms += gms;
        std::string be;
        if (!batch.begin(&be)) {
            ok = false;
            enc_err = "profile batch.begin: " + be;
            return false;
        }
        return true;
    }

    // ------------------------------------------------------------------------------------------
    bool init(const std::string& model_dir, const std::string& shaders_dir, uint32_t max_seq_len, std::string* err);
    bool load_proj(const std::string& prefix, uint32_t K, uint32_t N, Proj* out, std::string* err);
    bool load_bf16(const std::string& name, size_t min_count, TensorGpuView* out, std::string* err);
    bool load_hc(const std::string& prefix, bool with_inject, HcW* out, std::string* err);
    bool load_moe(uint32_t l, MoeHost* out, std::string* err);
    bool moe_view(const std::string& name, const char* dtype, const std::vector<int64_t>& shape, uint64_t* addr,
                  uint32_t* rem, std::string* err);
    void reset();
    bool load_lora(const std::string& path, std::string* err);
    bool load_modes(const std::string& path, std::string* err);

    // encoding helpers
    void fail(const char* what) {
        if (ok) enc_err = std::string("dispatch failed: ") + what;
        ok = false;
    }
    void disp(const char* what, id<MTLComputePipelineState> pso, std::initializer_list<uint64_t> a, const void* u,
              size_t ub, MTLSize grid, MTLSize tg) {
        if (!ok) return;
        uint64_t buf[16]{};
        if (a.size() + (u ? 1 : 0) > 16) {
            fail(what);
            return;
        }
        size_t n = 0;
        for (uint64_t x : a) buf[n++] = x;
        bool r = u ? batch.dispatch_with_uniform(pso, buf, n, u, ub, grid, tg) : batch.dispatch(pso, buf, n, grid, tg);
        if (!r) fail(what);
    }
    void disp_indirect(const char* what, id<MTLComputePipelineState> pso, std::initializer_list<uint64_t> a,
                       uint64_t indirect_addr, MTLSize tg) {
        if (!ok) return;
        uint64_t buf[16]{};
        if (a.size() > 16) {
            fail(what);
            return;
        }
        size_t n = 0;
        for (uint64_t x : a) buf[n++] = x;
        if (!batch.dispatch_indirect(pso, buf, n, indirect_addr, tg)) fail(what);
    }
    void disp_on(Metal4Batch& b, const char* what, id<MTLComputePipelineState> pso, std::initializer_list<uint64_t> a,
                 const void* u, size_t ub, MTLSize grid, MTLSize tg) {
        if (!ok) return;
        uint64_t buf[16]{};
        if (a.size() + (u ? 1 : 0) > 16) {
            fail(what);
            return;
        }
        size_t n = 0;
        for (uint64_t x : a) buf[n++] = x;
        bool r = u ? b.dispatch_with_uniform(pso, buf, n, u, ub, grid, tg) : b.dispatch(pso, buf, n, grid, tg);
        if (!r) fail(what);
    }
    // Per-bit inline gemv/HC helpers across M<=4 (_m4), M=5..6 (_m6), and M=7..8 (_m8).
    id<MTLComputePipelineState> g4_for_bits(uint32_t bits, uint32_t M = 4u) const {
        const uint32_t t = (M > 6u) ? 2u : (M > 4u) ? 1u : 0u;
        switch (bits) {
            case 4: return t == 2u ? pso_g8_q4 : t == 1u ? pso_g6_q4 : pso_g4_q4;
            case 5: return t == 2u ? pso_g8_q5 : t == 1u ? pso_g6_q5 : pso_g4_q5;
            case 6: return t == 2u ? pso_g8_q6 : t == 1u ? pso_g6_q6 : pso_g4_q6;
            case 8: return t == 2u ? pso_g8_q8 : t == 1u ? pso_g6_q8 : pso_g4_q8;
            default: return nil;
        }
    }
    id<MTLComputePipelineState> qmm_m8_for_bits(uint32_t bits, bool hilo = false) const {
        if (hilo) {
            switch (bits) {
                case 0: return pso_g8_hilo_q0;
                case 3: return pso_g8_hilo_q3;
                case 4: return pso_g8_hilo_q4;
                case 5: return pso_g8_hilo_q5;
                case 6: return pso_g8_hilo_q6;
                case 8: return pso_g8_hilo_q8;
                default: return nil;
            }
        }
        switch (bits) {
            case 0: return pso_g8_mma_q0;
            case 3: return pso_g8_mma_q3;
            case 4: return pso_g8_mma_q4;
            case 5: return pso_g8_mma_q5;
            case 6: return pso_g8_mma_q6;
            case 8: return pso_g8_mma_q8;
            default: return nil;
        }
    }
    id<MTLComputePipelineState> qmm_m8_sk4_for_bits(uint32_t bits, bool hilo = false) const {
        if (hilo) {
            switch (bits) {
                case 0: return pso_g8_sk4_hilo_q0;
                case 3: return pso_g8_sk4_hilo_q3;
                case 4: return pso_g8_sk4_hilo_q4;
                case 5: return pso_g8_sk4_hilo_q5;
                case 6: return pso_g8_sk4_hilo_q6;
                case 8: return pso_g8_sk4_hilo_q8;
                default: return nil;
            }
        }
        switch (bits) {
            case 0: return pso_g8_sk4_q0;
            case 3: return pso_g8_sk4_q3;
            case 4: return pso_g8_sk4_q4;
            case 5: return pso_g8_sk4_q5;
            case 6: return pso_g8_sk4_q6;
            case 8: return pso_g8_sk4_q8;
            default: return nil;
        }
    }
    id<MTLComputePipelineState> hc_up_mma_for_bits(uint32_t bits) const {
        switch (bits) {
            case 0: return pso_hc_up_mma_q0;
            case 3: return pso_hc_up_mma_q3;
            case 4: return pso_hc_up_mma_q4;
            case 5: return pso_hc_up_mma_q5;
            case 6: return pso_hc_up_mma_q6;
            case 8: return pso_hc_up_mma_q8;
            default: return nil;
        }
    }
    id<MTLComputePipelineState> hc_di_mma_for_bits(uint32_t bits) const {
        switch (bits) {
            case 0: return pso_hc_di_mma_q0;
            case 3: return pso_hc_di_mma_q3;
            case 4: return pso_hc_di_mma_q4;
            case 5: return pso_hc_di_mma_q5;
            case 6: return pso_hc_di_mma_q6;
            case 8: return pso_hc_di_mma_q8;
            default: return nil;
        }
    }
    id<MTLComputePipelineState> sk8_for_bits(uint32_t bits, uint32_t M = 4u) const {
        const uint32_t t = (M > 6u) ? 2u : (M > 4u) ? 1u : 0u;
        switch (bits) {
            case 4: return t == 2u ? pso_sk8_8_q4 : t == 1u ? pso_sk8_6_q4 : pso_sk8_q4;
            case 5: return t == 2u ? pso_sk8_8_q5 : t == 1u ? pso_sk8_6_q5 : pso_sk8_q5;
            case 6: return t == 2u ? pso_sk8_8_q6 : t == 1u ? pso_sk8_6_q6 : pso_sk8_q6;
            case 8: return t == 2u ? pso_sk8_8_q8 : t == 1u ? pso_sk8_6_q8 : pso_sk8_q8;
            default: return nil;
        }
    }
    id<MTLComputePipelineState> hc_di_for_bits(uint32_t bits, uint32_t M = 4u) const {
        const uint32_t t = (M > 6u) ? 2u : (M > 4u) ? 1u : 0u;
        switch (bits) {
            case 4: return t == 2u ? pso_hc_di8_q4 : t == 1u ? pso_hc_di6_q4 : pso_hc_di_q4;
            case 5: return t == 2u ? pso_hc_di8_q5 : t == 1u ? pso_hc_di6_q5 : pso_hc_di_q5;
            case 6: return t == 2u ? pso_hc_di8_q6 : t == 1u ? pso_hc_di6_q6 : pso_hc_di_q6;
            case 8: return t == 2u ? pso_hc_di8_q8 : t == 1u ? pso_hc_di6_q8 : pso_hc_di_q8;
            default: return nil;
        }
    }
    id<MTLComputePipelineState> hcup4_for_bits(uint32_t bits, uint32_t M = 4u) const {
        const uint32_t t = (M > 6u) ? 2u : (M > 4u) ? 1u : 0u;
        switch (bits) {
            case 4: return t == 2u ? pso_hcup8_q4 : t == 1u ? pso_hcup6_q4 : pso_hcup_q4;
            case 5: return t == 2u ? pso_hcup8_q5 : t == 1u ? pso_hcup6_q5 : pso_hcup_q5;
            case 6: return t == 2u ? pso_hcup8_q6 : t == 1u ? pso_hcup6_q6 : pso_hcup_q6;
            case 8: return t == 2u ? pso_hcup8_q8 : t == 1u ? pso_hcup6_q8 : pso_hcup_q8;
            default: return (M > 4u) ? pso_hcup_m8 : pso_hc_up_mix_m4;
        }
    }
    id<MTLComputePipelineState> gemm_prefill_for_bits(uint32_t bits) const {
        switch (bits) {
            case 0: return pso_gemm_prefill_q0;
            case 4: return pso_gemm_prefill_q4;
            case 5: return pso_gemm_prefill_q5;
            case 6: return pso_gemm_prefill_q6;
            case 8: return pso_gemm_prefill_q8;
            default: return pso_gemm_prefill;
        }
    }
    id<MTLComputePipelineState> gemm_bf16_for_bits(uint32_t bits) const {
        switch (bits) {
            case 0: return pso_gemm_bf16_q0;
            case 4: return pso_gemm_bf16_q4;
            case 5: return pso_gemm_bf16_q5;
            case 6: return pso_gemm_bf16_q6;
            case 8: return pso_gemm_bf16_q8;
            default: return nil;
        }
    }
    id<MTLComputePipelineState> gemm_bf16_128_for_bits(uint32_t bits) const {
        switch (bits) {
            case 0: return pso_gemm_bf16_128_q0;
            case 4: return pso_gemm_bf16_128_q4;
            case 5: return pso_gemm_bf16_128_q5;
            case 6: return pso_gemm_bf16_128_q6;
            case 8: return pso_gemm_bf16_128_q8;
            default: return nil;
        }
    }
    id<MTLComputePipelineState> hc_up_mix_prefill_for_bits(uint32_t bits) const {
        switch (bits) {
            case 4: return pso_hcup_pf_q4;
            case 5: return pso_hcup_pf_q5;
            case 6: return pso_hcup_pf_q6;
            case 8: return pso_hcup_pf_q8;
            default: return nil;
        }
    }
    id<MTLComputePipelineState> hc_up_mix_bf16_for_bits(uint32_t bits) const {
        switch (bits) {
            case 4: return pso_hcup_bf16_q4;
            case 5: return pso_hcup_bf16_q5;
            case 6: return pso_hcup_bf16_q6;
            case 8: return pso_hcup_bf16_q8;
            default: return nil;
        }
    }
    id<MTLComputePipelineState> hc_inj_prefill_for_bits(uint32_t bits) const {
        switch (bits) {
            case 4: return pso_hc_inj_q4;
            case 5: return pso_hc_inj_q5;
            case 6: return pso_hc_inj_q6;
            case 8: return pso_hc_inj_q8;
            default: return nil;
        }
    }
    void barrier() {
        if (ok) batch.barrier();
    }
    void qmm(uint32_t M, const Proj& p, uint64_t x, uint64_t y) {
        QmmParams q{};
        q.M = M;
        q.K = p.K;
        q.N = p.N;
        q.bits = p.bits;
        q.gs_shift = p.gs_shift;
        q.w_rem = p.w.byte_rem;
        q.s_rem = p.s.byte_rem;
        q.b_rem = p.b.byte_rem;
        q.w_stride_u32 = p.w_stride;
        q.s_stride_u16 = p.s_stride;
        q.expert_offset_rows = 0;
        q._pad = 0;
        // M = 5..8 (or M >= qmm_mma_min_m): single-pass BM=8xBN=64 MMA GEMM when K % 64 == 0 and group_size >= 32 (or BF16), else fused _m6/_m8 gemv.
        const bool mma_hilo = (qmm_hilo_mode >= 2u) || (qmm_hilo_mode == 1u && p.N > 16384u);
        const bool gs_ok32 = (p.bits == 0u || p.gs_shift >= 5u);
        id<MTLComputePipelineState> mma8 =
            (qmm_m8_gemm && M <= kMaxM && gs_ok32 && (p.K & 63u) == 0u) ? qmm_m8_for_bits(p.bits, mma_hilo) : nil;
        id<MTLComputePipelineState> sk_wide =
            ((fused4 && M >= 5u && M <= kMaxM) && p.gs_shift == 6u && (p.K % 64u) == 0u && p.K >= 2048u &&
             p.N <= 256u)
                ? sk8_for_bits(p.bits, M)
                : nil;
        id<MTLComputePipelineState> sk4 =
            (qmm_sk4_max_n > 0u && p.N <= qmm_sk4_max_n && p.K >= 2048u && gs_ok32 && (p.K & 63u) == 0u &&
             qmm_m8_gemm && M >= qmm_mma_min_m && M <= kMaxM && !sk_wide)
                ? qmm_m8_sk4_for_bits(p.bits, mma_hilo)
                : nil;
        const bool use_mma8 = (M >= qmm_mma_min_m && M <= kMaxM && mma8 != nil && !sk_wide);
        const bool wide_fused = (M >= 5u && M <= kMaxM) &&
                                (use_mma8 || (fused4 && p.gs_shift == 6u && (p.K % 64u) == 0u &&
                                              (g4_for_bits(p.bits, M) != nil || sk_wide != nil)));
        if (M >= 5u && M < 16u && !wide_fused && !independent_rows) {
            const uint32_t step = (qmm_m8_gemm && M > kMaxM && gs_ok32 && (p.K & 63u) == 0u &&
                                   qmm_m8_for_bits(p.bits, mma_hilo) != nil)
                                      ? 8u
                                      : 4u;
            for (uint32_t r = 0; r < M; r += step) {
                const uint32_t m = std::min(step, M - r);
                qmm(m, p, x + 4ull * r * p.K, y + 4ull * r * p.N);
            }
            return;
        }
        if (M >= 16u) {
            if (pf_no_qmm) {
                disp("qmm_gemm_tiled", pso_gemm, {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q,
                     sizeof(q), MTLSizeMake((p.N + 31u) / 32u, (M + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
            } else if (!pf_fp32 && (pos + M) >= 64u && (p.K & 63u) == 0u && p.N >= 64u &&
                       (p.bits == 0u || p.bits == 4u || p.bits == 5u || p.bits == 6u || p.bits == 8u)) {
                if (M >= 128u) {
                    disp("qmm_gemm_prefill_bf16_128", gemm_bf16_128_for_bits(p.bits),
                         {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q, sizeof(q),
                         MTLSizeMake((M + 127u) / 128u, (p.N + 63u) / 64u, 1), MTLSizeMake(256, 1, 1));
                } else {
                    disp("qmm_gemm_prefill_bf16", gemm_bf16_for_bits(p.bits),
                         {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q, sizeof(q),
                         MTLSizeMake((M + 63u) / 64u, (p.N + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
                }
            } else if (!pf_fp32 &&
                       (p.bits == 0u || p.bits == 4u || p.bits == 5u || p.bits == 6u || p.bits == 8u)) {
                disp("qmm_gemm_prefill", gemm_prefill_for_bits(p.bits),
                     {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q, sizeof(q),
                     MTLSizeMake((M + 31u) / 32u, (p.N + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
            } else {
                disp("qmm_gemm_prefill", pso_gemm_prefill,
                     {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q, sizeof(q),
                     MTLSizeMake((p.N + 63u) / 64u, (M + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
            }
            return;
        }
        if (M == 1) {
            disp("qmm", pso_g1, {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q, sizeof(q),
                 MTLSizeMake((p.N + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
            return;
        }
        if (use_mma8) {
            if (sk4 != nil) {
                disp("qmm_gemm_m8_sk4", sk4, {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q, sizeof(q),
                     MTLSizeMake((p.N + 15u) / 16u, 1, 1), MTLSizeMake(128, 1, 1));
                return;
            }
            disp("qmm_gemm_m8", mma8, {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q, sizeof(q),
                 MTLSizeMake((p.N + 63u) / 64u, 1, 1), MTLSizeMake(128, 1, 1));
            return;
        }
        id<MTLComputePipelineState> pso = pso_g4;
        MTLSize grid = MTLSizeMake((p.N + 3) / 4, 1, 1);
        MTLSize tg = MTLSizeMake(128, 1, 1);
        if (((M >= 2u && M <= 4u) || wide_fused) && p.gs_shift == 6u && (p.K % 64u) == 0u) {
            id<MTLComputePipelineState> sk = sk8_for_bits(p.bits, M);
            id<MTLComputePipelineState> sp = g4_for_bits(p.bits, M);
            if (p.K >= 2048u && p.N <= 256u && sk) {
                pso = sk;
                grid = MTLSizeMake(p.N, 1, 1);
                tg = MTLSizeMake(256, 1, 1);
            } else if (sp) {
                pso = sp;
                grid = MTLSizeMake((p.N + 7) / 8, 1, 1);
            }
        }
        disp("qmm", pso, {x, p.w.gpu_address, p.s.gpu_address, p.b.gpu_address, y}, &q, sizeof(q), grid, tg);
    }
    // z = x @ A^T (stage A; dispatch together with the base qmm, before its barrier).
    void lora_a(uint32_t M, const LoraAd& ad, uint64_t x, uint32_t zi) {
        if (!ad.on) return;
        const LoraParams lp{M, ad.K, ad.N, ad.r, lora_scale, 0, 0, 0};
        if (M <= kMaxM) {
            disp("lora_a_m6", pso_lora_a_m6, {x, ad.a, A(lora_z[zi])}, &lp, sizeof(lp),
                 MTLSizeMake((ad.r + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            disp("lora_a_prefill", pso_lora_a_pf, {x, ad.a, A(lora_z[zi])}, &lp, sizeof(lp),
                 MTLSizeMake((ad.r + 3u) / 4u, (M + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
        }
    }
    // y += scale * z @ B^T (stage B; dispatch right after the barrier that follows the base qmm).
    void lora_b(uint32_t M, const LoraAd& ad, uint32_t zi, uint64_t y) {
        if (!ad.on) return;
        const LoraParams lp{M, ad.K, ad.N, ad.r, lora_scale, 0, 0, 0};
        if (M <= kMaxM) {
            disp("lora_b_add_m6", pso_lora_b_m6, {A(lora_z[zi]), ad.b, y}, &lp, sizeof(lp),
                 MTLSizeMake((ad.N + 127u) / 128u, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            disp("lora_b_add_prefill", pso_lora_b_pf, {A(lora_z[zi]), ad.b, y}, &lp, sizeof(lp),
                 MTLSizeMake((ad.N + 63u) / 64u, (M + 15u) / 16u, 1), MTLSizeMake(64, 1, 1));
        }
    }
    void enc_hc(uint32_t M, const HcW& w, uint64_t in, uint64_t out, bool write, bool combine, uint64_t mixed_out);
    void enc_apply_write(uint32_t M, uint64_t in, uint64_t out, bool trailing_barrier = true);
    void enc_rb_batch(Metal4Batch& b, uint32_t a, uint32_t in_s, uint32_t ple_in);
    bool flush_pending_rb(std::string* err);
    void enc_embed(uint32_t M, uint64_t out, bool dump = false);
    void enc_argmax_rows(uint32_t M, uint64_t input);
    void enc_gdn(uint32_t M, const Layer& L, bool capture_rb = false);
    void enc_gdn_project(uint32_t M, const Layer& L);
    void enc_gdn_out(uint32_t M, const Layer& L);
    void enc_gdn_conv_one(const GdnParams& gp, const GdnW& G, const LayerState& s, uint32_t bank, uint32_t row);
    void enc_gdn_rec_one(const GdnParams& gp, const GdnW& G, const LayerState& s, uint32_t bank, uint32_t row);
    void enc_gdn_rows(uint32_t M, uint32_t l, const BatchRows& rows, BatchTiming* timing);
    void enc_qsa_rows(uint32_t M, uint32_t l, const BatchRows& rows, BatchTiming* timing);
    QsaParams qsa_params(uint32_t M, const QsaW& Q, uint32_t offset, uint32_t capacity) const;
    void enc_qsa_project(uint32_t M, const Layer& L);
    void enc_qsa_prepare(const QsaParams& p, const QsaW& Q, const LayerState& s, uint32_t row);
    void enc_qsa_out(uint32_t M, const Layer& L);
    PleParams enc_ple_project(uint32_t M, uint64_t hidden, uint64_t src_ple, uint64_t normed_out);
    void enc_ple_conv(const PleParams& pp, uint64_t hidden, uint64_t post, uint64_t normed_in,
                      const GpuBuffer* state, uint32_t bank, uint32_t row);
    void enc_ple_rows(uint32_t M, uint64_t hidden, uint64_t post, const BatchRows& rows, BatchTiming* timing);
    bool prefill_trunk(const int32_t* ids, size_t len, int32_t* out_token, std::string* err,
                       VerifyOutput output = VerifyOutput::Argmax);
    void enc_qsa(uint32_t M, const Layer& L, uint32_t offset, uint32_t calib_qgated = 0);
    void enc_attn_calib(uint32_t M, uint64_t src, uint32_t width, uint32_t dst_off);
    void enc_moe(uint32_t M, const Layer& L);
    void enc_moe_prefill(uint32_t M, const Layer& L, uint64_t up, uint32_t max_tiles);
    bool ensure_prefill_bufs(std::string* err);
    void enc_ple(uint32_t M, uint64_t hidden, uint64_t post, uint64_t ple_addr = 0);
    void enc_top32(uint32_t M, uint64_t input);
    void enc_top32(uint32_t M) { enc_top32(M, A(logits)); }
    SparseDist read_top32(uint32_t row, const SamplingParams& sp) const {
        return build_sparse_distribution(static_cast<const TopKItem*>(top32_out.data()) + row * kTop32,
                                         kTop32, sp, kVocab);
    }
    bool run_chunk_ex(const int32_t* toks, uint32_t M, bool want_tok, int32_t* out_tok, LayerDump* dump,
                      std::string* err, bool spec_capture, bool want_all, bool commit,
                      uint64_t preloaded_ple_addr = 0, const int64_t* preloaded_ple_hist = nullptr,
                      double preloaded_ple_ms = 0.0, VerifyOutput output = VerifyOutput::Argmax,
                      bool allow_modes = false);
    bool run_chunk(const int32_t* toks, uint32_t M, bool want_tok, int32_t* out_tok, LayerDump* dump,
                   std::string* err) {
        return run_chunk_ex(toks, M, want_tok, out_tok, dump, err, false, false, true);
    }
};

// ----------------------------------------------------------------------------------------------
// Weight loading
// ----------------------------------------------------------------------------------------------
bool Qwen4Engine::Impl::load_proj(const std::string& prefix, uint32_t K, uint32_t N, Proj* out, std::string* e) {
    auto bad = [&](const std::string& m) {
        if (e) *e = prefix + ": " + m;
        return false;
    };
    if (attn_ov_loaded) {
        const TensorInfo* ow = attn_ov_model.find(prefix + ".weight");
        const TensorInfo* os = attn_ov_model.find(prefix + ".scales");
        const TensorInfo* ob = attn_ov_model.find(prefix + ".biases");
        if (ow || os || ob) {
            if (!ow || !os || !ob) return bad("attn-override: weight/scales/biases must all be present");
            if (ow->dtype != "U32" || os->dtype != "BF16" || ob->dtype != "BF16") return bad("attn-override: dtype mismatch");
            if (ow->shape.size() != 2 || ow->shape[0] != static_cast<int64_t>(N)) return bad("attn-override: weight shape");
            if (os->shape.size() != 2 || os->shape != ob->shape || os->shape[0] != static_cast<int64_t>(N) || os->shape[1] <= 0)
                return bad("attn-override: scales/biases shape");
            const uint32_t groups = static_cast<uint32_t>(os->shape[1]);
            if (K % groups != 0) return bad("attn-override: K not divisible by group count");
            const uint32_t gs = K / groups;
            if (gs == 0 || (gs & (gs - 1)) != 0) return bad("attn-override: group size not a power of two");
            const uint64_t wbits = static_cast<uint64_t>(ow->shape[1]) * 32u;
            if (wbits % K != 0) return bad("attn-override: weight words/row not a whole number of bits");
            const uint32_t bits = static_cast<uint32_t>(wbits / K);
            if (bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8) return bad("attn-override: unsupported bits");
            if (ow->nbytes != static_cast<uint64_t>(N) * static_cast<uint64_t>(ow->shape[1]) * 4u) return bad("attn-override: weight nbytes");
            if (os->nbytes != static_cast<uint64_t>(N) * groups * 2u || ob->nbytes != os->nbytes) return bad("attn-override: scales nbytes");
            uint32_t sh = 0;
            while ((1u << sh) < gs) ++sh;
            const uint8_t* ov_base = attn_ov_model.shards()[0].base;
            auto view = [&](const TensorInfo& t) {
                TensorGpuView v;
                const size_t off = static_cast<size_t>(t.ptr - ov_base) + attn_ov_buf.byte_offset;
                v.buf = attn_ov_buf.buffer;
                v.byte_offset = off;
                v.aligned_offset = off & ~size_t(3);
                v.byte_rem = static_cast<uint32_t>(off & size_t(3));
                v.gpu_address = attn_ov_buf.buffer.gpuAddress + v.aligned_offset;
                v.nbytes = static_cast<size_t>(t.nbytes);
                v.ok = true;
                return v;
            };
            out->K = K;
            out->N = N;
            out->bits = bits;
            out->gs_shift = sh;
            out->w = view(*ow);
            out->s = view(*os);
            out->b = view(*ob);
            out->w_stride = static_cast<uint32_t>(ow->shape[1]);
            out->s_stride = groups;
            ++attn_ov_applied;
            return true;
        }
    }
    const TensorInfo* wt = model.find(prefix + ".weight");
    if (!wt) return bad("missing .weight");
    if (wt->shape.size() != 2 || wt->shape[0] != static_cast<int64_t>(N)) return bad("unexpected weight shape");
    out->K = K;
    out->N = N;
    out->w = ctx.tensor_view_by_name(model, prefix + ".weight", e);
    if (!out->w.ok) return false;
    const TensorInfo* st = model.find(prefix + ".scales");
    const TensorInfo* bt = model.find(prefix + ".biases");
    if (st && bt) {
        QuantInfo q = model.quant_for_module(prefix);
        if (!q.quantized()) return bad("scales present but module not quantized");
        const uint32_t bits = static_cast<uint32_t>(q.bits);
        const uint32_t gs = static_cast<uint32_t>(q.group_size);
        if (bits != 3 && bits != 4 && bits != 5 && bits != 6 && bits != 8) return bad("unsupported bits");
        if (gs == 0 || (gs & (gs - 1)) != 0 || (K % gs) != 0) return bad("unsupported group size");
        if (wt->dtype != "U32") return bad("weight dtype != U32");
        if ((static_cast<uint64_t>(K) * bits) % 32 != 0) return bad("K*bits not a multiple of 32");
        const uint64_t words = static_cast<uint64_t>(K) * bits / 32;
        if (static_cast<uint64_t>(wt->shape[1]) != words) return bad("weight words/row mismatch");
        if (wt->nbytes != static_cast<uint64_t>(N) * words * 4) return bad("weight nbytes mismatch");
        const std::vector<int64_t> sshape = {static_cast<int64_t>(N), static_cast<int64_t>(K / gs)};
        if (st->dtype != "BF16" || bt->dtype != "BF16" || st->shape != sshape || bt->shape != sshape)
            return bad("scales/biases dtype/shape mismatch");
        uint32_t sh = 0;
        while ((1u << sh) < gs) ++sh;
        out->bits = bits;
        out->gs_shift = sh;
        out->s = ctx.tensor_view(model, *st);
        out->b = ctx.tensor_view(model, *bt);
        if (!out->s.ok || !out->b.ok) return bad("failed to wrap scales/biases");
        out->w_stride = static_cast<uint32_t>(wt->shape[1]);
        out->s_stride = K >> sh;
    } else {
        if (wt->dtype != "BF16" || static_cast<uint32_t>(wt->shape[1]) != K) return bad("BF16 weight shape mismatch");
        if ((K % 128) != 0) return bad("BF16 gemv needs K % 128 == 0");
        out->bits = 0;
        out->gs_shift = 0;
        out->s = out->w;
        out->b = out->w;
        out->w_stride = static_cast<uint32_t>(wt->shape[1]);
        out->s_stride = 0;
    }
    return true;
}

bool Qwen4Engine::Impl::load_bf16(const std::string& name, size_t min_count, TensorGpuView* out, std::string* e) {
    const TensorInfo* t = model.find(name);
    if (!t) {
        if (e) *e = "missing tensor " + name;
        return false;
    }
    if (t->dtype != "BF16" || t->nbytes < min_count * 2) {
        if (e) *e = "unexpected dtype/size for " + name;
        return false;
    }
    *out = ctx.tensor_view_by_name(model, name, e);
    return out->ok;
}

bool Qwen4Engine::Impl::load_hc(const std::string& prefix, bool with_inject, HcW* out, std::string* e) {
    if (!load_bf16(prefix + ".hc_norm.weight", kHyper, &out->norm, e)) return false;
    if (!load_proj(prefix + ".input_mix_weight_down", kHyper, 256, &out->down, e)) return false;
    if (!load_proj(prefix + ".input_mix_weight_up", 256, kHyper, &out->up, e)) return false;
    out->has_inject = with_inject;
    if (with_inject && !load_proj(prefix + ".block_inject_weight", kHyper, 4, &out->inject, e)) return false;
    return true;
}

bool Qwen4Engine::Impl::moe_view(const std::string& name, const char* dtype, const std::vector<int64_t>& shape,
                                 uint64_t* addr, uint32_t* rem, std::string* e) {
    const TensorInfo* ti = model.find(name);
    if (!ti) {
        if (e) *e = "missing tensor " + name;
        return false;
    }
    if (ti->dtype != dtype || ti->shape != shape) {
        if (e) *e = "dtype/shape mismatch for " + name;
        return false;
    }
    TensorGpuView v = ctx.tensor_view(model, *ti);
    if (!v.ok) {
        if (e) *e = "failed to wrap " + name;
        return false;
    }
    *addr = v.gpu_address;
    *rem = v.byte_rem;
    return true;
}

bool Qwen4Engine::Impl::load_moe(uint32_t l, MoeHost* out, std::string* e) {
    std::memset(out, 0, sizeof(*out));
    const std::string pre = "language_model.model.layers." + std::to_string(l) + ".mlp.";
    if (!moe_view(pre + "gate.weight", "BF16", {256, 2048}, &out->t[0].w, &out->t[0].w_rem, e)) return false;
    struct Q {
        int slot;
        const char* mod;
        std::vector<int64_t> wshape, sshape;
    };
    const std::vector<Q> qs = {
        {1, "switch_mlp.gate_proj", {256, 512, 192}, {256, 512, 32}},
        {2, "switch_mlp.up_proj", {256, 512, 192}, {256, 512, 32}},
        {3, "switch_mlp.down_proj", {256, 2048, 48}, {256, 2048, 8}},
        {4, "shared_expert.gate_proj", {512, 512}, {512, 16}},
        {5, "shared_expert.up_proj", {512, 512}, {512, 16}},
        {6, "shared_expert.down_proj", {2048, 128}, {2048, 4}},
        {7, "shared_expert_gate", {1, 512}, {1, 32}},
    };
    for (const Q& q : qs) {
        const std::string base = pre + q.mod;
        HQT& t = out->t[q.slot];
        if (!moe_view(base + ".weight", "U32", q.wshape, &t.w, &t.w_rem, e)) return false;
        if (!moe_view(base + ".scales", "BF16", q.sshape, &t.s, &t.s_rem, e)) return false;
        if (!moe_view(base + ".biases", "BF16", q.sshape, &t.b, &t.b_rem, e)) return false;
    }
    return true;
}

// ----------------------------------------------------------------------------------------------
// Unmerged FP16 LoRA loading (single .safetensors; see shaders/lora.metal)
// ----------------------------------------------------------------------------------------------
bool Qwen4Engine::Impl::load_lora(const std::string& path, std::string* e) {
    std::string oe;
    if (!lora_model.open_single_file(path, &oe)) {
        *e = "lora: " + path + ": " + oe;
        return false;
    }
    float scale = 1.0f;
    if (const TensorInfo* ms = lora_model.find("lora_meta.scale")) {
        if (ms->dtype != "F32" || ms->nbytes != 4) {
            *e = "lora: lora_meta.scale must be F32 [1]";
            return false;
        }
        std::memcpy(&scale, ms->ptr, 4);
        if (!std::isfinite(scale)) {
            *e = "lora: lora_meta.scale must be finite";
            return false;
        }
    }
    if (const char* ss = std::getenv("QWEN4_LORA_SCALE")) {
        if (ss[0]) {
            char* endp = nullptr;
            errno = 0;
            const float v = std::strtof(ss, &endp);
            if (!endp || endp == ss || *endp != '\0' || errno == ERANGE || !std::isfinite(v)) {
                *e = std::string("lora: invalid QWEN4_LORA_SCALE '") + ss + "'";
                return false;
            }
            scale = v;
        }
    }
    lora_scale = scale;
    struct PendingCopy {
        const TensorInfo* ta;
        const TensorInfo* tb;
        size_t off_a;
        size_t off_b;
        LoraAd* out;
        uint32_t r;
        uint32_t K;
        uint32_t N;
    };
    std::vector<PendingCopy> pending;
    size_t packed_bytes = 0;
    auto align16 = [](size_t v) { return (v + 15u) & ~size_t(15u); };
    uint32_t count = 0, r_max = 0;
    bool bad = false;
    auto bind = [&](const std::string& prefix, uint32_t K, uint32_t N, LoraAd* out) {
        const TensorInfo* ta = lora_model.find(prefix + ".lora_a");
        const TensorInfo* tb = lora_model.find(prefix + ".lora_b");
        if (!ta && !tb) return;
        auto fail_l = [&](const std::string& m) {
            if (!bad) *e = "lora: " + prefix + ": " + m;
            bad = true;
        };
        if (!ta || !tb) return fail_l("lora_a/lora_b must both be present");
        if (ta->dtype != "F16" || tb->dtype != "F16") return fail_l("lora_a/lora_b must be F16");
        if (ta->shape.size() != 2 || tb->shape.size() != 2) return fail_l("lora_a/lora_b must be rank 2");
        const int64_t r = ta->shape[0];
        if (r < 1 || r > 64) return fail_l("rank r must be in 1..64");
        if (ta->shape[1] != static_cast<int64_t>(K)) return fail_l("lora_a in_dim mismatch");
        if (tb->shape[0] != static_cast<int64_t>(N) || tb->shape[1] != r) return fail_l("lora_b shape mismatch");
        if ((K & 3u) != 0u) return fail_l("in_dim must be a multiple of 4");
        const size_t exp_a = static_cast<size_t>(r) * K * 2u;
        const size_t exp_b = static_cast<size_t>(N) * static_cast<size_t>(r) * 2u;
        if (ta->nbytes != exp_a || tb->nbytes != exp_b) return fail_l("F16 byte size mismatch");
        const size_t off_a = packed_bytes;
        packed_bytes = align16(packed_bytes + ta->nbytes);
        const size_t off_b = packed_bytes;
        packed_bytes = align16(packed_bytes + tb->nbytes);
        pending.push_back({ta, tb, off_a, off_b, out, static_cast<uint32_t>(r), K, N});
        ++count;
        r_max = std::max(r_max, static_cast<uint32_t>(r));
    };
    for (uint32_t l = 0; l < kLayers && !bad; ++l) {
        Layer& L = layers[l];
        const std::string pre = "language_model.model.layers." + std::to_string(l);
        if (L.is_qsa) {
            const std::string a = pre + ".self_attn";
            bind(a + ".q_proj", kHid, kQsaHq * kQsaD * 2, &L.lq);
            bind(a + ".k_proj", kHid, 2 * kQsaD, &L.lk);
            bind(a + ".v_proj", kHid, 2 * kQsaD, &L.lv);
            bind(a + ".o_proj", kQsaHq * kQsaD, kHid, &L.lo);
        } else {
            const std::string a = pre + ".linear_attn";
            bind(a + ".in_proj_qkv", kHid, kConvDim, &L.lqkv);
            bind(a + ".in_proj_z", kHid, kVdim, &L.lz);
            bind(a + ".out_proj", kVdim, kHid, &L.lout);
        }
    }
    if (bad) return false;
    if (count == 0) {
        *e = "lora: no recognised adapters in " + path;
        return false;
    }
    lora_buf = ctx.alloc_buffer(packed_bytes);
    if (!lora_buf.ok()) {
        *e = "lora: buffer alloc failed (" + std::to_string(packed_bytes) + " bytes)";
        return false;
    }
    auto* dst = static_cast<uint8_t*>(lora_buf.data());
    for (const PendingCopy& p : pending) {
        std::memcpy(dst + p.off_a, p.ta->ptr, p.ta->nbytes);
        std::memcpy(dst + p.off_b, p.tb->ptr, p.tb->nbytes);
        p.out->a = lora_buf.gpu_address() + p.off_a;
        p.out->b = lora_buf.gpu_address() + p.off_b;
        p.out->r = p.r;
        p.out->K = p.K;
        p.out->N = p.N;
        p.out->on = true;
    }
    size_t lora_tensors = 0;
    for (const TensorInfo& t : lora_model.tensors())
        if (t.name != "lora_meta.scale") ++lora_tensors;
    if (lora_tensors != static_cast<size_t>(count) * 2)
        std::fprintf(stderr, "[lora] WARNING: %zu tensors in file but only %u adapters (x2) were bound\n", lora_tensors,
                     count);
    lora_model.close();
    for (int i = 0; i < 3; ++i) {
        lora_z[i] = ctx.alloc_buffer(static_cast<size_t>(kPrefillChunk) * 64u * 4u);
        if (!lora_z[i].ok()) {
            *e = "lora: scratch alloc failed";
            return false;
        }
    }
    pso_lora_a_m6 = ctx.pipeline("lora.metal", "lora_a_m6", e);
    pso_lora_b_m6 = ctx.pipeline("lora.metal", "lora_b_add_m6", e);
    pso_lora_a_pf = ctx.pipeline("lora.metal", "lora_a_prefill", e);
    pso_lora_b_pf = ctx.pipeline("lora.metal", "lora_b_add_prefill", e);
    if (!pso_lora_a_m6 || !pso_lora_b_m6 || !pso_lora_a_pf || !pso_lora_b_pf) return false;
    lora_path = path;
    lora_loaded = true;
    std::fprintf(stderr, "[lora] loaded %s: %u adapters (r=%u, scale=%.3f, bytes=%.1fMB)\n", path.c_str(), count, r_max,
                 static_cast<double>(lora_scale), static_cast<double>(packed_bytes) / (1024.0 * 1024.0));
    return true;
}

bool Qwen4Engine::Impl::load_modes(const std::string& path, std::string* e) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        *e = "modes: cannot open " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0 || sz > (16LL << 20)) {
        *e = "modes: invalid file size for " + path;
        return false;
    }
    std::string text(static_cast<size_t>(sz), '\0');
    f.seekg(0);
    if (!f.read(&text[0], sz)) {
        *e = "modes: read failed for " + path;
        return false;
    }
    try {
        const jm::Value root = jm::Parser(text.data(), text.size()).parse();
        if (!root.is_object()) {
            *e = "modes: root must be a JSON object";
            return false;
        }
        bool renorm = false;
        if (const jm::Value* rv = root.find("renorm")) renorm = rv->as_bool();
        const jm::Value* arr = root.find("layers");
        if (!arr || !arr->is_array() || arr->size() != kLayers) {
            *e = "modes: 'layers' must be an array of length 40";
            return false;
        }
        std::array<bool, kLayers> seen{};
        uint32_t active = 0;
        double sum_tau = 0.0;
        uint32_t min_mk = 8u, max_mk = 1u;
        for (size_t i = 0; i < arr->size(); ++i) {
            const jm::Value& item = arr->at(i);
            if (!item.is_object()) {
                *e = "modes: layer entry must be an object";
                return false;
            }
            const jm::Value& lv = item.get("layer");
            if (!lv.is_int()) {
                *e = "modes: layer index must be an integer";
                return false;
            }
            const int64_t l_i = lv.as_int();
            if (l_i < 0 || l_i >= static_cast<int64_t>(kLayers)) {
                *e = "modes: layer index out of range";
                return false;
            }
            const uint32_t l = static_cast<uint32_t>(l_i);
            if (seen[l]) {
                *e = "modes: duplicate layer index " + std::to_string(l);
                return false;
            }
            seen[l] = true;
            const double tau_d = item.get("tau").as_double();
            const jm::Value& mkv = item.get("min_k");
            if (!mkv.is_int()) {
                *e = "modes: min_k must be an integer at layer " + std::to_string(l);
                return false;
            }
            const int64_t mk_i = mkv.as_int();
            if (!std::isfinite(tau_d) || tau_d < 0.0 || tau_d > 1.0) {
                *e = "modes: invalid tau at layer " + std::to_string(l);
                return false;
            }
            if (mk_i < 1 || mk_i > 8) {
                *e = "modes: min_k must be in 1..8 at layer " + std::to_string(l);
                return false;
            }
            const float tau = static_cast<float>(tau_d);
            const uint32_t mk = static_cast<uint32_t>(mk_i);
            if (tau > 0.0f) {
                std::memcpy(&layers[l].modes_p0, &tau, sizeof(float));
                layers[l].modes_p1 = (renorm ? 16u : 0u) | mk;
                ++active;
            } else {
                layers[l].modes_p0 = 0u;
                layers[l].modes_p1 = 0u;
            }
            sum_tau += tau_d;
            min_mk = std::min(min_mk, mk);
            max_mk = std::max(max_mk, mk);
        }
        modes_path = path;
        modes_loaded = true;
        std::fprintf(stderr, "[modes] loaded %s: renorm=%d active_layers=%u avg_tau=%.4f min_k=[%u,%u]\n",
                     path.c_str(), renorm ? 1 : 0, active, sum_tau / kLayers, min_mk, max_mk);
        return true;
    } catch (const std::exception& ex) {
        *e = "modes: parse error in " + path + ": " + ex.what();
        return false;
    }
}

// ----------------------------------------------------------------------------------------------
// init
// ----------------------------------------------------------------------------------------------
bool Qwen4Engine::Impl::init(const std::string& model_dir, const std::string& shaders_dir, uint32_t max_seq_len,
                             std::string* err) {
    std::string local;
    std::string* e = err ? err : &local;
    if (max_seq_len == 0 || (max_seq_len % 4) != 0) {
        *e = "max_seq_len must be a positive multiple of 4";
        return false;
    }
    max_seq = max_seq_len;
    if (!ctx.init(shaders_dir, false, e)) return false;
    if (!ctx.metal4_queue_ok()) {
        *e = "native Metal 4 queue required: " + ctx.metal4_status();
        return false;
    }

    // Overlap parallel runtime shader compilation across CPU cores with safetensors mmap, PLE init & weight loading.
    bool libs_ok = true;
    std::string lib_err;
    std::thread lib_thr([&] {
        libs_ok = ctx.precompile_libraries(
            {"mtp_verify.metal", "moe_prefill_fp32.metal", "moe_prefill_moe.metal", "moe_prefill_seq.metal",
             "moe_prefill_qmm.metal", "sampler.metal", "qsa.metal", "moe.metal", "qmm.metal", "gdn.metal",
             "ple.metal", "hc_norm.metal"},
            &lib_err);
    });

    if (!model.open(model_dir, e) || !ple.init(model, e) || !ctx.prepare_non_ple_spans(model, e)) {
        lib_thr.join();
        return false;
    }

    if (const char* ao = std::getenv("QWEN4_ATTN_OVERRIDE"); ao && ao[0]) {
        std::string oe;
        if (!attn_ov_model.open_single_file(ao, &oe)) {
            lib_thr.join();
            *e = std::string("attn-override: ") + ao + ": " + oe;
            return false;
        }
        const ShardInfo& si = attn_ov_model.shards()[0];
        attn_ov_buf = ctx.wrap_mmap_range_nocopy(si.base, si.size);
        if (!attn_ov_buf.ok || !ctx.register_resident(attn_ov_buf.buffer)) {
            lib_thr.join();
            *e = std::string("attn-override: zero-copy wrap failed for ") + ao;
            return false;
        }
        attn_override = ao;
        attn_ov_loaded = true;
        attn_ov_applied = 0;
    }

    auto env_true = [](const char* k) {
        const char* v = std::getenv(k);
        return v && v[0] && std::strcmp(v, "0") != 0;
    };
    pf_no_qmm = env_true("QWEN4_PF_NO_QMM");
    pf_no_moe = env_true("QWEN4_PF_NO_MOE");
    pf_no_qsa = env_true("QWEN4_PF_NO_QSA");
    pf_no_gdn_wy = !env_true("QWEN4_PF_GDN_WY");
    pf_fp32 = env_true("QWEN4_PF_FP32");
    no_sparse_gqa8 = env_true("QWEN4_NO_SPARSE_GQA8");
    kv_q8 = env_true("QWEN4_KV_Q8");
    if (kv_q8) std::fprintf(stderr, "[kv-q8] enabled: trunk QSA K/V quantized Q8/g64 (saves ~9.92 KB/tok)\n");
    pf_profile = env_true("QWEN4_PF_PROFILE");
    if (const char* cs = std::getenv("QWEN4_PF_CHUNK")) {
        int c = std::atoi(cs);
        if (c >= 1 && c <= static_cast<int>(kPrefillChunk)) pf_chunk_override = static_cast<uint32_t>(c);
    }
    // Dual granularity: the trunk runs at pf_chunk_override rows; only the QSA indexer scores/topk are sliced to
    // scores_rows (see enc_qsa), so the scores buffer stays capped at long context.

    lib_thr.join();
    if (!libs_ok) {
        *e = lib_err;
        return false;
    }

    static const std::vector<std::pair<std::string, std::string>> kAllPsoSpecs = {
        {"qmm.metal", "qmm_gemv_m1"}, {"qmm.metal", "qmm_gemv_m4"}, {"qmm.metal", "qmm_gemm_tiled"},
        {"hc_norm.metal", "hc_write_norm"}, {"hc_norm.metal", "hc_silu_div4"}, {"hc_norm.metal", "hc_mix_streams"},
        {"gdn.metal", "gdn_conv1d_silu_update"}, {"gdn.metal", "gdn_qk_l2norm"}, {"gdn.metal", "gdn_gates"},
        {"gdn.metal", "gdn_recurrent_step"}, {"gdn.metal", "gdn_rmsnorm_gated"},
        {"qsa.metal", "qsa_prep_qkv_rope"}, {"qsa.metal", "qsa_indexer_prep"}, {"qsa.metal", "qsa_indexer_pool_blocks"},
        {"qsa.metal", "qsa_indexer_scores"}, {"qsa.metal", "qsa_indexer_scores_tiled"}, {"qsa.metal", "qsa_indexer_topk"},
        {"qsa.metal", "qsa_sdpa_gated"},
        {"qsa.metal", "qsa_sdpa_gated_m4"}, {"qsa.metal", "qsa_sdpa_sparse_gqa8"},
        {"moe.metal", "moe_router_logits"}, {"moe.metal", "moe_select_union"}, {"moe.metal", "moe_gate_up_swiglu_q3_union"},
        {"moe.metal", "moe_down_accum_q3_union"}, {"moe.metal", "moe_shared_gate_up_q8"}, {"moe.metal", "moe_shared_down_reduce_q8"},
        {"ple.metal", "ple_norm_gate"}, {"ple.metal", "ple_dilated_conv_add"},
        {"ple.metal", "mtp_rmsnorm_1p"}, {"ple.metal", "mtp_fuse_add"},
        {"sampler.metal", "embed_lookup_q8_batch"}, {"sampler.metal", "hc_apply_write"},
        {"sampler.metal", "argmax_stage1"}, {"sampler.metal", "argmax_stage2"},
        {"sampler.metal", "hc_up_mix_m1"}, {"sampler.metal", "moe_down_fused_m1"},
        {"sampler.metal", "moe_gate_up_swiglu_q3_m1"}, {"sampler.metal", "gdn_conv_l2norm_m1"}, {"sampler.metal", "gdn_recurrent_rmsnorm_m1"},
        {"mtp_verify.metal", "hc_up_mix_m4"}, {"mtp_verify.metal", "moe_gate_up_swiglu_q3_m4"}, {"mtp_verify.metal", "moe_down_fused_m4"},
        {"mtp_verify.metal", "moe_gate_up_swiglu_q4_m14"}, {"mtp_verify.metal", "moe_down_fused_q4_m14"},
        {"mtp_verify.metal", "moe_shared_gate_up_q8_m4"}, {"mtp_verify.metal", "gdn_conv_replay"},
        {"mtp_verify.metal", "ple_conv_advance"}, {"mtp_verify.metal", "slice_copy_f32"},
        {"mtp_verify.metal", "slice_copy_u32"},
        {"mtp_verify.metal", "argmax_batch_stage1"}, {"mtp_verify.metal", "argmax_batch_stage2"},
        {"mtp_verify.metal", "topk32_batch_stage1"}, {"mtp_verify.metal", "topk32_batch_stage2"},
        {"mtp_verify.metal", "topk32_remap_stage1"}, {"mtp_verify.metal", "topk32_remap_stage2"},
        {"mtp_verify.metal", "qmm_gemv_q4_m1"}, {"mtp_verify.metal", "qmm_gemv_q6_m1"}, {"mtp_verify.metal", "qmm_gemv_q8_m1"},
        {"mtp_verify.metal", "qmm_gemv_q4_m1_g64"}, {"mtp_verify.metal", "qmm_gemv_q3_m1"},
        {"mtp_verify.metal", "qmm_gemv_q4_m4"}, {"mtp_verify.metal", "qmm_gemv_q5_m4"},
        {"mtp_verify.metal", "qmm_gemv_q6_m4"}, {"mtp_verify.metal", "qmm_gemv_q8_m4"},
        {"mtp_verify.metal", "hc_up_mix_q4_m4"}, {"mtp_verify.metal", "hc_up_mix_q5_m4"},
        {"mtp_verify.metal", "hc_up_mix_q6_m4"}, {"mtp_verify.metal", "hc_up_mix_q8_m4"},
        {"mtp_verify.metal", "moe_router_logits_m4"}, {"mtp_verify.metal", "gdn_conv_l2norm_m4"},
        {"mtp_verify.metal", "qmm_splitk8_q4_m4"}, {"mtp_verify.metal", "qmm_splitk8_q5_m4"},
        {"mtp_verify.metal", "qmm_splitk8_q6_m4"}, {"mtp_verify.metal", "qmm_splitk8_q8_m4"},
        {"mtp_verify.metal", "hc_down_inj_splitk4_q4_m4"}, {"mtp_verify.metal", "hc_down_inj_splitk4_q5_m4"},
        {"mtp_verify.metal", "hc_down_inj_splitk4_q6_m4"}, {"mtp_verify.metal", "hc_down_inj_splitk4_q8_m4"},
        {"mtp_verify.metal", "requant_lm_q6_to_q4"}, {"mtp_verify.metal", "requant_lm_q6_to_q3"}, {"mtp_verify.metal", "argmax_stage2_remap"},
        {"mtp_verify.metal", "qmm_gemv_q4_m6"}, {"mtp_verify.metal", "qmm_gemv_q5_m6"},
        {"mtp_verify.metal", "qmm_gemv_q6_m6"}, {"mtp_verify.metal", "qmm_gemv_q8_m6"},
        {"mtp_verify.metal", "hc_up_mix_q4_m6"}, {"mtp_verify.metal", "hc_up_mix_q5_m6"},
        {"mtp_verify.metal", "hc_up_mix_q6_m6"}, {"mtp_verify.metal", "hc_up_mix_q8_m6"},
        {"mtp_verify.metal", "qmm_splitk8_q4_m6"}, {"mtp_verify.metal", "qmm_splitk8_q5_m6"},
        {"mtp_verify.metal", "qmm_splitk8_q6_m6"}, {"mtp_verify.metal", "qmm_splitk8_q8_m6"},
        {"mtp_verify.metal", "hc_down_inj_splitk4_q4_m6"}, {"mtp_verify.metal", "hc_down_inj_splitk4_q5_m6"},
        {"mtp_verify.metal", "hc_down_inj_splitk4_q6_m6"}, {"mtp_verify.metal", "hc_down_inj_splitk4_q8_m6"},
        {"mtp_verify.metal", "moe_router_logits_m6"}, {"mtp_verify.metal", "moe_shared_gate_up_q8_m6"},
        {"mtp_verify.metal", "moe_gate_up_swiglu_q3_m6"}, {"mtp_verify.metal", "moe_down_fused_m6"},
        {"mtp_verify.metal", "qmm_gemv_q4_m8"}, {"mtp_verify.metal", "qmm_gemv_q5_m8"},
        {"mtp_verify.metal", "qmm_gemv_q6_m8"}, {"mtp_verify.metal", "qmm_gemv_q8_m8"},
        {"mtp_verify.metal", "hc_up_mix_m8"},
        {"mtp_verify.metal", "hc_up_mix_q4_m8"}, {"mtp_verify.metal", "hc_up_mix_q5_m8"},
        {"mtp_verify.metal", "hc_up_mix_q6_m8"}, {"mtp_verify.metal", "hc_up_mix_q8_m8"},
        {"mtp_verify.metal", "qmm_splitk8_q4_m8"}, {"mtp_verify.metal", "qmm_splitk8_q5_m8"},
        {"mtp_verify.metal", "qmm_splitk8_q6_m8"}, {"mtp_verify.metal", "qmm_splitk8_q8_m8"},
        {"mtp_verify.metal", "hc_down_inj_splitk4_q4_m8"}, {"mtp_verify.metal", "hc_down_inj_splitk4_q5_m8"},
        {"mtp_verify.metal", "hc_down_inj_splitk4_q6_m8"}, {"mtp_verify.metal", "hc_down_inj_splitk4_q8_m8"},
        {"mtp_verify.metal", "moe_router_logits_m8"}, {"mtp_verify.metal", "moe_shared_gate_up_q8_m8"},
        {"mtp_verify.metal", "moe_gate_up_swiglu_q3_m8"}, {"mtp_verify.metal", "moe_down_fused_m8"},
        {"mtp_verify.metal", "gdn_recurrent_rmsnorm_m4"}, {"mtp_verify.metal", "gdn_recurrent_rmsnorm_m8"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_q0"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_q3"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_q4"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_q5"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_q6"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_q8"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q0"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q3"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q4"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q5"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q6"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q8"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q0"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q3"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q4"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q5"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q6"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q8"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q0"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q3"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q4"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q5"},
        {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q6"}, {"moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q8"},
        {"moe_prefill_qmm.metal", "hc_up_mix_mma_q0"}, {"moe_prefill_qmm.metal", "hc_up_mix_mma_q3"},
        {"moe_prefill_qmm.metal", "hc_up_mix_mma_q4"}, {"moe_prefill_qmm.metal", "hc_up_mix_mma_q5"},
        {"moe_prefill_qmm.metal", "hc_up_mix_mma_q6"}, {"moe_prefill_qmm.metal", "hc_up_mix_mma_q8"},
        {"moe_prefill_qmm.metal", "hc_down_inj_mma_q0"}, {"moe_prefill_qmm.metal", "hc_down_inj_mma_q3"},
        {"moe_prefill_qmm.metal", "hc_down_inj_mma_q4"}, {"moe_prefill_qmm.metal", "hc_down_inj_mma_q5"},
        {"moe_prefill_qmm.metal", "hc_down_inj_mma_q6"}, {"moe_prefill_qmm.metal", "hc_down_inj_mma_q8"},
        {"moe_prefill_fp32.metal", "qmm_gemm_prefill"}, {"moe_prefill_fp32.metal", "qmm_gemm_prefill_q0"},
        {"moe_prefill_fp32.metal", "qmm_gemm_prefill_q4"}, {"moe_prefill_fp32.metal", "qmm_gemm_prefill_q5"},
        {"moe_prefill_fp32.metal", "qmm_gemm_prefill_q6"}, {"moe_prefill_fp32.metal", "qmm_gemm_prefill_q8"},
        {"moe_prefill_fp32.metal", "hc_up_mix_prefill_q4"}, {"moe_prefill_fp32.metal", "hc_up_mix_prefill_q5"},
        {"moe_prefill_fp32.metal", "hc_up_mix_prefill_q6"}, {"moe_prefill_fp32.metal", "hc_up_mix_prefill_q8"},
        {"moe_prefill_fp32.metal", "moe_prefill_gate_up_swiglu_q3"}, {"moe_prefill_fp32.metal", "moe_prefill_down_q3"},
        {"moe_prefill_fp32.metal", "moe_prefill_gate_up_swiglu_q4"}, {"moe_prefill_fp32.metal", "moe_prefill_down_q4"},
        {"moe_prefill_fp32.metal", "moe_prefill_sh_gate_up_swiglu_q8"},
        {"moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q0"}, {"moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q4"},
        {"moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q5"}, {"moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q6"},
        {"moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q8"},
        {"moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q0"}, {"moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q4"},
        {"moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q5"}, {"moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q6"},
        {"moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q8"},
        {"moe_prefill_qmm.metal", "hc_apply_write_f4"},
        {"moe_prefill_qmm.metal", "hc_up_mix_prefill_bf16_q4"}, {"moe_prefill_qmm.metal", "hc_up_mix_prefill_bf16_q5"},
        {"moe_prefill_qmm.metal", "hc_up_mix_prefill_bf16_q6"}, {"moe_prefill_qmm.metal", "hc_up_mix_prefill_bf16_q8"},
        {"moe_prefill_qmm.metal", "hc_inject_prefill_q4"}, {"moe_prefill_qmm.metal", "hc_inject_prefill_q5"},
        {"moe_prefill_qmm.metal", "hc_inject_prefill_q6"}, {"moe_prefill_qmm.metal", "hc_inject_prefill_q8"},
        {"moe_prefill_moe.metal", "moe_prefill_zero"}, {"moe_prefill_moe.metal", "moe_prefill_router_bf16"},
        {"moe_prefill_moe.metal", "moe_prefill_route_count"}, {"moe_prefill_moe.metal", "moe_prefill_prefix_tiles"},
        {"moe_prefill_moe.metal", "moe_prefill_prefix_tiles_64"}, {"moe_prefill_moe.metal", "moe_prefill_scatter"},
        {"moe_prefill_moe.metal", "moe_prefill_gate_up_swiglu_bf16_q3"}, {"moe_prefill_moe.metal", "moe_prefill_down_bf16_q3"},
        {"moe_prefill_moe.metal", "moe_prefill_gate_up_swiglu_bf16_q4"}, {"moe_prefill_moe.metal", "moe_prefill_down_bf16_q4"},
        {"moe_prefill_moe.metal", "moe_prefill_shared_swiglu"}, {"moe_prefill_moe.metal", "moe_prefill_sh_gate_up_swiglu_bf16_q8"},
        {"moe_prefill_moe.metal", "moe_prefill_sh_egate"}, {"moe_prefill_moe.metal", "moe_prefill_reduce_shared"},
        {"moe_prefill_seq.metal", "qsa_sdpa_prefill"}, {"moe_prefill_seq.metal", "qsa_sdpa_sparse_gqa8_mma"},
        {"moe_prefill_seq.metal", "gdn_recurrent_prefill"},
        {"moe_prefill_seq.metal", "gdn_wy_prep"}, {"moe_prefill_seq.metal", "gdn_wy_scan"},
    };
    if (!ctx.precompile_pipelines(kAllPsoSpecs, e)) return false;

    auto P = [&](const char* file, const char* fn) { return ctx.pipeline(file, fn, e); };
    pso_g1 = P("qmm.metal", "qmm_gemv_m1");
    pso_g4 = P("qmm.metal", "qmm_gemv_m4");
    pso_gemm = P("qmm.metal", "qmm_gemm_tiled");
    pso_hc_wn = P("hc_norm.metal", "hc_write_norm");
    pso_hc_silu = P("hc_norm.metal", "hc_silu_div4");
    pso_hc_mix = P("hc_norm.metal", "hc_mix_streams");
    pso_gconv = P("gdn.metal", "gdn_conv1d_silu_update");
    pso_gl2 = P("gdn.metal", "gdn_qk_l2norm");
    pso_ggates = P("gdn.metal", "gdn_gates");
    pso_grec = P("gdn.metal", "gdn_recurrent_step");
    pso_gnorm = P("gdn.metal", "gdn_rmsnorm_gated");
    pso_qprep = P("qsa.metal", "qsa_prep_qkv_rope");
    pso_qiprep = P("qsa.metal", "qsa_indexer_prep");
    pso_qpool = P("qsa.metal", "qsa_indexer_pool_blocks");
    pso_qscores = P("qsa.metal", "qsa_indexer_scores");
    pso_qscores_tiled = P("qsa.metal", "qsa_indexer_scores_tiled");
    pso_qtopk = P("qsa.metal", "qsa_indexer_topk");
    pso_qsdpa = P("qsa.metal", "qsa_sdpa_gated");
    pso_qsdpa_m4 = P("qsa.metal", "qsa_sdpa_gated_m4");
    pso_qsdpa_sparse8 = P("qsa.metal", "qsa_sdpa_sparse_gqa8");
    pso_qsdpa_sparse8_mma = P("moe_prefill_seq.metal", "qsa_sdpa_sparse_gqa8_mma");
    if (!pso_qsdpa_m4 || !pso_qsdpa_sparse8 || !pso_qsdpa_sparse8_mma) return false;
    if (kv_q8) {
        pso_qprep_q8 = P("qsa.metal", "qsa_prep_q8");
        pso_qsdpa_q8 = P("qsa.metal", "qsa_sdpa_q8");
        pso_qsdpa_m4_q8 = P("qsa.metal", "qsa_sdpa_m4_q8");
        pso_qsdpa_sparse8_q8 = P("qsa.metal", "qsa_sdpa_sparse_gqa8_q8");
        pso_qsdpa_sparse8_q8_mma = P("moe_prefill_seq.metal", "qsa_sdpa_sparse_gqa8_q8_mma");
        pso_qsdpa_prefill_q8 = P("qsa.metal", "qsa_sdpa_prefill_q8");
        if (!pso_qprep_q8 || !pso_qsdpa_q8 || !pso_qsdpa_m4_q8 || !pso_qsdpa_sparse8_q8 ||
            !pso_qsdpa_sparse8_q8_mma || !pso_qsdpa_prefill_q8)
            return false;
    }
    pso_mrouter = P("moe.metal", "moe_router_logits");
    pso_mselect = P("moe.metal", "moe_select_union");
    pso_mgateup = P("moe.metal", "moe_gate_up_swiglu_q3_union");
    pso_mdown = P("moe.metal", "moe_down_accum_q3_union");
    pso_mshgu = P("moe.metal", "moe_shared_gate_up_q8");
    pso_mfin = P("moe.metal", "moe_shared_down_reduce_q8");
    pso_pnorm = P("ple.metal", "ple_norm_gate");
    pso_pconv = P("ple.metal", "ple_dilated_conv_add");
    pso_embed = P("sampler.metal", "embed_lookup_q8_batch");
    pso_hcw = P("sampler.metal", "hc_apply_write");
    pso_am1 = P("sampler.metal", "argmax_stage1");
    pso_am2 = P("sampler.metal", "argmax_stage2");
    pso_hc_up_mix = P("sampler.metal", "hc_up_mix_m1");
    pso_moe_down_m1 = P("sampler.metal", "moe_down_fused_m1");
    pso_mgateup_m1 = P("sampler.metal", "moe_gate_up_swiglu_q3_m1");
    pso_gconv_l2_m1 = P("sampler.metal", "gdn_conv_l2norm_m1");
    pso_grec_rms_m1 = P("sampler.metal", "gdn_recurrent_rmsnorm_m1");
    pso_hc_up_mix_m4 = P("mtp_verify.metal", "hc_up_mix_m4");
    pso_mgateup_m4 = P("mtp_verify.metal", "moe_gate_up_swiglu_q3_m4");
    pso_mdown_m4 = P("mtp_verify.metal", "moe_down_fused_m4");
    pso_gconv_replay = P("mtp_verify.metal", "gdn_conv_replay");
    pso_pconv_adv = P("mtp_verify.metal", "ple_conv_advance");
    pso_slice = P("mtp_verify.metal", "slice_copy_f32");
    pso_slice_u32 = P("mtp_verify.metal", "slice_copy_u32");
    pso_amb1 = P("mtp_verify.metal", "argmax_batch_stage1");
    pso_amb2 = P("mtp_verify.metal", "argmax_batch_stage2");
    pso_g4_q4 = P("mtp_verify.metal", "qmm_gemv_q4_m4");
    pso_g4_q5 = P("mtp_verify.metal", "qmm_gemv_q5_m4");
    pso_g4_q6 = P("mtp_verify.metal", "qmm_gemv_q6_m4");
    pso_g4_q8 = P("mtp_verify.metal", "qmm_gemv_q8_m4");
    pso_hcup_q4 = P("mtp_verify.metal", "hc_up_mix_q4_m4");
    pso_hcup_q5 = P("mtp_verify.metal", "hc_up_mix_q5_m4");
    pso_hcup_q6 = P("mtp_verify.metal", "hc_up_mix_q6_m4");
    pso_hcup_q8 = P("mtp_verify.metal", "hc_up_mix_q8_m4");
    pso_mrouter_m4 = P("mtp_verify.metal", "moe_router_logits_m4");
    pso_mshgu_m4 = P("mtp_verify.metal", "moe_shared_gate_up_q8_m4");
    pso_gconv_l2_m4 = P("mtp_verify.metal", "gdn_conv_l2norm_m4");
    pso_top1 = P("mtp_verify.metal", "topk32_batch_stage1");
    pso_top2 = P("mtp_verify.metal", "topk32_batch_stage2");
    if (!pso_top1 || !pso_top2) return false;
    if (!pso_qscores_tiled) return false;
    if (!pso_g1 || !pso_g4 || !pso_hc_wn || !pso_hc_silu || !pso_hc_mix || !pso_gconv || !pso_gl2 || !pso_ggates ||
        !pso_grec || !pso_gnorm || !pso_qprep || !pso_qiprep || !pso_qpool || !pso_qscores || !pso_qtopk ||
        !pso_qsdpa || !pso_mrouter || !pso_mselect || !pso_mgateup || !pso_mdown || !pso_mshgu || !pso_mfin ||
        !pso_pnorm || !pso_pconv || !pso_embed || !pso_hcw || !pso_am1 || !pso_am2 || !pso_hc_up_mix ||
        !pso_moe_down_m1 || !pso_mgateup_m1 || !pso_gconv_l2_m1 || !pso_grec_rms_m1 || !pso_hc_up_mix_m4 ||
        !pso_mgateup_m4 || !pso_mdown_m4 || !pso_gconv_replay || !pso_pconv_adv || !pso_slice || !pso_slice_u32 ||
        !pso_amb1 || !pso_amb2)
        return false;
    pso_sk8_q4 = P("mtp_verify.metal", "qmm_splitk8_q4_m4");
    pso_sk8_q5 = P("mtp_verify.metal", "qmm_splitk8_q5_m4");
    pso_sk8_q6 = P("mtp_verify.metal", "qmm_splitk8_q6_m4");
    pso_sk8_q8 = P("mtp_verify.metal", "qmm_splitk8_q8_m4");
    if (!pso_g4_q4 || !pso_g4_q5 || !pso_g4_q6 || !pso_g4_q8 || !pso_hcup_q4 || !pso_hcup_q5 || !pso_hcup_q6 ||
        !pso_hcup_q8 || !pso_mrouter_m4 || !pso_mshgu_m4 || !pso_gconv_l2_m4 || !pso_sk8_q4 ||
        !pso_sk8_q5 || !pso_sk8_q6 || !pso_sk8_q8)
        return false;
    pso_hc_di_q4 = P("mtp_verify.metal", "hc_down_inj_splitk4_q4_m4");
    pso_hc_di_q5 = P("mtp_verify.metal", "hc_down_inj_splitk4_q5_m4");
    pso_hc_di_q6 = P("mtp_verify.metal", "hc_down_inj_splitk4_q6_m4");
    pso_hc_di_q8 = P("mtp_verify.metal", "hc_down_inj_splitk4_q8_m4");
    if (!pso_hc_di_q4 || !pso_hc_di_q5 || !pso_hc_di_q6 || !pso_hc_di_q8) return false;
    pso_g6_q4 = P("mtp_verify.metal", "qmm_gemv_q4_m6");
    pso_g6_q5 = P("mtp_verify.metal", "qmm_gemv_q5_m6");
    pso_g6_q6 = P("mtp_verify.metal", "qmm_gemv_q6_m6");
    pso_g6_q8 = P("mtp_verify.metal", "qmm_gemv_q8_m6");
    pso_hcup6_q4 = P("mtp_verify.metal", "hc_up_mix_q4_m6");
    pso_hcup6_q5 = P("mtp_verify.metal", "hc_up_mix_q5_m6");
    pso_hcup6_q6 = P("mtp_verify.metal", "hc_up_mix_q6_m6");
    pso_hcup6_q8 = P("mtp_verify.metal", "hc_up_mix_q8_m6");
    pso_sk8_6_q4 = P("mtp_verify.metal", "qmm_splitk8_q4_m6");
    pso_sk8_6_q5 = P("mtp_verify.metal", "qmm_splitk8_q5_m6");
    pso_sk8_6_q6 = P("mtp_verify.metal", "qmm_splitk8_q6_m6");
    pso_sk8_6_q8 = P("mtp_verify.metal", "qmm_splitk8_q8_m6");
    pso_hc_di6_q4 = P("mtp_verify.metal", "hc_down_inj_splitk4_q4_m6");
    pso_hc_di6_q5 = P("mtp_verify.metal", "hc_down_inj_splitk4_q5_m6");
    pso_hc_di6_q6 = P("mtp_verify.metal", "hc_down_inj_splitk4_q6_m6");
    pso_hc_di6_q8 = P("mtp_verify.metal", "hc_down_inj_splitk4_q8_m6");
    pso_mrouter_m6 = P("mtp_verify.metal", "moe_router_logits_m6");
    pso_mshgu_m6 = P("mtp_verify.metal", "moe_shared_gate_up_q8_m6");
    pso_mgateup_m6 = P("mtp_verify.metal", "moe_gate_up_swiglu_q3_m6");
    pso_mdown_m6 = P("mtp_verify.metal", "moe_down_fused_m6");
    if (!pso_g6_q4 || !pso_g6_q5 || !pso_g6_q6 || !pso_g6_q8 || !pso_hcup6_q4 || !pso_hcup6_q5 || !pso_hcup6_q6 ||
        !pso_hcup6_q8 || !pso_sk8_6_q4 || !pso_sk8_6_q5 || !pso_sk8_6_q6 || !pso_sk8_6_q8 || !pso_hc_di6_q4 ||
        !pso_hc_di6_q5 || !pso_hc_di6_q6 || !pso_hc_di6_q8 || !pso_mrouter_m6 || !pso_mshgu_m6 || !pso_mgateup_m6 ||
        !pso_mdown_m6)
        return false;
    pso_g8_q4 = P("mtp_verify.metal", "qmm_gemv_q4_m8");
    pso_g8_q5 = P("mtp_verify.metal", "qmm_gemv_q5_m8");
    pso_g8_q6 = P("mtp_verify.metal", "qmm_gemv_q6_m8");
    pso_g8_q8 = P("mtp_verify.metal", "qmm_gemv_q8_m8");
    pso_hcup_m8 = P("mtp_verify.metal", "hc_up_mix_m8");
    pso_hcup8_q4 = P("mtp_verify.metal", "hc_up_mix_q4_m8");
    pso_hcup8_q5 = P("mtp_verify.metal", "hc_up_mix_q5_m8");
    pso_hcup8_q6 = P("mtp_verify.metal", "hc_up_mix_q6_m8");
    pso_hcup8_q8 = P("mtp_verify.metal", "hc_up_mix_q8_m8");
    pso_sk8_8_q4 = P("mtp_verify.metal", "qmm_splitk8_q4_m8");
    pso_sk8_8_q5 = P("mtp_verify.metal", "qmm_splitk8_q5_m8");
    pso_sk8_8_q6 = P("mtp_verify.metal", "qmm_splitk8_q6_m8");
    pso_sk8_8_q8 = P("mtp_verify.metal", "qmm_splitk8_q8_m8");
    pso_hc_di8_q4 = P("mtp_verify.metal", "hc_down_inj_splitk4_q4_m8");
    pso_hc_di8_q5 = P("mtp_verify.metal", "hc_down_inj_splitk4_q5_m8");
    pso_hc_di8_q6 = P("mtp_verify.metal", "hc_down_inj_splitk4_q6_m8");
    pso_hc_di8_q8 = P("mtp_verify.metal", "hc_down_inj_splitk4_q8_m8");
    pso_mrouter_m8 = P("mtp_verify.metal", "moe_router_logits_m8");
    pso_mshgu_m8 = P("mtp_verify.metal", "moe_shared_gate_up_q8_m8");
    pso_mgateup_m8 = P("mtp_verify.metal", "moe_gate_up_swiglu_q3_m8");
    pso_mdown_m8 = P("mtp_verify.metal", "moe_down_fused_m8");
    pso_mdown_split_m8 = P("mtp_verify.metal", "moe_down_split_m8");
    pso_mdown_red_m8 = P("mtp_verify.metal", "moe_down_reduce_m8");
    pso_grec_rms_m4 = P("mtp_verify.metal", "gdn_recurrent_rmsnorm_m4");
    pso_grec_rms_m8 = P("mtp_verify.metal", "gdn_recurrent_rmsnorm_m8");
    pso_g8_mma_q0 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_q0");
    pso_g8_mma_q3 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_q3");
    pso_g8_mma_q4 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_q4");
    pso_g8_mma_q5 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_q5");
    pso_g8_mma_q6 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_q6");
    pso_g8_mma_q8 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_q8");
    pso_g8_hilo_q0 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q0");
    pso_g8_hilo_q3 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q3");
    pso_g8_hilo_q4 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q4");
    pso_g8_hilo_q5 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q5");
    pso_g8_hilo_q6 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q6");
    pso_g8_hilo_q8 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_hilo_q8");
    pso_g8_sk4_q0 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q0");
    pso_g8_sk4_q3 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q3");
    pso_g8_sk4_q4 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q4");
    pso_g8_sk4_q5 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q5");
    pso_g8_sk4_q6 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q6");
    pso_g8_sk4_q8 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_q8");
    pso_g8_sk4_hilo_q0 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q0");
    pso_g8_sk4_hilo_q3 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q3");
    pso_g8_sk4_hilo_q4 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q4");
    pso_g8_sk4_hilo_q5 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q5");
    pso_g8_sk4_hilo_q6 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q6");
    pso_g8_sk4_hilo_q8 = P("moe_prefill_qmm.metal", "qmm_gemm_m8_sk4_hilo_q8");
    pso_hc_up_mma_q0 = P("moe_prefill_qmm.metal", "hc_up_mix_mma_q0");
    pso_hc_up_mma_q3 = P("moe_prefill_qmm.metal", "hc_up_mix_mma_q3");
    pso_hc_up_mma_q4 = P("moe_prefill_qmm.metal", "hc_up_mix_mma_q4");
    pso_hc_up_mma_q5 = P("moe_prefill_qmm.metal", "hc_up_mix_mma_q5");
    pso_hc_up_mma_q6 = P("moe_prefill_qmm.metal", "hc_up_mix_mma_q6");
    pso_hc_up_mma_q8 = P("moe_prefill_qmm.metal", "hc_up_mix_mma_q8");
    pso_hc_di_mma_q0 = P("moe_prefill_qmm.metal", "hc_down_inj_mma_q0");
    pso_hc_di_mma_q3 = P("moe_prefill_qmm.metal", "hc_down_inj_mma_q3");
    pso_hc_di_mma_q4 = P("moe_prefill_qmm.metal", "hc_down_inj_mma_q4");
    pso_hc_di_mma_q5 = P("moe_prefill_qmm.metal", "hc_down_inj_mma_q5");
    pso_hc_di_mma_q6 = P("moe_prefill_qmm.metal", "hc_down_inj_mma_q6");
    pso_hc_di_mma_q8 = P("moe_prefill_qmm.metal", "hc_down_inj_mma_q8");
    if (!pso_g8_q4 || !pso_g8_q5 || !pso_g8_q6 || !pso_g8_q8 || !pso_hcup_m8 || !pso_hcup8_q4 || !pso_hcup8_q5 ||
        !pso_hcup8_q6 || !pso_hcup8_q8 || !pso_sk8_8_q4 || !pso_sk8_8_q5 || !pso_sk8_8_q6 || !pso_sk8_8_q8 ||
        !pso_hc_di8_q4 || !pso_hc_di8_q5 || !pso_hc_di8_q6 || !pso_hc_di8_q8 || !pso_mrouter_m8 || !pso_mshgu_m8 ||
        !pso_mgateup_m8 || !pso_mdown_m8 || !pso_mdown_split_m8 || !pso_mdown_red_m8 || !pso_grec_rms_m4 || !pso_grec_rms_m8 || !pso_g8_mma_q0 || !pso_g8_mma_q3 ||
        !pso_g8_mma_q4 || !pso_g8_mma_q5 || !pso_g8_mma_q6 || !pso_g8_mma_q8 || !pso_hc_up_mma_q0 ||
        !pso_hc_up_mma_q3 || !pso_hc_up_mma_q4 || !pso_hc_up_mma_q5 || !pso_hc_up_mma_q6 || !pso_hc_up_mma_q8 ||
        !pso_hc_di_mma_q0 || !pso_hc_di_mma_q3 || !pso_hc_di_mma_q4 || !pso_hc_di_mma_q5 || !pso_hc_di_mma_q6 ||
        !pso_hc_di_mma_q8 || !pso_g8_hilo_q0 || !pso_g8_hilo_q3 || !pso_g8_hilo_q4 || !pso_g8_hilo_q5 ||
        !pso_g8_hilo_q6 || !pso_g8_hilo_q8 || !pso_g8_sk4_q0 || !pso_g8_sk4_q3 || !pso_g8_sk4_q4 ||
        !pso_g8_sk4_q5 || !pso_g8_sk4_q6 || !pso_g8_sk4_q8 || !pso_g8_sk4_hilo_q0 || !pso_g8_sk4_hilo_q3 ||
        !pso_g8_sk4_hilo_q4 || !pso_g8_sk4_hilo_q5 || !pso_g8_sk4_hilo_q6 || !pso_g8_sk4_hilo_q8)
        return false;
    if (const char* sn = std::getenv("QWEN4_SK4_MAX_N"); sn && sn[0]) {
        qmm_sk4_max_n = static_cast<uint32_t>(std::max(0, std::atoi(sn)));
    }
    if (const char* mm = std::getenv("QWEN4_QMM_MMA_MIN_M"); mm && mm[0]) {
        qmm_mma_min_m = static_cast<uint32_t>(std::clamp(std::atoi(mm), 2, 16));
    }
    if (const char* m8 = std::getenv("QWEN4_QMM_M8_GEMM"); m8 && m8[0]) {
        qmm_m8_gemm = (std::atoi(m8) != 0);
    }
    if (const char* hl = std::getenv("QWEN4_QMM_HILO_MODE"); hl && hl[0]) {
        qmm_hilo_mode = static_cast<uint32_t>(std::clamp(std::atoi(hl), 0, 2));
    }
    if (const char* ms = std::getenv("QWEN4_MOE_DOWN_SPLIT"); ms && ms[0]) {
        moe_down_split = static_cast<uint32_t>(std::clamp(std::atoi(ms), 0, 16));
    }
    moe_use_m6 = env_true("QWEN4_MOE_USE_M6");
    pso_gemm_prefill = P("moe_prefill_fp32.metal", "qmm_gemm_prefill");
    pso_gemm_prefill_q0 = P("moe_prefill_fp32.metal", "qmm_gemm_prefill_q0");
    pso_gemm_prefill_q4 = P("moe_prefill_fp32.metal", "qmm_gemm_prefill_q4");
    pso_gemm_prefill_q5 = P("moe_prefill_fp32.metal", "qmm_gemm_prefill_q5");
    pso_gemm_prefill_q6 = P("moe_prefill_fp32.metal", "qmm_gemm_prefill_q6");
    pso_gemm_prefill_q8 = P("moe_prefill_fp32.metal", "qmm_gemm_prefill_q8");
    pso_gemm_bf16_q0 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q0");
    pso_gemm_bf16_q4 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q4");
    pso_gemm_bf16_q5 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q5");
    pso_gemm_bf16_q6 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q6");
    pso_gemm_bf16_q8 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_q8");
    pso_gemm_bf16_128_q0 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q0");
    pso_gemm_bf16_128_q4 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q4");
    pso_gemm_bf16_128_q5 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q5");
    pso_gemm_bf16_128_q6 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q6");
    pso_gemm_bf16_128_q8 = P("moe_prefill_qmm.metal", "qmm_gemm_prefill_bf16_128_q8");
    pso_hcw_f4 = P("moe_prefill_qmm.metal", "hc_apply_write_f4");
    pso_hcup_pf_q4 = P("moe_prefill_fp32.metal", "hc_up_mix_prefill_q4");
    pso_hcup_pf_q5 = P("moe_prefill_fp32.metal", "hc_up_mix_prefill_q5");
    pso_hcup_pf_q6 = P("moe_prefill_fp32.metal", "hc_up_mix_prefill_q6");
    pso_hcup_pf_q8 = P("moe_prefill_fp32.metal", "hc_up_mix_prefill_q8");
    pso_hcup_bf16_q4 = P("moe_prefill_qmm.metal", "hc_up_mix_prefill_bf16_q4");
    pso_hcup_bf16_q5 = P("moe_prefill_qmm.metal", "hc_up_mix_prefill_bf16_q5");
    pso_hcup_bf16_q6 = P("moe_prefill_qmm.metal", "hc_up_mix_prefill_bf16_q6");
    pso_hcup_bf16_q8 = P("moe_prefill_qmm.metal", "hc_up_mix_prefill_bf16_q8");
    pso_hc_inj_q4 = P("moe_prefill_qmm.metal", "hc_inject_prefill_q4");
    pso_hc_inj_q5 = P("moe_prefill_qmm.metal", "hc_inject_prefill_q5");
    pso_hc_inj_q6 = P("moe_prefill_qmm.metal", "hc_inject_prefill_q6");
    pso_hc_inj_q8 = P("moe_prefill_qmm.metal", "hc_inject_prefill_q8");
    pso_qsdpa_prefill = P("moe_prefill_seq.metal", "qsa_sdpa_prefill");
    pso_m_zero = P("moe_prefill_moe.metal", "moe_prefill_zero");
    pso_m_router_bf16 = P("moe_prefill_moe.metal", "moe_prefill_router_bf16");
    pso_m_route = P("moe_prefill_moe.metal", "moe_prefill_route_count");
    pso_m_prefix = P("moe_prefill_moe.metal", "moe_prefill_prefix_tiles");
    pso_m_prefix64 = P("moe_prefill_moe.metal", "moe_prefill_prefix_tiles_64");
    pso_m_scatter = P("moe_prefill_moe.metal", "moe_prefill_scatter");
    pso_m_gu_q3 = P("moe_prefill_fp32.metal", "moe_prefill_gate_up_swiglu_q3");
    pso_m_dn_q3 = P("moe_prefill_fp32.metal", "moe_prefill_down_q3");
    pso_m_gu_bf16_q3 = P("moe_prefill_moe.metal", "moe_prefill_gate_up_swiglu_bf16_q3");
    pso_m_dn_bf16_q3 = P("moe_prefill_moe.metal", "moe_prefill_down_bf16_q3");
    pso_m_shsw = P("moe_prefill_moe.metal", "moe_prefill_shared_swiglu");
    pso_m_sh_gu_q8 = P("moe_prefill_fp32.metal", "moe_prefill_sh_gate_up_swiglu_q8");
    pso_m_sh_gu_bf16_q8 = P("moe_prefill_moe.metal", "moe_prefill_sh_gate_up_swiglu_bf16_q8");
    pso_m_sh_egate = P("moe_prefill_moe.metal", "moe_prefill_sh_egate");
    pso_m_red = P("moe_prefill_moe.metal", "moe_prefill_reduce_shared");
    pso_grec_pf = P("moe_prefill_seq.metal", "gdn_recurrent_prefill");
    pso_gdn_wy_prep = P("moe_prefill_seq.metal", "gdn_wy_prep");
    pso_gdn_wy_scan = P("moe_prefill_seq.metal", "gdn_wy_scan");
    if (!pso_gemm || !pso_gemm_prefill || !pso_gemm_prefill_q0 || !pso_gemm_prefill_q4 || !pso_gemm_prefill_q5 ||
        !pso_gemm_prefill_q6 || !pso_gemm_prefill_q8 || !pso_gemm_bf16_q0 || !pso_gemm_bf16_q4 || !pso_gemm_bf16_q5 ||
        !pso_gemm_bf16_q6 || !pso_gemm_bf16_q8 || !pso_gemm_bf16_128_q0 || !pso_gemm_bf16_128_q4 ||
        !pso_gemm_bf16_128_q5 || !pso_gemm_bf16_128_q6 || !pso_gemm_bf16_128_q8 || !pso_hcw_f4 || !pso_hcup_pf_q4 ||
        !pso_hcup_pf_q5 || !pso_hcup_pf_q6 || !pso_hcup_pf_q8 || !pso_hcup_bf16_q4 || !pso_hcup_bf16_q5 ||
        !pso_hcup_bf16_q6 || !pso_hcup_bf16_q8 || !pso_hc_inj_q4 || !pso_hc_inj_q5 ||
        !pso_hc_inj_q6 || !pso_hc_inj_q8 || !pso_qsdpa_prefill || !pso_m_zero ||
        !pso_m_router_bf16 || !pso_m_route || !pso_m_prefix || !pso_m_prefix64 || !pso_m_scatter || !pso_m_gu_q3 ||
        !pso_m_dn_q3 || !pso_m_gu_bf16_q3 || !pso_m_dn_bf16_q3 || !pso_m_shsw || !pso_m_sh_gu_q8 ||
        !pso_m_sh_gu_bf16_q8 || !pso_m_sh_egate || !pso_m_red || !pso_grec_pf || !pso_gdn_wy_prep || !pso_gdn_wy_scan)
        return false;

    for (int j = 0; j < 32; ++j) inv_freq[j] = static_cast<float>(1.0 / std::pow(1e7, 2.0 * j / 64.0));

    // ---- embedding / mixer / lm_head ----
    {
        const std::string pre = "language_model.model.embed_tokens";
        const TensorInfo* wt = model.find(pre + ".weight");
        const TensorInfo* st = model.find(pre + ".scales");
        const TensorInfo* bt = model.find(pre + ".biases");
        if (!wt || !st || !bt) {
            *e = "embed_tokens tensors missing";
            return false;
        }
        QuantInfo q = model.quant_for_module(pre);
        if (!q.quantized() || q.bits != 8) {
            *e = "embed_tokens must be 8-bit quantized";
            return false;
        }
        uint32_t sh = 0;
        while ((1 << sh) < q.group_size) ++sh;
        if ((1 << sh) != q.group_size || wt->dtype != "U32" || wt->shape.size() != 2 ||
            wt->shape[0] != static_cast<int64_t>(kVocab) || wt->shape[1] != static_cast<int64_t>(kHid / 4) ||
            st->shape.size() != 2 || st->shape[0] != static_cast<int64_t>(kVocab) ||
            st->shape[1] != static_cast<int64_t>(kHid >> sh) || st->dtype != "BF16" || bt->dtype != "BF16" ||
            bt->shape != st->shape) {
            *e = "embed_tokens dtype/shape mismatch";
            return false;
        }
        emb_w = ctx.tensor_view_by_name(model, pre + ".weight", e);
        emb_s = ctx.tensor_view(model, *st);
        emb_b = ctx.tensor_view(model, *bt);
        if (!emb_w.ok || !emb_s.ok || !emb_b.ok) {
            *e = "failed to wrap embed_tokens";
            return false;
        }
        emb_bits = 8;
        emb_gs_shift = sh;
        emb_w_stride = static_cast<uint32_t>(wt->shape[1]);
        emb_s_stride = kHid >> sh;
    }
    if (!load_hc("language_model.model.hyper_connection_mixer", false, &mixer, e)) return false;
    if (!load_proj("language_model.lm_head", kHid, kLmHeadN, &lm_head, e)) return false;
    if (lm_head.bits == 0) {
        *e = "lm_head expected quantized";
        return false;
    }

    // ---- PLE (layer 1) ----
    {
        const std::string P1 = "language_model.model.layers.1.ple.";
        if (!load_proj(P1 + "key_proj", kHid, kHyper, &pw.key, e)) return false;
        if (!load_proj(P1 + "value_proj", kHid, kHid, &pw.val, e)) return false;
        if (!load_bf16(P1 + "norm_key.weight", kHyper, &pw.nk, e)) return false;
        if (!load_bf16(P1 + "norm_query.weight", kHyper, &pw.nq, e)) return false;
        if (!load_bf16(P1 + "norm_conv.weight", kHyper, &pw.nc, e)) return false;
        if (!load_bf16(P1 + "conv1d.weight", static_cast<size_t>(kHyper) * 4, &pw.cw, e)) return false;
    }

    // ---- layers ----
    layers.resize(kLayers);
    for (uint32_t l = 0; l < kLayers; ++l) {
        Layer& L = layers[l];
        const std::string pre = "language_model.model.layers." + std::to_string(l);
        L.is_qsa = ((l + 1) % 4 == 0);
        if (!load_hc(pre + ".attn_hyper_connection", true, &L.attn_hc, e)) return false;
        if (!load_hc(pre + ".mlp_hyper_connection", true, &L.mlp_hc, e)) return false;
        if (!load_moe(l, &L.moe, e)) return false;
        if (L.is_qsa) {
            const std::string a = pre + ".self_attn";
            QsaW& Q = L.qsa;
            if (!load_proj(a + ".q_proj", kHid, kQsaHq * kQsaD * 2, &Q.q, e)) return false;
            if (!load_proj(a + ".k_proj", kHid, 2 * kQsaD, &Q.k, e)) return false;
            if (!load_proj(a + ".v_proj", kHid, 2 * kQsaD, &Q.v, e)) return false;
            if (!load_proj(a + ".o_proj", kQsaHq * kQsaD, kHid, &Q.o, e)) return false;
            if (!load_proj(a + ".indexer.index_qk_proj", kHid, 5 * kIdxD, &Q.qk, e)) return false;
            if (!load_bf16(a + ".q_norm.weight", kQsaD, &Q.qn, e)) return false;
            if (!load_bf16(a + ".k_norm.weight", kQsaD, &Q.kn, e)) return false;
            if (!load_bf16(a + ".indexer.q_layernorm.weight", kIdxD, &Q.iqn, e)) return false;
            if (!load_bf16(a + ".indexer.k_layernorm.weight", kIdxD, &Q.ikn, e)) return false;
            const size_t S = max_seq;
            const size_t kv_elem = kv_q8 ? 1 : 2;  // int8 (Q8/g64) vs FP16 KV cache
            L.kc = ctx.alloc_buffer(2 * S * kQsaD * kv_elem);
            L.vc = ctx.alloc_buffer(2 * S * kQsaD * kv_elem);
            if (kv_q8) {
                L.kc_s = ctx.alloc_buffer(2 * S * kQsaGroups * 2);  // FP16 scale per 64-group
                L.vc_s = ctx.alloc_buffer(2 * S * kQsaGroups * 2);
                if (!L.kc_s.ok() || !L.vc_s.ok()) {
                    *e = "QSA Q8 scale alloc failed";
                    return false;
                }
            }
            L.ikc = ctx.alloc_buffer(S * kIdxD * 2);  // FP16
            L.ipos = ctx.alloc_buffer(S * 4);
            L.bkeys = ctx.alloc_buffer((S / 4 + 1) * kIdxD * 2);  // FP16
            if (!L.kc.ok() || !L.vc.ok() || !L.ikc.ok() || !L.ipos.ok() || !L.bkeys.ok()) {
                *e = "QSA cache alloc failed";
                return false;
            }
        } else {
            const std::string a = pre + ".linear_attn";
            GdnW& G = L.gdn;
            if (!load_proj(a + ".in_proj_qkv", kHid, kConvDim, &G.qkv, e)) return false;
            if (!load_proj(a + ".in_proj_z", kHid, kVdim, &G.z, e)) return false;
            if (!load_proj(a + ".in_proj_a", kHid, kHv, &G.a, e)) return false;
            if (!load_proj(a + ".in_proj_b", kHid, kHv, &G.b, e)) return false;
            if (!load_proj(a + ".out_proj", kVdim, kHid, &G.out, e)) return false;
            if (!load_bf16(a + ".conv1d.weight", static_cast<size_t>(kConvDim) * 4, &G.conv_w, e)) return false;
            if (!load_bf16(a + ".A_log", kHv, &G.a_log, e)) return false;
            if (!load_bf16(a + ".dt_bias", kHv, &G.dt_bias, e)) return false;
            if (!load_bf16(a + ".norm.weight", kDk, &G.norm_w, e)) return false;
            for (int s = 0; s < 2; ++s) {
                L.conv[s] = ctx.alloc_buffer(3ull * kConvDim * 4);
                L.rec[s] = ctx.alloc_buffer(static_cast<size_t>(kHv) * kDk * kDk * 4);
                if (!L.conv[s].ok() || !L.rec[s].ok()) {
                    *e = "GDN state alloc failed";
                    return false;
                }
            }
            {
                auto rbf = [&](GpuBuffer& b, size_t floats) {
                    b = ctx.alloc_buffer(floats * 4);
                    return b.ok();
                };
                if (!rbf(L.rb_mixed, static_cast<size_t>(kMaxM) * kConvDim) ||
                    !rbf(L.rb_qn, static_cast<size_t>(kMaxM) * kHk * kDk) ||
                    !rbf(L.rb_kn, static_cast<size_t>(kMaxM) * kHk * kDk) ||
                    !rbf(L.rb_conv, static_cast<size_t>(kMaxM) * kConvDim) ||
                    !rbf(L.rb_g, static_cast<size_t>(kMaxM) * kHv) || !rbf(L.rb_beta, static_cast<size_t>(kMaxM) * kHv)) {
                    *e = "GDN rollback buffer alloc failed";
                    return false;
                }
            }
        }
    }

    // ---- activations ----
    bool all_ok = true;
    auto fb = [&](GpuBuffer& b, size_t floats) {
        b = ctx.alloc_buffer(floats * 4);
        all_ok = all_ok && b.ok();
    };
    // Spec-verify / rollback sized buffers (kMaxM rows); m_tkidx/m_tkw allow M <= 8 for profiling.
    fb(m_tkidx, 8 * 8);
    fb(m_tkw, 8 * 8);
    fb(m_uniq, 64);
    fb(m_unionw, 64 * 8);
    fb(m_nuniq, 4);
    fb(m_act, 64ull * kMaxM * 512);
    fb(m_routed, 64ull * kMaxM * kHid);
    for (int s = 0; s < 2; ++s) fb(ple_conv[s], static_cast<size_t>(kPleState) * kHyper);
    fb(logits, static_cast<size_t>(kMaxM) * kVocab);
    top32_partial = ctx.alloc_buffer(kMaxM * top32_parts(kVocab) * kTop32PartialStride * sizeof(TopKItem));
    top32_out = ctx.alloc_buffer(kMaxM * kTop32 * sizeof(TopKItem));
    all_ok = all_ok && top32_partial.ok() && top32_out.ok();
    fb(part_val, kMaxM * 256);
    fb(part_idx, kMaxM * 256);
    fb(out_id, 4);
    fb(out_val, 4);
    fb(last_h_main, kHyper);
    fb(prev_h_main, static_cast<size_t>(kCatchupStageRows) * kHyper);
    for (uint32_t s = 0; s < kMaxK; ++s) fb(mtp_h_chain[s], kHyper);
    fb(draft_toks, 16);
    fb(verify_out_ids, kMaxM);
    fb(dump_embed, kHyper);
    fb(dump_layers, static_cast<size_t>(kLayers) * kHyper);
    if (!all_ok) {
        *e = "activation buffer alloc failed";
        return false;
    }
    if (!ensure_prefill_bufs(e)) return false;
    if (!batch.init(&ctx, 8 * 1024 * 1024, e)) return false;
    if (!mtp_batch.init(&ctx, 4 * 1024 * 1024, e)) return false;
    if (!rb_batch.init(&ctx, 512 * 1024, e)) return false;
    mtp_shared.emb_w = emb_w;
    mtp_shared.emb_s = emb_s;
    mtp_shared.emb_b = emb_b;
    mtp_shared.emb_bits = emb_bits;
    mtp_shared.emb_gs_shift = emb_gs_shift;
    mtp_shared.emb_w_stride = emb_w_stride;
    mtp_shared.emb_s_stride = emb_s_stride;
    mtp_shared.lm_w = lm_head.w;
    mtp_shared.lm_s = lm_head.s;
    mtp_shared.lm_b = lm_head.b;
    mtp_shared.lm_bits = lm_head.bits;
    mtp_shared.lm_gs_shift = lm_head.gs_shift;
    mtp_shared.lm_w_stride = lm_head.w_stride;
    mtp_shared.lm_s_stride = lm_head.s_stride;
    mtp_shared.lm_N = kVocab;
    std::memcpy(mtp_shared.inv_freq, inv_freq, sizeof(inv_freq));
    if (!mtp.init(ctx, model, mtp_shared, max_seq, e)) return false;
    for (uint32_t l = 0; l < kLayers; ++l) dflash_cap_slot[l] = -1;
    if (const char* dfp = std::getenv("QWEN4_DFLASH_DIR"); dfp && dfp[0]) {
        dflash_dir = dfp;
        if (!dflash.init(ctx, dflash_dir, mtp_shared, e)) return false;
        dflash_stage = ctx.alloc_buffer(static_cast<size_t>(kPrefillChunk) * dflash.stage_row_floats() * 4u);
        if (!dflash_stage.ok()) {
            *e = "dflash_stage buffer alloc failed";
            return false;
        }
        for (uint32_t l = 0; l < kLayers; ++l) dflash_cap_slot[l] = dflash.capture_slot_for_trunk_layer(l);
    }
    if (attn_ov_loaded) {
        if (attn_ov_applied == 0) {
            *e = "attn-override: no projections matched " + attn_override;
            return false;
        }
        std::fprintf(stderr, "[attn-override] %s: %u projections overridden (%zu tensors in file)\n", attn_override.c_str(),
                     attn_ov_applied, attn_ov_model.tensors().size());
    }
    if (const char* lp = std::getenv("QWEN4_LORA_PATH")) {
        if (lp[0] && !load_lora(lp, e)) return false;
    }
    if (const char* mp = std::getenv("QWEN4_MODES_PATH")) {
        if (mp[0] && !load_modes(mp, e)) return false;
    }
    ctx.commit_residency();
    reset();
    this->model_dir = model_dir;
    prefix_cache.clear();  // A checkpoint is only valid for the model that produced it.
    log_prefix_stats("init");
    if (const char* mo = std::getenv("QWEN4_MTP_OVERRIDE")) mtp_override = mo;
    if (const char* pd = std::getenv("QWEN4_PREFIX_CACHE_DIR")) {
        if (pd[0] && prefix_codec == GdnRecCodec::kFp32) {
            long long mib = 4096;
            if (const char* ms = std::getenv("QWEN4_PREFIX_CACHE_DISK_MIB")) {
                const long long v = std::atoll(ms);
                if (v > 0) mib = v;
            }
            std::string de;
            const uint64_t fp = DiskPrefixCache::compute_model_fingerprint(
                model_dir, mtp_override, lora_loaded ? lora_path : std::string(), lora_scale, attn_override, kv_q8,
                dflash_dir);
            const size_t mb = static_cast<size_t>(mib) << 20;
            if (disk.init(pd, fp, mb, &de))
                disk_max_bytes = mb;
            else
                std::fprintf(stderr, "[prefix-disk] WARNING: auto-enable failed: %s\n", de.c_str());
        }
    }
    return true;
}

// Allocates every scratch buffer used by an M <= kPrefillChunk step (~0.4 GiB total, idempotent).
bool Qwen4Engine::Impl::ensure_prefill_bufs(std::string* err) {
    if (prefill_ready) return true;
    const size_t R = kPrefillChunk;
    scores_rows = (max_seq >= 65536u) ? 512u : kPrefillChunk;
    const size_t pf_rows = R * 8ull;  // max sorted (token, expert) pairs
    bool all_ok = true;
    auto fb = [&](GpuBuffer& b, size_t floats) {
        b = ctx.alloc_buffer(floats * 4);
        all_ok = all_ok && b.ok();
    };
    fb(hyper_a, R * kHyper);
    fb(hyper_b, R * kHyper);
    fb(normed, R * kHyper);
    fb(mix_down, R * 256);
    fb(raw_inj, R * 4);
    fb(mix_act, R * 256);
    fb(mix_up, R * kHyper);
    fb(mixed, R * kHid);
    fb(inject_w, R * 4);
    fb(branch, R * kHid);
    fb(gmixed, R * kConvDim);
    fb(gz, R * kVdim);
    fb(ga, R * kHv);
    fb(gb, R * kHv);
    fb(gconv_out, R * kConvDim);
    fb(gqn, R * kHk * kDk);
    fb(gkn, R * kHk * kDk);
    fb(gg, R * kHv);
    fb(gbeta, R * kHv);
    fb(gy, R * kVdim);
    fb(ggated, R * kVdim);
    fb(q_proj_out, R * kQsaHq * 512);
    fb(k_raw, R * 512);
    fb(v_raw, R * 512);
    fb(idx_qk, R * 5 * kIdxD);
    fb(Qb, R * kQsaHq * kQsaD);
    fb(idx_q, R * 4 * kIdxD);
    fb(qgated, R * kQsaHq * kQsaD);
    fb(scores, static_cast<size_t>(scores_rows) * (max_seq / 4));
    fb(selected, R * kTopk);
    fb(m_logits, R * 256);
    fb(m_sact, R * 512);
    fb(m_sscale, R);
    fb(ple_emb, R * kHid);
    fb(ple_emb_alt, R * kHid);
    fb(ple_keys, R * kHyper);
    fb(ple_vals, R * kHid);
    fb(ple_gated, R * kHyper);
    fb(ple_normed, R * kHyper);
    fb(ple_out, R * kHyper);
    fb(tok_buf, R);
    fb(final_mixed, R * kHid);
    fb(h_main_ring, R * kHyper);  // layer-39 hidden states of the chunk (prefill_with_mtp / verify ring)
    fb(scratch_mtp_h, R * kHyper);
    fb(prev_acc_toks, R);
    fb(pf_tok_e, R * 8);
    fb(pf_tok_w, R * 8);
    fb(pf_counts, 512);
    fb(pf_offsets, 512);
    fb(pf_cursor, 512);
    fb(pf_tile_e, 1024);
    fb(pf_tile_m0, 1024);
    fb(pf_tile_mlen, 1024);
    fb(pf_total_tiles, 16);
    fb(pf_sorted_tok, pf_rows);
    fb(pf_tok_slot, R * 8);
    fb(pf_act_sorted, pf_rows * 512);
    fb(pf_down_sorted, pf_rows * kHid);
    fb(pf_sh_g, R * 512);
    fb(pf_sh_u, R * 512);
    fb(pf_sh_d, R * kHid);
    fb(pf_gdn_w, R * kHv * kDk);
    fb(pf_gdn_u, R * kHv * kDk);
    fb(pf_gdn_logg, R * kHv);
    if (!all_ok) {
        if (err) *err = "prefill buffer alloc failed";
        return false;
    }
    prefill_ready = true;
    return true;
}

void Qwen4Engine::Impl::reset() {
    for (Layer& L : layers) {
        if (L.is_qsa) continue;
        for (int s = 0; s < 2; ++s) {
            std::memset(L.conv[s].data(), 0, L.conv[s].size);
            std::memset(L.rec[s].data(), 0, L.rec[s].size);
        }
    }
    for (int s = 0; s < 2; ++s) std::memset(ple_conv[s].data(), 0, ple_conv[s].size);
    pos = 0;
    pending_rb_a = 0;
    pending_df_a = 0;
    pending_df_start = 0;
    pending_df_stage_off = 0;
    logits_row = 0;
    cur_slot = 0;
    ple_slot = 0;
    ple_hist[0] = kEos;
    ple_hist[1] = kEos;
    mtp_catchup_h.clear();
    mtp_catchup_toks.clear();
    lookup.clear();
    mtp.reset();
    dflash.reset();
}

// ----------------------------------------------------------------------------------------------
// Encoders
// ----------------------------------------------------------------------------------------------
void Qwen4Engine::Impl::enc_hc(uint32_t M, const HcW& w, uint64_t in, uint64_t out, bool write, bool combine,
                               uint64_t mixed_out) {
    const bool use_bf16_hc = (M >= 16u && !pf_no_qmm && !pf_fp32 && (pos + M) >= 64u);
    HcParams hp{M, write ? 1u : 0u, combine ? 1u : 0u, w.norm.byte_rem};
    disp("hc_write_norm", pso_hc_wn,
         {in, A(branch), A(inject_w), w.norm.gpu_address, out, A(normed)}, &hp, sizeof(hp),
         MTLSizeMake(M * 4, 1, 1), MTLSizeMake(256, 1, 1));
    barrier();
    if (active_prof) prof_flush(active_prof->t_hc_norm);
    // Fused down+inject split-K4 (128 threads = 4 SGs per TG) with pre-SiLU; inject bits may differ from down bits.
    bool pre_silu = false;
    const bool up_spec_any = (w.up.bits == 4u || w.up.bits == 5u || w.up.bits == 6u || w.up.bits == 8u);
    id<MTLComputePipelineState> up_mma_pso =
        (qmm_m8_gemm && M >= qmm_mma_min_m && M <= kMaxM && w.up.K == 256u && (kHid & 7u) == 0u &&
         (w.up.bits == 0u || w.up.gs_shift >= 4u))
            ? hc_up_mma_for_bits(w.up.bits)
            : nil;
    id<MTLComputePipelineState> di_mma_pso =
        (qmm_m8_gemm && M >= qmm_mma_min_m && M <= kMaxM && w.down.gs_shift == 6u && (w.down.K & 31u) == 0u &&
         (w.down.N & 7u) == 0u && (!combine || (w.inject.gs_shift == 6u && w.inject.N <= 8u)))
            ? hc_di_mma_for_bits(w.down.bits)
            : nil;
    id<MTLComputePipelineState> di_pso = hc_di_for_bits(w.down.bits, M);
    if (di_mma_pso != nil ||
        (fused4 && M >= 2u && M <= kMaxM && w.down.gs_shift == 6u && w.down.K == 8192u &&
         (!combine || (w.inject.gs_shift == 6u && hc_di_for_bits(w.inject.bits, M) != nil)) && di_pso != nil)) {
        HcDownInjParams dp{};
        dp.M = M;
        dp.K = w.down.K;
        dp.N_down = w.down.N;
        dp.N_inj = combine ? w.inject.N : 0u;
        dp.bits = w.down.bits;
        dp.gs_shift = w.down.gs_shift;
        dp.d_w_rem = w.down.w.byte_rem;
        dp.d_s_rem = w.down.s.byte_rem;
        dp.d_b_rem = w.down.b.byte_rem;
        dp.d_w_stride = w.down.w_stride;
        dp.d_s_stride = w.down.s_stride;
        dp.has_inj = combine ? 1u : 0u;
        const Proj& ip = combine ? w.inject : w.down;
        dp.i_w_rem = ip.w.byte_rem;
        dp.i_s_rem = ip.s.byte_rem;
        dp.i_b_rem = ip.b.byte_rem;
        dp.i_w_stride = ip.w_stride;
        dp.i_s_stride = ip.s_stride;
        const bool up_spec = (up_mma_pso != nil) || (fused4 && up_spec_any);
        dp.p0 = combine ? w.inject.bits : 0u;
        dp.p1 = up_spec ? 1u : 0u;  // fuse silu(v * 0.25) when downstream hc_up_mix reads _p2/_p0
        pre_silu = up_spec;
        if (di_mma_pso != nil) {
            disp("hc_down_inj_mma", di_mma_pso,
                 {A(normed), w.down.w.gpu_address, w.down.s.gpu_address, w.down.b.gpu_address, ip.w.gpu_address,
                  ip.s.gpu_address, ip.b.gpu_address, A(mix_down), A(raw_inj)},
                 &dp, sizeof(dp), MTLSizeMake(w.down.N / 8u + (combine ? 1u : 0u), 1, 1),
                 MTLSizeMake(256, 1, 1));
        } else {
            disp("hc_down_inj_splitk4_m4", di_pso,
                 {A(normed), w.down.w.gpu_address, w.down.s.gpu_address, w.down.b.gpu_address, ip.w.gpu_address,
                  ip.s.gpu_address, ip.b.gpu_address, A(mix_down), A(raw_inj)},
                 &dp, sizeof(dp), MTLSizeMake(combine ? (w.down.N + w.inject.N) : w.down.N, 1, 1),
                 MTLSizeMake(128, 1, 1));
        }
    } else {
        qmm(M, w.down, A(normed), A(mix_down));
        if (combine) {
            id<MTLComputePipelineState> hinj =
                (M >= 16u && !pf_no_qmm && !pf_fp32 && w.inject.N == 4u && (w.inject.K % 256u) == 0u)
                    ? hc_inj_prefill_for_bits(w.inject.bits)
                    : nil;
            if (hinj != nil) {
                QmmParams q{};
                q.M = M;
                q.K = w.inject.K;
                q.N = w.inject.N;
                q.bits = w.inject.bits;
                q.gs_shift = w.inject.gs_shift;
                q.w_rem = w.inject.w.byte_rem;
                q.s_rem = w.inject.s.byte_rem;
                q.b_rem = w.inject.b.byte_rem;
                q.w_stride_u32 = w.inject.w_stride;
                q.s_stride_u16 = w.inject.s_stride;
                disp("hc_inject_prefill", hinj,
                     {A(normed), w.inject.w.gpu_address, w.inject.s.gpu_address, w.inject.b.gpu_address, A(raw_inj)},
                     &q, sizeof(q), MTLSizeMake((M + 15u) / 16u, 1, 1), MTLSizeMake(128, 1, 1));
            } else {
                qmm(M, w.inject, A(normed), A(raw_inj));
            }
        }
    }
    barrier();
    if (active_prof) prof_flush(active_prof->t_hc_qmm);
    if (M == 1u) {
        HcUpMixParams up{};
        up.K = w.up.K;
        up.group = kHid;
        up.bits = w.up.bits;
        up.gs_shift = w.up.gs_shift;
        up.w_rem = w.up.w.byte_rem;
        up.s_rem = w.up.s.byte_rem;
        up.b_rem = w.up.b.byte_rem;
        up.w_stride_u32 = w.up.w_stride;
        up.s_stride_u16 = w.up.s_stride;
        up.has_combine = combine ? 1u : 0u;
        disp("hc_up_mix_m1", pso_hc_up_mix,
             {A(mix_down), A(raw_inj), A(normed), w.up.w.gpu_address, w.up.s.gpu_address, w.up.b.gpu_address,
              mixed_out, A(inject_w)},
             &up, sizeof(up), MTLSizeMake(kHid / 4, 1, 1), MTLSizeMake(128, 1, 1));
        barrier();
    } else if (up_mma_pso != nil) {
        HcUpMixParams up{};
        up.K = w.up.K;
        up.group = kHid;
        up.bits = w.up.bits;
        up.gs_shift = w.up.gs_shift;
        up.w_rem = w.up.w.byte_rem;
        up.s_rem = w.up.s.byte_rem;
        up.b_rem = w.up.b.byte_rem;
        up.w_stride_u32 = w.up.w_stride;
        up.s_stride_u16 = w.up.s_stride;
        up.has_combine = combine ? 1u : 0u;
        up._p1 = M;
        up._p2 = pre_silu ? 1u : 0u;
        disp("hc_up_mix_mma", up_mma_pso,
             {A(mix_down), A(raw_inj), A(normed), w.up.w.gpu_address, w.up.s.gpu_address, w.up.b.gpu_address,
              mixed_out, A(inject_w)},
             &up, sizeof(up), MTLSizeMake(kHid / 8u, 1, 1), MTLSizeMake(128, 1, 1));
        barrier();
    } else if (fused4 && M <= kMaxM && hcup4_for_bits(w.up.bits, M) != nil) {
        HcUpMixParams up{};
        up.K = w.up.K;
        up.group = kHid;
        up.bits = w.up.bits;
        up.gs_shift = w.up.gs_shift;
        up.w_rem = w.up.w.byte_rem;
        up.s_rem = w.up.s.byte_rem;
        up.b_rem = w.up.b.byte_rem;
        up.w_stride_u32 = w.up.w_stride;
        up.s_stride_u16 = w.up.s_stride;
        up.has_combine = combine ? 1u : 0u;
        up._p1 = M;
        up._p2 = (pre_silu && up_spec_any) ? 1u : 0u;  // 1: hc_down_inj already applied silu(v * 0.25); 0: up_mix applies it
        disp("hc_up_mix_m4", hcup4_for_bits(w.up.bits, M),
             {A(mix_down), A(raw_inj), A(normed), w.up.w.gpu_address, w.up.s.gpu_address, w.up.b.gpu_address,
              mixed_out, A(inject_w)},
             &up, sizeof(up), MTLSizeMake(kHid / 4, 1, 1), MTLSizeMake(128, 1, 1));
        barrier();
    } else {
        disp("hc_silu_div4", pso_hc_silu, {A(mix_down), A(raw_inj), A(mix_act), A(inject_w)}, &hp, sizeof(hp),
             MTLSizeMake((M * 256 + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        barrier();
        if (active_prof) prof_flush(active_prof->t_hc_norm);
        const bool use_hcup_bf16 = (use_bf16_hc && w.up.N == kHyper && (w.up.K & 63u) == 0u);
        id<MTLComputePipelineState> hcup_bf16 = use_hcup_bf16 ? hc_up_mix_bf16_for_bits(w.up.bits) : nil;
        id<MTLComputePipelineState> hcup_pf =
            (!hcup_bf16 && M >= 16u && !pf_no_qmm && !pf_fp32) ? hc_up_mix_prefill_for_bits(w.up.bits) : nil;
        if ((hcup_bf16 != nil || hcup_pf != nil) && w.up.N == kHyper) {
            QmmParams q{};
            q.M = M;
            q.K = w.up.K;
            q.N = w.up.N;
            q.bits = w.up.bits;
            q.gs_shift = w.up.gs_shift;
            q.w_rem = w.up.w.byte_rem;
            q.s_rem = w.up.s.byte_rem;
            q.b_rem = w.up.b.byte_rem;
            q.w_stride_u32 = w.up.w_stride;
            q.s_stride_u16 = w.up.s_stride;
            if (hcup_bf16 != nil) {
                disp("hc_up_mix_prefill_bf16", hcup_bf16,
                     {A(mix_act), A(normed), w.up.w.gpu_address, w.up.s.gpu_address, w.up.b.gpu_address, mixed_out},
                     &q, sizeof(q), MTLSizeMake((M + 63u) / 64u, kHid / 64u, 1), MTLSizeMake(256, 1, 1));
            } else {
                disp("hc_up_mix_prefill", hcup_pf,
                     {A(mix_act), A(normed), w.up.w.gpu_address, w.up.s.gpu_address, w.up.b.gpu_address, mixed_out},
                     &q, sizeof(q), MTLSizeMake((M + 31u) / 32u, kHid / 32u, 1), MTLSizeMake(128, 1, 1));
            }
            barrier();
            if (active_prof) prof_flush(active_prof->t_hc_qmm);
        } else {
            qmm(M, w.up, A(mix_act), A(mix_up));
            barrier();
            if (active_prof) prof_flush(active_prof->t_hc_qmm);
            disp("hc_mix_streams", pso_hc_mix, {A(mix_up), A(normed), mixed_out}, &hp, sizeof(hp),
                 MTLSizeMake((M * kHid + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
            if (active_prof) prof_flush(active_prof->t_hc_norm);
        }
    }
}

void Qwen4Engine::Impl::enc_apply_write(uint32_t M, uint64_t in, uint64_t out, bool trailing_barrier) {
    HcWriteParams p{M, kHid, 4, 0};
    if (M >= 16u) {
        disp("hc_apply_write_f4", pso_hcw_f4, {in, A(branch), A(inject_w), out}, &p, sizeof(p),
             MTLSizeMake((M * kHid + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
    } else {
        disp("hc_apply_write", pso_hcw, {in, A(branch), A(inject_w), out}, &p, sizeof(p),
             MTLSizeMake((M * 4 * kHid + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    }
    if (trailing_barrier) barrier();
}

void Qwen4Engine::Impl::enc_gdn_project(uint32_t M, const Layer& L) {
    const GdnW& G = L.gdn;
    qmm(M, G.qkv, A(mixed), A(gmixed));
    lora_a(M, L.lqkv, A(mixed), 0);
    qmm(M, G.z, A(mixed), A(gz));
    lora_a(M, L.lz, A(mixed), 1);
    qmm(M, G.a, A(mixed), A(ga));
    qmm(M, G.b, A(mixed), A(gb));
    barrier();
    if (L.lqkv.on || L.lz.on) {
        lora_b(M, L.lqkv, 0, A(gmixed));
        lora_b(M, L.lz, 1, A(gz));
        barrier();
    }
}

void Qwen4Engine::Impl::enc_gdn_out(uint32_t M, const Layer& L) {
    qmm(M, L.gdn.out, A(ggated), A(branch));
    lora_a(M, L.lout, A(ggated), 0);
    barrier();
    if (L.lout.on) {
        lora_b(M, L.lout, 0, A(branch));
        barrier();
    }
}

void Qwen4Engine::Impl::enc_gdn_conv_one(const GdnParams& gp, const GdnW& G, const LayerState& s,
                                       uint32_t bank, uint32_t row) {
    disp("gdn_conv_l2norm_m1", pso_gconv_l2_m1,
         {A(s.conv[bank]), row_addr(gmixed, row, kConvDim), G.conv_w.gpu_address, A(s.conv[bank ^ 1u]),
          row_addr(gqn, row, kHk * kDk), row_addr(gkn, row, kHk * kDk), row_addr(gconv_out, row, kConvDim)},
         &gp, sizeof(gp), MTLSizeMake(16, 1, 1), MTLSizeMake(128, 1, 1));
}

void Qwen4Engine::Impl::enc_gdn_rec_one(const GdnParams& gp, const GdnW& G, const LayerState& s,
                                      uint32_t bank, uint32_t row) {
    disp("gdn_recurrent_rmsnorm_m1", pso_grec_rms_m1,
         {row_addr(gqn, row, kHk * kDk), row_addr(gkn, row, kHk * kDk), row_addr(gconv_out, row, kConvDim),
          row_addr(ga, row, kHv), row_addr(gb, row, kHv), row_addr(gz, row, kVdim), G.a_log.gpu_address,
          G.dt_bias.gpu_address, G.norm_w.gpu_address, A(s.rec[bank]), A(s.rec[bank ^ 1u]),
          row_addr(ggated, row, kVdim)}, &gp, sizeof(gp), MTLSizeMake(kHv, 1, 1), MTLSizeMake(256, 1, 1));
}

void Qwen4Engine::Impl::enc_gdn_rows(uint32_t M, uint32_t l, const BatchRows& rows, BatchTiming* timing) {
    const Layer& L = layers[l];
    const GdnW& G = L.gdn;
    enc_gdn_project(M, L);
    {
        StatefulEncode measured{timing};
        const GdnParams gp{1, G.conv_w.byte_rem, G.a_log.byte_rem, G.dt_bias.byte_rem, G.norm_w.byte_rem, 0, 0, 0};
        for (uint32_t r = 0; r < M; ++r) enc_gdn_conv_one(gp, G, rows[r]->layers[l], rows[r]->bank, r);
        barrier();
        for (uint32_t r = 0; r < M; ++r) enc_gdn_rec_one(gp, G, rows[r]->layers[l], rows[r]->bank, r);
        barrier();
        measured.dispatches = 2 * M;
    }
    enc_gdn_out(M, L);
}

void Qwen4Engine::Impl::enc_gdn(uint32_t M, const Layer& L, bool capture_rb) {
    const GdnW& G = L.gdn;
    const uint32_t in_s = cur_slot, out_s = 1u - cur_slot;
    GdnParams gp{M, G.conv_w.byte_rem, G.a_log.byte_rem, G.dt_bias.byte_rem, G.norm_w.byte_rem, 0, 0, 0};
    if (fused4 && M >= 2u && M <= kMaxM) {
        // Zero-copy capture: when capture_rb, the kernels write straight into the rollback buffers.
        const uint64_t out_mixed = capture_rb ? A(L.rb_mixed) : A(gmixed);
        const uint64_t out_qn = capture_rb ? A(L.rb_qn) : A(gqn);
        const uint64_t out_kn = capture_rb ? A(L.rb_kn) : A(gkn);
        const uint64_t out_conv = capture_rb ? A(L.rb_conv) : A(gconv_out);
        const uint64_t out_g = capture_rb ? A(L.rb_g) : A(gg);
        const uint64_t out_beta = capture_rb ? A(L.rb_beta) : A(gbeta);
        qmm(M, G.qkv, A(mixed), out_mixed);
        lora_a(M, L.lqkv, A(mixed), 0);
        qmm(M, G.z, A(mixed), A(gz));
        lora_a(M, L.lz, A(mixed), 1);
        qmm(M, G.a, A(mixed), A(ga));
        qmm(M, G.b, A(mixed), A(gb));
        barrier();
        if (L.lqkv.on || L.lz.on) {
            lora_b(M, L.lqkv, 0, out_mixed);
            lora_b(M, L.lz, 1, A(gz));
            barrier();
        }
        disp("gdn_conv_l2norm_m4", pso_gconv_l2_m4,
             {A(L.conv[in_s]), out_mixed, G.conv_w.gpu_address, A(L.conv[out_s]), out_qn, out_kn, out_conv}, &gp,
             sizeof(gp), MTLSizeMake(64, 1, 1), MTLSizeMake(32, 1, 1));
        if (M > 4u) {
            barrier();
            disp("gdn_recurrent_rmsnorm_m8", pso_grec_rms_m8,
                 {out_qn, out_kn, out_conv, A(ga), A(gb), A(gz), G.a_log.gpu_address, G.dt_bias.gpu_address,
                  G.norm_w.gpu_address, A(L.rec[in_s]), A(L.rec[out_s]), A(ggated), out_g, out_beta},
                 &gp, sizeof(gp), MTLSizeMake(kHv, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
        } else {
            disp("gdn_gates", pso_ggates,
                 {A(ga), A(gb), G.a_log.gpu_address, G.dt_bias.gpu_address, out_g, out_beta}, &gp, sizeof(gp),
                 MTLSizeMake((M * kHv + 127) / 128, 1, 1), MTLSizeMake(128, 1, 1));
            barrier();
            disp("gdn_recurrent", pso_grec,
                 {out_qn, out_kn, out_conv, out_g, out_beta, A(L.rec[in_s]), A(L.rec[out_s]), A(gy)}, &gp, sizeof(gp),
                 MTLSizeMake(kHv, kDk / 4, 1), MTLSizeMake(128, 1, 1));
            barrier();
            disp("gdn_rmsnorm", pso_gnorm, {A(gy), A(gz), G.norm_w.gpu_address, A(ggated)}, &gp, sizeof(gp),
                 MTLSizeMake((M * kHv + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
            barrier();
        }
        qmm(M, G.out, A(ggated), A(branch));
        lora_a(M, L.lout, A(ggated), 0);
        barrier();
        if (L.lout.on) {
            lora_b(M, L.lout, 0, A(branch));
            barrier();
        }
        return;
    }
    enc_gdn_project(M, L);
    if (active_prof) prof_flush(active_prof->t_gdn_qmm);
    if (M == 1u) {
        enc_gdn_conv_one(gp, G, L, in_s, 0);
        barrier();
        enc_gdn_rec_one(gp, G, L, in_s, 0);
        barrier();
        enc_gdn_out(1, L);
        return;
    }
    disp("gdn_conv", pso_gconv, {A(L.conv[in_s]), A(gmixed), G.conv_w.gpu_address, A(gconv_out), A(L.conv[out_s])}, &gp,
         sizeof(gp), MTLSizeMake(kConvDim / 128, 1, 1), MTLSizeMake(128, 1, 1));
    disp("gdn_gates", pso_ggates, {A(ga), A(gb), G.a_log.gpu_address, G.dt_bias.gpu_address, A(gg), A(gbeta)}, &gp,
         sizeof(gp), MTLSizeMake((M * kHv + 127) / 128, 1, 1), MTLSizeMake(128, 1, 1));
    barrier();
    disp("gdn_l2norm", pso_gl2, {A(gconv_out), A(gqn), A(gkn)}, &gp, sizeof(gp),
         MTLSizeMake((M * kHk + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
    barrier();
    if (active_prof) prof_flush(active_prof->t_gdn_other);
    if (M >= 16u && !pf_no_gdn_wy) {
        const uint32_t wyp[4] = {M, 0, 0, 0};
        disp("gdn_wy_prep", pso_gdn_wy_prep,
             {A(gkn), A(gconv_out), A(gg), A(gbeta), A(pf_gdn_w), A(pf_gdn_u), A(pf_gdn_logg)},
             wyp, sizeof(wyp), MTLSizeMake(kHv, (M + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
        barrier();
        disp("gdn_wy_scan", pso_gdn_wy_scan,
             {A(gqn), A(gkn), A(pf_gdn_w), A(pf_gdn_u), A(pf_gdn_logg), A(L.rec[in_s]), A(L.rec[out_s]), A(gy)},
             wyp, sizeof(wyp), MTLSizeMake(kHv, 4, 1), MTLSizeMake(128, 1, 1));
    } else if (M >= 16u) {
        disp("gdn_recurrent_prefill", pso_grec_pf,
             {A(gqn), A(gkn), A(gconv_out), A(gg), A(gbeta), A(L.rec[in_s]), A(L.rec[out_s]), A(gy)}, &gp, sizeof(gp),
             MTLSizeMake(kHv, kDk / 16u, 1), MTLSizeMake(128, 1, 1));
    } else {
        disp("gdn_recurrent", pso_grec,
             {A(gqn), A(gkn), A(gconv_out), A(gg), A(gbeta), A(L.rec[in_s]), A(L.rec[out_s]), A(gy)}, &gp, sizeof(gp),
             MTLSizeMake(kHv, kDk / 4, 1), MTLSizeMake(128, 1, 1));
    }
    barrier();
    if (active_prof) prof_flush(active_prof->t_gdn_rec);
    disp("gdn_rmsnorm", pso_gnorm, {A(gy), A(gz), G.norm_w.gpu_address, A(ggated)}, &gp, sizeof(gp),
         MTLSizeMake((M * kHv + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
    barrier();
    if (active_prof) prof_flush(active_prof->t_gdn_other);
    qmm(M, G.out, A(ggated), A(branch));
    lora_a(M, L.lout, A(ggated), 0);
    barrier();
    if (L.lout.on) {
        lora_b(M, L.lout, 0, A(branch));
        barrier();
    }
    if (active_prof) prof_flush(active_prof->t_gdn_qmm);
}

void Qwen4Engine::Impl::enc_attn_calib(uint32_t M, uint64_t src, uint32_t width, uint32_t dst_off) {
    const auto& positions = attn_calib->positions;
    // Save only rows in this chunk. The caller has already synchronized the producer;
    // the copy and the projection both read src, and the next barrier precedes reuse.
    for (auto it = std::lower_bound(positions.begin(), positions.end(), pos);
         it != positions.end() && *it < pos + M; ++it) {
        const auto row = static_cast<uint32_t>(it - positions.begin());
        const SliceCopyParams p{(*it - pos) * width, dst_off + row * width, width, 0};
        disp("attn_calib", pso_slice, {src, A(attn_calib_stage)}, &p, sizeof(p),
             MTLSizeMake((width + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    }
}

QsaParams Qwen4Engine::Impl::qsa_params(uint32_t M, const QsaW& Q, uint32_t offset, uint32_t capacity) const {
    QsaParams p{};
    p.M = M;
    p.offset = offset;
    p.cache_stride = capacity;
    p.num_blocks = (offset + M) / 4;
    p.first_new_block = offset / 4;
    // Rows with <= 512 complete blocks select every block (topk emits 0..cc-1) => identical to dense causal,
    // so sparse mode is exact even when a chunk crosses the 512-block boundary.
    p.sparse = (p.num_blocks > kTopk) ? 1u : 0u;
    p.score_stride = capacity / 4;
    p.q_norm_rem = Q.qn.byte_rem;
    p.k_norm_rem = Q.kn.byte_rem;
    p.iq_norm_rem = Q.iqn.byte_rem;
    p.ik_norm_rem = Q.ikn.byte_rem;
    std::memcpy(p.inv_freq, inv_freq, sizeof(inv_freq));
    return p;
}

void Qwen4Engine::Impl::enc_qsa_project(uint32_t M, const Layer& L) {
    const QsaW& Q = L.qsa;
    qmm(M, Q.q, A(mixed), A(q_proj_out));
    lora_a(M, L.lq, A(mixed), 0);
    qmm(M, Q.k, A(mixed), A(k_raw));
    lora_a(M, L.lk, A(mixed), 1);
    qmm(M, Q.v, A(mixed), A(v_raw));
    lora_a(M, L.lv, A(mixed), 2);
    qmm(M, Q.qk, A(mixed), A(idx_qk));
    barrier();
    if (L.lq.on || L.lk.on || L.lv.on) {
        lora_b(M, L.lq, 0, A(q_proj_out));
        lora_b(M, L.lk, 1, A(k_raw));
        lora_b(M, L.lv, 2, A(v_raw));
        barrier();
    }
    if (active_prof) prof_flush(active_prof->t_qsa_qmm);
}

void Qwen4Engine::Impl::enc_qsa_prepare(const QsaParams& p, const QsaW& Q, const LayerState& s, uint32_t row) {
    const auto q = row_addr(q_proj_out, row, kQsaHq * kQsaD * 2);
    const auto k = row_addr(k_raw, row, 2 * kQsaD);
    const auto v = row_addr(v_raw, row, 2 * kQsaD);
    const auto qb = row_addr(Qb, row, kQsaHq * kQsaD);
    const auto grid = MTLSizeMake(p.M * 18, 1, 1);
    const auto tg = MTLSizeMake(256, 1, 1);
    if (kv_q8) {
        disp("qsa_prep_q8", pso_qprep_q8,
             {q, k, v, Q.qn.gpu_address, Q.kn.gpu_address, qb, A(s.kc), A(s.vc), A(s.kc_s), A(s.vc_s)},
             &p, sizeof(p), grid, tg);
    } else {
        disp("qsa_prep", pso_qprep, {q, k, v, Q.qn.gpu_address, Q.kn.gpu_address, qb, A(s.kc), A(s.vc)},
             &p, sizeof(p), grid, tg);
    }
    disp("qsa_indexer_prep", pso_qiprep,
         {row_addr(idx_qk, row, 5 * kIdxD), Q.iqn.gpu_address, row_addr(idx_q, row, 4 * kIdxD), A(s.ikc), A(s.ipos)},
         &p, sizeof(p), MTLSizeMake(p.M * 5, 1, 1), MTLSizeMake(128, 1, 1));
}

void Qwen4Engine::Impl::enc_qsa(uint32_t M, const Layer& L, uint32_t offset, uint32_t calib_qgated) {
    const QsaW& Q = L.qsa;
    QsaParams p = qsa_params(M, Q, offset, max_seq);
    enc_qsa_project(M, L);
    enc_qsa_prepare(p, Q, L, 0);
    barrier();

    if (p.num_blocks > p.first_new_block) {
        disp("qsa_pool", pso_qpool, {A(L.ikc), A(L.ipos), Q.ikn.gpu_address, A(L.bkeys)}, &p, sizeof(p),
             MTLSizeMake(p.num_blocks - p.first_new_block, 1, 1), MTLSizeMake(128, 1, 1));
        // sdpa does not read bkeys when sparse == 0 -> no barrier needed (pool runs concurrently with sdpa);
        // sparse scores do read it.
        if (p.sparse) barrier();
    }
    if (p.sparse) {
        // Tiled kernel: block_keys read once per 8 query rows; idx_q tile staged in threadgroup memory.
        // Dual granularity: scores/topk are processed in sub-slices of <= scores_rows rows (scores always starts at
        // byte 0; idx_q / selected are offset by row_off rows). sdpa below then reads all M rows of `selected`.
        for (uint32_t row_off = 0; row_off < M; row_off += scores_rows) {
            const uint32_t sub_M = std::min(scores_rows, M - row_off);
            QsaParams sp = p;
            sp.M = sub_M;
            sp.offset = offset + row_off;
            sp.num_blocks = (offset + row_off + sub_M) / 4;  // blocks any row of this slice can see
            if (sub_M == 0 || sub_M > scores_rows || sp.score_stride != max_seq / 4 ||
                static_cast<size_t>(row_off + sub_M) > kPrefillChunk || sp.num_blocks > sp.score_stride) {
                fail("enc_qsa: scores sub-slice exceeds scores buffer");
                return;
            }
            disp("qsa_scores_tiled", pso_qscores_tiled,
                 {A(idx_q, static_cast<size_t>(row_off) * 4u * kIdxD * sizeof(float)), A(L.bkeys), A(scores)}, &sp,
                 sizeof(sp), MTLSizeMake((sp.num_blocks + 127) / 128, (sub_M + 7) / 8, 1), MTLSizeMake(128, 1, 1));
            barrier();
            disp("qsa_topk", pso_qtopk,
                 {A(scores), A(selected, static_cast<size_t>(row_off) * kTopk * sizeof(int32_t))}, &sp, sizeof(sp),
                 MTLSizeMake(sub_M, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();  // topk done reading scores before the next slice overwrites it (and before sdpa)
        }
    }
    if (active_prof) prof_flush(active_prof->t_qsa_prep);
    if (kv_q8) {
        // Q8/g64 read kernels: same kernel selection as the FP16 path below, dequantizing int8 * half scale on the fly.
        if (!pf_no_qsa && !pf_fp32 && M >= 16u && (pos + M) >= 64u && p.sparse == 0u) {
            disp("qsa_sdpa_prefill_q8", pso_qsdpa_prefill_q8,
                 {A(Qb), A(q_proj_out), A(L.kc), A(L.vc), A(qgated), A(L.kc_s), A(L.vc_s)}, &p, sizeof(p),
                 MTLSizeMake(16, (M + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
        } else if (!pf_no_qsa && !no_sparse_gqa8 && M > kMaxM && p.sparse == 1u) {
            if (!pf_fp32) {
                disp("qsa_sdpa_sparse_gqa8_q8_mma", pso_qsdpa_sparse8_q8_mma,
                     {A(Qb), A(q_proj_out), A(L.kc), A(L.vc), A(selected), A(qgated), A(L.kc_s), A(L.vc_s)}, &p, sizeof(p),
                     MTLSizeMake(M * 2u, 1, 1), MTLSizeMake(128, 1, 1));
            } else {
                disp("qsa_sdpa_sparse_gqa8_q8", pso_qsdpa_sparse8_q8,
                     {A(Qb), A(q_proj_out), A(L.kc), A(L.vc), A(selected), A(qgated), A(L.kc_s), A(L.vc_s)}, &p, sizeof(p),
                     MTLSizeMake(M * 2u, 1, 1), MTLSizeMake(256, 1, 1));
            }
        } else if (M <= 4u || (fused4 && M <= kMaxM)) {
            disp("qsa_sdpa_m4_q8", pso_qsdpa_m4_q8,
                 {A(Qb), A(q_proj_out), A(L.kc), A(L.vc), A(selected), A(qgated), A(L.kc_s), A(L.vc_s)}, &p, sizeof(p),
                 MTLSizeMake(M * 4u, 1, 1), MTLSizeMake(256, 1, 1));
        } else {
            disp("qsa_sdpa_q8", pso_qsdpa_q8,
                 {A(Qb), A(q_proj_out), A(L.kc), A(L.vc), A(selected), A(qgated), A(L.kc_s), A(L.vc_s)}, &p, sizeof(p),
                 MTLSizeMake(M * kQsaHq, 1, 1), MTLSizeMake(256, 1, 1));
        }
    } else if (!pf_no_qsa && !pf_fp32 && M >= 16u && (pos + M) >= 64u && p.sparse == 0u) {
        disp("qsa_sdpa_prefill", pso_qsdpa_prefill, {A(Qb), A(q_proj_out), A(L.kc), A(L.vc), A(qgated)}, &p,
             sizeof(p), MTLSizeMake(16, (M + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
    } else if (!pf_no_qsa && !no_sparse_gqa8 && M > kMaxM && p.sparse == 1u) {
        if (!pf_fp32) {
            disp("qsa_sdpa_sparse_gqa8_mma", pso_qsdpa_sparse8_mma,
                 {A(Qb), A(q_proj_out), A(L.kc), A(L.vc), A(selected), A(qgated)}, &p, sizeof(p),
                 MTLSizeMake(M * 2u, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            // shared-KV GQA-8 sparse prefill: K/V rows staged once per threadgroup for all 8 Q heads of a KV head
            disp("qsa_sdpa_sparse_gqa8", pso_qsdpa_sparse8, {A(Qb), A(q_proj_out), A(L.kc), A(L.vc), A(selected), A(qgated)},
                 &p, sizeof(p), MTLSizeMake(M * 2u, 1, 1), MTLSizeMake(256, 1, 1));
        }
    } else {
        if (M <= 4u || (fused4 && M <= kMaxM)) {  // per-token kernel (grid M * 4): identical math for any M
            disp("qsa_sdpa_m4", pso_qsdpa_m4, {A(Qb), A(q_proj_out), A(L.kc), A(L.vc), A(selected), A(qgated)}, &p,
                 sizeof(p), MTLSizeMake(M * 4u, 1, 1), MTLSizeMake(256, 1, 1));
        } else {
            disp("qsa_sdpa", pso_qsdpa, {A(Qb), A(q_proj_out), A(L.kc), A(L.vc), A(selected), A(qgated)}, &p,
                 sizeof(p), MTLSizeMake(M * kQsaHq, 1, 1), MTLSizeMake(256, 1, 1));
        }
    }
    barrier();
    if (active_prof) prof_flush(active_prof->t_qsa_sdpa);
    if (calib_qgated) enc_attn_calib(M, A(qgated), kQsaHq * kQsaD, calib_qgated);
    enc_qsa_out(M, L);
}

void Qwen4Engine::Impl::enc_qsa_out(uint32_t M, const Layer& L) {
    qmm(M, L.qsa.o, A(qgated), A(branch));
    lora_a(M, L.lo, A(qgated), 0);
    barrier();
    if (L.lo.on) {
        lora_b(M, L.lo, 0, A(branch));
        barrier();
    }
    if (active_prof) prof_flush(active_prof->t_qsa_qmm);
}

void Qwen4Engine::Impl::enc_qsa_rows(uint32_t M, uint32_t l, const BatchRows& rows, BatchTiming* timing) {
    const Layer& L = layers[l];
    const QsaW& Q = L.qsa;
    enc_qsa_project(M, L);
    {
        StatefulEncode measured{timing};
        std::array<QsaParams, kMaxBatch> params;
        bool pool = false, sparse = false;
        for (uint32_t r = 0; r < M; ++r) {
            params[r] = qsa_params(1, Q, rows[r]->pos, batch_max_seq);
            enc_qsa_prepare(params[r], Q, rows[r]->layers[l], r);
            sparse |= params[r].sparse != 0;
        }
        measured.dispatches += 2 * M;
        barrier();
        for (uint32_t r = 0; r < M; ++r) {
            const auto& p = params[r];
            if (p.num_blocks == p.first_new_block) continue;
            const auto& s = rows[r]->layers[l];
            disp("qsa_pool", pso_qpool, {A(s.ikc), A(s.ipos), Q.ikn.gpu_address, A(s.bkeys)}, &p, sizeof(p),
                 MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
            ++measured.dispatches;
            pool = true;
        }
        if (sparse) {
            if (pool) barrier();
            // Scratch is indexed by activation row, with disjoint slices even when lane positions differ.
            for (uint32_t r = 0; r < M; ++r) {
                const auto& p = params[r];
                if (!p.sparse) continue;
                disp("qsa_scores_tiled", pso_qscores_tiled,
                     {row_addr(idx_q, r, 4 * kIdxD), A(rows[r]->layers[l].bkeys), row_addr(scores, r, p.score_stride)},
                     &p, sizeof(p), MTLSizeMake((p.num_blocks + 127) / 128, 1, 1), MTLSizeMake(128, 1, 1));
                measured.dispatches += 2;  // scores and topk
            }
            barrier();
            for (uint32_t r = 0; r < M; ++r) {
                const auto& p = params[r];
                if (!p.sparse) continue;
                disp("qsa_topk", pso_qtopk, {row_addr(scores, r, p.score_stride), row_addr(selected, r, kTopk)},
                     &p, sizeof(p), MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            }
            barrier();
        }
        for (uint32_t r = 0; r < M; ++r) {
            const auto& p = params[r];
            const auto& s = rows[r]->layers[l];
            const auto qb = row_addr(Qb, r, kQsaHq * kQsaD);
            const auto q = row_addr(q_proj_out, r, kQsaHq * kQsaD * 2);
            const auto sel = row_addr(selected, r, kTopk);
            const auto out = row_addr(qgated, r, kQsaHq * kQsaD);
            const auto grid = MTLSizeMake(4, 1, 1), tg = MTLSizeMake(256, 1, 1);
            if (kv_q8) {
                disp("qsa_sdpa_m4_q8", pso_qsdpa_m4_q8, {qb, q, A(s.kc), A(s.vc), sel, out, A(s.kc_s), A(s.vc_s)},
                     &p, sizeof(p), grid, tg);
            } else {
                disp("qsa_sdpa_m4", pso_qsdpa_m4, {qb, q, A(s.kc), A(s.vc), sel, out}, &p, sizeof(p), grid, tg);
            }
        }
        measured.dispatches += M;
        barrier();
    }
    enc_qsa_out(M, L);
}

void Qwen4Engine::Impl::enc_moe(uint32_t M, const Layer& L) {
    if (!ok) return;
    MoeHost hp = L.moe;
    hp.M = M;
    const bool fused_moe = fused4 && M >= 2u && M <= kMaxM;
    hp.u_max = (M >= 5u && !fused_moe) ? std::min(1024u, 256u + (M * 8u) / 32u) : 8u * M;  // grouped path: max tile count
    hp.p0 = modes_step ? L.modes_p0 : 0u;
    hp.p1 = modes_step ? L.modes_p1 : 0u;
    const uint64_t up = batch.alloc_uniform(&hp, sizeof(hp));
    if (!up) {
        fail("moe uniform alloc");
        return;
    }
    const uint32_t umax = hp.u_max;
    if (M >= 5u && pf_no_moe && !fused_moe) {
        for (uint32_t r = 0; r < M; r += 4u) {
            const uint32_t m = std::min(4u, M - r);
            MoeHost sub = L.moe;
            sub.M = m;
            sub.u_max = 8u * m;
            sub.p0 = 0;
            sub.p1 = 0;
            const uint64_t sub_up = batch.alloc_uniform(&sub, sizeof(sub));
            if (!sub_up) {
                fail("moe sub uniform alloc");
                return;
            }
            const uint64_t x_off = A(mixed, static_cast<size_t>(r) * kHid * 4u);
            const uint64_t b_off = A(branch, static_cast<size_t>(r) * kHid * 4u);
            disp("moe_router", pso_mrouter, {x_off, A(m_logits), sub_up}, nullptr, 0, MTLSizeMake(32, 1, 1),
                 MTLSizeMake(128, 1, 1));
            disp("moe_shared_gate_up", pso_mshgu, {x_off, A(m_sact), A(m_sscale), sub_up}, nullptr, 0,
                 MTLSizeMake(65, 1, 1), MTLSizeMake(128, 1, 1));
            barrier();
            disp("moe_select", pso_mselect,
                 {A(m_logits), A(m_tkidx), A(m_tkw), A(m_uniq), A(m_unionw), A(m_nuniq), sub_up}, nullptr, 0,
                 MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
            disp("moe_gate_up", pso_mgateup, {A(m_uniq), A(m_nuniq), x_off, A(m_act), sub_up}, nullptr, 0,
                 MTLSizeMake(64, sub.u_max, 1), MTLSizeMake(128, 1, 1));
            barrier();
            disp("moe_down", pso_mdown, {A(m_uniq), A(m_nuniq), A(m_unionw), A(m_act), A(m_routed), sub_up}, nullptr, 0,
                 MTLSizeMake(256, sub.u_max, 1), MTLSizeMake(128, 1, 1));
            barrier();
            disp("moe_final", pso_mfin, {A(m_sact), A(m_sscale), A(m_routed), A(m_nuniq), b_off, sub_up}, nullptr, 0,
                 MTLSizeMake(256, 1, 1), MTLSizeMake(128, 1, 1));
            barrier();
        }
        return;
    }
    auto cap_layer_moe = [&](uint64_t nu_addr, uint64_t u_addr, uint64_t uw_addr) {
        if (!prof_cap || prof_cap_layer >= kLayers) return;
        const uint32_t l = prof_cap_layer++;
        if (prof_cap->nuniq.ok() && prof_cap->uniq.ok() && prof_cap->unionw.ok()) {
            const SliceCopyParams pn{0, l, 1u, 0};
            const SliceCopyParams pu{0, l * 64u, 64u, 0};
            const SliceCopyParams puw{0, l * 64u * 8u, 64u * 8u, 0};
            disp("prof_cap_nuniq", pso_slice_u32, {nu_addr, A(prof_cap->nuniq)}, &pn, sizeof(pn), MTLSizeMake(1, 1, 1),
                 MTLSizeMake(256, 1, 1));
            disp("prof_cap_uniq", pso_slice_u32, {u_addr, A(prof_cap->uniq)}, &pu, sizeof(pu), MTLSizeMake(1, 1, 1),
                 MTLSizeMake(256, 1, 1));
            disp("prof_cap_unionw", pso_slice_u32, {uw_addr, A(prof_cap->unionw)}, &puw, sizeof(puw),
                 MTLSizeMake((64u * 8u + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
        }
        if (prof_cap->tkidx.ok()) {
            const SliceCopyParams ptk{0, l * 8u, 8u, 0};
            disp("prof_cap_tkidx", pso_slice_u32, {A(m_tkidx), A(prof_cap->tkidx)}, &ptk, sizeof(ptk),
                 MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
        }
    };
    if (M >= 5u && !fused_moe) {
        if (prof_cap && M <= 8u) {
            MoeHost cp = L.moe;
            cp.M = M;
            cp.u_max = 8u * M;
            cp.p0 = 0;
            cp.p1 = 0;
            const uint64_t cup = batch.alloc_uniform(&cp, sizeof(cp));
            if (!cup) {
                fail("moe cap uniform alloc");
                return;
            }
            disp("prof_mrouter", pso_mrouter, {A(mixed), A(m_logits), cup}, nullptr, 0, MTLSizeMake(32, 1, 1),
                 MTLSizeMake(128, 1, 1));
            barrier();
            disp("prof_mselect", pso_mselect,
                 {A(m_logits), A(m_tkidx), A(m_tkw), A(m_uniq), A(m_unionw), A(m_nuniq), cup}, nullptr, 0,
                 MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            barrier();
            cap_layer_moe(A(m_nuniq), A(m_uniq), A(m_unionw));
            barrier();
        }
        enc_moe_prefill(M, L, up, umax);
        return;
    }
    if (fused_moe) {
        const bool w8 = M > 6u;
        const bool w6 = (M > 4u && M <= 6u);
        const bool w4p = M > 4u;
        // router (reads mixed -> m_logits) and shared gate/up (reads mixed -> m_sact/m_sscale) are independent.
        disp("moe_router_m4", w8 ? pso_mrouter_m8 : w6 ? pso_mrouter_m6 : pso_mrouter_m4, {A(mixed), A(m_logits), up},
             nullptr, 0, MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1));
        disp("moe_shared_gate_up_m4", w8 ? pso_mshgu_m8 : w6 ? pso_mshgu_m6 : pso_mshgu_m4,
             {A(mixed), A(m_sact), A(m_sscale), up}, nullptr, 0, MTLSizeMake(129, 1, 1),
             MTLSizeMake(128, 1, 1));  // 1 row / SG: 512 rows + 1 gate row = 513 SGs
        barrier();
        disp("moe_select", pso_mselect,
             {A(m_logits), A(m_tkidx), A(m_tkw), A(m_uniq), A(m_unionw), A(m_nuniq), up}, nullptr, 0,
             MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        barrier();
        if (prof_cap) {
            cap_layer_moe(A(m_nuniq), A(m_uniq), A(m_unionw));
            barrier();
        }
        if (w4p) {
            if (w6 && moe_use_m6) {
                disp("moe_gate_up_swiglu_q3_m6", pso_mgateup_m6,
                     {A(m_uniq), A(m_nuniq), A(mixed), A(m_act), up, A(m_unionw)}, nullptr, 0, MTLSizeMake(64, umax, 1),
                     MTLSizeMake(128, 1, 1));
                barrier();
                disp("moe_down_fused_m6", pso_mdown_m6,
                     {A(m_uniq), A(m_nuniq), A(m_unionw), A(m_act), A(m_sact), A(m_sscale), A(branch), up}, nullptr, 0,
                     MTLSizeMake(256, 1, 1), MTLSizeMake(64, 1, 1));
            } else {
                disp_indirect("moe_gate_up_swiglu_q3_m8", pso_mgateup_m8,
                              {A(m_uniq), A(m_nuniq), A(mixed), A(m_act), up, A(m_unionw)}, A(m_nuniq, 4),
                              MTLSizeMake(128, 1, 1));
                barrier();
                if (moe_down_split == 0u) {
                    disp("moe_down_fused_m8", pso_mdown_m8,
                         {A(m_uniq), A(m_nuniq), A(m_unionw), A(m_act), A(m_sact), A(m_sscale), A(branch), up}, nullptr, 0,
                         MTLSizeMake(256, 1, 1), MTLSizeMake(64, 1, 1));
                } else if (moe_down_split == 1u) {
                    disp("moe_down_split_m8", pso_mdown_split_m8,
                         {A(m_uniq), A(m_nuniq), A(m_unionw), A(m_act), A(m_sact), A(m_sscale), A(branch), up}, nullptr, 0,
                         MTLSizeMake(256, 1, 1), MTLSizeMake(64, 1, 1));
                } else {
                    const uint32_t n_slices = moe_down_split + 1u;
                    disp("moe_down_split_m8", pso_mdown_split_m8,
                         {A(m_uniq), A(m_nuniq), A(m_unionw), A(m_act), A(m_sact), A(m_sscale), A(m_routed), up}, nullptr, 0,
                         MTLSizeMake(256, n_slices, 1), MTLSizeMake(64, 1, 1));
                    barrier();
                    const struct { uint32_t M, splits, p0, p1; } rp{M, n_slices, 0u, 0u};
                    disp("moe_down_reduce_m8", pso_mdown_red_m8, {A(m_routed), A(branch)}, &rp, sizeof(rp),
                         MTLSizeMake(16, M, 1), MTLSizeMake(128, 1, 1));
                }
            }
        } else {
            disp("moe_gate_up_swiglu_q3_m4", pso_mgateup_m4,
                 {A(m_uniq), A(m_nuniq), A(mixed), A(m_act), up, A(m_unionw)}, nullptr, 0, MTLSizeMake(64, umax, 1),
                 MTLSizeMake(128, 1, 1));
            barrier();
            disp("moe_down_fused_m4", pso_mdown_m4,
                 {A(m_uniq), A(m_nuniq), A(m_unionw), A(m_act), A(m_sact), A(m_sscale), A(branch), up}, nullptr, 0,
                 MTLSizeMake(256, 1, 1), MTLSizeMake(64, 1, 1));
        }
        barrier();
        return;
    }
    disp("moe_router", pso_mrouter, {A(mixed), A(m_logits), up}, nullptr, 0, MTLSizeMake(32, 1, 1),
         MTLSizeMake(128, 1, 1));
    disp("moe_shared_gate_up", pso_mshgu, {A(mixed), A(m_sact), A(m_sscale), up}, nullptr, 0, MTLSizeMake(65, 1, 1),
         MTLSizeMake(128, 1, 1));
    barrier();
    disp("moe_select", pso_mselect,
         {A(m_logits), A(m_tkidx), A(m_tkw), A(m_uniq), A(m_unionw), A(m_nuniq), up}, nullptr, 0,
         MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    barrier();
    if (prof_cap) {
        cap_layer_moe(A(m_nuniq), A(m_uniq), A(m_unionw));
        barrier();
    }
    if (M == 1u) {
        disp("moe_gate_up_swiglu_q3_m1", pso_mgateup_m1, {A(m_uniq), A(m_nuniq), A(mixed), A(m_act), up}, nullptr, 0,
             MTLSizeMake(64, 8, 1), MTLSizeMake(128, 1, 1));
        barrier();
        disp("moe_down_fused_m1", pso_moe_down_m1,
             {A(m_uniq), A(m_nuniq), A(m_unionw), A(m_act), A(m_sact), A(m_sscale), A(branch), up}, nullptr, 0,
             MTLSizeMake(256, 1, 1), MTLSizeMake(128, 1, 1));
        barrier();
    } else {
        disp("moe_gate_up", pso_mgateup, {A(m_uniq), A(m_nuniq), A(mixed), A(m_act), up}, nullptr, 0,
             MTLSizeMake(64, umax, 1), MTLSizeMake(128, 1, 1));
        barrier();
        disp("moe_down", pso_mdown, {A(m_uniq), A(m_nuniq), A(m_unionw), A(m_act), A(m_routed), up}, nullptr, 0,
             MTLSizeMake(256, umax, 1), MTLSizeMake(128, 1, 1));
        barrier();
        disp("moe_final", pso_mfin, {A(m_sact), A(m_sscale), A(m_routed), A(m_nuniq), A(branch), up}, nullptr, 0,
             MTLSizeMake(256, 1, 1), MTLSizeMake(128, 1, 1));
        barrier();
    }
}

// Grouped-MoE prefill (M >= 5): route -> per-expert token groups -> 16-row tiled expert GEMMs -> reduce.
void Qwen4Engine::Impl::enc_moe_prefill(uint32_t M, const Layer& L, uint64_t up, uint32_t max_tiles) {
    auto mk = [](const HQT& t, uint32_t bits, uint32_t gs_shift, uint32_t K, uint32_t N, uint32_t ws, uint32_t ss) {
        Proj p;
        p.bits = bits;
        p.gs_shift = gs_shift;
        p.K = K;
        p.N = N;
        p.w_stride = ws;
        p.s_stride = ss;
        p.w.gpu_address = t.w;
        p.w.byte_rem = t.w_rem;
        if (bits != 0u) {
            p.s.gpu_address = t.s;
            p.s.byte_rem = t.s_rem;
            p.b.gpu_address = t.b;
            p.b.byte_rem = t.b_rem;
        } else {
            p.s = p.w;
            p.b = p.w;
        }
        return p;
    };
    const HQT* t = L.moe.t;
    const Proj sh_gate = mk(t[4], 8, 7, kHid, 512, 512, 16);         // q8, group 128
    const Proj sh_up = mk(t[5], 8, 7, kHid, 512, 512, 16);
    const Proj sh_down = mk(t[6], 8, 7, 512, kHid, 128, 4);
    const MTLSize one = MTLSizeMake(1, 1, 1), t256 = MTLSizeMake(256, 1, 1), t128 = MTLSizeMake(128, 1, 1);
    MoeHost hp = L.moe;
    hp.M = M;
    hp.u_max = max_tiles;
    hp.p0 = 0;
    hp.p1 = 0;
    auto realloc_up = [&]() {
        if (!active_prof) return;
        up = batch.alloc_uniform(&hp, sizeof(hp));
        if (!up) fail("moe prefill realloc_up");
    };

    const bool use_bf16 = (!pf_fp32 && (pos + M) >= 64u);

    disp("moe_prefill_zero", pso_m_zero, {A(pf_counts), A(pf_total_tiles)}, nullptr, 0, one, t256);
    if (M >= 16u && !pf_no_qmm && (pos + M) >= 64u) {
        QmmParams rq{};
        rq.M = M;
        rq.K = kHid;
        rq.N = 256u;
        rq.bits = 0u;
        rq.gs_shift = 0u;
        rq.w_rem = t[0].w_rem;
        rq.s_rem = t[0].w_rem;
        rq.b_rem = t[0].w_rem;
        rq.w_stride_u32 = kHid;
        rq.s_stride_u16 = 0u;
        disp("qmm_gemm_prefill(router_q0)", pso_gemm_prefill_q0,
             {A(mixed), t[0].w, t[0].w, t[0].w, A(m_logits)}, &rq, sizeof(rq),
             MTLSizeMake((M + 31u) / 32u, 4, 1), t128);
    } else {
        disp("moe_prefill_router_bf16", pso_m_router_bf16, {A(mixed), A(m_logits), up}, nullptr, 0,
             MTLSizeMake(64, (M + 3u) / 4u, 1), t128);
    }
    if (use_bf16) {
        disp("moe_prefill_sh_gate_up_swiglu_bf16_q8", pso_m_sh_gu_bf16_q8, {A(mixed), A(m_sact), up}, nullptr, 0,
             MTLSizeMake((M + 63u) / 64u, 8, 1), t256);
    } else {
        disp("moe_prefill_sh_gate_up_swiglu_q8", pso_m_sh_gu_q8, {A(mixed), A(m_sact), up}, nullptr, 0,
             MTLSizeMake((M + 31u) / 32u, 16, 1), t128);
    }
    disp("moe_prefill_sh_egate", pso_m_sh_egate, {A(mixed), A(m_sscale), up}, nullptr, 0,
         MTLSizeMake(M, 1, 1), t256);
    barrier();
    disp("moe_prefill_route_count", pso_m_route, {A(m_logits), A(pf_tok_e), A(pf_tok_w), A(pf_counts), up}, nullptr,
         0, MTLSizeMake((M + 3u) / 4u, 1, 1), t128);
    qmm(M, sh_down, A(m_sact), A(pf_sh_d));
    barrier();
    if (prof_cap && M > 8u && prof_cap_layer < kLayers && prof_cap->pf_counts.ok()) {
        const uint32_t l = prof_cap_layer++;
        const SliceCopyParams pc{0, l * 256u, 256u, 0};
        disp("prof_cap_pf_counts", pso_slice_u32, {A(pf_counts), A(prof_cap->pf_counts)}, &pc, sizeof(pc),
             MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        barrier();
    }
    disp("moe_prefill_prefix_tiles", use_bf16 ? pso_m_prefix64 : pso_m_prefix,
         {A(pf_counts), A(pf_offsets), A(pf_cursor), A(pf_tile_e), A(pf_tile_m0), A(pf_tile_mlen), A(pf_total_tiles),
          up},
         nullptr, 0, one, t256);
    barrier();
    if (active_prof && prof_flush(active_prof->t_moe_route_sh)) {
        const uint32_t tt = static_cast<const uint32_t*>(pf_total_tiles.data())[0];
        active_prof->sum_tiles += tt;
        active_prof->min_tiles = std::min(active_prof->min_tiles, tt);
        active_prof->max_tiles = std::max(active_prof->max_tiles, tt);
        ++active_prof->layers_counted;
        realloc_up();
    }
    disp("moe_prefill_scatter", pso_m_scatter, {A(pf_tok_e), A(pf_offsets), A(pf_cursor), A(pf_sorted_tok),
                                                A(pf_tok_slot), up},
         nullptr, 0, MTLSizeMake((M * 8u + 255u) / 256u, 1, 1), t256);
    barrier();
    if (active_prof) { prof_flush(active_prof->t_moe_route_sh); realloc_up(); }
    disp_indirect("moe_prefill_gate_up_swiglu_q3", use_bf16 ? pso_m_gu_bf16_q3 : pso_m_gu_q3,
                  {A(mixed), A(pf_tile_e), A(pf_tile_m0), A(pf_tile_mlen), A(pf_total_tiles), A(pf_offsets),
                   A(pf_sorted_tok), A(pf_act_sorted), up},
                  A(pf_total_tiles, 4), use_bf16 ? t256 : t128);
    barrier();
    if (active_prof) { prof_flush(active_prof->t_moe_gu); realloc_up(); }
    disp_indirect("moe_prefill_down_q3", use_bf16 ? pso_m_dn_bf16_q3 : pso_m_dn_q3,
                  {A(pf_act_sorted), A(pf_tile_e), A(pf_tile_m0), A(pf_tile_mlen), A(pf_total_tiles), A(pf_offsets),
                   A(pf_down_sorted), up},
                  A(pf_total_tiles, 16), use_bf16 ? t256 : t128);
    barrier();
    if (active_prof) { prof_flush(active_prof->t_moe_dn); realloc_up(); }
    disp("moe_prefill_reduce_shared", pso_m_red,
         {A(pf_tok_w), A(pf_tok_slot), A(pf_down_sorted), A(pf_sh_d), A(m_sscale), A(branch), up}, nullptr, 0,
         MTLSizeMake(M * 2u, 1, 1), t256);
    barrier();
    if (active_prof) prof_flush(active_prof->t_moe_red);
}

PleParams Qwen4Engine::Impl::enc_ple_project(uint32_t M, uint64_t hidden, uint64_t src_ple, uint64_t normed_out) {
    qmm(M, pw.key, src_ple, A(ple_keys));
    qmm(M, pw.val, src_ple, A(ple_vals));
    barrier();
    PleParams pp{M, pw.nk.byte_rem, pw.nq.byte_rem, pw.nc.byte_rem, pw.cw.byte_rem, 0, 0, 0};
    disp("ple_norm_gate", pso_pnorm,
         {A(ple_keys), A(ple_vals), hidden, pw.nk.gpu_address, pw.nq.gpu_address, pw.nc.gpu_address, A(ple_gated),
          normed_out},
         &pp, sizeof(pp), MTLSizeMake(4, M, 1), MTLSizeMake(256, 1, 1));
    barrier();
    return pp;
}

void Qwen4Engine::Impl::enc_ple_conv(const PleParams& pp, uint64_t hidden, uint64_t post, uint64_t normed_in,
                                    const GpuBuffer* state, uint32_t bank, uint32_t row) {
    const size_t off = size_t{row} * kHyper * sizeof(float);
    disp("ple_conv", pso_pconv,
         {A(state[bank]), normed_in + off, A(ple_gated, off), hidden + off, pw.cw.gpu_address, A(ple_out, off),
          post + off, A(state[bank ^ 1u])}, &pp, sizeof(pp), MTLSizeMake(kHyper / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void Qwen4Engine::Impl::enc_ple(uint32_t M, uint64_t hidden, uint64_t post, uint64_t ple_addr) {
    const auto pp = enc_ple_project(M, hidden, ple_addr ? ple_addr : A(ple_emb), A(ple_normed));
    enc_ple_conv(pp, hidden, post, A(ple_normed), ple_conv, ple_slot, 0);
    barrier();
}

void Qwen4Engine::Impl::enc_ple_rows(uint32_t M, uint64_t hidden, uint64_t post, const BatchRows& rows,
                                    BatchTiming* timing) {
    // The single-stream ple_normed scratch can still hold inputs for deferred speculative rollback.
    const uint64_t normed = A(batch_ple_normed);
    auto pp = enc_ple_project(M, hidden, A(ple_emb), normed);
    StatefulEncode measured{timing};
    pp.M = 1;
    for (uint32_t r = 0; r < M; ++r) enc_ple_conv(pp, hidden, post, normed, rows[r]->ple_conv, rows[r]->bank, r);
    barrier();
    measured.dispatches = M;
}

void Qwen4Engine::Impl::enc_rb_batch(Metal4Batch& b, uint32_t a, uint32_t in_s, uint32_t ple_in) {
    const uint32_t out_s = 1u - in_s;
    RollbackParams rp{a, 0, 0, 0};
    for (uint32_t l = 0; l < kLayers; ++l) {
        const Layer& L = layers[l];
        if (L.is_qsa) continue;
        disp_on(b, "gdn_conv_replay", pso_gconv_replay, {A(L.conv[in_s]), A(L.rb_mixed), A(L.conv[out_s])}, &rp,
                sizeof(rp), MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1));
        GdnParams gp{a, L.gdn.conv_w.byte_rem, L.gdn.a_log.byte_rem, L.gdn.dt_bias.byte_rem,
                     L.gdn.norm_w.byte_rem, 1u, 0, 0};  // p0=1: state-only replay (skip q_norm reads + gy writes)
        disp_on(b, "gdn_recurrent(rollback)", pso_grec,
                {A(L.rb_qn), A(L.rb_kn), A(L.rb_conv), A(L.rb_g), A(L.rb_beta), A(L.rec[in_s]), A(L.rec[out_s]),
                 A(gy)},
                &gp, sizeof(gp), MTLSizeMake(kHv, kDk / 4, 1), MTLSizeMake(128, 1, 1));
    }
    disp_on(b, "ple_conv_advance", pso_pconv_adv, {A(ple_conv[ple_in]), A(ple_normed), A(ple_conv[1u - ple_in])},
            &rp, sizeof(rp), MTLSizeMake(32, 1, 1), MTLSizeMake(256, 1, 1));
}

bool Qwen4Engine::Impl::flush_pending_rb(std::string* err) {
    if (pending_rb_a == 0u) return true;
    const uint32_t a = pending_rb_a;
    pending_rb_a = 0;
    std::string e;
    ok = true;
    enc_err.clear();
    if (!rb_batch.begin(&e)) {
        if (err) *err = "rb_batch.begin: " + e;
        return false;
    }
    enc_rb_batch(rb_batch, a, pending_rb_in_s, pending_rb_ple_in);
    const bool enc_ok = ok;
    const std::string msg = enc_err;
    std::string ge;
    const bool gpu_ok = rb_batch.end_and_wait(nullptr, &ge);
    if (!enc_ok) {
        if (err) *err = "rollback encode: " + msg;
        return false;
    }
    if (!gpu_ok) {
        if (err) *err = "rollback GPU: " + ge;
        return false;
    }
    return true;
}

void Qwen4Engine::Impl::enc_top32(uint32_t M, uint64_t input) {
    const TopKParams tp{kVocab, top32_parts(kVocab), 0, 0};
    const MTLSize tg = MTLSizeMake(kTop32Threads, 1, 1);
    disp("topk32_batch_stage1", pso_top1, {input, A(top32_partial)}, &tp, sizeof(tp),
         MTLSizeMake(tp.parts, M, 1), tg);
    barrier();
    disp("topk32_batch_stage2", pso_top2, {A(top32_partial), A(top32_out), input}, &tp, sizeof(tp),
         MTLSizeMake(M, 1, 1), tg);
}

void Qwen4Engine::Impl::enc_embed(uint32_t M, uint64_t out, bool dump) {
    EmbedBatchParams ep{};
    ep.M = M;
    ep.K = kHid;
    ep.bits = emb_bits;
    ep.gs_shift = emb_gs_shift;
    ep.w_rem = emb_w.byte_rem;
    ep.s_rem = emb_s.byte_rem;
    ep.b_rem = emb_b.byte_rem;
    ep.w_stride_u32 = emb_w_stride;
    ep.s_stride_u16 = emb_s_stride;
    ep.tile_hc = 1;
    const MTLSize g = MTLSizeMake((kHid / 4 + 255) / 256, M, 1), t = MTLSizeMake(256, 1, 1);
    disp("embed", pso_embed, {emb_w.gpu_address, emb_s.gpu_address, emb_b.gpu_address, A(tok_buf), out}, &ep,
         sizeof(ep), g, t);
    if (dump) disp("embed(dump)", pso_embed,
                   {emb_w.gpu_address, emb_s.gpu_address, emb_b.gpu_address, A(tok_buf), A(dump_embed)}, &ep,
                   sizeof(ep), g, t);
    barrier();
}

void Qwen4Engine::Impl::enc_argmax_rows(uint32_t M, uint64_t input) {
    barrier();
    ArgmaxBatchParams ab{M, kVocab, 256, 0};
    disp("argmax_batch1", pso_amb1, {input, A(part_val), A(part_idx)}, &ab, sizeof(ab),
         MTLSizeMake(256, M, 1), MTLSizeMake(256, 1, 1));
    barrier();
    disp("argmax_batch2", pso_amb2, {A(part_val), A(part_idx), A(verify_out_ids)}, &ab, sizeof(ab),
         MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
}

// ----------------------------------------------------------------------------------------------
// One step / chunk (M tokens) in a single command buffer.
// ----------------------------------------------------------------------------------------------
bool Qwen4Engine::Impl::run_chunk_ex(const int32_t* toks, uint32_t M, bool want_tok, int32_t* out_tok,
                                     LayerDump* dump, std::string* err, bool spec_capture, bool want_all,
                                     bool commit, uint64_t preloaded_ple_addr, const int64_t* preloaded_ple_hist,
                                     double preloaded_ple_ms, VerifyOutput output, bool allow_modes) {
    struct FlagReset {
        bool& b;
        ~FlagReset() { b = false; }
    } modes_reset{modes_step};
    auto bad = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (M == 0 || M > kPrefillChunk) return bad("run_chunk: M must be in 1..2048");
    if (M > kMaxM && (want_all || (spec_capture && !commit))) return bad("run_chunk: verify/uncommitted steps need M <= 8");
    if (pos + M > max_seq) return bad("run_chunk: sequence exceeds max_seq_len");
    if (dump && (M != 1 || !want_tok)) return bad("run_chunk: dump requires a single-token step");
    if (want_all && !spec_capture) return bad("run_chunk: want_all requires spec_capture");
    for (uint32_t m = 0; m < M; ++m) {
        if (toks[m] < 0 || static_cast<uint32_t>(toks[m]) >= kVocab)
            return bad("run_chunk: token_id out of vocab bounds");
    }

    std::memcpy(tok_buf.data(), toks, static_cast<size_t>(M) * 4);
    int64_t new_hist[2] = {0, 0};
    double ple_ms = preloaded_ple_ms;
    bool pf_pending = false;
    bool pf_ok = true;
    if (preloaded_ple_addr && preloaded_ple_hist) {
        new_hist[0] = preloaded_ple_hist[0];
        new_hist[1] = preloaded_ple_hist[1];
    } else {
        if (!ple.start_prefetch(ple_hist, toks, M, static_cast<float*>(ple_emb.data())))
            return bad("PLE start_prefetch: " + ple.last_error());
        pf_pending = true;
    }
    auto finish_prefetch = [&]() {
        if (!pf_pending) return pf_ok;
        pf_ok = ple.wait_prefetch(new_hist, &ple_ms);
        pf_pending = false;
        return pf_ok;
    };

    PrefillProfile prof_local{};
    active_prof = (pf_profile && M >= 16u) ? &prof_local : nullptr;

    ok = true;
    enc_err.clear();
    fused4 = spec_capture && M >= 2 && M <= kMaxM;
    modes_step = allow_modes && modes_loaded && (calib_cb == nullptr) && (dump == nullptr);
    const bool capture_rb = spec_capture && !commit;
    std::string e;
    if (!batch.begin(&e)) {
        active_prof = nullptr;
        finish_prefetch();
        return bad("batch.begin: " + e);
    }

    const GpuBuffer* cur = &hyper_a;
    const GpuBuffer* next = &hyper_b;

    // ---- embedding (tiled over the 4 HC streams) ----
    enc_embed(M, A(*cur), dump != nullptr);
    if (active_prof) prof_flush(active_prof->t_embed);

    const bool capture_gdn = gdn_calib_cb && M > 1;
    uint32_t gdn_stage_off = 0;
    for (uint32_t l = 0; l < kLayers && ok; ++l) {
        const Layer& L = layers[l];
        if (l == 1) {
            // Apply layer 0's deferred MoE write first (does not read ple_emb), then wait/overlap PLE before L1.
            enc_apply_write(M, A(*cur), A(*next));
            std::swap(cur, next);
            if (active_prof) {
                finish_prefetch();
            } else if (pf_pending && M >= 64u && ok) {
                std::string ge;
                if (!batch.commit_async(&ge)) {
                    ok = false;
                    enc_err = "l0 commit_async: " + ge;
                    finish_prefetch();
                    break;
                }
                finish_prefetch();
                if (!batch.wait_committed(nullptr, &ge)) {
                    ok = false;
                    enc_err = "l0 wait_committed: " + ge;
                    break;
                }
                if (!pf_ok) {
                    ok = false;
                    enc_err = "PLE prefetch failed: " + ple.last_error();
                    break;
                }
                if (!batch.begin(&ge)) {
                    ok = false;
                    enc_err = "l1 batch.begin: " + ge;
                    break;
                }
            }
            enc_ple(M, A(*cur), A(*next), preloaded_ple_addr);
            std::swap(cur, next);
            if (active_prof) prof_flush(active_prof->t_ple_gpu);
        }
        const bool write = (l >= 2);
        enc_hc(M, L.attn_hc, A(*cur), A(*next), write, true, A(mixed));
        if (write) std::swap(cur, next);
        if (spec_capture && dflash.loaded() && dflash_cap_slot[l] >= 0) {
            dflash.encode_capture(batch, M, static_cast<uint32_t>(dflash_cap_slot[l]), A(mixed), A(dflash_stage));
        }
        if (attn_calib && attn_calib->mixed[l]) enc_attn_calib(M, A(mixed), kHid, attn_calib->mixed[l]);
        if (L.is_qsa) enc_qsa(M, L, pos, attn_calib ? attn_calib->qgated[l] : 0);
        else {
            enc_gdn(M, L, capture_rb);
            if (capture_gdn) {
                // Copy before MLP HC overwrites mixed and the next GDN overwrites gy.
                barrier();
                const SliceCopyParams xp{0, gdn_stage_off, M * kHid, 0};
                const SliceCopyParams yp{0, gdn_stage_off + xp.count, M * kVdim, 0};
                const uint64_t dst = A(gdn_calib_stage);
                disp("gdn_calib_x", pso_slice, {A(mixed), dst}, &xp, sizeof(xp),
                     MTLSizeMake((xp.count + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
                disp("gdn_calib_y", pso_slice, {A(gy), dst}, &yp, sizeof(yp),
                     MTLSizeMake((yp.count + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
                barrier();
                gdn_stage_off += xp.count + yp.count;
            }
        }
        enc_hc(M, L.mlp_hc, A(*cur), A(*next), true, true, A(mixed));
        std::swap(cur, next);
        enc_moe(M, L);
        if (calib_cb && ok) {
            // M <= 4, non-fused enc_moe: mixed/m_tkidx/m_tkw are valid now; flush, hand them out, reopen the batch.
            double cms = 0.0;
            std::string ce;
            if (!finish_prefetch()) {  // PLE rows must be ready before any later batch (layer 1) is committed
                ok = false;
                enc_err = "PLE prefetch failed: " + ple.last_error();
                break;
            }
            if (!batch.end_and_wait(&cms, &ce)) {
                ok = false;
                enc_err = "calib GPU: " + ce;
                break;
            }
            if (calib_cb->fn)
                calib_cb->fn(l, M, static_cast<const float*>(mixed.data()),
                             static_cast<const int32_t*>(m_tkidx.data()), static_cast<const float*>(m_tkw.data()));
            if (l + 1 < kLayers) {
                if (!batch.begin(&ce)) {
                    ok = false;
                    enc_err = "calib batch.begin: " + ce;
                    break;
                }
            }
        }
        if (dump) enc_apply_write(M, A(*cur), A(dump_layers, static_cast<size_t>(l) * kHyper * 4));
    }

    // apply_write (-> h_main_ring) and the mixer's hc_write_norm (reads cur/branch/inject_w, writes next/normed)
    // touch disjoint buffers: no barrier between them when the mixer follows.
    if (spec_capture && ok) enc_apply_write(M, A(*cur), A(h_main_ring), !(want_all || want_tok));
    if (want_all && ok) {
        // Verify: final mixer for all M rows -> lm_head (M rows) -> requested reduction, if any.
        enc_hc(M, mixer, A(*cur), A(*next), true, false, A(final_mixed));
        qmm(M, lm_head, A(final_mixed), A(logits));
        if (output == VerifyOutput::Top32) {
            barrier();
            enc_top32(M);
        } else if (output == VerifyOutput::Argmax) {
            enc_argmax_rows(M, A(logits));
        }
    } else if (want_tok && ok) {
        // Final layer's deferred write + mixer (no combine) -> lm_head on the last row -> argmax.
        enc_hc(M, mixer, A(*cur), A(*next), true, false, A(final_mixed));
        qmm(1, lm_head, A(final_mixed, static_cast<size_t>(M - 1) * kHid * 4), A(logits));
        barrier();
        if (output == VerifyOutput::Top32) {
            enc_top32(1);
        } else {
            ArgmaxParams ap{kVocab, 0, 0, 0};
            disp("argmax1", pso_am1, {A(logits), A(part_val), A(part_idx)}, &ap, sizeof(ap), MTLSizeMake(256, 1, 1),
                 MTLSizeMake(256, 1, 1));
            barrier();
            disp("argmax2", pso_am2, {A(part_val), A(part_idx), A(out_id), A(out_val)}, nullptr, 0, MTLSizeMake(1, 1, 1),
                 MTLSizeMake(256, 1, 1));
        }
    }

    // PLE prefetch ran while the CPU was encoding; it must be complete before the GPU may read ple_emb.
    finish_prefetch();
    const bool enc_ok = ok;
    std::string enc_msg = enc_err;
    double gms = 0.0;
    std::string ge;
    const bool gpu_ok = batch.is_active() ? batch.end_and_wait(&gms, &ge) : true;
    if (active_prof && enc_ok && pf_ok && gpu_ok) {
        prof_local.t_tail += gms;
        prof_local.ple_cpu_ms = ple_ms;
        const double sum_b =
            prof_local.t_embed + prof_local.t_ple_gpu + prof_local.t_hc_norm + prof_local.t_hc_qmm +
            prof_local.t_gdn_qmm + prof_local.t_gdn_other + prof_local.t_gdn_rec + prof_local.t_qsa_qmm +
            prof_local.t_qsa_prep + prof_local.t_qsa_sdpa + prof_local.t_moe_route_sh + prof_local.t_moe_gu +
            prof_local.t_moe_dn + prof_local.t_moe_red + prof_local.t_tail;
        const double avg_t = prof_local.layers_counted
                                 ? static_cast<double>(prof_local.sum_tiles) / prof_local.layers_counted
                                 : 0.0;
        const uint32_t min_t = prof_local.layers_counted ? prof_local.min_tiles : 0;
        auto pct = [&](double v) { return sum_b > 0.0 ? 100.0 * v / sum_b : 0.0; };
        std::printf("== [PF PROFILE] offset=%u M=%u sum=%.2f ms (%.1f tok/s) ple_cpu=%.2f ms tiles(avg=%.1f min=%u max=%u)\n",
                    pos, M, sum_b, sum_b > 0.0 ? 1000.0 * M / sum_b : 0.0, prof_local.ple_cpu_ms, avg_t, min_t,
                    prof_local.max_tiles);
        std::printf("  t_embed=%6.2f(%4.1f%%) t_ple_gpu=%6.2f(%4.1f%%) t_hc_norm=%6.2f(%4.1f%%) t_hc_qmm=%6.2f(%4.1f%%)\n",
                    prof_local.t_embed, pct(prof_local.t_embed), prof_local.t_ple_gpu, pct(prof_local.t_ple_gpu),
                    prof_local.t_hc_norm, pct(prof_local.t_hc_norm), prof_local.t_hc_qmm, pct(prof_local.t_hc_qmm));
        std::printf("  t_gdn_qmm=%6.2f(%4.1f%%) t_gdn_other=%6.2f(%4.1f%%) t_gdn_rec=%6.2f(%4.1f%%)\n",
                    prof_local.t_gdn_qmm, pct(prof_local.t_gdn_qmm), prof_local.t_gdn_other, pct(prof_local.t_gdn_other),
                    prof_local.t_gdn_rec, pct(prof_local.t_gdn_rec));
        std::printf("  t_qsa_qmm=%6.2f(%4.1f%%) t_qsa_prep=%6.2f(%4.1f%%) t_qsa_sdpa=%6.2f(%4.1f%%)\n",
                    prof_local.t_qsa_qmm, pct(prof_local.t_qsa_qmm), prof_local.t_qsa_prep, pct(prof_local.t_qsa_prep),
                    prof_local.t_qsa_sdpa, pct(prof_local.t_qsa_sdpa));
        std::printf("  t_moe_route_sh=%6.2f(%4.1f%%) t_moe_gu=%6.2f(%4.1f%%) t_moe_dn=%6.2f(%4.1f%%) t_moe_red=%6.2f(%4.1f%%) t_tail=%6.2f(%4.1f%%)\n",
                    prof_local.t_moe_route_sh, pct(prof_local.t_moe_route_sh), prof_local.t_moe_gu,
                    pct(prof_local.t_moe_gu), prof_local.t_moe_dn, pct(prof_local.t_moe_dn), prof_local.t_moe_red,
                    pct(prof_local.t_moe_red), prof_local.t_tail, pct(prof_local.t_tail));
    }
    active_prof = nullptr;
    if (!enc_ok) return bad("encode: " + enc_msg);
    if (!pf_ok) return bad("PLE prefetch failed: " + ple.last_error());
    if (!gpu_ok) return bad("GPU: " + ge);

    if (capture_gdn) {
        const auto* x = static_cast<const float*>(gdn_calib_stage.data());
        for (uint32_t l = 0; l < kLayers; ++l) {
            if (layers[l].is_qsa) continue;
            const auto& w = layers[l].gdn.norm_w;
            const auto* norm = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(w.buf.contents) + w.byte_offset);
            gdn_calib_cb->fn(l, pos, M, x, x + M * kHid, norm);
            x += M * (kHid + kVdim);
        }
    }

    if (commit) {
        cur_slot ^= 1u;
        ple_slot ^= 1u;
        pos += M;
        ple_hist[0] = new_hist[0];
        ple_hist[1] = new_hist[1];
    }
    logits_row = 0;

    if (want_tok) {
        if (output == VerifyOutput::Top32) {
            const auto& best = *static_cast<const TopKItem*>(top32_out.data());
            last_tok = best.idx == UINT32_MAX ? 0 : static_cast<int32_t>(best.idx);
        } else {
            last_tok = static_cast<const int32_t*>(out_id.data())[0];
        }
    }
    if (want_tok && out_tok) *out_tok = last_tok;

    if (dump) {
        const float* de = static_cast<const float*>(dump_embed.data());
        dump->embed.assign(de, de + kHid);
        dump->post_embed.assign(de, de + kHyper);
        const float* fm = static_cast<const float*>(final_mixed.data());
        dump->final_mixed.assign(fm, fm + kHid);
        const float* lg = static_cast<const float*>(logits.data());
        dump->logits.assign(lg, lg + kVocab);
        const float* dl = static_cast<const float*>(dump_layers.data());
        dump->layer_out.assign(kLayers, std::vector<float>());
        for (uint32_t l = 0; l < kLayers; ++l)
            dump->layer_out[l].assign(dl + static_cast<size_t>(l) * kHyper, dl + static_cast<size_t>(l + 1) * kHyper);
    }
    return true;
}

// ----------------------------------------------------------------------------------------------
// Public API
// ----------------------------------------------------------------------------------------------
Qwen4Engine::Qwen4Engine() : p_(new Impl()) {}
Qwen4Engine::~Qwen4Engine() = default;

bool Qwen4Engine::init(const std::string& model_dir, const std::string& shaders_dir, uint32_t max_seq_len,
                       std::string* err) {
    return p_->init(model_dir, shaders_dir, max_seq_len, err);
}

void Qwen4Engine::reset_cache() {
    p_->dprime.active = false;
    p_->reset();
}

bool Qwen4Engine::flush_mtp_prime(std::string* err) { return p_->flush_deferred_mtp(err); }

uint32_t Qwen4Engine::position() const { return p_->pos; }

uint32_t Qwen4Engine::max_seq_len() const { return p_->max_seq; }
bool Qwen4Engine::kv_q8() const { return p_->kv_q8; }

const float* Qwen4Engine::last_logits() const {
    return static_cast<const float*>(p_->logits.data()) + static_cast<size_t>(p_->logits_row) * kVocab;
}

bool Qwen4Engine::prefill(const int32_t* prompt_ids, size_t len, int32_t* out_first_token, double* total_ms,
                          std::string* err) {
    Impl& I = *p_;
    if (!prompt_ids || len == 0) {
        if (err) *err = "prefill: empty prompt";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!I.flush_deferred_mtp(err)) return false;
    if (!I.flush_pending_rb(err)) return false;
    if (!I.flush_pending_df(err)) return false;
    if (!I.flush_mtp_catchup(err)) return false;
    I.pending_rb_a = 0;
    I.pending_df_a = 0;
    if (!I.prefill_trunk(prompt_ids, len, out_first_token, err)) return false;
    I.lookup.append(prompt_ids, len);
    {
        const size_t tail = std::min<size_t>(64, len);
        I.mtp.observe_tokens(prompt_ids + (len - tail), tail);
    }
    if (total_ms)
        *total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Qwen4Engine::Impl::prefill_trunk(const int32_t* prompt_ids, size_t len, int32_t* out_first_token,
                                      std::string* err, VerifyOutput output) {
    Impl& I = *this;
    auto chunk_for = [&](size_t offset) -> uint32_t {
        const size_t rem = len - offset;
        return static_cast<uint32_t>(std::min<size_t>(I.pf_chunk_override, rem));
    };
    size_t off = 0;
    int32_t tok = 0;
    if (chunk_for(0) == len) {
        const uint32_t M = static_cast<uint32_t>(len);
        if (!I.run_chunk_ex(prompt_ids, M, true, &tok, nullptr, err, false, false, true,
                            0, nullptr, 0.0, output)) return false;
    } else {
        GpuBuffer* ple_bufs[2] = {&I.ple_emb, &I.ple_emb_alt};
        uint32_t cur = 0;
        const uint32_t M0 = chunk_for(0);
        if (!I.ple.start_prefetch(I.ple_hist, prompt_ids, M0, static_cast<float*>(ple_bufs[0]->data()))) {
            if (err) *err = "PLE start_prefetch: " + I.ple.last_error();
            return false;
        }
        while (off < len) {
            const uint32_t M = chunk_for(off);
            const bool last = (off + M == len);
            int64_t nh_cur[2] = {0, 0};
            double ple_ms_cur = 0.0;
            if (!I.ple.wait_prefetch(nh_cur, &ple_ms_cur)) {
                if (err) *err = "PLE prefetch failed: " + I.ple.last_error();
                return false;
            }
            const size_t next_off = off + M;
            bool started_next = false;
            if (next_off < len) {
                const uint32_t M_next = chunk_for(next_off);
                if (!I.ple.start_prefetch(nh_cur, prompt_ids + next_off, M_next,
                                          static_cast<float*>(ple_bufs[1u - cur]->data()))) {
                    if (err) *err = "PLE start_prefetch(next): " + I.ple.last_error();
                    return false;
                }
                started_next = true;
            }
            if (!I.run_chunk_ex(prompt_ids + off, M, last, last ? &tok : nullptr, nullptr, err, false, false, true,
                                A(*ple_bufs[cur]), nh_cur, ple_ms_cur, output)) {
                if (started_next) {
                    int64_t dummy[2];
                    (void)I.ple.wait_prefetch(dummy, nullptr);
                }
                return false;
            }
            cur ^= 1u;
            off = next_off;
        }
    }
    if (out_first_token) *out_first_token = tok;
    return true;
}

bool Qwen4Engine::init_batch_slots(uint32_t max_batch, uint32_t batch_max_seq, std::string* err) {
    Impl& I = *p_;
    auto bad = [&](const char* msg) { if (err) *err = msg; return false; };
    if (!I.prefill_ready || !I.batch_slots.empty()) return bad("batch slots: initialize the engine first, then opt in once");
    if (!max_batch || max_batch > kMaxBatch || !batch_max_seq || batch_max_seq % 4 || batch_max_seq > I.max_seq)
        return bad("batch slots: expected 1..8 slots and a positive capacity divisible by 4 and <= max_seq_len");

    std::vector<BatchSlot> slots(max_batch);
    GpuBuffer logits, normed;
    std::vector<GpuBuffer*> pending;
    // Allocate before registering residency, so partial allocation failure releases all staged buffers.
    auto alloc = [&](GpuBuffer& b, size_t bytes) {
        b.buf = [I.ctx.device() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        b.size = bytes;
        if (!b.ok()) return false;
        pending.push_back(&b);
        return true;
    };
    if (!alloc(logits, size_t{max_batch} * kVocab * sizeof(float)) ||
        !alloc(normed, size_t{max_batch} * kHyper * sizeof(float))) return bad("batch activations allocation failed");
    // B=8, S=8192: 2,621,280,256 bytes FP16 KV (1,971,163,136 bytes Q8 KV) requested
    // across the slot buffers and two activations above, before Metal allocation rounding.
    const size_t S = batch_max_seq;
    const size_t kv_bytes = 2 * S * kQsaD * (I.kv_q8 ? 1 : 2);
    const size_t scale_bytes = 2 * S * kQsaGroups * sizeof(uint16_t);
    for (auto& slot : slots) {
        for (uint32_t l = 0; l < kLayers; ++l) {
            auto& s = slot.layers[l];
            if (I.layers[l].is_qsa) {
                if (!alloc(s.kc, kv_bytes) || !alloc(s.vc, kv_bytes) || !alloc(s.ikc, S * kIdxD * sizeof(uint16_t)) ||
                    !alloc(s.ipos, S * sizeof(uint32_t)) || !alloc(s.bkeys, (S / 4 + 1) * kIdxD * sizeof(uint16_t)) ||
                    (I.kv_q8 && (!alloc(s.kc_s, scale_bytes) || !alloc(s.vc_s, scale_bytes))))
                    return bad("batch QSA cache allocation failed");
            } else {
                for (uint32_t bank = 0; bank < 2; ++bank)
                    if (!alloc(s.conv[bank], 3ull * kConvDim * sizeof(float)) ||
                        !alloc(s.rec[bank], size_t{kHv} * kDk * kDk * sizeof(float)))
                        return bad("batch GDN state allocation failed");
            }
        }
        for (auto& b : slot.ple_conv)
            if (!alloc(b, size_t{kPleState} * kHyper * sizeof(float))) return bad("batch PLE state allocation failed");
        slot.reset();
    }
    for (auto* b : pending)
        if (!I.ctx.register_resident(b->buf)) return bad("batch slot residency registration failed");
    if (!I.ctx.commit_residency()) return bad("batch slot residency commit failed");
    I.batch_logits = std::move(logits);
    I.batch_ple_normed = std::move(normed);
    I.batch_slots = std::move(slots);
    I.batch_max_seq = batch_max_seq;
    return true;
}

bool Qwen4Engine::reset_batch_slot(uint32_t lane, std::string* err) {
    if (lane >= p_->batch_slots.size()) {
        if (err) *err = "reset_batch_slot: unallocated lane";
        return false;
    }
    p_->batch_logits_rows = 0;
    p_->batch_slots[lane].reset();
    return true;
}

bool Qwen4Engine::copy_batch_slot(uint32_t src_lane, uint32_t dst_lane, std::string* err) {
    Impl& I = *p_;
    I.batch_logits_rows = 0;
    if (src_lane >= I.batch_slots.size() || dst_lane >= I.batch_slots.size() || !I.batch_slots[src_lane].valid) {
        if (err) *err = "copy_batch_slot: unallocated lane or invalid source state";
        return false;
    }
    if (src_lane == dst_lane) return true;
    const auto& src = I.batch_slots[src_lane];
    auto& dst = I.batch_slots[dst_lane];
    const size_t pos = src.pos;
    // Slot buffers use shared storage and all batch calls wait for GPU completion.
    auto copy = [](const GpuBuffer& from, const GpuBuffer& to, size_t bytes, size_t offset = 0) {
        if (bytes) std::memcpy(static_cast<uint8_t*>(to.data()) + offset,
                               static_cast<const uint8_t*>(from.data()) + offset, bytes);
    };
    auto copy_heads = [&](const GpuBuffer& from, const GpuBuffer& to, size_t row_bytes) {
        const size_t active_bytes = pos * row_bytes;
        copy(from, to, active_bytes);
        copy(from, to, active_bytes, I.batch_max_seq * row_bytes);
    };
    // Normalize the destination to bank 0; the next step overwrites the other bank.
    for (uint32_t l = 0; l < kLayers; ++l) {
        const auto& s = src.layers[l];
        auto& d = dst.layers[l];
        if (I.layers[l].is_qsa) {
            const size_t kv_row = kQsaD * (I.kv_q8 ? 1 : sizeof(uint16_t));
            copy_heads(s.kc, d.kc, kv_row);
            copy_heads(s.vc, d.vc, kv_row);
            if (I.kv_q8) {
                copy_heads(s.kc_s, d.kc_s, kQsaGroups * sizeof(uint16_t));
                copy_heads(s.vc_s, d.vc_s, kQsaGroups * sizeof(uint16_t));
            }
            copy(s.ikc, d.ikc, pos * kIdxD * sizeof(uint16_t));
            copy(s.ipos, d.ipos, pos * sizeof(uint32_t));
            copy(s.bkeys, d.bkeys, (pos / 4) * kIdxD * sizeof(uint16_t));
        } else {
            copy(s.conv[src.bank], d.conv[0], s.conv[src.bank].size);
            copy(s.rec[src.bank], d.rec[0], s.rec[src.bank].size);
        }
    }
    copy(src.ple_conv[src.bank], dst.ple_conv[0], src.ple_conv[src.bank].size);
    std::copy_n(src.ple_hist, 2, dst.ple_hist);
    dst.pos = src.pos;
    dst.bank = 0;
    dst.valid = true;
    return true;
}

bool Qwen4Engine::prefill_batch_slot(uint32_t lane, const std::vector<int32_t>& ids, int32_t* out_first_token,
                                    std::vector<float>* out_logits, std::string* err) {
    return prefill_batch_slot_impl(lane, ids, out_first_token, out_logits, nullptr, err);
}

bool Qwen4Engine::prefill_batch_slot_topk(uint32_t lane, const std::vector<int32_t>& ids,
                                         std::vector<TopKItem>& out_top32, std::string* err) {
    return prefill_batch_slot_impl(lane, ids, nullptr, nullptr, &out_top32, err);
}

bool Qwen4Engine::prefill_batch_slot_impl(uint32_t lane, const std::vector<int32_t>& ids, int32_t* out_first_token,
                                         std::vector<float>* out_logits, std::vector<TopKItem>* out_top32,
                                         std::string* err) {
    Impl& I = *p_;
    if (out_top32) out_top32->clear();
    if (lane >= I.batch_slots.size() || ids.empty() || ids.size() > I.batch_max_seq ||
        std::any_of(ids.begin(), ids.end(), [](int32_t t) { return t < 0 || uint32_t(t) >= kVocab; })) {
        if (err) *err = "prefill_batch_slot: invalid lane, prompt length or token ID";
        return false;
    }
    // The ordinary prefill uses ple_normed, so complete any pending single-stream PLE rollback
    // before lending that scratch. It runs on the live stream's state, not the batch slot.
    if (!I.flush_pending_rb(err)) return false;
    reset_batch_slot(lane);
    auto& slot = I.batch_slots[lane];
    // Bind only trunk state to the ordinary prefill encoder. No KV copies, draft priming, lookup
    // updates, or prefix-cache mutation.
    struct BindSlot {
        Impl& i;
        BatchSlot& s;
        uint32_t capacity = i.max_seq, saved_gdn = i.cur_slot, saved_ple = i.ple_slot, saved_row = i.logits_row;
        int32_t saved_tok = i.last_tok;
        bool saved_fused = i.fused4, saved_modes = i.modes_step;
        void swap_state() {
            for (uint32_t l = 0; l < kLayers; ++l) std::swap(static_cast<LayerState&>(i.layers[l]), s.layers[l]);
            std::swap(i.ple_conv, s.ple_conv);
            std::swap(i.ple_hist, s.ple_hist);
            std::swap(i.pos, s.pos);
            std::swap(i.logits, i.batch_logits);
        }
        BindSlot(Impl& i, BatchSlot& s) : i(i), s(s) {
            swap_state();
            i.max_seq = i.batch_max_seq;
            i.cur_slot = i.ple_slot = s.bank;
        }
        ~BindSlot() {
            s.bank = i.cur_slot;  // GDN and PLE advance together during ordinary prefill
            swap_state();
            i.max_seq = capacity;
            i.cur_slot = saved_gdn;
            i.ple_slot = saved_ple;
            i.logits_row = saved_row;
            i.last_tok = saved_tok;
            i.fused4 = saved_fused;
            i.modes_step = saved_modes;
        }
    } bound{I, slot};
    slot.valid = false;
    const auto output = out_top32 ? VerifyOutput::Top32 : VerifyOutput::Argmax;
    if (!I.prefill_trunk(ids.data(), ids.size(), out_first_token, err, output)) return false;
    slot.valid = true;
    if (out_top32) {
        const auto* data = static_cast<const TopKItem*>(I.top32_out.data());
        out_top32->assign(data, data + kTop32);
    }
    if (out_logits) {
        const auto* data = static_cast<const float*>(I.logits.data());
        out_logits->assign(data, data + kVocab);
    }
    return true;
}

bool Qwen4Engine::decode_batch_step(const std::vector<uint32_t>& lanes, const std::vector<int32_t>& tokens,
                                   std::vector<int32_t>& out_next_tokens, std::string* err, BatchStepTiming* timing) {
    return decode_batch_step_impl(lanes, tokens, &out_next_tokens, nullptr, err, timing);
}

bool Qwen4Engine::decode_batch_step_topk(const std::vector<uint32_t>& lanes, const std::vector<int32_t>& tokens,
                                        std::vector<TopKItem>& out_top32, std::string* err, BatchStepTiming* timing) {
    return decode_batch_step_impl(lanes, tokens, nullptr, &out_top32, err, timing);
}

bool Qwen4Engine::decode_batch_step_impl(const std::vector<uint32_t>& lanes, const std::vector<int32_t>& tokens,
                                        std::vector<int32_t>* out_next_tokens, std::vector<TopKItem>* out_top32,
                                        std::string* err, BatchStepTiming* timing) {
    Impl& I = *p_;
    if (out_top32) out_top32->clear();
    auto bad = [&](const std::string& msg) { if (err) *err = msg; return false; };
    I.batch_logits_rows = 0;
    if (timing) *timing = {};
    if (lanes.empty() || lanes.size() > I.batch_slots.size() || lanes.size() != tokens.size())
        return bad("decode_batch_step: expected one token per active lane");
    const uint32_t M = static_cast<uint32_t>(lanes.size());
    BatchRows rows{};
    uint32_t seen = 0;
    for (uint32_t r = 0; r < M; ++r) {
        const uint32_t lane = lanes[r];
        if (lane >= I.batch_slots.size() || (seen & (1u << lane)))
            return bad("decode_batch_step: unallocated or repeated lane");
        seen |= 1u << lane;
        rows[r] = &I.batch_slots[lane];
        if (!rows[r]->valid || rows[r]->pos >= I.batch_max_seq || tokens[r] < 0 || uint32_t(tokens[r]) >= kVocab)
            return bad("decode_batch_step: invalid state (reset required), full lane or invalid token ID");
    }
    std::string e;
    std::memcpy(I.tok_buf.data(), tokens.data(), M * sizeof(int32_t));
    const auto gather_start = timing ? BatchClock::now() : BatchClock::time_point{};
    int64_t hist0[kMaxBatch], hist1[kMaxBatch], next_hist[kMaxBatch][2];
    for (uint32_t r = 0; r < M; ++r) {
        hist0[r] = rows[r]->ple_hist[0];
        hist1[r] = rows[r]->ple_hist[1];
    }
    if (!I.ple.gather_batch_lanes_sync(tokens.data(), hist0, hist1, M, kHid,
                                      static_cast<float*>(I.ple_emb.data()), next_hist, &e))
        return bad("decode_batch_step PLE gather: " + e);
    if (timing) timing->ple_gather_ms = batch_ms_since(gather_start);

    // Use the row-independent verify kernels for projections, HC and MoE only. Stateful
    // kernels get M=1 and a lane's own position, state pointers and scratch row instead.
    struct RestoreFlags {
        Impl& i;
        bool fused = i.fused4, modes = i.modes_step, independent = i.independent_rows;
        ~RestoreFlags() { i.fused4 = fused; i.modes_step = modes; i.independent_rows = independent; }
    } flags{I};
    I.fused4 = M > 1;
    I.modes_step = I.modes_loaded;
    I.independent_rows = true;
    I.ok = true;
    I.enc_err.clear();
    const auto encode_start = timing ? BatchClock::now() : BatchClock::time_point{};
    if (!I.batch.begin(&e)) return bad("decode_batch_step begin: " + e);
    const GpuBuffer* cur = &I.hyper_a;
    const GpuBuffer* next = &I.hyper_b;
    I.enc_embed(M, A(*cur));
    for (uint32_t l = 0; l < kLayers && I.ok; ++l) {
        const Layer& L = I.layers[l];
        if (l == 1) {
            I.enc_apply_write(M, A(*cur), A(*next));
            std::swap(cur, next);
            I.enc_ple_rows(M, A(*cur), A(*next), rows, timing);
            std::swap(cur, next);
        }
        I.enc_hc(M, L.attn_hc, A(*cur), A(*next), l >= 2, true, A(I.mixed));
        if (l >= 2) std::swap(cur, next);
        if (L.is_qsa) I.enc_qsa_rows(M, l, rows, timing);
        else I.enc_gdn_rows(M, l, rows, timing);
        I.enc_hc(M, L.mlp_hc, A(*cur), A(*next), true, true, A(I.mixed));
        std::swap(cur, next);
        I.enc_moe(M, L);
    }
    I.enc_hc(M, I.mixer, A(*cur), A(*next), true, false, A(I.final_mixed));
    I.qmm(M, I.lm_head, A(I.final_mixed), A(I.batch_logits));
    if (out_top32) {
        I.barrier();
        I.enc_top32(M, A(I.batch_logits));
    } else {
        I.enc_argmax_rows(M, A(I.batch_logits));
    }
    if (timing) timing->encode_ms = batch_ms_since(encode_start);
    const auto submit_start = timing ? BatchClock::now() : BatchClock::time_point{};
    const bool gpu_ok = I.batch.end_and_wait(nullptr, &e);
    if (timing) timing->submit_wait_ms = batch_ms_since(submit_start);
    if (!I.ok || !gpu_ok) {
        for (uint32_t r = 0; r < M; ++r) rows[r]->valid = false;
        return bad(!I.ok ? "decode_batch_step encode: " + I.enc_err : "decode_batch_step GPU: " + e);
    }

    if (out_top32) {
        const auto* out = static_cast<const TopKItem*>(I.top32_out.data());
        out_top32->assign(out, out + M * kTop32);
    } else {
        const auto* out = static_cast<const int32_t*>(I.verify_out_ids.data());
        out_next_tokens->assign(out, out + M);
    }
    for (uint32_t r = 0; r < M; ++r) {
        ++rows[r]->pos;
        rows[r]->bank ^= 1u;
        std::copy_n(next_hist[r], 2, rows[r]->ple_hist);
    }
    I.batch_logits_rows = M;
    return true;
}

const float* Qwen4Engine::last_batch_logits(uint32_t row) const {
    if (row >= p_->batch_logits_rows) return nullptr;
    return static_cast<const float*>(p_->batch_logits.data()) + size_t{row} * kVocab;
}

bool Qwen4Engine::run_prefill_with_moe_calib(const int32_t* prompt_ids, size_t len, const MoeCalibCallback& cb,
                                             std::string* err) {
    Impl& I = *p_;
    if (!prompt_ids || len == 0) {
        if (err) *err = "run_prefill_with_moe_calib: empty prompt";
        return false;
    }
    reset_cache();
    if (!I.flush_pending_rb(err)) return false;
    I.pending_rb_a = 0;
    I.calib_cb = &cb;
    bool good = true;
    for (size_t off = 0; off < len && good; off += 4) {
        const uint32_t M = static_cast<uint32_t>(std::min<size_t>(4, len - off));
        good = I.run_chunk_ex(prompt_ids + off, M, false, nullptr, nullptr, err, false, false, true);
    }
    I.calib_cb = nullptr;
    return good;
}

bool Qwen4Engine::run_prefill_with_gdn_calib(const int32_t* prompt_ids, size_t len, const GdnCalibCallback& cb,
                                             std::string* err) {
    Impl& I = *p_;
    auto bad = [&](const char* msg) { if (err) *err = msg; return false; };
    if (!prompt_ids || len < 2 || len > I.max_seq || !cb.fn || I.gdn_calib_cb)
        return bad("GDN calib: invalid prompt or callback");
    if (I.lora_loaded || I.attn_ov_loaded) return bad("GDN calib requires naked oQ3e");
    if (!I.gdn_calib_stage.ok()) {
        size_t count = 0;
        for (const auto& layer : I.layers) {
            if (layer.is_qsa) continue;
            if (layer.gdn.z.bits != 8 || layer.gdn.out.bits != 8 ||
                layer.gdn.z.gs_shift != 6 || layer.gdn.out.gs_shift != 6)
                return bad("GDN calib requires Q8/g64 base z/out projections");
            ++count;
        }
        I.gdn_calib_stage = I.ctx.alloc_buffer(count * kGdnCalibChunk * (kHid + kVdim) * sizeof(float));
        if (!I.gdn_calib_stage.ok()) return bad("GDN calib staging allocation failed");
    }
    reset_cache();
    struct ScopedCallback {
        const GdnCalibCallback*& slot;
        ~ScopedCallback() { slot = nullptr; }
    } reset{I.gdn_calib_cb};
    I.gdn_calib_cb = &cb;
    for (size_t off = 0; off < len; off += kGdnCalibChunk) {
        const auto M = static_cast<uint32_t>(std::min<size_t>(kGdnCalibChunk, len - off));
        if (!I.run_chunk_ex(prompt_ids + off, M, false, nullptr, nullptr, err, false, false, true)) return false;
    }
    return true;
}

bool Qwen4Engine::run_prefill_with_attn_calib(const int32_t* prompt_ids, size_t len,
                                              const AttnCalibPositions& positions, const AttnCalibCallback& fn,
                                              std::string* err) {
    Impl& I = *p_;
    auto bad = [&](const char* msg) { if (err) *err = msg; return false; };
    if (!prompt_ids || len > I.max_seq || positions.back() >= len || !fn || I.attn_calib ||
        !std::is_sorted(positions.begin(), positions.end()) ||
        std::adjacent_find(positions.begin(), positions.end()) != positions.end())
        return bad("attention calib: invalid prompt, positions or callback");
    if (!I.attn_ov_loaded || !I.lora_loaded || I.lora_scale != 1.0f)
        return bad("attention calib requires the attention override and unit-scale LoRA");
    if (I.kv_q8)
        return bad("attention calib requires FP16 KV cache (disable --kv-q8)");

    AttnCalib capture{positions};
    uint32_t floats = 1;  // Reserve offset zero as the disabled sentinel.
    for (uint32_t l = 0; l < kLayers; ++l) {
        const Layer& L = I.layers[l];
        if ((L.is_qsa ? L.qsa.q : L.gdn.qkv).bits > 5) {
            capture.mixed[l] = floats;
            floats += positions.size() * kHid;
        }
        if (L.is_qsa && L.qsa.o.bits > 5) {
            capture.qgated[l] = floats;
            floats += positions.size() * kQsaHq * kQsaD;
        }
    }
    if (floats == 1) return bad("attention calib: no >5-bit target projections");
    if (!I.attn_calib_stage.ok()) {
        I.attn_calib_stage = I.ctx.alloc_buffer(floats * sizeof(float));
        if (!I.attn_calib_stage.ok()) return bad("attention calib staging allocation failed");
    }
    reset_cache();
    struct ScopedCapture {
        const AttnCalib*& slot;
        ~ScopedCapture() { slot = nullptr; }
    } reset{I.attn_calib};
    I.attn_calib = &capture;
    if (!prefill(prompt_ids, len, nullptr, nullptr, err)) return false;

    const auto* data = static_cast<const float*>(I.attn_calib_stage.data());
    for (uint32_t l = 0; l < kLayers; ++l) {
        const uint32_t x = capture.mixed[l], y = capture.qgated[l];
        if (x || y) fn(l, x ? data + x : nullptr, y ? data + y : nullptr);
    }
    return true;
}

bool Qwen4Engine::decode_one(int32_t token_id, int32_t* out_next_token, double* step_ms, std::string* err,
                             LayerDump* dump) {
    if (!p_->flush_deferred_mtp(err)) return false;
    if (!p_->flush_pending_rb(err)) return false;
    if (!p_->flush_pending_df(err)) return false;
    if (!p_->flush_mtp_catchup(err)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    if (p_->lookup.size() == p_->pos) {
        p_->lookup.append_one(token_id);
        p_->mtp.observe_tokens(&token_id, 1);
    }
    const uint32_t p0 = p_->pos;
    int32_t tok = 0;
    const bool cap_df = p_->dflash.loaded() && (dump == nullptr) && (p_->dflash.ctx_len() == p0);
    if (!p_->run_chunk_ex(&token_id, 1, true, &tok, dump, err, cap_df, false, true, 0, nullptr, 0.0,
                          VerifyOutput::Argmax, true))
        return false;
    if (cap_df) {
        p_->pending_df_a = 1u;
        p_->pending_df_start = p0;
        p_->pending_df_stage_off = 0u;
    }
    if (out_next_token) *out_next_token = tok;
    if (step_ms)
        *step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Qwen4Engine::prefill_with_mtp(const int32_t* prompt_ids, size_t len, int32_t* out_first_token, double* total_ms,
                                   std::string* err, bool defer_mtp_prime) {
    Impl& I = *p_;
    auto bad = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (!prompt_ids || len == 0) return bad("prefill_with_mtp: empty prompt");
    const auto t0 = std::chrono::steady_clock::now();
    if (!I.flush_deferred_mtp(err)) return false;
    if (!I.flush_pending_rb(err)) return false;
    if (!I.flush_pending_df(err)) return false;
    if (!I.flush_mtp_catchup(err)) return false;
    I.pending_rb_a = 0;
    I.pending_df_a = 0;
    const uint32_t base = I.pos;
    const bool use_df = I.dflash.loaded();
    const char* dkm = std::getenv("QWEN4_DFLASH_KEEP_MTP");
    const bool keep_mtp = (!use_df) || (dkm && dkm[0] && std::atoi(dkm) != 0);
    std::string e;
    if (keep_mtp) {
        if (base > 0u) {
            // After restore_prefix(base), MTP holds 0..base-2 and last_h_main is pos base-1; bridge slot base-1 first.
            std::memcpy(I.prev_acc_toks.data(), prompt_ids, 4);
            I.mtp.set_offset(base - 1u);
            if (!I.mtp_batch.begin(&e)) return bad("mtp_batch.begin (prefix bridge): " + e);
            const bool enc_ok = I.mtp.encode_step(I.mtp_batch, 1u, A(I.last_h_main), A(I.prev_acc_toks),
                                                  A(I.scratch_mtp_h), false, 0, &e);
            double gms = 0.0;
            std::string ge;
            const bool gpu_ok = I.mtp_batch.end_and_wait(&gms, &ge);
            if (!enc_ok) return bad("mtp bridge encode: " + e);
            if (!gpu_ok) return bad("mtp bridge GPU: " + ge);
        } else {
            I.mtp.set_offset(0u);
        }
    }
    auto prime_dflash_chunk = [&](uint32_t chunk_pos, uint32_t M, bool can_defer) -> bool {
        if (!use_df) return true;
        const uint32_t total_end = static_cast<uint32_t>(base + len);
        const uint32_t win = I.dflash.sliding_window();
        const uint32_t win_begin = (total_end > win) ? (total_end - win) : 0u;
        if (chunk_pos + M <= win_begin) return true;
        const uint32_t skip = (chunk_pos < win_begin) ? (win_begin - chunk_pos) : 0u;
        const uint32_t rows = M - skip;
        const size_t soff = static_cast<size_t>(skip) * I.dflash.stage_row_floats() * 4u;
        if (can_defer) {
            I.pending_df_a = rows;
            I.pending_df_start = chunk_pos + skip;
            I.pending_df_stage_off = soff;
            return true;
        }
        if (!I.mtp_batch.begin(&e)) return bad("dflash mtp_batch.begin: " + e);
        const bool eok = I.dflash.encode_context(I.mtp_batch, chunk_pos + skip, rows, A(I.dflash_stage, soff), &e);
        std::string ge;
        const bool gok = I.mtp_batch.end_and_wait(nullptr, &ge);
        if (!eok) return bad("dflash prime encode: " + e);
        if (!gok) return bad("dflash prime GPU: " + ge);
        return true;
    };
    auto chunk_for = [&](size_t offset) -> uint32_t {
        const size_t rem = len - offset;
        return static_cast<uint32_t>(std::min<size_t>(I.pf_chunk_override, rem));
    };
    size_t off = 0;
    int32_t tok = 0;
    if (chunk_for(0) == len) {
        const uint32_t M = static_cast<uint32_t>(len);
        const uint32_t chunk_pos = I.pos;
        if (!I.run_chunk_ex(prompt_ids, M, true, &tok, nullptr, err, true, false, true)) return false;
        const uint32_t n = M - 1;
        if (keep_mtp) {
            if (defer_mtp_prime && n > 0) {
                I.dprime.active = true;
                I.dprime.chunk_pos = chunk_pos;
                I.dprime.toks.assign(prompt_ids + 1, prompt_ids + 1 + n);
            } else {
                for (uint32_t mo = 0; mo < n; mo += 512u) {
                    const uint32_t mn = std::min(512u, n - mo);
                    std::memcpy(I.prev_acc_toks.data(), prompt_ids + 1 + mo, static_cast<size_t>(mn) * 4);
                    I.mtp.set_offset(chunk_pos + mo);
                    if (!I.mtp_batch.begin(&e)) return bad("mtp_batch.begin: " + e);
                    const bool enc_ok = I.mtp.encode_step(I.mtp_batch, mn,
                                                          A(I.h_main_ring, static_cast<size_t>(mo) * kHyper * 4),
                                                          A(I.prev_acc_toks), A(I.scratch_mtp_h), false, 0, &e);
                    double gms = 0.0;
                    std::string ge;
                    const bool gpu_ok = I.mtp_batch.end_and_wait(&gms, &ge);
                    if (!enc_ok) return bad("mtp prime encode: " + e);
                    if (!gpu_ok) return bad("mtp prime GPU: " + ge);
                }
            }
        }
        if (!prime_dflash_chunk(chunk_pos, M, defer_mtp_prime)) return false;
        std::memcpy(I.last_h_main.data(),
                    static_cast<const float*>(I.h_main_ring.data()) + static_cast<size_t>(M - 1) * kHyper,
                    static_cast<size_t>(kHyper) * 4);
    } else {
        GpuBuffer* ple_bufs[2] = {&I.ple_emb, &I.ple_emb_alt};
        uint32_t cur = 0;
        const uint32_t M0 = chunk_for(0);
        if (!I.ple.start_prefetch(I.ple_hist, prompt_ids, M0, static_cast<float*>(ple_bufs[0]->data())))
            return bad("PLE start_prefetch: " + I.ple.last_error());
        while (off < len) {
            const uint32_t M = chunk_for(off);
            const bool last = (off + M == len);
            const uint32_t chunk_pos = I.pos;
            int64_t nh_cur[2] = {0, 0};
            double ple_ms_cur = 0.0;
            if (!I.ple.wait_prefetch(nh_cur, &ple_ms_cur)) return bad("PLE prefetch failed: " + I.ple.last_error());
            const size_t next_off = off + M;
            bool started_next = false;
            auto drain_next = [&]() {
                if (started_next) {
                    int64_t dummy[2];
                    (void)I.ple.wait_prefetch(dummy, nullptr);
                    started_next = false;
                }
            };
            if (next_off < len) {
                const uint32_t M_next = chunk_for(next_off);
                if (!I.ple.start_prefetch(nh_cur, prompt_ids + next_off, M_next,
                                          static_cast<float*>(ple_bufs[1u - cur]->data())))
                    return bad("PLE start_prefetch(next): " + I.ple.last_error());
                started_next = true;
            }
            if (!I.run_chunk_ex(prompt_ids + off, M, last, last ? &tok : nullptr, nullptr, err, true, false, true,
                                A(*ple_bufs[cur]), nh_cur, ple_ms_cur)) {
                drain_next();
                return false;
            }
            // MTP priming: pairs (h[i], token[i+1]) sliced <= 512 rows to match MtpHead kMaxPrefillM.
            const uint32_t n = last ? M - 1 : M;
            if (keep_mtp) {
                if (last && defer_mtp_prime && n > 0) {
                    I.dprime.active = true;
                    I.dprime.chunk_pos = chunk_pos;
                    I.dprime.toks.assign(prompt_ids + off + 1, prompt_ids + off + 1 + n);
                } else {
                    for (uint32_t mo = 0; mo < n; mo += 512u) {
                        const uint32_t mn = std::min(512u, n - mo);
                        std::memcpy(I.prev_acc_toks.data(), prompt_ids + off + 1 + mo, static_cast<size_t>(mn) * 4);
                        I.mtp.set_offset(chunk_pos + mo);
                        if (!I.mtp_batch.begin(&e)) {
                            drain_next();
                            return bad("mtp_batch.begin: " + e);
                        }
                        const bool enc_ok = I.mtp.encode_step(I.mtp_batch, mn,
                                                              A(I.h_main_ring, static_cast<size_t>(mo) * kHyper * 4),
                                                              A(I.prev_acc_toks), A(I.scratch_mtp_h), false, 0, &e);
                        double gms = 0.0;
                        std::string ge;
                        const bool gpu_ok = I.mtp_batch.end_and_wait(&gms, &ge);
                        if (!enc_ok) {
                            drain_next();
                            return bad("mtp prime encode: " + e);
                        }
                        if (!gpu_ok) {
                            drain_next();
                            return bad("mtp prime GPU: " + ge);
                        }
                    }
                }
            }
            if (!prime_dflash_chunk(chunk_pos, M, last && defer_mtp_prime)) {
                drain_next();
                return false;
            }
            if (last) {
                std::memcpy(I.last_h_main.data(),
                            static_cast<const float*>(I.h_main_ring.data()) + static_cast<size_t>(M - 1) * kHyper,
                            static_cast<size_t>(kHyper) * 4);
            }
            cur ^= 1u;
            off = next_off;
        }
    }
    if (keep_mtp && !defer_mtp_prime && I.mtp.offset() != base + len - 1)
        return bad("prefill_with_mtp: mtp offset != len - 1");
    I.lookup.append(prompt_ids, len);
    {
        const size_t tail = std::min<size_t>(64, len);
        I.mtp.observe_tokens(prompt_ids + (len - tail), tail);
    }
    if (out_first_token) *out_first_token = tok;
    if (total_ms)
        *total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Qwen4Engine::dump_trace_sequence(const int32_t* prompt_ids, size_t len, uint32_t max_new,
                                      const SamplingParams& sp, std::mt19937_64& rng, std::vector<TraceStep>* steps,
                                      std::vector<TraceGolden>* golden, uint32_t golden_steps, std::string* err,
                                      bool run_diag) {
    Impl& I = *p_;
    auto bad = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (!steps) return bad("dump_trace_sequence: steps is null");
    steps->clear();
    if (!prompt_ids || len == 0) return bad("dump_trace_sequence: empty prompt");
    if (len + 4 > I.max_seq) return bad("dump_trace_sequence: prompt too long for max_seq");
    auto f16 = [](float v) {
        const _Float16 h = static_cast<_Float16>(v);
        uint16_t b;
        std::memcpy(&b, &h, 2);
        return b;
    };
    reset_cache();
    int32_t cur = 0;
    if (len > I.pf_chunk_override) return bad("dump_trace_sequence: prompt_len exceeds pf_chunk_override");
    if (!prefill_with_mtp(prompt_ids, len, &cur, nullptr, err, false)) return false;
    const uint32_t P = static_cast<uint32_t>(len);
    std::string e, ge;
    int32_t* dt = static_cast<int32_t*>(I.draft_toks.data());
    const uint64_t dbase = A(I.draft_toks);
    steps->reserve((P > 0 ? P - 1 : 0) + max_new);
    // Prepend prompt context rows (pos = 0 .. P-2) from h_main_ring so PyTorch MTP training
    // primes the exact same prompt KV cache as live inference. top32_ids[0] = -1 marks context-only rows.
    const float* ring = static_cast<const float*>(I.h_main_ring.data());
    for (uint32_t pi = 0; pi + 1u < P; ++pi) {
        TraceStep ps{};
        ps.pos = pi;
        ps.tok_in = prompt_ids[pi + 1u];
        ps.next_tok = (pi + 2u < P) ? prompt_ids[pi + 2u] : cur;
        const float* hp = ring + static_cast<size_t>(pi) * kHyper;
        for (uint32_t i = 0; i < kHyper; ++i) ps.h_main[i] = f16(hp[i]);
        for (uint32_t i = 0; i < kTop32; ++i) {
            ps.top32_ids[i] = -1;
            ps.top32_logits[i] = 0;
        }
        steps->push_back(ps);
    }
    // If golden parity capture is requested, capture prompt rows 0..P-2 starting from clean pos=0
    // so golden_parity() has 100% identical KV cache history from pos=0 through P-1+golden_steps-1.
    if (golden && P > 1u) {
        I.mtp.reset();
        for (uint32_t pi = 0; pi + 1u < P; ++pi) {
            dt[0] = prompt_ids[pi + 1u];
            I.mtp.set_offset(pi);
            if (!I.mtp_batch.begin(&e)) return bad("mtp_batch.begin (golden prompt): " + e);
            const bool enc_ok = I.mtp.encode_step(
                I.mtp_batch, 1, A(I.h_main_ring, static_cast<size_t>(pi) * kHyper * 4), dbase,
                A(I.scratch_mtp_h), MtpHead::DraftOutput::Top32, 0, &e);
            const bool gpu_ok = I.mtp_batch.end_and_wait(nullptr, &ge);
            if (!enc_ok) return bad("mtp golden prompt encode: " + e);
            if (!gpu_ok) return bad("mtp golden prompt GPU: " + ge);
            TraceGolden g;
            g.pos = pi;
            g.tok_in = prompt_ids[pi + 1u];
            std::memcpy(g.h_in, (*steps)[pi].h_main, sizeof(g.h_in));
            const float* ho = static_cast<const float*>(I.scratch_mtp_h.data());
            for (uint32_t i = 0; i < kHyper; ++i) g.h_out[i] = f16(ho[i]);
            float gv[32];
            I.mtp.read_top32_raw(g.top32_ids, gv);
            for (uint32_t i = 0; i < 32; ++i) g.top32_logits[i] = f16(gv[i]);
            golden->push_back(g);
        }
    }
    for (uint32_t t = 0; t < max_new; ++t) {
        if (I.pos + 4u > I.max_seq) break;  // MTP chain needs 3 rows of headroom
        const uint32_t hpos = P - 1u + t;
        if (I.pos != hpos + 1u) return bad("dump_trace_sequence: position bookkeeping mismatch");
        TraceStep s;
        s.pos = hpos;
        s.tok_in = cur;
        const float* hm = static_cast<const float*>(I.last_h_main.data());
        for (uint32_t i = 0; i < kHyper; ++i) s.h_main[i] = f16(hm[i]);

        // ---- MTP golden (step-0 style single head step with Top32 output) ----
        if (golden && t < golden_steps) {
            dt[0] = cur;
            I.mtp.set_offset(hpos);
            if (!I.mtp_batch.begin(&e)) return bad("mtp_batch.begin: " + e);
            const bool enc_ok = I.mtp.encode_step(I.mtp_batch, 1, A(I.last_h_main), dbase, A(I.scratch_mtp_h),
                                                  MtpHead::DraftOutput::Top32, 0, &e);
            const bool gpu_ok = I.mtp_batch.end_and_wait(nullptr, &ge);
            if (!enc_ok) return bad("mtp golden encode: " + e);
            if (!gpu_ok) return bad("mtp golden GPU: " + ge);
            TraceGolden g;
            g.pos = hpos;
            g.tok_in = cur;
            std::memcpy(g.h_in, s.h_main, sizeof(g.h_in));
            const float* ho = static_cast<const float*>(I.scratch_mtp_h.data());
            for (uint32_t i = 0; i < kHyper; ++i) g.h_out[i] = f16(ho[i]);
            float gv[32];
            I.mtp.read_top32_raw(g.top32_ids, gv);
            for (uint32_t i = 0; i < 32; ++i) g.top32_logits[i] = f16(gv[i]);
            golden->push_back(g);
        }

        // ---- MTP greedy depth-3 chain at the same offset (diagnostics; speculative rows are overwritten later) ----
        if (run_diag) {
            dt[0] = cur;
            I.mtp.set_offset(hpos);
            if (!I.mtp_batch.begin(&e)) return bad("mtp_batch.begin: " + e);
            bool enc_ok = true;
            for (uint32_t k = 0; k < 3 && enc_ok; ++k) {
                const uint64_t hin = (k == 0) ? A(I.last_h_main) : A(I.mtp_h_chain[k - 1]);
                enc_ok = I.mtp.encode_step(I.mtp_batch, 1, hin, dbase + 4ull * k, A(I.mtp_h_chain[k]), true,
                                           dbase + 4ull * (k + 1), &e);
                if (k + 1 < 3) I.mtp_batch.barrier();
            }
            const bool gpu_ok = I.mtp_batch.end_and_wait(nullptr, &ge);
            if (!enc_ok) return bad("mtp chain encode: " + e);
            if (!gpu_ok) return bad("mtp chain GPU: " + ge);
            for (uint32_t k = 0; k < 3; ++k) s.draft[k] = dt[k + 1];
        }

        // ---- exact target step on tok_t (position P + t), Top32 output ----
        if (!I.flush_pending_rb(err)) return false;
        int32_t greedy = 0;
        if (!I.run_chunk_ex(&cur, 1, true, &greedy, nullptr, err, true, false, true, 0, nullptr, 0.0,
                            VerifyOutput::Top32))
            return false;
        const TopKItem* ti = static_cast<const TopKItem*>(I.top32_out.data());
        for (uint32_t i = 0; i < kTop32; ++i) {
            s.top32_ids[i] = ti[i].idx == UINT32_MAX ? -1 : static_cast<int32_t>(ti[i].idx);
            s.top32_logits[i] = f16(ti[i].val);
        }
        const SparseDist pd = build_sparse_distribution(ti, static_cast<int>(kTop32), sp, kVocab);
        s.next_tok = pd.items.empty() ? greedy : sample_sparse(pd, rng).first;
        // The step's own hidden state is the next step's h_main.
        std::memcpy(I.last_h_main.data(), I.h_main_ring.data(), static_cast<size_t>(kHyper) * 4);
        steps->push_back(s);
        cur = s.next_tok;
        if (is_eos_token(cur)) break;
    }
    return true;
}

namespace {
// Per-stream symmetric int8 quantization of a [4 x 2048] fp32 hidden state (Q4M2 spec).
void quantize_h_q8(const float* h, uint16_t* scales, int8_t* q) {
    for (int s = 0; s < 4; ++s) {
        const float* hs = h + static_cast<size_t>(s) * 2048;
        float max_abs = 0.0f;
        for (int j = 0; j < 2048; ++j) max_abs = std::max(max_abs, std::fabs(hs[j]));
        const _Float16 h16 = static_cast<_Float16>(max_abs / 127.0f);
        std::memcpy(&scales[s], &h16, 2);
        float sc = static_cast<float>(h16);
        if (sc == 0.0f) sc = 1.0f;
        for (int j = 0; j < 2048; ++j) {
            const int v = std::clamp<int>(static_cast<int>(std::nearbyint(hs[j] / sc)), -127, 127);
            q[static_cast<size_t>(s) * 2048 + j] = static_cast<int8_t>(v);
        }
    }
}
}  // namespace

bool Qwen4Engine::capture_prefix_trace(const int32_t* prefix_ids, size_t prefix_len,
                                       std::vector<TraceContextRow>* out_rows, std::string* err) {
    Impl& I = *p_;
    auto bad = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (!out_rows) return bad("capture_prefix_trace: out_rows is null");
    out_rows->clear();
    if (!prefix_ids || prefix_len < 2) return bad("capture_prefix_trace: prefix_len must be >= 2");
    if (prefix_len > I.pf_chunk_override) return bad("capture_prefix_trace: prefix_len exceeds pf_chunk_override");
    if (prefix_len + 4 > I.max_seq) return bad("capture_prefix_trace: prefix too long for max_seq");
    reset_cache();
    int32_t first_tok = 0;
    if (!prefill_with_mtp(prefix_ids, prefix_len, &first_tok, nullptr, err, false)) return false;
    const float* ring = static_cast<const float*>(I.h_main_ring.data());
    out_rows->resize(prefix_len - 1);
    for (size_t pi = 0; pi + 1 < prefix_len; ++pi) {
        TraceContextRow& r = (*out_rows)[pi];
        r.pos = static_cast<uint32_t>(pi);
        r.tok_in = prefix_ids[pi + 1];
        r.next_tok = (pi + 2 < prefix_len) ? prefix_ids[pi + 2] : 0;
        quantize_h_q8(ring + pi * kHyper, r.h_scales, r.h_q8);
    }
    return save_prefix(prefix_ids, prefix_len, err);
}

bool Qwen4Engine::dump_trace_with_prefix(const int32_t* prefix_ids, size_t prefix_len, const int32_t* suffix_ids,
                                         size_t suffix_len, uint32_t max_new, const SamplingParams& sp,
                                         std::mt19937_64& rng, std::vector<TraceContextRow>* tail_rows,
                                         std::vector<TraceDecodeRow>* decode_rows, bool run_diag, uint64_t* out_d1,
                                         uint64_t* out_d2, uint64_t* out_d3, uint64_t* out_n1, uint64_t* out_n2,
                                         uint64_t* out_n3, std::string* err) {
    Impl& I = *p_;
    auto bad = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (!tail_rows || !decode_rows) return bad("dump_trace_with_prefix: null output");
    tail_rows->clear();
    decode_rows->clear();
    if (!suffix_ids || suffix_len == 0) return bad("dump_trace_with_prefix: empty suffix");
    if (prefix_len > 0 && !prefix_ids) return bad("dump_trace_with_prefix: null prefix");
    if (prefix_len + suffix_len + 4 > I.max_seq) return bad("dump_trace_with_prefix: prompt too long for max_seq");
    if (suffix_len > I.pf_chunk_override) return bad("dump_trace_with_prefix: suffix_len exceeds pf_chunk_override");
    int32_t cur = 0;
    const uint32_t P = static_cast<uint32_t>(prefix_len + suffix_len);
    const float* ring = static_cast<const float*>(I.h_main_ring.data());
    tail_rows->reserve(suffix_len);
    if (prefix_len > 0) {
        int32_t first_tok = 0;
        const size_t cached = restore_prefix(prefix_ids, prefix_len, &first_tok, err);
        if (cached != prefix_len) return bad("dump_trace_with_prefix: restore_prefix did not match full prefix");
        // Boundary row: h_main at pos prefix_len-1 paired with suffix[0].
        TraceContextRow b{};
        b.pos = static_cast<uint32_t>(prefix_len - 1);
        b.tok_in = suffix_ids[0];
        quantize_h_q8(static_cast<const float*>(I.last_h_main.data()), b.h_scales, b.h_q8);
        if (!prefill_with_mtp(suffix_ids, suffix_len, &cur, nullptr, err, false)) return false;
        b.next_tok = suffix_len > 1 ? suffix_ids[1] : cur;
        tail_rows->push_back(b);
    } else {
        reset_cache();
        if (!prefill_with_mtp(suffix_ids, suffix_len, &cur, nullptr, err, false)) return false;
    }
    for (size_t si = 0; si + 1 < suffix_len; ++si) {
        TraceContextRow r{};
        r.pos = static_cast<uint32_t>(prefix_len + si);
        r.tok_in = suffix_ids[si + 1];
        r.next_tok = (si + 2 < suffix_len) ? suffix_ids[si + 2] : cur;
        quantize_h_q8(ring + si * kHyper, r.h_scales, r.h_q8);
        tail_rows->push_back(r);
    }
    auto f16 = [](float v) {
        const _Float16 h = static_cast<_Float16>(v);
        uint16_t b;
        std::memcpy(&b, &h, 2);
        return b;
    };
    std::string e, ge;
    int32_t* dt = static_cast<int32_t*>(I.draft_toks.data());
    const uint64_t dbase = A(I.draft_toks);
    std::vector<int32_t> drafts;  // 3 per decode row (diag only)
    decode_rows->reserve(max_new);
    for (uint32_t t = 0; t < max_new; ++t) {
        if (I.pos + 4u > I.max_seq) break;
        const uint32_t hpos = P - 1u + t;
        if (I.pos != hpos + 1u) return bad("dump_trace_with_prefix: position bookkeeping mismatch");
        TraceDecodeRow s{};
        s.pos = hpos;
        s.tok_in = cur;
        quantize_h_q8(static_cast<const float*>(I.last_h_main.data()), s.h_scales, s.h_q8);
        if (run_diag) {
            dt[0] = cur;
            I.mtp.set_offset(hpos);
            if (!I.mtp_batch.begin(&e)) return bad("mtp_batch.begin: " + e);
            bool enc_ok = true;
            for (uint32_t k = 0; k < 3 && enc_ok; ++k) {
                const uint64_t hin = (k == 0) ? A(I.last_h_main) : A(I.mtp_h_chain[k - 1]);
                enc_ok = I.mtp.encode_step(I.mtp_batch, 1, hin, dbase + 4ull * k, A(I.mtp_h_chain[k]), true,
                                           dbase + 4ull * (k + 1), &e);
                if (k + 1 < 3) I.mtp_batch.barrier();
            }
            const bool gpu_ok = I.mtp_batch.end_and_wait(nullptr, &ge);
            if (!enc_ok) return bad("mtp chain encode: " + e);
            if (!gpu_ok) return bad("mtp chain GPU: " + ge);
            for (uint32_t k = 0; k < 3; ++k) drafts.push_back(dt[k + 1]);
        }
        if (!I.flush_pending_rb(err)) return false;
        int32_t greedy = 0;
        if (!I.run_chunk_ex(&cur, 1, true, &greedy, nullptr, err, true, false, true, 0, nullptr, 0.0,
                            VerifyOutput::Top32))
            return false;
        const TopKItem* ti = static_cast<const TopKItem*>(I.top32_out.data());
        for (uint32_t i = 0; i < kTop32; ++i) {
            s.top32_ids[i] = ti[i].idx == UINT32_MAX ? -1 : static_cast<int32_t>(ti[i].idx);
            s.top32_logits[i] = f16(ti[i].val);
        }
        const SparseDist pd = build_sparse_distribution(ti, static_cast<int>(kTop32), sp, kVocab);
        s.next_tok = pd.items.empty() ? greedy : sample_sparse(pd, rng).first;
        std::memcpy(I.last_h_main.data(), I.h_main_ring.data(), static_cast<size_t>(kHyper) * 4);
        decode_rows->push_back(s);
        cur = s.next_tok;
        if (is_eos_token(cur)) break;
    }
    if (run_diag) {
        uint64_t l1 = 0, l2 = 0, l3 = 0, m1 = 0, m2 = 0, m3 = 0;
        const std::vector<TraceDecodeRow>& R = *decode_rows;
        for (size_t t = 0; t < R.size(); ++t) {
            bool ok = drafts[3 * t] == R[t].next_tok;
            ++m1;
            l1 += ok;
            if (t + 1 < R.size()) {
                ok = ok && drafts[3 * t + 1] == R[t + 1].next_tok;
                ++m2;
                l2 += ok;
                if (t + 2 < R.size()) {
                    ok = ok && drafts[3 * t + 2] == R[t + 2].next_tok;
                    ++m3;
                    l3 += ok;
                }
            }
        }
        if (out_d1) *out_d1 += l1;
        if (out_d2) *out_d2 += l2;
        if (out_d3) *out_d3 += l3;
        if (out_n1) *out_n1 += m1;
        if (out_n2) *out_n2 += m2;
        if (out_n3) *out_n3 += m3;
    }
    return true;
}

GenParams GenParams::from_env() {
    auto limit = [](const char* name) -> int {
        const char* raw = std::getenv(name);
        if (!raw || !*raw) return 0;
        char* end = nullptr;
        const long n = std::strtol(raw, &end, 10);
        return !*end && n > 0 && n <= INT32_MAX ? static_cast<int>(n) : 0;
    };
    auto opt_nonneg = [](const char* name, int fallback) -> int {
        const char* raw = std::getenv(name);
        if (!raw || !*raw) return fallback;
        char* end = nullptr;
        const long n = std::strtol(raw, &end, 10);
        return !*end && n >= 0 && n <= INT32_MAX ? static_cast<int>(n) : fallback;
    };
    return {limit("QWEN4_MAX_THINKING_TOKENS"), limit("QWEN4_THINK_BUDGET_RESERVE"),
            limit("QWEN4_THINK_LOOP_MIN_TOKENS"), limit("QWEN4_THINK_LOOP_REPEAT_12GRAM"),
            opt_nonneg("QWEN4_THINK_LOOP_WINDOW", -1), limit("QWEN4_THINK_LOOP_MIN_SPAN")};
}

bool Qwen4Engine::prompt_in_think() const {
    const auto& tokens = p_->lookup.tokens();
    for (auto it = tokens.rbegin(); it != tokens.rend(); ++it) {
        if (*it == TiktokenDecoder::kThinkOpenId) return true;
        if (*it == TiktokenDecoder::kThinkCloseId) return false;
    }
    return false;
}

bool Qwen4Engine::decode_speculative_ex(int32_t first_token, uint32_t max_new_tokens, const SamplingParams& sp,
                                        std::mt19937_64& rng, std::vector<int32_t>* out_tokens, SpecStats* stats,
                                        std::string* err, bool stop_on_eos, const TokenCallback& on_token,
                                        const GenParams& params) {
    Impl& I = *p_;
    auto bad = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    if (out_tokens) out_tokens->clear();
    if (first_token < 0 || static_cast<uint32_t>(first_token) >= kVocab) return bad("first_token out of vocab");
    SpecStats st;
    if (max_new_tokens == 0) {
        if (stats) *stats = st;
        return true;
    }
    if (!I.flush_deferred_mtp(err)) return false;  // deferred MTP prime runs here, after token 0 was emitted
    if (!I.flush_pending_rb(err)) return false;
    if (!I.dflash.loaded() && !I.flush_pending_df(err)) return false;
    if (I.dflash.loaded() && (I.dflash.ctx_len() + I.pending_df_a != I.pos)) {
        return bad("decode_speculative: dflash context out of sync with pos (use prefill_with_mtp)");
    }
    if (!I.flush_mtp_catchup(err)) return false;
    const auto tstart = Clock::now();
    int32_t cur = first_token;
    uint32_t total_emitted = 0;
    bool stop = false;
    std::string e;
    std::vector<float> saved_last_h(kHyper);
    auto env_int = [](const char* k, int def) {
        const char* v = std::getenv(k);
        return (v && v[0]) ? std::atoi(v) : def;
    };
    const char* raw_k = std::getenv("QWEN4_MTP_K");
    const bool env_k_set = (raw_k && raw_k[0]);
    const uint32_t mtp_k = static_cast<uint32_t>(std::clamp(env_int("QWEN4_MTP_K", 3), 1, static_cast<int>(kMaxK)));
    // 0 = fixed, 1 = legacy streak adapt, 2 = cost-aware adapt (default unless QWEN4_MTP_K is explicitly pinned).
    const int adapt_mode = env_int("QWEN4_MTP_ADAPT", env_k_set ? 0 : 2);
    const uint32_t min_k =
        static_cast<uint32_t>(std::clamp(env_int("QWEN4_MTP_MIN_K", 2), 1, static_cast<int>(kMaxK)));
    const uint32_t max_k =
        (adapt_mode != 0) ? static_cast<uint32_t>(std::clamp(env_k_set ? static_cast<int>(mtp_k) : static_cast<int>(kMaxK),
                                                              static_cast<int>(min_k), static_cast<int>(kMaxK)))
                          : mtp_k;
    uint32_t cur_k = (adapt_mode != 0) ? std::clamp(3u, min_k, max_k) : mtp_k;
    const bool samd_on = env_int("QWEN4_SAMD", 1) != 0;
    const uint32_t samd_min_len = static_cast<uint32_t>(std::max(3, env_int("QWEN4_SAMD_MIN_LEN", 16)));
    const uint32_t samd_max_k = static_cast<uint32_t>(std::clamp(env_int("QWEN4_SAMD_MAX_K", 7), 2, static_cast<int>(kMaxK)));
    // Empirical verify latencies (M = 1..kMaxM) & global thermal scale + per-step draft cost updated online via EWMA.
    constexpr double kBaseVerMsFast[kMaxM] = {24.95, 32.66, 38.77, 40.76, 44.24, 44.57, 48.93, 51.04};
    constexpr double kBaseVerMsHilo[kMaxM] = {24.95, 32.66, 38.77, 41.20, 46.20, 47.60, 51.80, 54.00};
    const double* base_ver = (I.qmm_hilo_mode >= 2u) ? kBaseVerMsHilo : kBaseVerMsFast;
    const bool use_df = I.dflash.loaded();
    const uint32_t dflash_k = static_cast<uint32_t>(std::clamp(env_int("QWEN4_DFLASH_K", 7), 1, static_cast<int>(kMaxK)));
    // 0 = fixed dflash_k, 1 = pre-draft EWMA adapt, 2 = post-draft HybridSpec linear pruning (uses top32_out probs).
    const int df_adapt = env_int("QWEN4_DFLASH_ADAPT", 2);
    const char* raw_df_tau = std::getenv("QWEN4_DF_ADAPT_TAU");
    const float df_adapt_tau = (raw_df_tau && raw_df_tau[0]) ? std::clamp(std::strtof(raw_df_tau, nullptr), 0.25f, 4.0f) : 1.0f;
    double ver_scale = 1.0;
    double mtp_step_ms_ewma = 1.8;
    double df_ms_small_ewma = 4.2;
    double df_ms_large_ewma = 5.0;
    double p_step[kMaxK] = {0.85, 0.80, 0.74, 0.68, 0.62, 0.56, 0.50};
    double p_df[kMaxK] = {0.90, 0.85, 0.82, 0.78, 0.74, 0.70, 0.65};
    uint32_t mtp_rounds_cnt = 0;
    uint32_t df_rounds_cnt = 0;

    auto est_ver_ms = [&](uint32_t k) {
        return ver_scale * base_ver[k];
    };
    auto eval_rate_arr = [&](const double* probs, uint32_t k, double draft_ms, double* out_ea = nullptr) {
        double ea = 1.0;
        double prod = 1.0;
        for (uint32_t j = 0; j < k; ++j) {
            prod *= probs[j];
            ea += prod;
        }
        if (out_ea) *out_ea = ea;
        return ea / std::max(1.0, est_ver_ms(k) + draft_ms);
    };
    auto eval_mtp_rate = [&](uint32_t k, double* out_ea = nullptr) {
        return eval_rate_arr(p_step, k, static_cast<double>(k) * mtp_step_ms_ewma + 0.5, out_ea);
    };
    auto eval_df_rate = [&](uint32_t k) {
        return eval_rate_arr(p_df, k, (k <= 3u) ? df_ms_small_ewma : df_ms_large_ewma);
    };
    auto choose_mtp_k = [&](uint32_t cap) -> uint32_t {
        const uint32_t hi = std::min(max_k, cap);
        const uint32_t lo = std::min(min_k, hi);
        uint32_t best = lo;
        double best_rate = -1.0;
        for (uint32_t k = lo; k <= hi; ++k) {
            const double r = eval_mtp_rate(k);
            if (r > best_rate) {
                best_rate = r;
                best = k;
            }
        }
        if ((mtp_rounds_cnt % 32u) == 31u && best < hi && p_step[best - 1u] > 0.60 &&
            est_ver_ms(best + 1u) <= est_ver_ms(best) * 1.18) {
            ++best;
        }
        return best;
    };
    auto choose_df_k = [&](uint32_t cap) -> uint32_t {
        const uint32_t hi = std::min(dflash_k, cap);
        if (df_adapt != 1) return hi;
        if (df_rounds_cnt == 0u) return hi;  // observe full-block acceptance on round 0
        const uint32_t lo = std::min<uint32_t>(3u, hi);
        uint32_t best = lo;
        double best_rate = -1.0;
        for (uint32_t k = lo; k <= hi; ++k) {
            const double r = eval_df_rate(k);
            if (r > best_rate) {
                best_rate = r;
                best = k;
            }
        }
        if (best < hi && (df_rounds_cnt % 12u) == 11u && p_df[best - 1u] > 0.55) {
            return hi;  // periodic probe prevents starvation at K=3
        }
        return best;
    };

    const char* raw_deer = std::getenv("QWEN4_DEER_LAMBDA");
    const float deer_lambda = (raw_deer && raw_deer[0]) ? std::strtof(raw_deer, nullptr) : 0.0f;
    const uint32_t deer_min_think = static_cast<uint32_t>(std::max(1, env_int("QWEN4_DEER_MIN_THINK", 384)));
    const uint32_t deer_trial_n = static_cast<uint32_t>(std::clamp(env_int("QWEN4_DEER_TRIAL", 12), 1, 32));
    const uint32_t deer_min_info = static_cast<uint32_t>(std::clamp(env_int("QWEN4_DEER_MIN_INFO", 8), 1, 32));
    const char* raw_deer_minp = std::getenv("QWEN4_DEER_MIN_P");
    const float deer_min_p = (raw_deer_minp && raw_deer_minp[0]) ? std::clamp(std::strtof(raw_deer_minp, nullptr), 0.0f, 1.0f) : 0.70f;
    const uint32_t deer_cooldown_cfg = static_cast<uint32_t>(std::max(1, env_int("QWEN4_DEER_COOLDOWN", 48)));
    const bool deer_para = env_int("QWEN4_DEER_PARA", 1) != 0;
    const bool deer_allow_code = env_int("QWEN4_DEER_ALLOW_CODE", 0) != 0;
    const bool deer_verbose = env_int("QWEN4_DEER_VERBOSE", 0) != 0;
    auto deer_flag_of = [&](int32_t tk) -> uint8_t {
        if (tk < 0 || static_cast<uint32_t>(tk) >= kVocab) return kDeerSkipScaffold;
        if (!I.deer_token_flags.empty() && static_cast<size_t>(tk) < I.deer_token_flags.size()) {
            return I.deer_token_flags[static_cast<size_t>(tk)];
        }
        if (tk == 198 || tk == 271 || tk == 628 || tk == 197 || tk >= 248044) return kDeerSkipScaffold;
        return 0u;
    };
    // first_token has already been emitted. max_new_tokens == max_tokens - 1; apply cap-aware
    // reserve so short max_tokens caps retain answer budget without starving <think>.
    const bool budgeted = params.enabled();
    ThinkBudget budget{budgeted && prompt_in_think(),
                       static_cast<uint32_t>(std::max(0, params.max_thinking_tokens)),
                       ThinkBudget::effective_reserve(max_new_tokens + 1u, params.think_budget_reserve),
                       static_cast<uint32_t>(std::max(0, params.think_loop_min_tokens)),
                       static_cast<uint32_t>(std::max(0, params.think_loop_repeat_12gram)),
                       ThinkBudget::resolve_window(params.think_loop_window),
                       ThinkBudget::resolve_min_span(params.think_loop_min_span),
                       TiktokenDecoder::kThinkOpenId, TiktokenDecoder::kThinkCloseId};
    if (budget.reserve > max_new_tokens) budget.reserve = 0;
    if (budgeted) budget.observe(first_token);
    bool deer_in_think = false;
    uint32_t think_tok_cnt = 0;
    uint32_t deer_cooldown = 0;
    auto observe_deer = [&](int32_t tok) {
        if (tok == TiktokenDecoder::kThinkOpenId) { deer_in_think = true; think_tok_cnt = 0; }
        else if (tok == TiktokenDecoder::kThinkCloseId) deer_in_think = false;
        else if (deer_in_think) ++think_tok_cnt;
    };
    if (deer_lambda > 0.0f) {
        for (uint32_t t : I.lookup.tokens()) observe_deer(static_cast<int32_t>(t));
        observe_deer(first_token);
    }
    auto is_deer_trigger = [&](int32_t t) -> bool {
        if (t == 13784 || t == 13428 || t == 88842 || t == 37201 || t == 77264 || t == 85152) return true;
        return deer_para && (t == 271);
    };

    const bool stochastic = sp.temperature > 0.0f;
    const char* draft_env = stochastic ? std::getenv("QWEN4_SAMPLED_DRAFT") : nullptr;
    const bool sampled_draft = stochastic && !(draft_env && std::strcmp(draft_env, "0") == 0);
    const bool compact = stochastic && use_top32(sp);
    const auto verify_output = compact ? VerifyOutput::Top32
                                       : stochastic ? VerifyOutput::Logits : VerifyOutput::Argmax;
    const auto draft_output = compact ? MtpHead::DraftOutput::Top32 : MtpHead::DraftOutput::Logits;
    while (!stop && total_emitted < max_new_tokens) {
        if (I.pos >= I.max_seq) break;  // context exhausted: stop cleanly
        const uint32_t remaining = max_new_tokens - total_emitted;
        const uint32_t room = (I.pos + 1u < I.max_seq) ? (I.max_seq - I.pos - 1u) : 0u;
        const bool force_close = budgeted && budget.due(remaining);
        const uint32_t max_prop = force_close ? 0u : std::min<uint32_t>(kMaxK, std::min(remaining - 1u, room));
        if (I.lookup.size() == I.pos) {
            I.lookup.append_one(cur);
            I.mtp.observe_tokens(&cur, 1);
        }
        if (max_prop == 0u) {
            // Consume cur once. A forced close becomes the next anchor, so unlike a
            // terminal step we also need the MTP pair (h[P-1], cur) and new h[P].
            if (!I.flush_pending_rb(err) || !I.flush_pending_df(err) || !I.flush_mtp_catchup(err)) return false;
            int32_t nx = 0;
            if (compact || budgeted) {
                const uint32_t p0 = I.pos;
                if (!I.run_chunk_ex(&cur, 1, !force_close, &nx, nullptr, err, use_df || budgeted, false, true,
                                    0, nullptr, 0.0, compact ? VerifyOutput::Top32 : VerifyOutput::Argmax, true))
                    return false;
                if (use_df) {
                    I.pending_df_a = 1u;
                    I.pending_df_start = p0;
                    I.pending_df_stage_off = 0u;
                } else if (budgeted) {
                    const float* prev = static_cast<const float*>(I.last_h_main.data());
                    I.mtp_catchup_h.assign(prev, prev + kHyper);
                    I.mtp_catchup_toks.push_back(cur);
                    std::memcpy(I.last_h_main.data(), I.h_main_ring.data(), static_cast<size_t>(kHyper) * 4);
                }
            } else if (!decode_one(cur, &nx, nullptr, err)) {
                return false;
            }
            if (force_close) {
                nx = TiktokenDecoder::kThinkCloseId;
                st.think_budget_forced = true;
                deer_in_think = false;
            } else if (stochastic) {
                const auto ts = Clock::now();
                if (compact) {
                    const SparseDist p = I.read_top32(0, sp);
                    nx = sampled_draft ? sample_sparse(p, rng).first : sample_from_dist(p, rng);
                } else {
                    const CandidateDist p = build_distribution(last_logits(), kVocab, sp);
                    nx = sampled_draft ? draw_distribution(p, distribution_mass(p), rng).id : sample_from_dist(p, rng);
                }
                st.sampling_ms += ms(ts, Clock::now());
            }
            if (budgeted) budget.observe(nx);
            if (out_tokens) out_tokens->push_back(nx);
            ++total_emitted;
            ++st.tokens_emitted;
            cur = nx;
            if (on_token && !on_token(nx)) stop = true;
            if (stop_on_eos && is_eos_token(nx)) stop = true;
            continue;
        }

        const uint32_t d_mtp = std::min(cur_k, max_prop);
        uint32_t d_use = use_df ? choose_df_k(max_prop) : d_mtp;
        bool use_samd = false;
        uint32_t samd_match_len = 0;
        int32_t samd_buf[kMaxK]{};
        if (samd_on && max_prop >= 2u && (use_df || I.mtp_catchup_toks.size() < 256u)) {
            const auto match = I.lookup.match();
            const uint32_t samd_cap = std::min(samd_max_k, max_prop);
            const uint32_t np =
                (match.length >= samd_min_len) ? I.lookup.copy_proposals(samd_buf, samd_cap) : 0u;
            if (np >= 2u) {
                const double base_rate = use_df ? eval_df_rate(d_use) : eval_mtp_rate(d_mtp);
                uint32_t best_sk = 0;
                double best_srate = -1.0;
                const double rb_pen = (I.pending_rb_a != 0u) ? 0.45 : 0.0;
                for (uint32_t k = 2u; k <= np; ++k) {
                    const double ea = I.lookup_acc.expected_emitted(match.length, k);
                    const double r = ea / std::max(1.0, est_ver_ms(k) + rb_pen);
                    if (r > best_srate) {
                        best_srate = r;
                        best_sk = k;
                    }
                }
                if (best_sk > 0u && best_srate > base_rate * 1.04) {
                    use_samd = true;
                    d_use = best_sk;
                    samd_match_len = match.length;
                }
            }
        }
        const uint32_t P = I.pos;
        uint32_t M = d_use + 1u;

        // ---- (a) draft: SAMD prompt-lookup (0 ms GPU) or rollback/catch-up + DFlash2 / MTP ----
        const auto t0 = Clock::now();
        int32_t* dt = static_cast<int32_t*>(I.draft_toks.data());
        dt[0] = cur;
        SparseDist sparse_q[kMaxK];
        CandidateDist full_q[kMaxK];
        const bool round_sampled = sampled_draft && !use_samd;
        const bool gpu_sampled = round_sampled && compact;
        const size_t catchup_before = I.mtp_catchup_toks.size();
        const uint64_t dbase = A(I.draft_toks);
        if (use_samd) {
            if (!use_df) std::memcpy(saved_last_h.data(), I.last_h_main.data(), static_cast<size_t>(kHyper) * 4);
            for (uint32_t k = 0; k < d_use; ++k) dt[k + 1] = samd_buf[k];
            if (I.pending_rb_a != 0u && !I.flush_pending_rb(err)) return false;
            if (use_df && I.pending_df_a != 0u && !I.flush_pending_df(err)) return false;
        } else if (use_df) {
            if (!I.mtp_batch.begin(&e)) return bad("dflash mtp_batch.begin: " + e);
            bool enc_ok = true;
            if (I.pending_rb_a != 0u) {
                I.ok = true;
                I.enc_err.clear();
                I.enc_rb_batch(I.mtp_batch, I.pending_rb_a, I.pending_rb_in_s, I.pending_rb_ple_in);
                I.pending_rb_a = 0;
                if (I.ok) I.mtp_batch.barrier();
                else { enc_ok = false; e = I.enc_err; }
            }
            const uint32_t prev_df_ctx = I.dflash.ctx_len();
            if (enc_ok && I.pending_df_a != 0u) {
                enc_ok = I.dflash.encode_context(I.mtp_batch, I.pending_df_start, I.pending_df_a,
                                                 A(I.dflash_stage, I.pending_df_stage_off), &e);
                if (enc_ok) I.mtp_batch.barrier();
            }
            float gpu_u[kMaxK]{};
            if (round_sampled && gpu_sampled) {
                std::uniform_real_distribution<double> uni01(0.0, 1.0);
                for (uint32_t k = 0; k < d_use; ++k) {
                    const float u = static_cast<float>(uni01(rng));
                    gpu_u[k] = u < 1.0f ? u : std::nextafter(1.0f, 0.0f);
                }
            }
            const DraftLmView dlv = I.mtp.draft_lm_view();
            if (enc_ok) {
                enc_ok = I.dflash.encode_draft(I.mtp_batch, d_use, cur, P, &dlv, dbase,
                                               round_sampled ? &sp : nullptr, gpu_u, &e);
            }
            std::string ge;
            const bool gpu_ok = I.mtp_batch.end_and_wait(nullptr, &ge);
            if (!enc_ok || !gpu_ok) {
                I.dflash.set_ctx_len(prev_df_ctx);
                return bad(enc_ok ? ("dflash draft GPU: " + ge) : ("dflash draft encode: " + e));
            }
            I.pending_df_a = 0;
            I.pending_df_stage_off = 0;
            if (df_adapt == 2 && d_use > 1u && (!round_sampled || gpu_sampled) && I.dflash.has_selector()) {
                float q_pos[kMaxK]{};
                if (I.dflash.read_draft_probs(d_use, dt + 1, q_pos, df_adapt_tau)) {
                    uint32_t best_k = 1u;
                    double best_rate = -1.0;
                    double ea = 1.0;
                    double prod = 1.0;
                    for (uint32_t k = 1u; k <= d_use; ++k) {
                        prod *= static_cast<double>(q_pos[k - 1u]);
                        ea += prod;
                        const double c = est_ver_ms(k) + df_ms_large_ewma;
                        const double r = ea / std::max(1.0, c);
                        if (r > best_rate) {
                            best_rate = r;
                            best_k = k;
                        }
                    }
                    d_use = best_k;
                    M = d_use + 1u;
                }
            }
            if (round_sampled) {
                const auto ts = Clock::now();
                if (gpu_sampled) {
                    for (uint32_t k = 0; k < d_use; ++k) sparse_q[k] = I.dflash.read_saved_sparse(k, sp);
                } else {
                    for (uint32_t k = 0; k < d_use; ++k) {
                        full_q[k] = I.dflash.read_full_distribution(k, dlv.N, dlv.remap_cut, dlv.spec_base, sp);
                        dt[k + 1] = draw_distribution(full_q[k], distribution_mass(full_q[k]), rng).id;
                    }
                }
                st.sampling_ms += ms(ts, Clock::now());
            }
        } else {
            if (I.mtp_catchup_toks.size() > kCatchupStageRows) {
                if (!I.flush_mtp_catchup(err, kCatchupStageRows)) return false;
            }
            if (!I.mtp_batch.begin(&e)) return bad("mtp_batch.begin: " + e);
            bool enc_ok = true;
            if (I.pending_rb_a != 0u) {
                // Previous round's GDN/PLE rollback; MTP kernels touch none of its buffers, but keep a barrier.
                I.ok = true;
                I.enc_err.clear();
                I.enc_rb_batch(I.mtp_batch, I.pending_rb_a, I.pending_rb_in_s, I.pending_rb_ple_in);
                I.pending_rb_a = 0;
                if (I.ok) {
                    I.mtp_batch.barrier();
                } else {
                    enc_ok = false;
                    e = I.enc_err;
                }
            }
            if (!I.mtp_catchup_toks.empty()) {
                const uint32_t n_c = static_cast<uint32_t>(I.mtp_catchup_toks.size());
                std::memcpy(I.prev_h_main.data(), I.mtp_catchup_h.data(), static_cast<size_t>(n_c) * kHyper * 4);
                std::memcpy(I.prev_acc_toks.data(), I.mtp_catchup_toks.data(), static_cast<size_t>(n_c) * 4);
                I.mtp_catchup_h.clear();
                I.mtp_catchup_toks.clear();
                I.mtp.set_offset(P - 1u - n_c);
                if (enc_ok) {
                    enc_ok = I.mtp.encode_step(I.mtp_batch, n_c, A(I.prev_h_main), A(I.prev_acc_toks),
                                               A(I.scratch_mtp_h), false, 0, &e);
                    I.mtp_batch.barrier();
                }
            } else {
                I.mtp.set_offset(P - 1u);
            }
            const uint64_t dbase_mtp = A(I.draft_toks);
            std::string ge;
            auto finish_draft = [&]() {
                const bool gpu_ok = I.mtp_batch.end_and_wait(nullptr, &ge);
                if (!enc_ok) return bad("mtp draft encode: " + e);
                if (!gpu_ok) return bad("mtp draft GPU: " + ge);
                return true;
            };
            float gpu_u[kMaxK]{};
            if (gpu_sampled) {
                std::uniform_real_distribution<double> uni01(0.0, 1.0);
                for (uint32_t k = 0; k < d_use; ++k) {
                    const float u = static_cast<float>(uni01(rng));
                    gpu_u[k] = u < 1.0f ? u : std::nextafter(1.0f, 0.0f);
                }
            }
            for (uint32_t k = 0; k < d_use && enc_ok; ++k) {
                const uint64_t hin = (k == 0) ? A(I.last_h_main) : A(I.mtp_h_chain[k - 1]);
                if (!round_sampled) {
                    enc_ok = I.mtp.encode_step(I.mtp_batch, 1, hin, dbase_mtp + 4ull * k, A(I.mtp_h_chain[k]), true,
                                               dbase_mtp + 4ull * (k + 1), &e);
                    if (k + 1 < d_use) I.mtp_batch.barrier();
                    continue;
                }
                if (gpu_sampled) {
                    enc_ok = I.mtp.encode_step_sampled_gpu(I.mtp_batch, hin, dbase_mtp + 4ull * k, A(I.mtp_h_chain[k]),
                                                           dbase_mtp + 4ull * (k + 1), k, sp, gpu_u[k], &e);
                    continue;
                }
                enc_ok =
                    I.mtp.encode_step(I.mtp_batch, 1, hin, dbase_mtp + 4ull * k, A(I.mtp_h_chain[k]), draft_output, 0, &e);
                if (!finish_draft()) return false;
                // The next draft consumes this sampled ID, so proposals are conditional on the actual prefix.
                const auto ts = Clock::now();
                full_q[k] = I.mtp.read_full_distribution(sp);
                dt[k + 1] = draw_distribution(full_q[k], distribution_mass(full_q[k]), rng).id;
                st.sampling_ms += ms(ts, Clock::now());
                if (k + 1 < d_use && !I.mtp_batch.begin(&e)) return bad("mtp_batch.begin: " + e);
            }
            if ((!round_sampled || gpu_sampled || !enc_ok) && !finish_draft()) return false;
            if (gpu_sampled) {
                const auto ts = Clock::now();
                for (uint32_t k = 0; k < d_use; ++k) sparse_q[k] = I.mtp.read_saved_sparse(k, sp);
                st.sampling_ms += ms(ts, Clock::now());
            }
        }
        int32_t d[kMaxM] = {};
        std::memcpy(d, dt, static_cast<size_t>(M) * 4);
        const auto t1 = Clock::now();
        const double draft_ms_cur = ms(t0, t1);
        st.draft_ms += draft_ms_cur;

        // ---- (b) verify: fused M = d_use + 1, slots/pos not committed ----
        if (!I.run_chunk_ex(d, M, false, nullptr, nullptr, err, true, true, false, 0, nullptr, 0.0, verify_output,
                            true))
            return false;
        const auto t2 = Clock::now();
        const double verify_ms_cur = ms(t1, t2);
        st.verify_ms += verify_ms_cur;

        // ---- (c) accept / emit / deferred rollback ----
        // Row i consumes d[i] and predicts the *next* token. Preview only the path
        // where preceding drafts match. An earlier rejection ends that path; otherwise
        // force the bonus at force_row and commit only d[0..force_row] via normal rollback.
        uint32_t force_row = budgeted ? budget.preview_force_row(d, M, remaining) : M;
        uint32_t a = 1;
        int32_t emitted_tok[kMaxM]{};
        if (!stochastic) {
            std::memcpy(emitted_tok, I.verify_out_ids.data(), static_cast<size_t>(M) * 4);
            while (a < M && a <= force_row && emitted_tok[a - 1] == d[a]) ++a;
        } else {
            auto verify = [&](auto build_p, const auto& proposals, auto draw, auto residual) {
                std::uniform_real_distribution<double> uni(0.0, 1.0);
                for (uint32_t i = 0; i < std::min(d_use, force_row); ++i) {
                    const auto p = build_p(i);
                    const int32_t id = d[i + 1];
                    const float p_d = p.prob_of(id);
                    const double alpha = round_sampled ? speculative_alpha(p, proposals[i], id) : p_d;
                    if (uni(rng) < alpha) {
                        emitted_tok[i] = id;
                    } else {
                        emitted_tok[i] = round_sampled ? residual(p, proposals[i]) : sample_residual(p, id, p_d, rng);
                        return i + 1;
                    }
                }
                if (force_row < M) return force_row + 1u;
                const auto bonus = build_p(d_use);
                emitted_tok[d_use] = round_sampled ? draw(bonus) : sample_from_dist(bonus, rng);
                return M;
            };
            const auto ts = Clock::now();
            if (compact) {
                a = verify([&](uint32_t row) { return I.read_top32(row, sp); }, sparse_q,
                           [&](const SparseDist& p) { return sample_sparse(p, rng).first; },
                           [&](const SparseDist& p, const SparseDist& q) { return sample_residual_sparse(p, q, rng); });
            } else {
                const float* lg = static_cast<const float*>(I.logits.data());
                a = verify([&](uint32_t row) { return build_distribution(lg + size_t(row) * kVocab, kVocab, sp); },
                           full_q, [&](const CandidateDist& p) { return draw_distribution(p, distribution_mass(p), rng).id; },
                           [&](const CandidateDist& p, const CandidateDist& q) {
                               return sample_residual_full(p, q, kVocab, rng);
                           });
            }
            st.sampling_ms += ms(ts, Clock::now());
        }
        uint32_t emitted = 0;
        for (uint32_t i = 0; i < a; ++i) {
            if (total_emitted >= max_new_tokens) break;
            if (i == force_row) {
                emitted_tok[i] = TiktokenDecoder::kThinkCloseId;
                st.think_budget_forced = true;
            }
            if (budgeted) budget.observe(emitted_tok[i]);
            if (out_tokens) out_tokens->push_back(emitted_tok[i]);
            ++total_emitted;
            ++emitted;
            if (on_token && !on_token(emitted_tok[i])) {
                stop = true;
                break;
            }
            if (stop_on_eos && is_eos_token(emitted_tok[i])) {
                stop = true;
                break;
            }
        }
        if (budgeted) a = emitted;  // never commit past EOS or a cancelled callback
        if (a > 1u) {
            I.lookup.append(emitted_tok, a - 1u);
            I.mtp.observe_tokens(emitted_tok, a - 1u);
        }
        st.drafts_proposed += d_use;
        st.drafts_accepted += a - 1;
        st.rounds += 1;
        st.tokens_emitted += emitted;
        ver_scale = std::clamp(0.85 * ver_scale + 0.15 * (verify_ms_cur / base_ver[d_use]), 0.5, 2.5);
        if (use_samd) {
            ++st.lookup_rounds;
            st.lookup_proposed += d_use;
            st.lookup_accepted += a - 1u;
            I.lookup_acc.observe(samd_match_len, d_use, a - 1u);
        } else if (use_df) {
            ++df_rounds_cnt;
            const uint32_t tested = std::min(a, d_use);
            for (uint32_t j = 0; j < tested; ++j) {
                const double hit = (j < a - 1u) ? 1.0 : 0.0;
                p_df[j] = 0.85 * p_df[j] + 0.15 * hit;
            }
            if (a == M && d_use < dflash_k) {
                double tail = p_df[d_use - 1u];
                for (uint32_t j = d_use; j < dflash_k; ++j) {
                    tail *= 0.88;
                    p_df[j] = 0.85 * p_df[j] + 0.15 * tail;
                }
            }
            double& ew = (d_use <= 3u) ? df_ms_small_ewma : df_ms_large_ewma;
            ew = 0.85 * ew + 0.15 * draft_ms_cur;
        } else {
            ++mtp_rounds_cnt;
            const uint32_t tested = std::min(a, d_use);
            for (uint32_t j = 0; j < tested; ++j) {
                const double hit = (j < a - 1u) ? 1.0 : 0.0;
                p_step[j] = 0.90 * p_step[j] + 0.10 * hit;
            }
            if (catchup_before <= kMaxK && (!round_sampled || gpu_sampled)) {
                mtp_step_ms_ewma = 0.85 * mtp_step_ms_ewma + 0.15 * (draft_ms_cur / static_cast<double>(d_use));
            }
            if (adapt_mode == 1 && d_use == cur_k) {
                const uint32_t acc = a - 1u;
                if (acc == cur_k) cur_k = std::min(max_k, cur_k + 1u);
                else if (acc + 1u < cur_k) cur_k = std::max(min_k, std::max(acc + 1u, cur_k - 1u));
            } else if (adapt_mode == 2) {
                cur_k = choose_mtp_k(max_k);
            }
        }

        if (a < M) {
            // Full acceptance (a == M) needs no rollback: verify already wrote the correct out-slot state.
            // Otherwise replay the first `a` tokens; deferred into the next draft CB (slots recorded pre-toggle).
            I.pending_rb_a = a;
            I.pending_rb_in_s = I.cur_slot;
            I.pending_rb_ple_in = I.ple_slot;
        }
        I.cur_slot ^= 1u;
        I.ple_slot ^= 1u;
        I.pos += a;
        if (a == 1) {
            I.ple_hist[0] = I.ple_hist[1];
            I.ple_hist[1] = d[0];
        } else {
            I.ple_hist[0] = d[a - 2];
            I.ple_hist[1] = d[a - 1];
        }
        if (use_df) {
            I.pending_df_a = a;
            I.pending_df_start = P;
            I.pending_df_stage_off = 0u;
        } else {
            const float* ring = static_cast<const float*>(I.h_main_ring.data());
            std::memcpy(I.last_h_main.data(), ring + static_cast<size_t>(a - 1) * kHyper, static_cast<size_t>(kHyper) * 4);
            if (use_samd) {
                I.mtp_catchup_h.insert(I.mtp_catchup_h.end(), saved_last_h.begin(), saved_last_h.end());
                I.mtp_catchup_toks.push_back(d[0]);
            } else {
                I.mtp.set_offset(P);
            }
            if (a > 1u) {
                const uint32_t n_add = a - 1u;
                I.mtp_catchup_h.insert(I.mtp_catchup_h.end(), ring, ring + static_cast<size_t>(n_add) * kHyper);
                for (uint32_t i = 0; i < n_add; ++i) I.mtp_catchup_toks.push_back(emitted_tok[i]);
            }
        }
        cur = emitted_tok[a - 1];
        I.logits_row = a - 1;
        st.rollback_ms += ms(t2, Clock::now());

        if (deer_lambda > 0.0f && !stop && (deer_in_think || budgeted)) {
            bool saw_trig = (st.rounds == 1u && is_deer_trigger(d[0]));
            for (uint32_t i = 0; i < emitted; ++i) {
                observe_deer(emitted_tok[i]);
                if (deer_in_think && is_deer_trigger(emitted_tok[i])) saw_trig = true;
            }
            deer_cooldown = (deer_cooldown > emitted) ? (deer_cooldown - emitted) : 0u;
            if (deer_in_think && !budget.due(max_new_tokens - total_emitted) && saw_trig &&
                think_tok_cnt >= deer_min_think && deer_cooldown == 0u &&
                total_emitted + 4u < max_new_tokens && I.pos + deer_trial_n + 6u < I.max_seq && !stochastic) {
                const auto t_deer0 = Clock::now();
                if (!I.flush_pending_rb(err) || !I.flush_pending_df(err) || !I.flush_mtp_catchup(err)) return false;
                // Transactional state snapshot for bit-exact DEER v2 rollback (~69 MB memcpy in RAM, ~1 ms).
                const uint32_t snap_pos = I.pos;
                const uint32_t snap_cur_slot = I.cur_slot;
                const uint32_t snap_ple_slot = I.ple_slot;
                const int64_t snap_ple_hist[2] = {I.ple_hist[0], I.ple_hist[1]};
                const int32_t snap_last_tok = I.last_tok;
                const uint32_t snap_logits_row = I.logits_row;
                const int32_t snap_cur = cur;
                const size_t snap_lookup_sz = I.lookup.size();
                const MtpHead::VocabMonitorState snap_vocab = I.mtp.save_vocab_monitor();
                std::vector<float> snap_logits(kVocab);
                std::memcpy(snap_logits.data(),
                            static_cast<const float*>(I.logits.data()) + static_cast<size_t>(snap_logits_row) * kVocab,
                            static_cast<size_t>(kVocab) * 4u);
                std::vector<float> snap_last_h(kHyper);
                std::memcpy(snap_last_h.data(), I.last_h_main.data(), static_cast<size_t>(kHyper) * 4u);
                std::vector<float> snap_ple_conv(static_cast<size_t>(kPleState) * kHyper);
                std::memcpy(snap_ple_conv.data(), I.ple_conv[snap_ple_slot].data(), snap_ple_conv.size() * 4u);
                std::vector<std::vector<float>> snap_conv(kLayers), snap_rec(kLayers);
                for (uint32_t l = 0; l < kLayers; ++l) {
                    if (I.layers[l].is_qsa) continue;
                    snap_conv[l].resize(3ull * kConvDim);
                    snap_rec[l].resize(static_cast<size_t>(kHv) * kDk * kDk);
                    std::memcpy(snap_conv[l].data(), I.layers[l].conv[snap_cur_slot].data(), snap_conv[l].size() * 4u);
                    std::memcpy(snap_rec[l].data(), I.layers[l].rec[snap_cur_slot].data(), snap_rec[l].size() * 4u);
                }
                uint32_t snap_df_ctx = 0;
                std::vector<uint16_t> snap_df_kc, snap_df_vc;
                if (use_df && !I.dflash.save_state(&snap_df_ctx, &snap_df_kc, &snap_df_vc, err)) return false;
                MtpStateSnapshot snap_mtp;
                if (!use_df && !I.mtp.save_state(&snap_mtp, err)) return false;

                auto top32_row_argmax_prob = [&](uint32_t row, int32_t* out_id, float* out_p) {
                    const TopKItem* it = static_cast<const TopKItem*>(I.top32_out.data()) + static_cast<size_t>(row) * kTop32;
                    const int32_t best_id = (it[0].idx == UINT32_MAX) ? 0 : static_cast<int32_t>(it[0].idx);
                    const float mx = it[0].val;
                    double sum = 0.0;
                    for (uint32_t j = 0; j < kTop32; ++j) {
                        if (it[j].idx == UINT32_MAX) break;
                        sum += std::exp(static_cast<double>(it[j].val - mx));
                    }
                    *out_id = best_id;
                    *out_p = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                };

                ++st.deer_probes;
                int32_t trial_toks[32]{};
                float trial_p[32]{};
                uint32_t m_trial = 0;
                uint32_t info_cnt = 0;
                double log_sum = 0.0;
                float min_info_p = 1.0f;
                bool aborted = false;
                bool code_abstained = false;
                bool hit_eos = false;

                auto score_trial_tok = [&](int32_t tk, float mp) {
                    trial_toks[m_trial] = tk;
                    trial_p[m_trial] = mp;
                    ++m_trial;
                    const uint8_t fl = deer_flag_of(tk);
                    // A probe that reopens thinking must go through budgeted verification instead.
                    if (budgeted && tk == TiktokenDecoder::kThinkOpenId) { aborted = true; return; }
                    if ((fl & kDeerCodeAbstain) && !deer_allow_code) {
                        code_abstained = true;
                        aborted = true;
                        return;
                    }
                    if (is_eos_token(tk)) {
                        hit_eos = true;
                        return;
                    }
                    if (!(fl & kDeerSkipScaffold)) {
                        ++info_cnt;
                        log_sum += std::log(static_cast<double>(std::max(1e-6f, mp)));
                        if (mp < min_info_p) min_info_p = mp;
                        if (mp < deer_min_p) {
                            aborted = true;
                            return;
                        }
                        const uint32_t denom = std::max(info_cnt, deer_min_info);
                        if (std::exp(log_sum / static_cast<double>(denom)) < static_cast<double>(deer_lambda)) {
                            aborted = true;
                            return;
                        }
                    }
                };

                // Step 1: Single M=3 fused pass for {cur, </think>, \n\n} (~37 ms) -> first trial token + Top32 prob.
                const int32_t prefix3[3] = {cur, TiktokenDecoder::kThinkCloseId, 271};
                int32_t t0_tok = 0;
                if (!I.run_chunk_ex(prefix3, 3u, true, &t0_tok, nullptr, err, true, false, true, 0, nullptr, 0.0,
                                    VerifyOutput::Top32, true))
                    return false;
                float t0_p = 0.0f;
                top32_row_argmax_prob(0u, &t0_tok, &t0_p);
                score_trial_tok(t0_tok, t0_p);

                uint32_t deer_pending_rb = 0u, deer_rb_in_s = 0u, deer_rb_ple_in = 0u;
                uint32_t deer_pending_ctx = use_df ? 3u : 0u;
                uint32_t deer_ctx_start = snap_pos;
                uint32_t deer_last_logits_row = 0u;
                if (!use_df) {
                    const float* ring = static_cast<const float*>(I.h_main_ring.data());
                    std::memcpy(I.last_h_main.data(), ring + 2ull * kHyper, static_cast<size_t>(kHyper) * 4u);
                    // Align budgeted catch-up with the normal (previous hidden, current token)
                    // pairs while preserving legacy DEER draft behavior without a budget.
                    if (budgeted) I.mtp_catchup_h.insert(I.mtp_catchup_h.end(), snap_last_h.begin(), snap_last_h.end());
                    I.mtp_catchup_h.insert(I.mtp_catchup_h.end(), ring, ring + (budgeted ? 2ull : 3ull) * kHyper);
                    for (int32_t tk : prefix3) I.mtp_catchup_toks.push_back(tk);
                }

                int32_t feed = t0_tok;
                if (use_df) {
                    const DraftLmView dlv = I.mtp.draft_lm_view();
                    while (!aborted && !hit_eos && m_trial < deer_trial_n && info_cnt < deer_min_info &&
                           total_emitted + 2u + m_trial < max_new_tokens && I.pos + 8u < I.max_seq) {
                        const uint32_t rem_budget = static_cast<uint32_t>(
                            std::min<size_t>(deer_trial_n - m_trial, max_new_tokens - (total_emitted + 2u + m_trial)));
                        if (rem_budget == 0u) break;
                        const uint32_t df_k = std::min<uint32_t>(5u, rem_budget);  // M <= 6 (~44.5 ms)
                        std::string de;
                        if (!I.mtp_batch.begin(&de)) {
                            if (err) *err = "deer mtp_batch.begin: " + de;
                            return false;
                        }
                        bool enc_ok = true;
                        if (deer_pending_rb != 0u) {
                            I.ok = true;
                            I.enc_err.clear();
                            I.enc_rb_batch(I.mtp_batch, deer_pending_rb, deer_rb_in_s, deer_rb_ple_in);
                            deer_pending_rb = 0u;
                            if (I.ok) I.mtp_batch.barrier();
                            else { enc_ok = false; de = I.enc_err; }
                        }
                        if (enc_ok && deer_pending_ctx != 0u) {
                            enc_ok = I.dflash.encode_context(I.mtp_batch, deer_ctx_start, deer_pending_ctx,
                                                             A(I.dflash_stage), &de);
                            if (enc_ok) I.mtp_batch.barrier();
                            deer_pending_ctx = 0u;
                        }
                        if (enc_ok) {
                            enc_ok = I.dflash.encode_draft(I.mtp_batch, df_k, feed, I.pos, &dlv, A(I.draft_toks),
                                                           nullptr, nullptr, &de);
                        }
                        std::string ge;
                        const bool gpu_ok = I.mtp_batch.end_and_wait(nullptr, &ge);
                        if (!enc_ok || !gpu_ok) {
                            if (err) *err = enc_ok ? ("deer dflash GPU: " + ge) : ("deer dflash encode: " + de);
                            return false;
                        }
                        int32_t d_tr[kMaxM]{};
                        d_tr[0] = feed;
                        std::memcpy(d_tr + 1, static_cast<const int32_t*>(I.draft_toks.data()) + 1,
                                    static_cast<size_t>(df_k) * 4u);
                        const uint32_t P_tr = I.pos;
                        const uint32_t M_tr = df_k + 1u;
                        if (!I.run_chunk_ex(d_tr, M_tr, false, nullptr, nullptr, err, true, true, false, 0, nullptr,
                                            0.0, VerifyOutput::Top32, true))
                            return false;
                        int32_t top_id[kMaxM]{};
                        float top_p[kMaxM]{};
                        for (uint32_t i = 0; i < M_tr; ++i) top32_row_argmax_prob(i, &top_id[i], &top_p[i]);
                        uint32_t a_tr = 1u;
                        while (a_tr < M_tr && top_id[a_tr - 1u] == d_tr[a_tr]) ++a_tr;
                        uint32_t take = std::min(a_tr, rem_budget);
                        uint32_t consumed = 0u;
                        for (uint32_t i = 0; i < take; ++i) {
                            score_trial_tok(top_id[i], top_p[i]);
                            ++consumed;
                            if (aborted || hit_eos || info_cnt >= deer_min_info) break;
                        }
                        if (consumed < M_tr) {
                            deer_pending_rb = consumed;
                            deer_rb_in_s = I.cur_slot;
                            deer_rb_ple_in = I.ple_slot;
                        } else {
                            deer_pending_rb = 0u;
                        }
                        I.cur_slot ^= 1u;
                        I.ple_slot ^= 1u;
                        I.pos += consumed;
                        if (consumed == 1u) {
                            I.ple_hist[0] = I.ple_hist[1];
                            I.ple_hist[1] = d_tr[0];
                        } else {
                            I.ple_hist[0] = d_tr[consumed - 2u];
                            I.ple_hist[1] = d_tr[consumed - 1u];
                        }
                        deer_pending_ctx = consumed;
                        deer_ctx_start = P_tr;
                        deer_last_logits_row = consumed - 1u;
                        feed = top_id[consumed - 1u];
                    }
                } else {
                    while (!aborted && !hit_eos && m_trial < deer_trial_n && info_cnt < deer_min_info &&
                           total_emitted + 2u + m_trial < max_new_tokens && I.pos + 2u < I.max_seq) {
                        int32_t nx = 0;
                        if (!I.run_chunk_ex(&feed, 1u, true, &nx, nullptr, err, true, false, true, 0, nullptr, 0.0,
                                            VerifyOutput::Top32, true))
                            return false;
                        const float* ring = static_cast<const float*>(I.h_main_ring.data());
                        const float* prev = budgeted ? static_cast<const float*>(I.last_h_main.data()) : ring;
                        I.mtp_catchup_h.insert(I.mtp_catchup_h.end(), prev, prev + kHyper);
                        std::memcpy(I.last_h_main.data(), ring, static_cast<size_t>(kHyper) * 4u);
                        I.mtp_catchup_toks.push_back(feed);
                        float mp = 0.0f;
                        top32_row_argmax_prob(0u, &nx, &mp);
                        score_trial_tok(nx, mp);
                        feed = nx;
                    }
                }

                const bool enough_info = (info_cnt >= deer_min_info) || (hit_eos && info_cnt >= 2u);
                const float conf = (info_cnt > 0u) ? static_cast<float>(std::exp(log_sum / static_cast<double>(info_cnt))) : 0.0f;
                const bool accept = !aborted && enough_info && (conf >= deer_lambda) && (min_info_p >= deer_min_p) && (m_trial > 0u);
                const double probe_ms = ms(t_deer0, Clock::now());
                st.deer_ms += probe_ms;
                if (deer_verbose) {
                    std::fprintf(stderr, "DEER[v2] pos=%u think=%u m=%u info=%u gmean=%.4f minp=%.4f thresh=%.4f ms=%.1f %s%s\n",
                                 snap_pos, think_tok_cnt, m_trial, info_cnt, conf, min_info_p, deer_lambda, probe_ms,
                                 accept ? "ACCEPT" : "REJECT", code_abstained ? "(code-guard)" : "");
                }
                if (accept) {
                    ++st.deer_exits;
                    deer_in_think = false;
                    if (budgeted) budget.observe(TiktokenDecoder::kThinkCloseId);
                    const int32_t prefix_seq[2] = {TiktokenDecoder::kThinkCloseId, 271};
                    I.lookup.append_one(snap_cur);
                    if (budgeted) I.mtp.observe_tokens(&snap_cur, 1);
                    I.lookup.append(prefix_seq, 2);
                    I.mtp.observe_tokens(prefix_seq, 2);
                    if (m_trial > 1u) {
                        I.lookup.append(trial_toks, m_trial - 1u);
                        I.mtp.observe_tokens(trial_toks, m_trial - 1u);
                    }
                    for (int32_t tk : prefix_seq) {
                        if (total_emitted >= max_new_tokens) { stop = true; break; }
                        if (out_tokens) out_tokens->push_back(tk);
                        ++total_emitted;
                        ++st.tokens_emitted;
                        if (on_token && !on_token(tk)) { stop = true; break; }
                    }
                    for (uint32_t ti = 0; ti < m_trial && !stop; ++ti) {
                        if (total_emitted >= max_new_tokens) { stop = true; break; }
                        const int32_t tk = trial_toks[ti];
                        if (out_tokens) out_tokens->push_back(tk);
                        ++total_emitted;
                        ++st.tokens_emitted;
                        if (on_token && !on_token(tk)) { stop = true; break; }
                        if (stop_on_eos && is_eos_token(tk)) { stop = true; break; }
                    }
                    cur = trial_toks[m_trial - 1u];
                    I.logits_row = deer_last_logits_row;
                    if (use_df) {
                        I.pending_rb_a = deer_pending_rb;
                        I.pending_rb_in_s = deer_rb_in_s;
                        I.pending_rb_ple_in = deer_rb_ple_in;
                        I.pending_df_a = deer_pending_ctx;
                        I.pending_df_start = deer_ctx_start;
                        I.pending_df_stage_off = 0u;
                    } else if (!I.flush_mtp_catchup(err)) {
                        return false;
                    }
                } else {
                    I.pending_rb_a = 0;
                    I.pending_df_a = 0;
                    I.pending_df_stage_off = 0;
                    I.pos = snap_pos;
                    I.cur_slot = snap_cur_slot;
                    I.ple_slot = snap_ple_slot;
                    I.ple_hist[0] = snap_ple_hist[0];
                    I.ple_hist[1] = snap_ple_hist[1];
                    I.last_tok = snap_last_tok;
                    I.logits_row = snap_logits_row;
                    cur = snap_cur;
                    std::memcpy(static_cast<float*>(I.logits.data()) + static_cast<size_t>(snap_logits_row) * kVocab,
                                snap_logits.data(), static_cast<size_t>(kVocab) * 4u);
                    std::memcpy(I.last_h_main.data(), snap_last_h.data(), static_cast<size_t>(kHyper) * 4u);
                    std::memcpy(I.ple_conv[snap_ple_slot].data(), snap_ple_conv.data(), snap_ple_conv.size() * 4u);
                    for (uint32_t l = 0; l < kLayers; ++l) {
                        if (I.layers[l].is_qsa) continue;
                        std::memcpy(I.layers[l].conv[snap_cur_slot].data(), snap_conv[l].data(), snap_conv[l].size() * 4u);
                        std::memcpy(I.layers[l].rec[snap_cur_slot].data(), snap_rec[l].data(), snap_rec[l].size() * 4u);
                    }
                    if (use_df && !I.dflash.restore_state(snap_df_ctx, snap_df_kc, snap_df_vc, err)) return false;
                    if (!use_df) {
                        I.mtp_catchup_h.clear();
                        I.mtp_catchup_toks.clear();
                        if (!I.mtp.restore_state(snap_mtp, err)) return false;
                    }
                    I.lookup.rewind(snap_lookup_sz);
                    I.mtp.restore_vocab_monitor(snap_vocab);
                    deer_cooldown = code_abstained ? 100000u : deer_cooldown_cfg;
                }
            }
        }
    }
    if (!I.flush_pending_rb(err)) return false;
    if (!I.flush_pending_df(err)) return false;
    if (!I.flush_mtp_catchup(err)) return false;
    st.vocab_switches = I.mtp.vocab_switches();
    st.active_draft_vocab = I.mtp.active_draft_vocab();
    st.total_ms = ms(tstart, Clock::now());
    if (stats) *stats = st;
    return true;
}

bool Qwen4Engine::decode_speculative(int32_t first_token, uint32_t max_new_tokens, std::vector<int32_t>* out_tokens,
                                     SpecStats* stats, std::string* err, bool stop_on_eos) {
    if (!out_tokens) {
        if (err) *err = "decode_speculative: out_tokens is null";
        return false;
    }
    SamplingParams greedy;
    std::mt19937_64 dummy_rng(0);
    return decode_speculative_ex(first_token, max_new_tokens, greedy, dummy_rng, out_tokens, stats, err, stop_on_eos,
                                 nullptr);
}

void Qwen4Engine::set_deer_token_flags(std::vector<uint8_t> flags) {
    p_->deer_token_flags = std::move(flags);
}

bool Qwen4Engine::profile_b4(const int32_t* prompt_ids, size_t len, std::string* report, std::string* err) {
    Impl& I = *p_;
    using Clock = std::chrono::steady_clock;
    auto ms_of = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    if (!I.flush_pending_rb(err)) return false;
    reset_cache();
    int32_t first = 0;
    if (!prefill_with_mtp(prompt_ids, len, &first, nullptr, err)) return false;

    std::string e;
    const uint32_t saved_pos = I.pos;
    const uint32_t saved_mtp_off = I.mtp.offset();
    const uint32_t saved_cur_slot = I.cur_slot;
    const uint32_t saved_ple_slot = I.ple_slot;
    const int32_t saved_last_tok = I.last_tok;
    const uint32_t saved_logits_row = I.logits_row;
    const int64_t saved_ple_hist[2] = {I.ple_hist[0], I.ple_hist[1]};
    auto restore_state = [&]() {
        I.pos = saved_pos;
        I.cur_slot = saved_cur_slot;
        I.ple_slot = saved_ple_slot;
        I.last_tok = saved_last_tok;
        I.logits_row = saved_logits_row;
        std::memcpy(I.ple_hist, saved_ple_hist, sizeof(saved_ple_hist));
        I.mtp.set_offset(saved_mtp_off);
    };

    const char* pme = std::getenv("QWEN4_PROF_M");
    const uint32_t PM = static_cast<uint32_t>(std::clamp((pme && pme[0]) ? std::atoi(pme) : 4, 1, 16));
    const uint32_t PUM = 8u * PM;
    const bool pw8 = PM > 6u && PM <= kMaxM;
    const bool pw6 = PM > 4u && PM <= 6u;
    const uint32_t n_draft = std::max<uint32_t>(3u, PM - 1u);  // >=3 for mtp3 catchup; PM-1 for real tokens d[0..PM-1]

    int32_t* dt = static_cast<int32_t*>(I.draft_toks.data());
    dt[0] = first;
    // Generate real chained MTP draft tokens up to n_draft (ping-pong mtp_h_chain slots safely).
    if (!I.mtp_batch.begin(&e)) { if (err) *err = e; return false; }
    const uint64_t dbase = A(I.draft_toks);
    bool ok = true;
    for (uint32_t k = 0; k < n_draft && ok; ++k) {
        const uint64_t hin_k = (k == 0u) ? A(I.last_h_main) : A(I.mtp_h_chain[(k - 1u) % kMaxK]);
        const uint64_t hout_k = A(I.mtp_h_chain[k % kMaxK]);
        ok = I.mtp.encode_step(I.mtp_batch, 1, hin_k, dbase + 4ull * k, hout_k, true, dbase + 4ull * (k + 1u), &e);
        if (k + 1u < n_draft) I.mtp_batch.barrier();
    }
    if (!I.mtp_batch.end_and_wait(nullptr, &e) || !ok) { if (err) *err = e; return false; }
    int32_t d[16] = {};
    for (uint32_t m = 0; m < 16u; ++m) d[m] = dt[std::min(m, n_draft)];

    // Temp buffers for PM > kMaxM (e.g. M=8) so normal inference buffers stay compact.
    GpuBuffer act_tmp, routed_tmp, logits_tmp, pv_tmp, pi_tmp, vo_tmp;
    if (PM > kMaxM) {
        act_tmp = I.ctx.alloc_buffer(64ull * PM * 512u * 4u);
        routed_tmp = I.ctx.alloc_buffer(64ull * PM * kHid * 4u);
        logits_tmp = I.ctx.alloc_buffer(static_cast<size_t>(PM) * kVocab * 4u);
        pv_tmp = I.ctx.alloc_buffer(static_cast<size_t>(PM) * 256u * 4u);
        pi_tmp = I.ctx.alloc_buffer(static_cast<size_t>(PM) * 256u * 4u);
        vo_tmp = I.ctx.alloc_buffer(static_cast<size_t>(PM) * 4u);
        if (!act_tmp.ok() || !routed_tmp.ok() || !logits_tmp.ok() || !pv_tmp.ok() || !pi_tmp.ok() || !vo_tmp.ok()) {
            if (err) *err = "profile_b4: temp M=8 buffer alloc failed";
            return false;
        }
    }

    // Calibrate empty CB overhead.
    double cb_empty_ms = 0.0;
    for (int i = 0; i < 20; ++i) {
        const auto a = Clock::now();
        if (!I.batch.begin(&e) || !I.batch.end_and_wait(nullptr, &e)) { if (err) *err = e; return false; }
        if (i >= 5) cb_empty_ms += ms_of(a, Clock::now());
    }
    cb_empty_ms /= 15.0;

    // Time M=1 decode_one, full M=PM single-CB verify/pass, MTP M=1 w/ and w/o argmax, and MTP M=3 catchup.
    const char* pnf = std::getenv("QWEN4_PROF_NO_FUSED");
    const bool no_fused = (pnf && pnf[0] && std::atoi(pnf) != 0);
    const bool use_fused_subs = (PM >= 2u && PM <= kMaxM) && !no_fused;
    struct BoolGuard {
        bool& ref;
        bool saved;
        ~BoolGuard() { ref = saved; }
    } m8_guard{I.qmm_m8_gemm, I.qmm_m8_gemm};
    if (no_fused) I.qmm_m8_gemm = false;

    double b3_m1_ms = 0.0, b4_ver_ms = 0.0, mtp1_full_ms = 0.0, mtp1_nolm_ms = 0.0, mtp3_ms = 0.0;
    for (int it = 0; it < 6; ++it) {
        restore_state();
        const auto t0 = Clock::now();
        if (!I.run_chunk_ex(d, 1, true, &first, nullptr, err, false, false, false, 0, nullptr, 0.0,
                            VerifyOutput::Argmax, true))
            return false;
        const auto t1 = Clock::now();
        restore_state();
        if (PM == 1u) {
            if (!I.run_chunk_ex(d, 1, true, &first, nullptr, err, false, false, false, 0, nullptr, 0.0,
                                VerifyOutput::Argmax, true))
                return false;
        } else if (PM <= kMaxM) {
            if (!I.run_chunk_ex(d, PM, !use_fused_subs, !use_fused_subs ? &first : nullptr, nullptr, err,
                                use_fused_subs, use_fused_subs, false, 0, nullptr, 0.0, VerifyOutput::Argmax,
                                use_fused_subs))
                return false;
        } else {
            if (!I.run_chunk_ex(d, PM, false, nullptr, nullptr, err, false, false, false)) return false;
        }
        const auto t2 = Clock::now();
        I.mtp.set_offset(saved_mtp_off);
        if (!I.mtp_batch.begin(&e) ||
            !I.mtp.encode_step(I.mtp_batch, 1, A(I.last_h_main), dbase, A(I.mtp_h_chain[0]), true, dbase + 4, &e) ||
            !I.mtp_batch.end_and_wait(nullptr, &e)) { if (err) *err = e; return false; }
        const auto t3 = Clock::now();
        I.mtp.set_offset(saved_mtp_off);
        if (!I.mtp_batch.begin(&e) ||
            !I.mtp.encode_step(I.mtp_batch, 1, A(I.last_h_main), dbase, A(I.mtp_h_chain[0]), false, 0, &e) ||
            !I.mtp_batch.end_and_wait(nullptr, &e)) { if (err) *err = e; return false; }
        const auto t4 = Clock::now();
        I.mtp.set_offset(saved_mtp_off);
        if (!I.mtp_batch.begin(&e) ||
            !I.mtp.encode_step(I.mtp_batch, 3, A(I.h_main_ring), dbase, A(I.scratch_mtp_h), false, 0, &e) ||
            !I.mtp_batch.end_and_wait(nullptr, &e)) { if (err) *err = e; return false; }
        const auto t5 = Clock::now();
        if (it >= 1) {  // iteration 0 = warm-up; average the following 5 (DVFS stability)
            b3_m1_ms += ms_of(t0, t1);
            b4_ver_ms += ms_of(t1, t2);
            mtp1_full_ms += ms_of(t2, t3);
            mtp1_nolm_ms += ms_of(t3, t4);
            mtp3_ms += ms_of(t4, t5);
        }
    }
    b3_m1_ms /= 5.0; b4_ver_ms /= 5.0; mtp1_full_ms /= 5.0; mtp1_nolm_ms /= 5.0; mtp3_ms /= 5.0;

    // Capture REAL per-layer router unique counts / union weights inside a real 40-layer forward pass (zero sync inside loop).
    Impl::MoeProfCapture cap;
    cap.M = PM;
    cap.nuniq = I.ctx.alloc_buffer(kLayers * 4u);
    cap.uniq = I.ctx.alloc_buffer(kLayers * 64u * 4u);
    cap.unionw = I.ctx.alloc_buffer(kLayers * 64u * 8u * 4u);
    cap.pf_counts = I.ctx.alloc_buffer(kLayers * 256u * 4u);
    if (!cap.nuniq.ok() || !cap.uniq.ok() || !cap.unionw.ok() || !cap.pf_counts.ok()) {
        if (err) *err = "profile_b4: MoeProfCapture buffer alloc failed";
        return false;
    }
    std::memset(cap.nuniq.data(), 0, kLayers * 4u);
    std::memset(cap.uniq.data(), 0, kLayers * 64u * 4u);
    std::memset(cap.unionw.data(), 0, kLayers * 64u * 8u * 4u);
    std::memset(cap.pf_counts.data(), 0, kLayers * 256u * 4u);

    restore_state();
    I.prof_cap = &cap;
    I.prof_cap_layer = 0;
    const bool cap_ok = (PM == 1u)
        ? I.run_chunk_ex(d, 1u, true, &first, nullptr, err, false, false, false, 0, nullptr, 0.0,
                         VerifyOutput::Argmax, true)
        : (PM <= kMaxM)
            ? I.run_chunk_ex(d, PM, !use_fused_subs, !use_fused_subs ? &first : nullptr, nullptr, err,
                             use_fused_subs, use_fused_subs, false, 0, nullptr, 0.0, VerifyOutput::Argmax,
                             use_fused_subs)
            : I.run_chunk_ex(d, PM, false, nullptr, nullptr, err, false, false, false);
    I.prof_cap = nullptr;
    if (!cap_ok) return false;
    if (I.prof_cap_layer != kLayers) {
        if (err) *err = "profile_b4: expected 40 captured MoE layers, got " + std::to_string(I.prof_cap_layer);
        return false;
    }
    restore_state();

    std::vector<uint32_t> saved_nu(kLayers, 0);
    uint32_t sum_uniq = 0, sum_act_slots = 0, min_uniq = 256u, max_uniq = 0u;
    if (PM <= kMaxM) {
        const uint32_t* cap_nu = static_cast<const uint32_t*>(cap.nuniq.data());
        const float* cap_uw = static_cast<const float*>(cap.unionw.data());
        for (uint32_t l = 0; l < kLayers; ++l) {
            const uint32_t nu = cap_nu[l];
            saved_nu[l] = nu;
            sum_uniq += nu;
            min_uniq = std::min(min_uniq, nu);
            max_uniq = std::max(max_uniq, nu);
            const float* uw = cap_uw + static_cast<size_t>(l) * 64u * 8u;
            for (uint32_t u = 0; u < nu; ++u)
                for (uint32_t m = 0; m < PM; ++m)
                    if (uw[u * 8u + m] != 0.0f) ++sum_act_slots;
        }
    } else {
        const uint32_t* cnts = static_cast<const uint32_t*>(cap.pf_counts.data());
        for (uint32_t l = 0; l < kLayers; ++l) {
            uint32_t nu = 0;
            const uint32_t* row = cnts + static_cast<size_t>(l) * 256u;
            for (uint32_t ex = 0; ex < 256u; ++ex) {
                if (row[ex] > 0u) ++nu;
                sum_act_slots += row[ex];
            }
            saved_nu[l] = nu;
            sum_uniq += nu;
            min_uniq = std::min(min_uniq, nu);
            max_uniq = std::max(max_uniq, nu);
        }
    }

    // True single-CB per-subsystem timings (NO sync flushes inside the 40-layer loop!), warm average of 3 runs.
    double t_hc = 0, t_gdn_in = 0, t_gdn_kern = 0, t_gdn_out = 0, t_qsa = 0;
    double t_moe_r = 0, t_moe_gu = 0, t_moe_dn = 0, t_moe_pf = 0, t_ple = 0, t_ple_cpu = 0, t_lm4 = 0, t_lm1 = 0;
    double t_df_ctx1 = 0, t_df_ctx4 = 0, t_df_draft = 0, t_df_draft7 = 0;

    auto time_cb = [&](double* dst, auto fn) -> bool {
        for (int it = 0; it < 4; ++it) {
            I.ok = true;
            I.fused4 = use_fused_subs;
            if (!I.batch.begin(&e)) { if (err) *err = e; return false; }
            const auto t0 = Clock::now();
            fn();
            if (!I.batch.end_and_wait(nullptr, &e) || !I.ok) { if (err) *err = e.empty() ? I.enc_err : e; return false; }
            if (it >= 1) *dst += ms_of(t0, Clock::now());
        }
        *dst /= 3.0;
        return true;
    };

    // 1. All 81 HC blocks
    if (!time_cb(&t_hc, [&]() {
        const GpuBuffer* cur = &I.hyper_a; const GpuBuffer* next = &I.hyper_b;
        for (uint32_t l = 0; l < kLayers; ++l) {
            I.enc_hc(PM, I.layers[l].attn_hc, A(*cur), A(*next), l >= 2, true, A(I.mixed));
            I.enc_hc(PM, I.layers[l].mlp_hc, A(*cur), A(*next), true, true, A(I.mixed));
        }
        I.enc_hc(PM, I.mixer, A(*cur), A(*next), true, false, A(I.final_mixed));
    })) return false;

    // 2. All 30 GDN input QMMs (qkv, z, a, b)
    if (!time_cb(&t_gdn_in, [&]() {
        for (uint32_t l = 0; l < kLayers; ++l) {
            if (I.layers[l].is_qsa) continue;
            const GdnW& G = I.layers[l].gdn;
            const uint64_t qkv_out = use_fused_subs ? A(I.layers[l].rb_mixed) : A(I.gmixed);
            I.qmm(PM, G.qkv, A(I.mixed), qkv_out);
            I.qmm(PM, G.z, A(I.mixed), A(I.gz));
            I.qmm(PM, G.a, A(I.mixed), A(I.ga));
            I.qmm(PM, G.b, A(I.mixed), A(I.gb));
            I.barrier();
        }
    })) return false;

    // 3. All 30 GDN kernels (exact path for PM=1, 2..6, or >=7)
    if (!time_cb(&t_gdn_kern, [&]() {
        for (uint32_t l = 0; l < kLayers; ++l) {
            const Layer& L = I.layers[l];
            if (L.is_qsa) continue;
            const GdnW& G = L.gdn;
            const uint32_t in_s = I.cur_slot, out_s = 1u - I.cur_slot;
            GdnParams gp{PM, G.conv_w.byte_rem, G.a_log.byte_rem, G.dt_bias.byte_rem, G.norm_w.byte_rem, 0, 0, 0};
            if (PM == 1u) {
                I.disp("gl2_m1", I.pso_gconv_l2_m1,
                       {A(L.conv[in_s]), A(I.gmixed), G.conv_w.gpu_address, A(L.conv[out_s]), A(I.gqn), A(I.gkn), A(I.gconv_out)},
                       &gp, sizeof(gp), MTLSizeMake(16, 1, 1), MTLSizeMake(128, 1, 1));
                I.barrier();
                I.disp("grec_rms_m1", I.pso_grec_rms_m1,
                       {A(I.gqn), A(I.gkn), A(I.gconv_out), A(I.ga), A(I.gb), A(I.gz), G.a_log.gpu_address,
                        G.dt_bias.gpu_address, G.norm_w.gpu_address, A(L.rec[in_s]), A(L.rec[out_s]), A(I.ggated)},
                       &gp, sizeof(gp), MTLSizeMake(kHv, 1, 1), MTLSizeMake(256, 1, 1));
                I.barrier();
            } else if (use_fused_subs && PM > 4u) {
                I.disp("gl2", I.pso_gconv_l2_m4,
                       {A(L.conv[in_s]), A(L.rb_mixed), G.conv_w.gpu_address, A(L.conv[out_s]), A(L.rb_qn), A(L.rb_kn), A(L.rb_conv)},
                       &gp, sizeof(gp), MTLSizeMake(64, 1, 1), MTLSizeMake(32, 1, 1));
                I.barrier();
                I.disp("grec_rms_m8", I.pso_grec_rms_m8,
                       {A(L.rb_qn), A(L.rb_kn), A(L.rb_conv), A(I.ga), A(I.gb), A(I.gz), G.a_log.gpu_address,
                        G.dt_bias.gpu_address, G.norm_w.gpu_address, A(L.rec[in_s]), A(L.rec[out_s]), A(I.ggated),
                        A(L.rb_g), A(L.rb_beta)},
                       &gp, sizeof(gp), MTLSizeMake(kHv, 1, 1), MTLSizeMake(256, 1, 1));
                I.barrier();
            } else if (use_fused_subs) {
                I.disp("gl2", I.pso_gconv_l2_m4,
                       {A(L.conv[in_s]), A(L.rb_mixed), G.conv_w.gpu_address, A(L.conv[out_s]), A(L.rb_qn), A(L.rb_kn), A(L.rb_conv)},
                       &gp, sizeof(gp), MTLSizeMake(64, 1, 1), MTLSizeMake(32, 1, 1));
                I.disp("ggates", I.pso_ggates,
                       {A(I.ga), A(I.gb), G.a_log.gpu_address, G.dt_bias.gpu_address, A(L.rb_g), A(L.rb_beta)},
                       &gp, sizeof(gp), MTLSizeMake((PM * kHv + 127) / 128, 1, 1), MTLSizeMake(128, 1, 1));
                I.barrier();
                I.disp("grec", I.pso_grec,
                       {A(L.rb_qn), A(L.rb_kn), A(L.rb_conv), A(L.rb_g), A(L.rb_beta), A(L.rec[in_s]), A(L.rec[out_s]), A(I.gy)},
                       &gp, sizeof(gp), MTLSizeMake(kHv, kDk / 4, 1), MTLSizeMake(128, 1, 1));
                I.barrier();
                I.disp("gnorm", I.pso_gnorm, {A(I.gy), A(I.gz), G.norm_w.gpu_address, A(I.ggated)},
                       &gp, sizeof(gp), MTLSizeMake((PM * kHv + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                I.barrier();
            } else {
                I.disp("gconv", I.pso_gconv, {A(L.conv[in_s]), A(I.gmixed), G.conv_w.gpu_address, A(I.gconv_out), A(L.conv[out_s])},
                       &gp, sizeof(gp), MTLSizeMake(kConvDim / 128, 1, 1), MTLSizeMake(128, 1, 1));
                I.disp("ggates", I.pso_ggates,
                       {A(I.ga), A(I.gb), G.a_log.gpu_address, G.dt_bias.gpu_address, A(I.gg), A(I.gbeta)},
                       &gp, sizeof(gp), MTLSizeMake((PM * kHv + 127) / 128, 1, 1), MTLSizeMake(128, 1, 1));
                I.barrier();
                I.disp("gl2", I.pso_gl2, {A(I.gconv_out), A(I.gqn), A(I.gkn)},
                       &gp, sizeof(gp), MTLSizeMake((PM * kHk + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                I.barrier();
                if (PM >= 16u && !I.pf_no_gdn_wy) {
                    const uint32_t wyp[4] = {PM, 0, 0, 0};
                    I.disp("gdn_wy_prep", I.pso_gdn_wy_prep,
                           {A(I.gkn), A(I.gconv_out), A(I.gg), A(I.gbeta), A(I.pf_gdn_w), A(I.pf_gdn_u), A(I.pf_gdn_logg)},
                           wyp, sizeof(wyp), MTLSizeMake(kHv, (PM + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
                    I.barrier();
                    I.disp("gdn_wy_scan", I.pso_gdn_wy_scan,
                           {A(I.gqn), A(I.gkn), A(I.pf_gdn_w), A(I.pf_gdn_u), A(I.pf_gdn_logg), A(L.rec[in_s]), A(L.rec[out_s]), A(I.gy)},
                           wyp, sizeof(wyp), MTLSizeMake(kHv, 4, 1), MTLSizeMake(128, 1, 1));
                } else {
                    I.disp("grec", I.pso_grec,
                           {A(I.gqn), A(I.gkn), A(I.gconv_out), A(I.gg), A(I.gbeta), A(L.rec[in_s]), A(L.rec[out_s]), A(I.gy)},
                           &gp, sizeof(gp), MTLSizeMake(kHv, kDk / 4, 1), MTLSizeMake(128, 1, 1));
                }
                I.barrier();
                I.disp("gnorm", I.pso_gnorm, {A(I.gy), A(I.gz), G.norm_w.gpu_address, A(I.ggated)},
                       &gp, sizeof(gp), MTLSizeMake((PM * kHv + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
                I.barrier();
            }
        }
    })) return false;

    // 4. All 30 GDN out QMMs
    if (!time_cb(&t_gdn_out, [&]() {
        for (uint32_t l = 0; l < kLayers; ++l) {
            if (I.layers[l].is_qsa) continue;
            I.qmm(PM, I.layers[l].gdn.out, A(I.ggated), A(I.branch));
            I.barrier();
        }
    })) return false;

    // 5. All 10 QSA layers (full enc_qsa)
    if (!time_cb(&t_qsa, [&]() {
        for (uint32_t l = 0; l < kLayers; ++l) {
            if (!I.layers[l].is_qsa) continue;
            I.enc_qsa(PM, I.layers[l], saved_pos);
        }
    })) return false;

    // 6-8. MoE: fused M<=8 path vs grouped prefill (M > 8 never touches s_idx[64]-bounded moe_select_union).
    const bool prof_modes = (PM == 1u || use_fused_subs) && I.modes_loaded;
    const uint64_t act_addr = (PM > kMaxM) ? A(act_tmp) : A(I.m_act);
    const uint64_t routed_addr = (PM > kMaxM) ? A(routed_tmp) : A(I.m_routed);
    if (PM <= kMaxM) {
        if (!time_cb(&t_moe_r, [&]() {
            for (uint32_t l = 0; l < kLayers; ++l) {
                MoeHost hp = I.layers[l].moe;
                hp.M = PM;
                hp.u_max = PUM;
                hp.p0 = prof_modes ? I.layers[l].modes_p0 : 0u;
                hp.p1 = prof_modes ? I.layers[l].modes_p1 : 0u;
                const uint64_t up = I.batch.alloc_uniform(&hp, sizeof(hp));
                if (use_fused_subs) {
                    I.disp("mr", pw8 ? I.pso_mrouter_m8 : pw6 ? I.pso_mrouter_m6 : I.pso_mrouter_m4, {A(I.mixed), A(I.m_logits), up},
                           nullptr, 0, MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1));
                    I.disp("ms", pw8 ? I.pso_mshgu_m8 : pw6 ? I.pso_mshgu_m6 : I.pso_mshgu_m4,
                           {A(I.mixed), A(I.m_sact), A(I.m_sscale), up}, nullptr, 0, MTLSizeMake(129, 1, 1),
                           MTLSizeMake(128, 1, 1));
                } else {
                    I.disp("mr", I.pso_mrouter, {A(I.mixed), A(I.m_logits), up}, nullptr, 0,
                           MTLSizeMake(32, 1, 1), MTLSizeMake(128, 1, 1));
                    I.disp("ms", I.pso_mshgu, {A(I.mixed), A(I.m_sact), A(I.m_sscale), up}, nullptr, 0,
                           MTLSizeMake(65, 1, 1), MTLSizeMake(128, 1, 1));
                }
                I.barrier();
                I.disp("mel", I.pso_mselect, {A(I.m_logits), A(I.m_tkidx), A(I.m_tkw), A(I.m_uniq), A(I.m_unionw), A(I.m_nuniq), up},
                       nullptr, 0, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                I.barrier();
            }
        })) return false;

        if (!time_cb(&t_moe_gu, [&]() {
            for (uint32_t l = 0; l < kLayers; ++l) {
                MoeHost hp = I.layers[l].moe;
                hp.M = PM;
                hp.u_max = PUM;
                hp.p0 = prof_modes ? I.layers[l].modes_p0 : 0u;
                hp.p1 = prof_modes ? I.layers[l].modes_p1 : 0u;
                const uint64_t up = I.batch.alloc_uniform(&hp, sizeof(hp));
                const uint64_t u_l = A(cap.uniq, static_cast<size_t>(l) * 64u * 4u);
                const uint64_t nu_l = A(cap.nuniq, static_cast<size_t>(l) * 4u);
                const uint64_t uw_l = A(cap.unionw, static_cast<size_t>(l) * 64u * 8u * 4u);
                if (PM == 1u) {
                    I.disp("mgu1", I.pso_mgateup_m1, {u_l, nu_l, A(I.mixed), act_addr, up}, nullptr, 0,
                           MTLSizeMake(64, 8, 1), MTLSizeMake(128, 1, 1));
                } else if (use_fused_subs && PM > 4u) {
                    if (PM <= 6u && I.moe_use_m6) {
                        I.disp("mgu6", I.pso_mgateup_m6, {u_l, nu_l, A(I.mixed), act_addr, up, uw_l}, nullptr, 0,
                               MTLSizeMake(64, PUM, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        I.disp("mgu8", I.pso_mgateup_m8, {u_l, nu_l, A(I.mixed), act_addr, up, uw_l}, nullptr, 0,
                               MTLSizeMake(128, std::max<uint32_t>(1u, saved_nu[l]), 1), MTLSizeMake(128, 1, 1));
                    }
                } else if (use_fused_subs) {
                    I.disp("mgu", I.pso_mgateup_m4, {u_l, nu_l, A(I.mixed), act_addr, up, uw_l},
                           nullptr, 0, MTLSizeMake(64, PUM, 1), MTLSizeMake(128, 1, 1));
                } else {
                    I.disp("mgu_u", I.pso_mgateup, {u_l, nu_l, A(I.mixed), act_addr, up}, nullptr, 0,
                           MTLSizeMake(64, PUM, 1), MTLSizeMake(128, 1, 1));
                }
                I.barrier();
            }
        })) return false;

        if (!time_cb(&t_moe_dn, [&]() {
            for (uint32_t l = 0; l < kLayers; ++l) {
                MoeHost hp = I.layers[l].moe;
                hp.M = PM;
                hp.u_max = PUM;
                hp.p0 = prof_modes ? I.layers[l].modes_p0 : 0u;
                hp.p1 = prof_modes ? I.layers[l].modes_p1 : 0u;
                const uint64_t up = I.batch.alloc_uniform(&hp, sizeof(hp));
                const uint64_t u_l = A(cap.uniq, static_cast<size_t>(l) * 64u * 4u);
                const uint64_t nu_l = A(cap.nuniq, static_cast<size_t>(l) * 4u);
                const uint64_t uw_l = A(cap.unionw, static_cast<size_t>(l) * 64u * 8u * 4u);
                if (PM == 1u) {
                    I.disp("mdn1", I.pso_moe_down_m1, {u_l, nu_l, uw_l, act_addr, A(I.m_sact), A(I.m_sscale), A(I.branch), up},
                           nullptr, 0, MTLSizeMake(256, 1, 1), MTLSizeMake(128, 1, 1));
                } else if (use_fused_subs && PM > 4u) {
                    if (PM <= 6u && I.moe_use_m6) {
                        I.disp("mdn6", I.pso_mdown_m6,
                               {u_l, nu_l, uw_l, act_addr, A(I.m_sact), A(I.m_sscale), A(I.branch), up}, nullptr, 0,
                               MTLSizeMake(256, 1, 1), MTLSizeMake(64, 1, 1));
                    } else if (I.moe_down_split == 0u) {
                        I.disp("mdn8", I.pso_mdown_m8,
                               {u_l, nu_l, uw_l, act_addr, A(I.m_sact), A(I.m_sscale), A(I.branch), up}, nullptr, 0,
                               MTLSizeMake(256, 1, 1), MTLSizeMake(64, 1, 1));
                    } else if (I.moe_down_split == 1u) {
                        I.disp("mdn8s1", I.pso_mdown_split_m8,
                               {u_l, nu_l, uw_l, act_addr, A(I.m_sact), A(I.m_sscale), A(I.branch), up}, nullptr, 0,
                               MTLSizeMake(256, 1, 1), MTLSizeMake(64, 1, 1));
                    } else {
                        const uint32_t n_slices = I.moe_down_split + 1u;
                        I.disp("mdn8s", I.pso_mdown_split_m8,
                               {u_l, nu_l, uw_l, act_addr, A(I.m_sact), A(I.m_sscale), routed_addr, up}, nullptr, 0,
                               MTLSizeMake(256, n_slices, 1), MTLSizeMake(64, 1, 1));
                        I.barrier();
                        const struct { uint32_t M, splits, p0, p1; } rp{PM, n_slices, 0u, 0u};
                        I.disp("mdn8r", I.pso_mdown_red_m8, {routed_addr, A(I.branch)}, &rp, sizeof(rp),
                               MTLSizeMake(16, PM, 1), MTLSizeMake(128, 1, 1));
                    }
                } else if (use_fused_subs) {
                    I.disp("mdn", I.pso_mdown_m4,
                           {u_l, nu_l, uw_l, act_addr, A(I.m_sact), A(I.m_sscale), A(I.branch), up}, nullptr, 0,
                           MTLSizeMake(256, 1, 1), MTLSizeMake(64, 1, 1));
                } else {
                    I.disp("mdn_u", I.pso_mdown, {u_l, nu_l, uw_l, act_addr, routed_addr, up}, nullptr, 0,
                           MTLSizeMake(256, PUM, 1), MTLSizeMake(128, 1, 1));
                    I.barrier();
                    I.disp("mfin_u", I.pso_mfin, {A(I.m_sact), A(I.m_sscale), routed_addr, nu_l, A(I.branch), up},
                           nullptr, 0, MTLSizeMake(256, 1, 1), MTLSizeMake(128, 1, 1));
                }
                I.barrier();
            }
        })) return false;
    }

    if (PM >= 5u && !use_fused_subs) {
        if (!time_cb(&t_moe_pf, [&]() {
            const uint32_t umax_pf = std::min(1024u, 256u + PUM / 32u);
            for (uint32_t l = 0; l < kLayers; ++l) {
                MoeHost hp = I.layers[l].moe; hp.M = PM; hp.u_max = umax_pf; hp.p0 = 0; hp.p1 = 0;
                const uint64_t up = I.batch.alloc_uniform(&hp, sizeof(hp));
                I.enc_moe_prefill(PM, I.layers[l], up, umax_pf);
            }
        })) return false;
    }

    // 8b. PLE GPU + CPU pread latency
    if (!time_cb(&t_ple, [&]() {
        I.enc_ple(PM, A(I.hyper_a), A(I.hyper_b));
    })) return false;
    for (int it = 0; it < 4; ++it) {
        int64_t nh[2] = {0, 0};
        double pms = 0.0;
        const auto p0 = Clock::now();
        if (!I.ple.start_prefetch(saved_ple_hist, d, PM, static_cast<float*>(I.ple_emb.data())) ||
            !I.ple.wait_prefetch(nh, &pms)) {
            if (err) *err = "profile_b4 PLE prefetch: " + I.ple.last_error();
            return false;
        }
        if (it >= 1) t_ple_cpu += ms_of(p0, Clock::now());
    }
    t_ple_cpu /= 3.0;

    // 8c. DFlash2 draft + context timing (if loaded)
    if (I.dflash.loaded()) {
        const uint32_t saved_df_ctx = I.dflash.ctx_len();
        const DraftLmView dlv = I.mtp.draft_lm_view();
        const uint32_t df_k = (PM >= 2u) ? std::min(PM - 1u, 7u) : 7u;
        auto time_df = [&](double* dst, auto fn) -> bool {
            for (int it = 0; it < 4; ++it) {
                I.dflash.set_ctx_len(saved_df_ctx);
                if (!I.mtp_batch.begin(&e)) { if (err) *err = e; return false; }
                const auto a = Clock::now();
                if (!fn()) { if (err) *err = e; return false; }
                if (!I.mtp_batch.end_and_wait(nullptr, &e)) { if (err) *err = e; return false; }
                if (it >= 1) *dst += ms_of(a, Clock::now());
            }
            I.dflash.set_ctx_len(saved_df_ctx);
            *dst /= 3.0;
            return true;
        };
        if (!time_df(&t_df_ctx1, [&]() { return I.dflash.encode_context(I.mtp_batch, saved_df_ctx, 1u, A(I.dflash_stage), &e); })) return false;
        if (!time_df(&t_df_ctx4, [&]() { return I.dflash.encode_context(I.mtp_batch, saved_df_ctx, 4u, A(I.dflash_stage), &e); })) return false;
        if (!time_df(&t_df_draft, [&]() { return I.dflash.encode_draft(I.mtp_batch, df_k, first, saved_df_ctx, &dlv, dbase, nullptr, nullptr, &e); })) return false;
        if (!time_df(&t_df_draft7, [&]() { return I.dflash.encode_draft(I.mtp_batch, 7u, first, saved_df_ctx, &dlv, dbase, nullptr, nullptr, &e); })) return false;
    }

    // 9. lm_head (PM vs M=1) + argmax
    const uint64_t lg_addr = (PM > kMaxM) ? A(logits_tmp) : A(I.logits);
    const uint64_t pv_addr = (PM > kMaxM) ? A(pv_tmp) : A(I.part_val);
    const uint64_t pi_addr = (PM > kMaxM) ? A(pi_tmp) : A(I.part_idx);
    const uint64_t vo_addr = (PM > kMaxM) ? A(vo_tmp) : A(I.verify_out_ids);
    if (!time_cb(&t_lm4, [&]() {
        I.qmm(PM, I.lm_head, A(I.final_mixed), lg_addr);
        I.barrier();
        ArgmaxBatchParams ab{PM, kVocab, 256, 0};
        I.disp("amb1", I.pso_amb1, {lg_addr, pv_addr, pi_addr}, &ab, sizeof(ab), MTLSizeMake(256, PM, 1), MTLSizeMake(256, 1, 1));
        I.barrier();
        I.disp("amb2", I.pso_amb2, {pv_addr, pi_addr, vo_addr}, &ab, sizeof(ab), MTLSizeMake(PM, 1, 1), MTLSizeMake(256, 1, 1));
    })) return false;
    if (!time_cb(&t_lm1, [&]() {
        I.qmm(1, I.lm_head, A(I.final_mixed), A(I.logits));
    })) return false;

    I.fused4 = false;
    restore_state();

    const double sum_moe = (PM >= 5u && !use_fused_subs) ? t_moe_pf : (t_moe_r + t_moe_gu + t_moe_dn);
    const double sum_lm = (PM == 1u || use_fused_subs || PM > kMaxM) ? t_lm4 : t_lm1;
    const double sum_buckets = t_hc + t_gdn_in + t_gdn_kern + t_gdn_out + t_qsa + sum_moe + t_ple + sum_lm;
    const double b4_ver_full = (PM > kMaxM) ? (b4_ver_ms + t_lm4) : b4_ver_ms;
    std::string layer_line;
    if (const char* pl = std::getenv("QWEN4_PROF_LAYERS"); pl && pl[0] && std::strcmp(pl, "0") != 0) {
        layer_line = "  per_layer_nuniq        : [";
        for (uint32_t l = 0; l < kLayers; ++l) {
            if (l > 0) layer_line += ",";
            layer_line += std::to_string(saved_nu[l]);
        }
        layer_line += "]\n";
    }
    std::string extra_pf;
    if (PM >= 5u && !use_fused_subs) {
        char pbuf[160];
        std::snprintf(pbuf, sizeof(pbuf), "  moe_grouped_pf (40)    : %6.2f ms  (vs union r+gu+dn = %.2f ms)\n",
                      t_moe_pf, t_moe_r + t_moe_gu + t_moe_dn);
        extra_pf = pbuf;
    }
    char buf[8192];
    std::snprintf(buf, sizeof(buf),
        "== B4 Component Profile (M=%u, pos=%u, empty_cb=%.3f ms) ==\n"
        "Macro single-CB timings:\n"
        "  B3 M=1 decode_one      : %.2f ms\n"
        "  M=%u verify/pass        : %.2f ms  (raw=%.2f ms)\n"
        "  MTP M=1 full (w/ lm)   : %.2f ms  (layer0=%.2f ms, mixer+lm+am=%.2f ms)\n"
        "  MTP M=3 catchup (no lm): %.2f ms\n"
        "  DFlash2 draft / ctx    : draft_k%u=%.2f ms  draft_k7=%.2f ms  ctx1=%.2f ms  ctx4=%.2f ms\n"
        "\n"
        "True Single-CB M=%u Subsystem Breakdown (sum=%.2f ms vs %.2f ms full):\n"
        "  hc all (81)            : %6.2f ms\n"
        "  gdn qmm in (30)        : %6.2f ms\n"
        "  gdn kernels (30)       : %6.2f ms\n"
        "  gdn out qmm (30)       : %6.2f ms\n"
        "  qsa all (10)           : %6.2f ms\n"
        "  ple gpu (1)            : %6.2f ms  (ple_cpu_pread=%.2f ms)\n"
        "  moe router+shgu+sel    : %6.2f ms\n"
        "  moe_gate_up (40)       : %6.2f ms  (avg_unique=%.2f/%u, min=%u, max=%u, avg_act=%.2f, L0_u=%u)\n"
        "  moe_down_fused (40)    : %6.2f ms\n"
        "%s"
        "  lm_head_m%u + argmax    : %6.2f ms  (vs lm_head_m1 = %.2f ms)\n"
        "%s",
        PM, saved_pos, cb_empty_ms,
        b3_m1_ms, PM, b4_ver_full, b4_ver_ms, mtp1_full_ms, mtp1_nolm_ms, mtp1_full_ms - mtp1_nolm_ms, mtp3_ms,
        (PM >= 2u) ? std::min(PM - 1u, 7u) : 7u, t_df_draft, t_df_draft7, t_df_ctx1, t_df_ctx4,
        PM, sum_buckets, b4_ver_full,
        t_hc, t_gdn_in, t_gdn_kern, t_gdn_out, t_qsa, t_ple, t_ple_cpu, t_moe_r, t_moe_gu,
        static_cast<double>(sum_uniq) / kLayers, PUM, min_uniq, max_uniq,
        sum_uniq ? static_cast<double>(sum_act_slots) / sum_uniq : 0.0,
        saved_nu[0], t_moe_dn, extra_pf.c_str(), PM, t_lm4, t_lm1, layer_line.c_str());
    if (report) *report = buf;
    return true;
}

bool Qwen4Engine::dump_dflash_trace(const int32_t* prompt_ids, size_t len, uint32_t max_steps,
                                    std::vector<DFlashTraceStep>* out_steps, std::string* err) {
    Impl& I = *p_;
    if (!out_steps) { if (err) *err = "dump_dflash_trace: null out_steps"; return false; }
    out_steps->clear();
    if (!I.dflash.loaded()) { if (err) *err = "dump_dflash_trace: DFlash2 not loaded"; return false; }
    if (!prompt_ids || len == 0) { if (err) *err = "dump_dflash_trace: empty prompt"; return false; }
    if (!I.flush_pending_rb(err)) return false;
    reset_cache();
    int32_t cur = 0;
    if (!prefill_with_mtp(prompt_ids, len, &cur, nullptr, err, false)) return false;
    if (!I.flush_pending_rb(err) || !I.flush_pending_df(err)) return false;

    Impl::MoeProfCapture cap;
    cap.M = 1u;
    cap.tkidx = I.ctx.alloc_buffer(kLayers * 8u * 4u);
    if (!cap.tkidx.ok()) { if (err) *err = "dump_dflash_trace: tkidx alloc failed"; return false; }

    std::string e;
    const DraftLmView dlv = I.mtp.draft_lm_view();
    for (uint32_t s = 0; s < max_steps; ++s) {
        if (I.pos + 2u >= I.max_seq) break;
        const uint32_t p0 = I.pos;
        if (!I.mtp_batch.begin(&e) ||
            !I.dflash.encode_draft(I.mtp_batch, 7u, cur, p0, &dlv, A(I.draft_toks), nullptr, nullptr, &e) ||
            !I.mtp_batch.end_and_wait(nullptr, &e)) {
            if (err) *err = "dump_dflash_trace draft: " + e;
            return false;
        }
        DFlashDraft::Marginals marg;
        const int32_t* df_dt = static_cast<const int32_t*>(I.draft_toks.data()) + 1;
        if (!I.dflash.read_marginals(7u, dlv.N, df_dt, &marg)) {
            if (err) *err = "dump_dflash_trace: read_marginals failed";
            return false;
        }

        I.prof_cap = &cap;
        I.prof_cap_layer = 0;
        int32_t nx = 0;
        const bool ok = I.run_chunk_ex(&cur, 1u, true, &nx, nullptr, err, true, false, true, 0, nullptr, 0.0,
                                       VerifyOutput::Argmax, true);
        I.prof_cap = nullptr;
        if (!ok) return false;
        if (!I.mtp_batch.begin(&e) ||
            !I.dflash.encode_context(I.mtp_batch, p0, 1u, A(I.dflash_stage), &e) ||
            !I.mtp_batch.end_and_wait(nullptr, &e)) {
            if (err) *err = "dump_dflash_trace ctx: " + e;
            return false;
        }

        DFlashTraceStep st{};
        st.pos = p0;
        st.anchor_tok = cur;
        st.next_tok = nx;
        std::memcpy(st.df_linear, marg.linear_toks.data(), 7u * sizeof(int32_t));
        std::memcpy(st.top32_ids, marg.top32_ids.data(), 7u * 32u * sizeof(int32_t));
        std::memcpy(st.top32_logits, marg.top32_logits.data(), 7u * 32u * sizeof(float));
        std::memcpy(st.logsumexp, marg.logsumexp.data(), 7u * sizeof(float));
        if (!marg.sel_h_f16.empty()) {
            std::memcpy(st.sel_h_f16, marg.sel_h_f16.data(), 7u * 256u * sizeof(uint16_t));
        }
        const int32_t* tk = static_cast<const int32_t*>(cap.tkidx.data());
        for (size_t i = 0; i < kLayers * 8u; ++i) st.target_experts[i] = static_cast<uint16_t>(tk[i]);
        out_steps->push_back(st);
        cur = nx;
        if (is_eos_token(nx)) break;
    }
    return true;
}

// ---- prefix cache ----
bool Qwen4Engine::enable_disk_prefix_cache(const std::string& dir, size_t max_mib, std::string* err) {
    Impl& I = *p_;
    if (dir.empty()) {
        if (err) *err = "enable_disk_prefix_cache: empty dir";
        return false;
    }
    // Disk snapshots use FP32 recurrent state; compressed prefixes stay in memory.
    if (I.prefix_codec != GdnRecCodec::kFp32) {
        std::fprintf(stderr, "[prefix-disk] disabled for non-FP32 prefix codec\n");
        return true;
    }
    const uint64_t fp = DiskPrefixCache::compute_model_fingerprint(
        I.model_dir, I.mtp_override, I.lora_loaded ? I.lora_path : std::string(), I.lora_scale, I.attn_override,
        I.kv_q8, I.dflash_dir);
    const size_t max_bytes = max_mib << 20;
    if (!I.disk.init(dir, fp, max_bytes, err)) return false;
    I.disk_max_bytes = max_bytes;
    return true;
}
const char* Qwen4Engine::last_prefix_restore_source() const { return p_->last_restore_source; }
double Qwen4Engine::last_prefix_disk_restore_ms() const { return p_->last_disk_restore_ms; }
double Qwen4Engine::last_prefix_disk_save_ms() const { return p_->last_disk_save_ms; }
size_t Qwen4Engine::radix_prefix_cache_nodes() const { return p_->prefix_cache.node_count(); }
size_t Qwen4Engine::radix_prefix_cache_bytes() const { return p_->prefix_cache.total_bytes(); }
size_t Qwen4Engine::radix_shared_bytes_saved() const { return p_->prefix_cache.shared_bytes_saved(); }
size_t Qwen4Engine::disk_prefix_cache_entries() const { return p_->disk.enabled() ? p_->disk.entry_count() : 0; }
size_t Qwen4Engine::disk_prefix_cache_bytes() const { return p_->disk.enabled() ? p_->disk.total_bytes() : 0; }

bool Qwen4Engine::save_prefix(const int32_t* tokens, size_t len, std::string* err) {
    Impl& I = *p_;
    auto bad = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (!tokens || len == 0) return bad("save_prefix: empty prefix");
    if (len != I.pos) return bad("save_prefix: len must equal the current position");
    if (I.logits_row >= kMaxM) return bad("save_prefix: no single-token logits to capture");
    if (!I.flush_deferred_mtp(err)) return false;  // MTP KV must be complete before snapshotting
    if (!I.flush_pending_rb(err)) return false;
    if (!I.flush_pending_df(err)) return false;
    if (!I.flush_mtp_catchup(err)) return false;
    PrefixSnapData s;
    std::string e;
    {
        MtpStateSnapshot ms;
        if (!I.mtp.save_state(&ms, &e)) return bad("save_prefix: mtp save_state: " + e);
        s.mtp_offset = ms.offset;
        s.mtp_kc = std::move(ms.kc);
        s.mtp_vc = std::move(ms.vc);
        s.mtp_ikc = std::move(ms.ikc);
        s.mtp_bkeys = std::move(ms.bkeys);
    }
    if (I.dflash.loaded()) {
        if (I.dflash.ctx_len() != I.pos) return bad("save_prefix: dflash context out of sync with pos");
        if (!I.dflash.save_state(&s.dflash_ctx_len, &s.dflash_kc, &s.dflash_vc, &e)) {
            return bad("save_prefix: dflash save_state: " + e);
        }
    }
    s.toks.assign(tokens, tokens + len);
    s.pos = I.pos;
    s.cur_slot = I.cur_slot;
    s.ple_slot = I.ple_slot;
    s.ple_hist[0] = I.ple_hist[0];
    s.ple_hist[1] = I.ple_hist[1];
    s.last_tok = I.last_tok;
    const float* lg = static_cast<const float*>(I.logits.data()) + static_cast<size_t>(I.logits_row) * kVocab;
    s.logits.assign(lg, lg + kVocab);
    const float* lh = static_cast<const float*>(I.last_h_main.data());
    s.last_h.assign(lh, lh + kHyper);
    const float* pc = static_cast<const float*>(I.ple_conv[I.ple_slot].data());
    s.ple_conv.assign(pc, pc + static_cast<size_t>(kPleState) * kHyper);
    s.conv.resize(kLayers);
    s.rec.resize(kLayers);
    s.kc.resize(kLayers);
    s.vc.resize(kLayers);
    s.kv_q8 = I.kv_q8;
    if (I.kv_q8) {
        s.kc8.resize(kLayers);
        s.vc8.resize(kLayers);
        s.kcs.resize(kLayers);
        s.vcs.resize(kLayers);
    }
    s.ikc.resize(kLayers);
    s.bkeys.resize(kLayers);
    s.ipos.resize(kLayers);
    const size_t S = I.max_seq;
    for (uint32_t l = 0; l < kLayers; ++l) {
        const Layer& L = I.layers[l];
        if (!L.is_qsa) {
            const float* c = static_cast<const float*>(L.conv[I.cur_slot].data());
            const float* r = static_cast<const float*>(L.rec[I.cur_slot].data());
            s.conv[l].assign(c, c + 3ull * kConvDim);
            s.rec[l].assign(r, r + static_cast<size_t>(kHv) * kDk * kDk);
            continue;
        }
        if (I.kv_q8) {
            // int8 K/V [2,S,256] -> [2,len,256] (512 B/tok each) + FP16 scales [2,S,4] -> [2,len,4] (16 B/tok each)
            const int8_t* k = static_cast<const int8_t*>(L.kc.data());
            const int8_t* v = static_cast<const int8_t*>(L.vc.data());
            const uint16_t* ks = static_cast<const uint16_t*>(L.kc_s.data());
            const uint16_t* vs = static_cast<const uint16_t*>(L.vc_s.data());
            s.kc8[l].resize(2 * len * kQsaD);
            s.vc8[l].resize(2 * len * kQsaD);
            s.kcs[l].resize(2 * len * kQsaGroups);
            s.vcs[l].resize(2 * len * kQsaGroups);
            for (size_t h = 0; h < 2; ++h) {
                std::memcpy(s.kc8[l].data() + h * len * kQsaD, k + h * S * kQsaD, len * kQsaD);
                std::memcpy(s.vc8[l].data() + h * len * kQsaD, v + h * S * kQsaD, len * kQsaD);
                std::memcpy(s.kcs[l].data() + h * len * kQsaGroups, ks + h * S * kQsaGroups, len * kQsaGroups * 2);
                std::memcpy(s.vcs[l].data() + h * len * kQsaGroups, vs + h * S * kQsaGroups, len * kQsaGroups * 2);
            }
        } else {
            const uint16_t* k = static_cast<const uint16_t*>(L.kc.data());
            const uint16_t* v = static_cast<const uint16_t*>(L.vc.data());
            s.kc[l].resize(2 * len * kQsaD);
            s.vc[l].resize(2 * len * kQsaD);
            for (size_t h = 0; h < 2; ++h) {
                std::memcpy(s.kc[l].data() + h * len * kQsaD, k + h * S * kQsaD, len * kQsaD * 2);
                std::memcpy(s.vc[l].data() + h * len * kQsaD, v + h * S * kQsaD, len * kQsaD * 2);
            }
        }
        const uint16_t* ik = static_cast<const uint16_t*>(L.ikc.data());
        s.ikc[l].assign(ik, ik + len * kIdxD);
        const int32_t* ip = static_cast<const int32_t*>(L.ipos.data());
        s.ipos[l].assign(ip, ip + len);
        const uint16_t* bk = static_cast<const uint16_t*>(L.bkeys.data());
        s.bkeys[l].assign(bk, bk + (len / 4) * kIdxD);
    }
    if (I.disk.enabled() && s.byte_size() <= I.disk_max_bytes) {
        double ms = 0.0;
        size_t bytes = 0;
        std::string de;
        if (I.disk.save(s, &ms, &bytes, &de)) {
            I.last_disk_save_ms = ms;
            std::fprintf(stderr, "[prefix-disk] saved len=%zu bytes=%.1fMiB ms=%.1f\n", len,
                         static_cast<double>(bytes) / (1024.0 * 1024.0), ms);
        } else {
            std::fprintf(stderr, "[prefix-disk] save failed (len=%zu): %s\n", len, de.c_str());
        }
    }
    const bool cached = I.prefix_cache.insert(s);
    I.log_prefix_stats(cached ? "saved" : "save-skipped");
    return true;
}

size_t Qwen4Engine::restore_prefix(const int32_t* tokens, size_t len, int32_t* out_last_token, std::string* err) {
    Impl& I = *p_;
    I.last_restore_source = "none";
    I.last_disk_restore_ms = 0.0;
    if (!tokens || len == 0) return 0;
    const size_t limit = std::min<size_t>(len, I.max_seq);
    const auto ram = I.prefix_cache.find_longest_match(tokens, limit);
    size_t disk_idx = 0, disk_len = 0;
    if (!ram.exact && I.disk.enabled())
        I.disk.find_longest_match(tokens, len, I.max_seq, &disk_idx, &disk_len);

    // Applies a snapshot to the engine (GPU idle). `d` is only borrowed (mtp vectors are moved out and back).
    auto apply = [&](PrefixSnapData& d, std::string* err) -> bool {
        const size_t n = d.toks.size();
        if (d.conv.size() != kLayers || d.rec.size() != kLayers || d.kc.size() != kLayers ||
            d.vc.size() != kLayers || d.ikc.size() != kLayers || d.bkeys.size() != kLayers ||
            d.ipos.size() != kLayers || d.logits.size() != kVocab || d.last_h.size() != kHyper ||
            d.ple_conv.size() != static_cast<size_t>(kPleState) * kHyper || d.pos != n || n > I.max_seq ||
            d.cur_slot > 1 || d.ple_slot > 1 || d.kv_q8 != I.kv_q8 ||
            (I.kv_q8 && (d.kc8.size() != kLayers || d.vc8.size() != kLayers || d.kcs.size() != kLayers ||
                         d.vcs.size() != kLayers))) {
            if (err) *err = "restore_prefix: inconsistent snapshot";
            return false;
        }
        for (uint32_t l = 0; l < kLayers; ++l) {
            if (!I.layers[l].is_qsa) {
                if (d.conv[l].size() != 3ull * kConvDim || d.rec[l].size() != static_cast<size_t>(kHv) * kDk * kDk) {
                    if (err) *err = "restore_prefix: inconsistent GDN snapshot";
                    return false;
                }
            } else if ((I.kv_q8 ? (d.kc8[l].size() != 2 * n * kQsaD || d.vc8[l].size() != 2 * n * kQsaD ||
                                   d.kcs[l].size() != 2 * n * kQsaGroups || d.vcs[l].size() != 2 * n * kQsaGroups)
                                : (d.kc[l].size() != 2 * n * kQsaD || d.vc[l].size() != 2 * n * kQsaD)) ||
                       d.ikc[l].size() != n * kIdxD || d.ipos[l].size() != n || d.bkeys[l].size() != (n / 4) * kIdxD) {
                if (err) *err = "restore_prefix: inconsistent QSA snapshot";
                return false;
            }
        }
        if (I.dflash.loaded()) {
            if (d.dflash_ctx_len != d.pos) {
                if (err) *err = "restore_prefix: snapshot missing DFlash2 context";
                return false;
            }
            if (!I.dflash.restore_state(d.dflash_ctx_len, d.dflash_kc, d.dflash_vc, err)) {
                return false;
            }
        }
        std::string e;
        MtpStateSnapshot ms;
        ms.offset = d.mtp_offset;
        ms.kc = std::move(d.mtp_kc);
        ms.vc = std::move(d.mtp_vc);
        ms.ikc = std::move(d.mtp_ikc);
        ms.bkeys = std::move(d.mtp_bkeys);
        const bool mok = I.mtp.restore_state(ms, &e);
        d.mtp_kc = std::move(ms.kc);
        d.mtp_vc = std::move(ms.vc);
        d.mtp_ikc = std::move(ms.ikc);
        d.mtp_bkeys = std::move(ms.bkeys);
        if (!mok) {
            if (err) *err = "restore_prefix: mtp restore_state: " + e;
            return false;
        }
        I.pending_rb_a = 0;  // any deferred rollback belongs to the state being replaced
        I.pending_df_a = 0;
        I.pending_df_stage_off = 0;
        I.dprime.active = false;  // as does any deferred MTP prime (state fully replaced by the snapshot)
        I.mtp_catchup_h.clear();
        I.mtp_catchup_toks.clear();
        I.lookup.clear();
        I.lookup.append(d.toks.data(), d.toks.size());
        I.mtp.reset_vocab_monitor();
        if (!d.toks.empty()) {
            const size_t tail = std::min<size_t>(64, d.toks.size());
            I.mtp.observe_tokens(d.toks.data() + (d.toks.size() - tail), tail);
        }
        const size_t S = I.max_seq;
        for (uint32_t l = 0; l < kLayers; ++l) {
            Layer& L = I.layers[l];
            if (!L.is_qsa) {
                std::memcpy(L.conv[d.cur_slot].data(), d.conv[l].data(), d.conv[l].size() * 4);
                std::memcpy(L.rec[d.cur_slot].data(), d.rec[l].data(), d.rec[l].size() * 4);
                continue;
            }
            if (I.kv_q8) {
                int8_t* k = static_cast<int8_t*>(L.kc.data());
                int8_t* v = static_cast<int8_t*>(L.vc.data());
                uint16_t* ks = static_cast<uint16_t*>(L.kc_s.data());
                uint16_t* vs = static_cast<uint16_t*>(L.vc_s.data());
                for (size_t h = 0; h < 2; ++h) {
                    std::memcpy(k + h * S * kQsaD, d.kc8[l].data() + h * n * kQsaD, n * kQsaD);
                    std::memcpy(v + h * S * kQsaD, d.vc8[l].data() + h * n * kQsaD, n * kQsaD);
                    std::memcpy(ks + h * S * kQsaGroups, d.kcs[l].data() + h * n * kQsaGroups, n * kQsaGroups * 2);
                    std::memcpy(vs + h * S * kQsaGroups, d.vcs[l].data() + h * n * kQsaGroups, n * kQsaGroups * 2);
                }
            } else {
                uint16_t* k = static_cast<uint16_t*>(L.kc.data());
                uint16_t* v = static_cast<uint16_t*>(L.vc.data());
                for (size_t h = 0; h < 2; ++h) {
                    std::memcpy(k + h * S * kQsaD, d.kc[l].data() + h * n * kQsaD, n * kQsaD * 2);
                    std::memcpy(v + h * S * kQsaD, d.vc[l].data() + h * n * kQsaD, n * kQsaD * 2);
                }
            }
            std::memcpy(L.ikc.data(), d.ikc[l].data(), d.ikc[l].size() * 2);
            std::memcpy(L.ipos.data(), d.ipos[l].data(), d.ipos[l].size() * 4);
            if (!d.bkeys[l].empty()) std::memcpy(L.bkeys.data(), d.bkeys[l].data(), d.bkeys[l].size() * 2);
        }
        std::memcpy(I.ple_conv[d.ple_slot].data(), d.ple_conv.data(), d.ple_conv.size() * 4);
        std::memcpy(I.last_h_main.data(), d.last_h.data(), d.last_h.size() * 4);
        std::memcpy(I.logits.data(), d.logits.data(), d.logits.size() * 4);
        I.logits_row = 0;
        I.pos = d.pos;
        I.cur_slot = d.cur_slot;
        I.ple_slot = d.ple_slot;
        I.ple_hist[0] = d.ple_hist[0];
        I.ple_hist[1] = d.ple_hist[1];
        I.last_tok = d.last_tok;
        return true;
    };

    // Prefer RAM on ties. A bad disk entry must not mask a shorter live checkpoint.
    if (disk_len > ram.matched_len) {
        PrefixSnapData d;
        double ms = 0.0;
        size_t bytes = 0;
        std::string de;
        if (I.disk.load_entry(disk_idx, &d, &ms, &bytes, &de)) {
            if (d.toks.size() != disk_len || !std::equal(d.toks.begin(), d.toks.end(), tokens)) {
                de = "entry tokens changed since indexing";
            } else if (apply(d, &de)) {
                I.last_disk_restore_ms = ms;
                I.last_restore_source = "disk";
                std::fprintf(stderr, "[prefix-disk] restored len=%zu bytes=%.1fMiB ms=%.1f\n", d.toks.size(),
                             static_cast<double>(bytes) / (1024.0 * 1024.0), ms);
                const bool promoted = I.prefix_cache.insert(d);
                I.log_prefix_stats(promoted ? "promoted" : "promotion-skipped");
                if (out_last_token) *out_last_token = d.last_tok;
                return disk_len;
            }
            std::fprintf(stderr, "[prefix-disk] WARNING: restore apply failed: %s\n", de.c_str());
        } else {
            std::fprintf(stderr, "[prefix-disk] WARNING: load failed: %s\n", de.c_str());
        }
        // fall through to the RAM match (if any)
    }
    if (!ram.matched_len) return 0;
    PrefixSnapData d;
    if (!I.prefix_cache.restore(ram.node_id, &d) || !apply(d, err)) return 0;
    I.last_restore_source = "ram";
    if (out_last_token) *out_last_token = d.last_tok;
    return ram.matched_len;
}

void Qwen4Engine::clear_prefix_cache() {
    p_->prefix_cache.clear();
    p_->log_prefix_stats("cleared");
}

bool Qwen4Engine::dump_dflash_train_seq(const int32_t* prompt_ids, size_t len, uint32_t max_new_tokens,
                                        DFlashTrainSeq* out, std::string* err) {
    Impl& I = *p_;
    if (!prompt_ids || len == 0 || !out || max_new_tokens == 0) {
        if (err) *err = "dump_dflash_train_seq: invalid args";
        return false;
    }
    if (!I.dflash.loaded() || I.dflash.num_target_layers() != 5u) {
        if (err) *err = "dump_dflash_train_seq: requires 5-slot DFlash2 loaded";
        return false;
    }
    // Step 1: Fast on-policy greedy generation with current production stack.
    reset_cache();
    int32_t first_tok = 0;
    if (!prefill_with_mtp(prompt_ids, len, &first_tok, nullptr, err)) return false;
    std::vector<int32_t> gen_rest;
    if (max_new_tokens > 1u && !is_eos_token(first_tok)) {
        if (!decode_speculative(first_tok, max_new_tokens - 1u, &gen_rest, nullptr, err, true)) return false;
    }
    out->prompt_len = static_cast<uint32_t>(len);
    out->gen_len = static_cast<uint32_t>(1u + gen_rest.size());
    const size_t L = len + out->gen_len;
    if (L > I.max_seq) {
        if (err) *err = "dump_dflash_train_seq: sequence exceeds max_seq";
        return false;
    }
    out->tokens.clear();
    out->tokens.reserve(L);
    out->tokens.insert(out->tokens.end(), prompt_ids, prompt_ids + len);
    out->tokens.push_back(first_tok);
    out->tokens.insert(out->tokens.end(), gen_rest.begin(), gen_rest.end());

    const size_t n_hid = L - 1u;
    out->hid_scales_f16.clear();
    out->hid_scales_f16.reserve(n_hid * 5u);
    out->hid_q8.clear();
    out->hid_q8.reserve(n_hid * 5u * kHid);
    out->top16_ids.clear();
    out->top16_ids.reserve(static_cast<size_t>(out->gen_len) * 16u);
    out->top16_logits_f16.clear();
    out->top16_logits_f16.reserve(static_cast<size_t>(out->gen_len) * 16u);

    auto append_hid_rows = [&](uint32_t rows) {
        const float* stage = static_cast<const float*>(I.dflash_stage.data());
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t s = 0; s < 5u; ++s) {
                const float* src = stage + (static_cast<size_t>(r) * 5u + s) * kHid;
                float mx = 0.0f;
                for (uint32_t j = 0; j < kHid; ++j) {
                    const float a = std::fabs(src[j]);
                    if (a > mx) mx = a;
                }
                const float sc = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
                const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                const __fp16 sc_h = static_cast<__fp16>(sc);
                uint16_t sc_u = 0;
                std::memcpy(&sc_u, &sc_h, 2);
                out->hid_scales_f16.push_back(sc_u);
                for (uint32_t j = 0; j < kHid; ++j) {
                    const int v = static_cast<int>(std::lrintf(src[j] * inv));
                    out->hid_q8.push_back(static_cast<int8_t>(std::clamp(v, -127, 127)));
                }
            }
        }
    };

    // Step 2: Re-run exact target pass capturing trunk hidden states for [0..L-2] and top-16 logits for [len-1..L-2].
    reset_cache();
    size_t off = 0;
    const size_t pf_n = len - 1u;
    while (off < pf_n) {
        const uint32_t M = static_cast<uint32_t>(std::min<size_t>(I.pf_chunk_override, pf_n - off));
        if (!I.run_chunk_ex(out->tokens.data() + off, M, false, nullptr, nullptr, err, true, false, true, 0, nullptr,
                            0.0, VerifyOutput::Argmax, false))
            return false;
        append_hid_rows(M);
        off += M;
    }
    while (off < n_hid) {
        const uint32_t M = static_cast<uint32_t>(std::min<size_t>(kMaxM, n_hid - off));
        if (!I.run_chunk_ex(out->tokens.data() + off, M, false, nullptr, nullptr, err, true, true, true, 0, nullptr,
                            0.0, VerifyOutput::Top32, false))
            return false;
        append_hid_rows(M);
        const TopKItem* top = static_cast<const TopKItem*>(I.top32_out.data());
        for (uint32_t r = 0; r < M; ++r) {
            const TopKItem* row = top + static_cast<size_t>(r) * kTop32;
            for (uint32_t k = 0; k < 16u; ++k) {
                const int32_t tid = (row[k].idx == UINT32_MAX) ? 0 : static_cast<int32_t>(row[k].idx);
                const __fp16 lv = static_cast<__fp16>(std::clamp(row[k].val, -65504.0f, 65504.0f));
                uint16_t lu = 0;
                std::memcpy(&lu, &lv, 2);
                out->top16_ids.push_back(tid);
                out->top16_logits_f16.push_back(lu);
            }
        }
        off += M;
    }
    return true;
}

size_t Qwen4Engine::phys_footprint_bytes() {
    task_vm_info_data_t vi;
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vi), &cnt) != KERN_SUCCESS) return 0;
    return static_cast<size_t>(vi.phys_footprint);
}

size_t Qwen4Engine::metal_allocated_bytes() const {
    id<MTLDevice> d = p_->ctx.device();
    return d ? static_cast<size_t>([d currentAllocatedSize]) : 0;
}

size_t Qwen4Engine::rss_bytes() {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &cnt) != KERN_SUCCESS)
        return 0;
    return static_cast<size_t>(info.resident_size);
}

}  // namespace qwen4
