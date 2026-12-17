// engine.h - full 40-layer Qwen4 decode/prefill engine: ONE Metal 4 command buffer per step
// (embed -> 40 x [attn HC, GDN|QSA, mlp HC, MoE] with PLE after layer 0 -> HC mixer -> lm_head -> argmax).
// Objective-C++ implementation (engine.mm); this header is plain C++ (pimpl) and may be included anywhere.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "sampler.h"

namespace qwen4 {

// Step diagnostics captured on a single-token (M=1) step (decode_one with dump != nullptr).
// layer_out[l] = canonical 4-stream residual AFTER layer l's MoE _hc_write ([8192] each).
struct LayerDump {
    std::vector<float> embed;       // [2048]
    std::vector<float> post_embed;  // [8192] (embedding tiled over the 4 HC streams)
    std::vector<float> final_mixed; // [2048] hyper_connection_mixer output (lm_head input)
    std::vector<float> logits;      // [248320]
    std::vector<std::vector<float>> layer_out;  // [40][8192]
};

// Per-generation limits, including first_token but not prompt tokens. Zero disables each limit.
struct GenParams {
    int max_thinking_tokens = 0;
    int think_budget_reserve = 0;
    // Experimental opt-in dynamic <think> loop-collapse guard (default 0 = disabled):
    // when think_loop_min_tokens > 0 and think_loop_repeat_12gram > 1, force </think> once
    // emitted think tokens >= think_loop_min_tokens and consecutive repeated 12-grams inside
    // the rolling think_loop_window reach think_loop_min_span.
    // think_loop_window: -1 = default rolling window (512), 0 = legacy unbounded, >0 = exact window.
    // think_loop_min_span: <=1 = single repeated 12-gram (default), >1 = consecutive repeated 12-grams.
    int think_loop_min_tokens = 0;
    int think_loop_repeat_12gram = 0;
    int think_loop_window = -1;
    int think_loop_min_span = 0;

    bool enabled() const {
        return max_thinking_tokens > 0 || think_budget_reserve > 0 ||
               (think_loop_min_tokens > 0 && think_loop_repeat_12gram > 1);
    }
    static GenParams from_env();
};

// Milestone B4 speculative-decoding statistics (3 MTP drafts + fused M=4 verify per round).
struct SpecStats {
    uint32_t rounds = 0;
    uint32_t tokens_emitted = 0;
    uint32_t drafts_proposed = 0;
    uint32_t drafts_accepted = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;
    double total_ms = 0.0;
    double sampling_ms = 0.0;  // host time spent building distributions and drawing/accepting tokens
    uint32_t lookup_rounds = 0;
    uint32_t lookup_proposed = 0;
    uint32_t lookup_accepted = 0;
    uint32_t vocab_switches = 0;
    uint32_t active_draft_vocab = 0;
    uint32_t deer_probes = 0;
    uint32_t deer_exits = 0;
    double deer_ms = 0.0;
    bool think_budget_forced = false;
};
using GenResult = SpecStats;

enum DeerTokenFlag : uint8_t {
    kDeerSkipScaffold = 1u,
    kDeerCodeAbstain = 2u,
};

struct DFlashTraceStep {
    uint32_t pos = 0;
    int32_t anchor_tok = 0;
    int32_t next_tok = 0;
    int32_t df_linear[7]{};
    int32_t top32_ids[7 * 32]{};
    float top32_logits[7 * 32]{};
    float logsumexp[7]{};
    uint16_t sel_h_f16[7 * 256]{};
    uint16_t target_experts[40 * 8]{};
};

// On-policy DFlash2 distillation sequence: full tokens[0..L-1] (L = prompt_len + gen_len),
// per-slot int8 quantized captured trunk `mixed` [L-1, 5, 2048] (layers 20,24,28,32,36),
// and target top-16 (id, fp16 logit) for the gen_len decode positions [prompt_len-1 .. L-2].
struct DFlashTrainSeq {
    uint32_t prompt_len = 0;
    uint32_t gen_len = 0;
    std::vector<int32_t> tokens;
    std::vector<uint16_t> hid_scales_f16;
    std::vector<int8_t> hid_q8;
    std::vector<int32_t> top16_ids;
    std::vector<uint16_t> top16_logits_f16;
};

// One on-policy MTP-distillation training record (see tools/dump_mtp_traces.mm for the binary layout).
// h_main = trunk layer-39 4-stream hidden state at `pos` (fp16 bits), tok_in = token paired with it by the MTP head,
// top32_* = trunk top-32 logits (descending) predicting next_tok at pos+1, draft[k] = greedy depth-(k+1) MTP draft
// for tokens t+1..t+3 (diagnostics only).
struct TraceStep {
    uint32_t pos = 0;
    int32_t tok_in = 0;
    int32_t next_tok = 0;
    uint16_t h_main[8192] = {};
    int32_t top32_ids[32] = {};
    uint16_t top32_logits[32] = {};
    int32_t draft[3] = {-1, -1, -1};
};
// Step-level MtpHead golden: same (h_in, tok_in) fed to the C++ head at `pos`; h_out = post-MoE 4-stream state.
struct TraceGolden {
    uint32_t pos = 0;
    int32_t tok_in = 0;
    uint16_t h_in[8192] = {};
    uint16_t h_out[8192] = {};
    int32_t top32_ids[32] = {};
    uint16_t top32_logits[32] = {};
};
// Q4M2 compact records (per-stream symmetric int8 h_main: scale = fp16(max_abs/127) per 2048-float stream).
struct TraceContextRow {
    uint32_t pos = 0;
    int32_t tok_in = 0;
    int32_t next_tok = 0;
    uint16_t h_scales[4] = {};
    int8_t h_q8[8192] = {};
};
struct TraceDecodeRow {
    uint32_t pos = 0;
    int32_t tok_in = 0;
    int32_t next_tok = 0;
    uint16_t h_scales[4] = {};
    int8_t h_q8[8192] = {};
    int32_t top32_ids[32] = {};
    uint16_t top32_logits[32] = {};
};
static_assert(sizeof(TraceContextRow) == 8212, "TraceContextRow size");
static_assert(sizeof(TraceDecodeRow) == 8404, "TraceDecodeRow size");

class Qwen4Engine {
public:
    Qwen4Engine();
    ~Qwen4Engine();
    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    // Opens the model (mmap), compiles all pipelines, wraps weights (per-tensor windows only; PLE n-gram
    // shards are never wrapped for the GPU) and allocates activations + caches for `max_seq_len` tokens
    // (must be a positive multiple of 4).
    bool init(const std::string& model_dir, const std::string& shaders_dir, uint32_t max_seq_len = 4096,
              std::string* err = nullptr);

    // Zeroes GDN/PLE recurrent state, resets position and PLE n-gram history. KV caches need no clearing.
    void reset_cache();

    // Appends `len` prompt tokens (chunks of <= kPrefillChunk = 512) and returns the greedy next token. Call
    // reset_cache() first for a new sequence. total_ms may be null.
    bool prefill(const int32_t* prompt_ids, size_t len, int32_t* out_first_token, double* total_ms,
                 std::string* err);

    // One decode step (M=1): consumes token_id, returns greedy next token. step_ms = host wall time of the whole
    // step (encode + GPU + readback). dump (optional) captures per-layer diagnostics at the cost of 40 extra tiny
    // dispatches; dump == nullptr emits zero extra work.
    bool decode_one(int32_t token_id, int32_t* out_next_token, double* step_ms, std::string* err,
                    LayerDump* dump = nullptr);

    // Opt-in independent sequence slots (one allocation per engine, 1..8 slots). KV capacity is
    // batch_max_seq per slot, a multiple of 4 <= max_seq_len(). Like the single-stream API, these
    // calls must be serialized on this engine. They do not consume or reset the single-stream KV.
    bool init_batch_slots(uint32_t max_batch, uint32_t batch_max_seq, std::string* err = nullptr);
    bool reset_batch_slot(uint32_t lane, std::string* err = nullptr);
    // Forks a valid slot at its current position; unused capacity and inactive banks are not copied.
    bool copy_batch_slot(uint32_t src_lane, uint32_t dst_lane, std::string* err = nullptr);
    // Replaces this slot's sequence using the ordinary prefill kernels. Optional greedy token and logits.
    bool prefill_batch_slot(uint32_t lane, const std::vector<int32_t>& ids, int32_t* out_first_token,
                            std::vector<float>* out_logits = nullptr, std::string* err = nullptr);
    bool prefill_batch_slot_topk(uint32_t lane, const std::vector<int32_t>& ids,
                                 std::vector<TopKItem>& out_top32, std::string* err = nullptr);

    struct BatchStepTiming {
        double ple_gather_ms = 0;       // CPU PLE n-gram lookup + gather across the active lanes
        double encode_ms = 0;           // CPU command encoding, including begin()
        double stateful_encode_ms = 0;  // CPU time in the per-row stateful dispatch phases (incl. barriers)
        double submit_wait_ms = 0;      // host submit + wait wall time, not isolated GPU execution time
        uint32_t stateful_dispatches = 0;
    };
    // One decode token per distinct lane; lanes may be in any order and at different positions.
    // Results and logits rows follow the input order. No drafting, verification or rollback.
    bool decode_batch_step(const std::vector<uint32_t>& lanes, const std::vector<int32_t>& tokens,
                           std::vector<int32_t>& out_next_tokens, std::string* err = nullptr,
                           BatchStepTiming* timing = nullptr);
    // 32 (logit, ID) pairs per active row, ordered by descending logit then ascending ID.
    bool decode_batch_step_topk(const std::vector<uint32_t>& lanes, const std::vector<int32_t>& tokens,
                                std::vector<TopKItem>& out_top32, std::string* err = nullptr,
                                BatchStepTiming* timing = nullptr);
    const float* last_batch_logits(uint32_t row) const;  // null if unavailable; valid until the next batch call

    // ---- MoE calibration capture ----
    // Called once per layer l = 0..39 for each chunk of M tokens (M in 1..4), right after router + select.
    // x_in: M*2048 floats (post-HC-norm input to switch_mlp), topk_ids: M*8 int32, topk_w: M*8 floats.
    // Pointers are only valid during the call.
    struct MoeCalibCallback {
        std::function<void(uint32_t layer, uint32_t M, const float* x_in, const int32_t* topk_ids,
                           const float* topk_w)>
            fn;
    };
    // reset_cache() then feeds prompt_ids in chunks of M = 4 (tail <= 4) through the non-fused MoE path, flushing
    // the command buffer after each layer's MoE so the callback sees that layer's data. Normal inference unaffected.
    bool run_prefill_with_moe_calib(const int32_t* prompt_ids, size_t len, const MoeCalibCallback& cb,
                                    std::string* err);

    // GDN-only capture, after each chunk completes. Pointers are valid during fn only.
    // x: FP32 [M,2048], y: FP32 [M,32,128] before gated RMSNorm, norm_w: raw BF16 [128].
    struct GdnCalibCallback {
        std::function<void(uint32_t layer, uint32_t base, uint32_t M, const float* x,
                           const float* y, const uint16_t* norm_w)> fn;
    };
    static constexpr uint32_t kGdnCalibChunk = 256;
    // Resets cache, prefills in chunks, skips capture for any M=1 tail (no materialized gy).
    bool run_prefill_with_gdn_calib(const int32_t* prompt_ids, size_t len, const GdnCalibCallback& cb,
                                    std::string* err);

    // Production attention calibration: reset cache and use normal prefill with the loaded
    // attention override and unit-scale LoRA. Capture sorted, unique token positions.
    // Once per target layer, fn sees FP32 [32,2048] mixed (before GDN qkv / QSA q)
    // and/or [32,4096] qgated (before QSA o). A non-target input is null.
    // Rows follow positions; pointers are valid only during fn.
    using AttnCalibPositions = std::array<uint32_t, 32>;
    using AttnCalibCallback = std::function<void(uint32_t layer, const float* mixed, const float* qgated)>;
    bool run_prefill_with_attn_calib(const int32_t* prompt_ids, size_t len, const AttnCalibPositions& positions,
                                     const AttnCalibCallback& fn, std::string* err);

    // Logits of the most recent step that produced a token (valid until the next step). 248320 floats.
    const float* last_logits() const;
    size_t vocab_size() const { return 248320; }
    uint32_t position() const;  // tokens currently in the caches
    uint32_t max_seq_len() const;
    // True when trunk QSA K/V are cached as Q8/g64 symmetric (env QWEN4_KV_Q8=1 / --kv-q8; default FP16).
    bool kv_q8() const;

    static constexpr int32_t kEosEndoftext = 248044;
    static constexpr int32_t kEosImEnd = 248046;
    static constexpr bool is_eos_token(int32_t id) { return id == kEosEndoftext || id == kEosImEnd; }

    static size_t rss_bytes();
    static size_t phys_footprint_bytes();      // TASK_VM_INFO.phys_footprint
    size_t metal_allocated_bytes() const;      // MTLDevice currentAllocatedSize
    static double rss_mib() { return static_cast<double>(rss_bytes()) / (1024.0 * 1024.0); }

    // ---- Milestone B4: MTP speculative decoding ----
    // Like prefill() (chunks of <= 512) but also captures the layer-39 hidden states and primes the MTP head's KV
    // with (h[i], token[i+1]) pairs. Call reset_cache() first. Returns the greedy first token.
    bool prefill_with_mtp(const int32_t* prompt_ids, size_t len, int32_t* out_first_token, double* total_ms,
                          std::string* err, bool defer_mtp_prime = false);
    // Runs a pending deferred MTP prime (see defer_mtp_prime). Implicitly done by every entry point that needs the
    // MTP KV (prefill*, decode_*, save_prefix); restore_prefix/reset_cache discard it.
    bool flush_mtp_prime(std::string* err = nullptr);
    // State of the most recent think marker in the live prefix, including restored tokens.
    bool prompt_in_think() const;
    using TokenCallback = std::function<bool(int32_t token_id)>;
    // Generates up to max_new_tokens tokens FOLLOWING first_token (first_token itself is not appended), greedy-
    // exact w.r.t. decode_one when sp.temperature <= 0 and lossless rejection-sampled when sp.temperature > 0.
    // Sampled proposals are enabled unless QWEN4_SAMPLED_DRAFT=0 selects the B5 point-mass draft.
    // Requires a preceding prefill_with_mtp().
    bool decode_speculative_ex(int32_t first_token, uint32_t max_new_tokens, const SamplingParams& sp,
                               std::mt19937_64& rng, std::vector<int32_t>* out_tokens, SpecStats* stats,
                               std::string* err, bool stop_on_eos = true,
                               const TokenCallback& on_token = nullptr, const GenParams& params = GenParams::from_env());
    bool decode_speculative(int32_t first_token, uint32_t max_new_tokens, std::vector<int32_t>* out_tokens,
                            SpecStats* stats, std::string* err, bool stop_on_eos = false);
    // Optional per-token classification flags (DeerTokenFlag bitmask, size kVocab) for DEER v2 boilerplate & code guards.
    void set_deer_token_flags(std::vector<uint8_t> flags);
    // Component-level GPU timing breakdown for Milestone B4 (M=4 verify, M=1/3 MTP draft, unique experts).
    bool profile_b4(const int32_t* prompt_ids, size_t len, std::string* report, std::string* err);

    // Offline Kill Gate 0B trace dumper: runs greedy M=1 decode and logs DFlash2 top-32 marginals + target experts.
    bool dump_dflash_trace(const int32_t* prompt_ids, size_t len, uint32_t max_steps,
                           std::vector<DFlashTraceStep>* out_steps, std::string* err);
    // On-policy DFlash2 distillation dumper: runs fast greedy decode_speculative then captures exact trunk
    // hidden states (slots 0..4) for [0..L-2] and target top-16 logits for [prompt_len-1..L-2].
    bool dump_dflash_train_seq(const int32_t* prompt_ids, size_t len, uint32_t max_new_tokens,
                               DFlashTrainSeq* out, std::string* err);

    // ---- In-memory radix prefix cache ----
    size_t radix_prefix_cache_nodes() const;
    size_t radix_prefix_cache_bytes() const;
    size_t radix_shared_bytes_saved() const;

    // Snapshots the complete engine state (GDN/PLE state, QSA KV + indexer caches, MTP state, last logits/token).
    // `tokens[0..len)` must be exactly what has been prefilled (len == position()); call right after prefill() or
    // prefill_with_mtp(), before further decode steps.
    bool save_prefix(const int32_t* tokens, size_t len, std::string* err = nullptr);
    // Restores the longest cached snapshot whose tokens are an exact prefix of tokens[0..len) (cached_len <= len)
    // and returns cached_len (0 = no match, engine state untouched). The caller then prefills only the remaining
    // len - cached_len tokens (no reset_cache() in between). *out_last_token = greedy token that followed the
    // cached prefix (the final answer when cached_len == len, in which case last_logits() is valid too).
    size_t restore_prefix(const int32_t* tokens, size_t len, int32_t* out_last_token = nullptr,
                          std::string* err = nullptr);

    // ---- Disk prefix cache (persists snapshots across restarts; see prefix_cache_disk.h) ----
    // Enabled automatically at init() when env QWEN4_PREFIX_CACHE_DIR is set (size: QWEN4_PREFIX_CACHE_DISK_MIB,
    // default 4096). Fingerprint = model dir + QWEN4_MTP_OVERRIDE (+ LoRA/attn override, + kv_q8).
    bool enable_disk_prefix_cache(const std::string& dir, size_t max_mib, std::string* err = nullptr);
    // Telemetry of the most recent restore_prefix() call: "none" | "ram" | "disk".
    const char* last_prefix_restore_source() const;
    double last_prefix_disk_restore_ms() const;
    double last_prefix_disk_save_ms() const;  // most recent successful disk save
    size_t disk_prefix_cache_entries() const;
    size_t disk_prefix_cache_bytes() const;

    // ---- MTP distillation traces ----
    // reset_cache + prefill_with_mtp(prompt) then up to max_new exact M=1 target steps. tok_0 is the greedy prefill
    // token; every later token is drawn from the target's top-32 with `sp`/`rng`. Step t records the pair
    // (h_main at pos P-1+t, tok_t) -> target top-32 for tok_{t+1}. Stops early after an EOS token or at max_seq.
    // The MTP head is run (depth-3 greedy chain) at every step for acceptance diagnostics; the first
    // `golden_steps` steps additionally append a TraceGolden (golden may be null).
    bool dump_trace_sequence(const int32_t* prompt_ids, size_t len, uint32_t max_new, const SamplingParams& sp,
                             std::mt19937_64& rng, std::vector<TraceStep>* steps, std::vector<TraceGolden>* golden,
                             uint32_t golden_steps, std::string* err, bool run_diag = true);
    // ---- Compact Q4M2 trace helpers (shared-prefix dedup, per-stream symmetric int8 h_main) ----
    // capture_prefix_trace: reset_cache + prefill prefix (2 <= len <= prefill chunk) + save_prefix; fills the
    // prefix_len-1 context rows (pos 0..prefix_len-2).
    bool capture_prefix_trace(const int32_t* prefix_ids, size_t prefix_len, std::vector<TraceContextRow>* out_rows,
                              std::string* err);
    // dump_trace_with_prefix: restore_prefix (prefix_len > 0; the prefix must have been saved) + prefill suffix,
    // tail_rows covers pos prefix_len-1 .. prefix_len+suffix_len-2 (suffix_len rows; suffix_len-1 if prefix_len==0),
    // then the exact M=1 decode loop. d*/n* diag counters are ACCUMULATED (only when run_diag).
    bool dump_trace_with_prefix(const int32_t* prefix_ids, size_t prefix_len, const int32_t* suffix_ids,
                                size_t suffix_len, uint32_t max_new, const SamplingParams& sp, std::mt19937_64& rng,
                                std::vector<TraceContextRow>* tail_rows, std::vector<TraceDecodeRow>* decode_rows,
                                bool run_diag, uint64_t* out_d1, uint64_t* out_d2, uint64_t* out_d3,
                                uint64_t* out_n1, uint64_t* out_n2, uint64_t* out_n3, std::string* err);
    void clear_prefix_cache();

    static constexpr uint32_t kPrefillChunk = 2048u;  // max rows per prefill step (spec verify stays at 4)

private:
    bool prefill_batch_slot_impl(uint32_t lane, const std::vector<int32_t>& ids, int32_t* out_first_token,
                                 std::vector<float>* out_logits, std::vector<TopKItem>* out_top32, std::string* err);
    bool decode_batch_step_impl(const std::vector<uint32_t>& lanes, const std::vector<int32_t>& tokens,
                                 std::vector<int32_t>* out_next_tokens, std::vector<TopKItem>* out_top32,
                                 std::string* err, BatchStepTiming* timing);
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace qwen4
