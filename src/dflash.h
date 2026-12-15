// dflash.h - DFlash2 parallel block-drafting engine.
// Loads BF16 checkpoint -> quantizes projections to Q4_g64 in RAM (~150 MiB total),
// maintains sliding-window FP16 KV rings, and drafts K <= 7 tokens in a single Metal 4 pass.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "metal_ctx.h"
#include "mtp.h"
#include "sampler.h"

namespace qwen4 {

class DFlashDraft {
public:
    static constexpr uint32_t kMaxTargetLayers = 8;
    static constexpr uint32_t kBlockSize = 8;
    static constexpr uint32_t kMaxDraftK = kBlockSize - 1;  // 7

    DFlashDraft();
    ~DFlashDraft();
    DFlashDraft(const DFlashDraft&) = delete;
    DFlashDraft& operator=(const DFlashDraft&) = delete;

    bool init(MetalCtx& ctx, const std::string& dflash_dir, const MtpSharedWeights& shared, std::string* err);
    bool loaded() const;
    void reset();

    uint32_t num_target_layers() const;
    uint32_t num_draft_layers() const;
    uint32_t sliding_window() const;
    uint32_t mask_token_id() const;
    uint32_t ctx_len() const;
    void set_ctx_len(uint32_t len);
    // Returns 0..num_target_layers-1 if trunk_layer should capture `mixed`, else -1.
    int capture_slot_for_trunk_layer(uint32_t trunk_layer) const;
    size_t stage_row_floats() const;

    // Copies trunk `mixed` [M, 2048] into `stage_addr` at slot [0..num_target_layers-1].
    void encode_capture(Metal4Batch& batch, uint32_t M, uint32_t slot, uint64_t mixed_addr, uint64_t stage_addr) const;

    // Commits `rows` (1..2048) captured target hidden rows starting at `stage_addr` into DFlash KV rings at `start_pos`.
    bool encode_context(Metal4Batch& batch, uint32_t start_pos, uint32_t rows, uint64_t stage_addr, std::string* err);

    // Generates `draft_k` (1..7) draft tokens following `anchor_tok` at position `ctx_pos` (`== ctx_len()`).
    // Writes `draft_1..draft_k` starting at `out_toks_addr + 4` (caller places `anchor_tok` at slot 0).
    // When `sp != nullptr && sp->temperature > 0` and `use_top32(*sp)`, draws top-32 GPU samples using `u_draws[0..draft_k-1]`
    // and stores sparse candidate lists readable via `read_saved_sparse(k, *sp)`.
    bool encode_draft(Metal4Batch& batch, uint32_t draft_k, int32_t anchor_tok, uint32_t ctx_pos,
                      const DraftLmView* lm_override, uint64_t out_toks_addr, const SamplingParams* sp,
                      const float* u_draws, std::string* err);

    struct Marginals {
        uint32_t draft_k = 0;
        std::vector<int32_t> linear_toks;   // [draft_k]
        std::vector<int32_t> top32_ids;     // [draft_k * 32]
        std::vector<float> top32_logits;    // [draft_k * 32]
        std::vector<float> logsumexp;       // [draft_k]
        std::vector<uint16_t> sel_h_f16;    // [draft_k * 256] (empty if !has_selector)
    };
    bool read_marginals(uint32_t draft_k, uint32_t lm_N, const int32_t* linear_toks, Marginals* out) const;
    // Fast post-draft top-32 softmax probability of each proposed token `draft_toks[0..draft_k-1]`.
    bool read_draft_probs(uint32_t draft_k, const int32_t* draft_toks, float* out_probs, float tau = 1.0f) const;
    bool has_selector() const;

    SparseDist read_saved_sparse(uint32_t slot, const SamplingParams& sp) const;
    CandidateDist read_full_distribution(uint32_t row, uint32_t N, uint32_t remap_cut, uint32_t spec_base,
                                         const SamplingParams& sp) const;

    bool save_state(uint32_t* out_ctx_len, std::vector<uint16_t>* out_kc, std::vector<uint16_t>* out_vc,
                    std::string* err) const;
    bool restore_state(uint32_t ctx_len, const std::vector<uint16_t>& kc, const std::vector<uint16_t>& vc,
                       std::string* err);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace qwen4
