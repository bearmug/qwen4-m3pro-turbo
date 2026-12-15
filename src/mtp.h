// mtp.h - Multi-Token-Prediction head (mtp.* tensors): fuse(embedding, hidden) -> 1 QSA layer with
// MoE MLP, both wrapped in HyperConnections; optional mixer -> lm_head for M == 1.
// Plain C++ header (pimpl); implementation in mtp.mm (Objective-C++).
#pragma once
#include <cstdint>
#include <memory>
#include <vector>
#include <string>
#include "metal_ctx.h"
#include "sampler.h"

namespace qwen4 {
class SafetensorsModel;

struct MtpSharedWeights {
    TensorGpuView emb_w, emb_s, emb_b;
    uint32_t emb_bits = 8, emb_gs_shift = 6, emb_w_stride = 512, emb_s_stride = 32;
    TensorGpuView lm_w, lm_s, lm_b;
    uint32_t lm_bits = 6, lm_gs_shift = 6, lm_w_stride = 384, lm_s_stride = 32, lm_N = 248320;
    float inv_freq[32]{};
};
struct DraftLmView {
    TensorGpuView w, s, b;
    uint32_t N = 0, remap_cut = 0, spec_base = 248044u;
    uint32_t bits = 0, gs_shift = 6, w_stride = 0, s_stride = 0;
};
// kc/vc: [2 heads][offset][256] float; ikc: [offset][128] FP16 bits; bkeys: [offset/4][128] FP16 bits.
struct MtpStateSnapshot {
    uint32_t offset = 0;
    std::vector<float> kc, vc;
    std::vector<uint16_t> ikc, bkeys;
};


class MtpHead {
public:
    enum class DraftOutput { None, Argmax, Top32, Logits };
    enum class DraftVocabTier { T64K = 0, T98K = 1, TFull = 2 };

    MtpHead();
    ~MtpHead();
    MtpHead(const MtpHead&) = delete;
    MtpHead& operator=(const MtpHead&) = delete;

    bool init(MetalCtx& ctx, const SafetensorsModel& model, const MtpSharedWeights& shared,
              uint32_t max_seq_len, std::string* err);
    void reset();
    uint32_t offset() const;
    void set_offset(uint32_t off);
    void reset_vocab_monitor();
    void observe_tokens(const int32_t* toks, size_t n);
    struct VocabMonitorState {
        DraftVocabTier tier = DraftVocabTier::T64K;
        uint32_t vocab_switches = 0;
        uint8_t win[64]{};
        uint32_t win_pos = 0, win_len = 0, miss64 = 0, miss98 = 0;
    };
    VocabMonitorState save_vocab_monitor() const;
    void restore_vocab_monitor(const VocabMonitorState& st);
    uint32_t active_draft_vocab() const;
    uint32_t vocab_switches() const;
    DraftLmView draft_lm_view() const;

    // Encodes M in [1..512] steps into `batch` (caller owns begin/end_and_wait). M >= 9 uses the batched
    // prefill paths (GEMM prefill, dense prefill SDPA, grouped MoE).
    // h_in_addr: [M, 8192] float32 (4 streams x 2048).
    // tok_ids_addr: GPU address of [M] int32 token IDs.
    // h_out_addr: [M, 8192] float32 (post-MoE hc_apply_write 4-stream state).
    // If compute_argmax is true (only valid when M == 1), runs mixer -> lm_head -> argmax and writes
    // the greedy int32 token ID to out_tok_addr (GPU address of an int32).
    // Advances the internal KV offset by M.
    bool encode_step(Metal4Batch& batch, uint32_t M, uint64_t h_in_addr, uint64_t tok_ids_addr,
                     uint64_t h_out_addr, bool compute_argmax, uint64_t out_tok_addr, std::string* err);
    // Top32/Logits produce CPU-visible results in owned scratch (read after batch completion).
    bool encode_step(Metal4Batch& batch, uint32_t M, uint64_t h_in_addr, uint64_t tok_ids_addr,
                     uint64_t h_out_addr, DraftOutput output, uint64_t out_tok_addr, std::string* err);
    SparseDist read_sparse_distribution(const SamplingParams& sp) const;
    // Raw (un-normalized) top-32 logits of the last DraftOutput::Top32 step, sorted descending (ids -1 = empty).
    void read_top32_raw(int32_t* ids, float* vals) const;
    // GPU-sampled draft step: Top32 draft + sample_top32_gpu in the same batch (no CPU sync). Writes the sampled
    // token to out_tok_addr and the 32 candidates to saved slot [0..2]; read after completion via read_saved_sparse.
    bool encode_step_sampled_gpu(Metal4Batch& batch, uint64_t h_in_addr, uint64_t tok_ids_addr, uint64_t h_out_addr,
                                 uint64_t out_tok_addr, uint32_t saved_slot, const SamplingParams& sp, float u,
                                 std::string* err);
    SparseDist read_saved_sparse(uint32_t saved_slot, const SamplingParams& sp) const;
    CandidateDist read_full_distribution(const SamplingParams& sp) const;

    // Prefix-cache snapshot of the active KV state (rows [0..offset) of kc/vc/ikc and offset/4 pooled blocks).
    // Caller must ensure all GPU work touching the cache has completed (buffers are CPU-visible shared memory).
    bool save_state(MtpStateSnapshot* out, std::string* err = nullptr) const;
    bool restore_state(const MtpStateSnapshot& st, std::string* err = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
}  // namespace qwen4
