// model_config.h - verified Qwen4 (qwen4_moe) text-model constants + config.json validation.
#pragma once
#include <cmath>
#include <cstdint>
#include <string>

#include "json_mini.h"

namespace qwen4 {

// ---- Verified constants (config.json "text_config") ----
inline constexpr int   kHiddenSize = 2048;
inline constexpr int   kNumHiddenLayers = 40;
inline constexpr int   kVocabSize = 248320;
inline constexpr int   kFullAttentionInterval = 4;
inline constexpr float kRmsNormEps = 1e-6f;
inline constexpr bool  kTieWordEmbeddings = false;

// Hyper-connections
inline constexpr int kHcCount = 4;
inline constexpr int kHcLowrank = 256;

// QSA (full attention)
inline constexpr int   kNumAttentionHeads = 16;
inline constexpr int   kNumKeyValueHeads = 2;
inline constexpr int   kHeadDim = 256;
inline constexpr float kPartialRotaryFactor = 0.25f;
inline constexpr int   kRopeDim = 64;  // head_dim * partial_rotary_factor
inline constexpr float kRopeTheta = 10000000.0f;
inline constexpr int   kMropeSection[3] = {11, 11, 10};
inline constexpr bool  kMropeInterleaved = true;
inline constexpr int   kIndexerNHeads = 4;
inline constexpr int   kIndexerKvHeads = 1;
inline constexpr int   kIndexerHeadDim = 128;
inline constexpr int   kIndexerBudget = 2048;
inline constexpr int   kIndexerCompressRatio = 4;

// GDN (linear attention)
inline constexpr int kLinearNumKeyHeads = 16;
inline constexpr int kLinearNumValueHeads = 32;
inline constexpr int kLinearKeyHeadDim = 128;
inline constexpr int kLinearValueHeadDim = 128;
inline constexpr int kLinearConvKernelDim = 4;

// MoE
inline constexpr int kNumExperts = 256;
inline constexpr int kNumExpertsPerTok = 8;
inline constexpr int kMoeIntermediateSize = 512;
inline constexpr int kSharedExpertIntermediateSize = 512;

// PLE (0-based layer index; config ple_layer_ids = [2] is 1-based)
inline constexpr int kPleLayerIdx = 1;
inline constexpr int kNgramSize = 3;
inline constexpr int64_t kNgramVocabSizeBase = 10000000;
inline constexpr int kSplitNgramParts = 128;
inline constexpr int kHeadsPerNgram = 8;
inline constexpr int kPleConvKernelSize = 4;
inline constexpr int kPleEmbedDim = 2048;

// MTP
inline constexpr int   kMtpNumHiddenLayers = 1;
inline constexpr float kMtpRopeTheta = 10000000.0f;

// Checkpoint facts
inline constexpr int      kExpectedTensorCount = 2927;
inline constexpr int      kExpectedShardCount = 7;
inline constexpr uint64_t kExpectedTotalBytes = 29962662415ull;

// Layer 3, 7, 11, ... are full-attention (QSA); the rest are GDN.
inline constexpr bool is_full_attention_layer(int layer_idx) {
    return (layer_idx + 1) % kFullAttentionInterval == 0;
}
inline constexpr bool is_ple_layer(int layer_idx) { return layer_idx == kPleLayerIdx; }

// Parsed values from config.json; validate() compares them with the constants above.
struct ModelConfig {
    int hidden_size = 0, num_hidden_layers = 0, vocab_size = 0, full_attention_interval = 0;
    float rms_norm_eps = 0.f;
    bool tie_word_embeddings = true;
    int hc_count = 0, hc_lowrank = 0;
    int num_attention_heads = 0, num_key_value_heads = 0, head_dim = 0;
    float partial_rotary_factor = 0.f, rope_theta = 0.f;
    int mrope_section[3] = {0, 0, 0};
    bool mrope_interleaved = false;
    int indexer_n_heads = 0, indexer_kv_heads = 0, indexer_head_dim = 0, indexer_budget = 0,
        indexer_compress_ratio = 0;
    int linear_num_key_heads = 0, linear_num_value_heads = 0, linear_key_head_dim = 0,
        linear_value_head_dim = 0, linear_conv_kernel_dim = 0;
    int num_experts = 0, num_experts_per_tok = 0, moe_intermediate_size = 0,
        shared_expert_intermediate_size = 0;
    int ple_layer_id_1based = 0, ngram_size = 0, split_ngram_parts = 0, heads_per_ngram = 0,
        ple_conv_kernel_size = 0, ple_embed_dim = 0;
    int64_t ngram_vocab_size_base = 0;
    int mtp_num_hidden_layers = 0;
    float mtp_rope_theta = 0.f;
    std::vector<bool> layer_is_full;  // from layer_types

    // Parse from the config.json root. Returns false and sets err on malformed JSON shape.
    bool parse(const jm::Value& root, std::string* err) {
        try {
            const jm::Value* tc = root.find("text_config");
            if (!tc) { if (err) *err = "config.json: no text_config"; return false; }
            const jm::Value& t = *tc;
            auto I = [&](const char* k) { return static_cast<int>(t.get(k).as_int()); };
            auto F = [&](const char* k) { return static_cast<float>(t.get(k).as_double()); };
            hidden_size = I("hidden_size");
            num_hidden_layers = I("num_hidden_layers");
            vocab_size = I("vocab_size");
            full_attention_interval = I("full_attention_interval");
            rms_norm_eps = F("rms_norm_eps");
            tie_word_embeddings = t.get("tie_word_embeddings").as_bool();
            hc_count = I("hc_count");
            hc_lowrank = I("hc_lowrank");
            num_attention_heads = I("num_attention_heads");
            num_key_value_heads = I("num_key_value_heads");
            head_dim = I("head_dim");
            partial_rotary_factor = F("partial_rotary_factor");
            const jm::Value& rp = t.get("rope_parameters");
            rope_theta = static_cast<float>(rp.get("rope_theta").as_double());
            const jm::Value& ms = rp.get("mrope_section");
            for (int k = 0; k < 3; ++k) mrope_section[k] = static_cast<int>(ms.at(k).as_int());
            mrope_interleaved = rp.get("mrope_interleaved").as_bool();
            indexer_n_heads = I("indexer_n_heads");
            indexer_kv_heads = I("indexer_kv_heads");
            indexer_head_dim = I("indexer_head_dim");
            indexer_budget = I("indexer_budget");
            indexer_compress_ratio = I("indexer_compress_ratio");
            linear_num_key_heads = I("linear_num_key_heads");
            linear_num_value_heads = I("linear_num_value_heads");
            linear_key_head_dim = I("linear_key_head_dim");
            linear_value_head_dim = I("linear_value_head_dim");
            linear_conv_kernel_dim = I("linear_conv_kernel_dim");
            num_experts = I("num_experts");
            num_experts_per_tok = I("num_experts_per_tok");
            moe_intermediate_size = I("moe_intermediate_size");
            shared_expert_intermediate_size = I("shared_expert_intermediate_size");
            ple_layer_id_1based = static_cast<int>(t.get("ple_layer_ids").at(0).as_int());
            ngram_size = I("ngram_size");
            ngram_vocab_size_base = t.get("ngram_vocab_size_base").as_int();
            split_ngram_parts = I("split_ngram_parts");
            heads_per_ngram = I("heads_per_ngram");
            ple_conv_kernel_size = I("ple_conv_kernel_size");
            ple_embed_dim = I("ple_embed_dim");
            const jm::Value& mtp = t.get("mtp");
            mtp_num_hidden_layers = I("mtp_num_hidden_layers");
            mtp_rope_theta = static_cast<float>(mtp.get("rope_theta").as_double());
            layer_is_full.clear();
            for (const jm::Value& lt : t.get("layer_types").arr)
                layer_is_full.push_back(lt.as_str() == "full_attention");
        } catch (const std::exception& e) {
            if (err) *err = std::string("config.json parse: ") + e.what();
            return false;
        }
        return true;
    }

    // Compare against compile-time constants. Returns false and describes the first mismatch.
    bool validate(std::string* err) const {
        auto bad = [&](const char* what) {
            if (err) *err = std::string("config mismatch: ") + what;
            return false;
        };
#define Q4_EQ(a, b) if (!((a) == (b))) return bad(#a)
        Q4_EQ(hidden_size, kHiddenSize);
        Q4_EQ(num_hidden_layers, kNumHiddenLayers);
        Q4_EQ(vocab_size, kVocabSize);
        Q4_EQ(full_attention_interval, kFullAttentionInterval);
        Q4_EQ(rms_norm_eps, kRmsNormEps);
        Q4_EQ(tie_word_embeddings, kTieWordEmbeddings);
        Q4_EQ(hc_count, kHcCount);
        Q4_EQ(hc_lowrank, kHcLowrank);
        Q4_EQ(num_attention_heads, kNumAttentionHeads);
        Q4_EQ(num_key_value_heads, kNumKeyValueHeads);
        Q4_EQ(head_dim, kHeadDim);
        Q4_EQ(partial_rotary_factor, kPartialRotaryFactor);
        Q4_EQ(static_cast<int>(static_cast<float>(head_dim) * partial_rotary_factor), kRopeDim);
        Q4_EQ(rope_theta, kRopeTheta);
        Q4_EQ(mrope_section[0], kMropeSection[0]);
        Q4_EQ(mrope_section[1], kMropeSection[1]);
        Q4_EQ(mrope_section[2], kMropeSection[2]);
        Q4_EQ(mrope_interleaved, kMropeInterleaved);
        Q4_EQ(indexer_n_heads, kIndexerNHeads);
        Q4_EQ(indexer_kv_heads, kIndexerKvHeads);
        Q4_EQ(indexer_head_dim, kIndexerHeadDim);
        Q4_EQ(indexer_budget, kIndexerBudget);
        Q4_EQ(indexer_compress_ratio, kIndexerCompressRatio);
        Q4_EQ(linear_num_key_heads, kLinearNumKeyHeads);
        Q4_EQ(linear_num_value_heads, kLinearNumValueHeads);
        Q4_EQ(linear_key_head_dim, kLinearKeyHeadDim);
        Q4_EQ(linear_value_head_dim, kLinearValueHeadDim);
        Q4_EQ(linear_conv_kernel_dim, kLinearConvKernelDim);
        Q4_EQ(num_experts, kNumExperts);
        Q4_EQ(num_experts_per_tok, kNumExpertsPerTok);
        Q4_EQ(moe_intermediate_size, kMoeIntermediateSize);
        Q4_EQ(shared_expert_intermediate_size, kSharedExpertIntermediateSize);
        Q4_EQ(ple_layer_id_1based - 1, kPleLayerIdx);
        Q4_EQ(ngram_size, kNgramSize);
        Q4_EQ(ngram_vocab_size_base, kNgramVocabSizeBase);
        Q4_EQ(split_ngram_parts, kSplitNgramParts);
        Q4_EQ(heads_per_ngram, kHeadsPerNgram);
        Q4_EQ(ple_conv_kernel_size, kPleConvKernelSize);
        Q4_EQ(ple_embed_dim, kPleEmbedDim);
        Q4_EQ(mtp_num_hidden_layers, kMtpNumHiddenLayers);
        Q4_EQ(mtp_rope_theta, kMtpRopeTheta);
#undef Q4_EQ
        if (static_cast<int>(layer_is_full.size()) != kNumHiddenLayers) return bad("layer_types.size");
        for (int l = 0; l < kNumHiddenLayers; ++l)
            if (layer_is_full[static_cast<size_t>(l)] != is_full_attention_layer(l)) return bad("layer_types[l]");
        return true;
    }
};

}  // namespace qwen4
