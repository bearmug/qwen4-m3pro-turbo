// safetensors.h - read-only mmap safetensors multi-shard reader.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "json_mini.h"

namespace qwen4 {

struct QuantInfo {
    int bits = 0;         // 0 => not quantized
    int group_size = 0;
    std::string mode;     // e.g. "affine"
    bool quantized() const { return bits > 0; }
};

struct TensorInfo {
    std::string name;
    std::string dtype;            // "F32","BF16","U32",...
    std::vector<int64_t> shape;
    int shard_idx = -1;
    uint64_t data_offset = 0;     // absolute byte offset inside shard file
    uint64_t nbytes = 0;
    const uint8_t* ptr = nullptr; // pointer into the mmap
    QuantInfo quant;              // resolved for tensors belonging to a quantized module
};

struct ShardInfo {
    std::string path;
    const uint8_t* base = nullptr;
    size_t size = 0;              // file size (bytes)
    uint64_t header_len = 0;
};

size_t dtype_bytes(const std::string& dtype);  // 0 if unknown

class SafetensorsModel {
public:
    SafetensorsModel() = default;
    ~SafetensorsModel() { close(); }
    SafetensorsModel(const SafetensorsModel&) = delete;
    SafetensorsModel& operator=(const SafetensorsModel&) = delete;

    // Opens config.json, model.safetensors.index.json and every shard it references.
    bool open(const std::string& model_dir, std::string* err);
    // Opens ONE standalone .safetensors file (no config/index). Tensors get shard_idx 0 and an empty QuantInfo
    // (callers resolve quant from the base model). Used for the MTP override file.
    bool open_single_file(const std::string& path, std::string* err);
    void close();

    size_t tensor_count() const { return tensors_.size(); }
    size_t shard_count() const { return shards_.size(); }
    uint64_t total_mapped_bytes() const { return total_mapped_; }
    const std::vector<ShardInfo>& shards() const { return shards_; }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const TensorInfo* find(const std::string& name) const {
        auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &tensors_[it->second];
    }
    const jm::Value& config() const { return config_; }
    const jm::Value& index() const { return index_; }
    const std::string& dir() const { return dir_; }

    // Global default quant (from config.json "quantization").
    const QuantInfo& default_quant() const { return default_quant_; }
    // Resolve quant for a module prefix (no .weight/.scales/.biases suffix). Per-module override
    // wins, else global default. Returns quantized()==false if the module has no .scales tensor.
    QuantInfo quant_for_module(const std::string& prefix) const;

private:
    std::string dir_;
    std::vector<ShardInfo> shards_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> by_name_;
    uint64_t total_mapped_ = 0;
    jm::Value config_, index_;
    QuantInfo default_quant_;
    std::unordered_map<std::string, QuantInfo> module_quant_;  // explicit overrides (bits==0 => disabled)
};

}  // namespace qwen4
