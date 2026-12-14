// On-disk prefix cache codec/store (pure C++20 + POSIX). File format "Q4PC0001".
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct PrefixSnapData {
  std::vector<int32_t> toks;
  uint32_t pos = 0, cur_slot = 0, ple_slot = 0;
  int64_t ple_hist[2] = {0, 0};
  int32_t last_tok = 0;
  std::vector<float> logits, last_h, ple_conv;
  std::vector<std::vector<float>> conv, rec;
  std::vector<std::vector<uint16_t>> ikc, bkeys, kc, vc;
  // N3 Q8/g64 trunk K/V (kv_q8 == true): kc/vc above are then per-layer EMPTY; the QSA layers store int8 [2,len,256]
  // in kc8/vc8 and FP16 scale bits [2,len,4] in kcs/vcs (GDN layers empty). Persisted with header flag bit 0.
  bool kv_q8 = false;
  std::vector<std::vector<int8_t>> kc8, vc8;
  std::vector<std::vector<uint16_t>> kcs, vcs;
  std::vector<std::vector<int32_t>> ipos;
  uint32_t mtp_offset = 0;
  std::vector<float> mtp_kc, mtp_vc;
  std::vector<uint16_t> mtp_ikc, mtp_bkeys;
  uint32_t dflash_ctx_len = 0;
  std::vector<uint16_t> dflash_kc, dflash_vc;
  size_t byte_size() const;
};

class DiskPrefixCache {
 public:
  static uint64_t compute_model_fingerprint(const std::string& model_dir,
                                            const std::string& mtp_override_path,
                                            const std::string& lora_path = "",
                                            float lora_scale = 1.0f,
                                            const std::string& attn_override_path = "",
                                            bool kv_q8 = false,
                                            const std::string& dflash_dir = "");

  bool init(const std::string& dir, uint64_t fp, size_t max_bytes, std::string* err);
  bool save(const PrefixSnapData& s, double* ms, size_t* bytes, std::string* err);
  bool find_longest_match(const int32_t* toks, size_t len, size_t max_seq, size_t* idx,
                          size_t* match_len) const;
  bool load_entry(size_t idx, PrefixSnapData* out, double* ms, size_t* bytes, std::string* err);

  bool enabled() const { return enabled_; }
  size_t entry_count() const { return entries_.size(); }
  size_t total_bytes() const { return total_; }
  std::string entry_path(size_t idx) const { return idx < entries_.size() ? entries_[idx].path : std::string(); }

 private:
  struct Entry {
    std::string path;
    std::vector<int32_t> toks;
    uint64_t file_bytes = 0;
    int64_t mtime_ns = 0;
    uint64_t seq = 0;
  };
  struct ForeignEntry {
    std::string path;
    uint64_t file_bytes = 0;
    int64_t mtime_ns = 0;
    uint64_t seq = 0;
  };
  void evict();
  void drop(size_t idx, bool unlink_file);

  bool enabled_ = false;
  std::string dir_;
  uint64_t fp_ = 0;
  size_t max_bytes_ = 0;
  size_t total_ = 0;
  size_t foreign_bytes_ = 0;
  uint64_t next_seq_ = 1;
  std::vector<Entry> entries_;
  std::vector<ForeignEntry> foreign_;
};

}  // namespace qwen4
