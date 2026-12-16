// In-memory prefix cache for Q4PC snapshots. No disk codec or Metal linkage required.
#pragma once

#include "prefix_cache_disk.h"

#include <memory>
#include <optional>
#include <string_view>

namespace qwen4 {

// Only the RAM checkpoint's GDN recurrent matrices are quantized.
enum class GdnRecCodec : uint8_t { kFp32 = 0, kFp16 = 1, kBf16 = 2 };
const char* gdn_rec_codec_name(GdnRecCodec codec);
std::optional<GdnRecCodec> parse_gdn_rec_codec(std::string_view name);

// Use one cache per model fingerprint. Externally serialize all calls, including
// lookups: successful matches and restores both refresh the leaf eviction order.
class RadixPrefixCache {
 public:
  struct MatchResult {
    size_t matched_len = 0;
    uint64_t node_id = 0;
    bool exact = false;
  };

  explicit RadixPrefixCache(size_t max_bytes = size_t{1} << 30,
                            GdnRecCodec codec = GdnRecCodec::kFp32);
  ~RadixPrefixCache();
  RadixPrefixCache(const RadixPrefixCache&) = delete;
  RadixPrefixCache& operator=(const RadixPrefixCache&) = delete;

  // Only saved endpoints are hits. IDs survive splits and compaction, but not
  // eviction. Restoring a missing ID leaves *out untouched.
  MatchResult find_longest_match(const int32_t* toks, size_t len) const;
  bool restore(uint64_t node_id, PrefixSnapData* out) const;

  // Reject malformed slices, conflicting shared bytes, or a path that cannot
  // fit even after eviction. Re-inserting an endpoint replaces its checkpoint.
  bool insert(const PrefixSnapData& snap);

  // Drop all endpoints without changing the budget or reusing issued IDs.
  void clear();

  // Payload bytes at the selected precision (also for the flat baseline),
  // excluding allocator/container overhead. The sentinel root is not a node.
  size_t total_bytes() const;
  size_t node_count() const;
  size_t shared_bytes_saved() const;  // flat bytes of all live endpoints minus total_bytes()

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace qwen4
