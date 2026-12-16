#include "prefix_cache_radix.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace qwen4;

namespace {

#define CHECK(expr) do { if (!(expr)) { \
  std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); std::abort(); \
} } while (0)

constexpr size_t kLayers = 40, kQsaLayers = 10;
constexpr size_t kRecLayer = 32 * 128 * 128;
constexpr size_t kPackedBytes = (kLayers - kQsaLayers) * kRecLayer * sizeof(uint16_t);
static_assert(kPackedBytes == 31'457'280);

// Independent payload oracle, including the floor (not ceiling) of n/4.
size_t slice_size(size_t n, bool q8) {
  const size_t kv = q8 ? 2 * 2 * (256 + 4 * 2) : 2 * 2 * 256 * 2;
  return 4 * n + kQsaLayers * ((kv + 128 * 2 + 4) * n + 128 * 2 * (n / 4));
}

size_t state_size(const PrefixSnapData& s) {
  size_t floats = s.logits.size() + s.last_h.size() + s.ple_conv.size() + s.mtp_kc.size() + s.mtp_vc.size();
  for (size_t i = 0; i < kLayers; ++i) floats += s.conv[i].size() + s.rec[i].size();
  return 4 * floats + 2 * (s.mtp_ikc.size() + s.mtp_bkeys.size() + s.dflash_kc.size() + s.dflash_vc.size());
}

size_t flat_size(const PrefixSnapData& s) {
  return state_size(s) + slice_size(s.pos, s.kv_q8);
}

// Generate identical shared rows regardless of total length, with distinct
// second heads, layers, pooled blocks, scale groups and diverging suffixes.
PrefixSnapData make(size_t n, bool q8, size_t fork = 0, int branch = 0, bool full_state = false) {
  PrefixSnapData s;
  s.pos = uint32_t(n);
  s.kv_q8 = q8;
  for (size_t i = 0; i < n; ++i) s.toks.push_back(int32_t(7 * i + 1) + (i >= fork ? 100003 * branch : 0));
  s.last_tok = s.toks.back();
  s.cur_slot = n % 2;
  s.ple_slot = 1 - s.cur_slot;
  s.ple_hist[0] = -(int64_t{1} << 40) + s.last_tok;
  s.ple_hist[1] = (int64_t{1} << 44) + s.last_tok;
  uint32_t seed = uint32_t(s.last_tok);
  auto floats = [&](size_t len) {
    std::vector<float> v(len);
    for (float& x : v) x = float(++seed) * 0.125f;
    return v;
  };
  s.logits = floats(full_state ? 248320 : 67);
  s.last_h = floats(full_state ? 8192 : 23);
  s.ple_conv = floats(full_state ? 9 * 8192 : 29);
  s.mtp_offset = s.pos;
  s.mtp_kc = floats(full_state ? n * 256 : 37);
  s.mtp_vc = floats(full_state ? n * 256 : 37);
  s.mtp_kc[0] = std::bit_cast<float>(0x7fc01234u);
  s.mtp_vc[0] = -0.0f;
  s.mtp_ikc.assign(full_state ? n * 128 : 17, uint16_t(seed + 1));
  s.mtp_bkeys.assign(full_state ? n / 4 * 128 : 13, uint16_t(seed + 2));
  s.dflash_ctx_len = s.pos;
  const size_t ring = 2 * std::min(n, size_t{2048}) * 128;  // one DFlash layer
  s.dflash_kc.assign(full_state ? ring : 31, uint16_t(seed + 3));
  s.dflash_vc.assign(full_state ? ring : 31, uint16_t(seed + 4));
  s.conv.resize(kLayers); s.rec.resize(kLayers);
  s.kc.resize(kLayers); s.vc.resize(kLayers);
  s.ikc.resize(kLayers); s.bkeys.resize(kLayers); s.ipos.resize(kLayers);
  if (q8) {
    s.kc8.resize(kLayers); s.vc8.resize(kLayers); s.kcs.resize(kLayers); s.vcs.resize(kLayers);
  }
  for (size_t l = 0; l < kLayers; ++l) {
    if (l % 4 != 3) {
      s.conv[l] = floats(full_state ? 3 * 8192 : 19);
      // Exactly representable in FP16 so the full tree can be checked byte for byte.
      s.rec[l].resize(full_state ? kRecLayer : 47);
      for (float& x : s.rec[l]) x = float(int(++seed & 2047u) - 1024) * 0x1p-10f;
      continue;
    }
    auto fill = [&]<class T>(std::vector<T>& v, size_t heads, size_t width, size_t block, size_t salt) {
      const size_t rows = n / block;
      v.resize(heads * rows * width);
      for (size_t h = 0; h < heads; ++h) {
        for (size_t i = 0; i < rows; ++i) {
          const size_t base = 53 * l + 73 * h + salt + 11 * s.toks[(i + 1) * block - 1];
          for (size_t j = 0; j < width; ++j) v[(h * rows + i) * width + j] = T(base + 3 * j);
        }
      }
    };
    if (q8) {
      fill(s.kc8[l], 2, 256, 1, 1); fill(s.vc8[l], 2, 256, 1, 2);
      fill(s.kcs[l], 2, 4, 1, 3); fill(s.vcs[l], 2, 4, 1, 4);
    } else {
      fill(s.kc[l], 2, 256, 1, 5); fill(s.vc[l], 2, 256, 1, 6);
    }
    fill(s.ikc[l], 1, 128, 1, 7);
    fill(s.bkeys[l], 1, 128, 4, 8);
    s.ipos[l] = s.toks;
  }
  return s;
}

template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)));
}

template <class T>
bool same(const std::vector<std::vector<T>>& a, const std::vector<std::vector<T>>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) if (!same(a[i], b[i])) return false;
  return true;
}

void check_restore(const RadixPrefixCache& c, uint64_t id, const PrefixSnapData& s) {
  PrefixSnapData d;
  CHECK(c.restore(id, &d));
  CHECK(d.pos == s.pos && d.cur_slot == s.cur_slot && d.ple_slot == s.ple_slot);
  CHECK(d.ple_hist[0] == s.ple_hist[0] && d.ple_hist[1] == s.ple_hist[1]);
  CHECK(d.last_tok == s.last_tok && d.kv_q8 == s.kv_q8);
  CHECK(d.mtp_offset == s.mtp_offset && d.dflash_ctx_len == s.dflash_ctx_len);
#define FIELD(f) CHECK(same(d.f, s.f))
  FIELD(toks); FIELD(logits); FIELD(last_h); FIELD(ple_conv); FIELD(conv); FIELD(rec);
  FIELD(kc); FIELD(vc); FIELD(kc8); FIELD(vc8); FIELD(kcs); FIELD(vcs);
  FIELD(ikc); FIELD(ipos); FIELD(bkeys); FIELD(mtp_kc); FIELD(mtp_vc);
  FIELD(mtp_ikc); FIELD(mtp_bkeys); FIELD(dflash_kc); FIELD(dflash_vc);
#undef FIELD
}

uint64_t hit(const RadixPrefixCache& c, const PrefixSnapData& s) {
  auto m = c.find_longest_match(s.toks.data(), s.toks.size());
  CHECK(m.exact && m.matched_len == s.pos && m.node_id != 0);
  return m.node_id;
}

void round_trip(bool q8) {
  auto s = make(19, q8, 0, 0, true);
  RadixPrefixCache c;
  CHECK(c.insert(s) && c.node_count() == 1 && c.total_bytes() == flat_size(s));
  const auto id = hit(c, s);
  check_restore(c, id, s);
  CHECK(!c.restore(id, nullptr));
  CHECK(c.insert(make(12, q8)));  // split an already saved head-major buffer
  CHECK(hit(c, s) == id && c.shared_bytes_saved() == slice_size(12, q8));
  check_restore(c, id, s);
}

size_t branching(bool full_state, GdnRecCodec codec = GdnRecCodec::kFp32) {
  // Run the KV-sharing target with compact checkpoints, then measure the
  // cost of keeping five full, independently restorable recurrent states.
  constexpr size_t prefix = 16 * 1024, n = prefix + 256;
  RadixPrefixCache c(size_t{1} << 30, codec);
  const size_t savings = codec == GdnRecCodec::kFp32 ? 0 : kPackedBytes;
  {
    auto root = make(prefix, false, 0, 0, full_state);
    CHECK(c.insert(root) && c.total_bytes() == flat_size(root) - savings);
  }
  const size_t root_bytes = c.total_bytes();
  size_t one = 0;
  for (int i = 1; i <= 4; ++i) {
    auto s = make(n, false, prefix, i, full_state);
    one = flat_size(s) - savings;
    CHECK(c.insert(s));
  }
  CHECK(c.node_count() == 5 && c.shared_bytes_saved() == 4 * slice_size(prefix, false));
  CHECK(c.total_bytes() == root_bytes + 4 * (one - slice_size(prefix, false)));
  CHECK(c.total_bytes() <= (size_t{1} << 30));
  if (!full_state) {
    CHECK(c.total_bytes() * 4 < one * 5 && c.total_bytes() * 10 < 4 * one * 3);
  }
  for (int i = 1; i <= 4; ++i) {
    auto s = make(n, false, prefix, i, full_state);
    check_restore(c, hit(c, s), s);
  }
  const size_t flat = root_bytes + 4 * one;
  std::printf("16K + 4x256 FP16 KV (%s, GDN=%s): %zu bytes vs %zu flat, %.2f%% saved\n",
              full_state ? "full" : "compact", gdn_rec_codec_name(codec), c.total_bytes(), flat,
              100.0 * double(c.shared_bytes_saved()) / double(flat));
  return c.total_bytes();
}

void tight_branching(GdnRecCodec codec) {
  // Use Q8 KV for both runs: the full MTP + DFlash fixture with FP16 KV
  // needs >760 MiB even with packed GDN.
  constexpr size_t prefix = 16 * 1024, budget = size_t{650} << 20;
  RadixPrefixCache c(budget, codec);
  std::array<std::vector<int32_t>, 5> tokens;
  for (int i = 0; i < 5; ++i) {
    auto s = make(prefix + (i ? 256 : 0), true, prefix, i, true);
    CHECK(c.insert(s) && c.total_bytes() <= budget);
    tokens[i] = std::move(s.toks);
  }
  const bool fp32 = codec == GdnRecCodec::kFp32;
  CHECK(c.node_count() == (fp32 ? 4 : 5));
  CHECK(c.shared_bytes_saved() == (c.node_count() - 1) * slice_size(prefix, true));
  for (size_t i = 0; i < tokens.size(); ++i) {
    auto m = c.find_longest_match(tokens[i].data(), tokens[i].size());
    if (fp32 && i == 1) CHECK(!m.exact && m.matched_len == prefix);  // oldest leaf
    else CHECK(m.exact && m.matched_len == tokens[i].size());
  }
  std::printf("650 MiB Q8 KV GDN=%s: %zu bytes, %zu/5 retained, %zu evicted\n",
              gdn_rec_codec_name(codec), c.total_bytes(), c.node_count(), 5 - c.node_count());
}

void codec_round_trip(GdnRecCodec codec) {
  // Isolate GDN: full matrices, tiny auxiliary state and a single KV block.
  auto s = make(4, false);
  uint32_t seed = 7;
  for (auto& layer : s.rec) {
    if (layer.empty()) continue;
    layer.resize(kRecLayer);
    for (float& x : layer) {
      seed = seed * 1664525u + 1013904223u;
      x = float(int(seed >> 8) - 8388608) * 0x1p-22f;  // [-2, 2)
    }
  }
  const bool fp32 = codec == GdnRecCodec::kFp32;
  const float bound = fp32 ? 0 : (codec == GdnRecCodec::kFp16 ? 0x1p-11f : 0x1p-8f);
  auto& v = s.rec[0];
  v[0] = 1 + bound;      // tie, round down to even
  v[1] = 1 + 3 * bound;  // tie, round up to even
  v[2] = -0.0f;
  const size_t budget = flat_size(s) - (fp32 ? 0 : kPackedBytes);
  CHECK(!RadixPrefixCache(budget - 1, codec).insert(s));
  RadixPrefixCache c(budget, codec);
  PrefixSnapData d;
  using Clock = std::chrono::steady_clock;
  using Ms = std::chrono::duration<double, std::milli>;
  std::array<double, 5> encode{}, decode{};
  for (size_t i = 0; i <= encode.size(); ++i) {
    c.clear();
    d = {};
    const auto t0 = Clock::now();
    CHECK(c.insert(s));
    const auto t1 = Clock::now();
    CHECK(c.total_bytes() == budget && !c.shared_bytes_saved());
    const auto id = hit(c, s);
    const auto t2 = Clock::now();
    CHECK(c.restore(id, &d));
    const auto t3 = Clock::now();
    if (i) {  // exclude warmup
      encode[i - 1] = Ms(t1 - t0).count();
      decode[i - 1] = Ms(t3 - t2).count();
    }
  }
  std::sort(encode.begin(), encode.end());
  std::sort(decode.begin(), decode.end());
  CHECK(d.rec.size() == s.rec.size());
  double max_abs = 0, err2 = 0, norm2 = 0;
  for (size_t l = 0; l < kLayers; ++l) {
    CHECK(d.rec[l].size() == s.rec[l].size());
    for (size_t i = 0; i < s.rec[l].size(); ++i) {
      const double x = s.rec[l][i], err = d.rec[l][i] - x;
      max_abs = std::max(max_abs, std::abs(err));
      err2 += err * err;
      norm2 += x * x;
    }
  }
  CHECK(d.rec[0][0] == 1 && d.rec[0][1] == 1 + 4 * bound && std::signbit(d.rec[0][2]));
  const double rel = std::sqrt(err2 / norm2);
  CHECK(max_abs == bound && rel <= bound);
  std::printf("GDN=%s %zu bytes: max_abs_err=%.6g rel_frob=%.6g encode=%.3f ms decode=%.3f ms (median insert/restore)\n",
              gdn_rec_codec_name(codec), (fp32 ? 2 : 1) * kPackedBytes, max_abs, rel, encode[2], decode[2]);
}

void split_and_fallback(bool q8) {
  auto root = make(4, q8), a = make(23, q8), b = make(21, q8, 15, 1);
  RadixPrefixCache c;
  CHECK(c.insert(root) && c.insert(a));
  const auto aid = hit(c, a);
  CHECK(c.insert(b) && c.node_count() == 4);
  // 15 matching tokens: exactly 12 (three complete blocks) must be shared.
  CHECK(c.shared_bytes_saved() == slice_size(4, q8) + slice_size(12, q8));
  for (size_t len : {11, 12, 15, 19}) {
    auto m = c.find_longest_match(a.toks.data(), len);
    CHECK(!m.exact && m.matched_len == 4 && m.node_id == hit(c, root));
  }
  CHECK(!c.find_longest_match(a.toks.data(), 3).node_id);
  auto mid = make(12, q8);
  CHECK(c.insert(mid) && c.node_count() == 4);  // materialize the missing checkpoint
  auto m = c.find_longest_match(a.toks.data(), 19);
  CHECK(!m.exact && m.node_id == hit(c, mid) && m.matched_len == 12);
  check_restore(c, m.node_id, mid);
  CHECK(c.insert(make(15, q8)) && c.insert(make(13, q8)));
  CHECK(c.find_longest_match(a.toks.data(), 19).matched_len == 15);
  auto ext = make(26, q8);
  CHECK(c.insert(ext));  // old 23-token leaf becomes a short sibling under 20
  CHECK(c.find_longest_match(ext.toks.data(), 25).node_id == aid);
  check_restore(c, aid, a);
  check_restore(c, hit(c, b), b);
  check_restore(c, hit(c, ext), ext);
  const size_t before = c.total_bytes();
  mid.logits.push_back(-0.0f);
  CHECK(c.insert(mid) && c.total_bytes() == before + 4);
  check_restore(c, m.node_id, mid);
  check_restore(c, aid, a);
}

void eviction(bool q8) {
  auto a = make(23, q8), b = make(23, q8, 15, 1), other = make(23, q8, 0, 2);
  const size_t one = flat_size(a);
  RadixPrefixCache c(2 * one);
  CHECK(c.insert(a) && c.insert(b) && c.node_count() == 3);
  auto bid = hit(c, b), aid = hit(c, a);  // B is now the LRU leaf
  CHECK(c.insert(other));
  CHECK(c.node_count() == 2 && c.total_bytes() == 2 * one && !c.shared_bytes_saved());
  PrefixSnapData untouched;
  untouched.pos = 99;
  CHECK(!c.restore(bid, &untouched) && untouched.pos == 99);
  CHECK(!c.find_longest_match(b.toks.data(), b.pos).node_id);
  check_restore(c, aid, a);  // A was merged with its checkpoint-less parent
  check_restore(c, hit(c, other), other);

  auto root = make(12, q8), d = make(23, q8, 15, 3);
  const size_t budget = flat_size(root) + 2 * (one - slice_size(12, q8));
  RadixPrefixCache tree(budget);
  CHECK(tree.insert(root));
  const auto rid = hit(tree, root);
  CHECK(tree.insert(a));
  aid = hit(tree, a);
  CHECK(tree.insert(b));
  check_restore(tree, aid, a);  // restore also touches LRU
  CHECK(tree.insert(d) && tree.total_bytes() == budget && tree.node_count() == 3);
  CHECK(tree.find_longest_match(b.toks.data(), b.pos).node_id == rid);
  check_restore(tree, rid, root);
  check_restore(tree, aid, a);
  check_restore(tree, hit(tree, d), d);

  RadixPrefixCache tight(one);
  CHECK(tight.insert(root) && !tight.insert(a));  // root checkpoint cannot be displaced
  CHECK(tight.total_bytes() == flat_size(root) && tight.node_count() == 1);
  check_restore(tight, hit(tight, root), root);

  tree.clear();
  CHECK(!tree.node_count() && !tree.total_bytes() && !tree.shared_bytes_saved());
  CHECK(!tree.find_longest_match(a.toks.data(), a.pos).node_id);
  CHECK(tree.insert(root) && hit(tree, root) != rid);
  CHECK(!tree.restore(rid, &untouched));
  CHECK(tree.insert(a) && tree.insert(b) && tree.total_bytes() == budget);
  check_restore(tree, hit(tree, b), b);
}

void invalid_inputs() {
  RadixPrefixCache c;
  CHECK(!c.insert({}) && !c.find_longest_match(nullptr, 1).node_id);
  auto s = make(8, true);
  CHECK(!RadixPrefixCache(0).insert(s));
  CHECK(c.insert(s));
  auto t = make(13, true);
  t.kcs[3][13 * 4 + 1] ^= 1;  // inconsistent second head in the shared prefix
  CHECK(!c.insert(t));
  t = make(13, true);
  t.bkeys[3].pop_back();
  CHECK(!c.insert(t));
  CHECK(!c.insert(make(13, false)));
  CHECK(c.node_count() == 1 && c.total_bytes() == flat_size(s));
  check_restore(c, hit(c, s), s);
}

}  // namespace

int main() {
  for (bool q8 : {false, true}) {
    round_trip(q8);
    split_and_fallback(q8);
    eviction(q8);
    std::printf("%s round-trip, aligned splits, fallback, leaf LRU: PASS\n", q8 ? "Q8" : "FP16");
  }
  invalid_inputs();
  branching(false);
  const size_t fp32 = branching(true);
  const size_t fp16 = branching(true, GdnRecCodec::kFp16);
  CHECK(fp32 - fp16 == 5 * kPackedBytes);
  std::printf("GDN saved: %zu bytes/checkpoint, %zu bytes/tree\n", kPackedBytes, fp32 - fp16);
  tight_branching(GdnRecCodec::kFp32);
  tight_branching(GdnRecCodec::kFp16);
  for (auto codec : {GdnRecCodec::kFp32, GdnRecCodec::kFp16, GdnRecCodec::kBf16}) codec_round_trip(codec);
  std::puts("test_prefix_cache_radix: PASS");
}
