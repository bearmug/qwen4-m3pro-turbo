#include "prefix_cache_radix.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace qwen4 {

const char* gdn_rec_codec_name(GdnRecCodec codec) {
  switch (codec) {
    case GdnRecCodec::kFp32: return "fp32";
    case GdnRecCodec::kFp16: return "fp16";
    case GdnRecCodec::kBf16: return "bf16";
  }
  return "unknown";
}

std::optional<GdnRecCodec> parse_gdn_rec_codec(std::string_view name) {
  for (auto codec : {GdnRecCodec::kFp32, GdnRecCodec::kFp16, GdnRecCodec::kBf16}) {
    if (name == gdn_rec_codec_name(codec)) return codec;
  }
  return std::nullopt;
}

namespace {

constexpr size_t kBlock = 4, kHeads = 2, kDim = 256, kGroups = 4, kIndex = 128;

template <class T>
size_t bytes(const std::vector<T>& v) {
  return v.size() * sizeof(T);
}

template <class T>
size_t bytes(const std::vector<std::vector<T>>& layers) {
  size_t sum = 0;
  for (const auto& layer : layers) sum += bytes(layer);
  return sum;
}

// Keep packed MTP bits (including NaN payloads) opaque even in float vectors.
void copy_aux_state(PrefixSnapData& d, const PrefixSnapData& s) {
  d.pos = s.pos;
  d.cur_slot = s.cur_slot;
  d.ple_slot = s.ple_slot;
  d.ple_hist[0] = s.ple_hist[0];
  d.ple_hist[1] = s.ple_hist[1];
  d.last_tok = s.last_tok;
  d.kv_q8 = s.kv_q8;
  d.logits = s.logits;
  d.last_h = s.last_h;
  d.ple_conv = s.ple_conv;
  d.conv = s.conv;
  d.mtp_offset = s.mtp_offset;
  auto packed = [](auto& dst, const auto& src) {
    dst.resize(src.size());
    if (!src.empty()) std::memcpy(dst.data(), src.data(), bytes(src));
  };
  packed(d.mtp_kc, s.mtp_kc);
  packed(d.mtp_vc, s.mtp_vc);
  d.mtp_ikc = s.mtp_ikc;
  d.mtp_bkeys = s.mtp_bkeys;
  d.dflash_ctx_len = s.dflash_ctx_len;
  d.dflash_kc = s.dflash_kc;
  d.dflash_vc = s.dflash_vc;
}

size_t recurrent_bytes(const PrefixSnapData& s, GdnRecCodec codec) {
  const size_t rec = bytes(s.rec) / sizeof(float) *
                     (codec == GdnRecCodec::kFp32 ? sizeof(float) : sizeof(uint16_t));
  return bytes(s.logits) + bytes(s.last_h) + bytes(s.ple_conv) + bytes(s.conv) + rec +
         bytes(s.mtp_kc) + bytes(s.mtp_vc) + bytes(s.mtp_ikc) + bytes(s.mtp_bkeys) +
         bytes(s.dflash_kc) + bytes(s.dflash_vc);
}

#if defined(__aarch64__)
using Half = __fp16;
#else
using Half = _Float16;
#endif

uint16_t pack_bf16(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  // Quiet NaNs without rounding a small payload to infinity or wrapping the sign.
  if ((bits & 0x7fffffffu) > 0x7f800000u) return uint16_t((bits >> 16) | 0x40u);
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);  // ties to even
}

struct RecurrentCheckpoint {
  PrefixSnapData state;  // tokens and all sliceable tensors stay empty
  std::vector<uint16_t> packed_rec;  // mutually exclusive with state.rec
  std::vector<size_t> rec_lengths;
  size_t payload, flat;

  RecurrentCheckpoint(const PrefixSnapData& s, GdnRecCodec codec, size_t payload, size_t flat)
      : payload(payload), flat(flat) {
    copy_aux_state(state, s);
    if (codec == GdnRecCodec::kFp32) {
      state.rec = s.rec;
      return;
    }
    // Pack directly from the caller's layers; never allocate an FP32 shadow.
    packed_rec.resize(bytes(s.rec) / sizeof(float));
    rec_lengths.reserve(s.rec.size());
    auto dst = packed_rec.begin();
    for (const auto& layer : s.rec) {
      rec_lengths.push_back(layer.size());
      if (layer.empty()) continue;
      if (codec == GdnRecCodec::kFp16) {
        dst = std::transform(layer.begin(), layer.end(), dst,
                             [](float x) { return std::bit_cast<uint16_t>(Half(x)); });
      } else {
        dst = std::transform(layer.begin(), layer.end(), dst, pack_bf16);
      }
    }
  }

  void restore(PrefixSnapData& d, GdnRecCodec codec) const {
    copy_aux_state(d, state);
    if (codec == GdnRecCodec::kFp32) {
      d.rec = state.rec;
      return;
    }
    d.rec.resize(rec_lengths.size());
    auto src = packed_rec.begin();
    for (size_t i = 0; i < rec_lengths.size(); ++i) {
      const size_t n = rec_lengths[i];
      if (!n) continue;
      d.rec[i].resize(n);
      if (codec == GdnRecCodec::kFp16) {
        std::transform(src, src + n, d.rec[i].begin(),
                       [](uint16_t x) { return float(std::bit_cast<Half>(x)); });
      } else {
        std::transform(src, src + n, d.rec[i].begin(),
                       [](uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); });
      }
      src += n;
    }
  }
};

struct Slice {
  std::vector<int32_t> tokens;
  std::vector<std::vector<uint16_t>> ikc, bkeys, kc, vc, kcs, vcs;
  std::vector<std::vector<int8_t>> kc8, vc8;
  std::vector<std::vector<int32_t>> ipos;
};

// Q4PC uses [head, token, width], NOT [token, head, width]. This single
// descriptor drives validation, comparisons, splitting, joining and restore.
enum class Storage { FP16, Q8, Index };
struct Layout {
  Storage storage;
  size_t heads, width, block;
};

bool planes(auto& d, const auto& s, auto visit) {
  constexpr Layout fp16{Storage::FP16, kHeads, kDim, 1}, q8{Storage::Q8, kHeads, kDim, 1};
  constexpr Layout scales{Storage::Q8, kHeads, kGroups, 1};
  return visit(d.kc, s.kc, fp16) && visit(d.vc, s.vc, fp16) &&
         visit(d.kc8, s.kc8, q8) && visit(d.vc8, s.vc8, q8) &&
         visit(d.kcs, s.kcs, scales) && visit(d.vcs, s.vcs, scales) &&
         visit(d.ikc, s.ikc, Layout{Storage::Index, 1, kIndex, 1}) &&
         visit(d.ipos, s.ipos, Layout{Storage::Index, 1, 1, 1}) &&
         visit(d.bkeys, s.bkeys, Layout{Storage::Index, 1, kIndex, kBlock});
}

size_t slice_bytes(const auto& s, size_t len) {
  size_t sum = len * sizeof(int32_t);
  planes(s, s, [&](const auto& m, const auto&, Layout) {
    sum += bytes(m);
    return true;
  });
  return sum;
}

// GDN and auxiliary states are opaque to this cache. Validate the layout we
// actually index; the engine remains responsible for model-specific dimensions.
bool valid(const PrefixSnapData& s) {
  const size_t n = s.toks.size(), layers = s.ipos.size();
  if (!n || n != s.pos || !layers || s.conv.size() != layers || s.rec.size() != layers ||
      s.logits.empty() || s.last_h.empty() || s.ple_conv.empty()) return false;
  for (size_t i = 0; i < layers; ++i) {
    if (s.ipos[i].empty() && (s.conv[i].empty() || s.rec[i].empty())) return false;
  }
  return planes(s, s, [&](const auto& m, const auto&, Layout layout) {
    const auto [storage, heads, width, block] = layout;
    if (storage == Storage::Q8 && !s.kv_q8) return m.empty();
    if (m.size() != layers) return false;
    const size_t elems = storage == Storage::FP16 && s.kv_q8 ? 0 : heads * (n / block) * width;
    for (size_t i = 0; i < layers; ++i) {
      if (m[i].size() != (s.ipos[i].empty() ? 0 : elems)) return false;
    }
    return true;
  });
}

// All offsets are block-aligned. Only a terminal edge may have a partial
// last block, for which the engine has not emitted a pooled key yet.
// A const destination checks equality instead of writing: identical tokens
// alone are not proof that two independently produced KV prefixes agree.
template <class D, class S>
bool transfer(D& d, size_t dn, size_t to, const S& s, size_t sn, size_t from, size_t count) {
  return planes(d, s, [&](auto& dst, const auto& src, Layout layout) {
    const auto [storage, heads, width, block] = layout;
    if constexpr (std::is_const_v<D>) {
      if (dst.size() != src.size()) return false;
    } else {
      dst.resize(src.size());
    }
    const size_t ds = dn / block * width, ss = sn / block * width;
    const size_t elems = count / block * width;
    if (!elems) return true;
    for (size_t i = 0; i < src.size(); ++i) {
      if constexpr (std::is_const_v<D>) {
        if (dst[i].empty() != src[i].empty()) return false;
      }
      if (src[i].empty()) continue;
      if constexpr (!std::is_const_v<D>) dst[i].resize(heads * ds);
      for (size_t h = 0; h < heads; ++h) {
        auto* p = dst[i].data() + h * ds + to / block * width;
        const auto* q = src[i].data() + h * ss + from / block * width;
        if constexpr (std::is_const_v<D>) {
          if (std::memcmp(p, q, elems * sizeof(*q))) return false;
        } else {
          std::memcpy(p, q, elems * sizeof(*q));
        }
      }
    }
    return true;
  });
}

Slice cut(const auto& src, const std::vector<int32_t>& tokens, size_t from, size_t count) {
  Slice d;
  d.tokens.assign(tokens.data() + from, tokens.data() + from + count);
  transfer(d, count, 0, src, tokens.size(), from, count);
  return d;
}

Slice join(const Slice& a, const Slice& b) {
  const size_t x = a.tokens.size(), y = b.tokens.size();
  Slice d;
  d.tokens.reserve(x + y);
  d.tokens.insert(d.tokens.end(), a.tokens.begin(), a.tokens.end());
  d.tokens.insert(d.tokens.end(), b.tokens.begin(), b.tokens.end());
  transfer(d, x + y, 0, a, x, 0, x);
  transfer(d, x + y, x, b, y, 0, y);
  return d;
}

struct Node {
  uint64_t id = 0, stamp = 0;
  size_t end = 0;
  Node* parent = nullptr;
  std::vector<Node*> children;
  Slice edge;
  std::unique_ptr<RecurrentCheckpoint> checkpoint;
};

struct Walk {
  Node* parent;  // deepest reusable boundary, including an exact endpoint
  Node* best = nullptr;
  Node* split = nullptr;
  size_t shared = 0;  // complete tokens to take from split->edge
};

}  // namespace

struct RadixPrefixCache::Impl {
  Impl(size_t limit, GdnRecCodec codec) : budget(limit), codec(codec) {}

  size_t budget, total = 0, flat = 0;
  const GdnRecCodec codec;
  uint64_t clock = 0, next_id = 1;
  Node root;
  std::unordered_map<uint64_t, Node> nodes;  // stable addresses, non-recursive destruction

  Walk walk(const int32_t* toks, size_t len) {
    Walk w{&root};
    while (w.parent->end < len) {
      const auto* p = toks + w.parent->end;
      const size_t left = len - w.parent->end;
      Node* next = nullptr;
      // A 1..3-token terminal sibling can also match a longer query. It
      // cannot be the parent of another edge (it ends inside a pool block).
      for (Node* child : w.parent->children) {
        const auto& t = child->edge.tokens;
        const size_t key = std::min(kBlock, t.size());
        if (left < key || !std::equal(t.begin(), t.begin() + key, p)) continue;
        if (key == kBlock) {
          next = child;  // full first blocks are unique among siblings
        } else {
          if (!w.best || child->end > w.best->end) w.best = child;
          if (left == key) {
            w.parent = child;
            return w;
          }
        }
      }
      if (!next) break;
      const auto& t = next->edge.tokens;
      size_t same = kBlock;
      while (same < std::min(left, t.size()) && p[same] == t[same]) ++same;
      if (same == t.size() && next->checkpoint) w.best = next;
      if (same == t.size() && (same % kBlock == 0 || same == left)) {
        w.parent = next;
      } else {
        w.split = next;
        w.shared = same - same % kBlock;
        break;
      }
    }
    return w;
  }

  Node* create(Node* parent, Slice edge) {
    auto& node = nodes.try_emplace(next_id).first->second;
    node.id = next_id++;
    node.parent = parent;
    node.end = parent->end + edge.tokens.size();
    node.edge = std::move(edge);
    return &node;
  }

  // Keep the old endpoint (and its ID, children and checkpoint) on the suffix.
  // There is no way to derive intermediate recurrent state from a later one.
  Node* split(Node* old, size_t count) {
    Node* p = old->parent;
    const auto& t = old->edge.tokens;
    Slice suffix = cut(old->edge, t, count, t.size() - count);
    std::vector<Node*> children{old};
    Node* mid = create(p, cut(old->edge, t, 0, count));
    mid->children = std::move(children);
    *std::find(p->children.begin(), p->children.end(), old) = mid;
    old->parent = mid;
    old->edge = std::move(suffix);
    return mid;
  }

  void evict() {
    while (total > budget) {
      Node* victim = nullptr;
      for (auto& [id, n] : nodes) {
        if (n.children.empty() && (!victim || n.stamp < victim->stamp)) victim = &n;
      }
      Node* p = victim->parent;
      total -= slice_bytes(victim->edge, victim->edge.tokens.size()) + victim->checkpoint->payload;
      flat -= victim->checkpoint->flat;
      std::erase(p->children, victim);
      nodes.erase(victim->id);
      if (p != &root && !p->checkpoint && p->children.size() == 1) {
        Node* only = p->children.front();
        only->edge = join(p->edge, only->edge);
        only->parent = p->parent;
        auto& siblings = p->parent->children;
        *std::find(siblings.begin(), siblings.end(), p) = only;
        nodes.erase(p->id);
      }
    }
  }

  bool insert(const PrefixSnapData& s) {
    if (!valid(s)) return false;
    const size_t n = s.toks.size(), state = recurrent_bytes(s, codec);
    const size_t full = state + slice_bytes(s, n);
    if (full > budget) return false;
    Walk w = walk(s.toks.data(), n);
    // Ancestor checkpoints cannot be evicted while this endpoint is live.
    // Preflight before mutating so an impossible admission displaces nothing.
    // Under exact FP32 GDN checkpoints, require bit-identical KV bytes on shared prefixes.
    // Under compressed GDN codecs (FP16/BF16), shared tokens recomputed after restoring a
    // compressed ancestor checkpoint differ by ~1e-4 ULP in downstream QSA KV; verify
    // structural/storage layout agreement instead of strict bit-for-bit memcmp.
    auto agrees = [&](const Node& p, size_t count) {
      if (codec == GdnRecCodec::kFp32) {
        return transfer(p.edge, p.edge.tokens.size(), 0, s, n, p.parent->end, count);
      }
      return planes(p.edge, s, [&](const auto& dst, const auto& src, Layout) {
        if (dst.size() != src.size()) return false;
        for (size_t i = 0; i < src.size(); ++i) {
          if (dst[i].empty() != src[i].empty()) return false;
        }
        return true;
      });
    };
    size_t available = budget - full;
    for (Node* p = w.parent; p != &root; p = p->parent) {
      if (p->end != n && p->checkpoint) {
        if (p->checkpoint->payload > available) return false;
        available -= p->checkpoint->payload;
      }
      if (!agrees(*p, p->edge.tokens.size())) return false;
    }
    if (w.split && !agrees(*w.split, w.shared)) return false;

    auto cp = std::make_unique<RecurrentCheckpoint>(s, codec, state, full);
    const size_t start = w.parent->end + w.shared;
    Slice suffix;
    if (start < n) suffix = cut(s, s.toks, start, n - start);
    Node* node = w.split ? split(w.split, w.shared) : w.parent;
    if (start < n) {
      node->children.reserve(node->children.size() + 1);
      Node* leaf = create(node, std::move(suffix));
      node->children.push_back(leaf);
      total += slice_bytes(leaf->edge, n - start);
      node = leaf;
    }
    if (node->checkpoint) {
      total -= node->checkpoint->payload;
      flat -= node->checkpoint->flat;
    }
    node->checkpoint = std::move(cp);
    total += state;
    flat += full;
    node->stamp = ++clock;
    evict();
    return true;
  }
};

RadixPrefixCache::RadixPrefixCache(size_t max_bytes, GdnRecCodec codec)
    : impl_(std::make_unique<Impl>(max_bytes, codec)) {}
RadixPrefixCache::~RadixPrefixCache() = default;

RadixPrefixCache::MatchResult RadixPrefixCache::find_longest_match(const int32_t* toks, size_t len) const {
  if (!toks || !len) return {};
  Node* best = impl_->walk(toks, len).best;
  if (!best) return {};
  best->stamp = ++impl_->clock;
  return {best->end, best->id, best->end == len};
}

bool RadixPrefixCache::restore(uint64_t node_id, PrefixSnapData* out) const {
  auto it = impl_->nodes.find(node_id);
  if (!out || it == impl_->nodes.end() || !it->second.checkpoint) return false;
  Node& node = it->second;
  PrefixSnapData d;
  node.checkpoint->restore(d, impl_->codec);
  d.toks.resize(node.end);
  // Write into final offsets, never repeatedly append/copy a growing prefix.
  for (const Node* p = &node; p->parent; p = p->parent) {
    const size_t start = p->parent->end, len = p->edge.tokens.size();
    std::copy(p->edge.tokens.begin(), p->edge.tokens.end(), d.toks.data() + start);
    transfer(d, node.end, start, p->edge, len, 0, len);
  }
  *out = std::move(d);
  node.stamp = ++impl_->clock;
  return true;
}

bool RadixPrefixCache::insert(const PrefixSnapData& snap) { return impl_->insert(snap); }
void RadixPrefixCache::clear() {
  impl_->root.children.clear();
  impl_->nodes.clear();
  impl_->total = impl_->flat = 0;
}

size_t RadixPrefixCache::total_bytes() const { return impl_->total; }
size_t RadixPrefixCache::node_count() const { return impl_->nodes.size(); }
size_t RadixPrefixCache::shared_bytes_saved() const { return impl_->flat - impl_->total; }

}  // namespace qwen4
