#include "prefix_cache_disk.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace qwen4 {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "little-endian only");

namespace {

namespace fs = std::filesystem;

constexpr char kMagic[8] = {'Q', '4', 'P', 'C', '0', '0', '0', '1'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kFlagKvQ8 = 1u;  // header flag: payload carries Q8/g64 trunk K/V (kc8/vc8/kcs/vcs)
constexpr uint32_t kFlagDFlash = 2u;  // header flag: payload carries DFlash2 sliding KV ring (dflash_ctx_len/kc/vc)

struct FileHeader {
  char magic[8];
  uint32_t version;
  uint32_t header_bytes;
  uint64_t model_fingerprint;
  uint32_t prefix_len;
  uint32_t mtp_offset;
  uint32_t cur_slot;
  uint32_t ple_slot;
  int64_t ple_hist[2];
  int32_t last_tok;
  uint32_t flags;
  uint64_t tokens_hash;
  uint64_t payload_bytes;
  uint64_t payload_hash;
};
static_assert(sizeof(FileHeader) == 88, "header layout");
static_assert(offsetof(FileHeader, model_fingerprint) == 16, "header layout");
static_assert(offsetof(FileHeader, ple_hist) == 40, "header layout");
static_assert(offsetof(FileHeader, tokens_hash) == 64, "header layout");
static_assert(offsetof(FileHeader, payload_hash) == 80, "header layout");

// Streaming word-at-a-time 64-bit hash.
class Hasher {
 public:
  explicit Hasher(uint64_t seed = 0x9E3779B97F4A7C15ull) : h_(seed) {}
  void update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += n;
    if (nbuf_) {
      while (n && nbuf_ < 8) { buf_[nbuf_++] = *p++; --n; }
      if (nbuf_ == 8) { word(load(buf_)); nbuf_ = 0; }
    }
    while (n >= 8) { word(load(p)); p += 8; n -= 8; }
    while (n) { buf_[nbuf_++] = *p++; --n; }
  }
  uint64_t finish() const {
    uint64_t h = h_;
    if (nbuf_) {
      uint8_t t[8] = {0};
      std::memcpy(t, buf_, nbuf_);
      h = mix(h, load(t));
    }
    h = mix(h, total_);
    h ^= h >> 32; h *= 0xD6E8FEB86659FD93ull; h ^= h >> 32;
    return h;
  }

 private:
  static uint64_t load(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
  static uint64_t mix(uint64_t h, uint64_t w) {
    h ^= w * 0x9FB21C651E98DF25ull;
    h = (h << 29) | (h >> 35);
    h *= 0xC2B2AE3D27D4EB4Full;
    return h;
  }
  void word(uint64_t w) { h_ = mix(h_, w); }
  uint64_t h_;
  uint64_t total_ = 0;
  uint8_t buf_[8] = {0};
  size_t nbuf_ = 0;
};

uint64_t hash_bytes(const void* d, size_t n) { Hasher h; h.update(d, n); return h.finish(); }

std::string hex16(uint64_t v) {
  char b[17];
  std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(v));
  return b;
}

void set_err(std::string* e, const std::string& m) { if (e) *e = m; }

int64_t stat_mtime_ns(const struct stat& st) {
#ifdef __APPLE__
  return int64_t(st.st_mtimespec.tv_sec) * 1000000000ll + st.st_mtimespec.tv_nsec;
#else
  return int64_t(st.st_mtim.tv_sec) * 1000000000ll + st.st_mtim.tv_nsec;
#endif
}

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool read_range(const std::string& path, uint64_t off, size_t n, std::vector<uint8_t>* out) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  out->resize(n);
  size_t got = 0;
  while (got < n) {
    ssize_t r = ::pread(fd, out->data() + got, n - got, off_t(off + got));
    if (r < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return false;
    }
    if (r == 0) { ::close(fd); return false; }
    got += size_t(r);
  }
  ::close(fd);
  return true;
}

bool write_all(int fd, const void* d, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(d);
  while (n) {
    ssize_t w = ::write(fd, p, n);
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (w == 0) return false;
    p += w; n -= size_t(w);
  }
  return true;
}

// Streaming payload writer that hashes what it writes.
struct Writer {
  int fd;
  Hasher hash;
  uint64_t bytes = 0;
  bool ok = true;
  std::vector<uint8_t> buf;
  explicit Writer(int f) : fd(f) { buf.reserve(1 << 20); }
  void put(const void* d, size_t n) {
    if (!ok) return;
    if (n >= (1u << 20)) {
      flush();
      hash.update(d, n); bytes += n;
      ok = write_all(fd, d, n);
      return;
    }
    const uint8_t* p = static_cast<const uint8_t*>(d);
    buf.insert(buf.end(), p, p + n);
    if (buf.size() >= (1u << 20)) flush();
  }
  void flush() {
    if (!ok || buf.empty()) return;
    hash.update(buf.data(), buf.size()); bytes += buf.size();
    ok = write_all(fd, buf.data(), buf.size());
    buf.clear();
  }
  template <class T> void vec(const std::vector<T>& v) {
    uint64_t c = v.size();
    put(&c, 8);
    if (c) put(v.data(), v.size() * sizeof(T));
  }
  template <class T> void vecs(const std::vector<std::vector<T>>& vv) {
    uint64_t c = vv.size();
    put(&c, 8);
    for (const auto& v : vv) vec(v);
  }
};

struct Reader {
  const uint8_t* p;
  size_t remaining;
  bool ok = true;
  bool raw(void* d, size_t n) {
    if (!ok || n > remaining) { ok = false; return false; }
    std::memcpy(d, p, n); p += n; remaining -= n;
    return true;
  }
  template <class T> bool vec(std::vector<T>& v) {
    uint64_t c = 0;
    if (!raw(&c, 8)) return false;
    if (c > remaining / sizeof(T)) { ok = false; return false; }
    v.resize(size_t(c));
    return c == 0 || raw(v.data(), size_t(c) * sizeof(T));
  }
  template <class T> bool vecs(std::vector<std::vector<T>>& vv) {
    uint64_t c = 0;
    if (!raw(&c, 8)) return false;
    if (c > remaining / 8) { ok = false; return false; }
    vv.assign(size_t(c), {});
    for (auto& v : vv) if (!vec(v)) return false;
    return true;
  }
};

template <class T> uint64_t vbytes(const std::vector<T>& v) { return uint64_t(v.size()) * sizeof(T); }
template <class T> uint64_t vvbytes(const std::vector<std::vector<T>>& vv) {
  uint64_t n = 0;
  for (const auto& v : vv) n += vbytes(v);
  return n;
}

}  // namespace

size_t PrefixSnapData::byte_size() const {
  uint64_t n = vbytes(toks) + vbytes(logits) + vbytes(last_h) + vbytes(ple_conv) + vvbytes(conv) +
               vvbytes(rec) + vvbytes(ikc) + vvbytes(bkeys) + vvbytes(kc) + vvbytes(vc) +
               vvbytes(ipos) + vbytes(mtp_kc) + vbytes(mtp_vc) + vbytes(mtp_ikc) + vbytes(mtp_bkeys) +
               vvbytes(kc8) + vvbytes(vc8) + vvbytes(kcs) + vvbytes(vcs) +
               vbytes(dflash_kc) + vbytes(dflash_vc);
  return size_t(n);
}

uint64_t DiskPrefixCache::compute_model_fingerprint(const std::string& model_dir,
                                                    const std::string& mtp_override_path,
                                                    const std::string& lora_path,
                                                    float lora_scale,
                                                    const std::string& attn_override_path,
                                                    bool kv_q8,
                                                    const std::string& dflash_dir) {
  constexpr uint64_t kStateLayoutVersion = 1;
  Hasher h(0x51A7C0DEull);
  auto mix_str = [&](const std::string& s) {
    uint64_t n = s.size(); h.update(&n, 8); h.update(s.data(), s.size());
  };
  auto mix_u64 = [&](uint64_t v) { h.update(&v, 8); };
  mix_str("layout_v"); mix_u64(kStateLayoutVersion);
  if (kv_q8) mix_str("kv_q8=1");  // Q8/g64 and FP16 KV snapshots must never share a fingerprint
  std::error_code ec;
  {
    std::ifstream f(model_dir + "/config.json", std::ios::binary);
    if (f) {
      std::stringstream ss; ss << f.rdbuf();
      mix_str("config:present"); mix_str(ss.str());
    } else {
      mix_str("config:missing");
    }
  }
  struct SfInfo {
    std::string name;
    uint64_t size = 0;
    int64_t mtime_ns = 0;
    bool operator<(const SfInfo& o) const { return name < o.name; }
  };
  std::vector<SfInfo> files;
  for (fs::directory_iterator it(model_dir, ec), end; !ec && it != end; it.increment(ec)) {
    if (it->path().extension() != ".safetensors") continue;
    struct stat st;
    if (::stat(it->path().c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
    files.push_back({it->path().filename().string(), uint64_t(st.st_size), stat_mtime_ns(st)});
  }
  std::sort(files.begin(), files.end());
  mix_str("safetensors"); mix_u64(files.size());
  for (const auto& f : files) { mix_str(f.name); mix_u64(f.size); mix_u64(uint64_t(f.mtime_ns)); }
  if (!mtp_override_path.empty()) {
    mix_str("mtp");
    struct stat st;
    if (::stat(mtp_override_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
      mix_str("mtp:missing");
    } else {
      uint64_t sz = uint64_t(st.st_size);
      mix_u64(sz);
      const size_t kChunk = 64 * 1024;
      std::vector<uint8_t> b;
      size_t n = size_t(std::min<uint64_t>(sz, kChunk));
      if (read_range(mtp_override_path, 0, n, &b)) h.update(b.data(), b.size()); else mix_str("mtp:readfail");
      if (sz > kChunk) {
        if (read_range(mtp_override_path, sz - n, n, &b)) h.update(b.data(), b.size()); else mix_str("mtp:readfail");
      }
    }
  }
  if (!attn_override_path.empty()) {
    mix_str("attn_override");
    struct stat st;
    if (::stat(attn_override_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
      mix_str("attn:missing");
    } else {
      uint64_t sz = uint64_t(st.st_size);
      mix_u64(sz);
      mix_u64(uint64_t(stat_mtime_ns(st)));
      const size_t kChunk = 64 * 1024;
      std::vector<uint8_t> b;
      size_t n = size_t(std::min<uint64_t>(sz, kChunk));
      if (read_range(attn_override_path, 0, n, &b)) h.update(b.data(), b.size()); else mix_str("attn:readfail");
      if (sz > kChunk) {
        if (read_range(attn_override_path, sz - n, n, &b)) h.update(b.data(), b.size()); else mix_str("attn:readfail");
      }
    }
  }
  if (!lora_path.empty()) {
    mix_str("lora");
    struct stat st;
    if (::stat(lora_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
      mix_str("lora:missing");
    } else {
      uint64_t sz = uint64_t(st.st_size);
      mix_u64(sz);
      mix_u64(uint64_t(stat_mtime_ns(st)));
      std::ifstream lf(lora_path, std::ios::binary);
      if (!lf) {
        mix_str("lora:readfail");
      } else {
        std::vector<uint8_t> b(64 * 1024);
        uint64_t seen = 0;
        while (lf) {
          lf.read(reinterpret_cast<char*>(b.data()), std::streamsize(b.size()));
          std::streamsize got = lf.gcount();
          if (got > 0) {
            h.update(b.data(), size_t(got));
            seen += uint64_t(got);
          }
        }
        if (seen != sz) mix_str("lora:shortread");
      }
    }
    uint32_t sb = 0;
    std::memcpy(&sb, &lora_scale, 4);
    mix_u64(sb);
  }
  if (!dflash_dir.empty()) {
    mix_str("dflash");
    mix_str(dflash_dir);
    const std::string cfg_p = dflash_dir + "/config.json";
    std::ifstream cf(cfg_p, std::ios::binary);
    if (cf) {
      std::stringstream ss; ss << cf.rdbuf();
      mix_str(ss.str());
    }
    struct stat st;
    const std::string wt_p = dflash_dir + "/model.safetensors";
    if (::stat(wt_p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
      mix_u64(uint64_t(st.st_size));
      mix_u64(uint64_t(stat_mtime_ns(st)));
    }
  }
  return h.finish();
}

bool DiskPrefixCache::init(const std::string& dir, uint64_t fp, size_t max_bytes, std::string* err) {
  enabled_ = false;
  entries_.clear();
  foreign_.clear();
  total_ = 0;
  foreign_bytes_ = 0;
  dir_ = dir; fp_ = fp; max_bytes_ = max_bytes;
  std::error_code ec;
  fs::create_directories(dir, ec);
  if (ec || !fs::is_directory(dir, ec)) {
    set_err(err, "cannot create cache dir " + dir + ": " + ec.message());
    return false;
  }
  std::vector<fs::path> paths;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) paths.push_back(it->path());
  auto track_foreign = [&](const std::string& path, uint64_t fsz, int64_t mtime_ns) {
    foreign_.push_back({path, fsz, mtime_ns, next_seq_++});
    foreign_bytes_ += size_t(fsz);
  };
  for (const auto& p : paths) {
    std::string name = p.filename().string();
    if (name.find(".q4pc.tmp.") != std::string::npos) {
      std::error_code e2; fs::remove(p, e2);
      continue;
    }
    if (!ends_with(name, ".q4pc")) continue;
    struct stat st;
    if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
    uint64_t fsz = uint64_t(st.st_size);
    int64_t mtime_ns = stat_mtime_ns(st);
    if (fsz < sizeof(FileHeader)) { track_foreign(p.string(), fsz, mtime_ns); continue; }
    std::vector<uint8_t> hb;
    if (!read_range(p.string(), 0, sizeof(FileHeader), &hb)) { track_foreign(p.string(), fsz, mtime_ns); continue; }
    FileHeader h;
    std::memcpy(&h, hb.data(), sizeof h);
    if (std::memcmp(h.magic, kMagic, 8) != 0 || h.version != kVersion ||
        h.header_bytes != sizeof(FileHeader) || h.model_fingerprint != fp) {
      track_foreign(p.string(), fsz, mtime_ns);
      continue;
    }
    if (h.payload_bytes != fsz - sizeof(FileHeader) || uint64_t(h.prefix_len) * 4 > h.payload_bytes) {
      track_foreign(p.string(), fsz, mtime_ns);
      continue;
    }
    std::vector<uint8_t> tb;
    if (!read_range(p.string(), sizeof(FileHeader), size_t(h.prefix_len) * 4, &tb) ||
        hash_bytes(tb.data(), tb.size()) != h.tokens_hash) {
      track_foreign(p.string(), fsz, mtime_ns);
      continue;
    }
    Entry e;
    e.path = p.string();
    e.toks.resize(h.prefix_len);
    if (!tb.empty()) std::memcpy(e.toks.data(), tb.data(), tb.size());
    e.file_bytes = fsz;
    e.mtime_ns = mtime_ns;
    e.seq = next_seq_++;
    total_ += size_t(fsz);
    entries_.push_back(std::move(e));
  }
  enabled_ = true;
  evict();
  return true;
}

void DiskPrefixCache::drop(size_t idx, bool unlink_file) {
  if (idx >= entries_.size()) return;
  if (unlink_file) ::unlink(entries_[idx].path.c_str());
  total_ -= std::min<size_t>(total_, size_t(entries_[idx].file_bytes));
  entries_.erase(entries_.begin() + std::ptrdiff_t(idx));
}

void DiskPrefixCache::evict() {
  // Evict foreign-fingerprint / stale .q4pc files first so the directory stays bounded across model/MTP changes.
  while (total_ + foreign_bytes_ > max_bytes_ && !foreign_.empty()) {
    size_t oldest = 0;
    for (size_t i = 1; i < foreign_.size(); ++i) {
      const auto& a = foreign_[i]; const auto& b = foreign_[oldest];
      if (a.mtime_ns < b.mtime_ns || (a.mtime_ns == b.mtime_ns && a.seq < b.seq)) oldest = i;
    }
    ::unlink(foreign_[oldest].path.c_str());
    foreign_bytes_ -= std::min<size_t>(foreign_bytes_, size_t(foreign_[oldest].file_bytes));
    foreign_.erase(foreign_.begin() + std::ptrdiff_t(oldest));
  }
  while (total_ + foreign_bytes_ > max_bytes_ && !entries_.empty()) {
    size_t oldest = 0;
    for (size_t i = 1; i < entries_.size(); ++i) {
      const auto& a = entries_[i]; const auto& b = entries_[oldest];
      if (a.mtime_ns < b.mtime_ns || (a.mtime_ns == b.mtime_ns && a.seq < b.seq)) oldest = i;
    }
    drop(oldest, true);
  }
}

bool DiskPrefixCache::save(const PrefixSnapData& s, double* ms, size_t* bytes, std::string* err) {
  auto t0 = std::chrono::steady_clock::now();
  if (ms) *ms = 0;
  if (bytes) *bytes = 0;
  if (!enabled_) { set_err(err, "cache not enabled"); return false; }
  uint64_t total = sizeof(FileHeader) + uint64_t(s.byte_size());
  // fixed overhead: pos(8) + 14 length words + outer counts for 7 nested groups
  total += 8 + 8 * (3 + 7 + 4) + 8 * (s.conv.size() + s.rec.size() + s.ikc.size() + s.bkeys.size() +
                                      s.kc.size() + s.vc.size() + s.ipos.size());
  if (s.kv_q8) total += 8 * (4 + s.kc8.size() + s.vc8.size() + s.kcs.size() + s.vcs.size());
  const bool has_df = !s.dflash_kc.empty() || !s.dflash_vc.empty() || s.dflash_ctx_len > 0u;
  if (has_df) total += 24;
  if (total > max_bytes_) return true;

  uint64_t tokhash = hash_bytes(s.toks.data(), s.toks.size() * 4);
  std::string base = dir_ + "/" + hex16(fp_) + "_" + std::to_string(s.toks.size()) + "_" + hex16(tokhash);
  std::string final_path = base + ".q4pc";
  std::string tmp_path = base + ".q4pc.tmp." + std::to_string(::getpid());

  int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) { set_err(err, "open tmp failed: " + tmp_path); return false; }
  FileHeader h;
  std::memset(&h, 0, sizeof h);
  bool ok = write_all(fd, &h, sizeof h);
  Writer w(fd);
  w.put(s.toks.data(), s.toks.size() * 4);
  uint32_t posw[2] = {s.pos, 0};
  w.put(posw, 8);
  w.vec(s.logits); w.vec(s.last_h); w.vec(s.ple_conv);
  w.vecs(s.conv); w.vecs(s.rec);
  w.vecs(s.ikc); w.vecs(s.bkeys); w.vecs(s.kc); w.vecs(s.vc); w.vecs(s.ipos);
  w.vec(s.mtp_kc); w.vec(s.mtp_vc); w.vec(s.mtp_ikc); w.vec(s.mtp_bkeys);
  if (s.kv_q8) { w.vecs(s.kc8); w.vecs(s.vc8); w.vecs(s.kcs); w.vecs(s.vcs); }
  if (has_df) {
    uint64_t dlen = s.dflash_ctx_len;
    w.put(&dlen, 8);
    w.vec(s.dflash_kc);
    w.vec(s.dflash_vc);
  }
  w.flush();
  ok = ok && w.ok;

  std::memcpy(h.magic, kMagic, 8);
  h.version = kVersion;
  h.header_bytes = sizeof(FileHeader);
  h.model_fingerprint = fp_;
  h.prefix_len = uint32_t(s.toks.size());
  h.mtp_offset = s.mtp_offset;
  h.cur_slot = s.cur_slot;
  h.ple_slot = s.ple_slot;
  h.ple_hist[0] = s.ple_hist[0];
  h.ple_hist[1] = s.ple_hist[1];
  h.last_tok = s.last_tok;
  h.flags = (s.kv_q8 ? kFlagKvQ8 : 0u) | (has_df ? kFlagDFlash : 0u);
  h.tokens_hash = tokhash;
  h.payload_bytes = w.bytes;
  h.payload_hash = w.hash.finish();
  if (ok) ok = ::pwrite(fd, &h, sizeof h, 0) == ssize_t(sizeof h);
  if (ok) ok = ::fsync(fd) == 0;
  ::close(fd);
  if (!ok) {
    ::unlink(tmp_path.c_str());
    set_err(err, "write failed: " + tmp_path);
    return false;
  }
  if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
    set_err(err, "rename failed: " + final_path);
    return false;
  }
  int dfd = ::open(dir_.c_str(), O_RDONLY);
  if (dfd >= 0) { ::fsync(dfd); ::close(dfd); }

  // Replace any index entry with identical toks (or same path).
  for (size_t i = 0; i < entries_.size();) {
    if (entries_[i].toks == s.toks || entries_[i].path == final_path) {
      bool same = entries_[i].path == final_path;
      drop(i, !same);
    } else {
      ++i;
    }
  }
  struct stat st;
  Entry e;
  e.path = final_path;
  e.toks = s.toks;
  e.file_bytes = sizeof(FileHeader) + w.bytes;
  e.mtime_ns = (::stat(final_path.c_str(), &st) == 0) ? stat_mtime_ns(st) : 0;
  e.seq = next_seq_++;
  total_ += size_t(e.file_bytes);
  entries_.push_back(std::move(e));
  size_t saved = size_t(sizeof(FileHeader) + w.bytes);
  evict();
  if (bytes) *bytes = saved;
  if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

bool DiskPrefixCache::find_longest_match(const int32_t* toks, size_t len, size_t max_seq, size_t* idx,
                                         size_t* match_len) const {
  bool found = false;
  size_t best = 0, best_i = 0;
  for (size_t i = 0; i < entries_.size(); ++i) {
    const auto& t = entries_[i].toks;
    size_t n = t.size();
    if (n == 0 || n > len || n > max_seq) continue;
    if (found && n <= best) continue;
    if (std::memcmp(t.data(), toks, n * sizeof(int32_t)) != 0) continue;
    found = true; best = n; best_i = i;
  }
  if (found) {
    if (idx) *idx = best_i;
    if (match_len) *match_len = best;
  }
  return found;
}

bool DiskPrefixCache::load_entry(size_t idx, PrefixSnapData* out, double* ms, size_t* bytes,
                                 std::string* err) {
  auto t0 = std::chrono::steady_clock::now();
  if (ms) *ms = 0;
  if (bytes) *bytes = 0;
  if (idx >= entries_.size() || !out) { set_err(err, "bad entry index"); return false; }
  const std::string path = entries_[idx].path;
  auto fail = [&](const std::string& m) {
    set_err(err, m + ": " + path);
    drop(idx, true);
    return false;
  };
  struct stat st;
  if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return fail("missing file");
  uint64_t fsz = uint64_t(st.st_size);
  if (fsz < sizeof(FileHeader)) return fail("truncated header");
  std::vector<uint8_t> buf;
  if (!read_range(path, 0, size_t(fsz), &buf)) return fail("read failed");
  FileHeader h;
  std::memcpy(&h, buf.data(), sizeof h);
  if (std::memcmp(h.magic, kMagic, 8) != 0) return fail("bad magic");
  if (h.version != kVersion || h.header_bytes != sizeof(FileHeader)) return fail("bad version");
  if (h.model_fingerprint != fp_) return fail("fingerprint mismatch");
  if (h.flags & ~(kFlagKvQ8 | kFlagDFlash)) return fail("unknown flags");
  if (h.payload_bytes != fsz - sizeof(FileHeader)) return fail("size mismatch");
  if (uint64_t(h.prefix_len) * 4 > h.payload_bytes) return fail("bad prefix_len");
  const uint8_t* payload = buf.data() + sizeof(FileHeader);
  if (hash_bytes(payload, size_t(h.prefix_len) * 4) != h.tokens_hash) return fail("tokens hash mismatch");
  if (hash_bytes(payload, size_t(h.payload_bytes)) != h.payload_hash) return fail("payload hash mismatch");

  PrefixSnapData d;
  Reader r{payload, size_t(h.payload_bytes)};
  d.toks.resize(h.prefix_len);
  if (h.prefix_len) r.raw(d.toks.data(), size_t(h.prefix_len) * 4);
  uint32_t posw[2] = {0, 0};
  r.raw(posw, 8);
  d.pos = posw[0];
  r.vec(d.logits); r.vec(d.last_h); r.vec(d.ple_conv);
  r.vecs(d.conv); r.vecs(d.rec);
  r.vecs(d.ikc); r.vecs(d.bkeys); r.vecs(d.kc); r.vecs(d.vc); r.vecs(d.ipos);
  r.vec(d.mtp_kc); r.vec(d.mtp_vc); r.vec(d.mtp_ikc); r.vec(d.mtp_bkeys);
  if (h.flags & kFlagKvQ8) {
    d.kv_q8 = true;
    r.vecs(d.kc8); r.vecs(d.vc8); r.vecs(d.kcs); r.vecs(d.vcs);
  }
  if (h.flags & kFlagDFlash) {
    uint64_t dlen = 0;
    if (!r.raw(&dlen, 8)) return fail("malformed dflash len");
    d.dflash_ctx_len = uint32_t(dlen);
    r.vec(d.dflash_kc); r.vec(d.dflash_vc);
  }
  if (!r.ok || r.remaining != 0) return fail("malformed payload");
  d.cur_slot = h.cur_slot;
  d.ple_slot = h.ple_slot;
  d.ple_hist[0] = h.ple_hist[0];
  d.ple_hist[1] = h.ple_hist[1];
  d.last_tok = h.last_tok;
  d.mtp_offset = h.mtp_offset;
  *out = std::move(d);

  ::utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
  if (::stat(path.c_str(), &st) == 0) entries_[idx].mtime_ns = stat_mtime_ns(st);
  entries_[idx].seq = next_seq_++;
  if (bytes) *bytes = size_t(fsz);
  if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

}  // namespace qwen4
