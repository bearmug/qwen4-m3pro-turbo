#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

#include "prefix_cache_disk.h"

using namespace qwen4;
namespace fs = std::filesystem;

static int g_fail = 0;
#define CHECK(c)                                                           \
  do {                                                                     \
    if (!(c)) {                                                            \
      std::fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); \
      ++g_fail;                                                            \
    }                                                                      \
  } while (0)

static PrefixSnapData make_snap(std::vector<int32_t> toks, uint32_t seed, size_t scale = 1, bool kv_q8 = false) {
  std::mt19937 rng(seed);
  PrefixSnapData s;
  s.toks = std::move(toks);
  s.pos = uint32_t(s.toks.size());
  s.cur_slot = rng() % 100; s.ple_slot = rng() % 100;
  s.ple_hist[0] = int64_t(rng()) * 77; s.ple_hist[1] = -int64_t(rng());
  s.last_tok = int32_t(rng());
  s.mtp_offset = rng() % 50;
  auto fl = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = float(rng() % 100000) / 7.0f - 3000.f; return v; };
  auto u16 = [&](size_t n) { std::vector<uint16_t> v(n); for (auto& x : v) x = uint16_t(rng()); return v; };
  auto i32 = [&](size_t n) { std::vector<int32_t> v(n); for (auto& x : v) x = int32_t(rng()); return v; };
  s.logits = fl(64 * scale); s.last_h = fl(16); s.ple_conv = fl(9);
  const int L = 40;
  for (int i = 0; i < L; ++i) {
    bool gdn = i % 4 != 3;
    s.conv.push_back(gdn ? fl(13 * scale) : std::vector<float>());
    s.rec.push_back(gdn ? fl(29 * scale) : std::vector<float>());
    s.ikc.push_back(i % 5 == 0 ? u16(11) : std::vector<uint16_t>());
    s.bkeys.push_back(!gdn ? u16(7) : std::vector<uint16_t>());
    s.kc.push_back(!gdn && !kv_q8 ? u16(101 * scale) : std::vector<uint16_t>());
    s.vc.push_back(!gdn && !kv_q8 ? u16(103 * scale) : std::vector<uint16_t>());
    if (kv_q8) {  // N3: int8 K/V (512 B/tok) + FP16 group scales (16 B/tok) instead of FP16 kc/vc
      std::vector<int8_t> k8, v8;
      if (!gdn) {
        k8.resize(2 * 256 * scale); v8.resize(2 * 256 * scale);
        for (auto& x : k8) x = int8_t(rng());
        for (auto& x : v8) x = int8_t(rng());
      }
      s.kc8.push_back(std::move(k8)); s.vc8.push_back(std::move(v8));
      s.kcs.push_back(!gdn ? u16(2 * 4 * scale) : std::vector<uint16_t>());
      s.vcs.push_back(!gdn ? u16(2 * 4 * scale) : std::vector<uint16_t>());
    }
    s.ipos.push_back(i % 5 == 0 ? i32(5) : std::vector<int32_t>());
  }
  s.mtp_kc = fl(17); s.mtp_vc = fl(19); s.mtp_ikc = u16(3); /* mtp_bkeys left empty */
  s.kv_q8 = kv_q8;
  return s;
}

static bool same(const PrefixSnapData& a, const PrefixSnapData& b) {
  return a.toks == b.toks && a.pos == b.pos && a.cur_slot == b.cur_slot && a.ple_slot == b.ple_slot &&
         a.ple_hist[0] == b.ple_hist[0] && a.ple_hist[1] == b.ple_hist[1] && a.last_tok == b.last_tok &&
         a.logits == b.logits && a.last_h == b.last_h && a.ple_conv == b.ple_conv && a.conv == b.conv &&
         a.rec == b.rec && a.ikc == b.ikc && a.bkeys == b.bkeys && a.kc == b.kc && a.vc == b.vc &&
         a.ipos == b.ipos && a.mtp_offset == b.mtp_offset && a.mtp_kc == b.mtp_kc && a.mtp_vc == b.mtp_vc &&
         a.mtp_ikc == b.mtp_ikc && a.mtp_bkeys == b.mtp_bkeys && a.kv_q8 == b.kv_q8 && a.kc8 == b.kc8 &&
         a.vc8 == b.vc8 && a.kcs == b.kcs && a.vcs == b.vcs;
}

static std::vector<int32_t> seq(int n, int base = 1) {
  std::vector<int32_t> v(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) v[size_t(i)] = base + i * 3;
  return v;
}

static void set_mtime(const std::string& p, long sec) {
  struct timespec ts[2] = {{sec, 0}, {sec, 0}};
  ::utimensat(AT_FDCWD, p.c_str(), ts, 0);
}

static size_t count_ext(const std::string& dir, const std::string& needle) {
  size_t n = 0;
  for (auto& e : fs::directory_iterator(dir))
    if (e.path().filename().string().find(needle) != std::string::npos) ++n;
  return n;
}

static void flip_byte(const std::string& p, uint64_t off) {
  std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
  f.seekg(std::streamoff(off)); char c; f.read(&c, 1);
  c = char(c ^ 0x5A);
  f.seekp(std::streamoff(off)); f.write(&c, 1);
}

int main() {
  fs::path root = fs::temp_directory_path() / ("q4pc_test_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  const uint64_t FP = 0x1234abcdULL;
  const size_t BIG = size_t(1) << 40;
  std::string err;

  // 1. round trip
  {
    std::string d = (root / "rt/nested").string();
    DiskPrefixCache c;
    CHECK(c.init(d, FP, BIG, &err));
    PrefixSnapData s = make_snap(seq(50), 1);
    double ms = -1; size_t by = 0;
    CHECK(c.save(s, &ms, &by, &err));
    CHECK(by > s.byte_size());
    CHECK(c.entry_count() == 1);
    DiskPrefixCache c2;
    CHECK(c2.init(d, FP, BIG, &err));
    CHECK(c2.entry_count() == 1);
    CHECK(c2.total_bytes() == by);
    size_t idx = 99, ml = 0;
    auto q = seq(60);
    CHECK(c2.find_longest_match(q.data(), q.size(), 1000, &idx, &ml));
    CHECK(ml == 50);
    PrefixSnapData o;
    CHECK(c2.load_entry(idx, &o, &ms, &by, &err));
    CHECK(same(s, o));
    // empty-ish snapshot also round trips
    PrefixSnapData e; e.toks = {5, 6};
    CHECK(c2.save(e, nullptr, nullptr, &err));
    DiskPrefixCache c3;
    CHECK(c3.init(d, FP, BIG, &err));
    CHECK(c3.entry_count() == 2);
    auto q2 = std::vector<int32_t>{5, 6, 7};
    CHECK(c3.find_longest_match(q2.data(), q2.size(), 100, &idx, &ml) && ml == 2);
    PrefixSnapData o2;
    CHECK(c3.load_entry(idx, &o2, nullptr, nullptr, &err));
    CHECK(same(e, o2));
  }

  // 2. longest prefix + max_seq
  {
    std::string d = (root / "match").string();
    DiskPrefixCache c;
    CHECK(c.init(d, FP, BIG, &err));
    for (int n : {10, 20, 30}) CHECK(c.save(make_snap(seq(n), unsigned(n)), nullptr, nullptr, &err));
    CHECK(c.save(make_snap(seq(25, 1000), 9), nullptr, nullptr, &err));  // diverging
    auto q = seq(40);
    size_t idx, ml;
    CHECK(c.find_longest_match(q.data(), q.size(), 1000, &idx, &ml) && ml == 30);
    CHECK(c.find_longest_match(q.data(), q.size(), 29, &idx, &ml) && ml == 20);
    CHECK(c.find_longest_match(q.data(), 25, 1000, &idx, &ml) && ml == 20);
    CHECK(!c.find_longest_match(q.data(), q.size(), 9, &idx, &ml));
    CHECK(!c.find_longest_match(q.data(), 5, 1000, &idx, &ml));
    // identical toks replaced, not duplicated
    CHECK(c.save(make_snap(seq(30), 77), nullptr, nullptr, &err));
    CHECK(c.entry_count() == 4);
  }

  // 3. fingerprint isolation
  {
    std::string d = (root / "fp").string();
    DiskPrefixCache a, b;
    CHECK(a.init(d, 111, BIG, &err));
    CHECK(a.save(make_snap(seq(12), 3), nullptr, nullptr, &err));
    CHECK(b.init(d, 222, BIG, &err));
    CHECK(b.entry_count() == 0);
    CHECK(fs::exists(d));
    DiskPrefixCache a2;
    CHECK(a2.init(d, 111, BIG, &err));
    CHECK(a2.entry_count() == 1);
    // Foreign-fingerprint .q4pc files count toward total dir budget and are evicted first.
    {
      size_t one_sz = a2.total_bytes();
      DiskPrefixCache b2;
      CHECK(b2.init(d, 222, one_sz + 4096, &err));
      CHECK(b2.entry_count() == 0);
      CHECK(b2.save(make_snap(seq(12), 4), nullptr, nullptr, &err));
      CHECK(b2.entry_count() == 1);
      // Old fingerprint-111 file should have been evicted to stay within budget.
      DiskPrefixCache a3;
      CHECK(a3.init(d, 111, BIG, &err));
      CHECK(a3.entry_count() == 0);
    }

    fs::path m = root / "model"; fs::create_directories(m);
    { std::ofstream(m / "config.json") << "{\"a\":1}"; }
    { std::ofstream(m / "x.safetensors") << "abc"; }
    std::string mtp = (root / "mtp.bin").string();
    { std::ofstream f(mtp, std::ios::binary); f << std::string(200000, 'a'); }
    uint64_t f0 = DiskPrefixCache::compute_model_fingerprint(m.string(), mtp);
    CHECK(f0 == DiskPrefixCache::compute_model_fingerprint(m.string(), mtp));
    CHECK(f0 != DiskPrefixCache::compute_model_fingerprint(m.string(), ""));
    { std::ofstream f(mtp, std::ios::binary); f << std::string(200000, 'b'); }
    uint64_t f1 = DiskPrefixCache::compute_model_fingerprint(m.string(), mtp);
    CHECK(f1 != f0);
    { std::ofstream f(mtp, std::ios::binary); f << std::string(200001, 'b'); }
    CHECK(DiskPrefixCache::compute_model_fingerprint(m.string(), mtp) != f1);
    { std::ofstream(m / "y.safetensors") << "z"; }
    CHECK(DiskPrefixCache::compute_model_fingerprint(m.string(), "") !=
          DiskPrefixCache::compute_model_fingerprint((root / "nonexistent").string(), ""));
    (void)DiskPrefixCache::compute_model_fingerprint("/nonexistent_zz", "/nonexistent_yy");
    // attn override: empty keeps the legacy fingerprint; different files / content change it
    std::string ao1 = (root / "ao1.bin").string(), ao2 = (root / "ao2.bin").string();
    { std::ofstream f(ao1, std::ios::binary); f << std::string(150000, 'p'); }
    { std::ofstream f(ao2, std::ios::binary); f << std::string(150000, 'q'); }
    uint64_t base_fp = DiskPrefixCache::compute_model_fingerprint(m.string(), mtp, "", 1.0f, "");
    uint64_t fa1 = DiskPrefixCache::compute_model_fingerprint(m.string(), mtp, "", 1.0f, ao1);
    uint64_t fa2 = DiskPrefixCache::compute_model_fingerprint(m.string(), mtp, "", 1.0f, ao2);
    CHECK(base_fp == DiskPrefixCache::compute_model_fingerprint(m.string(), mtp));
    CHECK(fa1 != base_fp);
    CHECK(fa1 != fa2);
    CHECK(fa1 == DiskPrefixCache::compute_model_fingerprint(m.string(), mtp, "", 1.0f, ao1));
  }

  // 4. corruption
  {
    std::string d = (root / "corrupt").string();
    {
      DiskPrefixCache c;
      CHECK(c.init(d, FP, BIG, &err));
      for (int n : {10, 20, 30, 40}) CHECK(c.save(make_snap(seq(n), unsigned(n), 3), nullptr, nullptr, &err));
    }
    DiskPrefixCache c;
    CHECK(c.init(d, FP, BIG, &err));
    CHECK(c.entry_count() == 4);
    auto path_for = [&](size_t len) {
      auto q = seq(int(len));
      size_t idx, ml;
      CHECK(c.find_longest_match(q.data(), q.size(), len, &idx, &ml));
      return c.entry_path(idx);
    };
    std::string p10 = path_for(10), p20 = path_for(20), p30 = path_for(30), p40 = path_for(40);
    flip_byte(p10, fs::file_size(p10) - 5);                        // payload byte
    fs::resize_file(p20, fs::file_size(p20) - 17);                 // truncate
    flip_byte(p30, 0);                                             // magic
    // p40 stays good
    auto q = seq(100);
    PrefixSnapData o;
    size_t idx, ml;
    // 40 good
    CHECK(c.find_longest_match(q.data(), q.size(), 100, &idx, &ml) && ml == 40);
    CHECK(c.load_entry(idx, &o, nullptr, nullptr, &err));
    // corrupt ones: load fails and entry is dropped
    for (size_t len : {size_t(30), size_t(20), size_t(10)}) {
      CHECK(c.find_longest_match(q.data(), q.size(), len, &idx, &ml) && ml == len);
      CHECK(!c.load_entry(idx, &o, nullptr, nullptr, &err));
      CHECK(!err.empty());
      CHECK(!c.find_longest_match(q.data(), q.size(), len, &idx, &ml) || ml < len);
    }
    CHECK(c.entry_count() == 1);
    CHECK(!fs::exists(p10) && !fs::exists(p20) && !fs::exists(p30));
    CHECK(fs::exists(p40));
    // fresh init after corruption: damaged files skipped on init (header/size-level)
    {
      PrefixSnapData s = make_snap(seq(15), 5, 2);
      CHECK(c.save(s, nullptr, nullptr, &err));
      std::string p15 = path_for(15);
      fs::resize_file(p15, fs::file_size(p15) - 3);
      flip_byte(p40, 1);
      DiskPrefixCache c2;
      CHECK(c2.init(d, FP, BIG, &err));
      CHECK(c2.entry_count() == 0);
      // garbage file with .q4pc name
      { std::ofstream(fs::path(d) / "junk.q4pc") << "garbage"; }
      DiskPrefixCache c3;
      CHECK(c3.init(d, FP, BIG, &err));
      CHECK(c3.entry_count() == 0);
    }
    // index loaded but file replaced by garbage of the same size before load
    {
      DiskPrefixCache c4;
      CHECK(c4.init(d, FP, BIG, &err));
      PrefixSnapData s = make_snap(seq(8), 8);
      CHECK(c4.save(s, nullptr, nullptr, &err));
      std::string p = c4.entry_path(c4.entry_count() - 1);
      auto sz = fs::file_size(p);
      { std::ofstream f(p, std::ios::binary | std::ios::trunc); f << std::string(sz, 'x'); }
      CHECK(!c4.load_entry(c4.entry_count() - 1, &o, nullptr, nullptr, &err));
    }
  }

  // 5. bounded LRU
  {
    std::string d = (root / "lru").string();
    fs::create_directories(d);
    { std::ofstream(fs::path(d) / "keep.txt") << "unrelated"; }
    { std::ofstream(fs::path(d) / "other.bin") << "unrelated2"; }
    PrefixSnapData probe = make_snap(seq(10), 1, 4);
    DiskPrefixCache big;
    CHECK(big.init((root / "lru_probe").string(), FP, BIG, &err));
    size_t one = 0;
    CHECK(big.save(probe, nullptr, &one, &err));
    CHECK(one > 0);

    DiskPrefixCache c;
    CHECK(c.init(d, FP, one * 5 / 2, &err));  // fits two entries
    CHECK(c.save(make_snap(seq(10, 1), 1, 4), nullptr, nullptr, &err));
    auto q1 = seq(10, 1);
    size_t idx, ml;
    CHECK(c.find_longest_match(q1.data(), q1.size(), 100, &idx, &ml));
    std::string pa = c.entry_path(idx);
    set_mtime(pa, 1000);
    CHECK(c.save(make_snap(seq(10, 2), 2, 4), nullptr, nullptr, &err));
    auto q2 = seq(10, 2);
    CHECK(c.find_longest_match(q2.data(), q2.size(), 100, &idx, &ml));
    std::string pb = c.entry_path(idx);
    CHECK(c.entry_count() == 2);
    // reindex to pick up mtimes, set B newer than A
    set_mtime(pb, 2000);
    DiskPrefixCache c2;
    CHECK(c2.init(d, FP, one * 5 / 2, &err));
    CHECK(c2.entry_count() == 2);
    CHECK(c2.save(make_snap(seq(10, 3), 3, 4), nullptr, nullptr, &err));
    CHECK(c2.entry_count() == 2);
    CHECK(!fs::exists(pa));  // oldest evicted
    CHECK(fs::exists(pb));
    CHECK(c2.total_bytes() <= one * 5 / 2);
    CHECK(fs::exists(fs::path(d) / "keep.txt"));
    CHECK(fs::exists(fs::path(d) / "other.bin"));
    // shrinking on init evicts too
    DiskPrefixCache c3;
    CHECK(c3.init(d, FP, one + one / 2, &err));
    CHECK(c3.entry_count() == 1);
    CHECK(fs::exists(fs::path(d) / "keep.txt"));
    // oversize skipped
    size_t by = 123;
    size_t before = c3.entry_count();
    CHECK(c3.save(make_snap(seq(10, 9), 9, 40), nullptr, &by, &err));
    CHECK(by == 0);
    CHECK(c3.entry_count() == before);
    CHECK(count_ext(d, ".q4pc.tmp.") == 0);
  }

  // 6. temp hygiene
  {
    std::string d = (root / "tmp").string();
    fs::create_directories(d);
    { std::ofstream(fs::path(d) / "0000_1_2.q4pc.tmp.4242") << "stale"; }
    { std::ofstream(fs::path(d) / "keep.dat") << "k"; }
    DiskPrefixCache c;
    CHECK(c.init(d, FP, BIG, &err));
    CHECK(count_ext(d, ".q4pc.tmp.") == 0);
    CHECK(fs::exists(fs::path(d) / "keep.dat"));
    CHECK(c.save(make_snap(seq(7), 7), nullptr, nullptr, &err));
    CHECK(count_ext(d, ".q4pc.tmp.") == 0);
    CHECK(count_ext(d, ".q4pc") == 1);
  }

  // 7. N3 kv_q8: distinct fingerprints + Q8 round trip (int8 K/V + FP16 scales, header flag) + no FP16/Q8 collision
  {
    fs::path m = root / "model_q8";
    fs::create_directories(m);
    { std::ofstream f(m / "config.json"); f << "{\"a\":1}"; }
    { std::ofstream f(m / "w.safetensors", std::ios::binary); f << std::string(4096, 'w'); }
    const uint64_t f16 = DiskPrefixCache::compute_model_fingerprint(m.string(), "");
    const uint64_t f16b = DiskPrefixCache::compute_model_fingerprint(m.string(), "", "", 1.0f, "", false);
    const uint64_t f8 = DiskPrefixCache::compute_model_fingerprint(m.string(), "", "", 1.0f, "", true);
    CHECK(f16 == f16b);  // kv_q8=0 keeps the legacy fingerprint
    CHECK(f8 != f16);    // kv_q8=1 must never collide with FP16
    CHECK(f8 == DiskPrefixCache::compute_model_fingerprint(m.string(), "", "", 1.0f, "", true));

    std::string d = (root / "q8").string();
    const PrefixSnapData s8 = make_snap(seq(33), 41, 5, true);
    const PrefixSnapData s16 = make_snap(seq(33), 41, 5, false);
    {
      DiskPrefixCache c8;
      CHECK(c8.init(d, f8, BIG, &err));
      size_t by = 0;
      CHECK(c8.save(s8, nullptr, &by, &err));
      CHECK(by > s8.byte_size());
      CHECK(c8.entry_count() == 1);
    }
    {
      // reopen (restart): Q8 entry loads under the Q8 fingerprint and is bit-identical
      DiskPrefixCache c8;
      CHECK(c8.init(d, f8, BIG, &err));
      CHECK(c8.entry_count() == 1);
      auto q = seq(40);
      size_t idx = 0, ml = 0;
      CHECK(c8.find_longest_match(q.data(), q.size(), 1000, &idx, &ml) && ml == 33);
      PrefixSnapData o;
      CHECK(c8.load_entry(idx, &o, nullptr, nullptr, &err));
      CHECK(o.kv_q8);
      CHECK(same(s8, o));
      CHECK(o.kc.size() == 40 && o.kc8.size() == 40 && o.kcs.size() == 40);
    }
    {
      // FP16 engine (kv_q8=0 fingerprint) sees no Q8 entry in the same directory
      DiskPrefixCache c16;
      CHECK(c16.init(d, f16, BIG, &err));
      CHECK(c16.entry_count() == 0);
      CHECK(c16.save(s16, nullptr, nullptr, &err));
      CHECK(c16.entry_count() == 1);
      PrefixSnapData o;
      auto q = seq(40);
      size_t idx = 0, ml = 0;
      CHECK(c16.find_longest_match(q.data(), q.size(), 1000, &idx, &ml));
      CHECK(c16.load_entry(idx, &o, nullptr, nullptr, &err));
      CHECK(!o.kv_q8 && o.kc8.empty() && same(s16, o));
    }
    {
      // both entries coexist (same tokens, different fingerprints) and each cache only loads its own
      DiskPrefixCache c8;
      CHECK(c8.init(d, f8, BIG, &err));
      CHECK(c8.entry_count() == 1);
      PrefixSnapData o;
      CHECK(c8.load_entry(0, &o, nullptr, nullptr, &err));
      CHECK(o.kv_q8 && same(s8, o));
    }
  }

  std::error_code ec;
  fs::remove_all(root, ec);
  if (g_fail) { std::fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
  std::puts("all prefix_cache_disk tests passed");
  return 0;
}
