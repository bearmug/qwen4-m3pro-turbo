// ple_prefetch.mm - see ple_prefetch.h
#include "ple_prefetch.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <chrono>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/types.h>
#include <unistd.h>
#include <unordered_map>

namespace qwen4 {

namespace {

const char* kPre = "language_model.model.layers.1.ple.ple_embedding.";

inline int64_t mod_pos(int64_t a, int64_t b) {
    int64_t r = a % b;
    return (r < 0) ? (r + b) : r;
}

inline float bf16_at(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool read_i64(const SafetensorsModel& m, const std::string& name, int64_t* out, size_t n, std::string* err) {
    const TensorInfo* t = m.find(name);
    if (!t || t->dtype != "I64" || t->nbytes != n * sizeof(int64_t)) {
        if (err) *err = "missing/bad I64 tensor: " + name;
        return false;
    }
    std::memcpy(out, t->ptr, n * sizeof(int64_t));
    return true;
}

bool pread_exact(int fd, void* buf, size_t nbytes, uint64_t offset, std::string* err) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t rem = nbytes;
    uint64_t off = offset;
    while (rem > 0) {
        ssize_t n = ::pread(fd, p, rem, static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("pread failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            if (err) *err = "pread: unexpected EOF";
            return false;
        }
        p += n;
        rem -= static_cast<size_t>(n);
        off += static_cast<uint64_t>(n);
    }
    return true;
}

}  // namespace

PlePrefetcher::~PlePrefetcher() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_job_.notify_all();
    if (worker_.joinable()) worker_.join();
    if (io_pool_) {
        {
            std::lock_guard<std::mutex> lk(io_pool_->mu);
            io_pool_->stop = true;
        }
        io_pool_->cv_start.notify_all();
        for (auto& t : io_pool_->threads) {
            if (t.joinable()) t.join();
        }
        io_pool_.reset();
    }
    for (int fd : shard_fds_) ::close(fd);
    shard_fds_.clear();
}

bool PlePrefetcher::init(const SafetensorsModel& model, std::string* err) {
    std::string pre = kPre;
    if (!read_i64(model, pre + "layer_multipliers", params_.mult, 3, err)) return false;
    if (!read_i64(model, pre + "ngram_heads_offsets", params_.offsets, 16, err)) return false;
    if (!read_i64(model, pre + "ngram_heads_vocab_sizes", params_.sizes, 16, err)) return false;
    for (int h = 0; h < 16; ++h) {
        if (params_.sizes[h] <= 0) {
            if (err) *err = "non-positive ngram head vocab size";
            return false;
        }
    }
    const TensorInfo* ws = model.find(pre + "ngram_embedding.weight_scale");
    if (!ws || ws->dtype != "BF16" || ws->nbytes < 2) {
        if (err) *err = "missing/bad weight_scale";
        return false;
    }
    weight_scale_ = bf16_at(ws->ptr);

    if (worker_.joinable()) {
        if (err) *err = "PlePrefetcher already initialized";
        return false;
    }
    shards_.clear();
    shard_offsets_.clear();
    total_rows_ = 0;
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        for (int fd : shard_fds_) ::close(fd);
        shard_fds_.clear();
        shards_.clear();
        shard_offsets_.clear();
        total_rows_ = 0;
        return false;
    };
    auto in_bounds = [](const TensorInfo* t, size_t fsize) {
        return t->nbytes <= fsize && t->data_offset <= fsize - t->nbytes;
    };
    std::unordered_map<int, int> fd_by_shard;
    int64_t acc = 0;
    for (int s = 0; s < 128; ++s) {
        std::string base = pre + "ngram_embedding.shards." + std::to_string(s);
        const TensorInfo* w = model.find(base + ".weight");
        const TensorInfo* sc = model.find(base + ".scales");
        const TensorInfo* bi = model.find(base + ".biases");
        if (!w || !sc || !bi || w->dtype != "U32" || sc->dtype != "BF16" || bi->dtype != "BF16" ||
            w->shape.size() != 2 || w->shape[1] != 16 || sc->shape.size() != 2 || sc->shape[1] != 4 ||
            bi->shape.size() != 2 || bi->shape[1] != 4 || sc->shape[0] != w->shape[0] ||
            bi->shape[0] != w->shape[0] || w->shape[0] < 0 ||
            w->nbytes != static_cast<uint64_t>(w->shape[0]) * 64ULL ||
            sc->nbytes != static_cast<uint64_t>(sc->shape[0]) * 8ULL ||
            bi->nbytes != static_cast<uint64_t>(bi->shape[0]) * 8ULL) {
            return fail("missing/bad PLE shard " + std::to_string(s));
        }
        const int si = w->shard_idx;
        if (si < 0 || static_cast<size_t>(si) >= model.shards().size() || sc->shard_idx != si ||
            bi->shard_idx != si) {
            return fail("bad shard_idx for PLE shard " + std::to_string(s));
        }
        const ShardInfo& file = model.shards()[static_cast<size_t>(si)];
        if (!in_bounds(w, file.size) || !in_bounds(sc, file.size) || !in_bounds(bi, file.size)) {
            return fail("PLE shard " + std::to_string(s) + " tensor range exceeds file size");
        }
        int fd;
        auto fit = fd_by_shard.find(si);
        if (fit == fd_by_shard.end()) {
            fd = ::open(file.path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) return fail("open failed: " + file.path);
            (void)::fcntl(fd, F_RDAHEAD, 0);
            shard_fds_.push_back(fd);
            fd_by_shard[si] = fd;
        } else {
            fd = fit->second;
        }
        Shard sh;
        sh.fd = fd;
        sh.w_off = w->data_offset;
        sh.s_off = sc->data_offset;
        sh.b_off = bi->data_offset;
        sh.rows = w->shape[0];
        shards_.push_back(sh);
        shard_offsets_.push_back(acc);
        acc += sh.rows;
    }
    total_rows_ = acc;

    constexpr size_t kIoThreads = 64u;
    io_pool_ = std::make_unique<IoPool>();
    io_pool_->threads.reserve(kIoThreads);
    for (size_t wi = 0; wi < kIoThreads; ++wi) {
        io_pool_->threads.emplace_back([pool = io_pool_.get()] {
            uint64_t my_epoch = 0;
            for (;;) {
                size_t n_runs, grain;
                {
                    std::unique_lock<std::mutex> lk(pool->mu);
                    pool->cv_start.wait(lk, [&] { return pool->stop || pool->epoch != my_epoch; });
                    if (pool->stop) return;
                    my_epoch = pool->epoch;
                    n_runs = pool->n_runs;
                    grain = pool->grain;
                }
                for (;;) {
                    const size_t u0 = pool->next_run.fetch_add(grain, std::memory_order_relaxed);
                    if (u0 >= n_runs) break;
                    const size_t u1 = std::min(u0 + grain, n_runs);
                    for (size_t u = u0; u < u1; ++u) {
                        try {
                            pool->run_fn(u);
                        } catch (const std::exception& ex) {
                            std::lock_guard<std::mutex> lk(pool->mu);
                            if (!pool->threw.exchange(true, std::memory_order_relaxed)) {
                                pool->exc_err = std::string("io worker exception: ") + ex.what();
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(pool->mu);
                            if (!pool->threw.exchange(true, std::memory_order_relaxed)) {
                                pool->exc_err = "io worker unknown exception";
                            }
                        }
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(pool->mu);
                    if (--pool->active_workers == 0u) pool->cv_done.notify_one();
                }
            }
        });
    }

    worker_ = std::thread([this] { worker_loop(); });
    return true;
}

void PlePrefetcher::compute_ngram_ids(const NgramParams& np, const int64_t hist[2], const int32_t* token_ids,
                                      uint32_t M, std::vector<int64_t>* ids_out, int64_t new_hist[2]) {
    const size_t L = 2 + static_cast<size_t>(M);
    std::vector<int64_t> seq(L);
    seq[0] = hist[0];
    seq[1] = hist[1];
    for (uint32_t t = 0; t < M; ++t) seq[2 + t] = static_cast<int64_t>(token_ids[t]);

    std::vector<int64_t> seg_start(L);
    int64_t last_eos = -1;
    for (size_t i = 0; i < L; ++i) {
        seg_start[i] = last_eos + 1;
        if (seq[i] == kEosId) last_eos = static_cast<int64_t>(i);
    }
    auto shifted = [&](size_t i, int64_t shift) -> int64_t {
        int64_t pos_in_seg = static_cast<int64_t>(i) - seg_start[i];
        bool valid = (pos_in_seg >= shift) && (static_cast<int64_t>(i) - shift >= 0);
        return valid ? seq[i - static_cast<size_t>(shift)] : kEosId;
    };

    ids_out->assign(static_cast<size_t>(M) * kNgramHeads, 0);
    for (uint32_t t = 0; t < M; ++t) {
        size_t i = 2 + t;
        // Wrapping unsigned arithmetic to avoid UB on signed overflow (matches int64 wraparound).
        auto mul = [](int64_t a, int64_t b) {
            return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
        };
        int64_t m0 = mul(shifted(i, 0), np.mult[0]);
        int64_t m1 = mul(shifted(i, 1), np.mult[1]);
        int64_t m2 = mul(shifted(i, 2), np.mult[2]);
        int64_t bi = m0 ^ m1;
        int64_t tri = bi ^ m2;
        for (uint32_t h = 0; h < kNgramHeads; ++h) {
            int64_t mixed = (h < kHeadsPerNgram) ? bi : tri;
            (*ids_out)[t * kNgramHeads + h] = mod_pos(mixed, np.sizes[h]) + np.offsets[h];
        }
    }
    new_hist[0] = seq[M];
    new_hist[1] = seq[M + 1];
}

// Decode one (token, head) PLE row: three stateless preads + 4-bit dequant into dst (kHeadDim floats).
bool PlePrefetcher::read_row(int64_t gid, float* dst, std::string* err) const {
    if (gid < 0 || gid >= total_rows_) {
        if (err) *err = "PLE row id out of range: " + std::to_string(gid);
        return false;
    }
    auto it = std::upper_bound(shard_offsets_.begin(), shard_offsets_.end(), gid);
    const size_t s = static_cast<size_t>(it - shard_offsets_.begin()) - 1;
    const int64_t local = gid - shard_offsets_[s];
    const Shard& sh = shards_[s];
    const uint64_t r = static_cast<uint64_t>(local);

    uint8_t wbuf[64], sbuf[8], bbuf[8];
    if (!pread_exact(sh.fd, wbuf, sizeof(wbuf), sh.w_off + r * 64ULL, err) ||
        !pread_exact(sh.fd, sbuf, sizeof(sbuf), sh.s_off + r * 8ULL, err) ||
        !pread_exact(sh.fd, bbuf, sizeof(bbuf), sh.b_off + r * 8ULL, err))
        return false;
    uint32_t words[16];
    std::memcpy(words, wbuf, sizeof(words));  // little-endian host (arm64)
    for (uint32_t g = 0; g < 4; ++g) {
        const float sc = bf16_at(sbuf + 2 * g);
        const float bi = bf16_at(bbuf + 2 * g);
        for (uint32_t j = 0; j < 32; ++j) {
            uint32_t nib = (words[4 * g + j / 8] >> ((j % 8) * 4)) & 0xFu;
            dst[g * 32 + j] = (static_cast<float>(nib) * sc + bi) * weight_scale_;
        }
    }
    return true;
}

bool PlePrefetcher::gather_sync(const int64_t hist[2], const int32_t* token_ids, uint32_t M, float* dst_fp32,
                                int64_t out_new_hist[2], std::string* err) const {
    std::vector<int64_t> ids;
    compute_ngram_ids(params_, hist, token_ids, M, &ids, out_new_hist);
    if (M < 8u) {
        for (size_t idx = 0; idx < ids.size(); ++idx)
            if (!read_row(ids[idx], dst_fp32 + idx * kHeadDim, err)) return false;
        return true;
    }
    return gather_rows_parallel(ids, kPleDim, dst_fp32, 16u, err);
}

bool PlePrefetcher::gather_batch_lanes_sync(const int32_t* lane_tokens, const int64_t* lane_hist0,
                                           const int64_t* lane_hist1, uint32_t B, uint32_t dst_stride,
                                           float* dst_fp32, int64_t (*out_new_hist)[2], std::string* err) const {
    if (B == 0) return true;
    std::vector<int64_t> ids(size_t{B} * kNgramHeads), lane_ids;
    // Hash each lane as a one-token sequence to preserve its own history and EOS boundaries.
    for (uint32_t b = 0; b < B; ++b) {
        const int64_t hist[2] = {lane_hist0[b], lane_hist1[b]};
        compute_ngram_ids(params_, hist, lane_tokens + b, 1, &lane_ids, out_new_hist[b]);
        std::copy(lane_ids.begin(), lane_ids.end(), ids.data() + size_t{b} * kNgramHeads);
    }
    return gather_rows_parallel(ids, dst_stride, dst_fp32, 2u, err);
}

bool PlePrefetcher::gather_rows_parallel(const std::vector<int64_t>& ids, uint32_t dst_stride, float* dst_fp32,
                                         size_t grain, std::string* err) const {
    const auto dst_for = [&](size_t idx) {
        return dst_fp32 + (idx / kNgramHeads) * dst_stride + (idx % kNgramHeads) * kHeadDim;
    };
    // Global IDs include table offsets: sort by ID and read each physical row once.
    const size_t n = ids.size();
    std::vector<uint32_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = static_cast<uint32_t>(i);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return ids[a] < ids[b]; });
    std::vector<std::pair<uint32_t, uint32_t>> runs;
    runs.reserve(n);
    for (size_t s = 0; s < n;) {
        size_t e = s + 1;
        const int64_t gid = ids[order[s]];
        while (e < n && ids[order[e]] == gid) ++e;
        runs.emplace_back(static_cast<uint32_t>(s), static_cast<uint32_t>(e));
        s = e;
    }

    std::atomic<bool> any_fail{false};
    std::mutex err_mu;
    std::string first_err;
    const size_t n_runs = runs.size();
    bool worker_threw = false;
    std::string worker_exc_err;
    {
        std::lock_guard<std::mutex> dlk(io_pool_->dispatch_mu);
        std::unique_lock<std::mutex> lk(io_pool_->mu);
        io_pool_->threw.store(false, std::memory_order_relaxed);
        io_pool_->exc_err.clear();
        io_pool_->run_fn = [&](size_t u) {
            if (any_fail.load(std::memory_order_relaxed)) return;
            const uint32_t s = runs[u].first;
            const uint32_t e = runs[u].second;
            const uint32_t idx0 = order[s];
            std::string local_err;
            float* src = dst_for(idx0);
            if (!read_row(ids[idx0], src, &local_err)) {
                std::lock_guard<std::mutex> elk(err_mu);
                if (!any_fail.exchange(true)) first_err = local_err;
                return;
            }
            for (uint32_t k = s + 1; k < e; ++k)
                std::memcpy(dst_for(order[k]), src, kHeadDim * sizeof(float));
        };
        io_pool_->n_runs = n_runs;
        io_pool_->grain = grain;
        io_pool_->next_run.store(0, std::memory_order_relaxed);
        io_pool_->active_workers = io_pool_->threads.size();
        ++io_pool_->epoch;
        io_pool_->cv_start.notify_all();
        io_pool_->cv_done.wait(lk, [&] { return io_pool_->active_workers == 0u; });
        io_pool_->run_fn = nullptr;
        worker_threw = io_pool_->threw.load(std::memory_order_relaxed);
        if (worker_threw) worker_exc_err = io_pool_->exc_err;
    }
    if (worker_threw) {
        if (err) *err = worker_exc_err;
        return false;
    }
    if (any_fail.load()) {
        if (err) *err = first_err;
        return false;
    }
    return true;
}

bool PlePrefetcher::start_prefetch(const int64_t hist[2], const int32_t* token_ids, uint32_t M, float* dst_fp32) {
    std::lock_guard<std::mutex> lk(mu_);
    if (pending_ || !worker_.joinable()) {
        last_error_ = "prefetch already pending or not initialized";
        return false;
    }
    job_.hist[0] = hist[0];
    job_.hist[1] = hist[1];
    job_.tokens.assign(token_ids, token_ids + M);
    job_.M = M;
    job_.dst = dst_fp32;
    has_job_ = true;
    pending_ = true;
    done_ = false;
    cv_job_.notify_one();
    return true;
}

bool PlePrefetcher::wait_prefetch(int64_t out_new_hist[2], double* elapsed_ms) {
    std::unique_lock<std::mutex> lk(mu_);
    if (!pending_) {
        last_error_ = "no prefetch pending";
        return false;
    }
    cv_done_.wait(lk, [this] { return done_; });
    pending_ = false;
    done_ = false;
    out_new_hist[0] = result_hist_[0];
    out_new_hist[1] = result_hist_[1];
    if (elapsed_ms) *elapsed_ms = result_ms_;
    return result_ok_;
}

void PlePrefetcher::worker_loop() {
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_job_.wait(lk, [this] { return stop_ || has_job_; });
            if (stop_ && !has_job_) return;
            job = std::move(job_);
            has_job_ = false;
        }
        auto t0 = std::chrono::steady_clock::now();
        int64_t nh[2] = {0, 0};
        std::string err;
        bool ok = gather_sync(job.hist, job.tokens.data(), job.M, job.dst, nh, &err);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> lk(mu_);
            result_ok_ = ok;
            result_hist_[0] = nh[0];
            result_hist_[1] = nh[1];
            result_ms_ = ms;
            if (!ok) last_error_ = err;
            done_ = true;
        }
        cv_done_.notify_all();
    }
}

}  // namespace qwen4
