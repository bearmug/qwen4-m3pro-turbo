// ple_prefetch.h - host-side PLE n-gram hash + 4-bit row gather/dequant from the 128 PLE shards,
// with a persistent background worker for async prefetch. The shards are NEVER wrapped for the GPU
// and NEVER read through mmap pointers: rows are fetched with pread() so page-ins don't inflate RSS.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "safetensors.h"

namespace qwen4 {

struct NgramParams {
    int64_t mult[3] = {0, 0, 0};
    int64_t offsets[16] = {};
    int64_t sizes[16] = {};
};

class PlePrefetcher {
public:
    static constexpr int64_t kEosId = 248044;
    static constexpr uint32_t kNgramSize = 3, kCtxLen = 2, kHeadsPerNgram = 8, kNgramHeads = 16;
    static constexpr uint32_t kHeadDim = 128, kPleDim = 2048;

    PlePrefetcher() = default;
    ~PlePrefetcher();
    PlePrefetcher(const PlePrefetcher&) = delete;
    PlePrefetcher& operator=(const PlePrefetcher&) = delete;

    // `model` must outlive this object. Starts the worker thread.
    bool init(const SafetensorsModel& model, std::string* err);

    const NgramParams& params() const { return params_; }
    float weight_scale() const { return weight_scale_; }

    // Pure hash (static: usable without a model). ids_out resized to 16*M.
    static void compute_ngram_ids(const NgramParams& np, const int64_t hist[2], const int32_t* token_ids,
                                  uint32_t M, std::vector<int64_t>* ids_out, int64_t new_hist[2]);

    // Synchronous: hash + gather + dequant into dst_fp32[M * 2048].
    bool gather_sync(const int64_t hist[2], const int32_t* token_ids, uint32_t M, float* dst_fp32,
                     int64_t out_new_hist[2], std::string* err = nullptr) const;

    // One token per independent lane. dst_stride is in floats (at least kPleDim).
    bool gather_batch_lanes_sync(const int32_t* lane_tokens, const int64_t* lane_hist0, const int64_t* lane_hist1,
                                 uint32_t B, uint32_t dst_stride, float* dst_fp32,
                                 int64_t (*out_new_hist)[2], std::string* err = nullptr) const;

    // Async: copies inputs, queues job on the persistent worker. dst_fp32 must stay valid until wait_prefetch.
    bool start_prefetch(const int64_t hist[2], const int32_t* token_ids, uint32_t M, float* dst_fp32);
    // Blocks until the queued job finishes. Returns true on success.
    bool wait_prefetch(int64_t out_new_hist[2], double* elapsed_ms = nullptr);

    std::string last_error() {
        std::lock_guard<std::mutex> lk(mu_);
        return last_error_;
    }

private:
    struct Shard {
        int fd = -1;
        uint64_t w_off = 0, s_off = 0, b_off = 0;
        int64_t rows = 0;
    };
    struct Job {
        int64_t hist[2] = {0, 0};
        std::vector<int32_t> tokens;
        uint32_t M = 0;
        float* dst = nullptr;
    };

    bool read_row(int64_t gid, float* dst, std::string* err) const;
    bool gather_rows_parallel(const std::vector<int64_t>& ids, uint32_t dst_stride, float* dst_fp32,
                              size_t grain, std::string* err) const;
    void worker_loop();

    NgramParams params_;
    float weight_scale_ = 1.0f;
    std::vector<Shard> shards_;
    std::vector<int> shard_fds_;  // unique read-only fds, closed in destructor
    std::vector<int64_t> shard_offsets_;  // first global row of each shard
    int64_t total_rows_ = 0;

    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_job_, cv_done_;
    bool stop_ = false;
    bool has_job_ = false;   // queued, not yet picked up
    bool pending_ = false;   // queued or running, not yet waited
    bool done_ = false;
    Job job_;
    bool result_ok_ = false;
    int64_t result_hist_[2] = {0, 0};
    double result_ms_ = 0.0;
    std::string last_error_;

    struct IoPool {
        std::vector<std::thread> threads;
        std::mutex dispatch_mu;
        std::mutex mu;
        std::condition_variable cv_start;
        std::condition_variable cv_done;
        uint64_t epoch = 0;
        size_t active_workers = 0;
        size_t n_runs = 0, grain = 16u;
        std::atomic<size_t> next_run{0};
        std::function<void(size_t)> run_fn;
        std::atomic<bool> threw{false};
        std::string exc_err;
        bool stop = false;
    };
    mutable std::unique_ptr<IoPool> io_pool_;
};

}  // namespace qwen4
