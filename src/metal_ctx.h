// metal_ctx.h - Metal device context (Objective-C++ only): runtime shader compile, zero-copy mmap
// wrapping, buffer allocation, and compute dispatch on Metal 3 and native Metal 4.
#pragma once
#import <Metal/Metal.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "safetensors.h"

namespace qwen4 {

struct MmapBuf {
    id<MTLBuffer> buffer = nil;
    size_t byte_offset = 0;  // offset of the requested pointer inside `buffer`
    size_t buffer_length = 0;
    bool whole_shard = false;
    bool ok = false;
};

struct GpuBuffer {
    id<MTLBuffer> buf = nil;
    size_t size = 0;
    void* data() const { return buf ? buf.contents : nullptr; }
    uint64_t gpu_address() const { return buf ? buf.gpuAddress : 0; }
    bool ok() const { return buf != nil; }
};

struct TensorGpuView {
    id<MTLBuffer> buf = nil;
    uint64_t gpu_address = 0;  // 4-byte aligned GPU address: shard.gpuAddress + aligned_offset
    size_t byte_offset = 0;    // exact offset from start of `buf`
    size_t aligned_offset = 0; // byte_offset & ~3ULL
    uint32_t byte_rem = 0;     // byte_offset & 3ULL (0..3)
    size_t nbytes = 0;
    bool ok = false;
};

struct BufBinding {
    id<MTLBuffer> buf = nil;
    size_t offset = 0;
};

class MetalCtx;

class Metal4Batch {
public:
    bool init(MetalCtx* ctx, size_t uniform_bytes = 256 * 1024, std::string* err = nullptr);
    bool begin(std::string* err = nullptr);

    // Allocate aligned uniform chunk valid for the duration of the current batch.
    uint64_t alloc_uniform(const void* data, size_t bytes);

    bool dispatch(id<MTLComputePipelineState> pso,
                  const uint64_t* buffer_addrs,
                  size_t num_buffers,
                  MTLSize grid_tgs,
                  MTLSize tg_size,
                  size_t tg_mem_bytes = 0);

    bool dispatch_indirect(id<MTLComputePipelineState> pso,
                           const uint64_t* buffer_addrs,
                           size_t num_buffers,
                           uint64_t indirect_gpu_addr,
                           MTLSize tg_size,
                           size_t tg_mem_bytes = 0);

    bool dispatch_with_uniform(id<MTLComputePipelineState> pso,
                               const uint64_t* buffer_addrs,
                               size_t num_data_buffers,
                               const void* uniform_data,
                               size_t uniform_bytes,
                               MTLSize grid_tgs,
                               MTLSize tg_size,
                               size_t tg_mem_bytes = 0);

    void barrier();
    bool is_active() const { return active_; }
    bool commit_async(std::string* err = nullptr);
    bool wait_committed(double* elapsed_ms = nullptr, std::string* err = nullptr);
    bool end_and_wait(double* elapsed_ms = nullptr, std::string* err = nullptr);

private:
    struct FeedbackBox {
        std::mutex mu;
        std::string error;
    };
    MetalCtx* ctx_ = nil;
    id alloc_ = nil;
    id cb_ = nil;
    id tbl_ = nil;
    id enc_ = nil;
    id<MTLSharedEvent> event_ = nil;
    uint64_t fence_ = 0;
    GpuBuffer uniform_buf_;
    size_t uniform_used_ = 0;
    bool active_ = false;
    bool committed_ = false;
    bool timed_out_ = false;
    std::chrono::steady_clock::time_point commit_t0_{};
    std::shared_ptr<FeedbackBox> commit_fb_;
};

class MetalCtx {
public:
    bool init(const std::string& shaders_dir, bool verbose, std::string* err);

    id<MTLDevice> device() const { return device_; }
    id<MTLCommandQueue> queue3() const { return queue3_; }
    id m4_queue() const { return m4_queue_; }
    id global_residency_set() const { return global_rs_; }
    const std::string& shaders_dir() const { return resolved_shaders_dir_; }
    size_t page_size() const { return page_size_; }
    size_t max_buffer_length() const { return max_buffer_length_; }
    bool metal4_family_supported() const { return m4_family_; }
    bool metal4_queue_ok() const { return m4_queue_ok_; }
    bool metal4_compiler_ok() const { return m4_compiler_ok_; }
    const std::string& metal4_status() const { return m4_status_; }

    id<MTLComputePipelineState> pso_probe_add() const { return pso_add_; }
    id<MTLComputePipelineState> pso_probe_read_u32() const { return pso_read_; }

    // ---- zero-copy wrapping (newBufferWithBytesNoCopy) ----
    MmapBuf wrap_mmap_range_nocopy(const void* ptr, size_t nbytes);
    MmapBuf wrap_shard_nocopy(const SafetensorsModel& m, int shard_idx);
    MmapBuf wrap_tensor_nocopy(const SafetensorsModel& m, const TensorInfo& t);
    bool wrap_all_shards_nocopy(const SafetensorsModel& m, std::string* err = nullptr);
    bool prepare_non_ple_spans(const SafetensorsModel& m, std::string* err = nullptr);
    TensorGpuView tensor_view(const SafetensorsModel& m, const TensorInfo& t);
    TensorGpuView tensor_view_by_name(const SafetensorsModel& m, const std::string& name, std::string* err = nullptr);

    // ---- shared buffers + residency ----
    GpuBuffer alloc_buffer(size_t bytes);
    bool register_resident(id<MTLBuffer> buf);
    bool commit_residency();

    // ---- runtime shader compilation (#include "..." resolved from shaders_dir) ----
    bool load_shader_source(const std::string& filename, std::string* out, std::string* err);
    id<MTLLibrary> library_from_file(const std::string& filename, std::string* err);
    id<MTLComputePipelineState> pipeline(const std::string& shader_file,
                                         const std::string& fn_name,
                                         std::string* err);
    bool precompile_libraries(const std::vector<std::string>& filenames, std::string* err);
    bool precompile_pipelines(const std::vector<std::pair<std::string, std::string>>& specs, std::string* err);

    // ---- B0 single-dispatch helpers ----
    bool dispatch_metal3(id<MTLComputePipelineState> pso, const std::vector<BufBinding>& b,
                         size_t threads, std::string* err);
    bool dispatch_metal4(id<MTLComputePipelineState> pso, const std::vector<BufBinding>& b,
                         size_t threads, std::string* err);

    id<MTLBuffer> make_const_u32(uint32_t v);
    bool run_probe_add(bool metal4, const float* a, const float* b, float* out, uint32_t n, std::string* err);
    bool run_probe_read_u32(bool metal4, const MmapBuf& src, size_t src_byte_offset, uint32_t* dst,
                            uint32_t count, std::string* err);

private:
    bool compile_library(const std::string& src, bool verbose, std::string* err);
    void probe_metal4(const std::string& src, bool verbose);
    bool ensure_global_residency_set(std::string* err);

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue3_ = nil;
    id<MTLLibrary> lib_ = nil;
    id<MTLComputePipelineState> pso_add_ = nil;
    id<MTLComputePipelineState> pso_read_ = nil;

    id m4_queue_ = nil;
    id m4_alloc_ = nil;
    id m4_cb_ = nil;
    id m4_table_ = nil;
    id<MTLSharedEvent> m4_event_ = nil;
    uint64_t m4_event_value_ = 0;
    id global_rs_ = nil;

    std::string resolved_shaders_dir_;
    size_t page_size_ = 16384;
    size_t max_buffer_length_ = 0;
    bool m4_family_ = false, m4_queue_ok_ = false, m4_compiler_ok_ = false;
    std::string m4_status_ = "not probed";
    struct ShardSpan {
        uint64_t start = 0;  // data_offset relative to shard base
        uint64_t end = 0;    // exclusive
        MmapBuf buf;
    };
    std::map<int, MmapBuf> shard_cache_;
    std::vector<std::vector<ShardSpan>> shard_spans_;
    std::unordered_map<const void*, MmapBuf> tensor_window_cache_;
    std::mutex cache_mu_;
    std::mutex rs_mu_;
    bool rs_dirty_ = false;
    std::unordered_map<std::string, id<MTLLibrary>> lib_cache_;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso_cache_;
};

}  // namespace qwen4
