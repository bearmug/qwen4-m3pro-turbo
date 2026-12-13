#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <mach/vm_page_size.h>
#include <sstream>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>

#include "metal_ctx.h"

#ifndef QWEN4_SHADERS_DIR
#define QWEN4_SHADERS_DIR "./shaders"
#endif

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
#define Q4_HAS_MTL4 1
#endif

namespace qwen4 {

static std::string ns2s(NSString* s) { return s ? std::string([s UTF8String]) : std::string(); }

static bool read_text(const std::string& path, std::string* out) {
    NSError* e = nil;
    NSString* s = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]
                                            encoding:NSUTF8StringEncoding
                                               error:&e];
    if (!s) return false;
    *out = [s UTF8String];
    return true;
}

bool MetalCtx::load_shader_source(const std::string& filename, std::string* out, std::string* err) {
    if (resolved_shaders_dir_.empty()) {
        if (err) *err = "shaders_dir not resolved";
        return false;
    }
    std::string raw;
    std::string full_path = resolved_shaders_dir_ + "/" + filename;
    if (!read_text(full_path, &raw)) {
        if (err) *err = "failed to read shader file: " + full_path;
        return false;
    }
    std::istringstream iss(raw);
    std::ostringstream oss;
    std::string line;
    while (std::getline(iss, line)) {
        std::string trimmed = line;
        size_t first = trimmed.find_first_not_of(" \t");
        if (first != std::string::npos) trimmed = trimmed.substr(first);
        if (trimmed.rfind("#include \"", 0) == 0) {
            size_t q2 = trimmed.find('"', 10);
            if (q2 != std::string::npos) {
                std::string inc_name = trimmed.substr(10, q2 - 10);
                std::string inc_body;
                if (!load_shader_source(inc_name, &inc_body, err)) return false;
                oss << "// begin include " << inc_name << "\n" << inc_body << "\n// end include " << inc_name << "\n";
                continue;
            }
        }
        oss << line << "\n";
    }
    *out = oss.str();
    return true;
}

id<MTLLibrary> MetalCtx::library_from_file(const std::string& filename, std::string* err) {
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        auto it = lib_cache_.find(filename);
        if (it != lib_cache_.end()) return it->second;
    }
    std::string src;
    if (!load_shader_source(filename, &src, err)) return nil;
    NSError* e = nil;
    NSString* ns = [NSString stringWithUTF8String:src.c_str()];
    id<MTLLibrary> lib = [device_ newLibraryWithSource:ns options:nil error:&e];
    if (!lib) {
        if (err) *err = "compile failed for " + filename + ": " + ns2s(e.localizedDescription);
        return nil;
    }
    std::lock_guard<std::mutex> lk(cache_mu_);
    auto [it, inserted] = lib_cache_.emplace(filename, lib);
    return it->second;
}

id<MTLComputePipelineState> MetalCtx::pipeline(const std::string& shader_file,
                                               const std::string& fn_name,
                                               std::string* err) {
    const std::string key = shader_file + "::" + fn_name;
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        auto it = pso_cache_.find(key);
        if (it != pso_cache_.end()) return it->second;
    }
    id<MTLLibrary> lib = library_from_file(shader_file, err);
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name.c_str()]];
    if (!fn) {
        if (err) *err = "missing function '" + fn_name + "' in " + shader_file;
        return nil;
    }
    NSError* pe = nil;
    id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&pe];
    if (!pso) {
        if (err) *err = "pipeline creation failed for " + key + ": " + ns2s(pe.localizedDescription);
        return nil;
    }
    std::lock_guard<std::mutex> lk(cache_mu_);
    auto [it, inserted] = pso_cache_.emplace(key, pso);
    return it->second;
}

bool MetalCtx::precompile_libraries(const std::vector<std::string>& filenames, std::string* err) {
    if (filenames.empty()) return true;
    const size_t n_threads = std::min<size_t>(filenames.size(), 10u);
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (size_t wi = 0; wi < n_threads; ++wi) {
        workers.emplace_back([&] {
            @autoreleasepool {
                for (;;) {
                    if (failed.load(std::memory_order_relaxed)) break;
                    const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= filenames.size()) break;
                    std::string local_err;
                    if (!library_from_file(filenames[idx], &local_err)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!failed.exchange(true, std::memory_order_relaxed)) first_err = local_err;
                        break;
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (failed.load()) {
        if (err) *err = first_err;
        return false;
    }
    return true;
}

bool MetalCtx::precompile_pipelines(const std::vector<std::pair<std::string, std::string>>& specs, std::string* err) {
    if (specs.empty()) return true;
    const size_t n_threads = std::min<size_t>(specs.size(), 8u);
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (size_t wi = 0; wi < n_threads; ++wi) {
        workers.emplace_back([&] {
            @autoreleasepool {
                for (;;) {
                    if (failed.load(std::memory_order_relaxed)) break;
                    const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= specs.size()) break;
                    std::string local_err;
                    if (!pipeline(specs[idx].first, specs[idx].second, &local_err)) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!failed.exchange(true, std::memory_order_relaxed)) first_err = local_err;
                        break;
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    if (failed.load()) {
        if (err) *err = first_err;
        return false;
    }
    return true;
}

bool MetalCtx::compile_library(const std::string& src, bool verbose, std::string* err) {
    NSError* e = nil;
    NSString* ns = [NSString stringWithUTF8String:src.c_str()];
    lib_ = [device_ newLibraryWithSource:ns options:nil error:&e];
    if (!lib_) {
        *err = "newLibraryWithSource failed: " + ns2s(e.localizedDescription);
        return false;
    }
    if (verbose) std::printf("[metal] runtime newLibraryWithSource: OK (%lu functions)\n",
                             (unsigned long)lib_.functionNames.count);
    auto make = [&](const char* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib_ newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) { *err = std::string("missing function ") + name; return nil; }
        NSError* pe = nil;
        id<MTLComputePipelineState> p = [device_ newComputePipelineStateWithFunction:fn error:&pe];
        if (!p) *err = std::string("pipeline failed for ") + name + ": " + ns2s(pe.localizedDescription);
        return p;
    };
    pso_add_ = make("probe_add");
    if (!pso_add_) return false;
    pso_read_ = make("probe_read_u32");
    return pso_read_ != nil;
}

bool MetalCtx::init(const std::string& shaders_dir, bool verbose, std::string* err) {
    std::string e;
    if (!err) err = &e;
    device_ = MTLCreateSystemDefaultDevice();
    if (!device_) { *err = "MTLCreateSystemDefaultDevice returned nil"; return false; }
    page_size_ = static_cast<size_t>(vm_page_size);
    max_buffer_length_ = static_cast<size_t>([device_ maxBufferLength]);
    queue3_ = [device_ newCommandQueue];
    if (!queue3_) { *err = "newCommandQueue failed"; return false; }

    m4_family_ = [device_ supportsFamily:(MTLGPUFamily)5002];

    if (verbose) {
        std::printf("[metal] device: %s\n", ns2s(device_.name).c_str());
        std::printf("[metal] hasUnifiedMemory: %s\n", device_.hasUnifiedMemory ? "yes" : "no");
        std::printf("[metal] recommendedMaxWorkingSetSize: %llu bytes (%.2f GiB)\n",
                    (unsigned long long)device_.recommendedMaxWorkingSetSize,
                    (double)device_.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0));
        std::printf("[metal] maxBufferLength: %zu bytes (%.2f GiB)\n", max_buffer_length_,
                    (double)max_buffer_length_ / (1024.0 * 1024.0 * 1024.0));
        std::printf("[metal] vm_page_size: %zu\n", page_size_);
        std::printf("[metal] supportsFamily(MTLGPUFamilyMetal4=5002): %s\n", m4_family_ ? "yes" : "no");
    }

    std::string src;
    std::vector<std::string> candidates;
    if (!shaders_dir.empty()) candidates.push_back(shaders_dir);
    if (const char* env = std::getenv("QWEN4_SHADERS_DIR")) candidates.push_back(env);
    candidates.push_back(QWEN4_SHADERS_DIR);
    candidates.push_back("./shaders");
    bool found = false;
    for (const std::string& d : candidates) {
        if (read_text(d + "/probe_add.metal", &src)) {
            resolved_shaders_dir_ = d;
            if (verbose) std::printf("[metal] shader source: %s/probe_add.metal\n", d.c_str());
            found = true;
            break;
        }
    }
    if (!found) { *err = "probe_add.metal not found in any shader dir"; return false; }
    if (!compile_library(src, verbose, err)) return false;
    probe_metal4(src, verbose);
    if (verbose) std::printf("[metal4] status: %s\n", m4_status_.c_str());
    return true;
}

void MetalCtx::probe_metal4(const std::string& src, bool verbose) {
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (!m4_family_) { m4_status_ = "device does not report MTLGPUFamilyMetal4"; return; }
        @try {
            if (![device_ respondsToSelector:@selector(newMTL4CommandQueue)]) {
                m4_status_ = "device lacks newMTL4CommandQueue";
                return;
            }
            id<MTL4CommandQueue> q = [device_ newMTL4CommandQueue];
            id<MTL4CommandAllocator> a = [device_ newCommandAllocator];
            id<MTL4CommandBuffer> cb = [device_ newCommandBuffer];
            MTL4ArgumentTableDescriptor* td = [MTL4ArgumentTableDescriptor new];
            td.maxBufferBindCount = 16;
            NSError* te = nil;
            id<MTL4ArgumentTable> tbl = [device_ newArgumentTableWithDescriptor:td error:&te];
            id<MTLSharedEvent> ev = [device_ newSharedEvent];
            if (!q || !a || !cb || !tbl || !ev) {
                m4_status_ = "Metal 4 object creation failed (queue/allocator/cb/table/event)";
                return;
            }
            m4_queue_ = q; m4_alloc_ = a; m4_cb_ = cb; m4_table_ = tbl; m4_event_ = ev;
            m4_queue_ok_ = true;

            MTL4CompilerDescriptor* cd = [MTL4CompilerDescriptor new];
            NSError* ce = nil;
            id<MTL4Compiler> comp = [device_ newCompilerWithDescriptor:cd error:&ce];
            if (comp) {
                MTL4LibraryDescriptor* ld = [MTL4LibraryDescriptor new];
                ld.source = [NSString stringWithUTF8String:src.c_str()];
                NSError* le = nil;
                id<MTLLibrary> l4 = [comp newLibraryWithDescriptor:ld error:&le];
                m4_compiler_ok_ = (l4 != nil);
                if (verbose)
                    std::printf("[metal4] MTL4Compiler newLibraryWithDescriptor: %s%s\n",
                                l4 ? "OK" : "FAILED ", l4 ? "" : ns2s(le.localizedDescription).c_str());
            } else if (verbose) {
                std::printf("[metal4] newCompilerWithDescriptor failed: %s\n", ns2s(ce.localizedDescription).c_str());
            }
            m4_status_ = "native Metal 4 objects created (MTL4CommandQueue/Allocator/CommandBuffer/ArgumentTable/SharedEvent)";
        } @catch (NSException* ex) {
            m4_queue_ok_ = false;
            m4_status_ = std::string("Metal 4 probe raised exception: ") + ns2s(ex.reason);
        }
        return;
    }
    m4_status_ = "macOS < 26 at runtime";
#else
    (void)src; (void)verbose;
    m4_status_ = "built against an SDK without Metal 4 headers";
#endif
}

bool MetalCtx::ensure_global_residency_set(std::string* err) {
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (!m4_queue_ok_) {
            if (err) *err = "Metal 4 queue unavailable";
            return false;
        }
        if (global_rs_) return true;
        MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
        rd.initialCapacity = 4096;
        NSError* re = nil;
        id<MTLResidencySet> rs = [device_ newResidencySetWithDescriptor:rd error:&re];
        if (!rs) {
            if (err) *err = "newResidencySetWithDescriptor failed: " + ns2s(re.localizedDescription);
            return false;
        }
        [rs commit];
        [(id<MTL4CommandQueue>)m4_queue_ addResidencySet:rs];
        global_rs_ = rs;
        return true;
    }
#endif
    (void)err;
    return false;
}

bool MetalCtx::register_resident(id<MTLBuffer> buf) {
    if (!buf) return false;
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (!m4_queue_ok_) return true;
        std::lock_guard<std::mutex> lk(rs_mu_);
        std::string err;
        if (!ensure_global_residency_set(&err)) return false;
        id<MTLResidencySet> rs = (id<MTLResidencySet>)global_rs_;
        [rs addAllocation:buf];
        rs_dirty_ = true;
        return true;
    }
#endif
    return true;
}

bool MetalCtx::commit_residency() {
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (!m4_queue_ok_) return true;
        std::lock_guard<std::mutex> lk(rs_mu_);
        if (rs_dirty_ && global_rs_) {
            [(id<MTLResidencySet>)global_rs_ commit];
            rs_dirty_ = false;
        }
        return true;
    }
#endif
    return true;
}

GpuBuffer MetalCtx::alloc_buffer(size_t bytes) {
    GpuBuffer out;
    size_t alloc_sz = std::max<size_t>(bytes, 16);
    id<MTLBuffer> b = [device_ newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
    if (!b) return out;
    register_resident(b);
    out.buf = b;
    out.size = alloc_sz;
    return out;
}

// ---------------- zero-copy wrapping ----------------

MmapBuf MetalCtx::wrap_mmap_range_nocopy(const void* ptr, size_t nbytes) {
    MmapBuf r;
    if (!ptr || nbytes == 0) return r;
    const uintptr_t pg = page_size_;
    uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    uintptr_t start = p & ~(pg - 1);
    uintptr_t end = (p + nbytes + pg - 1) & ~(pg - 1);
    size_t len = end - start;
    if (len > max_buffer_length_) {
        std::fprintf(stderr, "[metal] wrap_mmap_range_nocopy: %zu bytes > maxBufferLength %zu\n", len, max_buffer_length_);
        return r;
    }
    id<MTLBuffer> b = [device_ newBufferWithBytesNoCopy:reinterpret_cast<void*>(start)
                                                 length:len
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
    if (!b) return r;
    r.buffer = b;
    r.byte_offset = p - start;
    r.buffer_length = len;
    r.ok = true;
    return r;
}

MmapBuf MetalCtx::wrap_shard_nocopy(const SafetensorsModel& m, int shard_idx) {
    auto it = shard_cache_.find(shard_idx);
    if (it != shard_cache_.end()) return it->second;
    MmapBuf r;
    if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= m.shard_count()) return r;
    const ShardInfo& s = m.shards()[static_cast<size_t>(shard_idx)];
    r = wrap_mmap_range_nocopy(s.base, s.size);
    r.whole_shard = r.ok;
    if (r.ok) {
        shard_cache_[shard_idx] = r;
        register_resident(r.buffer);
    }
    return r;
}

MmapBuf MetalCtx::wrap_tensor_nocopy(const SafetensorsModel& m, const TensorInfo& t) {
    const ShardInfo& s = m.shards()[static_cast<size_t>(t.shard_idx)];
    MmapBuf whole = wrap_shard_nocopy(m, t.shard_idx);
    if (whole.ok) {
        MmapBuf r = whole;
        r.byte_offset = static_cast<size_t>(t.ptr - s.base);
        return r;
    }
    return wrap_mmap_range_nocopy(t.ptr, static_cast<size_t>(t.nbytes));
}

bool MetalCtx::wrap_all_shards_nocopy(const SafetensorsModel& m, std::string* err) {
    for (size_t i = 0; i < m.shard_count(); ++i) {
        MmapBuf b = wrap_shard_nocopy(m, static_cast<int>(i));
        if (!b.ok || !b.whole_shard) {
            if (err) *err = "failed to wrap shard zero-copy: " + std::to_string(i);
            return false;
        }
    }
    return ensure_global_residency_set(err) && commit_residency();
}

bool MetalCtx::prepare_non_ple_spans(const SafetensorsModel& m, std::string* err) {
    shard_spans_.clear();
    shard_spans_.resize(m.shard_count());
    const uint64_t max_span =
        (max_buffer_length_ > 2 * page_size_) ? static_cast<uint64_t>(max_buffer_length_ - 2 * page_size_) : 0ULL;

    struct Range {
        uint64_t start;
        uint64_t end;
    };
    for (size_t s = 0; s < m.shard_count(); ++s) {
        std::vector<Range> non_ple;
        std::vector<Range> ple;
        for (const TensorInfo& t : m.tensors()) {
            if (static_cast<size_t>(t.shard_idx) != s || t.nbytes == 0) continue;
            const Range r{t.data_offset, t.data_offset + t.nbytes};
            if (t.name.find("ple_embedding.ngram_embedding.shards.") == std::string::npos) {
                non_ple.push_back(r);
            } else {
                ple.push_back(r);
            }
        }
        if (non_ple.empty()) continue;

        auto by_start = [](const Range& a, const Range& b) {
            if (a.start != b.start) return a.start < b.start;
            return a.end < b.end;
        };
        std::sort(non_ple.begin(), non_ple.end(), by_start);
        std::sort(ple.begin(), ple.end(), by_start);

        auto gap_has_ple = [&](uint64_t ga, uint64_t gb) -> bool {
            if (ga >= gb) return false;
            auto it = std::lower_bound(ple.begin(), ple.end(), Range{ga, 0},
                                       [](const Range& r, const Range& key) { return r.end <= key.start; });
            return (it != ple.end() && it->start < gb);
        };

        std::vector<ShardSpan> spans;
        ShardSpan cur;
        cur.start = non_ple[0].start;
        cur.end = non_ple[0].end;
        for (size_t i = 1; i < non_ple.size(); ++i) {
            const uint64_t next_start = non_ple[i].start;
            const uint64_t next_end = std::max(cur.end, non_ple[i].end);
            const bool fits = (max_span > 0 && next_end - cur.start <= max_span);
            if (fits && !gap_has_ple(cur.end, next_start)) {
                cur.end = next_end;
            } else {
                spans.push_back(cur);
                cur = ShardSpan{non_ple[i].start, non_ple[i].end, MmapBuf{}};
            }
        }
        spans.push_back(cur);

        const ShardInfo& si = m.shards()[s];
        for (ShardSpan& sp : spans) {
            sp.buf = wrap_mmap_range_nocopy(si.base + sp.start, static_cast<size_t>(sp.end - sp.start));
            if (!sp.buf.ok || !register_resident(sp.buf.buffer)) {
                if (err) *err = "prepare_non_ple_spans failed on shard " + std::to_string(s);
                return false;
            }
        }
        shard_spans_[s] = std::move(spans);
    }
    return true;
}

TensorGpuView MetalCtx::tensor_view(const SafetensorsModel& m, const TensorInfo& t) {
    (void)m;
    TensorGpuView v;
    if (!t.ptr || t.nbytes == 0) return v;
    if (t.shard_idx >= 0 && static_cast<size_t>(t.shard_idx) < shard_spans_.size()) {
        const auto& spans = shard_spans_[static_cast<size_t>(t.shard_idx)];
        if (!spans.empty()) {
            const uint64_t off = t.data_offset;
            const uint64_t end = off + t.nbytes;
            auto it = std::upper_bound(spans.begin(), spans.end(), off,
                                       [](uint64_t key, const ShardSpan& s) { return key < s.start; });
            if (it != spans.begin()) {
                --it;
                if (it->start <= off && end <= it->end) {
                    const size_t rel = static_cast<size_t>(off - it->start) + it->buf.byte_offset;
                    v.buf = it->buf.buffer;
                    v.byte_offset = rel;
                    v.aligned_offset = rel & ~size_t(3);
                    v.byte_rem = static_cast<uint32_t>(rel & size_t(3));
                    v.gpu_address = v.buf.gpuAddress + v.aligned_offset;
                    v.nbytes = static_cast<size_t>(t.nbytes);
                    v.ok = true;
                    return v;
                }
            }
        }
    }
    auto it = tensor_window_cache_.find(t.ptr);
    MmapBuf mb;
    if (it != tensor_window_cache_.end()) {
        mb = it->second;
    } else {
        mb = wrap_mmap_range_nocopy(t.ptr, static_cast<size_t>(t.nbytes));
        if (!mb.ok) return v;
        if (!register_resident(mb.buffer)) return v;
        tensor_window_cache_[t.ptr] = mb;
    }
    v.buf = mb.buffer;
    v.byte_offset = mb.byte_offset;
    v.aligned_offset = mb.byte_offset & ~size_t(3);
    v.byte_rem = static_cast<uint32_t>(mb.byte_offset & size_t(3));
    v.gpu_address = mb.buffer.gpuAddress + v.aligned_offset;
    v.nbytes = static_cast<size_t>(t.nbytes);
    v.ok = true;
    return v;
}

TensorGpuView MetalCtx::tensor_view_by_name(const SafetensorsModel& m,
                                            const std::string& name,
                                            std::string* err) {
    const TensorInfo* ti = m.find(name);
    if (!ti) {
        if (err) *err = "missing tensor: " + name;
        return TensorGpuView{};
    }
    TensorGpuView v = tensor_view(m, *ti);
    if (!v.ok && err) *err = "failed to wrap tensor: " + name;
    return v;
}

// ---------------- Metal4Batch ----------------

bool Metal4Batch::init(MetalCtx* ctx, size_t uniform_bytes, std::string* err) {
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (!ctx || !ctx->metal4_queue_ok()) {
            if (err) *err = "Metal 4 queue unavailable";
            return false;
        }
        ctx_ = ctx;
        id<MTLDevice> dev = ctx_->device();
        alloc_ = [dev newCommandAllocator];
        cb_ = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* td = [MTL4ArgumentTableDescriptor new];
        td.maxBufferBindCount = 16;
        NSError* te = nil;
        tbl_ = [dev newArgumentTableWithDescriptor:td error:&te];
        event_ = [dev newSharedEvent];
        uniform_buf_ = ctx_->alloc_buffer(uniform_bytes);
        if (!alloc_ || !cb_ || !tbl_ || !event_ || !uniform_buf_.ok()) {
            if (err) *err = "Metal4Batch init failed";
            return false;
        }
        return true;
    }
#endif
    (void)ctx; (void)uniform_bytes;
    if (err) *err = "Metal 4 unavailable";
    return false;
}

bool Metal4Batch::begin(std::string* err) {
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (timed_out_) {
            if (err) *err = "Metal4Batch queue timed out in prior batch; refusing allocator reset";
            return false;
        }
        if (active_) {
            if (err) *err = "Metal4Batch::begin called while active";
            return false;
        }
        if (committed_) {
            if (err) *err = "Metal4Batch::begin called while async commit is pending";
            return false;
        }
        [(id<MTL4CommandAllocator>)alloc_ reset];
        ctx_->commit_residency();
        id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)cb_;
        [cb beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)alloc_];
        if (ctx_->global_residency_set()) {
            [cb useResidencySet:(id<MTLResidencySet>)ctx_->global_residency_set()];
        }
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            if (err) *err = "computeCommandEncoder failed";
            return false;
        }
        enc_ = enc;
        uniform_used_ = 0;
        active_ = true;
        return true;
    }
#endif
    (void)err;
    return false;
}

uint64_t Metal4Batch::alloc_uniform(const void* data, size_t bytes) {
    size_t aligned = (bytes + 15) & ~size_t(15);
    if (!active_ || uniform_used_ + aligned > uniform_buf_.size) {
        return 0;
    }
    uint8_t* dst = static_cast<uint8_t*>(uniform_buf_.data()) + uniform_used_;
    std::memcpy(dst, data, bytes);
    uint64_t addr = uniform_buf_.gpu_address() + uniform_used_;
    uniform_used_ += aligned;
    return addr;
}

bool Metal4Batch::dispatch(id<MTLComputePipelineState> pso,
                           const uint64_t* buffer_addrs,
                           size_t num_buffers,
                           MTLSize grid_tgs,
                           MTLSize tg_size,
                           size_t tg_mem_bytes) {
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (!active_ || !pso || num_buffers > 16) return false;
        id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)enc_;
        id<MTL4ArgumentTable> tbl = (id<MTL4ArgumentTable>)tbl_;
        for (size_t i = 0; i < num_buffers; ++i) {
            [tbl setAddress:buffer_addrs[i] atIndex:i];
        }
        [enc setComputePipelineState:pso];
        [enc setArgumentTable:tbl];
        if (tg_mem_bytes > 0) {
            [enc setThreadgroupMemoryLength:tg_mem_bytes atIndex:0];
        }
        [enc dispatchThreadgroups:grid_tgs threadsPerThreadgroup:tg_size];
        return true;
    }
#endif
    (void)pso; (void)buffer_addrs; (void)num_buffers; (void)grid_tgs; (void)tg_size; (void)tg_mem_bytes;
    return false;
}

bool Metal4Batch::dispatch_indirect(id<MTLComputePipelineState> pso,
                                    const uint64_t* buffer_addrs,
                                    size_t num_buffers,
                                    uint64_t indirect_gpu_addr,
                                    MTLSize tg_size,
                                    size_t tg_mem_bytes) {
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (!active_ || !pso || num_buffers > 16 || indirect_gpu_addr == 0) return false;
        id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)enc_;
        id<MTL4ArgumentTable> tbl = (id<MTL4ArgumentTable>)tbl_;
        for (size_t i = 0; i < num_buffers; ++i) {
            [tbl setAddress:buffer_addrs[i] atIndex:i];
        }
        [enc setComputePipelineState:pso];
        [enc setArgumentTable:tbl];
        if (tg_mem_bytes > 0) {
            [enc setThreadgroupMemoryLength:tg_mem_bytes atIndex:0];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:indirect_gpu_addr threadsPerThreadgroup:tg_size];
        return true;
    }
#endif
    (void)pso; (void)buffer_addrs; (void)num_buffers; (void)indirect_gpu_addr; (void)tg_size; (void)tg_mem_bytes;
    return false;
}

bool Metal4Batch::dispatch_with_uniform(id<MTLComputePipelineState> pso,
                                        const uint64_t* buffer_addrs,
                                        size_t num_data_buffers,
                                        const void* uniform_data,
                                        size_t uniform_bytes,
                                        MTLSize grid_tgs,
                                        MTLSize tg_size,
                                        size_t tg_mem_bytes) {
    if (num_data_buffers >= 16) return false;
    uint64_t uaddr = alloc_uniform(uniform_data, uniform_bytes);
    if (uaddr == 0) return false;
    uint64_t all[16];
    for (size_t i = 0; i < num_data_buffers; ++i) all[i] = buffer_addrs[i];
    all[num_data_buffers] = uaddr;
    return dispatch(pso, all, num_data_buffers + 1, grid_tgs, tg_size, tg_mem_bytes);
}

void Metal4Batch::barrier() {
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (!active_) return;
        id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)enc_;
        [enc barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionDevice];
    }
#endif
}

bool Metal4Batch::commit_async(std::string* err) {
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (!active_) {
            if (err) *err = "Metal4Batch not active";
            return false;
        }
        if (committed_) {
            if (err) *err = "Metal4Batch already has an async commit pending";
            return false;
        }
        id<MTL4ComputeCommandEncoder> enc = (id<MTL4ComputeCommandEncoder>)enc_;
        id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)cb_;
        id<MTL4CommandQueue> q = (id<MTL4CommandQueue>)ctx_->m4_queue();
        [enc endEncoding];
        [cb endCommandBuffer];
        enc_ = nil;
        active_ = false;

        auto fb = std::make_shared<FeedbackBox>();
        commit_fb_ = fb;
        MTL4CommitOptions* opts = [MTL4CommitOptions new];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            if (feedback.error) {
                std::lock_guard<std::mutex> lk(fb->mu);
                fb->error = ns2s(feedback.error.localizedDescription);
            }
        }];
        commit_t0_ = std::chrono::steady_clock::now();
        const id<MTL4CommandBuffer> cbs[1] = {cb};
        [q commit:cbs count:1 options:opts];
        uint64_t v = ++fence_;
        [q signalEvent:event_ value:v];
        committed_ = true;
        return true;
    }
#endif
    if (err) *err = "Metal 4 unavailable";
    return false;
}

bool Metal4Batch::wait_committed(double* elapsed_ms, std::string* err) {
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (!committed_) {
            if (err) *err = "Metal4Batch::wait_committed called without pending commit";
            return false;
        }
        committed_ = false;
        BOOL ok = [event_ waitUntilSignaledValue:fence_ timeoutMS:30000];
        auto t1 = std::chrono::steady_clock::now();
        if (elapsed_ms) {
            *elapsed_ms = std::chrono::duration<double, std::milli>(t1 - commit_t0_).count();
        }
        std::string fb_err;
        if (commit_fb_) {
            std::lock_guard<std::mutex> lk(commit_fb_->mu);
            fb_err = commit_fb_->error;
        }
        commit_fb_.reset();
        if (!ok) {
            timed_out_ = true;
            if (!fb_err.empty()) {
                if (err) *err = "Metal4Batch shared event timed out; feedback error: " + fb_err;
            } else {
                if (err) *err = "Metal4Batch shared event timed out";
            }
            return false;
        }
        if (!fb_err.empty()) {
            if (err) *err = "Metal4 GPU feedback error: " + fb_err;
            return false;
        }
        return true;
    }
#endif
    (void)elapsed_ms;
    if (err) *err = "Metal 4 unavailable";
    return false;
}

bool Metal4Batch::end_and_wait(double* elapsed_ms, std::string* err) {
    if (!commit_async(err)) return false;
    return wait_committed(elapsed_ms, err);
}

// ---------------- B0 single-dispatch helpers ----------------

static size_t pick_tpt(id<MTLComputePipelineState> pso) {
    return std::min<size_t>(256, static_cast<size_t>(pso.maxTotalThreadsPerThreadgroup));
}

bool MetalCtx::dispatch_metal3(id<MTLComputePipelineState> pso, const std::vector<BufBinding>& b,
                               size_t threads, std::string* err) {
    id<MTLCommandBuffer> cb = [queue3_ commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    for (size_t i = 0; i < b.size(); ++i) [enc setBuffer:b[i].buf offset:b[i].offset atIndex:i];
    [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(pick_tpt(pso), 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        if (err) *err = "Metal 3 command buffer failed: " + ns2s(cb.error.localizedDescription);
        return false;
    }
    return true;
}

bool MetalCtx::dispatch_metal4(id<MTLComputePipelineState> pso, const std::vector<BufBinding>& b,
                               size_t threads, std::string* err) {
#ifdef Q4_HAS_MTL4
    if (@available(macOS 26.0, *)) {
        if (!m4_queue_ok_) { if (err) *err = "Metal 4 unavailable: " + m4_status_; return false; }
        @try {
            id<MTL4CommandQueue> q = m4_queue_;
            id<MTL4CommandAllocator> alloc = m4_alloc_;
            id<MTL4CommandBuffer> cb = m4_cb_;
            id<MTL4ArgumentTable> tbl = m4_table_;
            [alloc reset];

            MTLResidencySetDescriptor* rd = [MTLResidencySetDescriptor new];
            rd.initialCapacity = b.size() + 1;
            NSError* re = nil;
            id<MTLResidencySet> rs = [device_ newResidencySetWithDescriptor:rd error:&re];
            if (!rs) { if (err) *err = "newResidencySet failed: " + ns2s(re.localizedDescription); return false; }
            for (const BufBinding& x : b) [rs addAllocation:x.buf];
            [rs commit];
            [q addResidencySet:rs];

            [cb beginCommandBufferWithAllocator:alloc];
            [cb useResidencySet:rs];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) { if (err) *err = "MTL4 computeCommandEncoder nil"; return false; }
            [enc setComputePipelineState:pso];
            for (size_t i = 0; i < b.size(); ++i)
                [tbl setAddress:(b[i].buf.gpuAddress + b[i].offset) atIndex:i];
            [enc setArgumentTable:tbl];
            [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(pick_tpt(pso), 1, 1)];
            [enc endEncoding];
            [cb endCommandBuffer];

            const id<MTL4CommandBuffer> cbs[1] = {cb};
            [q commit:cbs count:1];
            uint64_t v = ++m4_event_value_;
            [q signalEvent:m4_event_ value:v];
            BOOL ok = [m4_event_ waitUntilSignaledValue:v timeoutMS:5000];
            [q removeResidencySet:rs];
            if (!ok) { if (err) *err = "Metal 4 shared event wait timed out"; return false; }
            return true;
        } @catch (NSException* ex) {
            if (err) *err = "Metal 4 dispatch exception: " + ns2s(ex.reason);
            return false;
        }
    }
#endif
    (void)pso; (void)b; (void)threads;
    if (err) *err = "Metal 4 not available in this build/runtime";
    return false;
}

id<MTLBuffer> MetalCtx::make_const_u32(uint32_t v) {
    return [device_ newBufferWithBytes:&v length:sizeof(v) options:MTLResourceStorageModeShared];
}

bool MetalCtx::run_probe_add(bool metal4, const float* a, const float* b, float* out, uint32_t n, std::string* err) {
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    id<MTLBuffer> ba = [device_ newBufferWithBytes:a length:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [device_ newBufferWithBytes:b length:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = [device_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bn = make_const_u32(n);
    std::memset(bo.contents, 0xFF, bytes);
    std::vector<BufBinding> bind = {{ba, 0}, {bb, 0}, {bo, 0}, {bn, 0}};
    bool ok = metal4 ? dispatch_metal4(pso_add_, bind, n, err) : dispatch_metal3(pso_add_, bind, n, err);
    if (!ok) return false;
    std::memcpy(out, bo.contents, bytes);
    return true;
}

bool MetalCtx::run_probe_read_u32(bool metal4, const MmapBuf& src, size_t src_byte_offset, uint32_t* dst,
                                  uint32_t count, std::string* err) {
    if (!src.ok || src_byte_offset % 4 != 0) { if (err) *err = "bad src buffer/offset"; return false; }
    id<MTLBuffer> bd = [device_ newBufferWithLength:size_t(count) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo = make_const_u32(static_cast<uint32_t>(src_byte_offset / 4));
    id<MTLBuffer> bc = make_const_u32(count);
    std::vector<BufBinding> bind = {{src.buffer, 0}, {bd, 0}, {bo, 0}, {bc, 0}};
    bool ok = metal4 ? dispatch_metal4(pso_read_, bind, count, err) : dispatch_metal3(pso_read_, bind, count, err);
    if (!ok) return false;
    std::memcpy(dst, bd.contents, size_t(count) * 4);
    return true;
}

}  // namespace qwen4
