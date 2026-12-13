#include "safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace qwen4 {

size_t dtype_bytes(const std::string& d) {
    if (d == "F64" || d == "I64" || d == "U64") return 8;
    if (d == "F32" || d == "I32" || d == "U32") return 4;
    if (d == "F16" || d == "BF16" || d == "I16" || d == "U16") return 2;
    if (d == "I8" || d == "U8" || d == "BOOL" || d == "F8_E4M3" || d == "F8_E5M2") return 1;
    return 0;
}

static bool read_file(const std::string& path, std::string* out, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { *err = "cannot open " + path; return false; }
    std::ostringstream ss;
    ss << f.rdbuf();
    *out = ss.str();
    return true;
}

static bool ends_with(const std::string& s, const char* suf) {
    size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

static std::string module_prefix(const std::string& name) {
    for (const char* suf : {".weight", ".scales", ".biases"})
        if (ends_with(name, suf)) return name.substr(0, name.size() - std::strlen(suf));
    return name;
}

void SafetensorsModel::close() {
    for (ShardInfo& s : shards_) {
        if (s.base) munmap(const_cast<uint8_t*>(s.base), s.size);
        s.base = nullptr;
    }
    shards_.clear();
    tensors_.clear();
    by_name_.clear();
    total_mapped_ = 0;
}

QuantInfo SafetensorsModel::quant_for_module(const std::string& prefix) const {
    if (!by_name_.count(prefix + ".scales")) return QuantInfo{};
    auto it = module_quant_.find(prefix);
    if (it != module_quant_.end()) return it->second;
    return default_quant_;
}

bool SafetensorsModel::open(const std::string& model_dir, std::string* err) {
    std::string e;
    if (!err) err = &e;
    close();
    dir_ = model_dir;
    if (!dir_.empty() && dir_.back() == '/') dir_.pop_back();
    try {
        std::string text;
        if (!read_file(dir_ + "/config.json", &text, err)) return false;
        config_ = jm::parse(text);
        if (!read_file(dir_ + "/model.safetensors.index.json", &text, err)) return false;
        index_ = jm::parse(text);

        // quantization defaults + per-module overrides
        if (const jm::Value* q = config_.find("quantization")) {
            if (const jm::Value* v = q->find("bits")) default_quant_.bits = static_cast<int>(v->as_int());
            if (const jm::Value* v = q->find("group_size")) default_quant_.group_size = static_cast<int>(v->as_int());
            if (const jm::Value* v = q->find("mode")) default_quant_.mode = v->as_str();
            for (size_t k = 0; k < q->keys.size(); ++k) {
                const jm::Value& v = q->vals[k];
                if (k < q->keys.size() && (q->keys[k] == "bits" || q->keys[k] == "group_size" || q->keys[k] == "mode"))
                    continue;
                QuantInfo qi;
                if (v.is_object()) {
                    qi = default_quant_;
                    if (const jm::Value* b = v.find("bits")) qi.bits = static_cast<int>(b->as_int());
                    if (const jm::Value* g = v.find("group_size")) qi.group_size = static_cast<int>(g->as_int());
                    if (const jm::Value* m = v.find("mode")) qi.mode = m->as_str();
                } // else (e.g. false) => explicitly unquantized, qi.bits == 0
                module_quant_[q->keys[k]] = std::move(qi);
            }
        }

        const jm::Value& wm = index_.get("weight_map");
        // shard file names in first-appearance-sorted order (model-0000N-of-0000M sorts naturally)
        std::vector<std::string> files;
        for (const jm::Value& v : wm.vals) files.push_back(v.as_str());
        std::sort(files.begin(), files.end());
        files.erase(std::unique(files.begin(), files.end()), files.end());

        for (const std::string& fn : files) {
            std::string path = dir_ + "/" + fn;
            int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) { *err = "open failed: " + path; return false; }
            struct stat st;
            if (fstat(fd, &st) != 0 || st.st_size < 8) { ::close(fd); *err = "stat failed: " + path; return false; }
            void* m = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
            ::close(fd);
            if (m == MAP_FAILED) { *err = "mmap failed: " + path; return false; }
            madvise(m, static_cast<size_t>(st.st_size), MADV_RANDOM);
            ShardInfo si;
            si.path = path;
            si.base = static_cast<const uint8_t*>(m);
            si.size = static_cast<size_t>(st.st_size);
            std::memcpy(&si.header_len, si.base, 8);  // little-endian on arm64
            if (8 + si.header_len > si.size) { *err = "bad header_len in " + path; shards_.push_back(si); return false; }
            shards_.push_back(si);
            total_mapped_ += si.size;
        }

        for (size_t s = 0; s < shards_.size(); ++s) {
            const ShardInfo& si = shards_[s];
            jm::Value hdr = jm::parse(reinterpret_cast<const char*>(si.base + 8), static_cast<size_t>(si.header_len));
            const uint64_t data_base = 8 + si.header_len;
            for (size_t k = 0; k < hdr.keys.size(); ++k) {
                const std::string& name = hdr.keys[k];
                if (name == "__metadata__") continue;
                const jm::Value& t = hdr.vals[k];
                TensorInfo ti;
                ti.name = name;
                ti.dtype = t.get("dtype").as_str();
                for (const jm::Value& d : t.get("shape").arr) ti.shape.push_back(d.as_int());
                const jm::Value& off = t.get("data_offsets");
                uint64_t b = static_cast<uint64_t>(off.at(0).as_int());
                uint64_t en = static_cast<uint64_t>(off.at(1).as_int());
                ti.shard_idx = static_cast<int>(s);
                ti.data_offset = data_base + b;
                ti.nbytes = en - b;
                ti.ptr = si.base + ti.data_offset;
                by_name_[name] = tensors_.size();
                tensors_.push_back(std::move(ti));
            }
        }

        // cross-check with weight_map and resolve quant
        for (size_t k = 0; k < wm.keys.size(); ++k) {
            auto it = by_name_.find(wm.keys[k]);
            if (it == by_name_.end()) { *err = "index tensor missing from shards: " + wm.keys[k]; return false; }
            if (shards_[static_cast<size_t>(tensors_[it->second].shard_idx)].path != dir_ + "/" + wm.vals[k].as_str()) {
                *err = "index/shard mismatch for " + wm.keys[k];
                return false;
            }
        }
        for (TensorInfo& t : tensors_) t.quant = quant_for_module(module_prefix(t.name));
    } catch (const std::exception& ex) {
        *err = std::string("safetensors open: ") + ex.what();
        return false;
    }
    return true;
}

bool SafetensorsModel::open_single_file(const std::string& path, std::string* err) {
    std::string e;
    if (!err) err = &e;
    close();
    dir_.clear();
    try {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { *err = "open failed: " + path; return false; }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size < 8) { ::close(fd); *err = "stat failed/too small: " + path; return false; }
        void* m = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) { *err = "mmap failed: " + path; return false; }
        ShardInfo si;
        si.path = path;
        si.base = static_cast<const uint8_t*>(m);
        si.size = static_cast<size_t>(st.st_size);
        std::memcpy(&si.header_len, si.base, 8);
        shards_.push_back(si);
        total_mapped_ = si.size;
        if (8 + si.header_len > si.size) { *err = "bad header_len in " + path; return false; }
        jm::Value hdr = jm::parse(reinterpret_cast<const char*>(si.base + 8), static_cast<size_t>(si.header_len));
        const uint64_t data_base = 8 + si.header_len;
        for (size_t k = 0; k < hdr.keys.size(); ++k) {
            const std::string& name = hdr.keys[k];
            if (name == "__metadata__") continue;
            const jm::Value& t = hdr.vals[k];
            TensorInfo ti;
            ti.name = name;
            ti.dtype = t.get("dtype").as_str();
            for (const jm::Value& d : t.get("shape").arr) ti.shape.push_back(d.as_int());
            const jm::Value& off = t.get("data_offsets");
            const uint64_t b = static_cast<uint64_t>(off.at(0).as_int());
            const uint64_t en = static_cast<uint64_t>(off.at(1).as_int());
            if (en < b || data_base + en > si.size) { *err = "tensor out of range: " + name; return false; }
            ti.shard_idx = 0;
            ti.data_offset = data_base + b;
            ti.nbytes = en - b;
            ti.ptr = si.base + ti.data_offset;
            by_name_[name] = tensors_.size();
            tensors_.push_back(std::move(ti));
        }
    } catch (const std::exception& ex) {
        *err = std::string("safetensors open_single_file: ") + ex.what();
        return false;
    }
    return true;
}

}  // namespace qwen4
