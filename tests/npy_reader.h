// npy_reader.h - minimal header-only .npy (v1.0/v2.0) and stored .npz reader + ParityStats.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct NpyArray {
    std::string descr;  // "<f4", "<i4", "<i8", "<u2", etc.
    bool fortran_order = false;
    std::vector<int64_t> shape;
    std::vector<uint8_t> raw;

    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        return n;
    }

    const float* as_f32() const { return reinterpret_cast<const float*>(raw.data()); }
    const int32_t* as_i32() const { return reinterpret_cast<const int32_t*>(raw.data()); }
    const int64_t* as_i64() const { return reinterpret_cast<const int64_t*>(raw.data()); }

    std::vector<float> to_f32_vec() const {
        size_t n = numel();
        std::vector<float> out(n);
        if (descr == "<f4" || descr == "f4") {
            std::memcpy(out.data(), raw.data(), n * sizeof(float));
        } else if (descr == "<i4" || descr == "i4") {
            const auto* p = as_i32();
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
        } else {
            out.assign(n, NAN);
        }
        return out;
    }
};

struct ParityStats {
    double max_abs_err = 0.0;
    double cos_sim = 0.0;
    size_t max_idx = 0;

    bool pass(double err_lim = 1e-2, double cos_lim = 0.9999) const {
        return std::isfinite(max_abs_err) && std::isfinite(cos_sim) &&
               max_abs_err < err_lim && cos_sim > cos_lim;
    }
};

inline ParityStats compute_parity(const float* got, const float* ref, size_t n) {
    ParityStats s;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = got[i];
        double r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            s.max_abs_err = INFINITY;
            s.cos_sim = 0.0;
            s.max_idx = i;
            return s;
        }
        double e = std::abs(g - r);
        if (e > s.max_abs_err) {
            s.max_abs_err = e;
            s.max_idx = i;
        }
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    if (ng == 0.0 && nr == 0.0) {
        s.cos_sim = 1.0;
    } else if (ng == 0.0 || nr == 0.0) {
        s.cos_sim = 0.0;
    } else {
        s.cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr));
    }
    return s;
}

inline bool parse_npy_memory(const uint8_t* data, size_t size, NpyArray* out, std::string* err) {
    if (size < 10 || std::memcmp(data, "\x93NUMPY", 6) != 0) {
        if (err) *err = "bad NPY magic";
        return false;
    }
    uint8_t major = data[6];
    uint8_t minor = data[7];
    (void)minor;
    size_t hdr_len = 0;
    size_t off = 0;
    if (major == 1) {
        hdr_len = static_cast<size_t>(data[8]) | (static_cast<size_t>(data[9]) << 8);
        off = 10;
    } else if (major == 2 || major == 3) {
        if (size < 12) {
            if (err) *err = "truncated NPY v2 header";
            return false;
        }
        uint32_t l32 = 0;
        std::memcpy(&l32, data + 8, 4);
        hdr_len = l32;
        off = 12;
    } else {
        if (err) *err = "unsupported NPY version";
        return false;
    }
    if (off + hdr_len > size) {
        if (err) *err = "truncated NPY header body";
        return false;
    }
    std::string hdr(reinterpret_cast<const char*>(data + off), hdr_len);
    size_t data_off = off + hdr_len;

    // Extract 'descr': '...'
    auto dpos = hdr.find("'descr'");
    if (dpos == std::string::npos) {
        if (err) *err = "missing descr in NPY header";
        return false;
    }
    auto q1 = hdr.find('\'', dpos + 7);
    auto q2 = (q1 == std::string::npos) ? std::string::npos : hdr.find('\'', q1 + 1);
    if (q2 == std::string::npos) {
        if (err) *err = "malformed descr";
        return false;
    }
    out->descr = hdr.substr(q1 + 1, q2 - q1 - 1);

    out->fortran_order = (hdr.find("'fortran_order': True") != std::string::npos);

    // Extract 'shape': (...)
    auto spos = hdr.find("'shape'");
    if (spos == std::string::npos) {
        if (err) *err = "missing shape in NPY header";
        return false;
    }
    auto p1 = hdr.find('(', spos);
    auto p2 = (p1 == std::string::npos) ? std::string::npos : hdr.find(')', p1 + 1);
    if (p2 == std::string::npos) {
        if (err) *err = "malformed shape";
        return false;
    }
    out->shape.clear();
    std::string inner = hdr.substr(p1 + 1, p2 - p1 - 1);
    size_t idx = 0;
    while (idx < inner.size()) {
        while (idx < inner.size() && (inner[idx] == ' ' || inner[idx] == ',')) ++idx;
        if (idx >= inner.size()) break;
        size_t end = idx;
        while (end < inner.size() && inner[end] >= '0' && inner[end] <= '9') ++end;
        if (end > idx) {
            out->shape.push_back(std::stoll(inner.substr(idx, end - idx)));
        }
        idx = end + 1;
    }

    size_t body_bytes = size - data_off;
    out->raw.assign(data + data_off, data + data_off + body_bytes);
    return true;
}

inline bool load_npy_file(const std::string& path, NpyArray* out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "cannot open NPY file: " + path;
        return false;
    }
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz))) {
        if (err) *err = "read failed: " + path;
        return false;
    }
    return parse_npy_memory(buf.data(), buf.size(), out, err);
}

inline uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t rd_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t rd_u64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

inline bool load_npz_file(const std::string& path,
                          std::unordered_map<std::string, NpyArray>* out_map,
                          std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "cannot open NPZ file: " + path;
        return false;
    }
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz))) {
        if (err) *err = "read failed: " + path;
        return false;
    }
    size_t pos = 0;
    while (pos + 30 <= sz) {
        uint32_t sig = rd_u32(buf.data() + pos);
        if (sig != 0x04034b50u) break;  // Stop at central directory (0x02014b50)
        uint16_t flags = rd_u16(buf.data() + pos + 6);
        uint16_t method = rd_u16(buf.data() + pos + 8);
        uint64_t comp_sz = rd_u32(buf.data() + pos + 18);
        uint64_t uncomp_sz = rd_u32(buf.data() + pos + 22);
        uint16_t name_len = rd_u16(buf.data() + pos + 26);
        uint16_t extra_len = rd_u16(buf.data() + pos + 28);
        if ((flags & 0x8u) != 0) {
            if (err) *err = "NPZ data-descriptor ZIP entries not supported without EOCD scan";
            return false;
        }
        if (method != 0) {
            if (err) *err = "compressed NPZ entry unsupported (expected np.savez stored)";
            return false;
        }
        size_t name_off = pos + 30;
        size_t extra_off = name_off + name_len;
        size_t data_off = extra_off + extra_len;
        if (extra_off + extra_len > sz) {
            if (err) *err = "truncated NPZ extra field";
            return false;
        }
        if (comp_sz == 0xFFFFFFFFu || uncomp_sz == 0xFFFFFFFFu) {
            size_t ep = extra_off;
            while (ep + 4 <= extra_off + extra_len) {
                uint16_t tag = rd_u16(buf.data() + ep);
                uint16_t dsz = rd_u16(buf.data() + ep + 2);
                if (tag == 0x0001u && ep + 4 + dsz <= extra_off + extra_len) {
                    size_t fp = ep + 4;
                    if (uncomp_sz == 0xFFFFFFFFu && fp + 8 <= ep + 4 + dsz) {
                        uncomp_sz = rd_u64(buf.data() + fp);
                        fp += 8;
                    }
                    if (comp_sz == 0xFFFFFFFFu && fp + 8 <= ep + 4 + dsz) {
                        comp_sz = rd_u64(buf.data() + fp);
                        fp += 8;
                    }
                    break;
                }
                ep += 4 + dsz;
            }
        }
        if (uncomp_sz != comp_sz || data_off + comp_sz > sz || data_off + uncomp_sz > sz) {
            if (err) *err = "truncated or inconsistent stored NPZ entry";
            return false;
        }
        std::string name(reinterpret_cast<const char*>(buf.data() + name_off), name_len);
        if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") {
            name.resize(name.size() - 4);
        }
        NpyArray arr;
        std::string perr;
        if (!parse_npy_memory(buf.data() + data_off, uncomp_sz, &arr, &perr)) {
            if (err) *err = "NPZ entry '" + name + "': " + perr;
            return false;
        }
        (*out_map)[name] = std::move(arr);
        pos = data_off + comp_sz;
    }
    if (out_map->empty()) {
        if (err) *err = "no entries parsed from NPZ: " + path;
        return false;
    }
    return true;
}

}  // namespace qwen4
