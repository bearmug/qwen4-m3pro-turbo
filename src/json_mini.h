// json_mini.h - dependency-free JSON parser (objects, arrays, strings w/ escapes, int64/double, bool, null).
#pragma once
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace jm {

struct Value {
    enum Type { Null, Bool, Int, Double, String, Array, Object };
    Type type = Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Value> arr;           // Array elements
    std::vector<std::string> keys;    // Object keys (parallel to vals)
    std::vector<Value> vals;          // Object values

    bool is_null() const { return type == Null; }
    bool is_bool() const { return type == Bool; }
    bool is_int() const { return type == Int; }
    bool is_number() const { return type == Int || type == Double; }
    bool is_string() const { return type == String; }
    bool is_array() const { return type == Array; }
    bool is_object() const { return type == Object; }

    int64_t as_int() const {
        if (type == Int) return i;
        if (type == Double) return static_cast<int64_t>(d);
        throw std::runtime_error("json: not a number");
    }
    double as_double() const {
        if (type == Double) return d;
        if (type == Int) return static_cast<double>(i);
        throw std::runtime_error("json: not a number");
    }
    bool as_bool() const {
        if (type != Bool) throw std::runtime_error("json: not a bool");
        return b;
    }
    const std::string& as_str() const {
        if (type != String) throw std::runtime_error("json: not a string");
        return s;
    }
    size_t size() const { return type == Array ? arr.size() : (type == Object ? vals.size() : 0); }
    const Value& at(size_t idx) const {
        if (type != Array || idx >= arr.size()) throw std::runtime_error("json: bad array index");
        return arr[idx];
    }
    // Linear lookup; returns nullptr when missing / not an object.
    const Value* find(std::string_view key) const {
        if (type != Object) return nullptr;
        for (size_t k = 0; k < keys.size(); ++k)
            if (keys[k] == key) return &vals[k];
        return nullptr;
    }
    const Value& get(std::string_view key) const {
        const Value* v = find(key);
        if (!v) throw std::runtime_error("json: missing key '" + std::string(key) + "'");
        return *v;
    }
};

class Parser {
public:
    Parser(const char* data, size_t len) : p_(data), end_(data + len), begin_(data) {}

    Value parse() {
        skip_ws();
        Value v = parse_value(0);
        skip_ws();
        if (p_ != end_) fail("trailing characters");
        return v;
    }

private:
    const char* p_;
    const char* end_;
    const char* begin_;

    [[noreturn]] void fail(const char* msg) const {
        throw std::runtime_error(std::string("json parse error at offset ") +
                                 std::to_string(p_ - begin_) + ": " + msg);
    }
    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\t' || *p_ == '\r')) ++p_;
    }
    bool consume_lit(const char* lit) {
        const char* q = p_;
        while (*lit) {
            if (q >= end_ || *q != *lit) return false;
            ++q; ++lit;
        }
        p_ = q;
        return true;
    }

    Value parse_value(int depth) {
        if (depth > 256) fail("nesting too deep");
        if (p_ >= end_) fail("unexpected end");
        Value v;
        switch (*p_) {
            case '{': parse_object(v, depth); break;
            case '[': parse_array(v, depth); break;
            case '"': v.type = Value::String; v.s = parse_string(); break;
            case 't': if (!consume_lit("true")) fail("bad literal"); v.type = Value::Bool; v.b = true; break;
            case 'f': if (!consume_lit("false")) fail("bad literal"); v.type = Value::Bool; v.b = false; break;
            case 'n': if (!consume_lit("null")) fail("bad literal"); v.type = Value::Null; break;
            default: parse_number(v); break;
        }
        return v;
    }

    void parse_object(Value& v, int depth) {
        v.type = Value::Object;
        ++p_;  // {
        skip_ws();
        if (p_ < end_ && *p_ == '}') { ++p_; return; }
        for (;;) {
            skip_ws();
            if (p_ >= end_ || *p_ != '"') fail("expected string key");
            std::string key = parse_string();
            skip_ws();
            if (p_ >= end_ || *p_ != ':') fail("expected ':'");
            ++p_;
            skip_ws();
            v.keys.push_back(std::move(key));
            v.vals.push_back(parse_value(depth + 1));
            skip_ws();
            if (p_ >= end_) fail("unterminated object");
            if (*p_ == ',') { ++p_; continue; }
            if (*p_ == '}') { ++p_; return; }
            fail("expected ',' or '}'");
        }
    }

    void parse_array(Value& v, int depth) {
        v.type = Value::Array;
        ++p_;  // [
        skip_ws();
        if (p_ < end_ && *p_ == ']') { ++p_; return; }
        for (;;) {
            skip_ws();
            v.arr.push_back(parse_value(depth + 1));
            skip_ws();
            if (p_ >= end_) fail("unterminated array");
            if (*p_ == ',') { ++p_; continue; }
            if (*p_ == ']') { ++p_; return; }
            fail("expected ',' or ']'");
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    uint32_t parse_hex4() {
        if (end_ - p_ < 4) fail("bad \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else fail("bad hex digit");
        }
        return v;
    }

    std::string parse_string() {
        ++p_;  // opening quote
        std::string out;
        for (;;) {
            // fast path: copy run of plain chars
            const char* run = p_;
            while (p_ < end_ && *p_ != '"' && *p_ != '\\') ++p_;
            out.append(run, static_cast<size_t>(p_ - run));
            if (p_ >= end_) fail("unterminated string");
            if (*p_ == '"') { ++p_; return out; }
            ++p_;  // backslash
            if (p_ >= end_) fail("bad escape");
            char c = *p_++;
            switch (c) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                        p_ += 2;
                        uint32_t lo = parse_hex4();
                        if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        else fail("bad surrogate pair");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("unknown escape");
            }
        }
    }

    void parse_number(Value& v) {
        const char* start = p_;
        bool is_float = false;
        if (p_ < end_ && *p_ == '-') ++p_;
        if (p_ >= end_ || !((*p_ >= '0' && *p_ <= '9'))) fail("bad number");
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ < end_ && *p_ == '.') {
            is_float = true; ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true; ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        std::string tmp(start, static_cast<size_t>(p_ - start));
        if (is_float) {
            v.type = Value::Double;
            v.d = std::strtod(tmp.c_str(), nullptr);
        } else {
            v.type = Value::Int;
            v.i = std::strtoll(tmp.c_str(), nullptr, 10);
        }
    }
};

inline Value parse(const char* data, size_t len) { return Parser(data, len).parse(); }
inline Value parse(const std::string& s) { return Parser(s.data(), s.size()).parse(); }

}  // namespace jm
