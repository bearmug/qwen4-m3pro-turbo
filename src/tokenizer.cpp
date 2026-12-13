// tokenizer.cpp - Native tiktoken decoder, UTF-8 stream decoder, and Qwen4ChatEncoder stdio bridge.
#include "tokenizer.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "json_mini.h"

namespace qwen4 {

namespace {

bool decode_base64(const char* src, size_t len, std::string* out) {
    static int8_t tbl[256];
    static bool init = false;
    if (!init) {
        std::memset(tbl, -1, sizeof(tbl));
        for (int c = 'A'; c <= 'Z'; ++c) tbl[c] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) tbl[c] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) tbl[c] = static_cast<int8_t>(c - '0' + 52);
        tbl[static_cast<unsigned char>('+')] = 62;
        tbl[static_cast<unsigned char>('/')] = 63;
        init = true;
    }
    out->clear();
    if (len % 4 != 0) return false;
    out->reserve((len / 4) * 3);
    for (size_t i = 0; i < len; i += 4) {
        const unsigned char c0 = static_cast<unsigned char>(src[i]);
        const unsigned char c1 = static_cast<unsigned char>(src[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(src[i + 2]);
        const unsigned char c3 = static_cast<unsigned char>(src[i + 3]);
        const int v0 = tbl[c0], v1 = tbl[c1];
        if (v0 < 0 || v1 < 0) return false;
        const int pad2 = (c2 == '=');
        const int pad3 = (c3 == '=');
        if (pad2 && !pad3) return false;
        const int v2 = pad2 ? 0 : tbl[c2];
        const int v3 = pad3 ? 0 : tbl[c3];
        if ((!pad2 && v2 < 0) || (!pad3 && v3 < 0)) return false;
        const uint32_t triple = (static_cast<uint32_t>(v0) << 18) | (static_cast<uint32_t>(v1) << 12) |
                                (static_cast<uint32_t>(v2) << 6) | static_cast<uint32_t>(v3);
        out->push_back(static_cast<char>((triple >> 16) & 0xFFu));
        if (!pad2) out->push_back(static_cast<char>((triple >> 8) & 0xFFu));
        if (!pad3) out->push_back(static_cast<char>(triple & 0xFFu));
    }
    return true;
}

size_t utf8_valid_prefix_len(const std::string& s) {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t need = 0;
        if (c < 0x80u) {
            need = 1;
        } else if ((c & 0xE0u) == 0xC0u && c >= 0xC2u) {
            need = 2;
        } else if ((c & 0xF0u) == 0xE0u) {
            need = 3;
        } else if ((c & 0xF8u) == 0xF0u && c <= 0xF4u) {
            need = 4;
        } else {
            // Invalid leading byte; emit up through it and sanitize later or advance 1 byte.
            ++i;
            continue;
        }
        bool ok_cont = true;
        const size_t avail = std::min(need, n - i);
        for (size_t k = 1; k < avail; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0u) != 0x80u) {
                ok_cont = false;
                break;
            }
        }
        if (!ok_cont) {
            ++i;
            continue;
        }
        if (i + need > n) break;  // incomplete trailing codepoint
        i += need;
    }
    return i;
}

std::string sanitize_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t need = 0;
        uint32_t cp = 0;
        if (c < 0x80u) {
            out.push_back(s[i]);
            ++i;
            continue;
        } else if ((c & 0xE0u) == 0xC0u && c >= 0xC2u) {
            need = 2;
            cp = c & 0x1Fu;
        } else if ((c & 0xF0u) == 0xE0u) {
            need = 3;
            cp = c & 0x0Fu;
        } else if ((c & 0xF8u) == 0xF0u && c <= 0xF4u) {
            need = 4;
            cp = c & 0x07u;
        } else {
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (i + need > n) {
            out.append("\xEF\xBF\xBD");
            break;
        }
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            const unsigned char cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0u) != 0x80u) {
                ok = false;
                break;
            }
            cp = (cp << 6) | (cc & 0x3Fu);
        }
        const bool valid_range = ok && !((need == 3 && cp < 0x800u) || (need == 3 && cp >= 0xD800u && cp <= 0xDFFFu) ||
                                         (need == 4 && (cp < 0x10000u || cp > 0x10FFFFu)));
        if (valid_range) {
            out.append(s, i, need);
            i += need;
        } else {
            out.append("\xEF\xBF\xBD");
            ++i;
        }
    }
    return out;
}

}  // namespace

bool TiktokenDecoder::load(const std::string& model_dir, std::string* err) {
    id_to_bytes_.assign(kVocabSize, std::string());

    const std::string tiktoken_path = model_dir + "/tiktoken.model";
    std::ifstream tf(tiktoken_path);
    if (!tf.is_open()) {
        if (err) *err = "failed to open " + tiktoken_path;
        return false;
    }
    std::string line;
    std::string b64;
    size_t line_no = 0;
    while (std::getline(tf, line)) {
        ++line_no;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) {
            if (err) *err = "malformed tiktoken.model line " + std::to_string(line_no);
            return false;
        }
        if (!decode_base64(line.data(), sp, &b64)) {
            if (err) *err = "bad base64 in tiktoken.model line " + std::to_string(line_no);
            return false;
        }
        char* endp = nullptr;
        const long id = std::strtol(line.c_str() + sp + 1, &endp, 10);
        if (endp == line.c_str() + sp + 1 || id < 0 || static_cast<size_t>(id) >= kVocabSize) {
            if (err) *err = "bad rank in tiktoken.model line " + std::to_string(line_no);
            return false;
        }
        id_to_bytes_[static_cast<size_t>(id)] = b64;
    }

    const std::string cfg_path = model_dir + "/tokenizer_config.json";
    std::ifstream cf(cfg_path);
    if (!cf.is_open()) {
        if (err) *err = "failed to open " + cfg_path;
        return false;
    }
    std::ostringstream ss;
    ss << cf.rdbuf();
    const std::string cfg_str = ss.str();
    try {
        jm::Value root = jm::parse(cfg_str);
        const jm::Value* dec = root.find("added_tokens_decoder");
        if (dec && dec->is_object()) {
            for (size_t k = 0; k < dec->keys.size(); ++k) {
                char* endp = nullptr;
                const long id = std::strtol(dec->keys[k].c_str(), &endp, 10);
                if (endp == dec->keys[k].c_str() || id < 0 || static_cast<size_t>(id) >= kVocabSize) continue;
                const jm::Value& item = dec->vals[k];
                if (item.is_object()) {
                    const jm::Value* content = item.find("content");
                    if (content && content->is_string()) {
                        id_to_bytes_[static_cast<size_t>(id)] = content->s;
                    }
                }
            }
        }
    } catch (const std::exception& ex) {
        if (err) *err = std::string("failed to parse tokenizer_config.json: ") + ex.what();
        return false;
    }
    return true;
}

const std::string& TiktokenDecoder::token_bytes(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return empty_;
    return id_to_bytes_[static_cast<size_t>(id)];
}

std::string Utf8StreamDecoder::push(const std::string& bytes) {
    pending_.append(bytes);
    const size_t n = utf8_valid_prefix_len(pending_);
    if (n == 0) return {};
    std::string raw = pending_.substr(0, n);
    pending_.erase(0, n);
    return sanitize_utf8(raw);
}

std::string Utf8StreamDecoder::flush() {
    if (pending_.empty()) return {};
    std::string out = sanitize_utf8(pending_);
    pending_.clear();
    return out;
}

ChatTokenizerBridge::~ChatTokenizerBridge() { stop(); }

void ChatTokenizerBridge::stop() {
    std::lock_guard<std::mutex> lk(mu_);
    if (to_child_ >= 0) {
        ::close(to_child_);
        to_child_ = -1;
    }
    if (from_child_ >= 0) {
        ::close(from_child_);
        from_child_ = -1;
    }
    if (pid_ > 0) {
        int status = 0;
        ::waitpid(pid_, &status, 0);
        pid_ = -1;
    }
    read_buf_.clear();
    ready_ = false;
}

bool ChatTokenizerBridge::write_all(const char* data, size_t len, std::string* err) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::write(to_child_, data + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("chat helper write failed: ") + std::strerror(errno);
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool ChatTokenizerBridge::read_line(std::string* out_line, std::string* err) {
    for (;;) {
        const size_t nl = read_buf_.find('\n');
        if (nl != std::string::npos) {
            *out_line = read_buf_.substr(0, nl);
            read_buf_.erase(0, nl + 1);
            if (!out_line->empty() && out_line->back() == '\r') out_line->pop_back();
            return true;
        }
        char tmp[4096];
        ssize_t n = ::read(from_child_, tmp, sizeof(tmp));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = std::string("chat helper read failed: ") + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            if (err) *err = "chat helper closed pipe unexpectedly";
            return false;
        }
        read_buf_.append(tmp, static_cast<size_t>(n));
    }
}

bool ChatTokenizerBridge::start(const std::string& python_bin, const std::string& helper_script,
                                const std::string& model_dir, std::string* err) {
    stop();
    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    if (::pipe(in_pipe) != 0 || ::pipe(out_pipe) != 0) {
        if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
        if (err) *err = std::string("pipe failed: ") + std::strerror(errno);
        return false;
    }

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        if (err) *err = std::string("fork failed: ") + std::strerror(errno);
        return false;
    }
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        const char* argv[] = {python_bin.c_str(), helper_script.c_str(), "--model", model_dir.c_str(), nullptr};
        ::execvp(python_bin.c_str(), const_cast<char* const*>(argv));
        _exit(127);
    }

    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    pid_ = pid;
    to_child_ = in_pipe[1];
    from_child_ = out_pipe[0];
    ready_ = false;
    return true;
}

bool ChatTokenizerBridge::wait_ready(std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ready_) return true;
    if (from_child_ < 0) {
        if (err) *err = "chat helper not started";
        return false;
    }
    std::string line;
    if (!read_line(&line, err)) return false;
    try {
        jm::Value v = jm::parse(line);
        const jm::Value* rdy = v.find("ready");
        if (!rdy || !rdy->is_bool() || !rdy->b) {
            const jm::Value* e = v.find("error");
            if (err) *err = (e && e->is_string()) ? ("chat helper init failed: " + e->s) : "chat helper not ready";
            return false;
        }
    } catch (const std::exception& ex) {
        if (err) *err = std::string("chat helper bad startup JSON: ") + ex.what();
        return false;
    }
    ready_ = true;
    return true;
}

bool ChatTokenizerBridge::encode_chat(const std::string& request_json_line, std::vector<int32_t>* out_ids,
                                      size_t* out_prefix_boundary, bool* out_starts_in_think, std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!ready_) {
        if (err) *err = "chat helper not ready";
        return false;
    }
    std::string wire = request_json_line;
    if (wire.empty() || wire.back() != '\n') wire.push_back('\n');
    if (!write_all(wire.data(), wire.size(), err)) return false;
    std::string line;
    if (!read_line(&line, err)) return false;
    try {
        jm::Value v = jm::parse(line);
        const jm::Value* ok = v.find("ok");
        if (!ok || !ok->is_bool() || !ok->b) {
            const jm::Value* e = v.find("error");
            if (err) *err = (e && e->is_string()) ? e->s : "chat helper error";
            return false;
        }
        const jm::Value& ids_v = v.get("ids");
        if (!ids_v.is_array()) {
            if (err) *err = "chat helper ids is not an array";
            return false;
        }
        out_ids->clear();
        out_ids->reserve(ids_v.arr.size());
        for (const jm::Value& x : ids_v.arr) out_ids->push_back(static_cast<int32_t>(x.as_int()));
        if (out_prefix_boundary) {
            const jm::Value* pb = v.find("prefix_boundary_len");
            *out_prefix_boundary = pb ? static_cast<size_t>(pb->as_int()) : 0;
        }
        if (out_starts_in_think) {
            const jm::Value* st = v.find("starts_in_think");
            *out_starts_in_think = st && st->is_bool() && st->b;
        }
    } catch (const std::exception& ex) {
        if (err) *err = std::string("chat helper response parse error: ") + ex.what();
        return false;
    }
    return true;
}

}  // namespace qwen4
