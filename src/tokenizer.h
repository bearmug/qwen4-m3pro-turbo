// tokenizer.h - Native tiktoken token-ID->UTF-8 byte decoder + persistent Qwen4ChatEncoder bridge.
#pragma once

#include <sys/types.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace qwen4 {

class TiktokenDecoder {
public:
    static constexpr size_t kVocabSize = 248320;
    static constexpr int32_t kEndoftextId = 248044;
    static constexpr int32_t kImStartId = 248045;
    static constexpr int32_t kImEndId = 248046;
    static constexpr int32_t kThinkOpenId = 248068;
    static constexpr int32_t kThinkCloseId = 248069;
    static constexpr int32_t kToolCallOpenId = 248058;
    static constexpr int32_t kToolCallCloseId = 248059;

    bool load(const std::string& model_dir, std::string* err);
    const std::string& token_bytes(int32_t id) const;
    bool loaded() const { return !id_to_bytes_.empty(); }

private:
    std::vector<std::string> id_to_bytes_;
    std::string empty_;
};

// Buffers incomplete trailing UTF-8 byte sequences across token boundaries.
class Utf8StreamDecoder {
public:
    std::string push(const std::string& bytes);
    std::string flush();
    void reset() { pending_.clear(); }

private:
    std::string pending_;
};

class ChatTokenizerBridge {
public:
    ChatTokenizerBridge() = default;
    ~ChatTokenizerBridge();
    ChatTokenizerBridge(const ChatTokenizerBridge&) = delete;
    ChatTokenizerBridge& operator=(const ChatTokenizerBridge&) = delete;

    // Forks and execs the Python chat encoder helper. Call wait_ready() before encode_chat().
    bool start(const std::string& python_bin, const std::string& helper_script, const std::string& model_dir,
               std::string* err);
    bool wait_ready(std::string* err);
    bool encode_chat(const std::string& request_json_line, std::vector<int32_t>* out_ids, size_t* out_prefix_boundary,
                     bool* out_starts_in_think, std::string* err);
    void stop();

private:
    std::mutex mu_;
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    std::string read_buf_;
    bool ready_ = false;

    bool read_line(std::string* out_line, std::string* err);
    bool write_all(const char* data, size_t len, std::string* err);
};

}  // namespace qwen4
