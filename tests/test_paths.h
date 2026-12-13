#pragma once

#include <cstdlib>
#include <string>

namespace qwen4 {

inline const char* env_or(const char* name, const char* fallback) {
    const char* v = std::getenv(name);
    return (v && *v) ? v : fallback;
}

inline const char* test_model_dir() {
    return env_or("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp");
}

inline const char* test_repo_root() {
    return env_or("QWEN4_REPO_ROOT", ".");
}

inline const char* test_golden_dir() {
    return env_or("QWEN4_GOLDEN_DIR", "./golden_ref");
}

inline const char* test_golden_fp32_dir() {
    return env_or("QWEN4_GOLDEN_FP32_DIR", "./golden_ref_fp32");
}

inline const char* test_golden_smoke_dir() {
    static const std::string s = std::string(test_golden_dir()) + "/short_smoke_01";
    return s.c_str();
}

inline const char* test_golden_smoke_slash_dir() {
    static const std::string s = std::string(test_golden_dir()) + "/short_smoke_01/";
    return s.c_str();
}

inline const char* test_golden_smoke_prompt() {
    static const std::string s = std::string(test_golden_dir()) + "/short_smoke_01/prompt_ids.npy";
    return s.c_str();
}

}  // namespace qwen4
