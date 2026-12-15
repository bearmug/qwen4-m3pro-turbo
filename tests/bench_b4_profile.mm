#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/engine.h"
#include "npy_reader.h"
#include "test_paths.h"

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string err;
        qwen4::Qwen4Engine eng;
        const char* model_dir = qwen4::test_model_dir();
        bool all_m = false;
        int max_seq = 4096;
        const char* prompt_arg = nullptr;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--all-m") == 0) all_m = true;
            else if (std::strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq = std::atoi(argv[++i]);
            else if (!prompt_arg && argv[i][0]) prompt_arg = argv[i];
        }
        const char* prompt_path = prompt_arg ? prompt_arg : qwen4::test_golden_smoke_prompt();
        if (!eng.init(model_dir, std::string(QWEN4_SHADERS_DIR), max_seq, &err)) {
            std::printf("init failed: %s\n", err.c_str());
            return 1;
        }
        qwen4::NpyArray arr;
        if (!qwen4::load_npy_file(prompt_path, &arr, &err)) {
            std::printf("load_npy failed: %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> ids(arr.numel());
        if (arr.descr == "<i8" || arr.descr == "i8") {
            for (size_t i = 0; i < ids.size(); ++i) {
                int64_t v = 0;
                std::memcpy(&v, arr.raw.data() + i * 8, 8);
                ids[i] = static_cast<int32_t>(v);
            }
        } else {
            std::memcpy(ids.data(), arr.raw.data(), ids.size() * 4);
        }
        std::vector<std::string> ms;
        if (all_m) {
            ms = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16"};
        } else {
            const char* env_m = std::getenv("QWEN4_PROF_M");
            if (env_m && std::strchr(env_m, ',')) {
                std::string cur;
                for (const char* c = env_m; *c; ++c) {
                    if (*c == ',') { if (!cur.empty()) ms.push_back(cur); cur.clear(); }
                    else cur.push_back(*c);
                }
                if (!cur.empty()) ms.push_back(cur);
            } else {
                ms.push_back((env_m && env_m[0]) ? env_m : "4");
            }
        }
        for (const std::string& m : ms) {
            ::setenv("QWEN4_PROF_M", m.c_str(), 1);
            std::string rep;
            if (!eng.profile_b4(ids.data(), ids.size(), &rep, &err)) {
                std::printf("profile_b4 (M=%s) failed: %s\n", m.c_str(), err.c_str());
                return 1;
            }
            std::printf("%s\n", rep.c_str());
        }
        return 0;
    }
}
