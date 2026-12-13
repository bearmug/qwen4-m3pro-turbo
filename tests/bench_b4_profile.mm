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
        const char* prompt_path = (argc > 1 && argv[1][0])
            ? argv[1]
            : qwen4::test_golden_smoke_prompt();
        if (!eng.init(model_dir, std::string(QWEN4_SHADERS_DIR), 4096, &err)) {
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
        std::string rep;
        if (!eng.profile_b4(ids.data(), ids.size(), &rep, &err)) {
            std::printf("profile_b4 failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s", rep.c_str());
        return 0;
    }
}
