// server.h - Minimal loopback (127.0.0.1-only) OpenAI-compatible HTTP server for qwen4_engine.
#pragma once

#include <cstdint>
#include <string>

namespace qwen4 {

struct ServerConfig {
    std::string model_dir;
    std::string shaders_dir;
    std::string model_id;
    std::string host = "127.0.0.1";
    uint16_t port = 8000;
    uint32_t max_seq_len = 8192;
    std::string python_bin;
    std::string helper_script;
    std::string prefix_cache_dir;           // empty = disk prefix cache off
    uint32_t prefix_cache_disk_mib = 4096;
};

int run_server(const ServerConfig& cfg);

}  // namespace qwen4
