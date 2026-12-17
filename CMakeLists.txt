cmake_minimum_required(VERSION 3.20)
project(qwen4_m3pro_engine LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OSX_DEPLOYMENT_TARGET "26.0" CACHE STRING "" FORCE)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(Q4_COMMON_FLAGS -O3 -Wall -Wextra)
set(Q4_OBJCXX_FLAGS ${Q4_COMMON_FLAGS} -fobjc-arc)

# NOTE: shaders are compiled at RUNTIME (newLibraryWithSource:); `xcrun metal` is never invoked.
set(QWEN4_SHADERS_DIR_PATH "${CMAKE_CURRENT_SOURCE_DIR}/shaders")

add_library(qwen4_core STATIC src/safetensors.cpp src/metal_ctx.mm src/ple_prefetch.mm src/mtp.mm src/dflash.mm src/engine.mm src/tokenizer.cpp src/server.mm src/prefix_cache_disk.cpp src/prefix_cache_radix.cpp)
target_include_directories(qwen4_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(qwen4_core PRIVATE ${Q4_COMMON_FLAGS})
set_source_files_properties(src/metal_ctx.mm src/ple_prefetch.mm src/mtp.mm src/dflash.mm src/engine.mm src/server.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
# runtime shader path; metal_ctx.mm falls back to ./shaders if this directory is missing
target_compile_definitions(qwen4_core PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}" QWEN4_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(qwen4_core PUBLIC "-framework Metal" "-framework Foundation")

add_executable(qwen4_engine src/main.mm)
target_compile_options(qwen4_engine PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(qwen4_engine PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}" QWEN4_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(qwen4_engine PRIVATE qwen4_core)

add_executable(test_safetensors tests/test_safetensors.cpp)
target_compile_options(test_safetensors PRIVATE ${Q4_COMMON_FLAGS})

add_executable(test_prefix_cache_disk tests/test_prefix_cache_disk.cpp)
target_compile_options(test_prefix_cache_disk PRIVATE ${Q4_COMMON_FLAGS})
target_link_libraries(test_prefix_cache_disk PRIVATE qwen4_core)

add_executable(test_prefix_cache_radix tests/test_prefix_cache_radix.cpp)
target_compile_options(test_prefix_cache_radix PRIVATE ${Q4_COMMON_FLAGS})
target_link_libraries(test_prefix_cache_radix PRIVATE qwen4_core)

add_executable(test_think_guard tests/test_think_guard.cpp)
target_compile_options(test_think_guard PRIVATE ${Q4_COMMON_FLAGS})
target_include_directories(test_think_guard PRIVATE src)

add_executable(test_batch_quorum tests/test_batch_quorum.cpp)
target_compile_options(test_batch_quorum PRIVATE ${Q4_COMMON_FLAGS})
target_include_directories(test_batch_quorum PRIVATE src)

target_link_libraries(test_safetensors PRIVATE qwen4_core)

add_executable(test_metal_runtime tests/test_metal_runtime.mm)
target_compile_options(test_metal_runtime PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_metal_runtime PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_metal_runtime PRIVATE qwen4_core)

add_executable(test_qmm tests/test_qmm.mm)
target_compile_options(test_qmm PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_qmm PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_qmm PRIVATE qwen4_core)

add_executable(test_hc_norm tests/test_hc_norm.mm)
target_compile_options(test_hc_norm PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_hc_norm PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_hc_norm PRIVATE qwen4_core)

add_executable(test_moe tests/test_moe.mm)
target_compile_options(test_moe PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_moe PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_moe PRIVATE qwen4_core)

add_executable(test_gdn tests/test_gdn.mm)
target_compile_options(test_gdn PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_gdn PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_gdn PRIVATE qwen4_core)

add_executable(test_qsa tests/test_qsa.mm)
target_compile_options(test_qsa PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_qsa PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_qsa PRIVATE qwen4_core)

add_executable(test_ple tests/test_ple.mm)
target_compile_options(test_ple PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_ple PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_ple PRIVATE qwen4_core)

add_executable(test_greedy64 tests/test_greedy64.mm)
target_compile_options(test_greedy64 PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_greedy64 PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_greedy64 PRIVATE qwen4_core)

add_executable(test_mtp_accept tests/test_mtp_accept.mm)
target_compile_options(test_mtp_accept PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_mtp_accept PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_mtp_accept PRIVATE qwen4_core)

add_executable(test_samd_vocab tests/test_samd_vocab.mm)
target_compile_options(test_samd_vocab PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_samd_vocab PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_samd_vocab PRIVATE qwen4_core)

add_executable(bench_b4_profile tests/bench_b4_profile.mm)
target_compile_options(bench_b4_profile PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(bench_b4_profile PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(bench_b4_profile PRIVATE qwen4_core)

add_executable(bench_prefill tests/bench_prefill.mm)
target_compile_options(bench_prefill PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(bench_prefill PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(bench_prefill PRIVATE qwen4_core)

add_executable(bench_longctx tests/bench_longctx.mm)
target_compile_options(bench_longctx PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(bench_longctx PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(bench_longctx PRIVATE qwen4_core)

add_executable(bench_batched_decode tools/bench_batched_decode.mm)
target_compile_options(bench_batched_decode PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(bench_batched_decode PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}" QWEN4_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(bench_batched_decode PRIVATE qwen4_core)

add_executable(dump_mtp_traces tools/dump_mtp_traces.mm)
target_compile_options(dump_mtp_traces PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(dump_mtp_traces PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(dump_mtp_traces PRIVATE qwen4_core)

add_executable(dump_dflash_marginals tools/dump_dflash_marginals.mm)
target_compile_options(dump_dflash_marginals PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(dump_dflash_marginals PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(dump_dflash_marginals PRIVATE qwen4_core)

add_executable(dump_dflash_train tools/dump_dflash_train.mm)
target_compile_options(dump_dflash_train PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(dump_dflash_train PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(dump_dflash_train PRIVATE qwen4_core)

add_executable(dump_moe_calib tools/dump_moe_calib.mm)
target_compile_options(dump_moe_calib PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(dump_moe_calib PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(dump_moe_calib PRIVATE qwen4_core)

add_executable(dump_gdn_calib tools/dump_gdn_calib.mm)
target_compile_options(dump_gdn_calib PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(dump_gdn_calib PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(dump_gdn_calib PRIVATE qwen4_core)

add_executable(dump_attn_calib tools/dump_attn_calib.mm)
target_compile_options(dump_attn_calib PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(dump_attn_calib PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(dump_attn_calib PRIVATE qwen4_core)

add_executable(test_lora tests/test_lora.mm)
target_compile_options(test_lora PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_lora PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_lora PRIVATE qwen4_core)

add_executable(test_dflash tests/test_dflash.mm)
target_compile_options(test_dflash PRIVATE ${Q4_OBJCXX_FLAGS})
target_compile_definitions(test_dflash PRIVATE QWEN4_SHADERS_DIR="${QWEN4_SHADERS_DIR_PATH}")
target_link_libraries(test_dflash PRIVATE qwen4_core)
