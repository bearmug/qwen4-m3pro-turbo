// dump_dflash_marginals.mm - dump DFlash2 top-32 marginals + target experts per greedy decode step.
//
// usage: dump_dflash_marginals --prompts <prompts.jsonl> --out <out.bin> [--model <dir>]
//          [--max-seq 8192] [--max-steps 200] [--dflash <dir>] [--attn-override <path>]
//          [--mtp-override <path>] [--lora <path>] [--lora-scale <f>]
// prompts.jsonl: one object per line: {"id": "...", "category": "...", "prompt_ids": [int, ...], "max_new": 128}
//
// Binary layout (all little-endian, no padding between fields):
//   header : char magic[4] = "Q4DF"; uint32 version = 1; uint32 num_seqs;
//   per seq: uint32 id_len; id bytes; uint32 cat_len; cat bytes; uint32 prompt_len; uint32 num_steps;
//            then num_steps records of exactly 6084 bytes:
//              uint32 pos; int32 anchor_tok; int32 next_tok;
//              int32 df_linear[7]; int32 top32_ids[224]; float top32_logits[224];
//              float logsumexp[7]; uint16 sel_h_f16[1792]; uint16 target_experts[320];
#import <Foundation/Foundation.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "engine.h"
#include "json_mini.h"
#include "../tests/test_paths.h"

namespace {

constexpr size_t kRecordBytes = 4 + 4 + 4 + 7 * 4 + 224 * 4 + 224 * 4 + 7 * 4 + 1792 * 2 + 320 * 2;
static_assert(kRecordBytes == 6084, "dflash trace record size");
static_assert(sizeof(qwen4::DFlashTraceStep) == 6084, "DFlashTraceStep packed size");

void usage() {
    std::printf(
        "usage: dump_dflash_marginals --prompts <prompts.jsonl> --out <out.bin> [--model <dir>]\n"
        "       [--max-seq 8192] [--max-steps 200] [--dflash <dir>] [--attn-override <path>]\n"
        "       [--mtp-override <path>] [--lora <path>] [--lora-scale <f>]\n"
        "prompts.jsonl lines: {\"id\": \"...\", \"category\": \"...\", \"prompt_ids\": [int, ...], \"max_new\": 128}\n");
}

template <typename T>
bool put(FILE* f, const T& v) {
    return std::fwrite(&v, sizeof(T), 1, f) == 1;
}
template <typename T>
bool put_n(FILE* f, const T* p, size_t n) {
    return n == 0 || std::fwrite(p, sizeof(T), n, f) == n;
}

struct Prompt {
    std::string id, category;
    std::vector<int32_t> ids;
    uint32_t max_new = 128;
};

bool parse_prompts(const std::string& path, uint32_t max_seq, uint32_t max_steps,
                   std::vector<Prompt>* out, std::string* err) {
    std::ifstream in(path);
    if (!in.good()) {
        *err = "cannot open prompts file: " + path;
        return false;
    }
    std::string line;
    size_t ln = 0;
    while (std::getline(in, line)) {
        ++ln;
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        try {
            const jm::Value v = jm::parse(line);
            Prompt p;
            if (const jm::Value* id = v.find("id"))
                p.id = id->is_string() ? id->as_str() : std::to_string(id->as_int());
            else
                p.id = std::to_string(out->size());
            if (const jm::Value* cat = v.find("category"))
                if (cat->is_string()) p.category = cat->as_str();
            if (const jm::Value* a = v.find("prompt_ids"))
                for (const jm::Value& t : a->arr) p.ids.push_back(static_cast<int32_t>(t.as_int()));
            if (const jm::Value* mn = v.find("max_new")) p.max_new = static_cast<uint32_t>(mn->as_int());
            if (p.ids.empty()) {
                std::fprintf(stderr, "[warn] %s:%zu empty prompt_ids, skipped\n", path.c_str(), ln);
                continue;
            }
            if (p.ids.size() > max_seq) {
                *err = "prompt " + p.id + " exceeds --max-seq " + std::to_string(max_seq);
                return false;
            }
            if (p.max_new > max_steps) p.max_new = max_steps;
            out->push_back(std::move(p));
        } catch (const std::exception& ex) {
            *err = path + ":" + std::to_string(ln) + ": " + ex.what();
            return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    std::string prompts_path, out_path, model_dir;
    uint32_t max_seq = 8192, max_steps = 200;
    std::string dflash_dir, attn_override, mtp_override, lora_path;
    std::string lora_scale;
    bool have_prompts = false, have_out = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--prompts") { prompts_path = next("--prompts"); have_prompts = true; }
        else if (a == "--out") { out_path = next("--out"); have_out = true; }
        else if (a == "--model") { model_dir = next("--model"); }
        else if (a == "--max-seq") { max_seq = (uint32_t)std::atoi(next("--max-seq").c_str()); }
        else if (a == "--max-steps") { max_steps = (uint32_t)std::atoi(next("--max-steps").c_str()); }
        else if (a == "--dflash") { dflash_dir = next("--dflash"); }
        else if (a == "--attn-override") { attn_override = next("--attn-override"); }
        else if (a == "--mtp-override") { mtp_override = next("--mtp-override"); }
        else if (a == "--lora") { lora_path = next("--lora"); }
        else if (a == "--lora-scale") { lora_scale = next("--lora-scale"); }
        else {
            std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (!have_prompts || !have_out) {
        usage();
        return 2;
    }
    if (model_dir.empty()) model_dir = qwen4::test_model_dir();

    if (!dflash_dir.empty()) ::setenv("QWEN4_DFLASH_DIR", dflash_dir.c_str(), 1);
    if (!attn_override.empty()) ::setenv("QWEN4_ATTN_OVERRIDE", attn_override.c_str(), 1);
    if (!mtp_override.empty()) ::setenv("QWEN4_MTP_OVERRIDE", mtp_override.c_str(), 1);
    if (!lora_path.empty()) ::setenv("QWEN4_LORA_PATH", lora_path.c_str(), 1);
    if (!lora_scale.empty()) ::setenv("QWEN4_LORA_SCALE", lora_scale.c_str(), 1);

    std::vector<Prompt> prompts;
    std::string err;
    if (!parse_prompts(prompts_path, max_seq, max_steps, &prompts, &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    if (prompts.empty()) {
        std::fprintf(stderr, "error: no prompts in %s\n", prompts_path.c_str());
        return 1;
    }

    qwen4::Qwen4Engine eng;
    if (!eng.init(model_dir, std::string(QWEN4_SHADERS_DIR), max_seq, &err)) {
        std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
        return 1;
    }

    FILE* out = std::fopen(out_path.c_str(), "wb");
    if (!out) {
        std::fprintf(stderr, "cannot open out file: %s\n", out_path.c_str());
        return 1;
    }
    char magic[4] = {'Q', '4', 'D', 'F'};
    uint32_t version = 1, num_seqs = (uint32_t)prompts.size();
    put(out, magic);
    put(out, version);
    put(out, num_seqs);

    for (size_t s = 0; s < prompts.size(); s++) {
        const Prompt& p = prompts[s];
        std::vector<qwen4::DFlashTraceStep> steps;
        if (!eng.dump_dflash_trace(p.ids.data(), p.ids.size(), p.max_new, &steps, &err)) {
            std::fprintf(stderr, "[%zu/%zu] %s failed: %s\n", s + 1, prompts.size(), p.id.c_str(), err.c_str());
            std::fclose(out);
            return 1;
        }
        uint32_t id_len = (uint32_t)p.id.size();
        uint32_t cat_len = (uint32_t)p.category.size();
        uint32_t prompt_len = (uint32_t)p.ids.size();
        uint32_t num_steps = (uint32_t)steps.size();
        put(out, id_len);
        put_n(out, p.id.data(), id_len);
        put(out, cat_len);
        put_n(out, p.category.data(), cat_len);
        put(out, prompt_len);
        put(out, num_steps);
        for (const auto& st : steps) {
            put(out, st.pos);
            put(out, st.anchor_tok);
            put(out, st.next_tok);
            put_n(out, st.df_linear, 7);
            put_n(out, st.top32_ids, 224);
            put_n(out, st.top32_logits, 224);
            put_n(out, st.logsumexp, 7);
            put_n(out, st.sel_h_f16, 1792);
            put_n(out, st.target_experts, 320);
        }
        std::printf("[%zu/%zu] %s steps=%u\n", s + 1, prompts.size(), p.id.c_str(), num_steps);
    }
    std::fclose(out);
    std::printf("wrote %s (%zu seqs)\n", out_path.c_str(), prompts.size());
    return 0;
  }  // autoreleasepool
}
