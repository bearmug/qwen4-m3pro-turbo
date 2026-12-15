// dump_dflash_train.mm - Dump compact on-policy Q4DT training sequences for DFlash2 distillation.
//
// Binary layout (little-endian):
//   Header: char magic[4] = "Q4DT"; uint32 version = 1; uint32 num_seqs;
//   Per seq:
//     uint32 id_len; char id[id_len];
//     uint32 split_val; (0 = train, 1 = val)
//     uint32 prompt_len; uint32 gen_len;  (L = prompt_len + gen_len)
//     int32  tokens[L];
//     uint16 hid_scales_f16[(L-1) * 5];
//     int8   hid_q8[(L-1) * 5 * 2048];
//     int32  top16_ids[gen_len * 16];
//     uint16 top16_logits_f16[gen_len * 16];
#import <Foundation/Foundation.h>

#include <chrono>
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

template <typename T>
bool put(FILE* f, const T& v) {
    return std::fwrite(&v, sizeof(T), 1, f) == 1;
}
template <typename T>
bool put_n(FILE* f, const T* p, size_t n) {
    return n == 0 || std::fwrite(p, sizeof(T), n, f) == n;
}

struct PromptItem {
    std::string id;
    uint32_t split_val = 0;
    std::vector<int32_t> ids;
    uint32_t max_new = 320;
};

bool load_prompts(const std::string& path, uint32_t max_new_cap, uint32_t max_seq,
                  std::vector<PromptItem>* out, std::string* err) {
    std::ifstream in(path);
    if (!in.good()) { *err = "cannot open: " + path; return false; }
    std::string line;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        const jm::Value v = jm::parse(line);
        PromptItem p;
        if (const jm::Value* id = v.find("id")) p.id = id->is_string() ? id->as_str() : std::to_string(id->as_int());
        else p.id = std::to_string(out->size());
        if (const jm::Value* sp = v.find("split")) {
            if (sp->is_string() && sp->as_str() == "val") p.split_val = 1u;
        }
        if (const jm::Value* a = v.find("prompt_ids")) {
            for (const jm::Value& t : a->arr) p.ids.push_back(static_cast<int32_t>(t.as_int()));
        }
        if (const jm::Value* mn = v.find("max_new")) p.max_new = static_cast<uint32_t>(mn->as_int());
        if (p.max_new > max_new_cap) p.max_new = max_new_cap;
        if (p.ids.empty() || p.ids.size() + p.max_new + 16u > max_seq) continue;
        out->push_back(std::move(p));
    }
    return !out->empty();
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string prompts_path, out_path;
        std::string model_dir = qwen4::test_model_dir();
        uint32_t max_seq = 2048;
        uint32_t max_new = 320;
        uint32_t limit = 0;

        for (int i = 1; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--prompts") && i + 1 < argc) prompts_path = argv[++i];
            else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
            else if (!std::strcmp(argv[i], "--model") && i + 1 < argc) model_dir = argv[++i];
            else if (!std::strcmp(argv[i], "--max-seq") && i + 1 < argc) max_seq = static_cast<uint32_t>(std::atoi(argv[++i]));
            else if (!std::strcmp(argv[i], "--max-new") && i + 1 < argc) max_new = static_cast<uint32_t>(std::atoi(argv[++i]));
            else if (!std::strcmp(argv[i], "--limit") && i + 1 < argc) limit = static_cast<uint32_t>(std::atoi(argv[++i]));
            else if (!std::strcmp(argv[i], "--dflash") && i + 1 < argc) ::setenv("QWEN4_DFLASH_DIR", argv[++i], 1);
            else if (!std::strcmp(argv[i], "--attn-override") && i + 1 < argc) ::setenv("QWEN4_ATTN_OVERRIDE", argv[++i], 1);
            else if (!std::strcmp(argv[i], "--mtp-override") && i + 1 < argc) ::setenv("QWEN4_MTP_OVERRIDE", argv[++i], 1);
            else if (!std::strcmp(argv[i], "--lora") && i + 1 < argc) ::setenv("QWEN4_LORA_PATH", argv[++i], 1);
            else if (!std::strcmp(argv[i], "--lora-scale") && i + 1 < argc) ::setenv("QWEN4_LORA_SCALE", argv[++i], 1);
        }
        if (prompts_path.empty() || out_path.empty()) {
            std::fprintf(stderr, "usage: dump_dflash_train --prompts <jsonl> --out <bin> [--model <dir>] [--max-seq 2048] [--max-new 320] [--limit N]\n");
            return 2;
        }
        std::vector<PromptItem> prompts;
        std::string err;
        if (!load_prompts(prompts_path, max_new, max_seq, &prompts, &err)) {
            std::fprintf(stderr, "load_prompts failed: %s\n", err.c_str());
            return 1;
        }
        if (limit > 0 && prompts.size() > limit) prompts.resize(limit);

        qwen4::Qwen4Engine eng;
        if (!eng.init(model_dir, QWEN4_SHADERS_DIR, max_seq, &err)) {
            std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
            return 1;
        }

        FILE* f = std::fopen(out_path.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", out_path.c_str()); return 1; }
        const char magic[4] = {'Q', '4', 'D', 'T'};
        const uint32_t ver = 1u;
        const uint32_t nseq = static_cast<uint32_t>(prompts.size());
        put_n(f, magic, 4);
        put(f, ver);
        put(f, nseq);

        const auto t0 = std::chrono::steady_clock::now();
        size_t tot_gen = 0, tot_tok = 0;
        for (size_t i = 0; i < prompts.size(); ++i) {
            const PromptItem& p = prompts[i];
            qwen4::DFlashTrainSeq seq;
            const auto ts = std::chrono::steady_clock::now();
            if (!eng.dump_dflash_train_seq(p.ids.data(), p.ids.size(), p.max_new, &seq, &err)) {
                std::fprintf(stderr, "seq %zu (%s) failed: %s\n", i, p.id.c_str(), err.c_str());
                std::fclose(f);
                return 1;
            }
            const uint32_t id_len = static_cast<uint32_t>(p.id.size());
            put(f, id_len);
            put_n(f, p.id.data(), id_len);
            put(f, p.split_val);
            put(f, seq.prompt_len);
            put(f, seq.gen_len);
            put_n(f, seq.tokens.data(), seq.tokens.size());
            put_n(f, seq.hid_scales_f16.data(), seq.hid_scales_f16.size());
            put_n(f, seq.hid_q8.data(), seq.hid_q8.size());
            put_n(f, seq.top16_ids.data(), seq.top16_ids.size());
            put_n(f, seq.top16_logits_f16.data(), seq.top16_logits_f16.size());
            std::fflush(f);
            tot_gen += seq.gen_len;
            tot_tok += seq.tokens.size();
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            if ((i + 1) % 10 == 0 || i == 0 || i + 1 == prompts.size()) {
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "[dump_dflash_train] %zu/%zu id=%s split=%u pf=%u gen=%u (%.2fs, tot_gen=%zu, elapsed=%.1fs)\n",
                             i + 1, prompts.size(), p.id.c_str(), p.split_val, seq.prompt_len, seq.gen_len, sec, tot_gen, el);
            }
        }
        std::fclose(f);
        std::printf("OK: wrote %s (%u seqs, tot_tok=%zu, tot_gen=%zu)\n", out_path.c_str(), nseq, tot_tok, tot_gen);
        return 0;
    }
}
