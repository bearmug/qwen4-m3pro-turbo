// dump_mtp_traces.mm - dump on-policy trunk traces for KL-distillation of the Qwen4 MTP head.
//
// usage: dump_mtp_traces --prompts <prompts.jsonl> --out <traces.bin> [--golden <mtp_golden.bin>]
//                        [--model <dir>] [--max-seq 2048] [--golden-steps 8] [--seed 318]
//                        [--mtp-override <path.safetensors>]
// prompts.jsonl: one object per line: {"id": "...", "prompt_ids": [int, ...], "max_new": 128}
//
// For each prompt: reset, prefill_with_mtp(prompt_ids) -> tok_0 (greedy), then max_new exact single-token target steps.
// Next tokens are sampled from the target top-32 with temperature 1.0 / top_p 0.95 / top_k 20 (one mt19937_64 seeded
// with --seed across the run). Alignment (P = prompt_len, step t = 0..seq_len-1):
//   pos      = P - 1 + t        position of the trunk hidden state h_main
//   tok_in   = tok_t            token paired with h_main by the MTP head (tok_0 = greedy prefill token)
//   top32_*  = trunk top-32 logits (descending, raw fp32 -> fp16) that predict tok_{t+1}  (computed by running tok_t)
//   next_tok = tok_{t+1}        sampled from those logits
// i.e. MtpHead(h_main@pos, tok_in) at KV offset pos is trained to match top32 of the trunk at pos + 1.
//
// All integers little-endian, no padding between fields.
//
// traces.bin
//   header : char magic[4] = "Q4MT"; uint32 version = 1; uint32 num_seqs;
//   per seq: uint32 seq_len; uint32 start_pos (= P-1); uint32 prompt_len; int32 prompt_ids[prompt_len];
//            then seq_len records of exactly 16588 bytes:
//              uint32 pos; int32 tok_in; int32 next_tok;
//              uint16 h_main[8192]          (IEEE fp16 bits of the fp32 4x2048 stream state)
//              int32  top32_ids[32];        (-1 = empty slot)
//              uint16 top32_logits[32];     (fp16 bits)
//
// mtp_golden.bin (C++ MtpHead run on the SAME (h_in, tok_in) of the first prompt's first --golden-steps steps; the
// head's KV is the engine's own, so a PyTorch replay must feed the same prompt prefix / earlier pairs):
//   header : char magic[4] = "Q4MG"; uint32 version = 1; uint32 num_steps;
//   records: uint32 pos; int32 tok_in; uint16 h_in[8192]; uint16 h_out[8192];
//            int32 mtp_top32_ids[32]; uint16 mtp_top32_logits[32];
//   (h_in is the fp16 rounding of the fp32 value the head actually consumed.)
#import <Foundation/Foundation.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "engine.h"
#include "json_mini.h"
#include "../tests/test_paths.h"

namespace {

constexpr size_t kRecordBytes = 4 + 4 + 4 + 8192 * 2 + 32 * 4 + 32 * 2;
static_assert(kRecordBytes == 16588, "trace record size");

void usage() {
    std::printf(
        "usage: dump_mtp_traces --prompts <prompts.jsonl> --out <traces.bin> [--golden <mtp_golden.bin>]\n"
        "                       [--model <dir>] [--max-seq 2048] [--golden-steps 8] [--seed 318]\n"
        "                       [--mtp-override <path.safetensors>] [--format q4mt|q4m2] [--no-diag]\n"
        "prompts.jsonl lines: {\"id\": \"...\", \"prompt_ids\": [int, ...], \"max_new\": 128}\n"
        "  optional shared prefix: \"prefix_id\": \"ctx_00\", \"prefix_ids\": [...], \"suffix_ids\": [...]\n"
        "  (prompts with equal prefix_id share one prefilled prefix; prefix_len must be 2..2048, suffix <= 2048;\n"
        "   use --max-seq 3072/4096 for long prompts)\n"
        "--no-diag skips the depth-3 MTP diagnostic chain (~25%% faster; acceptance not reported).\n"
        "--format q4mt (default): \"Q4MT\" u32 version=1 u32 num_seqs; per seq: u32 seq_len u32 start_pos u32 prompt_len\n"
        "  i32 prompt_ids[prompt_len], then seq_len x 16588-byte records {u32 pos, i32 tok_in, i32 next_tok,\n"
        "  u16 h_main[8192], i32 top32_ids[32], u16 top32_logits[32]}\n"
        "--format q4m2: \"Q4M2\" u32 version=1 u32 num_prefixes u32 num_seqs; then num_prefixes x {u32 rows_len,\n"
        "  rows_len x 8212-B ctx rows}; then num_seqs x {i32 prefix_idx(-1 none) u32 tail_len u32 decode_len\n"
        "  u32 start_pos(=prompt_len-1), tail_len x 8212-B ctx rows, decode_len x 8404-B decode rows}.\n"
        "  ctx row {u32 pos, i32 tok_in, i32 next_tok, u16 h_scales[4], i8 h_q8[8192]};\n"
        "  decode row = ctx row + {i32 top32_ids[32], u16 top32_logits[32]}.\n"
        "  h_q8: per 2048-float stream, scale=fp16(max_abs/127) (0->1), q=clamp(rint(h/scale),-127,127).\n"
        "mtp_golden.bin: \"Q4MG\" u32 version=1 u32 num_steps; records {u32 pos, i32 tok_in, u16 h_in[8192],\n"
        "  u16 h_out[8192], i32 mtp_top32_ids[32], u16 mtp_top32_logits[32]}\n"
        "Prints per-depth MTP acceptance diagnostics d1/d2/d3 (greedy draft chain vs the sampled trunk tokens).\n");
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
    std::string id, prefix_id;
    std::vector<int32_t> prefix_ids;  // non-empty only for shared-prefix prompts
    std::vector<int32_t> ids;         // suffix (shared-prefix) or the whole prompt (standalone)
    uint32_t max_new = 128;
};

bool write_golden(const std::string& path, const std::vector<qwen4::TraceGolden>& golden) {
    FILE* fg = std::fopen(path.c_str(), "wb");
    if (!fg) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return false;
    }
    const char gm[4] = {'Q', '4', 'M', 'G'};
    const uint32_t version = 1;
    const uint32_t gn = static_cast<uint32_t>(golden.size());
    bool gok = put_n(fg, gm, 4) && put(fg, version) && put(fg, gn);
    for (const qwen4::TraceGolden& g : golden) {
        gok = gok && put(fg, g.pos) && put(fg, g.tok_in) && put_n(fg, g.h_in, 8192) && put_n(fg, g.h_out, 8192) &&
              put_n(fg, g.top32_ids, 32) && put_n(fg, g.top32_logits, 32);
    }
    gok = (std::fclose(fg) == 0) && gok;
    if (!gok) {
        std::fprintf(stderr, "I/O error writing %s\n", path.c_str());
        return false;
    }
    std::printf("wrote %s (%u golden steps)\n", path.c_str(), gn);
    return true;
}

bool put_ctx(FILE* f, const qwen4::TraceContextRow& r) {
    return put(f, r.pos) && put(f, r.tok_in) && put(f, r.next_tok) && put_n(f, r.h_scales, 4) &&
           put_n(f, r.h_q8, 8192);
}
bool put_dec(FILE* f, const qwen4::TraceDecodeRow& r) {
    return put(f, r.pos) && put(f, r.tok_in) && put(f, r.next_tok) && put_n(f, r.h_scales, 4) &&
           put_n(f, r.h_q8, 8192) && put_n(f, r.top32_ids, 32) && put_n(f, r.top32_logits, 32);
}

bool append_file(FILE* dst, const std::string& path) {
    FILE* src = std::fopen(path.c_str(), "rb");
    if (!src) return false;
    std::vector<char> buf(1 << 20);
    bool ok = true;
    size_t n;
    while (ok && (n = std::fread(buf.data(), 1, buf.size(), src)) > 0) ok = std::fwrite(buf.data(), 1, n, dst) == n;
    std::fclose(src);
    return ok;
}

// Q4M2: one prefix is live in the engine prefix cache at a time. Prefix + sequence tables go to temp files that
// are concatenated behind the 16-byte header at the end.
int run_q4m2(qwen4::Qwen4Engine& eng, const std::vector<Prompt>& prompts, const std::string& out_path,
             const qwen4::SamplingParams& sp, std::mt19937_64& rng, bool run_diag) {
    std::vector<std::vector<size_t>> members;
    std::vector<size_t> alone;
    std::vector<size_t> group_first;
    std::unordered_map<std::string, size_t> gidx;
    for (size_t i = 0; i < prompts.size(); ++i) {
        const Prompt& p = prompts[i];
        if (p.prefix_id.empty()) {
            alone.push_back(i);
            continue;
        }
        auto it = gidx.find(p.prefix_id);
        if (it == gidx.end()) {
            it = gidx.emplace(p.prefix_id, members.size()).first;
            members.emplace_back();
            group_first.push_back(i);
        } else if (prompts[group_first[it->second]].prefix_ids != p.prefix_ids) {
            std::fprintf(stderr, "prefix_id %s has inconsistent prefix_ids\n", p.prefix_id.c_str());
            return 1;
        }
        members[it->second].push_back(i);
    }
    const std::string pfx_path = out_path + ".pfx.tmp", seq_path = out_path + ".seq.tmp";
    FILE* fp = std::fopen(pfx_path.c_str(), "wb");
    FILE* fs = std::fopen(seq_path.c_str(), "wb");
    if (!fp || !fs) {
        std::fprintf(stderr, "cannot write temp files next to %s\n", out_path.c_str());
        if (fp) std::fclose(fp);
        if (fs) std::fclose(fs);
        return 1;
    }
    std::string err;
    bool io_ok = true;
    uint32_t num_seqs = 0;
    uint64_t total_dec = 0, d1 = 0, d2 = 0, d3 = 0, n1 = 0, n2 = 0, n3 = 0;
    size_t done = 0;
    const auto t_all = std::chrono::steady_clock::now();
    auto run_seq = [&](const Prompt& p, int32_t prefix_idx) -> bool {
        std::vector<qwen4::TraceContextRow> tail;
        std::vector<qwen4::TraceDecodeRow> dec;
        const auto t0 = std::chrono::steady_clock::now();
        const size_t pl = p.prefix_ids.size();
        if (!eng.dump_trace_with_prefix(p.prefix_ids.data(), pl, p.ids.data(), p.ids.size(), p.max_new, sp, rng,
                                        &tail, &dec, run_diag, &d1, &d2, &d3, &n1, &n2, &n3, &err)) {
            std::fprintf(stderr, "prompt %s: dump_trace_with_prefix failed: %s\n", p.id.c_str(), err.c_str());
            return false;
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const uint32_t tail_len = static_cast<uint32_t>(tail.size()), dec_len = static_cast<uint32_t>(dec.size());
        const uint32_t start_pos = static_cast<uint32_t>(pl + p.ids.size()) - 1u;
        io_ok = io_ok && put(fs, prefix_idx) && put(fs, tail_len) && put(fs, dec_len) && put(fs, start_pos);
        for (const auto& r : tail) io_ok = io_ok && put_ctx(fs, r);
        for (const auto& r : dec) io_ok = io_ok && put_dec(fs, r);
        ++num_seqs;
        total_dec += dec_len;
        ++done;
        std::printf("[%zu/%zu] id=%s prefix=%d prompt_len=%u tail=%u decode=%u %.1fs (%.1f tok/s)\n", done,
                    prompts.size(), p.id.c_str(), prefix_idx, start_pos + 1u, tail_len, dec_len, sec,
                    sec > 0 ? dec_len / sec : 0.0);
        std::fflush(stdout);
        return io_ok;
    };
    uint32_t num_prefixes = 0;
    bool ok = true;
    for (size_t g = 0; g < members.size() && ok; ++g) {
        const Prompt& first = prompts[group_first[g]];
        std::vector<qwen4::TraceContextRow> rows;
        eng.clear_prefix_cache();  // keep exactly one live prefix
        if (!eng.capture_prefix_trace(first.prefix_ids.data(), first.prefix_ids.size(), &rows, &err)) {
            std::fprintf(stderr, "prefix %s: capture_prefix_trace failed: %s\n", first.prefix_id.c_str(), err.c_str());
            ok = false;
            break;
        }
        const uint32_t rl = static_cast<uint32_t>(rows.size());
        io_ok = io_ok && put(fp, rl);
        for (const auto& r : rows) io_ok = io_ok && put_ctx(fp, r);
        ++num_prefixes;
        for (size_t i : members[g]) {
            if (!run_seq(prompts[i], static_cast<int32_t>(g))) { ok = false; break; }
        }
    }
    for (size_t i = 0; i < alone.size() && ok; ++i) ok = run_seq(prompts[alone[i]], -1);
    io_ok = (std::fclose(fp) == 0) && io_ok;
    io_ok = (std::fclose(fs) == 0) && io_ok;
    if (!ok || !io_ok) {
        std::remove(pfx_path.c_str());
        std::remove(seq_path.c_str());
        if (ok) std::fprintf(stderr, "I/O error writing temp files for %s\n", out_path.c_str());
        return 1;
    }
    FILE* fo = std::fopen(out_path.c_str(), "wb");
    if (!fo) {
        std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
        return 1;
    }
    const char magic[4] = {'Q', '4', 'M', '2'};
    const uint32_t version = 1;
    bool fok = put_n(fo, magic, 4) && put(fo, version) && put(fo, num_prefixes) && put(fo, num_seqs);
    fok = fok && append_file(fo, pfx_path) && append_file(fo, seq_path);
    fok = (std::fclose(fo) == 0) && fok;
    std::remove(pfx_path.c_str());
    std::remove(seq_path.c_str());
    if (!fok) {
        std::fprintf(stderr, "I/O error writing %s\n", out_path.c_str());
        return 1;
    }
    const double all_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    std::printf("wrote %s (Q4M2): %u prefixes, %u seqs, %llu decode rows (%.1f s)\n", out_path.c_str(), num_prefixes,
                num_seqs, static_cast<unsigned long long>(total_dec), all_sec);
    if (run_diag)
        std::printf("MTP acceptance: d1=%.4f (%llu) d2=%.4f (%llu) d3=%.4f (%llu)\n", n1 ? double(d1) / n1 : 0.0,
                    static_cast<unsigned long long>(n1), n2 ? double(d2) / n2 : 0.0,
                    static_cast<unsigned long long>(n2), n3 ? double(d3) / n3 : 0.0,
                    static_cast<unsigned long long>(n3));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string prompts_path, out_path, golden_path;
        std::string model_dir = qwen4::test_model_dir();
        uint32_t max_seq = 2048, golden_steps = 8;
        uint64_t seed = 318;
        std::string format = "q4mt";
        bool run_diag = true;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const bool more = i + 1 < argc;
            if (a == "--help" || a == "-h") {
                usage();
                return 0;
            } else if (a == "--prompts" && more) {
                prompts_path = argv[++i];
            } else if (a == "--out" && more) {
                out_path = argv[++i];
            } else if (a == "--golden" && more) {
                golden_path = argv[++i];
            } else if (a == "--model" && more) {
                model_dir = argv[++i];
            } else if (a == "--max-seq" && more) {
                max_seq = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            } else if (a == "--golden-steps" && more) {
                golden_steps = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            } else if (a == "--seed" && more) {
                seed = std::strtoull(argv[++i], nullptr, 10);
            } else if (a == "--mtp-override" && more) {
                ::setenv("QWEN4_MTP_OVERRIDE", argv[++i], 1);
            } else if (a == "--format" && more) {
                format = argv[++i];
            } else if (a == "--no-diag") {
                run_diag = false;
            } else {
                std::fprintf(stderr, "unknown/incomplete argument: %s\n", a.c_str());
                usage();
                return 2;
            }
        }
        if (format != "q4mt" && format != "q4m2") {
            std::fprintf(stderr, "--format must be q4mt or q4m2\n");
            return 2;
        }
        if (prompts_path.empty() || out_path.empty()) {
            usage();
            return 2;
        }
        if (max_seq == 0 || max_seq % 4 != 0) {
            std::fprintf(stderr, "--max-seq must be a positive multiple of 4\n");
            return 2;
        }

        // ---- read prompts ----
        // (Prompt is defined at namespace scope above)
        std::vector<Prompt> prompts;
        {
            std::ifstream in(prompts_path);
            if (!in) {
                std::fprintf(stderr, "cannot open %s\n", prompts_path.c_str());
                return 1;
            }
            std::string line;
            size_t ln = 0;
            while (std::getline(in, line)) {
                ++ln;
                if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
                try {
                    const jm::Value v = jm::parse(line);
                    Prompt p;
                    if (const jm::Value* id = v.find("id")) p.id = id->is_string() ? id->as_str() : std::to_string(id->as_int());
                    else p.id = std::to_string(prompts.size());
                    if (const jm::Value* pid = v.find("prefix_id"))
                        if (pid->is_string()) p.prefix_id = pid->as_str();
                    if (const jm::Value* a = v.find("prompt_ids"))
                        for (const jm::Value& t : a->arr) p.ids.push_back(static_cast<int32_t>(t.as_int()));
                    std::vector<int32_t> pre, suf;
                    if (const jm::Value* a = v.find("prefix_ids"))
                        for (const jm::Value& t : a->arr) pre.push_back(static_cast<int32_t>(t.as_int()));
                    if (const jm::Value* a = v.find("suffix_ids"))
                        for (const jm::Value& t : a->arr) suf.push_back(static_cast<int32_t>(t.as_int()));
                    if (const jm::Value* mn = v.find("max_new")) p.max_new = static_cast<uint32_t>(mn->as_int());
                    if (!p.prefix_id.empty() && !pre.empty() && !suf.empty()) {
                        p.prefix_ids = std::move(pre);
                        p.ids = std::move(suf);
                    } else {
                        p.prefix_id.clear();
                        if (p.ids.empty()) {  // no prompt_ids: allow prefix_ids + suffix_ids as a plain prompt
                            p.ids = std::move(pre);
                            p.ids.insert(p.ids.end(), suf.begin(), suf.end());
                        }
                    }
                    if (p.ids.empty()) {
                        std::fprintf(stderr, "[warn] %s:%zu empty prompt_ids, skipped\n", prompts_path.c_str(), ln);
                        continue;
                    }
                    prompts.push_back(std::move(p));
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "%s:%zu: %s\n", prompts_path.c_str(), ln, ex.what());
                    return 1;
                }
            }
        }
        if (prompts.empty()) {
            std::fprintf(stderr, "no prompts in %s\n", prompts_path.c_str());
            return 1;
        }

        std::string err;
        qwen4::Qwen4Engine eng;
        if (!eng.init(model_dir, std::string(QWEN4_SHADERS_DIR), max_seq, &err)) {
            std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
            return 1;
        }

        qwen4::SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_p = 0.95f;
        sp.top_k = 20;
        sp.seed = seed;
        sp.has_seed = true;
        std::mt19937_64 rng(seed);
        std::vector<qwen4::TraceGolden> golden;

        if (format == "q4m2") {
            if (!golden_path.empty()) {
                // Golden parity (Q4MG, fp16) on the first standalone prompt (else the first prompt), full ids.
                size_t gi = 0;
                for (size_t i = 0; i < prompts.size(); ++i)
                    if (prompts[i].prefix_id.empty()) { gi = i; break; }
                std::vector<int32_t> full = prompts[gi].prefix_ids;
                full.insert(full.end(), prompts[gi].ids.begin(), prompts[gi].ids.end());
                std::vector<qwen4::TraceStep> tmp;
                std::mt19937_64 grng(seed);
                if (!eng.dump_trace_sequence(full.data(), full.size(), golden_steps, sp, grng, &tmp, &golden,
                                             golden_steps, &err, false)) {
                    std::fprintf(stderr, "golden capture failed: %s\n", err.c_str());
                    return 1;
                }
            }
            const int rc = run_q4m2(eng, prompts, out_path, sp, rng, run_diag);
            if (rc != 0) return rc;
            if (!golden_path.empty() && !write_golden(golden_path, golden)) return 1;
            return 0;
        }

        FILE* fo = std::fopen(out_path.c_str(), "wb");
        if (!fo) {
            std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
            return 1;
        }
        const char magic[4] = {'Q', '4', 'M', 'T'};
        const uint32_t version = 1;
        uint32_t num_seqs = 0;
        bool io_ok = put_n(fo, magic, 4) && put(fo, version) && put(fo, num_seqs);

        uint64_t total_steps = 0, n1 = 0, n2 = 0, n3 = 0, c1 = 0, c2 = 0, c3 = 0;
        const auto t_all = std::chrono::steady_clock::now();
        for (size_t pi = 0; pi < prompts.size() && io_ok; ++pi) {
            const Prompt& p = prompts[pi];
            std::vector<qwen4::TraceStep> steps;
            const auto t0 = std::chrono::steady_clock::now();
            const bool want_golden = !golden_path.empty() && golden.empty();
            std::vector<int32_t> full = p.prefix_ids;  // q4mt has no prefix concept: concatenate prefix + suffix
            full.insert(full.end(), p.ids.begin(), p.ids.end());
            const std::vector<int32_t>& ids = p.prefix_ids.empty() ? p.ids : full;
            if (!eng.dump_trace_sequence(ids.data(), ids.size(), p.max_new, sp, rng, &steps,
                                         want_golden ? &golden : nullptr, golden_steps, &err, run_diag)) {
                std::fprintf(stderr, "prompt %s: dump_trace_sequence failed: %s\n", p.id.c_str(), err.c_str());
                std::fclose(fo);
                return 1;
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const uint32_t seq_len = static_cast<uint32_t>(steps.size());
            const uint32_t start_pos = static_cast<uint32_t>(ids.size()) - 1u;
            const uint32_t prompt_len = static_cast<uint32_t>(ids.size());
            io_ok = put(fo, seq_len) && put(fo, start_pos) && put(fo, prompt_len) &&
                    put_n(fo, ids.data(), ids.size());
            for (const qwen4::TraceStep& s : steps) {
                io_ok = io_ok && put(fo, s.pos) && put(fo, s.tok_in) && put(fo, s.next_tok) &&
                        put_n(fo, s.h_main, 8192) && put_n(fo, s.top32_ids, 32) && put_n(fo, s.top32_logits, 32);
            }
            ++num_seqs;
            // Per-depth acceptance: draft[k] must equal tok_{t+k+1} (= steps[t+k].next_tok), prefix-conditional.
            // Skip prompt context rows (top32_ids[0] < 0). Skipped entirely with --no-diag (drafts not computed).
            uint64_t l1 = 0, l2 = 0, l3 = 0, m1 = 0, m2 = 0, m3 = 0;
            for (size_t t = 0; t < steps.size() && run_diag; ++t) {
                if (steps[t].top32_ids[0] < 0) continue;
                bool ok = steps[t].draft[0] == steps[t].next_tok;
                ++m1;
                l1 += ok;
                if (t + 1 < steps.size() && steps[t + 1].top32_ids[0] >= 0) {
                    ok = ok && steps[t].draft[1] == steps[t + 1].next_tok;
                    ++m2;
                    l2 += ok;
                    if (t + 2 < steps.size() && steps[t + 2].top32_ids[0] >= 0) {
                        ok = ok && steps[t].draft[2] == steps[t + 2].next_tok;
                        ++m3;
                        l3 += ok;
                    }
                }
            }
            total_steps += steps.size();
            n1 += m1; n2 += m2; n3 += m3; c1 += l1; c2 += l2; c3 += l3;
            std::printf("[%zu/%zu] id=%s prompt_len=%u steps=%u %.1fs (%.1f tok/s) d1=%.3f d2=%.3f d3=%.3f\n", pi + 1,
                        prompts.size(), p.id.c_str(), prompt_len, seq_len, sec, sec > 0 ? seq_len / sec : 0.0,
                        m1 ? double(l1) / m1 : 0.0, m2 ? double(l2) / m2 : 0.0, m3 ? double(l3) / m3 : 0.0);
            std::fflush(stdout);
        }
        // patch num_seqs
        io_ok = io_ok && std::fseek(fo, 8, SEEK_SET) == 0 && put(fo, num_seqs);
        io_ok = (std::fclose(fo) == 0) && io_ok;
        if (!io_ok) {
            std::fprintf(stderr, "I/O error writing %s\n", out_path.c_str());
            return 1;
        }

        if (!golden_path.empty()) {
            if (!write_golden(golden_path, golden)) return 1;
        }

        const double all_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
        std::printf("wrote %s: %u seqs, %llu records x %zu B (%.1f s)\n", out_path.c_str(), num_seqs,
                    static_cast<unsigned long long>(total_steps), kRecordBytes, all_sec);
        if (run_diag)
            std::printf("MTP acceptance (greedy chain vs sampled trunk tokens): d1=%.4f (%llu) d2=%.4f (%llu) d3=%.4f (%llu)\n",
                        n1 ? double(c1) / n1 : 0.0, static_cast<unsigned long long>(n1), n2 ? double(c2) / n2 : 0.0,
                        static_cast<unsigned long long>(n2), n3 ? double(c3) / n3 : 0.0,
                        static_cast<unsigned long long>(n3));
        return 0;
    }
}
