// server.mm - Minimal loopback 127.0.0.1-only OpenAI-compatible HTTP server (/health, /v1/models, /v1/chat/completions).
#import <Foundation/Foundation.h>

#include "server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "batch_quorum.h"
#include "engine.h"
#include "json_mini.h"
#include "think_guard.h"
#include "sampler.h"
#include "tokenizer.h"

namespace qwen4 {

namespace {

volatile sig_atomic_t g_stop_requested = 0;

void handle_signal(int) { g_stop_requested = 1; }

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim_ascii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

void append_json_escaped(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void append_json_value(std::string& out, const jm::Value& v) {
    switch (v.type) {
        case jm::Value::Null: out.append("null"); break;
        case jm::Value::Bool: out.append(v.b ? "true" : "false"); break;
        case jm::Value::Int: out.append(std::to_string(v.i)); break;
        case jm::Value::Double: {
            std::ostringstream oss;
            oss << v.d;
            out.append(oss.str());
            break;
        }
        case jm::Value::String: append_json_escaped(out, v.s); break;
        case jm::Value::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                append_json_value(out, v.arr[i]);
            }
            out.push_back(']');
            break;
        case jm::Value::Object:
            out.push_back('{');
            for (size_t i = 0; i < v.keys.size(); ++i) {
                if (i > 0) out.push_back(',');
                append_json_escaped(out, v.keys[i]);
                out.push_back(':');
                append_json_value(out, v.vals[i]);
            }
            out.push_back('}');
            break;
    }
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_all(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

void send_json_response(int fd, int status, const char* reason, const std::string& json_body) {
    char hdr[256];
    const int n = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        status, reason, json_body.size());
    if (n > 0) {
        (void)send_all(fd, hdr, static_cast<size_t>(n));
        (void)send_all(fd, json_body);
    }
}

void send_error_json(int fd, int status, const char* reason, const std::string& msg) {
    std::string body = "{\"error\":{\"message\":";
    append_json_escaped(body, msg);
    body.append(",\"type\":\"invalid_request_error\"}}");
    send_json_response(fd, status, reason, body);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

bool read_http_request(int fd, HttpRequest* req, int* err_status, std::string* err_msg) {
    constexpr size_t kMaxHeaderBytes = 64u * 1024u;
    constexpr size_t kMaxBodyBytes = 16u * 1024u * 1024u;
    std::string raw;
    char tmp[8192];
    size_t hdr_end = std::string::npos;

    for (;;) {
        const size_t pos = raw.find("\r\n\r\n");
        if (pos != std::string::npos) {
            hdr_end = pos;
            break;
        }
        if (raw.size() > kMaxHeaderBytes) {
            *err_status = 431;
            *err_msg = "HTTP headers too large";
            return false;
        }
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            *err_status = 400;
            *err_msg = "socket read error";
            return false;
        }
        if (n == 0) {
            *err_status = 400;
            *err_msg = "unexpected EOF in request headers";
            return false;
        }
        raw.append(tmp, static_cast<size_t>(n));
    }

    const std::string hdr_block = raw.substr(0, hdr_end);
    std::string already_body = raw.substr(hdr_end + 4);

    std::istringstream hss(hdr_block);
    std::string req_line;
    if (!std::getline(hss, req_line)) {
        *err_status = 400;
        *err_msg = "missing request line";
        return false;
    }
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
    std::istringstream rls(req_line);
    std::string http_ver;
    if (!(rls >> req->method >> req->path >> http_ver)) {
        *err_status = 400;
        *err_msg = "malformed HTTP request line";
        return false;
    }
    const size_t qm = req->path.find('?');
    if (qm != std::string::npos) req->path.resize(qm);

    size_t content_len = 0;
    std::string line;
    while (std::getline(hss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const size_t col = line.find(':');
        if (col == std::string::npos) continue;
        std::string key = to_lower_ascii(trim_ascii(line.substr(0, col)));
        std::string val = trim_ascii(line.substr(col + 1));
        req->headers[key] = val;
        if (key == "content-length") {
            char* endp = nullptr;
            unsigned long long cl = std::strtoull(val.c_str(), &endp, 10);
            if (endp == val.c_str() || cl > kMaxBodyBytes) {
                *err_status = 413;
                *err_msg = "Content-Length invalid or > 16 MiB";
                return false;
            }
            content_len = static_cast<size_t>(cl);
        }
    }

    req->body.reserve(content_len);
    req->body.swap(already_body);
    while (req->body.size() < content_len) {
        const size_t need = std::min(sizeof(tmp), content_len - req->body.size());
        ssize_t n = ::recv(fd, tmp, need, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            *err_status = 400;
            *err_msg = "socket read error in body";
            return false;
        }
        if (n == 0) {
            *err_status = 400;
            *err_msg = "unexpected EOF in request body";
            return false;
        }
        req->body.append(tmp, static_cast<size_t>(n));
    }
    if (req->body.size() > content_len) req->body.resize(content_len);
    return true;
}

std::string build_sse_chunk(const std::string& model_id, const char* role_or_null, const std::string* reasoning_delta,
                            const std::string* content_delta, const char* finish_reason_or_null,
                            const std::string* usage_json_or_null) {
    std::string s = "data: {\"id\":\"chatcmpl-q4\",\"object\":\"chat.completion.chunk\",\"model\":";
    append_json_escaped(s, model_id);
    if (finish_reason_or_null && !role_or_null && !reasoning_delta && !content_delta && usage_json_or_null) {
        // Usage-only trailing chunk or combined final chunk
        s.append(",\"choices\":[]");
    } else {
        s.append(",\"choices\":[{\"index\":0,\"delta\":{");
        bool first = true;
        if (role_or_null) {
            s.append("\"role\":");
            append_json_escaped(s, role_or_null);
            first = false;
        }
        if (reasoning_delta && !reasoning_delta->empty()) {
            if (!first) s.push_back(',');
            s.append("\"reasoning_content\":");
            append_json_escaped(s, *reasoning_delta);
            first = false;
        }
        if (content_delta && !content_delta->empty()) {
            if (!first) s.push_back(',');
            s.append("\"content\":");
            append_json_escaped(s, *content_delta);
            first = false;
        }
        s.append("},\"finish_reason\":");
        if (finish_reason_or_null) {
            append_json_escaped(s, finish_reason_or_null);
        } else {
            s.append("null");
        }
        s.append("}]");
    }
    if (usage_json_or_null) {
        s.append(",\"usage\":");
        s.append(*usage_json_or_null);
    }
    s.append("}\n\n");
    return s;
}

std::string build_usage_json(size_t prompt_tokens, uint32_t completion_tokens, size_t cached_tokens,
                             uint32_t reasoning_tokens, double prefill_tok_s, double decode_tok_s, double ttft_s,
                             double first_visible_s, bool has_first_visible, uint32_t drafts_proposed,
                             uint32_t drafts_accepted, uint32_t mtp_rounds, const char* cache_src,
                             double disk_restore_ms, bool budgeted, bool think_budget_forced) {
    char buf[1024];
    const char* budget_stats = "";
    if (budgeted) {
        budget_stats = think_budget_forced ? ",\"think_budget_forced\":true" : ",\"think_budget_forced\":false";
    }
    std::string vis_str = "null";
    if (has_first_visible) {
        char vb[64];
        std::snprintf(vb, sizeof(vb), "%.6f", first_visible_s);
        vis_str = vb;
    }
    std::snprintf(
        buf, sizeof(buf),
        "{\"prompt_tokens\":%zu,\"completion_tokens\":%u,\"total_tokens\":%zu,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%zu},"
        "\"completion_tokens_details\":{\"reasoning_tokens\":%u},"
        "\"prompt_tokens_per_second\":%.3f,"
        "\"generation_tokens_per_second\":%.3f,"
        "\"time_to_first_token\":%.6f,"
        "\"time_to_first_visible_token\":%s,"
        "\"mtp_drafts_proposed\":%u,"
        "\"mtp_drafts_accepted\":%u,"
        "\"mtp_rounds\":%u,"
        "\"prefix_cache_source\":\"%s\","
        "\"prefix_disk_restore_ms\":%.3f%s}",
        prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, cached_tokens, reasoning_tokens,
        prefill_tok_s, decode_tok_s, ttft_s, vis_str.c_str(), drafts_proposed, drafts_accepted, mtp_rounds,
        cache_src, disk_restore_ms, budget_stats);
    return std::string(buf);
}

bool has_non_ws(const std::string& s) {
    for (unsigned char c : s) {
        if (!std::isspace(c)) return true;
    }
    return false;
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Finds the JSON-schema property for (function, parameter) in an OpenAI `tools` array.
const jm::Value* find_tool_param_schema(const jm::Value* tools_v, const std::string& fn_name,
                                        const std::string& param_name) {
    if (!tools_v || !tools_v->is_array()) return nullptr;
    for (const jm::Value& t : tools_v->arr) {
        if (!t.is_object()) continue;
        const jm::Value* fn = t.find("function");
        const jm::Value& spec = (fn && fn->is_object()) ? *fn : t;
        const jm::Value* nm = spec.find("name");
        if (!nm || !nm->is_string() || nm->s != fn_name) continue;
        const jm::Value* params = spec.find("parameters");
        if (!params || !params->is_object()) return nullptr;
        const jm::Value* props = params->find("properties");
        if (!props || !props->is_object()) return nullptr;
        return props->find(param_name);
    }
    return nullptr;
}

// Declared JSON Schema type (first non-null entry if "type" is an array), or "".
std::string param_declared_type(const jm::Value* prop_v) {
    if (!prop_v || !prop_v->is_object()) return "";
    const jm::Value* ty = prop_v->find("type");
    if (!ty) return "";
    if (ty->is_string()) return ty->s;
    if (ty->is_array()) {
        for (const jm::Value& e : ty->arr)
            if (e.is_string() && e.s != "null") return e.s;
    }
    return "";
}

// Parses the Qwen4 body between <tool_call> and </tool_call>:
//   \n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n
bool parse_qwen4_tool_call(const std::string& inner, const jm::Value* tools_v, std::string* out_name,
                           std::string* out_args_json) {
    const std::string fopen = "<function=";
    size_t fp = inner.find(fopen);
    if (fp == std::string::npos) return false;
    size_t name_start = fp + fopen.size();
    size_t name_end = inner.find('>', name_start);
    if (name_end == std::string::npos) return false;
    const std::string name = trim_ascii(inner.substr(name_start, name_end - name_start));
    if (name.empty()) return false;
    size_t fclose = inner.rfind("</function>");
    if (fclose == std::string::npos || fclose < name_end) return false;
    const std::string body = inner.substr(name_end + 1, fclose - (name_end + 1));

    std::string args = "{";
    bool first = true;
    size_t pos = 0;
    const std::string popen = "<parameter=";
    const std::string pclose = "</parameter>";
    while (true) {
        size_t ps = body.find(popen, pos);
        if (ps == std::string::npos) break;
        size_t key_start = ps + popen.size();
        size_t key_end = body.find('>', key_start);
        if (key_end == std::string::npos) return false;
        const std::string key = body.substr(key_start, key_end - key_start);
        size_t val_start = key_end + 1;
        if (val_start < body.size() && body[val_start] == '\r') ++val_start;
        if (val_start < body.size() && body[val_start] == '\n') ++val_start;
        size_t pe = body.find(pclose, val_start);
        if (pe == std::string::npos) return false;
        size_t val_end = pe;
        if (val_end > val_start && body[val_end - 1] == '\n') --val_end;
        if (val_end > val_start && body[val_end - 1] == '\r') --val_end;
        const std::string val = body.substr(val_start, val_end - val_start);
        if (!first) args.push_back(',');
        first = false;
        append_json_escaped(args, key);
        args.push_back(':');
        const std::string ptype = param_declared_type(find_tool_param_schema(tools_v, name, key));
        const std::string vtrim = trim_ascii(val);
        const std::string vlow = to_lower_ascii(vtrim);
        if (ptype == "string") {
            append_json_escaped(args, val);  // schema says string: never coerce
        } else if (ptype == "boolean" && (vlow == "true" || vlow == "false")) {
            args.append(vlow);
        } else if ((ptype == "null" || ptype.empty()) && (vlow == "none" || vlow == "null") &&
                   (ptype == "null" || vtrim == "None")) {
            args.append("null");
        } else if (ptype.empty() && (vtrim == "True" || vtrim == "False")) {
            args.append(vlow);
        } else {
            try {
                jm::Value pv = jm::parse(val);
                append_json_value(args, pv);
            } catch (const std::exception&) {
                append_json_escaped(args, val);
            }
        }
        pos = pe + pclose.size();
    }
    args.push_back('}');
    *out_name = name;
    *out_args_json = args;
    return true;
}

std::string build_sse_tool_call_chunk(const std::string& model_id, size_t index, const ParsedToolCall& tc) {
    std::string s = "data: {\"id\":\"chatcmpl-q4\",\"object\":\"chat.completion.chunk\",\"model\":";
    append_json_escaped(s, model_id);
    s.append(",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" + std::to_string(index) + ",\"id\":");
    append_json_escaped(s, tc.id);
    s.append(",\"type\":\"function\",\"function\":{\"name\":");
    append_json_escaped(s, tc.name);
    s.append(",\"arguments\":");
    append_json_escaped(s, tc.arguments_json);  // OpenAI: arguments is a JSON-encoded string
    s.append("}}]},\"finish_reason\":null}]}\n\n");
    return s;
}

using RequestClock = std::chrono::steady_clock;
constexpr uint32_t kServingBatchLanes = 8, kServingBatchMaxSeq = 8192;

struct BatchChoice {
    std::mt19937_64 rng;
    bool in_think = false, in_tool_call = false;
    Utf8StreamDecoder think_utf8, vis_utf8, tool_utf8;
    std::string reasoning_text, visible_text, tool_buf;
    std::vector<ParsedToolCall> tool_calls;
    std::vector<int32_t> token_ids;
    ThinkBudget budget{};
    LaneConfidence conf{};
    uint32_t completion_tokens = 0, reasoning_tokens = 0;
    const char* finish_reason = "length";

    void emit(int32_t tok, const TiktokenDecoder& decoder, bool budgeted, bool return_ids,
              const jm::Value* tools, const std::string& call_prefix) {
        if (return_ids) token_ids.push_back(tok);  // EOS is handled before emit().
        ++completion_tokens;
        if (budgeted) budget.observe(tok);
        if (tok == TiktokenDecoder::kThinkCloseId) {
            ++reasoning_tokens;
            if (in_think) reasoning_text.append(think_utf8.flush());
            in_think = false;
        } else if (budgeted && !in_tool_call && tok == TiktokenDecoder::kThinkOpenId) {
            visible_text.append(vis_utf8.flush());
            ++reasoning_tokens;
            in_think = true;
        } else if (in_think) {
            ++reasoning_tokens;
            reasoning_text.append(think_utf8.push(decoder.token_bytes(tok)));
        } else if (in_tool_call) {
            if (tok == TiktokenDecoder::kToolCallCloseId) {
                tool_buf.append(tool_utf8.flush());
                in_tool_call = false;
                std::string name, args;
                if (parse_qwen4_tool_call(tool_buf, tools, &name, &args)) {
                    tool_calls.push_back({call_prefix + std::to_string(tool_calls.size()), std::move(name),
                                          std::move(args)});
                } else {
                    visible_text.append("<tool_call>" + tool_buf + "</tool_call>");
                }
                tool_buf.clear();
            } else {
                tool_buf.append(tool_utf8.push(decoder.token_bytes(tok)));
            }
        } else if (tok == TiktokenDecoder::kToolCallOpenId) {
            visible_text.append(vis_utf8.flush());
            in_tool_call = true;
            tool_utf8.reset();
        } else {
            visible_text.append(vis_utf8.push(decoder.token_bytes(tok)));
        }
    }

    void flush() {
        if (in_tool_call) {
            visible_text.append("<tool_call>" + tool_buf + tool_utf8.flush());
            tool_buf.clear();
            in_tool_call = false;
        }
        reasoning_text.append(think_utf8.flush());
        visible_text.append(vis_utf8.flush());
    }
};

void append_token_ids(std::string& out, const std::vector<int32_t>& ids) {
    out.push_back('[');
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) out.push_back(',');
        out.append(std::to_string(ids[i]));
    }
    out.push_back(']');
}

bool generate_batch_response(Qwen4Engine& engine, const TiktokenDecoder& decoder,
                             const std::vector<int32_t>& prompt_ids, uint32_t n, uint32_t max_tokens,
                             bool starts_in_think, SamplingParams sp, const GenParams& params,
                             QuorumMode quorum_mode, uint32_t quorum_min_agree, bool return_ids,
                             const jm::Value* tools, const std::string& model_id, uint64_t req_seq,
                             RequestClock::time_point t_req0, std::string& response, std::string& err) {
    const bool budgeted = params.enabled();
    if (budgeted) {
        // Match prompt_in_think() from the single-stream budget path, without touching its token history.
        const auto mark = std::find_if(prompt_ids.rbegin(), prompt_ids.rend(), [](int32_t tok) {
            return tok == TiktokenDecoder::kThinkOpenId || tok == TiktokenDecoder::kThinkCloseId;
        });
        starts_in_think = mark != prompt_ids.rend() && *mark == TiktokenDecoder::kThinkOpenId;
    }
    const uint32_t reserve = ThinkBudget::effective_reserve(max_tokens, params.think_budget_reserve);
    const uint32_t cap = static_cast<uint32_t>(std::max(0, params.max_thinking_tokens));
    const uint32_t loop_min = static_cast<uint32_t>(std::max(0, params.think_loop_min_tokens));
    const uint32_t loop_rep = (loop_min > 0 && params.think_loop_repeat_12gram > 1)
                                  ? static_cast<uint32_t>(params.think_loop_repeat_12gram)
                                  : 0u;
    const uint32_t loop_win = ThinkBudget::resolve_window(params.think_loop_window);
    const uint32_t loop_span = ThinkBudget::resolve_min_span(params.think_loop_min_span);
    // The batch distribution is restricted to the GPU's top 32, even with no requested top_k.
    sp.top_k = sp.top_k > 0 ? std::min(sp.top_k, static_cast<int32_t>(kTop32)) : kTop32;
    const uint64_t seed = sp.has_seed ? sp.seed : std::random_device{}();
    std::vector<BatchChoice> choices(n);
    std::vector<std::string> call_prefixes(n);
    std::vector<uint32_t> active_lanes;
    std::vector<int32_t> tokens;
    active_lanes.reserve(n);
    tokens.reserve(n);
    for (uint32_t lane = 0; lane < n; ++lane) {
        choices[lane].rng.seed(seed + lane);
        choices[lane].in_think = starts_in_think;
        choices[lane].budget = ThinkBudget{starts_in_think, cap, reserve, loop_min, loop_rep, loop_win, loop_span,
                                           TiktokenDecoder::kThinkOpenId, TiktokenDecoder::kThinkCloseId};
        call_prefixes[lane] = "call_q4_" + std::to_string(req_seq) + "_" + std::to_string(lane) + "_";
        active_lanes.push_back(lane);
    }

    QuorumState quorum{quorum_mode, n, quorum_min_agree};
    uint32_t quorum_lanes_cancelled = 0;

    std::vector<TopKItem> top32;
    const auto t_prefill = RequestClock::now();
    if (!engine.prefill_batch_slot_topk(0, prompt_ids, top32, &err)) return false;
    const double prefill_s = std::chrono::duration<double>(RequestClock::now() - t_prefill).count();
    for (uint32_t lane = 1; lane < n; ++lane) {
        if (!engine.copy_batch_slot(0, lane, &err)) return false;
    }

    auto t_decode = RequestClock::now();
    uint32_t decode_tokens = 0;
    double ttft_s = 0.0, first_visible_s = 0.0;
    bool forced_close = false, has_first_visible = false;
    auto note_visible = [&](const BatchChoice& choice) {
        if (!has_first_visible && (!choice.tool_calls.empty() || has_non_ws(choice.visible_text))) {
            has_first_visible = true;
            first_visible_s = std::chrono::duration<double>(RequestClock::now() - t_req0).count();
        }
    };
    bool first = true;
    do {
        tokens.clear();
        for (size_t row = 0; row < active_lanes.size(); ++row) {
            const uint32_t lane = active_lanes[row];
            BatchChoice& choice = choices[lane];
            const uint32_t remaining = max_tokens - choice.completion_tokens;
            int32_t tok;
            if (!first && budgeted && choice.budget.due(remaining)) {
                tok = TiktokenDecoder::kThinkCloseId;
                forced_close = true;
            } else {
                const auto* items = top32.data() + (first ? 0 : row * kTop32);
                float sampled_prob = 1.0f;
                if (sp.temperature > 0.0f) {
                    const auto dist = build_sparse_distribution(items, kTop32, sp, engine.vocab_size());
                    const auto drawn = sample_sparse(dist, choice.rng);
                    tok = drawn.first;
                    sampled_prob = drawn.second;
                } else {
                    tok = items[0].idx == UINT32_MAX ? 0 : static_cast<int32_t>(items[0].idx);
                }
                if (!Qwen4Engine::is_eos_token(tok)) {
                    choice.conf.observe(items, kTop32, sp.temperature, sampled_prob);
                }
            }
            if (Qwen4Engine::is_eos_token(tok)) {
                if (return_ids) choice.token_ids.push_back(tok);
                choice.finish_reason = choice.tool_calls.empty() ? "stop" : "tool_calls";
                choice.visible_text.append(choice.vis_utf8.flush());
                quorum.record_finished_lane(choice.tool_calls.empty() && !choice.in_think, choice.visible_text);
                continue;
            }
            if (!first) ++decode_tokens;
            choice.emit(tok, decoder, budgeted, return_ids, tools, call_prefixes[lane]);
            note_visible(choice);
            if (remaining > 1) {
                // Compact in place: the write cursor never passes the current row.
                active_lanes[tokens.size()] = lane;
                tokens.push_back(tok);
            } else {
                quorum.record_finished_lane(false, "");
            }
        }
        active_lanes.resize(tokens.size());
        if (first) {
            t_decode = RequestClock::now();
            ttft_s = std::chrono::duration<double>(t_decode - t_req0).count();
            first = false;
        }
        if (active_lanes.empty()) break;
        if (quorum.check_irreversible(static_cast<uint32_t>(active_lanes.size()))) {
            quorum_lanes_cancelled = static_cast<uint32_t>(active_lanes.size());
            for (uint32_t lane : active_lanes) {
                choices[lane].finish_reason = "quorum_stop";
            }
            active_lanes.clear();
            break;
        }
        if (!engine.decode_batch_step_topk(active_lanes, tokens, top32, &err)) return false;
    } while (true);
    const double decode_s = std::chrono::duration<double>(RequestClock::now() - t_decode).count();

    response = "{\"id\":\"chatcmpl-q4\",\"object\":\"chat.completion\",\"model\":";
    append_json_escaped(response, model_id);
    response.append(",\"choices\":[");
    uint32_t completion_tokens = 0, reasoning_tokens = 0;
    for (uint32_t lane = 0; lane < n; ++lane) {
        auto& choice = choices[lane];
        choice.flush();
        note_visible(choice);
        completion_tokens += choice.completion_tokens;
        reasoning_tokens += choice.reasoning_tokens;
        if (lane) response.push_back(',');
        response.append("{\"index\":" + std::to_string(lane) + ",\"message\":{\"role\":\"assistant\",\"content\":");
        if (choice.visible_text.empty() && !choice.tool_calls.empty()) response.append("null");
        else append_json_escaped(response, choice.visible_text);
        if (!choice.tool_calls.empty()) {
            response.append(",\"tool_calls\":[");
            for (size_t i = 0; i < choice.tool_calls.size(); ++i) {
                if (i) response.push_back(',');
                const auto& tc = choice.tool_calls[i];
                response.append("{\"id\":");
                append_json_escaped(response, tc.id);
                response.append(",\"type\":\"function\",\"function\":{\"name\":");
                append_json_escaped(response, tc.name);
                response.append(",\"arguments\":");
                append_json_escaped(response, tc.arguments_json);
                response.append("}}");
            }
            response.push_back(']');
        }
        if (!choice.reasoning_text.empty()) {
            response.append(",\"reasoning_content\":");
            append_json_escaped(response, choice.reasoning_text);
        }
        response.append("},\"finish_reason\":");
        append_json_escaped(response, choice.finish_reason);
        {
            char cbuf[256];
            std::snprintf(cbuf, sizeof(cbuf),
                          ",\"confidence\":{\"conf_mean\":%.4f,\"conf_min_win64\":%.4f,\"conf_min_win256\":%.4f,"
                          "\"conf_tail128\":%.4f,\"sampled_prob_mean\":%.4f,\"n_conf_tokens\":%u}",
                          choice.conf.conf_mean(), choice.conf.conf_min_win64(), choice.conf.conf_min_win256(),
                          choice.conf.conf_tail128(), choice.conf.sampled_prob_mean(), choice.conf.n_tokens);
            response.append(cbuf);
        }
        response.push_back('}');
    }
    response.append("],\"usage\":");
    response.append(build_usage_json(prompt_ids.size(), completion_tokens, 0, reasoning_tokens,
                                     prefill_s > 0.0 ? prompt_ids.size() / prefill_s : 0.0,
                                     decode_tokens > 0 && decode_s > 0.0 ? decode_tokens / decode_s : 0.0, ttft_s,
                                     first_visible_s, has_first_visible, 0, 0, 0, "none", 0.0,
                                     budgeted, forced_close));
    response.pop_back();  // Extend the usage object without changing the single-choice schema.
    response.append(",\"batched_n\":" + std::to_string(n));
    if (quorum.enabled()) {
        response.append(",\"quorum_stopped\":");
        response.append(quorum.triggered ? "true" : "false");
        response.append(",\"quorum_lanes_cancelled\":" + std::to_string(quorum_lanes_cancelled));
        if (quorum.triggered) {
            response.append(",\"quorum_winner\":");
            append_json_escaped(response, quorum.winner);
            response.append(",\"quorum_votes\":" + std::to_string(quorum.winner_votes));
        }
    }
    response.push_back('}');
    if (return_ids) {
        response.append(",\"prompt_token_ids\":");
        append_token_ids(response, prompt_ids);
        response.append(",\"completion_token_ids_per_choice\":[");
        for (uint32_t lane = 0; lane < n; ++lane) {
            if (lane) response.push_back(',');
            append_token_ids(response, choices[lane].token_ids);
        }
        response.push_back(']');
    }
    response.push_back('}');
    return true;
}

}  // namespace

int run_server(const ServerConfig& cfg) {
    if (cfg.host != "127.0.0.1") {
        std::fprintf(stderr, "error: server must bind only to 127.0.0.1 (got '%s')\n", cfg.host.c_str());
        return 2;
    }
    if (cfg.model_dir.empty()) {
        std::fprintf(stderr, "error: --model is required with --serve\n");
        return 2;
    }

    std::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa {};
    sa.sa_handler = handle_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    g_stop_requested = 0;

    std::string model_id = cfg.model_id;
    if (model_id.empty()) {
        std::string trimmed = cfg.model_dir;
        while (trimmed.size() > 1 && trimmed.back() == '/') trimmed.pop_back();
        const size_t slash = trimmed.find_last_of('/');
        model_id = (slash == std::string::npos) ? trimmed : trimmed.substr(slash + 1);
    }

    const auto t_load0 = std::chrono::steady_clock::now();
    std::string err;

    // Overlap Python chat helper startup + TiktokenDecoder load with Metal/safetensors engine init.
    ChatTokenizerBridge chat_tok;
    if (!chat_tok.start(cfg.python_bin, cfg.helper_script, cfg.model_dir, &err)) {
        std::fprintf(stderr, "chat helper start failed: %s\n", err.c_str());
        return 1;
    }

    TiktokenDecoder decoder;
    bool dec_ok = false;
    std::string dec_err;
    std::thread dec_thr([&] { dec_ok = decoder.load(cfg.model_dir, &dec_err); });

    Qwen4Engine engine;
    const bool eng_ok = engine.init(cfg.model_dir, cfg.shaders_dir, cfg.max_seq_len, &err);
    dec_thr.join();
    if (!dec_ok) {
        std::fprintf(stderr, "tokenizer decoder load failed: %s\n", dec_err.c_str());
        return 1;
    }
    if (!eng_ok) {
        std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
        return 1;
    }
    {
        std::vector<uint8_t> deer_flags(TiktokenDecoder::kVocabSize, 0u);
        auto is_punct_or_md = [](unsigned char c) {
            return c == '*' || c == '#' || c == '-' || c == ':' || c == '.' || c == ',' || c == ';' ||
                   c == '!' || c == '?' || c == '(' || c == ')' || c == '[' || c == ']' || c == '{' ||
                   c == '}' || c == '"' || c == '\'' || c == '`' || c == '/' || c == '\\' || c == '|' ||
                   c == '=' || c == '+' || c == '>' || c == '<' || c == '$' || c == '_';
        };
        for (size_t tid = 0; tid < TiktokenDecoder::kVocabSize; ++tid) {
            if (tid >= static_cast<size_t>(TiktokenDecoder::kEndoftextId)) {
                deer_flags[tid] = kDeerSkipScaffold;
                continue;
            }
            const std::string& raw = decoder.token_bytes(static_cast<int32_t>(tid));
            if (raw.find("```") != std::string::npos) {
                deer_flags[tid] = kDeerSkipScaffold | kDeerCodeAbstain;
                continue;
            }
            size_t lo = 0, hi = raw.size();
            while (lo < hi && (raw[lo] == ' ' || raw[lo] == '\t' || raw[lo] == '\r' || raw[lo] == '\n')) ++lo;
            while (hi > lo && (raw[hi - 1] == ' ' || raw[hi - 1] == '\t' || raw[hi - 1] == '\r' || raw[hi - 1] == '\n')) --hi;
            if (lo == hi) {
                deer_flags[tid] = kDeerSkipScaffold;
                continue;
            }
            std::string tr;
            tr.reserve(hi - lo);
            bool all_punct = true;
            for (size_t k = lo; k < hi; ++k) {
                const unsigned char ch = static_cast<unsigned char>(raw[k]);
                if (!is_punct_or_md(ch)) all_punct = false;
                tr.push_back((ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch + ('a' - 'A')) : static_cast<char>(ch));
            }
            if (all_punct) {
                deer_flags[tid] = kDeerSkipScaffold;
            } else if (tr == "the" || tr == "answer" || tr == "final" || tr == "therefore" || tr == "thus" ||
                       tr == "so" || tr == "here" || tr == "to" || tr == "we" || tr == "let" || tr == "solution" ||
                       tr == "result" || tr == "output" || tr == "boxed" || tr == "\\boxed") {
                deer_flags[tid] = kDeerSkipScaffold;
            }
            if (tr == "def" || tr == "class" || tr == "import" || tr == "#include" || tr == "function" ||
                tr == "struct" || tr == "namespace" || tr == "public" || tr == "package") {
                deer_flags[tid] |= kDeerCodeAbstain;
            }
        }
        engine.set_deer_token_flags(std::move(deer_flags));
    }

    if (!chat_tok.wait_ready(&err)) {
        std::fprintf(stderr, "chat helper wait_ready failed: %s\n", err.c_str());
        return 1;
    }
    if (!cfg.prefix_cache_dir.empty()) {
        std::string pe;
        if (!engine.enable_disk_prefix_cache(cfg.prefix_cache_dir, cfg.prefix_cache_disk_mib, &pe))
            std::fprintf(stderr, "[prefix-disk] WARNING: disk prefix cache disabled: %s\n", pe.c_str());
    }
    const double load_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

    int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::fprintf(stderr, "socket() failed: %s\n", std::strerror(errno));
        return 1;
    }
    int one = 1;
    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(cfg.port);
    if (::bind(listen_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "bind(127.0.0.1:%u) failed: %s\n", cfg.port, std::strerror(errno));
        ::close(listen_fd);
        return 1;
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) {
        std::fprintf(stderr, "getsockname() failed: %s\n", std::strerror(errno));
        ::close(listen_fd);
        return 1;
    }
    const uint16_t bound_port = ntohs(addr.sin_port);

    if (::listen(listen_fd, 16) != 0) {
        std::fprintf(stderr, "listen() failed: %s\n", std::strerror(errno));
        ::close(listen_fd);
        return 1;
    }

    std::printf("READY host=127.0.0.1 port=%u model=%s max_seq=%u load_s=%.3f rss_mib=%.1f\n", bound_port,
                model_id.c_str(), engine.max_seq_len(), load_s, Qwen4Engine::rss_mib());
    std::fflush(stdout);

    size_t tail_save_min = 0;
    {
        long long tm = 1024;
        if (const char* ts = std::getenv("QWEN4_PREFIX_SAVE_TAIL_MIN")) tm = std::atoll(ts);
        tail_save_min = tm > 0 ? static_cast<size_t>(tm) : 0;
    }

    uint64_t req_seq = 0;
    const uint32_t batch_max_seq = std::min(kServingBatchMaxSeq, engine.max_seq_len()) / 4 * 4;
    bool batch_init_attempted = false;
    std::string batch_init_error;
    while (!g_stop_requested) {
        pollfd pfd{};
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 200);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0 || !(pfd.revents & POLLIN)) continue;

        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        @autoreleasepool {
            HttpRequest req;
            int http_err_status = 400;
            std::string http_err_msg;
            if (!read_http_request(cfd, &req, &http_err_status, &http_err_msg)) {
                send_error_json(cfd, http_err_status, "Bad Request", http_err_msg);
                ::close(cfd);
                continue;
            }

            if (req.method == "GET" && req.path == "/health") {
                std::string body = "{\"status\":\"healthy\",\"engine_pool\":{\"loaded_count\":1},\"model\":";
                append_json_escaped(body, model_id);
                body.append(",\"max_seq_len\":" + std::to_string(engine.max_seq_len()) +
                            ",\"kv_q8\":" + (engine.kv_q8() ? "true" : "false") +
                            ",\"disk_prefix_cache_entries\":" + std::to_string(engine.disk_prefix_cache_entries()) +
                            ",\"radix_prefix_cache_nodes\":" + std::to_string(engine.radix_prefix_cache_nodes()) +
                            ",\"radix_prefix_cache_bytes\":" + std::to_string(engine.radix_prefix_cache_bytes()) +
                            ",\"radix_shared_bytes_saved\":" + std::to_string(engine.radix_shared_bytes_saved()) +
                            ",\"rss_mib\":" + std::to_string(static_cast<long long>(Qwen4Engine::rss_mib())) +
                            ",\"phys_footprint_mib\":" +
                            std::to_string(static_cast<long long>(Qwen4Engine::phys_footprint_bytes() >> 20)) +
                            ",\"metal_allocated_mib\":" +
                            std::to_string(static_cast<long long>(engine.metal_allocated_bytes() >> 20)) + "}");
                send_json_response(cfd, 200, "OK", body);
                ::close(cfd);
                continue;
            }

            if (req.method == "GET" && req.path == "/v1/models") {
                std::string body = "{\"object\":\"list\",\"data\":[{\"id\":";
                append_json_escaped(body, model_id);
                body.append(",\"object\":\"model\",\"owned_by\":\"local\"}]}");
                send_json_response(cfd, 200, "OK", body);
                ::close(cfd);
                continue;
            }

            if (!(req.method == "POST" && req.path == "/v1/chat/completions")) {
                send_error_json(cfd, 404, "Not Found", "unknown endpoint");
                ::close(cfd);
                continue;
            }

            jm::Value body;
            try {
                body = jm::parse(req.body);
            } catch (const std::exception& ex) {
                send_error_json(cfd, 400, "Bad Request", std::string("invalid JSON: ") + ex.what());
                ::close(cfd);
                continue;
            }
            if (!body.is_object()) {
                send_error_json(cfd, 400, "Bad Request", "request JSON must be an object");
                ::close(cfd);
                continue;
            }
            const jm::Value* msgs_v = body.find("messages");
            if (!msgs_v || !msgs_v->is_array()) {
                send_error_json(cfd, 400, "Bad Request", "missing 'messages' array");
                ::close(cfd);
                continue;
            }

            uint32_t n = 1;
            if (const jm::Value* v = body.find("n")) {
                if (!v->is_int() || v->as_int() < 1 || v->as_int() > kServingBatchLanes) {
                    send_error_json(cfd, 400, "Bad Request", "n must be an integer between 1 and 8");
                    ::close(cfd);
                    continue;
                }
                n = static_cast<uint32_t>(v->as_int());
            }

            uint32_t max_tokens = 1536;
            uint64_t requested_max_tokens = max_tokens;
            const jm::Value* mt_v = body.find("max_tokens");
            if (!(mt_v && mt_v->is_number())) mt_v = body.find("max_completion_tokens");
            if (const jm::Value* v = mt_v; v && v->is_number()) {
                const double mv = v->as_double();
                if (!(mv >= 1 && mv <= INT32_MAX)) {
                    send_error_json(cfd, 400, "Bad Request", "max_tokens must be between 1 and 2147483647");
                    ::close(cfd);
                    continue;
                }
                requested_max_tokens = static_cast<uint64_t>(mv);
                max_tokens = static_cast<uint32_t>(mv);
            }
            GenParams params = GenParams::from_env();
            auto read_limit = [&](const char* name, int& limit) {
                const jm::Value* v = body.find(name);
                if (!v || v->is_null()) return true;
                if (!v->is_int() || v->as_int() < 0 || v->as_int() > INT32_MAX) {
                    send_error_json(cfd, 400, "Bad Request",
                                    std::string(name) + " must be a nonnegative integer <= 2147483647");
                    return false;
                }
                limit = static_cast<int>(v->as_int());  // Explicit zero overrides an environment default.
                return true;
            };
            QuorumMode quorum_mode = QuorumMode::Off;
            int quorum_min_agree = 0;
            if (!read_limit("max_thinking_tokens", params.max_thinking_tokens) ||
                !read_limit("think_budget_reserve", params.think_budget_reserve) ||
                !read_limit("think_loop_min_tokens", params.think_loop_min_tokens) ||
                !read_limit("think_loop_repeat_12gram", params.think_loop_repeat_12gram) ||
                !read_limit("think_loop_window", params.think_loop_window) ||
                !read_limit("think_loop_min_span", params.think_loop_min_span) ||
                !read_limit("quorum_min_agree", quorum_min_agree)) {
                ::close(cfd);
                continue;
            }
            if (params.think_loop_window > static_cast<int>(ThinkBudget::kMaxLoopWindow)) {
                send_error_json(cfd, 400, "Bad Request",
                                "think_loop_window must be <= " + std::to_string(ThinkBudget::kMaxLoopWindow));
                ::close(cfd);
                continue;
            }
            if (const jm::Value* v = body.find("quorum_mode"); v && !v->is_null()) {
                if (!v->is_string() || !parse_quorum_mode(v->s, &quorum_mode)) {
                    send_error_json(cfd, 400, "Bad Request",
                                    "quorum_mode must be one of: off, mcq, boxed, auto");
                    ::close(cfd);
                    continue;
                }
            }
            SamplingParams sp;
            if (const jm::Value* v = body.find("temperature"); v && v->is_number())
                sp.temperature = static_cast<float>(v->as_double());
            if (const jm::Value* v = body.find("top_p"); v && v->is_number())
                sp.top_p = static_cast<float>(v->as_double());
            if (const jm::Value* v = body.find("top_k"); v && v->is_number())
                sp.top_k = static_cast<int32_t>(v->as_int());
            if (const jm::Value* v = body.find("min_p"); v && v->is_number())
                sp.min_p = static_cast<float>(v->as_double());
            if (const jm::Value* v = body.find("seed"); v && v->is_number()) {
                sp.has_seed = true;
                sp.seed = static_cast<uint64_t>(v->as_int());
            }
            bool stream = false;
            if (const jm::Value* v = body.find("stream"); v && v->is_bool()) stream = v->b;
            if (stream && n > 1) {
                send_error_json(cfd, 400, "Bad Request", "stream=true is not supported with n > 1");
                ::close(cfd);
                continue;
            }
            bool return_token_ids = false;
            if (const jm::Value* v = body.find("return_token_ids"); v && v->is_bool()) return_token_ids = v->b;

            bool cache_enabled = true;
            auto it_cache = req.headers.find("x-omlx-cache-store");
            if (it_cache != req.headers.end()) {
                const std::string lv = to_lower_ascii(it_cache->second);
                if (lv == "off" || lv == "0" || lv == "false") cache_enabled = false;
            }

            std::string chat_req = "{\"op\":\"encode_chat\",\"messages\":";
            append_json_value(chat_req, *msgs_v);
            if (const jm::Value* v = body.find("reasoning_effort"); v && !v->is_null()) {
                chat_req.append(",\"reasoning_effort\":");
                append_json_value(chat_req, *v);
            }
            if (const jm::Value* v = body.find("enable_thinking"); v && !v->is_null()) {
                chat_req.append(",\"enable_thinking\":");
                append_json_value(chat_req, *v);
            }
            if (const jm::Value* v = body.find("tools"); v && !v->is_null()) {
                chat_req.append(",\"tools\":");
                append_json_value(chat_req, *v);
            }
            chat_req.push_back('}');

            const auto t_req0 = std::chrono::steady_clock::now();
            std::vector<int32_t> prompt_ids;
            size_t prefix_boundary = 0;
            bool starts_in_think = false;
            if (!chat_tok.encode_chat(chat_req, &prompt_ids, &prefix_boundary, &starts_in_think, &err)) {
                send_error_json(cfd, 400, "Bad Request", "chat encoding failed: " + err);
                ::close(cfd);
                continue;
            }
            if (n > 1) {
                if (prompt_ids.empty() || prompt_ids.size() >= batch_max_seq ||
                    requested_max_tokens > batch_max_seq - prompt_ids.size()) {
                    send_error_json(cfd, 400, "Bad Request",
                                    "batch max_seq=" + std::to_string(batch_max_seq) +
                                        " requires a nonempty prompt and prompt_tokens + max_tokens <= max_seq");
                    ::close(cfd);
                    continue;
                }
                if (!batch_init_attempted) {
                    batch_init_attempted = true;
                    if (!engine.init_batch_slots(kServingBatchLanes, batch_max_seq, &batch_init_error))
                        batch_init_error = "batch initialization failed: " + batch_init_error;
                }
                if (!batch_init_error.empty()) {
                    send_error_json(cfd, 500, "Internal Server Error", batch_init_error);
                } else {
                    std::string response;
                    if (generate_batch_response(engine, decoder, prompt_ids, n, max_tokens, starts_in_think,
                                                sp, params, quorum_mode, static_cast<uint32_t>(quorum_min_agree),
                                                return_token_ids, body.find("tools"), model_id,
                                                ++req_seq, t_req0, response, err)) {
                        send_json_response(cfd, 200, "OK", response);
                    } else {
                        send_error_json(cfd, 500, "Internal Server Error", "batched generation failed: " + err);
                    }
                }
                ::close(cfd);
                continue;
            }
            if (prompt_ids.empty() || prompt_ids.size() >= engine.max_seq_len()) {
                send_error_json(cfd, 400, "Bad Request",
                                "prompt length " + std::to_string(prompt_ids.size()) + " out of range for max_seq=" +
                                    std::to_string(engine.max_seq_len()));
                ::close(cfd);
                continue;
            }
            const uint32_t room = engine.max_seq_len() - static_cast<uint32_t>(prompt_ids.size());
            const uint32_t gen_limit = std::min(max_tokens, room);

            size_t cached_tokens = 0;
            int32_t first_tok_greedy = 0;
            double prefill_ms = 0.0;

            const char* restore_src = "none";
            double restore_disk_ms = 0.0;
            if (cache_enabled) {
                cached_tokens =
                    engine.restore_prefix(prompt_ids.data(), prompt_ids.size(), &first_tok_greedy, &err);
                restore_src = engine.last_prefix_restore_source();
                restore_disk_ms = engine.last_prefix_disk_restore_ms();
            }
            if (cached_tokens == 0) engine.reset_cache();

            // Mid-prefill snapshot points (ascending, each < prompt length unless noted): the sys/tools boundary and a
            // multi-turn tail checkpoint. The tail snapshot is taken just BEFORE the trailing assistant generation prompt
            // ("<|im_start|>assistant...") so that a follow-up turn (history re-rendered + new user message) still has
            // that snapshot as an exact token prefix. If no <|im_start|> is found the whole prompt is saved instead.
            std::vector<size_t> cuts;
            if (cache_enabled && prefix_boundary >= 16u && prefix_boundary > cached_tokens &&
                prefix_boundary < prompt_ids.size())
                cuts.push_back(prefix_boundary);
            if (cache_enabled && tail_save_min > 0 && cached_tokens < prompt_ids.size()) {
                constexpr int32_t kImStartId = 248045;
                size_t cut = prompt_ids.size();
                const size_t lo = prompt_ids.size() > 32 ? prompt_ids.size() - 32 : 0;
                for (size_t i = prompt_ids.size(); i-- > lo;) {
                    if (prompt_ids[i] == kImStartId) {
                        cut = i;
                        break;
                    }
                }
                const size_t covered = std::max(cached_tokens, cuts.empty() ? size_t{0} : cuts.back());
                if (cut > covered && cut - covered >= tail_save_min) cuts.push_back(cut);
            }

            if (cached_tokens < prompt_ids.size()) {
                size_t pos_done = cached_tokens;
                bool prefill_failed = false;
                bool save_full_after = false;
                for (size_t c : cuts) {
                    if (c >= prompt_ids.size()) {
                        save_full_after = true;
                        continue;
                    }
                    double msx = 0.0;
                    int32_t dummy_tok = 0;
                    if (!engine.prefill_with_mtp(prompt_ids.data() + pos_done, c - pos_done, &dummy_tok, &msx, &err)) {
                        prefill_failed = true;
                        break;
                    }
                    prefill_ms += msx;
                    std::string save_err;
                    if (!engine.save_prefix(prompt_ids.data(), c, &save_err))
                        std::fprintf(stderr, "[prefix] save at %zu failed: %s\n", c, save_err.c_str());
                    pos_done = c;
                }
                if (!prefill_failed) {
                    double msx = 0.0;
                    // save_prefix (tail) flushes the deferred MTP prime itself; decode needs it flushed anyway.
                    if (!engine.prefill_with_mtp(prompt_ids.data() + pos_done, prompt_ids.size() - pos_done,
                                                 &first_tok_greedy, &msx, &err, /*defer_mtp_prime=*/true))
                        prefill_failed = true;
                    prefill_ms += msx;
                }
                if (prefill_failed) {
                    send_error_json(cfd, 500, "Internal Server Error", "prefill failed: " + err);
                    ::close(cfd);
                    continue;
                }
                if (save_full_after) {
                    std::string tail_err;
                    if (!engine.save_prefix(prompt_ids.data(), prompt_ids.size(), &tail_err))
                        std::fprintf(stderr, "[prefix] tail save failed: %s\n", tail_err.c_str());
                }
            }

            std::mt19937_64 rng(sp.has_seed ? sp.seed : std::random_device{}());
            const int32_t first_tok = (sp.temperature > 0.0f)
                                          ? sample_logits(engine.last_logits(), engine.vocab_size(), sp, rng)
                                          : first_tok_greedy;

            const size_t uncached_prompt = prompt_ids.size() - cached_tokens;
            const double prefill_tok_s =
                (prefill_ms > 0.0 && uncached_prompt > 0) ? (static_cast<double>(uncached_prompt) / (prefill_ms / 1000.0))
                                                          : 0.0;
            const auto t_first = std::chrono::steady_clock::now();
            const double ttft_s = std::chrono::duration<double>(t_first - t_req0).count();

            bool client_alive = true;
            if (stream) {
                const std::string sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Connection: close\r\n\r\n";
                client_alive = send_all(cfd, sse_hdr);
                if (client_alive) {
                    const std::string role_chunk =
                        build_sse_chunk(model_id, "assistant", nullptr, nullptr, nullptr, nullptr);
                    client_alive = send_all(cfd, role_chunk);
                }
            }

            ++req_seq;
            bool in_tool_call = false;
            Utf8StreamDecoder tool_utf8;
            std::string tool_buf;
            std::vector<ParsedToolCall> parsed_tool_calls;
            bool in_think = params.enabled() ? engine.prompt_in_think() : starts_in_think;
            Utf8StreamDecoder think_utf8;
            Utf8StreamDecoder vis_utf8;
            std::string reasoning_text;
            std::string visible_text;
            uint32_t completion_tokens = 0;
            uint32_t reasoning_tokens = 0;
            std::vector<int32_t> completion_token_ids;
            bool stopped_by_eos = false;
            bool has_first_visible = false;
            double first_visible_s = 0.0;

            auto emit_token = [&](int32_t tok) -> bool {
                if (return_token_ids) completion_token_ids.push_back(tok);
                if (Qwen4Engine::is_eos_token(tok)) {
                    stopped_by_eos = true;
                    return false;
                }
                ++completion_tokens;
                if (tok == TiktokenDecoder::kThinkCloseId) {
                    ++reasoning_tokens;
                    if (in_think) {
                        const std::string tail = think_utf8.flush();
                        in_think = false;
                        if (!tail.empty()) {
                            if (stream) {
                                const std::string chunk =
                                    build_sse_chunk(model_id, nullptr, &tail, nullptr, nullptr, nullptr);
                                if (!send_all(cfd, chunk)) {
                                    client_alive = false;
                                    return false;
                                }
                            } else {
                                reasoning_text.append(tail);
                            }
                        }
                    }
                    return true;
                }
                const bool opens_think = params.enabled() && !in_tool_call && tok == TiktokenDecoder::kThinkOpenId;
                if (opens_think || (!in_think && !in_tool_call && tok == TiktokenDecoder::kToolCallOpenId)) {
                    const std::string vtail = vis_utf8.flush();
                    if (!vtail.empty()) {
                        if (stream) {
                            if (!send_all(cfd, build_sse_chunk(model_id, nullptr, nullptr, &vtail, nullptr, nullptr))) {
                                client_alive = false;
                                return false;
                            }
                        } else {
                            visible_text.append(vtail);
                        }
                    }
                    if (opens_think) {
                        ++reasoning_tokens;
                        in_think = true;
                        return true;
                    }
                    in_tool_call = true;
                    tool_buf.clear();
                    tool_utf8.reset();
                    return true;
                }
                if (in_tool_call && !in_think) {
                    if (tok == TiktokenDecoder::kToolCallCloseId) {
                        tool_buf.append(tool_utf8.flush());
                        in_tool_call = false;
                        std::string nm, aj;
                        if (parse_qwen4_tool_call(tool_buf, body.find("tools"), &nm, &aj)) {
                            ParsedToolCall tc{"call_q4_" + std::to_string(req_seq) + "_" +
                                                  std::to_string(parsed_tool_calls.size()),
                                              nm, aj};
                            if (!has_first_visible) {
                                has_first_visible = true;
                                first_visible_s =
                                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_req0).count();
                            }
                            if (stream) {
                                if (!send_all(cfd, build_sse_tool_call_chunk(model_id, parsed_tool_calls.size(), tc))) {
                                    client_alive = false;
                                    return false;
                                }
                            }
                            parsed_tool_calls.push_back(std::move(tc));
                        } else {
                            const std::string raw_txt = "<tool_call>" + tool_buf + "</tool_call>";
                            if (stream) {
                                if (!send_all(cfd, build_sse_chunk(model_id, nullptr, nullptr, &raw_txt, nullptr, nullptr))) {
                                    client_alive = false;
                                    return false;
                                }
                            } else {
                                visible_text.append(raw_txt);
                            }
                        }
                        tool_buf.clear();
                        return true;
                    }
                    tool_buf.append(tool_utf8.push(decoder.token_bytes(tok)));
                    return true;
                }
                const std::string& raw = decoder.token_bytes(tok);
                if (in_think) {
                    ++reasoning_tokens;
                    const std::string piece = think_utf8.push(raw);
                    if (!piece.empty()) {
                        if (stream) {
                            const std::string chunk =
                                build_sse_chunk(model_id, nullptr, &piece, nullptr, nullptr, nullptr);
                            if (!send_all(cfd, chunk)) {
                                client_alive = false;
                                return false;
                            }
                        } else {
                            reasoning_text.append(piece);
                        }
                    }
                } else {
                    const std::string piece = vis_utf8.push(raw);
                    if (!piece.empty()) {
                        if (!has_first_visible && has_non_ws(piece)) {
                            has_first_visible = true;
                            first_visible_s =
                                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_req0).count();
                        }
                        if (stream) {
                            const std::string chunk =
                                build_sse_chunk(model_id, nullptr, nullptr, &piece, nullptr, nullptr);
                            if (!send_all(cfd, chunk)) {
                                client_alive = false;
                                return false;
                            }
                        } else {
                            visible_text.append(piece);
                        }
                    }
                }
                return true;
            };

            GenResult spec_stats;
            bool cont = client_alive && gen_limit >= 1u && emit_token(first_tok);
            if (cont && gen_limit > 1u && !stopped_by_eos) {
                std::string dec_err;
                if (!engine.decode_speculative_ex(first_tok, gen_limit - 1u, sp, rng, nullptr, &spec_stats, &dec_err,
                                                  true, emit_token, params)) {
                    if (!stream) {
                        send_error_json(cfd, 500, "Internal Server Error", "decode failed: " + dec_err);
                        ::close(cfd);
                        continue;
                    }
                    std::fprintf(stderr, "MTP[err] %s\n", dec_err.c_str());
                }
            }

            if (in_tool_call) {
                tool_buf.append(tool_utf8.flush());
                const std::string raw_txt = "<tool_call>" + tool_buf;
                in_tool_call = false;
                if (client_alive) {
                    if (stream) {
                        client_alive = send_all(cfd, build_sse_chunk(model_id, nullptr, nullptr, &raw_txt, nullptr, nullptr));
                    } else {
                        visible_text.append(raw_txt);
                    }
                }
            }

            // Flush any remaining UTF-8 bytes.
            if (client_alive) {
                const std::string r_tail = think_utf8.flush();
                const std::string v_tail = vis_utf8.flush();
                if (!r_tail.empty()) {
                    if (stream) {
                        client_alive = send_all(cfd, build_sse_chunk(model_id, nullptr, &r_tail, nullptr, nullptr, nullptr));
                    } else {
                        reasoning_text.append(r_tail);
                    }
                }
                if (!v_tail.empty() && client_alive) {
                    if (!has_first_visible && has_non_ws(v_tail)) {
                        has_first_visible = true;
                        first_visible_s =
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_req0).count();
                    }
                    if (stream) {
                        client_alive = send_all(cfd, build_sse_chunk(model_id, nullptr, nullptr, &v_tail, nullptr, nullptr));
                    } else {
                        visible_text.append(v_tail);
                    }
                }
            }

            const char* finish_reason =
                !stopped_by_eos ? "length" : (!parsed_tool_calls.empty() ? "tool_calls" : "stop");
            const double decode_tok_s =
                (spec_stats.tokens_emitted > 0 && spec_stats.total_ms > 0.0)
                    ? (static_cast<double>(spec_stats.tokens_emitted) / (spec_stats.total_ms / 1000.0))
                    : 0.0;
            const std::string usage_json = build_usage_json(
                prompt_ids.size(), completion_tokens, cached_tokens, reasoning_tokens, prefill_tok_s, decode_tok_s,
                ttft_s, first_visible_s, has_first_visible, spec_stats.drafts_proposed, spec_stats.drafts_accepted,
                spec_stats.rounds, restore_src, restore_disk_ms, params.enabled(), spec_stats.think_budget_forced);

            if (stream && client_alive) {
                const std::string fin_chunk =
                    build_sse_chunk(model_id, nullptr, nullptr, nullptr, finish_reason, nullptr);
                const std::string use_chunk =
                    build_sse_chunk(model_id, nullptr, nullptr, nullptr, finish_reason, &usage_json);
                (void)send_all(cfd, fin_chunk);
                (void)send_all(cfd, use_chunk);
                (void)send_all(cfd, "data: [DONE]\n\n");
            } else if (!stream) {
                std::string resp = "{\"id\":\"chatcmpl-q4\",\"object\":\"chat.completion\",\"model\":";
                append_json_escaped(resp, model_id);
                resp.append(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
                if (visible_text.empty() && !parsed_tool_calls.empty()) resp.append("null");
                else append_json_escaped(resp, visible_text);
                if (!parsed_tool_calls.empty()) {
                    resp.append(",\"tool_calls\":[");
                    for (size_t ti = 0; ti < parsed_tool_calls.size(); ++ti) {
                        if (ti) resp.push_back(',');
                        resp.append("{\"id\":");
                        append_json_escaped(resp, parsed_tool_calls[ti].id);
                        resp.append(",\"type\":\"function\",\"function\":{\"name\":");
                        append_json_escaped(resp, parsed_tool_calls[ti].name);
                        resp.append(",\"arguments\":");
                        append_json_escaped(resp, parsed_tool_calls[ti].arguments_json);
                        resp.append("}}");
                    }
                    resp.push_back(']');
                }
                if (!reasoning_text.empty()) {
                    resp.append(",\"reasoning_content\":");
                    append_json_escaped(resp, reasoning_text);
                }
                resp.append("},\"finish_reason\":");
                append_json_escaped(resp, finish_reason);
                resp.append("}],\"usage\":");
                resp.append(usage_json);
                if (return_token_ids) {
                    resp.append(",\"prompt_token_ids\":[");
                    for (size_t i = 0; i < prompt_ids.size(); ++i) {
                        if (i) resp.push_back(',');
                        resp.append(std::to_string(prompt_ids[i]));
                    }
                    resp.append("],\"completion_token_ids\":[");
                    for (size_t i = 0; i < completion_token_ids.size(); ++i) {
                        if (i) resp.push_back(',');
                        resp.append(std::to_string(completion_token_ids[i]));
                    }
                    resp.push_back(']');
                }
                resp.push_back('}');
                send_json_response(cfd, 200, "OK", resp);
            }

            const double tok_per_cycle =
                spec_stats.rounds > 0
                    ? (static_cast<double>(spec_stats.tokens_emitted) / static_cast<double>(spec_stats.rounds))
                    : 1.0;
            std::fprintf(stderr,
                         "MTP[req] prompt=%zu cached=%zu gen=%u prefill=%.1f decode=%.1f draft=%u/%u samd=%u/%u/%ur vocab=%u sw=%u tok_per_cycle=%.2f rounds=%u cache_src=%s disk_ms=%.1f deer=%u/%u/%.1fms%s\n",
                         prompt_ids.size(), cached_tokens, completion_tokens, prefill_tok_s, decode_tok_s,
                         spec_stats.drafts_accepted, spec_stats.drafts_proposed, spec_stats.lookup_accepted,
                         spec_stats.lookup_proposed, spec_stats.lookup_rounds, spec_stats.active_draft_vocab,
                         spec_stats.vocab_switches, tok_per_cycle, spec_stats.rounds, restore_src, restore_disk_ms,
                         spec_stats.deer_exits, spec_stats.deer_probes, spec_stats.deer_ms,
                         spec_stats.think_budget_forced ? " think_budget_forced=true" : "");
            std::fflush(stderr);
        }
        ::close(cfd);
    }

    ::close(listen_fd);
    chat_tok.stop();
    return 0;
}

}  // namespace qwen4
