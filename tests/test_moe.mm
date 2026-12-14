// test_moe.mm - B2.5: native Metal 4 MoE block parity (layers 0, 3 vs golden; layer 39 vs CPU ref) + microbenchmark.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "../src/metal_ctx.h"
#include "../src/safetensors.h"
#include "npy_reader.h"
#include "test_paths.h"

using namespace qwen4;

static const char* kModelDir = qwen4::test_model_dir();
static const char* kGoldenDir =
    qwen4::test_golden_smoke_slash_dir();

static int g_fail = 0;
#define CHECK(cond, ...)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            ++g_fail;                                                         \
            std::printf("FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond);     \
            std::printf(__VA_ARGS__);                                         \
            std::printf("\n");                                                \
        }                                                                     \
    } while (0)

static constexpr uint32_t HID = 2048, NEXP = 256, INTER = 512, TOPK = 8, MAXM = 8;

// ---- host mirrors of MoeQT / MoeParams in moe.metal (must stay layout-identical) ----
struct HQT {
    uint64_t w, s, b;
    uint32_t w_rem, s_rem, b_rem, pad;
};
struct HParams {
    HQT t[8];  // router, sw_gate, sw_up, sw_down, sh_gate, sh_up, sh_down, sh_egate
    uint32_t M, u_max, p0, p1;
};
static_assert(sizeof(HQT) == 40, "HQT layout");
static_assert(sizeof(HParams) == 336, "HParams layout");

struct LayerWeights {
    HQT t[8];
    int layer = -1;
    uint32_t rems[8][3] = {};
};

static std::set<void*> g_resident;

static bool get_view(MetalCtx& ctx, const SafetensorsModel& model, const std::string& name, const char* dtype,
                     const std::vector<int64_t>& shape, uint64_t* addr, uint32_t* rem) {
    const TensorInfo* ti = model.find(name);
    if (!ti) { std::printf("missing tensor %s\n", name.c_str()); return false; }
    if (ti->dtype != dtype || ti->shape != shape) {
        std::printf("tensor %s: dtype/shape mismatch (%s, ndim=%zu)\n", name.c_str(), ti->dtype.c_str(), ti->shape.size());
        return false;
    }
    TensorGpuView v = ctx.tensor_view(model, *ti);
    if (!v.ok) { std::printf("wrap failed %s\n", name.c_str()); return false; }
    void* key = (__bridge void*)v.buf;
    if (!g_resident.count(key)) { ctx.register_resident(v.buf); g_resident.insert(key); }
    *addr = v.gpu_address;
    *rem = v.byte_rem;
    return true;
}

static bool load_layer(MetalCtx& ctx, const SafetensorsModel& model, int L, LayerWeights* lw) {
    std::string pre = "language_model.model.layers." + std::to_string(L) + ".mlp.";
    lw->layer = L;
    std::memset(lw->t, 0, sizeof(lw->t));
    bool ok = get_view(ctx, model, pre + "gate.weight", "BF16", {NEXP, HID}, &lw->t[0].w, &lw->t[0].w_rem);
    struct Q { int slot; const char* mod; const char* wd; int64_t r, wc, sc; };
    const Q qs[] = {
        {1, "switch_mlp.gate_proj", "3", 0, 0, 0}, {2, "switch_mlp.up_proj", "3", 0, 0, 0},
        {3, "switch_mlp.down_proj", "3", 0, 0, 0}, {4, "shared_expert.gate_proj", "8", 0, 0, 0},
        {5, "shared_expert.up_proj", "8", 0, 0, 0}, {6, "shared_expert.down_proj", "8", 0, 0, 0},
        {7, "shared_expert_gate", "8", 0, 0, 0},
    };
    std::vector<int64_t> wshape[8], sshape[8];
    wshape[1] = wshape[2] = {256, 512, 192};  sshape[1] = sshape[2] = {256, 512, 32};
    wshape[3] = {256, 2048, 48};              sshape[3] = {256, 2048, 8};
    wshape[4] = wshape[5] = {512, 512};       sshape[4] = sshape[5] = {512, 16};
    wshape[6] = {2048, 128};                  sshape[6] = {2048, 4};
    wshape[7] = {1, 512};                     sshape[7] = {1, 32};
    for (const Q& q : qs) {
        std::string base = pre + q.mod;
        ok &= get_view(ctx, model, base + ".weight", "U32", wshape[q.slot], &lw->t[q.slot].w, &lw->t[q.slot].w_rem);
        ok &= get_view(ctx, model, base + ".scales", "BF16", sshape[q.slot], &lw->t[q.slot].s, &lw->t[q.slot].s_rem);
        ok &= get_view(ctx, model, base + ".biases", "BF16", sshape[q.slot], &lw->t[q.slot].b, &lw->t[q.slot].b_rem);
    }
    std::printf("  layer %d weight byte_rem: router=%u gate(w/s/b)=%u/%u/%u down(w/s/b)=%u/%u/%u sh_down(w)=%u\n", L,
                lw->t[0].w_rem, lw->t[1].w_rem, lw->t[1].s_rem, lw->t[1].b_rem, lw->t[3].w_rem, lw->t[3].s_rem,
                lw->t[3].b_rem, lw->t[6].w_rem);
    return ok;
}

struct MoePSO {
    id<MTLComputePipelineState> router, select, gateup, down, shgu, fin;
};

struct MoeBufs {
    GpuBuffer x, logits, tk_idx, tk_w, uniq, union_w, nuniq, act, s_act, s_scale, routed, out;
    bool alloc(MetalCtx& c) {
        x = c.alloc_buffer(MAXM * HID * 4);
        logits = c.alloc_buffer(MAXM * NEXP * 4);
        tk_idx = c.alloc_buffer(MAXM * TOPK * 4);
        tk_w = c.alloc_buffer(MAXM * TOPK * 4);
        uniq = c.alloc_buffer(64 * 4);
        union_w = c.alloc_buffer(64 * 8 * 4);
        nuniq = c.alloc_buffer(16);
        act = c.alloc_buffer(64ull * MAXM * INTER * 4);
        s_act = c.alloc_buffer(MAXM * INTER * 4);
        s_scale = c.alloc_buffer(MAXM * 4);
        routed = c.alloc_buffer(64ull * MAXM * HID * 4);
        out = c.alloc_buffer(MAXM * HID * 4);
        return x.ok() && logits.ok() && tk_idx.ok() && tk_w.ok() && uniq.ok() && union_w.ok() && nuniq.ok() &&
               act.ok() && s_act.ok() && s_scale.ok() && routed.ok() && out.ok();
    }
};

// Encodes + runs the whole MoE block in ONE Metal4Batch (single commit, no CPU readback in between).
static bool run_moe(Metal4Batch& batch, const MoePSO& pso, MoeBufs& B, const LayerWeights& lw, const float* x,
                    uint32_t M, double* gpu_ms, double* encode_ms = nullptr) {
    std::memcpy(B.x.data(), x, size_t(M) * HID * 4);
    std::memset(B.out.data(), 0, size_t(M) * HID * 4);
    std::string err;
    auto e0 = std::chrono::steady_clock::now();
    if (!batch.begin(&err)) { std::printf("begin failed: %s\n", err.c_str()); return false; }
    HParams hp;
    std::memset(&hp, 0, sizeof(hp));
    std::memcpy(hp.t, lw.t, sizeof(hp.t));
    hp.M = M;
    hp.u_max = TOPK * M;
    uint64_t up = batch.alloc_uniform(&hp, sizeof(hp));
    if (!up) { std::printf("alloc_uniform failed\n"); return false; }
    const uint32_t umax = hp.u_max;
    bool ok = true;
    {
        uint64_t a[] = {B.x.gpu_address(), B.logits.gpu_address(), up};
        ok &= batch.dispatch(pso.router, a, 3, MTLSizeMake(32, 1, 1), MTLSizeMake(128, 1, 1));
    }
    {
        uint64_t a[] = {B.x.gpu_address(), B.s_act.gpu_address(), B.s_scale.gpu_address(), up};
        ok &= batch.dispatch(pso.shgu, a, 4, MTLSizeMake(65, 1, 1), MTLSizeMake(128, 1, 1));
    }
    batch.barrier();
    {
        uint64_t a[] = {B.logits.gpu_address(), B.tk_idx.gpu_address(), B.tk_w.gpu_address(),
                        B.uniq.gpu_address(),   B.union_w.gpu_address(), B.nuniq.gpu_address(), up};
        ok &= batch.dispatch(pso.select, a, 7, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    }
    batch.barrier();
    {
        uint64_t a[] = {B.uniq.gpu_address(), B.nuniq.gpu_address(), B.x.gpu_address(), B.act.gpu_address(), up};
        ok &= batch.dispatch(pso.gateup, a, 5, MTLSizeMake(64, umax, 1), MTLSizeMake(128, 1, 1));
    }
    batch.barrier();
    {
        uint64_t a[] = {B.uniq.gpu_address(), B.nuniq.gpu_address(), B.union_w.gpu_address(),
                        B.act.gpu_address(),  B.routed.gpu_address(), up};
        ok &= batch.dispatch(pso.down, a, 6, MTLSizeMake(256, umax, 1), MTLSizeMake(128, 1, 1));
    }
    batch.barrier();
    {
        uint64_t a[] = {B.s_act.gpu_address(), B.s_scale.gpu_address(), B.routed.gpu_address(),
                        B.nuniq.gpu_address(), B.out.gpu_address(),     up};
        ok &= batch.dispatch(pso.fin, a, 6, MTLSizeMake(256, 1, 1), MTLSizeMake(128, 1, 1));
    }
    if (!ok) { std::printf("dispatch encode failed\n"); return false; }
    auto e1 = std::chrono::steady_clock::now();
    if (encode_ms) *encode_ms = std::chrono::duration<double, std::milli>(e1 - e0).count();
    double ms = 0;
    if (!batch.end_and_wait(&ms, &err)) { std::printf("end_and_wait failed: %s\n", err.c_str()); return false; }
    if (gpu_ms) *gpu_ms = ms;
    return true;
}

// ---------------- helpers ----------------
static std::vector<int> to_ints(const NpyArray& a) {
    size_t n = a.numel();
    std::vector<int> o(n);
    for (size_t i = 0; i < n; ++i) {
        if (a.descr == "<i8" || a.descr == "<u8") o[i] = int(reinterpret_cast<const int64_t*>(a.raw.data())[i]);
        else if (a.descr == "<i4" || a.descr == "<u4") o[i] = int(reinterpret_cast<const int32_t*>(a.raw.data())[i]);
        else if (a.descr == "<f4") o[i] = int(a.as_f32()[i]);
        else o[i] = -1;
    }
    return o;
}

struct CaseResult { bool ok = true; };

// Compares router top-k (by expert id) and final output. out_lim scaled by ref magnitude if `rel`.
static void compare_case(const char* tag, uint32_t M, const MoeBufs& B, const std::vector<int>& ref_idx,
                         const std::vector<float>& ref_w, const std::vector<float>& ref_out,
                         const std::vector<float>* ref_logits, bool rel) {
    const int32_t* gi = reinterpret_cast<const int32_t*>(B.tk_idx.data());
    const float* gw = reinterpret_cast<const float*>(B.tk_w.data());
    const float* go = reinterpret_cast<const float*>(B.out.data());
    bool sets_ok = true;
    std::vector<float> wg, wr;
    for (uint32_t m = 0; m < M; ++m) {
        std::map<int, float> a, b;
        for (uint32_t k = 0; k < TOPK; ++k) {
            a[gi[m * TOPK + k]] = gw[m * TOPK + k];
            b[ref_idx[m * TOPK + k]] = ref_w[m * TOPK + k];
        }
        bool same = a.size() == TOPK && b.size() == TOPK;
        if (same) {
            auto ia = a.begin();
            auto ib = b.begin();
            for (; ia != a.end(); ++ia, ++ib) {
                if (ia->first != ib->first) { same = false; break; }
                wg.push_back(ia->second);
                wr.push_back(ib->second);
            }
        }
        if (!same) {
            sets_ok = false;
            std::printf("  [%s] row %u top-8 SET MISMATCH gpu:", tag, m);
            for (uint32_t k = 0; k < TOPK; ++k) std::printf(" %d", gi[m * TOPK + k]);
            std::printf(" ref:");
            for (uint32_t k = 0; k < TOPK; ++k) std::printf(" %d", ref_idx[m * TOPK + k]);
            std::printf("\n");
        }
    }
    CHECK(sets_ok, "%s: top-8 expert id set mismatch", tag);
    ParityStats pw;
    if (sets_ok) pw = compute_parity(wg.data(), wr.data(), wg.size());
    CHECK(sets_ok && pw.pass(3.5e-3, 0.99995), "%s: topk_w err=%.3e cos=%.7f", tag, pw.max_abs_err, pw.cos_sim);

    ParityStats po = compute_parity(go, ref_out.data(), size_t(M) * HID);
    double refmax = 0;
    for (float v : ref_out) refmax = std::max(refmax, double(std::fabs(v)));
    double lim = rel ? std::max(1e-2, 2e-3 * refmax) : 1e-2;
    CHECK(po.pass(lim, 0.9999), "%s: moe_out err=%.3e (lim %.3e) cos=%.7f", tag, po.max_abs_err, lim, po.cos_sim);

    double lerr = -1, lcos = -1;
    if (ref_logits) {
        ParityStats pl = compute_parity(reinterpret_cast<const float*>(B.logits.data()), ref_logits->data(), size_t(M) * NEXP);
        lerr = pl.max_abs_err; lcos = pl.cos_sim;
    }
    uint32_t nu = *reinterpret_cast<const uint32_t*>(B.nuniq.data());
    std::printf("  [%s] M=%u unique=%u | topk_w err=%.3e cos=%.7f | out err=%.3e cos=%.7f (refmax=%.3f)", tag, M, nu,
                pw.max_abs_err, pw.cos_sim, po.max_abs_err, po.cos_sim, refmax);
    if (ref_logits) std::printf(" | logits err=%.3e cos=%.7f", lerr, lcos);
    std::printf("\n");
}

// ---------------- CPU reference (layer-agnostic, straight from the safetensors mmap) ----------------
static float bf16_at(const uint8_t* p, size_t idx) {
    uint16_t v;
    std::memcpy(&v, p + idx * 2, 2);
    uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void deq_row(const TensorInfo* w, const TensorInfo* s, const TensorInfo* b, size_t row, size_t cols, int bits,
                    int gs, std::vector<float>& out) {
    out.resize(cols);
    size_t wpr = cols * size_t(bits) / 32;
    size_t gpr = cols / size_t(gs);
    for (size_t c = 0; c < cols; ++c) {
        size_t bp = c * size_t(bits);
        size_t wi = row * wpr + (bp >> 5);
        uint32_t bo = uint32_t(bp & 31);
        uint32_t u0, u1 = 0;
        std::memcpy(&u0, w->ptr + wi * 4, 4);
        uint32_t val = u0 >> bo;
        if (bo + uint32_t(bits) > 32) {
            std::memcpy(&u1, w->ptr + (wi + 1) * 4, 4);
            val |= u1 << (32 - bo);
        }
        val &= (1u << bits) - 1u;
        size_t gi = row * gpr + c / size_t(gs);
        out[c] = float(val) * bf16_at(s->ptr, gi) + bf16_at(b->ptr, gi);
    }
}

static void cpu_moe(const SafetensorsModel& model, int L, const float* x, uint32_t M, std::vector<float>& out,
                    std::vector<int>& idx, std::vector<float>& wts, std::vector<float>& logits,
                    float modes_tau = 0.0f, uint32_t modes_min_k = TOPK, bool modes_renorm = false) {
    std::string pre = "language_model.model.layers." + std::to_string(L) + ".mlp.";
    auto T = [&](const std::string& n) { return model.find(pre + n); };
    out.assign(size_t(M) * HID, 0.f);
    idx.assign(size_t(M) * TOPK, 0);
    wts.assign(size_t(M) * TOPK, 0.f);
    logits.assign(size_t(M) * NEXP, 0.f);
    const TensorInfo* rg = T("gate.weight");
    std::vector<float> row;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t e = 0; e < NEXP; ++e) {
            double a = 0;
            for (uint32_t c = 0; c < HID; ++c) a += double(bf16_at(rg->ptr, size_t(e) * HID + c)) * x[m * HID + c];
            logits[m * NEXP + e] = float(a);
        }
    }
    auto gate_w = T("switch_mlp.gate_proj.weight"); auto gate_s = T("switch_mlp.gate_proj.scales"); auto gate_b = T("switch_mlp.gate_proj.biases");
    auto up_w = T("switch_mlp.up_proj.weight"); auto up_s = T("switch_mlp.up_proj.scales"); auto up_b = T("switch_mlp.up_proj.biases");
    auto dn_w = T("switch_mlp.down_proj.weight"); auto dn_s = T("switch_mlp.down_proj.scales"); auto dn_b = T("switch_mlp.down_proj.biases");
    auto sg_w = T("shared_expert.gate_proj.weight"); auto sg_s = T("shared_expert.gate_proj.scales"); auto sg_b = T("shared_expert.gate_proj.biases");
    auto su_w = T("shared_expert.up_proj.weight"); auto su_s = T("shared_expert.up_proj.scales"); auto su_b = T("shared_expert.up_proj.biases");
    auto sd_w = T("shared_expert.down_proj.weight"); auto sd_s = T("shared_expert.down_proj.scales"); auto sd_b = T("shared_expert.down_proj.biases");
    auto se_w = T("shared_expert_gate.weight"); auto se_s = T("shared_expert_gate.scales"); auto se_b = T("shared_expert_gate.biases");

    for (uint32_t m = 0; m < M; ++m) {
        const float* xm = x + size_t(m) * HID;
        // softmax + top-8
        std::vector<double> pr(NEXP);
        double mx = -1e30;
        for (uint32_t e = 0; e < NEXP; ++e) mx = std::max(mx, double(logits[m * NEXP + e]));
        for (uint32_t e = 0; e < NEXP; ++e) { pr[e] = std::exp(double(logits[m * NEXP + e]) - mx); }
        std::vector<int> order(NEXP);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pr[a] > pr[b]; });
        double s8 = 0;
        for (uint32_t k = 0; k < TOPK; ++k) s8 += pr[order[k]];
        bool keep_mask[TOPK];
        double kept_sum = 0.0;
        for (uint32_t k = 0; k < TOPK; ++k) {
            const double w_raw = pr[order[k]] / s8;
            const bool keep = (modes_tau <= 0.0f) || (k < modes_min_k) || (float(w_raw) >= modes_tau);
            keep_mask[k] = keep;
            if (keep) kept_sum += w_raw;
        }
        std::vector<double> acc(HID, 0.0);
        for (uint32_t k = 0; k < TOPK; ++k) {
            int e = order[k];
            double w = 0.0;
            if (keep_mask[k]) {
                const double w_raw = pr[e] / s8;
                w = (modes_tau > 0.0f && modes_renorm) ? (w_raw / std::max(kept_sum, 1e-12)) : w_raw;
            }
            idx[m * TOPK + k] = e;
            wts[m * TOPK + k] = float(w);
            if (!keep_mask[k]) continue;
            std::vector<float> act(INTER);
            for (uint32_t r = 0; r < INTER; ++r) {
                deq_row(gate_w, gate_s, gate_b, size_t(e) * INTER + r, HID, 3, 64, row);
                double g = 0;
                for (uint32_t c = 0; c < HID; ++c) g += double(row[c]) * xm[c];
                deq_row(up_w, up_s, up_b, size_t(e) * INTER + r, HID, 3, 64, row);
                double u = 0;
                for (uint32_t c = 0; c < HID; ++c) u += double(row[c]) * xm[c];
                act[r] = float(g / (1.0 + std::exp(-g)) * u);
            }
            for (uint32_t n = 0; n < HID; ++n) {
                deq_row(dn_w, dn_s, dn_b, size_t(e) * HID + n, INTER, 3, 64, row);
                double d = 0;
                for (uint32_t c = 0; c < INTER; ++c) d += double(row[c]) * act[c];
                acc[n] += w * d;
            }
        }
        std::vector<float> sact(INTER);
        for (uint32_t r = 0; r < INTER; ++r) {
            deq_row(sg_w, sg_s, sg_b, r, HID, 8, 128, row);
            double g = 0;
            for (uint32_t c = 0; c < HID; ++c) g += double(row[c]) * xm[c];
            deq_row(su_w, su_s, su_b, r, HID, 8, 128, row);
            double u = 0;
            for (uint32_t c = 0; c < HID; ++c) u += double(row[c]) * xm[c];
            sact[r] = float(g / (1.0 + std::exp(-g)) * u);
        }
        deq_row(se_w, se_s, se_b, 0, HID, 8, 64, row);
        double sv = 0;
        for (uint32_t c = 0; c < HID; ++c) sv += double(row[c]) * xm[c];
        double sscale = 1.0 / (1.0 + std::exp(-sv));
        for (uint32_t n = 0; n < HID; ++n) {
            deq_row(sd_w, sd_s, sd_b, n, INTER, 8, 128, row);
            double d = 0;
            for (uint32_t c = 0; c < INTER; ++c) d += double(row[c]) * sact[c];
            out[size_t(m) * HID + n] = float(acc[n] + sscale * d);
        }
    }
}

int main() {
    @autoreleasepool {
        std::string err;
        MetalCtx ctx;
        if (!ctx.init("", false, &err)) { std::printf("metal init failed: %s\n", err.c_str()); return 1; }
        if (!ctx.metal4_queue_ok()) { std::printf("Metal 4 unavailable: %s\n", ctx.metal4_status().c_str()); return 1; }
        SafetensorsModel model;
        if (!model.open(kModelDir, &err)) { std::printf("model open failed: %s\n", err.c_str()); return 1; }

        MoePSO pso;
        struct { id<MTLComputePipelineState> __strong* p; const char* n; } defs[] = {
            {&pso.router, "moe_router_logits"}, {&pso.select, "moe_select_union"},
            {&pso.gateup, "moe_gate_up_swiglu_q3_union"}, {&pso.down, "moe_down_accum_q3_union"},
            {&pso.shgu, "moe_shared_gate_up_q8"}, {&pso.fin, "moe_shared_down_reduce_q8"},
        };
        for (auto& d : defs) {
            *d.p = ctx.pipeline("moe.metal", d.n, &err);
            if (!*d.p) { std::printf("pipeline %s failed: %s\n", d.n, err.c_str()); return 1; }
        }
        CHECK(pso.select.maxTotalThreadsPerThreadgroup >= 256, "select kernel max threads %lu",
              (unsigned long)pso.select.maxTotalThreadsPerThreadgroup);

        MoeBufs B;
        if (!B.alloc(ctx)) { std::printf("buffer alloc failed\n"); return 1; }
        Metal4Batch batch;
        if (!batch.init(&ctx, 256 * 1024, &err)) { std::printf("batch init failed: %s\n", err.c_str()); return 1; }

        std::map<int, LayerWeights> layers;
        for (int L : {0, 3, 39}) {
            LayerWeights lw;
            if (!load_layer(ctx, model, L, &lw)) { std::printf("load layer %d failed\n", L); return 1; }
            layers[L] = lw;
        }
        if (g_fail) return 1;

        // ---- golden parity: layers 0 and 3, M = 1 and 4 ----
        for (uint32_t M : {1u, 4u}) {
            std::unordered_map<std::string, NpyArray> npz;
            std::string path = std::string(kGoldenDir) + "subblocks_m" + std::to_string(M) + ".npz";
            if (!load_npz_file(path, &npz, &err)) { std::printf("npz load failed: %s\n", err.c_str()); return 1; }
            for (int L : {0, 3}) {
                std::string p = "l" + std::to_string(L) + "_";
                const char* keys[] = {"mlp_hc_mixed", "moe_router_logits", "moe_topk_idx", "moe_topk_w", "moe_out"};
                bool have = true;
                for (const char* k : keys)
                    if (!npz.count(p + k)) { std::printf("missing key %s%s in %s\n", p.c_str(), k, path.c_str()); have = false; }
                CHECK(have, "L%d M=%u missing npz keys", L, M);
                if (!have) continue;
                std::vector<float> x = npz[p + "mlp_hc_mixed"].to_f32_vec();
                std::vector<float> rl = npz[p + "moe_router_logits"].to_f32_vec();
                std::vector<float> rw = npz[p + "moe_topk_w"].to_f32_vec();
                std::vector<float> ro = npz[p + "moe_out"].to_f32_vec();
                std::vector<int> ri = to_ints(npz[p + "moe_topk_idx"]);
                CHECK(x.size() == size_t(M) * HID && ro.size() == size_t(M) * HID && ri.size() == size_t(M) * TOPK &&
                          rw.size() == size_t(M) * TOPK && rl.size() == size_t(M) * NEXP,
                      "L%d M=%u unexpected golden shapes", L, M);
                if (g_fail) return 1;
                double ms = 0;
                bool ok = run_moe(batch, pso, B, layers[L], x.data(), M, &ms);
                CHECK(ok, "L%d M=%u run_moe failed", L, M);
                if (!ok) return 1;
                char tag[32];
                std::snprintf(tag, sizeof(tag), "L%d golden", L);
                compare_case(tag, M, B, ri, rw, ro, &rl, false);
            }
        }

        // ---- layer 39 synthetic (Shard 6 unaligned smoke) vs CPU float reference ----
        for (uint32_t M : {1u, 4u}) {
            std::vector<float> x(size_t(M) * HID);
            uint32_t st = 0x1234567u + M;
            for (float& v : x) {
                st = st * 1664525u + 1013904223u;
                v = (float(st >> 8) / float(1 << 24)) * 2.0f - 1.0f;
            }
            std::vector<float> ro, rw, rl;
            std::vector<int> ri;
            cpu_moe(model, 39, x.data(), M, ro, ri, rw, rl);
            double ms = 0;
            bool ok = run_moe(batch, pso, B, layers[39], x.data(), M, &ms);
            CHECK(ok, "L39 M=%u run_moe failed", M);
            if (!ok) return 1;
            compare_case("L39 synth", M, B, ri, rw, ro, &rl, true);
        }

        // ---- fused M=8 verify parity (L0 & L39 synth, covers shared-expert & multi-token union >2) ----
        {
            id<MTLComputePipelineState> p_r8 = ctx.pipeline("mtp_verify.metal", "moe_router_logits_m8", &err);
            id<MTLComputePipelineState> p_s8 = ctx.pipeline("mtp_verify.metal", "moe_shared_gate_up_q8_m8", &err);
            id<MTLComputePipelineState> p_g8 = ctx.pipeline("mtp_verify.metal", "moe_gate_up_swiglu_q3_m8", &err);
            id<MTLComputePipelineState> p_d8 = ctx.pipeline("mtp_verify.metal", "moe_down_fused_m8", &err);
            CHECK(p_r8 && p_s8 && p_g8 && p_d8, "load m8 MoE pipelines: %s", err.c_str());
            if (p_r8 && p_s8 && p_g8 && p_d8) {
                for (int L : {0, 39}) {
                    constexpr uint32_t M = 8u;
                    std::vector<float> x(size_t(M) * HID);
                    uint32_t st = 0xCAFEBABEu + uint32_t(L);
                    for (float& v : x) {
                        st = st * 1664525u + 1013904223u;
                        v = (float(st >> 8) / float(1 << 24)) * 2.0f - 1.0f;
                    }
                    std::vector<float> ro, rw, rl;
                    std::vector<int> ri;
                    cpu_moe(model, L, x.data(), M, ro, ri, rw, rl);
                    std::memcpy(B.x.data(), x.data(), size_t(M) * HID * 4);
                    std::memset(B.out.data(), 0, size_t(M) * HID * 4);
                    std::memset(B.act.data(), 0xFF, B.act.size);
                    CHECK(batch.begin(&err), "m8 begin");
                    HParams hp{};
                    std::memcpy(hp.t, layers[L].t, sizeof(hp.t));
                    hp.M = M;
                    hp.u_max = TOPK * M;
                    uint64_t up = batch.alloc_uniform(&hp, sizeof(hp));
                    bool ok = (up != 0);
                    {
                        uint64_t a[] = {B.x.gpu_address(), B.logits.gpu_address(), up};
                        ok &= batch.dispatch(p_r8, a, 3, MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1));
                    }
                    {
                        uint64_t a[] = {B.x.gpu_address(), B.s_act.gpu_address(), B.s_scale.gpu_address(), up};
                        ok &= batch.dispatch(p_s8, a, 4, MTLSizeMake(129, 1, 1), MTLSizeMake(128, 1, 1));
                    }
                    batch.barrier();
                    {
                        uint64_t a[] = {B.logits.gpu_address(), B.tk_idx.gpu_address(), B.tk_w.gpu_address(),
                                        B.uniq.gpu_address(),   B.union_w.gpu_address(), B.nuniq.gpu_address(), up};
                        ok &= batch.dispatch(pso.select, a, 7, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    batch.barrier();
                    {
                        uint64_t a[] = {B.uniq.gpu_address(), B.nuniq.gpu_address(), B.x.gpu_address(),
                                        B.act.gpu_address(),  up,                    B.union_w.gpu_address()};
                        ok &= batch.dispatch(p_g8, a, 6, MTLSizeMake(128, hp.u_max, 1), MTLSizeMake(128, 1, 1));
                    }
                    batch.barrier();
                    {
                        uint64_t a[] = {B.uniq.gpu_address(), B.nuniq.gpu_address(), B.union_w.gpu_address(),
                                        B.act.gpu_address(),  B.s_act.gpu_address(), B.s_scale.gpu_address(),
                                        B.out.gpu_address(),  up};
                        ok &= batch.dispatch(p_d8, a, 8, MTLSizeMake(256, 1, 1), MTLSizeMake(64, 1, 1));
                    }
                    CHECK(ok && batch.end_and_wait(nullptr, &err), "L%d M=8 fused run: %s", L, err.c_str());
                    char tag[32];
                    std::snprintf(tag, sizeof(tag), "L%d fused_m8", L);
                    compare_case(tag, M, B, ri, rw, ro, &rl, true);
                }
                // ---- MoDES pruning verification (M=8 fused, noren & renorm) ----
                for (bool renorm : {false, true}) {
                    for (int L : {0, 39}) {
                        constexpr uint32_t M = 8u;
                        constexpr float kTau = 0.09f;
                        constexpr uint32_t kMinK = 4u;
                        std::vector<float> x(size_t(M) * HID);
                        uint32_t st = 0xDEADBEEFu + uint32_t(L) + (renorm ? 99u : 0u);
                        for (float& v : x) {
                            st = st * 1664525u + 1013904223u;
                            v = (float(st >> 8) / float(1 << 24)) * 2.0f - 1.0f;
                        }
                        std::vector<float> ro, rw, rl;
                        std::vector<int> ri;
                        cpu_moe(model, L, x.data(), M, ro, ri, rw, rl, kTau, kMinK, renorm);
                        std::set<uint32_t> expected_uniq;
                        for (size_t i = 0; i < ri.size(); ++i)
                            if (rw[i] != 0.0f) expected_uniq.insert(uint32_t(ri[i]));
                        std::memcpy(B.x.data(), x.data(), size_t(M) * HID * 4);
                        std::memset(B.out.data(), 0, size_t(M) * HID * 4);
                        std::memset(B.act.data(), 0xFF, B.act.size);
                        CHECK(batch.begin(&err), "modes begin");
                        HParams hp{};
                        std::memcpy(hp.t, layers[L].t, sizeof(hp.t));
                        hp.M = M;
                        hp.u_max = TOPK * M;
                        std::memcpy(&hp.p0, &kTau, sizeof(float));
                        hp.p1 = (renorm ? 16u : 0u) | kMinK;
                        uint64_t up = batch.alloc_uniform(&hp, sizeof(hp));
                        bool ok = (up != 0);
                        {
                            uint64_t a[] = {B.x.gpu_address(), B.logits.gpu_address(), up};
                            ok &= batch.dispatch(p_r8, a, 3, MTLSizeMake(64, 1, 1), MTLSizeMake(128, 1, 1));
                        }
                        {
                            uint64_t a[] = {B.x.gpu_address(), B.s_act.gpu_address(), B.s_scale.gpu_address(), up};
                            ok &= batch.dispatch(p_s8, a, 4, MTLSizeMake(129, 1, 1), MTLSizeMake(128, 1, 1));
                        }
                        batch.barrier();
                        {
                            uint64_t a[] = {B.logits.gpu_address(), B.tk_idx.gpu_address(), B.tk_w.gpu_address(),
                                            B.uniq.gpu_address(),   B.union_w.gpu_address(), B.nuniq.gpu_address(), up};
                            ok &= batch.dispatch(pso.select, a, 7, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                        }
                        batch.barrier();
                        {
                            uint64_t a[] = {B.uniq.gpu_address(), B.nuniq.gpu_address(), B.x.gpu_address(),
                                            B.act.gpu_address(),  up,                    B.union_w.gpu_address()};
                            ok &= batch.dispatch(p_g8, a, 6, MTLSizeMake(128, hp.u_max, 1), MTLSizeMake(128, 1, 1));
                        }
                        batch.barrier();
                        {
                            uint64_t a[] = {B.uniq.gpu_address(), B.nuniq.gpu_address(), B.union_w.gpu_address(),
                                            B.act.gpu_address(),  B.s_act.gpu_address(), B.s_scale.gpu_address(),
                                            B.out.gpu_address(),  up};
                            ok &= batch.dispatch(p_d8, a, 8, MTLSizeMake(256, 1, 1), MTLSizeMake(64, 1, 1));
                        }
                        CHECK(ok && batch.end_and_wait(nullptr, &err), "L%d MoDES run: %s", L, err.c_str());
                        const uint32_t gpu_nu = reinterpret_cast<const uint32_t*>(B.nuniq.data())[0];
                        const uint32_t* gpu_u = reinterpret_cast<const uint32_t*>(B.uniq.data());
                        std::set<uint32_t> gpu_uset(gpu_u, gpu_u + std::min(gpu_nu, M * TOPK));
                        CHECK(gpu_nu == expected_uniq.size() && gpu_uset == expected_uniq,
                              "L%d MoDES(%s) unique mismatch: gpu_nu=%u cpu_nu=%zu",
                              L, renorm ? "renorm" : "noren", gpu_nu, expected_uniq.size());
                        char tag[40];
                        std::snprintf(tag, sizeof(tag), "L%d MoDES_%s", L, renorm ? "renorm" : "noren");
                        compare_case(tag, M, B, ri, rw, ro, &rl, true);
                    }
                }
            }
        }

        // ---- benchmark: layer 0 MoE (warmup 5, 20 timed iterations) ----
        {
            std::unordered_map<std::string, NpyArray> npz1, npz4;
            if (load_npz_file(std::string(kGoldenDir) + "subblocks_m1.npz", &npz1, &err) &&
                load_npz_file(std::string(kGoldenDir) + "subblocks_m4.npz", &npz4, &err)) {
                for (uint32_t M : {1u, 4u}) {
                    std::vector<float> x = (M == 1 ? npz1 : npz4)["l0_mlp_hc_mixed"].to_f32_vec();
                    const double target = (M == 1) ? 0.30 : 0.50;
                    for (int i = 0; i < 5; ++i) {
                        double ms;
                        if (!run_moe(batch, pso, B, layers[0], x.data(), M, &ms)) { ++g_fail; break; }
                    }
                    double tot = 0, enc = 0, mn = 1e9;
                    for (int i = 0; i < 20; ++i) {
                        double ms = 0, em = 0;
                        if (!run_moe(batch, pso, B, layers[0], x.data(), M, &ms, &em)) { ++g_fail; break; }
                        tot += ms; enc += em; mn = std::min(mn, ms);
                    }
                    std::printf("bench L0 MoE M=%u: %.3f ms/layer avg, %.3f min (commit+wait; encode %.3f ms) "
                                "[info target <= %.2f ms: %s]\n",
                                M, tot / 20.0, mn, enc / 20.0, target, (tot / 20.0 <= target) ? "met" : "not met");
                }
            } else {
                std::printf("bench skipped: %s\n", err.c_str());
                ++g_fail;
            }
        }

        std::printf(g_fail ? "test_moe: FAIL (%d)\n" : "test_moe: PASS\n", g_fail);
        return g_fail ? 1 : 0;
    }
}
