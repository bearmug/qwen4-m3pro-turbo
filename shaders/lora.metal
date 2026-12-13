// lora.metal - unmerged FP16 LoRA delta:  y[m, n] += scale * sum_k ( sum_i x[m, i] * A[k, i] ) * B[n, k]
// x, z, y are FP32; A [r, K] and B [N, r] are FP16 (possibly 2-byte aligned only -> packed loads).
// Two stages: lora_a_* (z = x @ A^T, [M, r]) then lora_b_add_* (y += scale * z @ B^T).
// *_m6 kernels serve M <= 6 (decode / spec-verify), *_prefill kernels serve any M.
#include <metal_stdlib>
using namespace metal;

struct LoraParams {
    uint M;
    uint K;
    uint N;
    uint r;
    float scale;
    uint p0;
    uint p1;
    uint p2;
};

// ---------------------------------------------------------------------------------------------
// Stage A, M <= 6: one simdgroup per rank row; A[r_idx, :] is read once for all M rows.
// grid = (ceil(r / 4), 1, 1), tg = 128.
// ---------------------------------------------------------------------------------------------
kernel void lora_a_m6(
    device const float* x            [[buffer(0)]],
    device const half* A             [[buffer(1)]],
    device float* z                  [[buffer(2)]],
    constant LoraParams& p           [[buffer(3)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint ri = tg * 4u + sg;
    if (ri >= p.r) return;
    device const packed_half4* a4 = reinterpret_cast<device const packed_half4*>(A + static_cast<ulong>(ri) * p.K);
    float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint K4 = p.K >> 2;
    for (uint i4 = lane; i4 < K4; i4 += 32u) {
        const float4 a = float4(a4[i4]);
        for (uint m = 0; m < 6u; ++m) {
            if (m < p.M) {
                const float4 xv = *reinterpret_cast<device const float4*>(x + static_cast<ulong>(m) * p.K + (i4 << 2));
                acc[m] += dot(xv, a);
            }
        }
    }
    for (uint m = 0; m < 6u; ++m) {
        const float s = simd_sum(acc[m]);
        if (lane == 0u && m < p.M) z[m * p.r + ri] = s;
    }
}

// ---------------------------------------------------------------------------------------------
// Stage B, M <= 6: each thread owns one output row n for all M tokens. grid = (ceil(N / 128), 1, 1), tg = 128.
// ---------------------------------------------------------------------------------------------
kernel void lora_b_add_m6(
    device const float* z            [[buffer(0)]],
    device const half* B             [[buffer(1)]],
    device float* y                  [[buffer(2)]],
    constant LoraParams& p           [[buffer(3)]],
    uint tg                          [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    threadgroup float zt[6 * 64];
    if (p.r == 0u || p.r > 64u) return;
    const uint mr = p.M * p.r;
    for (uint t = tid; t < 6u * 64u; t += 128u) zt[t] = (t < mr) ? z[t] : 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = tg * 128u + tid;
    if (n >= p.N) return;
    device const half* b = B + static_cast<ulong>(n) * p.r;
    float acc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint k = 0; k < p.r; ++k) {
        const float bv = float(b[k]);
        for (uint m = 0; m < 6u; ++m) acc[m] += zt[m * p.r + k] * bv;
    }
    for (uint m = 0; m < 6u; ++m) {
        if (m < p.M) y[static_cast<ulong>(m) * p.N + n] += p.scale * acc[m];
    }
}

// ---------------------------------------------------------------------------------------------
// Stage A, general M: tile of 16 tokens x 4 rank rows (1 per simdgroup); A row reused across the 16 tokens.
// grid = (ceil(r / 4), ceil(M / 16), 1), tg = 128.
// ---------------------------------------------------------------------------------------------
kernel void lora_a_prefill(
    device const float* x            [[buffer(0)]],
    device const half* A             [[buffer(1)]],
    device float* z                  [[buffer(2)]],
    constant LoraParams& p           [[buffer(3)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint ri = tg.x * 4u + sg;
    if (ri >= p.r) return;
    const uint m0 = tg.y * 16u;
    const uint mn = min(16u, p.M - m0);
    device const packed_half4* a4 = reinterpret_cast<device const packed_half4*>(A + static_cast<ulong>(ri) * p.K);
    float acc[16];
    for (uint j = 0; j < 16u; ++j) acc[j] = 0.f;
    const uint K4 = p.K >> 2;
    for (uint i4 = lane; i4 < K4; i4 += 32u) {
        const float4 a = float4(a4[i4]);
        for (uint j = 0; j < 16u; ++j) {
            if (j < mn) {
                const float4 xv =
                    *reinterpret_cast<device const float4*>(x + static_cast<ulong>(m0 + j) * p.K + (i4 << 2));
                acc[j] += dot(xv, a);
            }
        }
    }
    for (uint j = 0; j < 16u; ++j) {
        const float s = simd_sum(acc[j]);
        if (lane == 0u && j < mn) z[(m0 + j) * p.r + ri] = s;
    }
}

// ---------------------------------------------------------------------------------------------
// Stage B, general M: tile of 16 tokens x 64 output rows (one thread per output row).
// grid = (ceil(N / 64), ceil(M / 16), 1), tg = 64.
// ---------------------------------------------------------------------------------------------
kernel void lora_b_add_prefill(
    device const float* z            [[buffer(0)]],
    device const half* B             [[buffer(1)]],
    device float* y                  [[buffer(2)]],
    constant LoraParams& p           [[buffer(3)]],
    uint2 tg                         [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    threadgroup float zt[16 * 64];
    if (p.r == 0u || p.r > 64u) return;
    const uint m0 = tg.y * 16u;
    const uint mn = min(16u, p.M - m0);
    const uint cnt = mn * p.r;
    for (uint t = tid; t < 16u * 64u; t += 64u) zt[t] = (t < cnt) ? z[m0 * p.r + t] : 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = tg.x * 64u + tid;
    if (n >= p.N) return;
    device const half* b = B + static_cast<ulong>(n) * p.r;
    float acc[16];
    for (uint j = 0; j < 16u; ++j) acc[j] = 0.f;
    for (uint k = 0; k < p.r; ++k) {
        const float bv = float(b[k]);
        for (uint j = 0; j < 16u; ++j) acc[j] += zt[j * p.r + k] * bv;
    }
    for (uint j = 0; j < 16u; ++j) {
        if (j < mn) y[static_cast<ulong>(m0 + j) * p.N + n] += p.scale * acc[j];
    }
}
