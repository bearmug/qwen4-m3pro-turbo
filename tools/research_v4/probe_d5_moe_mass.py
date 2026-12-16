#!/usr/bin/env python3
"""Dir 5 Q4MC MoE Router Mass-Adaptive Sparsity Analyzer.

Parses Q4MC v1 binary (little-endian, layer-major):
  header (24 B): char magic[4]="Q4MC"; u32 version=1; u32 n_layers; u32 n_tokens;
                 u32 hidden; u32 top_k=8
  per layer l: u16 x_in[n_tokens*hidden] fp16, u8 topk_ids[n_tokens*8],
               u16 topk_w[n_tokens*8] fp16 (normalized router weights)

Usage:
  python3 tools/research_v4/probe_d5_moe_mass.py --calib <path.bin> --out <results.json>
  python3 tools/research_v4/probe_d5_moe_mass.py --selftest
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

MAGIC = b"Q4MC"
HEADER_FMT = "<4sIIIII"  # magic, version, n_layers, n_tokens, hidden, top_k
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 24

# Assumptions from task spec
MOE_FRACTION_COLD_PREFILL = 0.299
VERIFY_BYTES_PER_EXPERT_MB = 1.376
N_EXPERTS = 256


def parse_header(f):
    raw = f.read(HEADER_SIZE)
    if len(raw) != HEADER_SIZE:
        raise ValueError("file too small for Q4MC v1 header")
    magic, version, n_layers, n_tokens, hidden, top_k = struct.unpack(HEADER_FMT, raw)
    if magic != MAGIC:
        raise ValueError(f"bad magic: {magic!r}")
    if version != 1:
        raise ValueError(f"unsupported version {version}")
    if top_k != 8:
        raise ValueError(f"expected top_k=8, got {top_k}")
    return version, n_layers, n_tokens, hidden, top_k


def layer_offsets(n_layers, n_tokens, hidden, top_k):
    """Byte offset of each layer's ids and weights block (x_in skipped via seek)."""
    x_bytes = n_tokens * hidden * 2
    ids_bytes = n_tokens * top_k
    w_bytes = n_tokens * top_k * 2
    layer_stride = x_bytes + ids_bytes + w_bytes
    offs = []
    for l in range(n_layers):
        base = HEADER_SIZE + l * layer_stride
        offs.append((base + x_bytes, base + x_bytes + ids_bytes, base + x_bytes + ids_bytes + w_bytes))
    return offs, layer_stride


def read_layer(f, ids_off, w_off, n_tokens, top_k):
    f.seek(ids_off)
    ids = np.frombuffer(f.read(n_tokens * top_k), dtype=np.uint8).reshape(n_tokens, top_k)
    f.seek(w_off)
    w = np.frombuffer(f.read(n_tokens * top_k * 2), dtype="<f2").reshape(n_tokens, top_k)
    return ids, w.astype(np.float64)


def sorted_weights(w):
    """Sort each token's weights descending (stable, handles non-monotonicity)."""
    return np.sort(w, axis=1)[:, ::-1]


def cumulative_mass(ws):
    return np.cumsum(ws, axis=1)  # (n_tokens, 8)


def analyze(calib_path):
    with open(calib_path, "rb") as f:
        version, n_layers, n_tokens, hidden, top_k = parse_header(f)
        offs, layer_stride = layer_offsets(n_layers, n_tokens, hidden, top_k)

        all_cum = []
        per_layer_mean_k = []
        per_layer_mean_mass = []
        per_layer_unique = []
        for l in range(n_layers):
            ids_off, w_off, _ = offs[l]
            ids, w = read_layer(f, ids_off, w_off, n_tokens, top_k)
            ws = sorted_weights(w)
            cum = cumulative_mass(ws)
            all_cum.append(cum)
            per_layer_mean_mass.append(float(cum[:, -1].mean()))
            per_layer_unique.append(int(len(np.unique(ids))))

        cum = np.concatenate(all_cum, axis=0)  # (n_tokens*n_layers, 8)

        # (a) cumulative routed mass at fixed K
        fixed_k = {}
        for k in range(1, 9):
            m = cum[:, k - 1]
            fixed_k[str(k)] = {
                "mean": float(m.mean()),
                "p10": float(np.percentile(m, 10)),
                "p50": float(np.percentile(m, 50)),
            }
        per_layer_mean_mass_k8 = [float(c[:, 7].mean()) for c in all_cum]

        # (b) mass-adaptive K policies
        taus = [0.90, 0.95, 0.96, 0.97, 0.98, 0.99]
        policies = {}
        for policy_name, kset in (("continuous_1_8", list(range(1, 9))), ("discrete_4_6_8", [4, 6, 8])):
            for tau in taus:
                key = f"{policy_name}_tau_{tau}"
                ks = np.array(kset)
                # smallest K in set whose cumulative mass >= tau
                meets = cum[:, ks - 1] >= tau  # (n_tokens_total, len(kset))
                reached = meets.any(axis=1)
                first_idx = np.where(reached, np.argmax(meets, axis=1), len(kset) - 1)
                k_chosen = ks[first_idx]
                mass_chosen = cum[np.arange(len(cum)), ks[first_idx] - 1]
                # per-layer mean K
                n_per_layer = n_tokens
                pl_mean_k = [float(k_chosen[i * n_per_layer:(i + 1) * n_per_layer].mean())
                             for i in range(n_layers)]
                third = n_layers // 3
                def mean_safe(sl):
                    return float(np.mean(sl)) if len(sl) else 0.0
                policies[key] = {
                    "mean_K": float(k_chosen.mean()),
                    "mean_retained_mass": float(mass_chosen.mean()),
                    "per_layer_mean_K": pl_mean_k,
                    "per_layer_mean_K_early_third": mean_safe(pl_mean_k[:third]),
                    "per_layer_mean_K_mid_third": mean_safe(pl_mean_k[third:2 * third]),
                    "per_layer_mean_K_late_third": mean_safe(pl_mean_k[2 * third:]),
                    "per_layer_mean_K_min": float(min(pl_mean_k)),
                    "per_layer_mean_K_max": float(max(pl_mean_k)),
                    "min_layer": int(np.argmin(pl_mean_k)),
                    "max_layer": int(np.argmax(pl_mean_k)),
                    "k_distribution_pct": {str(k): float((k_chosen == k).mean() * 100.0) for k in kset},
                }

        # (c) unique-expert reduction factor + bandwidth savings
        # baseline: all 8 experts routed per token; adaptive: mean_K experts per token
        key97 = "discrete_4_6_8_tau_0.97"
        mean_k97 = policies[key97]["mean_K"]
        reduction_factor = 8.0 / mean_k97
        # verify: 1.376 MB/expert; cold prefill: routed MoE = 29.9% of cold prefill
        verify_savings_pct = (1.0 - mean_k97 / 8.0) * 100.0
        cold_prefill_savings_pct = MOE_FRACTION_COLD_PREFILL * (1.0 - mean_k97 / 8.0) * 100.0
        bandwidth = {
            "verify_MB_per_expert": VERIFY_BYTES_PER_EXPERT_MB,
            "verify_savings_pct": verify_savings_pct,
            "moe_fraction_cold_prefill": MOE_FRACTION_COLD_PREFILL,
            "cold_prefill_savings_pct_of_total": cold_prefill_savings_pct,
            "unique_expert_reduction_factor": reduction_factor,
        }

        # (d) verdict at tau=0.97, K in {4,6,8}
        verdict = "GO" if (mean_k97 <= 5.5 and policies[key97]["mean_retained_mass"] >= 0.97) else "KILL"

        return {
            "format": "Q4MC v1",
            "n_layers": n_layers,
            "n_tokens": n_tokens,
            "hidden": hidden,
            "top_k": top_k,
            "fixed_k_cumulative_mass": fixed_k,
            "per_layer_mean_mass_k8": per_layer_mean_mass_k8,
            "per_layer_unique_experts": per_layer_unique,
            "adaptive_policies": policies,
            "bandwidth": bandwidth,
            "verdict_tau_0.97": verdict,
        }


def selftest():
    """Synthetic 2-layer Q4MC v1 file with exact known numbers."""
    path = "/tmp/probe_d5_moe_mass_selftest.bin"
    n_tokens, hidden, top_k, n_layers = 3, 4, 8, 2
    # weights per token (rows), all exactly representable in fp16, each summing to 1:
    # t0 cum: .5,.75,.875,.9375,.96875,.984375,.9921875,1
    # t1 cum: .75,.9375,.96875,.984375,.9921875,.99609375,1,1
    # t2 cum: .5,.75,.9375,.96875,.984375,.9921875,.99609375,1
    rows = [
        [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.0078125],
        [0.75, 0.1875, 0.03125, 0.015625, 0.0078125, 0.00390625, 0.00390625, 0.0],
        [0.5, 0.25, 0.1875, 0.03125, 0.015625, 0.0078125, 0.00390625, 0.00390625],
    ]
    ids = [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [10, 11, 12, 13, 14, 15, 16, 17],
        [0, 1, 2, 3, 4, 5, 6, 7],
    ]
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<IIIII", 1, n_layers, n_tokens, hidden, top_k))
        for l in range(n_layers):
            # x_in: fp16 zeros
            f.write(np.zeros(n_tokens * hidden, dtype="<f2").tobytes())
            f.write(np.array(ids, dtype=np.uint8).tobytes())
            f.write(np.array(rows, dtype="<f2").tobytes())

    res = analyze(path)
    os.remove(path)

    # Expected: sorted desc rows are same as rows (already descending).
    # fixed K=1 mean = (0.5+0.75+0.5)/3 = 1.75/3
    assert abs(res["fixed_k_cumulative_mass"]["1"]["mean"] - 1.75 / 3) < 1e-9
    # K=2 mean = (0.75+0.9375+0.75)/3 = 2.4375/3
    assert abs(res["fixed_k_cumulative_mass"]["2"]["mean"] - 2.4375 / 3) < 1e-9
    # K=8 mean = 1.0
    assert abs(res["fixed_k_cumulative_mass"]["8"]["mean"] - 1.0) < 1e-9
    # discrete tau=0.97, set {4,6,8}: t0 mass@4=.9375<.97, @6=.984375>=.97 -> K=6;
    # t1 mass@4=.984375>=.97 -> K=4; t2 mass@4=.96875<.97, @6=.9921875 -> K=6
    pol = res["adaptive_policies"]["discrete_4_6_8_tau_0.97"]
    assert abs(pol["k_distribution_pct"]["4"] - 100.0 / 3.0) < 1e-9, pol["k_distribution_pct"]
    assert abs(pol["k_distribution_pct"]["6"] - 200.0 / 3.0) < 1e-9
    assert pol["k_distribution_pct"]["8"] == 0.0
    assert abs(pol["mean_K"] - 16.0 / 3.0) < 1e-9
    # mean retained mass: (0.984375 + 0.984375 + 0.9921875)/3
    assert abs(pol["mean_retained_mass"] - (0.984375 + 0.984375 + 0.9921875) / 3) < 1e-9
    # continuous tau=0.97: t0 K=6, t1 K=4, t2 K=5 -> mean K = 15/3 = 5
    polc = res["adaptive_policies"]["continuous_1_8_tau_0.97"]
    assert abs(polc["mean_K"] - 5.0) < 1e-9
    # verdict: mean_K = 16/3 = 5.333 <= 5.5 and mass 0.9869 >= 0.97 -> GO
    assert res["verdict_tau_0.97"] == "GO"
    print("SELFTEST PASS")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Q4MC MoE router mass-adaptive sparsity analyzer")
    ap.add_argument("--calib", help="Q4MC v1 binary path")
    ap.add_argument("--out", help="results JSON path")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    if not args.calib or not args.out:
        ap.error("--calib and --out are required (or use --selftest)")

    res = analyze(args.calib)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)

    pol = res["adaptive_policies"]["discrete_4_6_8_tau_0.97"]
    print(f"Q4MC v1: {res['n_layers']} layers x {res['n_tokens']} tokens")
    print(f"fixed-K mass mean: K=1 {res['fixed_k_cumulative_mass']['1']['mean']:.4f}, "
          f"K=4 {res['fixed_k_cumulative_mass']['4']['mean']:.4f}, "
          f"K=8 {res['fixed_k_cumulative_mass']['8']['mean']:.4f}")
    print(f"adaptive tau=0.97 K{{4,6,8}}: mean_K={pol['mean_K']:.3f}, "
          f"mean_mass={pol['mean_retained_mass']:.4f}")
    print(f"K distribution: " + ", ".join(f"K={k}: {v:.1f}%" for k, v in pol["k_distribution_pct"].items()))
    print(f"unique-expert reduction factor: {res['bandwidth']['unique_expert_reduction_factor']:.3f}x; "
          f"verify savings {res['bandwidth']['verify_savings_pct']:.1f}%; "
          f"cold-prefill savings {res['bandwidth']['cold_prefill_savings_pct_of_total']:.1f}%")
    print(f"VERDICT (tau=0.97): {res['verdict_tau_0.97']}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
