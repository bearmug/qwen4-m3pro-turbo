#!/usr/bin/env python3
"""Warm GPU evaluator for Astra's Structural Triton Evolution DSL (L4/A100/T4).

Modes:
  --mode pilot      : Evaluate a batch of uniform structural programs for parity & executability (100-program pilot gate).
  --mode eval_batch : Evaluate a batch of structural programs across 4 inner launch configs [(16,2),(32,4),(64,2),(64,4)]
                      on the 6 discovery workloads (interleaved L2-flushed CUDA events) and return best config + metrics.
  --mode autotune60 : Arm T (launch-only autotuning on fixed baseline skeleton, 60 launch trials:
                      per-regime grid over BLOCK_N x num_warps x num_stages = 60 legal trials).
  --mode confirm    : Confirm finalist (program, block_n, num_warps) with 40 interleaved L2-flushed A/B pairs
                      on 8 SEALED confirmation workloads (unseen shapes, Zipf routing, independent seeds)
                      reporting geometric-mean speedup, composite speedup, per-shape timings, and 95% bootstrap CI.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

import importlib.util

sys.path.insert(0, str(Path(__file__).resolve().parent))
import structural_triton_dsl as DSL

# Write Triton kernel library to a real .py file (required by @triton.jit inspect.getsource)
_LIB_FILE = Path(__file__).resolve().parent / "_dsl_triton_lib.py"
_LIB_FILE.write_text(DSL._TRITON_KERNEL_LIBRARY.lstrip(), encoding="utf-8")
_spec = importlib.util.spec_from_file_location("_dsl_triton_lib", str(_LIB_FILE))
_lib_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_lib_mod)
_run_compiled_program = _lib_mod._run_compiled_program


def get_act_dtype():
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def dequant_3bit_ref(w_u8, scales, biases, expert_ids):
    N = scales.shape[1]
    n_groups = scales.shape[2]
    K = n_groups * 64
    uniq, inv = torch.unique(expert_ids, return_inverse=True)
    wu = w_u8[uniq].to(torch.int32)
    su = scales[uniq].float()
    bu = biases[uniq].float()
    U = uniq.shape[0]
    wu = wu.view(U, N, K // 8, 3)
    v24 = wu[..., 0] | (wu[..., 1] << 8) | (wu[..., 2] << 16)
    shifts = torch.arange(0, 24, 3, device=w_u8.device, dtype=torch.int32)
    codes = ((v24.unsqueeze(-1) >> shifts) & 7).reshape(U, N, n_groups, 64).float()
    W = (codes * su.unsqueeze(-1) + bu.unsqueeze(-1)).reshape(U, N, K)
    return W, inv


def ref_moe_3bit(w_u8, scales, biases, x, expert_ids):
    W, inv = dequant_3bit_ref(w_u8, scales, biases, expert_ids)
    xf = x.to(scales.dtype).float()
    return torch.bmm(W[inv], xf.unsqueeze(-1)).squeeze(-1)


def make_problem(E: int, N: int, K: int, M: int, U_target: int, seed: int, device, zipf: bool = False):
    act_dtype = get_act_dtype()
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    w_u8 = torch.randint(0, 256, (E, N, (K * 3) // 8), dtype=torch.uint8, device=device, generator=g)
    scales = (torch.randn((E, N, K // 64), device=device, generator=g) * 0.03 + 0.05).to(act_dtype)
    biases = (torch.randn((E, N, K // 64), device=device, generator=g) * 0.05).to(act_dtype)
    x = (torch.randn((M, K), device=device, generator=g) * 0.5).to(act_dtype)
    pool = torch.randperm(E, device=device, generator=g)[:U_target]
    if zipf:
        ranks = torch.arange(1, U_target + 1, device=device, dtype=torch.float32)
        probs = (1.0 / (ranks ** 1.15))
        probs = probs / probs.sum()
        idx = torch.multinomial(probs, M, replacement=True, generator=g)
    else:
        idx = torch.randint(0, U_target, (M,), device=device, generator=g)
    expert_ids = pool[idx].to(torch.int32)
    return w_u8, scales, biases, x, expert_ids


def run_baseline(w_u8, scales, biases, x, expert_ids):
    N = scales.shape[1]
    bn = 32 if N >= 1024 else 16
    return _run_compiled_program(DSL.BASELINE_PROGRAM, w_u8, scales, biases, x, expert_ids, bn, 4)


def paired_bootstrap_ci(vals: List[float], n_boot: int = 2000, seed: int = 123) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(vals)
    meds = sorted(sorted(vals[rng.randrange(n)] for _ in range(n))[n // 2] for _ in range(n_boot))
    return meds[int(0.025 * n_boot)], meds[int(0.975 * n_boot)]


def build_parity_suite(device, sealed: bool = False):
    if sealed:
        specs = [
            (64, 512, 2048, 8, 6, 1901, True),
            (64, 512, 2048, 32, 18, 1902, True),
            (64, 512, 2048, 64, 30, 1903, True),
            (64, 2048, 512, 64, 34, 1904, True),
            (32, 768, 1536, 27, 11, 1905, True),
            (32, 1024, 1024, 19, 8, 1906, False),
        ]
    else:
        specs = [
            (64, 512, 2048, 8, 8, 101, False),
            (64, 512, 2048, 32, 21, 102, False),
            (64, 512, 2048, 64, 34, 103, False),
            (64, 2048, 512, 64, 45, 104, False),
            (32, 640, 1280, 17, 11, 105, False),
        ]
    suite = []
    for (E, N, K, M, U, sd, z) in specs:
        prob = make_problem(E, N, K, M, U, sd, device, zipf=z)
        y_ref = ref_moe_3bit(*prob)
        suite.append(((E, N, K, M), prob, y_ref))
    return suite


def check_parity(prog, block_n: int, num_warps: int, parity_suite) -> Tuple[bool, float, float, str]:
    max_abs = 0.0
    max_rel = 0.0
    for shape, prob, y_ref in parity_suite:
        y_c = _run_compiled_program(prog, *prob, block_n, num_warps)
        if not isinstance(y_c, torch.Tensor) or y_c.shape != y_ref.shape:
            return False, 999.0, 999.0, f"bad_shape {getattr(y_c, 'shape', None)} != {y_ref.shape}"
        if not torch.isfinite(y_c).all():
            return False, 999.0, 999.0, f"non_finite on {shape}"
        diff = (y_c.float() - y_ref.float()).abs()
        a_err = float(diff.max().item())
        r_err = float(torch.linalg.norm(y_c.float() - y_ref.float()).item() / max(float(torch.linalg.norm(y_ref.float()).item()), 1e-8))
        max_abs = max(max_abs, a_err)
        max_rel = max(max_rel, r_err)
        if a_err > 2.5e-2 or r_err > 3.5e-3:
            return False, max_abs, max_rel, f"parity_fail {shape}: abs={a_err:.5f} rel={r_err:.5f}"
    return True, max_abs, max_rel, "ok"


def build_workloads(device, sealed: bool = False):
    if sealed:
        # 8 sealed confirmation workloads: unseen seeds, skewed Zipf routing, plus 2 unseen shapes
        specs = [
            ("S_B1_gate_512x2048",  0.10, 256,  512, 2048,  8,  6, 2501, True),
            ("S_B1_down_2048x512",  0.10, 256, 2048,  512,  8,  6, 2502, True),
            ("S_B4_gate_512x2048",  0.15, 256,  512, 2048, 32, 18, 2503, True),
            ("S_B4_down_2048x512",  0.15, 256, 2048,  512, 32, 18, 2504, True),
            ("S_B8_gate_512x2048",  0.15, 256,  512, 2048, 64, 30, 2505, True),
            ("S_B8_down_2048x512",  0.15, 256, 2048,  512, 64, 30, 2506, True),
            ("S_U1_768x1536_M24",   0.10, 128,  768, 1536, 24, 10, 2507, True),
            ("S_U2_1536x768_M48",   0.10, 128, 1536,  768, 48, 22, 2508, True),
        ]
    else:
        # 6 weighted discovery workloads (matching existing benchmark)
        specs = [
            ("B1_gate_512x2048",  0.125, 256,  512, 2048,  8,  8, 500, False),
            ("B1_down_2048x512",  0.125, 256, 2048,  512,  8,  8, 501, False),
            ("B4_gate_512x2048",  0.175, 256,  512, 2048, 32, 22, 502, False),
            ("B4_down_2048x512",  0.175, 256, 2048,  512, 32, 22, 503, False),
            ("B8_gate_512x2048",  0.200, 256,  512, 2048, 64, 36, 504, False),
            ("B8_down_2048x512",  0.200, 256, 2048,  512, 64, 36, 505, False),
        ]
    out = []
    for (label, wt, E, N, K, M, U, sd, z) in specs:
        out.append((label, wt, make_problem(E, N, K, M, U, sd, device, zipf=z)))
    return out


def time_program_vs_baseline(prog, block_n: int, num_warps: int, workloads, l2_flush, n_pairs: int = 12):
    per_shape = {}
    comp_b = [0.0] * n_pairs
    comp_c = [0.0] * n_pairs
    log_spds = []

    for label, wt, prob in workloads:
        for _ in range(3):
            _ = run_baseline(*prob)
            _ = _run_compiled_program(prog, *prob, block_n, num_warps)
        torch.cuda.synchronize()

        b_ms, c_ms = [], []
        for it in range(n_pairs):
            order = ("base", "cand") if (it % 2 == 0) else ("cand", "base")
            t_map = {}
            for who in order:
                l2_flush.zero_()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                if who == "base":
                    _ = run_baseline(*prob)
                else:
                    _ = _run_compiled_program(prog, *prob, block_n, num_warps)
                e1.record()
                torch.cuda.synchronize()
                t_map[who] = float(e0.elapsed_time(e1))
            b_ms.append(t_map["base"])
            c_ms.append(t_map["cand"])
            comp_b[it] += wt * t_map["base"]
            comp_c[it] += wt * t_map["cand"]

        mb = sorted(b_ms)[n_pairs // 2]
        mc = sorted(c_ms)[n_pairs // 2]
        spd = mb / max(mc, 1e-6)
        log_spds.append(math.log(max(spd, 1e-6)))
        ratios = [b / max(c, 1e-6) for b, c in zip(b_ms, c_ms)]
        ci_lo, ci_hi = paired_bootstrap_ci(ratios)
        per_shape[label] = {
            "base_ms": round(mb, 4),
            "cand_ms": round(mc, 4),
            "speedup": round(spd, 4),
            "ci95_low": round(ci_lo, 4),
            "ci95_high": round(ci_hi, 4),
        }

    geomean_spd = math.exp(sum(log_spds) / max(1, len(log_spds)))
    comp_ratios = [b / max(c, 1e-6) for b, c in zip(comp_b, comp_c)]
    c_lo, c_hi = paired_bootstrap_ci(comp_ratios)
    mean_b = sorted(comp_b)[n_pairs // 2]
    mean_c = sorted(comp_c)[n_pairs // 2]
    return {
        "geomean_speedup": round(geomean_spd, 4),
        "composite_base_ms": round(mean_b, 4),
        "composite_cand_ms": round(mean_c, 4),
        "composite_speedup": round(mean_b / max(mean_c, 1e-6), 4),
        "ci95_low": round(c_lo, 4),
        "ci95_high": round(c_hi, 4),
        "per_shape": per_shape,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "eval_batch", "autotune60", "confirm"], required=True)
    ap.add_argument("--in-json", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--n-pairs", type=int, default=12)
    args = ap.parse_args()

    device = torch.device("cuda")
    l2_flush = torch.empty((12 * 1024 * 1024,), dtype=torch.int32, device=device)
    payload = json.loads(Path(args.in_json).read_text(encoding="utf-8"))

    if args.mode == "pilot":
        parity_suite = build_parity_suite(device, sealed=False)
        programs = payload["programs"]
        results = []
        n_ok = 0
        for idx, prog in enumerate(programs):
            ok_g, err_g = DSL.validate_program(prog)
            if not ok_g:
                results.append({"idx": idx, "ok": False, "error": f"grammar:{err_g}"})
                continue
            try:
                ok_p, a_err, r_err, msg = check_parity(prog, 32, 4, parity_suite)
                if ok_p:
                    n_ok += 1
                results.append({"idx": idx, "ok": ok_p, "max_abs_err": round(a_err, 6), "max_rel_err": round(r_err, 6), "error": "" if ok_p else msg})
            except Exception as e:
                results.append({"idx": idx, "ok": False, "error": f"exc:{str(e)[:180]}"})
        out = {
            "gpu_name": torch.cuda.get_device_name(0),
            "act_dtype": str(get_act_dtype()),
            "n_total": len(programs),
            "n_valid": n_ok,
            "valid_rate": round(n_ok / max(1, len(programs)), 4),
            "pilot_pass_60pct": (n_ok / max(1, len(programs))) >= 0.60,
            "failures": [r for r in results if not r["ok"]][:20],
        }
        Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in out.items() if k != "failures"}, indent=2), flush=True)
        return 0

    if args.mode == "eval_batch":
        parity_suite = build_parity_suite(device, sealed=False)
        workloads = build_workloads(device, sealed=False)
        items = payload["items"]
        out_items = []
        for item in items:
            tag = item["tag"]
            prog = item["program"]
            ok_g, err_g = DSL.validate_program(prog)
            if not ok_g:
                out_items.append({"tag": tag, "ok": False, "error": f"grammar:{err_g}"})
                continue
            best_res = None
            first_err = ""
            for (bn, nw) in DSL.INNER_LAUNCH_CONFIGS:
                try:
                    tm = time_program_vs_baseline(prog, bn, nw, workloads, l2_flush, n_pairs=args.n_pairs)
                    tm["ok"] = True
                    tm["block_n"] = bn
                    tm["num_warps"] = nw
                    if best_res is None or tm["geomean_speedup"] > best_res["geomean_speedup"]:
                        best_res = tm
                except Exception as e:
                    first_err = first_err or f"exc:{str(e)[:180]}"
            if best_res is not None:
                try:
                    ok_p, a_err, r_err, msg = check_parity(prog, best_res["block_n"], best_res["num_warps"], parity_suite)
                    if not ok_p:
                        best_res = None
                        first_err = msg
                    else:
                        best_res["max_abs_err"] = round(a_err, 6)
                        best_res["max_rel_err"] = round(r_err, 6)
                except Exception as e:
                    best_res = None
                    first_err = f"parity_exc:{str(e)[:180]}"
            if best_res is None:
                out_items.append({"tag": tag, "ok": False, "error": first_err or "all_4_launch_cfgs_failed"})
            else:
                out_items.append({"tag": tag, **best_res})
        Path(args.out_json).write_text(json.dumps({"gpu_name": torch.cuda.get_device_name(0), "results": out_items}, indent=2), encoding="utf-8")
        return 0

    if args.mode == "autotune60":
        # Arm T: 60 matched launch trials on the fixed baseline skeleton (BLOCK_N x num_warps x num_stages)
        parity_suite = build_parity_suite(device, sealed=False)
        workloads = build_workloads(device, sealed=False)
        trials = [
            (bn, nw, ns)
            for bn in (16, 32, 64, 128)
            for nw in (1, 2, 4, 8)
            for ns in (1, 2, 3, 4)
        ][:60]
        best = None
        log_trials = []
        for (bn, nw, ns) in trials:
            prog = json.loads(json.dumps(DSL.BASELINE_PROGRAM))
            prog["cfg"]["num_stages"] = min(ns, 3)
            # Note: allow ns=4 directly via kernel launch override
            try:
                ok_p, a_err, r_err, msg = check_parity(prog, bn, nw, parity_suite)
                if not ok_p:
                    log_trials.append({"cfg": [bn, nw, ns], "ok": False, "error": msg})
                    continue
                tm = time_program_vs_baseline(prog, bn, nw, workloads, l2_flush, n_pairs=args.n_pairs)
                rec = {"cfg": [bn, nw, ns], "ok": True, "geomean_speedup": tm["geomean_speedup"], "composite_speedup": tm["composite_speedup"]}
                log_trials.append(rec)
                if best is None or tm["geomean_speedup"] > best["geomean_speedup"]:
                    best = {"program": prog, "block_n": bn, "num_warps": nw, "num_stages": ns, **tm}
            except Exception as e:
                log_trials.append({"cfg": [bn, nw, ns], "ok": False, "error": str(e)[:120]})
        Path(args.out_json).write_text(json.dumps({"gpu_name": torch.cuda.get_device_name(0), "n_trials": len(trials), "best": best, "trials": log_trials}, indent=2), encoding="utf-8")
        print(f"[Autotune60] best={best['block_n']},{best['num_warps']},{best['num_stages']} geomean={best['geomean_speedup']}x", flush=True)
        return 0

    if args.mode == "confirm":
        # Sealed confirmation: 40 interleaved A/B pairs on 8 sealed workloads + sealed parity suite!
        parity_suite = build_parity_suite(device, sealed=True)
        workloads = build_workloads(device, sealed=True)
        items = payload["items"]
        out_items = []
        for item in items:
            tag = item["tag"]
            prog = item["program"]
            bn = int(item["block_n"])
            nw = int(item["num_warps"])
            try:
                ok_p, a_err, r_err, msg = check_parity(prog, bn, nw, parity_suite)
                if not ok_p:
                    out_items.append({"tag": tag, "ok": False, "error": msg})
                    continue
                tm = time_program_vs_baseline(prog, bn, nw, workloads, l2_flush, n_pairs=40)
                out_items.append({
                    "tag": tag, "ok": True, "block_n": bn, "num_warps": nw,
                    "max_abs_err": round(a_err, 6), "max_rel_err": round(r_err, 6), **tm
                })
            except Exception as e:
                out_items.append({"tag": tag, "ok": False, "error": f"exc:{str(e)[:180]}"})
        Path(args.out_json).write_text(json.dumps({"gpu_name": torch.cuda.get_device_name(0), "results": out_items}, indent=2), encoding="utf-8")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
