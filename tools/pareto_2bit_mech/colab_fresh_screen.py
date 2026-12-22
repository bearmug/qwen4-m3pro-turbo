#!/usr/bin/env python3
"""Track A Fresh Stratified Mechanism Screen (strictly disjoint from phase2_fast_50.json and public_unseen_v3.json).

Evaluates Astra-gated hypotheses on 64 fresh tasks sampled deterministically from
phase2_release_240.json \\ phase2_fast_50.json (16 per category across code_exec, code_trace,
structured_reasoning, tool_calling) with:
  * oQ3e_stock & oQ3e_thinkguard (complete 2x2 factorial baseline)
  * all_q2 & q2_thinkguard
  * Cheap zero-byte inference controls (</think> logit bias)
  * Targeted static 20% (8-layer) precision restoration arms selected from Gate 0
  * 3-seed matched-byte random 8-layer restoration controls (s0, s1, s2)
  * Optional counterfactual precision pulse arms

Computes paired exact McNemar p-values, paired bootstrap 95% CIs, median/p90 think-token ratios,
effective packed bpw (including scale/bias metadata), and seconds per solved task.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for _p in (
    HERE,
    REPO / "tools",
    REPO / "tools" / "counterfactual_lora",
    REPO / "tools" / "pareto_2bit",
    REPO / "evals",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cached_decoder as CD  # noqa: E402
import colab_gate0_and_mech as G0  # noqa: E402
import qwen4_cuda_trunk as T  # noqa: E402
from qwen4_chat_helper import load_encoding  # noqa: E402

FRESH_CATS = ("code_exec", "code_trace", "structured_reasoning", "tool_calling")


def sample_fresh_tasks(repo: Path, n_per_cat: int = 16, seed: int = 20261221) -> List[dict]:
    fast50 = json.loads((repo / "evals" / "phase2_fast_50.json").read_text(encoding="utf-8"))["tasks"]
    rel240 = json.loads((repo / "evals" / "phase2_release_240.json").read_text(encoding="utf-8"))["tasks"]
    f50_ids = {t["id"] for t in fast50}
    rng = random.Random(seed)
    out: List[dict] = []
    for cat in FRESH_CATS:
        pool = [t for t in rel240 if t["category"] == cat and t["id"] not in f50_ids]
        pool.sort(key=lambda t: t["id"])
        rng.shuffle(pool)
        picked = sorted(pool[:n_per_cat], key=lambda t: t["id"])
        assert len(picked) == n_per_cat, f"short pool for {cat}: {len(picked)}"
        out.extend(picked)
    return out


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n, doubled, capped at 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_stats(arm_cases: List[dict], ref_cases: List[dict], n_boot: int = 4000, seed: int = 1337) -> dict:
    by_ref = {c["id"]: c for c in ref_cases}
    a_pass = np.array([int(c["pass"]) for c in arm_cases], dtype=np.float64)
    r_pass = np.array([int(by_ref[c["id"]]["pass"]) for c in arm_cases], dtype=np.float64)
    a_think = np.array([c["reasoning_tokens"] for c in arm_cases], dtype=np.float64)
    r_think = np.array([by_ref[c["id"]]["reasoning_tokens"] for c in arm_cases], dtype=np.float64)

    n = len(arm_cases)
    b = int(np.sum((a_pass == 1) & (r_pass == 0)))  # arm wins
    c = int(np.sum((a_pass == 0) & (r_pass == 1)))  # ref wins
    diff = float(np.mean(a_pass - r_pass))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = np.mean(a_pass[idx] - r_pass[idx], axis=1)
    ci_lo, ci_hi = np.quantile(boot_diffs, [0.025, 0.975]).tolist()

    ratios = (a_think + 1.0) / (r_think + 1.0)
    boot_think_ratio = np.sum(a_think[idx], axis=1) / np.maximum(1.0, np.sum(r_think[idx], axis=1))
    tr_lo, tr_hi = np.quantile(boot_think_ratio, [0.025, 0.975]).tolist()

    return {
        "pass_diff": round(diff, 4),
        "pass_diff_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "mcnemar_arm_win": b,
        "mcnemar_ref_win": c,
        "mcnemar_p": round(exact_mcnemar_p(b, c), 6),
        "total_think_ratio": round(float(np.sum(a_think) / max(1.0, np.sum(r_think))), 4),
        "total_think_ratio_ci95": [round(tr_lo, 4), round(tr_hi, 4)],
        "median_task_think_ratio": round(float(np.median(ratios)), 4),
        "p90_task_think_ratio": round(float(np.quantile(ratios, 0.90)), 4),
        "frac_longer": round(float(np.mean(a_think > r_think)), 4),
    }


def effective_routed_bpw(n_restored_layers: int, n_layers: int = 40, gs: int = 64) -> float:
    """Exact packed bits/weight for routed experts including BF16 scale+bias (32 bits / gs)."""
    meta = 32.0 / gs  # 0.50 bpw for group_size=64
    q2_bpw = 2.0 + meta  # 2.50 bpw
    q3_bpw = 3.0 + meta  # 3.50 bpw
    frac3 = n_restored_layers / float(n_layers)
    return round((1.0 - frac3) * q2_bpw + frac3 * q3_bpw, 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate0-report", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/hf_models"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/qwen4_track_a/out_fresh"))
    ap.add_argument("--n-per-cat", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument(
        "--arms",
        default="oQ3e_stock,oQ3e_thinkguard,all_q2,q2_thinkguard,q2_tc_bias_p1p5,restore_first8,restore_mid8,restore_last8,restore_worst8_cos,restore_worst8_router,restore_random8_s0,restore_random8_s1,restore_random8_s2",
        help="Comma-separated list of arms to evaluate",
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "fresh_screen_report.json"

    g0_rep = json.loads(args.gate0_report.read_text(encoding="utf-8"))
    layer_sets: Dict[str, List[int]] = dict(g0_rep.get("restoration_layer_sets", {}))
    # Guarantee 3 deterministic random matched-byte 8-layer controls
    for s_idx, seed_val in enumerate((202601, 202602, 202603)):
        k = f"restore_random8_s{s_idx}"
        if k not in layer_sets:
            layer_sets[k] = sorted(random.Random(seed_val).sample(range(40), 8))
    # Also support 4-layer (10%) and 12-layer (30%) or custom sets if requested
    layer_sets.setdefault("restore_first4", list(range(0, 4)))
    layer_sets.setdefault("restore_first12", list(range(0, 12)))
    layer_sets.setdefault("restore_last4", list(range(36, 40)))
    layer_sets.setdefault("restore_last12", list(range(28, 40)))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 2**30) if dev.type == "cuda" else 0.0
    print(f"[fresh] device={dev} gpu={gpu_name} vram={vram_gb:.1f} GiB resume={args.resume}", flush=True)

    tasks = sample_fresh_tasks(REPO, n_per_cat=args.n_per_cat, seed=args.seed)
    oq3e_dir = args.work_dir / "qwen4_oq3e"
    fast_tok, encoder_cls = load_encoding(oq3e_dir)
    prompt_map = {t["id"]: G0.encode_task(fast_tok, encoder_cls, t, reasoning_effort="low") for t in tasks}

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    if args.resume and report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["status"] = "running"
        print(f"[fresh-resume] loaded existing arms={list(report.get('arms', {}).keys())}", flush=True)
    else:
        report = {
            "gpu": gpu_name,
            "vram_gib": round(vram_gb, 2),
            "n_tasks": len(tasks),
            "n_per_cat": args.n_per_cat,
            "seed": args.seed,
            "task_ids": [t["id"] for t in tasks],
            "layer_sets": {k: layer_sets[k] for k in arm_list if k in layer_sets},
            "arms": {},
            "paired_vs_oq3e": {},
            "paired_vs_q2": {},
            "status": "running",
        }
    G0.save_json(report_path, report)

    # Load oQ3e trunk on GPU
    t0 = time.monotonic()
    cfg = T.TrunkConfig()
    src = T.ShardedSource(oq3e_dir)
    model = T.build_trunk(src, cfg, device=dev, with_lora=False, log=lambda m: print(m, flush=True))
    ple_table = T.load_ple_table(src, cfg)
    dyn_ple = CD.DynamicPleTable(ple_table)
    decoder = CD.CachedQwen4Decoder(model, dyn_ple, device=dev)
    cached_b = CD.enable_dense_weight_cache(model, cd=torch.bfloat16)
    print(
        f"[fresh] trunk loaded in {time.monotonic() - t0:.1f}s; dense_cache={cached_b / 2**30:.2f} GiB; "
        f"vram_alloc={torch.cuda.memory_allocated() / 2**30:.2f} GiB",
        flush=True,
    )

    all_base = [False] * cfg.n_layers
    all_q2 = [True] * cfg.n_layers
    CD.set_alt_mask(model, all_base)  # ensure _base_routed saved

    def _move_pw(pw_tup, target_dev):
        for pw in pw_tup:
            if pw.w.device != target_dev:
                pw.to(target_dev)
                if target_dev.type == "cpu" and dev.type == "cuda":
                    pw.w, pw.s, pw.b = pw.w.pin_memory(), pw.s.pin_memory(), pw.b.pin_memory()

    def _place_for_mask(umask: Sequence[bool], is_pulse: bool) -> None:
        if dev.type != "cuda" or vram_gb >= 32.0:
            return
        # On 22 GiB L4, place ALL 40 active routed layers on GPU (up to 34 oQ3e layers if all-base)
        # and move inactive counterparts to pinned CPU RAM -> zero PCIe transfers on static 20% arms!
        cpu_dev = torch.device("cpu")
        n_base_on_gpu = 0
        # First offload inactive tensors to free VRAM
        for l, blk in enumerate(model.layers):
            moe = blk.moe
            alt = getattr(moe, "alt_routed", None)
            use_alt = True if is_pulse else bool(umask[l])
            if use_alt:
                _move_pw(moe._base_routed, cpu_dev)
            elif alt is not None:
                _move_pw((alt.eg, alt.eu, alt.ed), cpu_dev)
        torch.cuda.empty_cache()
        # Then upload active tensors to GPU (cap base oQ3e on GPU at 34 layers so <20 GiB total)
        for l, blk in enumerate(model.layers):
            moe = blk.moe
            alt = getattr(moe, "alt_routed", None)
            use_alt = True if is_pulse else bool(umask[l])
            if use_alt and alt is not None:
                _move_pw((alt.eg, alt.eu, alt.ed), dev)
            else:
                if n_base_on_gpu < T.LOW_VRAM_OFFLOAD_FROM:
                    _move_pw(moe._base_routed, dev)
                    n_base_on_gpu += 1
                else:
                    _move_pw(moe._base_routed, cpu_dev)

    # Phase 1: run pure oQ3e arms while oQ3e routed experts are still on GPU (full GPU speed!)
    base_arms = [a for a in arm_list if a in ("oQ3e_stock", "oQ3e_thinkguard")]
    other_arms = [a for a in arm_list if a not in ("oQ3e_stock", "oQ3e_thinkguard")]

    def _run_one(arm_name: str) -> dict:
        umask = all_q2
        psteps = None
        pmask = None
        uguard = False
        tcb = 0.0
        n_restored = 0
        if arm_name == "oQ3e_stock":
            umask = all_base
            n_restored = cfg.n_layers
        elif arm_name == "oQ3e_thinkguard":
            umask = all_base
            uguard = True
            n_restored = cfg.n_layers
        elif arm_name == "all_q2":
            umask = all_q2
        elif arm_name == "q2_thinkguard":
            umask = all_q2
            uguard = True
        elif arm_name.startswith("q2_tc_bias_"):
            umask = all_q2
            val_s = arm_name.replace("q2_tc_bias_", "").replace("p", ".")
            if val_s.startswith("."):
                val_s = val_s[1:]
            tcb = float(val_s)
        elif arm_name in layer_sets:
            ls = set(layer_sets[arm_name])
            umask = [l not in ls for l in range(cfg.n_layers)]
            n_restored = len(ls)
        elif arm_name == "pulse_prefill_only":
            umask, psteps, pmask = all_q2, {-1}, all_base
        elif arm_name == "pulse_hot_first_8":
            umask, psteps, pmask = all_q2, set(range(0, 8)), all_base
        elif arm_name == "pulse_clean_prefill_plus_8":
            umask, psteps, pmask = all_q2, {-1, *range(0, 8)}, all_base
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        _place_for_mask(umask, is_pulse=(psteps is not None))
        print(
            f"\n=== FRESH ARM: {arm_name} (n={len(tasks)}, B={args.batch_size}, "
            f"vram={torch.cuda.memory_allocated() / 2**30:.2f} GiB) ===",
            flush=True,
        )
        summ, _ = G0.eval_arm(
            decoder,
            fast_tok,
            tasks,
            prompt_map,
            arm_name,
            umask,
            max_new_tokens=args.max_new_tokens,
            pulse_steps=psteps,
            pulse_mask=pmask,
            use_guard=uguard,
            think_close_bias=tcb,
            batch_size=args.batch_size,
        )
        summ["routed_bpw_effective"] = effective_routed_bpw(n_restored, cfg.n_layers, gs=64)
        summ["n_restored_layers"] = n_restored
        # Per-category breakdown
        cat_break = {}
        for cat in FRESH_CATS:
            cs = [c for c in summ["cases"] if c["category"] == cat]
            cat_break[cat] = {
                "passed": sum(int(c["pass"]) for c in cs),
                "n": len(cs),
                "think": sum(c["reasoning_tokens"] for c in cs),
            }
        summ["by_category"] = cat_break
        return summ

    for arm in base_arms:
        if args.resume and arm in report.get("arms", {}):
            print(f"[fresh-resume] skipping {arm}", flush=True)
            continue
        report["arms"][arm] = _run_one(arm)
        G0.save_json(report_path, report)

    # Phase 2: attach q2_g64 routed experts (on CPU initially on <32 GiB GPU; _place_for_mask moves active layers on-demand)
    if other_arms:
        att_dev = torch.device("cpu") if (dev.type == "cuda" and vram_gb < 32.0) else dev
        n_att = CD.attach_alt_routed_dir(model, args.q2_dir, device=att_dev)
        assert n_att == cfg.n_layers, f"expected {cfg.n_layers} q2 layers, got {n_att}"
        print(f"[fresh] attached {n_att} q2_g64 layers (initial dev={att_dev})", flush=True)
        for arm in other_arms:
            if args.resume and arm in report.get("arms", {}):
                print(f"[fresh-resume] skipping {arm}", flush=True)
                continue
            report["arms"][arm] = _run_one(arm)
            G0.save_json(report_path, report)

    # Compute paired statistics vs oQ3e_stock and all_q2
    ref_oq3e = report["arms"].get("oQ3e_stock", {}).get("cases")
    ref_q2 = report["arms"].get("all_q2", {}).get("cases")
    for arm, summ in report["arms"].items():
        if ref_oq3e and arm != "oQ3e_stock":
            report["paired_vs_oq3e"][arm] = paired_stats(summ["cases"], ref_oq3e)
        if ref_q2 and arm != "all_q2":
            report["paired_vs_q2"][arm] = paired_stats(summ["cases"], ref_q2)

    print("\n================ FRESH 64-TASK SCREEN SUMMARY ================", flush=True)
    print(f"{'Arm':26s} {'Pass':>7s} {'Think':>8s} {'bpw':>6s} {'s/solv':>7s} {'vs_q2_p':>9s} {'vs_q3_p':>9s}", flush=True)
    for arm, s in report["arms"].items():
        pq2 = report["paired_vs_q2"].get(arm, {}).get("mcnemar_p", float("nan"))
        pq3 = report["paired_vs_oq3e"].get(arm, {}).get("mcnemar_p", float("nan"))
        print(
            f"{arm:26s} {s['passed']:2d}/{s['n_tasks']:<4d} {s['total_reasoning_tokens']:8d} "
            f"{s['routed_bpw_effective']:6.2f} {s['sec_per_solved']:7.2f} {pq2:9.4f} {pq3:9.4f}",
            flush=True,
        )

    report["status"] = "done"
    G0.save_json(report_path, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
