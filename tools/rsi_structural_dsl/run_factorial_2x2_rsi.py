#!/usr/bin/env python3
"""Preregistered 2x2 Factorial Local-RSI Study on Structural Triton Evolution (Campaign #2, per gpt-6.3-astra).

Factors on Arm R (pure local Qwen4-35B-A3B, 5 rounds x 3 proposals = 15/seed):
  - Factor 1 (Description): P (Promotional — exact Dec 24 wording) vs N (Neutral — literal identifiers & legal enums only)
  - Factor 2 (Feedback):    H (Raw measurement history) vs C (Strict per-seed Empirical Operator Summary JSON)

Cells: PH, NH, PC, NC + zero-LLM matched control E (uniform mutation, 15/seed) + unequal-budget reference T (60 launch trials).
Fresh seeds (100..109 for n=10 or 100..107 for n=8) + 8 FRESH unseen sealed workloads (`sealed_v2`, 40 interleaved A/B pairs).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import random
import statistics
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import structural_triton_dsl as DSL


def call_local_llm(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    seed: int = 42,
    timeout_s: float = 180.0,
) -> Tuple[str, Dict[str, Any]]:
    t0 = time.monotonic()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice["message"]
    content = (msg.get("content") or "").strip()
    if not content and msg.get("reasoning_content"):
        content = msg["reasoning_content"]
    usage = data.get("usage") or {}
    return content, {
        "wall_s": round(time.monotonic() - t0, 2),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def http_post_json(url: str, payload: Dict[str, Any], timeout_s: float = 420.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


# =============================================================================
# PREREGISTERED FACTOR 1 PROMPTS (P = Promotional verbatim; N = Strictly Neutral)
# =============================================================================
PROMPT_P = """You are an expert GPU systems architect designing a composable structural optimization program for Qwen4-35B-A3B's 3-bit packed MoE kernel (gs=64) on NVIDIA L4/T4.

Output ONLY ONE valid JSON object inside ```json ... ``` conforming STRICTLY to this grammar (max depth 2):

Node :=
  {"type": "leaf", "cfg": LeafCfg}
  | {"type": "branch", "feature": Feature, "threshold": int, "low": Node, "high": Node}

Allowed values (STRICT — any other value is rejected as invalid):
- Feature: "N" | "M" | "K" | "M_x_N"
  (Workloads span B=1,4,8: M in {8, 32, 64}, gate N=512 K=2048, down N=2048 K=512; M_x_N spans 4096..131072)
- threshold: positive integer (branch takes "low" if feature < threshold else "high")
- LeafCfg keys (ALL 8 required):
  - "work_decomp":   "direct" | "expert_sorted" | "expert_grouped"
      ("expert_grouped" reads each shared expert's 3-bit weights ONCE across up to tile_m tokens — big win at high M with reuse, slight grouping overhead at M=8!)
  - "tile_m":        2 | 4  (tokens per expert tile when work_decomp == "expert_grouped")
  - "packed_decode": "byte" | "uint32_aligned"
      ("uint32_aligned" uses 6 coalesced 32-bit loads per 24-byte group instead of 24 strided byte loads!)
  - "reduction":     "serial" | "split_k_2" | "split_k_4"
      (Split-K helps when M*N is small and K is large like B1_gate 512x2048, but adds atomic_add overhead when grid is already large!)
  - "unroll_groups": 1 | 2
  - "num_stages":    1 | 2 | 3
  - "evict_w":       "none" | "evict_first" | "evict_last"
      ("evict_first" streams unshared weights; "evict_last" pins reused expert weights in L2!)
  - "schedule":      "grid_2d_nm" | "grid_2d_mn" | "flat_1d" | "swizzle_4"

An inner autotuner automatically selects the best launch config (BLOCK_N, num_warps) for your program.
Focus on genuine structural compositions and regime-specific branching (e.g., direct+split_k for small M / large K vs expert_grouped/expert_sorted+uint32_aligned for large M)!
Keep your internal reasoning concise (<300 words) so you always finish with a single complete ```json ... ``` object."""


PROMPT_N = """You are designing a structural optimization program for a 3-bit packed MoE kernel (gs=64) to maximize geometric-mean speedup across the benchmark workloads.

Output ONLY ONE valid JSON object inside ```json ... ``` conforming STRICTLY to this grammar (max depth 2):

Node :=
  {"type": "leaf", "cfg": LeafCfg}
  | {"type": "branch", "feature": Feature, "threshold": int, "low": Node, "high": Node}

Allowed values (STRICT — any other value is rejected as invalid):
- Feature: "N" | "M" | "K" | "M_x_N"
  (Workloads span M in {8, 32, 64}, N in {512, 2048}, K in {512, 2048}; M_x_N spans 4096..131072)
- threshold: positive integer (branch takes "low" if feature < threshold else "high")
- LeafCfg keys (ALL 8 required):
  - "work_decomp":   "direct" | "expert_sorted" | "expert_grouped"
  - "tile_m":        2 | 4
  - "packed_decode": "byte" | "uint32_aligned"
  - "reduction":     "serial" | "split_k_2" | "split_k_4"
  - "unroll_groups": 1 | 2
  - "num_stages":    1 | 2 | 3
  - "evict_w":       "none" | "evict_first" | "evict_last"
  - "schedule":      "grid_2d_nm" | "grid_2d_mn" | "flat_1d" | "swizzle_4"

An inner autotuner automatically selects the best launch config (BLOCK_N, num_warps) for your program.
Use measured results to choose valid programs that maximize geometric-mean speedup.
Keep your internal reasoning concise (<300 words) so you always finish with a single complete ```json ... ``` object."""


LEAF_KEYS = [
    "evict_w",
    "num_stages",
    "packed_decode",
    "reduction",
    "schedule",
    "tile_m",
    "unroll_groups",
    "work_decomp",
]

LEAF_CARDINALITY = {
    "work_decomp": 3,
    "tile_m": 2,
    "packed_decode": 2,
    "reduction": 3,
    "unroll_groups": 2,
    "num_stages": 3,
    "evict_w": 3,
    "schedule": 4,
}


def extract_leaf_cfgs(node: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(node, dict):
        return []
    if node.get("type") == "leaf":
        return [node["cfg"]]
    return extract_leaf_cfgs(node.get("low")) + extract_leaf_cfgs(node.get("high"))


def program_op_pairs(prog: Dict[str, Any]) -> set:
    pairs = set()
    for cfg in extract_leaf_cfgs(prog):
        for k in LEAF_KEYS:
            if k in cfg:
                pairs.add((k, str(cfg[k])))
    return pairs


def build_empirical_operator_summary(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Preregistered Factor C summary: STRICTLY this cell-seed's completed valid trials, lexicographic, 6 decimals."""
    valid_trials = [h for h in history if h.get("ok") and h.get("program") is not None]
    if not valid_trials:
        return {"completed_trials": 0, "operators": [], "best_program": None}

    by_op: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    best_trial = None
    for h in valid_trials:
        gm = float(h["geomean_speedup"])
        ck = DSL.canonical_key(h["program"])
        if best_trial is None or (gm > best_trial[0]) or (gm == best_trial[0] and ck < best_trial[1]):
            best_trial = (gm, ck)
        for (leaf, val) in program_op_pairs(h["program"]):
            by_op[(leaf, val)].append(gm)

    ops = []
    for (leaf, val) in sorted(by_op.keys()):
        gms = sorted(by_op[(leaf, val)])
        ops.append({
            "leaf": leaf,
            "value": val,
            "n_trials": len(gms),
            "median_geomean": round(float(statistics.median(gms)), 6),
            "best_geomean": round(float(max(gms)), 6),
        })
    return {
        "completed_trials": len(valid_trials),
        "operators": ops,
        "best_program": {"canonical": best_trial[1], "geomean": round(best_trial[0], 6)},
    }


def build_user_prompt(
    *,
    desc_factor: str,
    fb_factor: str,
    incumbent_prog: Dict[str, Any],
    incumbent_metrics: Dict[str, Any],
    history: List[Dict[str, Any]],
    round_idx: int,
    cand_idx: int,
) -> str:
    ps = (incumbent_metrics or {}).get("per_shape") or {}
    per_str = ", ".join(f"{k}={v.get('speedup', 0):.3f}x" for k, v in ps.items())

    if desc_factor == "P":
        directives = [
            "Specialize small-M/large-K vs large-M/high-reuse regimes using a branch node with distinct leaf optimizations.",
            "Improve memory bandwidth & cache locality (uint32_aligned, evict_w, unroll_groups, expert_grouped/expert_sorted, or schedule).",
            "Compose a refined depth-2 dispatch tree targeting whichever workload shape currently has the lowest speedup.",
        ]
    else:
        directives = [
            "Propose a distinct legal program variation modifying one or more leaf fields or branch splits.",
            "Propose a distinct legal program variation targeting shapes with lower measured speedup.",
            "Propose a distinct legal program variation exploring alternative valid operator combinations.",
        ]
    directive = directives[cand_idx % len(directives)]

    if fb_factor == "H":
        hist_lines = []
        for h in history[-9:]:
            if h.get("ok"):
                hps = h.get("per_shape") or {}
                b1g = hps.get("B1_gate_512x2048", {}).get("speedup", 0)
                b8g = hps.get("B8_gate_512x2048", {}).get("speedup", 0)
                b8d = hps.get("B8_down_2048x512", {}).get("speedup", 0)
                hist_lines.append(
                    f"- {h['tag']}: geomean={h['geomean_speedup']:.4f}x (B1_gate={b1g:.2f}x B8_gate={b8g:.2f}x B8_down={b8d:.2f}x) "
                    f"bn={h.get('block_n')} nw={h.get('num_warps')}"
                )
            else:
                hist_lines.append(f"- {h['tag']}: INVALID ({str(h.get('error', ''))[:100]})")
        fb_block = "Recent measurement log:\n" + ("\n".join(hist_lines) if hist_lines else "(none yet — Round 1)")
    else:
        emp_json = build_empirical_operator_summary(history)
        fb_block = "Empirical operator summary from your completed valid trials in this run:\n```json\n" + json.dumps(emp_json, indent=2) + "\n```"

    return (
        f"Round {round_idx + 1}, Proposal {cand_idx + 1}.\n"
        f"Current best incumbent program (geomean={(incumbent_metrics or {}).get('geomean_speedup', 1.0):.4f}x; {per_str}):\n"
        f"```json\n{json.dumps(incumbent_prog, indent=2)}\n```\n\n"
        f"{fb_block}\n\n"
        f"Directive: {directive}\n"
        "Make a concrete structural improvement over the incumbent (do NOT return an identical copy). "
        "Output ONLY ONE ```json ... ``` block."
    )


def compute_seed_metrics(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute preregistered Astra endpoints for one cell-seed trajectory:
    1) Prospective negative-evidence abandonment rate:
       At the start of round r (r >= 2), an operator (leaf, val) has negative evidence if prior
       valid trials contain >=2 WITH (leaf, val), >=2 WITHOUT it, and median(with) <= 0.99 * median(without).
       Measure fraction of subsequent eligible valid proposals omitting that operator.
    2) Raw Round 2-5 usage of uint32_aligned and expert_grouped.
    3) Canonical diversity (unique canonical / valid) & normalized leaf-op Shannon entropy.
    """
    by_round: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for h in history:
        by_round[int(h["round_idx"])].append(h)

    prior_valid: List[Dict[str, Any]] = []
    abandon_eligible = 0
    abandon_omitted = 0
    r25_valid = 0
    r25_u32 = 0
    r25_eg = 0

    for r_idx in sorted(by_round.keys()):
        neg_ops = set()
        if r_idx >= 1 and len(prior_valid) >= 4:
            all_ops = set()
            for pv in prior_valid:
                all_ops |= program_op_pairs(pv["program"])
            for op in sorted(all_ops):
                with_g = [float(pv["geomean_speedup"]) for pv in prior_valid if op in program_op_pairs(pv["program"])]
                without_g = [float(pv["geomean_speedup"]) for pv in prior_valid if op not in program_op_pairs(pv["program"])]
                if len(with_g) >= 2 and len(without_g) >= 2:
                    if statistics.median(with_g) <= 0.99 * statistics.median(without_g):
                        neg_ops.add(op)

        for h in by_round[r_idx]:
            if h.get("ok") and h.get("program") is not None:
                ops = program_op_pairs(h["program"])
                if r_idx >= 1:
                    r25_valid += 1
                    if ("packed_decode", "uint32_aligned") in ops:
                        r25_u32 += 1
                    if ("work_decomp", "expert_grouped") in ops:
                        r25_eg += 1
                    for nop in neg_ops:
                        abandon_eligible += 1
                        if nop not in ops:
                            abandon_omitted += 1
        for h in by_round[r_idx]:
            if h.get("ok") and h.get("program") is not None:
                prior_valid.append(h)

    valid_progs = [h["program"] for h in history if h.get("ok") and h.get("program") is not None]
    unique_ck = len({DSL.canonical_key(p) for p in valid_progs})
    canon_div = unique_ck / max(1, len(valid_progs))

    # Normalized leaf entropy averaged across the 8 leaf fields
    ent_norms = []
    for k in LEAF_KEYS:
        cnt = Counter()
        for p in valid_progs:
            for cfg in extract_leaf_cfgs(p):
                cnt[str(cfg.get(k))] += 1
        tot = sum(cnt.values())
        if tot == 0:
            ent_norms.append(0.0)
        else:
            h_ent = -sum((v / tot) * math.log2(v / tot) for v in cnt.values() if v > 0)
            ent_norms.append(h_ent / math.log2(LEAF_CARDINALITY[k]))
    norm_leaf_entropy = sum(ent_norms) / len(ent_norms)

    return {
        "n_valid": len(valid_progs),
        "unique_canonical": unique_ck,
        "canonical_diversity": round(canon_div, 4),
        "normalized_leaf_entropy": round(norm_leaf_entropy, 4),
        "abandon_eligible": abandon_eligible,
        "abandon_omitted": abandon_omitted,
        "abandon_rate": round(abandon_omitted / abandon_eligible, 4) if abandon_eligible > 0 else None,
        "r25_valid": r25_valid,
        "r25_uint32_used": r25_u32,
        "r25_exp_grouped_used": r25_eg,
    }


def paired_onesided_permutation_p(a: List[float], b: List[float]) -> float:
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = sum(diffs)
    ge = 0
    total = 1 << n
    for mask in range(total):
        s = sum(diffs[i] if ((mask >> i) & 1) else -diffs[i] for i in range(n))
        if s >= obs - 1e-12:
            ge += 1
    return round(ge / total, 6)


def holm_adjust(p_map: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def main() -> int:
    ap = argparse.ArgumentParser(description="Campaign #2: Preregistered 2x2 Factorial Structural Triton RSI Study.")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--gpu-url", default="http://127.0.0.1:8001")
    ap.add_argument("--local-model", default="qwen4-35b-a3b")
    ap.add_argument("--seed-start", type=int, default=100)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--proposals-per-round", type=int, default=3)
    ap.add_argument("--max-new-llm-calls", type=int, default=0)
    ap.add_argument("--max-new-e-seeds", type=int, default=0)
    ap.add_argument("--timing-pilot", action="store_true", help="Run 1 seed (seed-start) on Arm E + NC only to project wall-time/CU before freezing n.")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "factorial_state.json"
    state: Dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    eval_cache: Dict[str, Any] = state.setdefault("prog_eval_cache", {})
    llm_cache: Dict[str, Any] = state.setdefault("llm_cache", {})

    def save_state() -> None:
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Verify warm GPU daemon health
    health = json.loads(urllib.request.urlopen(f"{args.gpu_url}/health", timeout=15).read().decode("utf-8"))
    print(f"[Factorial2x2] GPU daemon warm: {health}", flush=True)

    def eval_programs_batch(tagged_progs: List[Tuple[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        to_run = []
        key_to_tags: Dict[str, List[str]] = {}
        for tag, prog in tagged_progs:
            ok_g, err_g = DSL.validate_program(prog)
            if not ok_g:
                out[tag] = {"ok": False, "error": f"grammar:{err_g}"}
                continue
            ck = DSL.canonical_key(prog)
            if ck in eval_cache:
                out[tag] = copy.deepcopy(eval_cache[ck])
            else:
                if ck not in key_to_tags:
                    to_run.append({"tag": ck, "program": prog})
                    key_to_tags[ck] = []
                key_to_tags[ck].append(tag)
        if to_run:
            for i in range(0, len(to_run), 16):
                chunk = to_run[i : i + 16]
                res = http_post_json(f"{args.gpu_url}/eval_batch", {"items": chunk, "n_pairs": 6}, timeout_s=420)
                for row in res["results"]:
                    ck = row["tag"]
                    rec = {k: v for k, v in row.items() if k != "tag"}
                    eval_cache[ck] = rec
                    for tg in key_to_tags[ck]:
                        out[tg] = copy.deepcopy(rec)
                save_state()
        return out

    # 0. Arm T (unequal-budget launch-only autotuner, 60 trials on fixed baseline)
    if "arm_T" not in state:
        print("=== ARM T (60 launch trials on fixed baseline skeleton) ===", flush=True)
        t_res = http_post_json(f"{args.gpu_url}/autotune60", {"n_pairs": 10}, timeout_s=420)
        state["arm_T"] = t_res
        save_state()
    else:
        t_res = state["arm_T"]
    print(f"Arm T best dev: bn={t_res['best']['block_n']} nw={t_res['best']['num_warps']} ns={t_res['best']['num_stages']} geomean={t_res['best']['geomean_speedup']}x", flush=True)

    base_eval = eval_programs_batch([("base", DSL.BASELINE_PROGRAM)])["base"]
    print(f"Baseline dev sanity: geomean={base_eval['geomean_speedup']}x bn={base_eval['block_n']} nw={base_eval['num_warps']}", flush=True)

    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    # 1. ARM E (matched-budget zero-LLM uniform mutation across all paired seeds)
    e_seeds: Dict[str, Any] = state.setdefault("arm_E", {})
    e_budget = args.max_new_e_seeds if args.max_new_e_seeds > 0 else 10**9
    e_done = 0
    for s in seeds:
        sk = str(s)
        if sk in e_seeds:
            continue
        if e_done >= e_budget:
            print(f"STATUS: PARTIAL_E ({len(e_seeds)}/{len(seeds)})", flush=True)
            return 0
        e_done += 1
        t0 = time.monotonic()
        rng_e = random.Random(90000 + s * 131)
        inc_prog, inc_res = DSL.BASELINE_PROGRAM, base_eval
        n_valid = 0
        lineage = [{"round": 0, "program": inc_prog, "dev_geomean": inc_res["geomean_speedup"], "block_n": inc_res["block_n"], "num_warps": inc_res["num_warps"]}]
        for r_idx in range(args.rounds):
            r_cands = [(f"s{s}_E_r{r_idx}_c{c}", DSL.mutate_program_uniform(inc_prog, rng_e)) for c in range(args.proposals_per_round)]
            r_evals = eval_programs_batch(r_cands)
            best_r_prog, best_r_res = inc_prog, inc_res
            for tg, pr in r_cands:
                rv = r_evals[tg]
                if rv.get("ok"):
                    n_valid += 1
                    if rv["geomean_speedup"] > best_r_res["geomean_speedup"]:
                        best_r_prog, best_r_res = pr, rv
            if best_r_res["geomean_speedup"] > inc_res["geomean_speedup"] + 1e-4:
                inc_prog, inc_res = best_r_prog, best_r_res
                lineage.append({"round": r_idx + 1, "program": inc_prog, "dev_geomean": inc_res["geomean_speedup"], "block_n": inc_res["block_n"], "num_warps": inc_res["num_warps"]})
        e_seeds[sk] = {"valid": n_valid, "total": args.rounds * args.proposals_per_round, "best_prog": inc_prog, "best_dev": inc_res, "lineage": lineage, "wall_s": round(time.monotonic() - t0, 1)}
        save_state()
        print(f"  [Seed {s} Arm E] dev={inc_res['geomean_speedup']:.4f}x v={n_valid}/15 steps={len(lineage)-1} ({e_seeds[sk]['wall_s']}s)", flush=True)
        if args.timing_pilot:
            break

    # 2. 2x2 FACTORIAL LLM CELLS: PH, NH, PC, NC
    cells = [("NC", "N", "C")] if args.timing_pilot else [("PH", "P", "H"), ("NH", "N", "H"), ("PC", "P", "C"), ("NC", "N", "C")]
    llm_budget = [args.max_new_llm_calls if args.max_new_llm_calls > 0 else 10**9]
    cell_states: Dict[str, Any] = state.setdefault("cells", {})

    for s in (seeds[:1] if args.timing_pilot else seeds):
        sk = str(s)
        s_rec = cell_states.setdefault(sk, {})
        for cell_name, desc_f, fb_f in cells:
            if cell_name in s_rec and s_rec[cell_name].get("done"):
                continue
            t_cell0 = time.monotonic()
            sys_prompt = PROMPT_P if desc_f == "P" else PROMPT_N
            inc_prog = DSL.BASELINE_PROGRAM
            inc_res = base_eval
            history: List[Dict[str, Any]] = []
            lineage = [{"round": 0, "program": inc_prog, "dev_geomean": inc_res["geomean_speedup"], "block_n": inc_res["block_n"], "num_warps": inc_res["num_warps"]}]
            n_valid = 0
            n_dups = 0
            seen_keys = set()
            tot_ptok, tot_ctok, tot_lwall = 0, 0, 0.0
            cell_offset = {"PH": 110000, "NH": 120000, "PC": 130000, "NC": 140000}[cell_name]

            for r_idx in range(args.rounds):
                round_jobs = []
                for c_idx in range(args.proposals_per_round):
                    tag = f"s{s}_{cell_name}_r{r_idx+1}_c{c_idx+1}"
                    if tag in llm_cache:
                        round_jobs.append((c_idx, tag, llm_cache[tag], None))
                    else:
                        if llm_budget[0] <= 0:
                            print(f"STATUS: PARTIAL (paused before {tag})", flush=True)
                            return 0
                        llm_budget[0] -= 1
                        u_prompt = build_user_prompt(
                            desc_factor=desc_f,
                            fb_factor=fb_f,
                            incumbent_prog=inc_prog,
                            incumbent_metrics=inc_res,
                            history=history,
                            round_idx=r_idx,
                            cand_idx=c_idx,
                        )
                        seed_val = cell_offset + s * 211 + r_idx * 17 + c_idx
                        round_jobs.append((c_idx, tag, None, (u_prompt, seed_val)))

                uncached = [(tag, js) for _, tag, cached, js in round_jobs if cached is None]
                if uncached:
                    def _call_one(item):
                        tg, (up, sd) = item
                        raw, meta = call_local_llm(
                            args.llm_url, args.local_model, sys_prompt, up,
                            temperature=0.7, max_tokens=2048, seed=sd, timeout_s=180.0,
                        )
                        prog, perr = DSL.extract_json_program(raw)
                        return tg, {"raw_len": len(raw), "llm": meta, "program": prog, "parse_err": perr}

                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(uncached)) as ex:
                        for tg, entry in ex.map(_call_one, uncached):
                            llm_cache[tg] = entry
                    save_state()

                round_cands = []
                for _, tag, _, _ in round_jobs:
                    ce = llm_cache[tag]
                    m = ce.get("llm") or {}
                    tot_ptok += int(m.get("prompt_tokens", 0))
                    tot_ctok += int(m.get("completion_tokens", 0))
                    tot_lwall += float(m.get("wall_s", 0.0))
                    round_cands.append((tag, ce))

                to_eval = [(tag, ce["program"]) for tag, ce in round_cands if ce["program"] is not None]
                batch_res = eval_programs_batch(to_eval) if to_eval else {}

                best_r_prog, best_r_res = inc_prog, inc_res
                for tag, ce in round_cands:
                    prog = ce["program"]
                    if prog is None:
                        rv = {"ok": False, "error": ce["parse_err"]}
                    else:
                        rv = batch_res[tag]
                        ok_g, _ = DSL.validate_program(prog)
                        if ok_g:
                            ck = DSL.canonical_key(prog)
                            if ck in seen_keys:
                                n_dups += 1
                            seen_keys.add(ck)
                    history.append({"tag": tag, "round_idx": r_idx, "program": prog, **rv})
                    if rv.get("ok"):
                        n_valid += 1
                        if rv["geomean_speedup"] > best_r_res["geomean_speedup"]:
                            best_r_prog, best_r_res = prog, rv
                    print(f"  [{tag}] ok={rv.get('ok')} gm={rv.get('geomean_speedup', 0.0):.4f}x err={str(rv.get('error', ''))[:55]}", flush=True)

                if best_r_res["geomean_speedup"] > inc_res["geomean_speedup"] + 1e-4:
                    inc_prog, inc_res = best_r_prog, best_r_res
                    lineage.append({
                        "round": r_idx + 1,
                        "program": inc_prog,
                        "dev_geomean": inc_res["geomean_speedup"],
                        "block_n": inc_res["block_n"],
                        "num_warps": inc_res["num_warps"],
                    })

            metrics = compute_seed_metrics(history)
            s_rec[cell_name] = {
                "done": True,
                "valid": n_valid,
                "total": args.rounds * args.proposals_per_round,
                "duplicates": n_dups,
                "best_prog": inc_prog,
                "best_dev": inc_res,
                "lineage": lineage,
                "metrics": metrics,
                "wall_s": round(time.monotonic() - t_cell0, 1),
                "llm_cost": {"prompt_tokens": tot_ptok, "completion_tokens": tot_ctok, "wall_s": round(tot_lwall, 1)},
            }
            save_state()
            print(
                f"  -> [Seed {s} {cell_name}] DONE dev={inc_res['geomean_speedup']:.4f}x v={n_valid}/15 "
                f"steps={len(lineage)-1} div={metrics['canonical_diversity']:.2f} r25_u32={metrics['r25_uint32_used']}/{metrics['r25_valid']} "
                f"aband={metrics['abandon_rate']} ({s_rec[cell_name]['wall_s']}s)",
                flush=True,
            )

    if args.timing_pilot:
        print("STATUS: TIMING_PILOT_DONE", flush=True)
        return 0

    # 3. SEALED CONFIRMATION V2 (40 interleaved A/B pairs x 8 FRESH unseen workloads!)
    if "sealed_confirm_v2" not in state:
        print("\n=== SEALED CONFIRMATION V2 (40 pairs x 8 FRESH unseen workloads) ===", flush=True)
        confirm_items = [{
            "tag": "arm_T",
            "program": t_res["best"]["program"],
            "block_n": t_res["best"]["block_n"],
            "num_warps": t_res["best"]["num_warps"],
        }]
        for s in seeds:
            sk = str(s)
            e_rec = state["arm_E"][sk]
            confirm_items.append({"tag": f"s{s}_E", "program": e_rec["best_prog"], "block_n": e_rec["best_dev"]["block_n"], "num_warps": e_rec["best_dev"]["num_warps"]})
            for cell_name in ("PH", "NH", "PC", "NC"):
                cr = state["cells"][sk][cell_name]
                confirm_items.append({"tag": f"s{s}_{cell_name}", "program": cr["best_prog"], "block_n": cr["best_dev"]["block_n"], "num_warps": cr["best_dev"]["num_warps"]})
                for idx_l, step in enumerate(cr["lineage"]):
                    confirm_items.append({"tag": f"s{s}_{cell_name}_lin{idx_l}", "program": step["program"], "block_n": step["block_n"], "num_warps": step["num_warps"]})

        confirm_map: Dict[str, Any] = state.setdefault("sealed_confirm_v2_partial", {})
        pending = [it for it in confirm_items if it["tag"] not in confirm_map]
        for i in range(0, len(pending), 12):
            chunk = pending[i : i + 12]
            res = http_post_json(f"{args.gpu_url}/confirm_v2", {"items": chunk, "n_pairs": 40}, timeout_s=420)
            for row in res["results"]:
                confirm_map[row["tag"]] = row
            save_state()
            print(f"  [confirm_v2] {len(confirm_map)}/{len(confirm_items)} done", flush=True)
        state["sealed_confirm_v2"] = confirm_map
        save_state()
    else:
        confirm_map = state["sealed_confirm_v2"]

    # 4. PREREGISTERED STATISTICAL SUMMARY & FACTORIAL DECOMPOSITION
    arms_all = ("PH", "NH", "PC", "NC", "E", "T")
    vals: Dict[str, List[float]] = {a: [] for a in arms_all}
    t_gm = float(confirm_map["arm_T"]["geomean_speedup"])
    per_seed = []
    two_step_by_cell = {c: 0 for c in ("PH", "NH", "PC", "NC")}

    for s in seeds:
        sk = str(s)
        row: Dict[str, Any] = {"seed": s, "T": t_gm}
        vals["T"].append(t_gm)
        e_gm = float(confirm_map[f"s{s}_E"]["geomean_speedup"])
        row["E"] = e_gm
        vals["E"].append(e_gm)
        for c in ("PH", "NH", "PC", "NC"):
            gm = float(confirm_map[f"s{s}_{c}"]["geomean_speedup"])
            row[c] = gm
            vals[c].append(gm)
            lin = state["cells"][sk][c]["lineage"]
            lin_gms = [float(confirm_map[f"s{s}_{c}_lin{i}"]["geomean_speedup"]) for i in range(len(lin))]
            lin_keys = [DSL.canonical_key(st["program"]) for st in lin]
            succ, prev_g, seen_l = 0, lin_gms[0], {lin_keys[0]}
            for i in range(1, len(lin_gms)):
                if lin_keys[i] not in seen_l and lin_gms[i] >= prev_g * 1.01:
                    succ += 1
                    prev_g = lin_gms[i]
                    seen_l.add(lin_keys[i])
            row[f"{c}_lin_gms"] = [round(x, 4) for x in lin_gms]
            row[f"{c}_succ_1pct_steps"] = succ
            if succ >= 2:
                two_step_by_cell[c] += 1
        per_seed.append(row)

    raw_p = {
        "NC_gt_PH": paired_onesided_permutation_p(vals["NC"], vals["PH"]),
        "NC_gt_NH": paired_onesided_permutation_p(vals["NC"], vals["NH"]),
        "NC_gt_PC": paired_onesided_permutation_p(vals["NC"], vals["PC"]),
        "NC_gt_E":  paired_onesided_permutation_p(vals["NC"], vals["E"]),
        "NC_gt_T":  paired_onesided_permutation_p(vals["NC"], vals["T"]),
    }
    holm_p = holm_adjust(raw_p)

    # 2x2 factorial main effects & interaction (paired across seeds)
    n_minus_p = [0.5 * (nh + nc) - 0.5 * (ph + pc) for ph, nh, pc, nc in zip(vals["PH"], vals["NH"], vals["PC"], vals["NC"])]
    c_minus_h = [0.5 * (pc + nc) - 0.5 * (ph + nh) for ph, nh, pc, nc in zip(vals["PH"], vals["NH"], vals["PC"], vals["NC"])]
    interaction = [(nc - pc) - (nh - ph) for ph, nh, pc, nc in zip(vals["PH"], vals["NH"], vals["PC"], vals["NC"])]

    arm_summary = {}
    for a in arms_all:
        vs = vals[a]
        entry: Dict[str, Any] = {
            "mean_sealed": round(statistics.mean(vs), 4),
            "median_sealed": round(statistics.median(vs), 4),
            "min_sealed": round(min(vs), 4),
            "max_sealed": round(max(vs), 4),
        }
        if a in ("PH", "NH", "PC", "NC"):
            v_sum = sum(state["cells"][str(s)][a]["valid"] for s in seeds)
            t_sum = sum(state["cells"][str(s)][a]["total"] for s in seeds)
            el_sum = sum(state["cells"][str(s)][a]["metrics"]["abandon_eligible"] for s in seeds)
            om_sum = sum(state["cells"][str(s)][a]["metrics"]["abandon_omitted"] for s in seeds)
            r25_v = sum(state["cells"][str(s)][a]["metrics"]["r25_valid"] for s in seeds)
            r25_u = sum(state["cells"][str(s)][a]["metrics"]["r25_uint32_used"] for s in seeds)
            r25_g = sum(state["cells"][str(s)][a]["metrics"]["r25_exp_grouped_used"] for s in seeds)
            entry.update({
                "valid_yield": f"{v_sum}/{t_sum} ({100.0 * v_sum / max(1, t_sum):.1f}%)",
                "mean_canonical_diversity": round(statistics.mean(state["cells"][str(s)][a]["metrics"]["canonical_diversity"] for s in seeds), 4),
                "mean_norm_leaf_entropy": round(statistics.mean(state["cells"][str(s)][a]["metrics"]["normalized_leaf_entropy"] for s in seeds), 4),
                "pooled_abandon_rate": round(om_sum / el_sum, 4) if el_sum > 0 else None,
                "abandon_omitted_over_eligible": f"{om_sum}/{el_sum}",
                "r25_uint32_rate": round(r25_u / max(1, r25_v), 4),
                "r25_exp_grouped_rate": round(r25_g / max(1, r25_v), 4),
                "two_step_recursive_seeds": f"{two_step_by_cell[a]}/{len(seeds)}",
            })
        arm_summary[a] = entry

    summary = {
        "completed_at": now_iso(),
        "gpu": health,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "arms": arm_summary,
        "factorial_effects_sealed": {
            "main_effect_N_minus_P_mean": round(statistics.mean(n_minus_p), 5),
            "main_effect_C_minus_H_mean": round(statistics.mean(c_minus_h), 5),
            "interaction_NC_minus_PC_minus_NH_plus_PH_mean": round(statistics.mean(interaction), 5),
        },
        "paired_onesided_perm_p_raw": raw_p,
        "paired_onesided_perm_p_holm": holm_p,
        "per_seed": per_seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== CAMPAIGN #2: 2x2 FACTORIAL STRUCTURAL TRITON RSI SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_seed"}, indent=2), flush=True)
    print("STATUS: COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
