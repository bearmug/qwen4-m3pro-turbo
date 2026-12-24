#!/usr/bin/env python3
"""Campaign #2 Experiment C — Exact Sibling Expert Batching (B=1 vs B=4 vs B=8, 0 KL)
Systems Throughput, Routing Reuse, Numerical Equivalence, Verifier-Gated Intelligence, and Offline DeepConf Pruning.

Implements gpt-6.3-astra's preregistered separation of batching throughput from sampling gains on exact 40-layer oQ3e:
  1. Systems Benchmark (matched RNG streams across 8 siblings, 96 tokens):
     - Sequential B=1 x 8 vs Batched B=4 x 2 vs Batched B=8 x 1
     - Measures end-to-end tok/s, B=8/B=1 speedup (>=1.5x gate), measured exact unique experts (>=2.0x reuse gate),
       and BF16 numerical equivalence (max logit diff between sequential lane 0 and batched lane 0).
  2. Intelligence + Offline DeepConf Benchmark (12 unseen lcb_hard tasks, B=8 siblings per task, ThinkGuard cap=768):
     - Records per-step token logprob/confidence for every sibling trace.
     - Selection uses ONLY public smoke/example I/O extracted from problem prompt (ZERO hidden-test leakage!).
     - Grades B=1 (lane 0), B=8 smoke-selected, B=8 oracle pass@8, and offline DeepConf mid-flight pruning
       (>=25% simulated token savings with 0 lost solves) against independent hidden LCB v6 tests.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO = Path("/content/repo")
if not REPO.exists():
    REPO = Path("/home/antigravity/qwen4-m3pro-turbo")
for p in (
    REPO / "tools",
    REPO / "tools" / "counterfactual_lora",
    REPO / "tools" / "pareto_2bit",
    REPO / "tools" / "pareto_2bit_mech",
    Path(__file__).resolve().parent,
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_loop2_absorption_lora as L2


def sample_next_token_seeded(row_logits: torch.Tensor, temp: float, top_p: float, gen: torch.Generator) -> Tuple[int, float]:
    """Deterministic per-lane top-p sampling; returns (tok_id, chosen_token_logprob)."""
    log_p = F.log_softmax(row_logits.float(), dim=-1)
    if temp <= 0.0:
        tok = int(torch.argmax(row_logits).item())
        return tok, float(log_p[tok].item())
    probs = F.softmax(row_logits.float() / temp, dim=-1)
    sorted_p, sorted_i = torch.sort(probs, descending=True)
    cdf = torch.cumsum(sorted_p, dim=-1)
    mask = cdf - sorted_p > top_p
    sorted_p = sorted_p.masked_fill(mask, 0.0)
    sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-12)
    pick = int(torch.multinomial(sorted_p, 1, generator=gen).item())
    tok = int(sorted_i[pick].item())
    return tok, float(log_p[tok].item())


def extract_public_examples(prompt: str) -> Tuple[str, Optional[str], List[Tuple[str, str]]]:
    """Extract public visible examples strictly from the problem prompt (ZERO hidden-test leakage).
    Returns (kind, method_name_or_None, [(inp, out), ...])."""
    m_cls = re.search(r"class Solution:\s*\n\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", prompt)
    if m_cls:
        method = m_cls.group(1)
        lc = re.findall(r"Input:\s*([^\n]+)\n+Output:\s*([^\n]+)", prompt)
        pairs = [(a.strip(), b.strip()) for a, b in lc if a.strip() and b.strip()][:3]
        return "leetcode", method, pairs
    at = re.findall(
        r"Sample Input\s*\d*\s*\n+(.*?)\n+Sample Output\s*\d*\s*\n+(.*?)(?:\n\n|\nSample Input|\nRemember|\nExisting|\Z)",
        prompt,
        re.S,
    )
    pairs = [(a.strip() + "\n", b.strip()) for a, b in at if a.strip() and b.strip()][:3]
    return "stdin", None, pairs


def check_public_smoke(code: str, pub_spec: Tuple[str, Optional[str], List[Tuple[str, str]]], timeout_s: float = 4.0) -> Tuple[bool, int]:
    """Check syntax + public prompt examples ONLY (never touches hidden tests!). Returns (syntax_ok, n_public_pass)."""
    kind, method, examples = pub_spec
    try:
        compile(code, "<cand>", "exec")
    except SyntaxError:
        return False, 0
    if not examples:
        return True, 0
    passed = 0
    with tempfile.TemporaryDirectory(prefix="sib_smk_") as td:
        sol = Path(td) / "solution.py"
        if kind == "stdin":
            sol.write_text(code, encoding="utf-8")
            for inp, exp in examples:
                try:
                    p = subprocess.run([sys.executable, str(sol)], input=inp, capture_output=True, text=True, timeout=timeout_s)
                    if p.returncode == 0 and p.stdout.strip() == exp.strip():
                        passed += 1
                except Exception:
                    pass
        else:
            # LeetCode class Solution method runner using ast.literal_eval on visible Input:/Output:
            header = "from typing import *\nimport math, collections, heapq, bisect, itertools, functools\n"
            sol.write_text(header + code, encoding="utf-8")
            for inp_str, exp_str in examples:
                runner = (
                    "import ast, json, sys\n"
                    "import solution\n"
                    f"env = {{}}\n"
                    f"exec({inp_str!r}, {{'true': True, 'false': False, 'null': None}}, env)\n"
                    f"res = getattr(solution.Solution(), {method!r})(**env)\n"
                    f"exp = eval({exp_str!r}, {{'true': True, 'false': False, 'null': None}})\n"
                    "sys.exit(0 if res == exp else 1)\n"
                )
                try:
                    p = subprocess.run([sys.executable, "-c", runner], cwd=td, capture_output=True, text=True, timeout=timeout_s)
                    if p.returncode == 0:
                        passed += 1
                except Exception:
                    pass
    return True, passed


@torch.no_grad()
def generate_siblings_batched(
    decoder,
    prompt_ids: Sequence[int],
    n_siblings: int,
    max_new_tokens: int,
    temp: float,
    top_p: float,
    think_cap: int,
    think_reserve: int,
    seed_base: int,
    collect_expert_stats: bool = False,
) -> Dict[str, Any]:
    """Exact sibling batched decode (prefill ONCE, clone into B lanes!) with matched per-lane RNG and confidence logging."""
    from cached_decoder import BatchedDecodeState, EOS_TOKENS, THINK_CLOSE, THINK_OPEN, ThinkGuard

    t0 = time.monotonic()
    logits0, st0 = decoder.prefill(prompt_ids)
    init_states = [st0.clone() for _ in range(n_siblings)]
    bstate = BatchedDecodeState.from_single_states(init_states)
    logits = logits0.expand(n_siblings, -1).contiguous()
    del st0

    gens = [torch.Generator(device=logits.device).manual_seed(seed_base + i * 997) for i in range(n_siblings)]
    guards = [ThinkGuard(in_think=bool(prompt_ids and prompt_ids[-1] == THINK_OPEN), cap=think_cap, reserve=think_reserve) if think_cap > 0 else None for _ in range(n_siblings)]
    active = list(range(n_siblings))
    gen_ids: List[List[int]] = [[] for _ in range(n_siblings)]
    token_lps: List[List[float]] = [[] for _ in range(n_siblings)]
    think_forced = [False] * n_siblings
    step0_lane0_logits = logits[0].detach().float().cpu() if collect_expert_stats else None

    # Optional hook to measure exact unique MoE experts per layer per batched step
    uniq_counts: List[int] = []
    active_lane_counts: List[int] = []
    hook_handles = []
    if collect_expert_stats:
        for blk in decoder.model.layers:
            def _make_hook():
                def _hook(_mod, _inp, out):
                    # Router outputs logits [B_act, E]
                    if out.ndim == 2 and out.shape[1] == 256:
                        topi = torch.topk(out, 8, dim=-1).indices
                        uniq_counts.append(int(torch.unique(topi).numel()))
                        active_lane_counts.append(int(out.shape[0]))
                return _hook
            hook_handles.append(blk.moe.router.register_forward_hook(_make_hook()))

    try:
        for step_idx in range(max_new_tokens):
            if not active:
                break
            rem = max_new_tokens - step_idx
            next_toks: List[int] = []
            keep_pos: List[int] = []
            keep_orig: List[int] = []
            for pos, orig in enumerate(active):
                g = guards[orig]
                if g is not None and g.due(rem):
                    tok = THINK_CLOSE
                    lp = float(F.log_softmax(logits[pos].float(), dim=-1)[tok].item())
                    think_forced[orig] = True
                else:
                    tok, lp = sample_next_token_seeded(logits[pos], temp, top_p, gens[orig])
                if g is not None:
                    g.observe(tok)
                if tok in EOS_TOKENS:
                    continue
                gen_ids[orig].append(tok)
                token_lps[orig].append(lp)
                if step_idx + 1 < max_new_tokens:
                    next_toks.append(tok)
                    keep_pos.append(pos)
                    keep_orig.append(orig)
            if not keep_orig:
                break
            if len(keep_pos) < len(active):
                bstate = bstate.select(keep_pos)
            active = keep_orig
            logits, bstate = decoder.step_batch(next_toks, bstate)
    finally:
        for hh in hook_handles:
            hh.remove()

    wall_s = time.monotonic() - t0
    tot_toks = sum(len(g) for g in gen_ids)
    mean_u = sum(uniq_counts) / max(1, len(uniq_counts)) if uniq_counts else 0.0
    mean_slots = sum(8 * b for b in active_lane_counts) / max(1, len(active_lane_counts)) if active_lane_counts else 0.0
    ratio_of_means = mean_slots / max(mean_u, 1e-6) if mean_u > 0 else 0.0
    mean_of_ratios = (sum((8 * b) / max(u, 1) for b, u in zip(active_lane_counts, uniq_counts)) / max(1, len(uniq_counts))) if uniq_counts else 0.0

    return {
        "gen_ids": gen_ids,
        "token_lps": token_lps,
        "think_forced": think_forced,
        "wall_s": round(wall_s, 3),
        "total_tokens": tot_toks,
        "tok_per_s": round(tot_toks / max(wall_s, 1e-6), 2),
        "mean_unique_experts": round(mean_u, 3),
        "ratio_of_means_reuse": round(ratio_of_means, 3),
        "mean_of_ratios_reuse": round(mean_of_ratios, 3),
        "step0_lane0_logits": step0_lane0_logits,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/content/hf_models")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sys-steps", type=int, default=96)
    ap.add_argument("--max-new", type=int, default=1280)
    ap.add_argument("--think-cap", type=int, default=768)
    ap.add_argument("--think-reserve", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    args = ap.parse_args()

    import qwen4_cuda_trunk as T
    from cached_decoder import CachedQwen4Decoder, DynamicPleTable, THINK_CLOSE, enable_dense_weight_cache
    from qwen4_chat_helper import load_encoding

    oq3e_dir = Path(args.work_dir) / "qwen4_oq3e"
    fast_tok, encoder_cls = load_encoding(oq3e_dir)
    device = torch.device("cuda")
    cfg = T.TrunkConfig()
    src = T.ShardedSource(oq3e_dir)
    model = T.build_trunk(src, cfg, device=device, with_lora=False, log=lambda m: print(m, flush=True))
    ple_table = T.load_ple_table(src, cfg)
    dyn_ple = DynamicPleTable(ple_table)
    decoder = CachedQwen4Decoder(model, dyn_ple, device=device)
    enable_dense_weight_cache(model, cd=torch.bfloat16)

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    tasks = dataset["eval_holdout"]  # 12 disjoint unseen lcb_hard tasks

    def encode_prompt(prompt_text: str) -> List[int]:
        enc = encoder_cls(fast_tok)
        p_segs = enc.encode([{"role": "user", "content": prompt_text}], add_generation_prompt=True, reasoning_effort="low")
        p_ids: List[int] = []
        for seg in p_segs:
            if seg.text:
                p_ids.extend(fast_tok.tokenize_segment(seg.text, allow_special=seg.allow_special))
        return p_ids

    # =========================================================================
    # PART 1: PURE SYSTEMS BENCHMARK (8 sequential vs B=4x2 vs B=8x1, matched RNG!)
    # =========================================================================
    print("\n=== EXP C PART 1: SYSTEMS THROUGHPUT, EXPERT REUSE & NUMERICAL EQUIVALENCE ===", flush=True)
    p0 = encode_prompt(tasks[0]["prompt"])
    # Warmup
    _ = generate_siblings_batched(decoder, p0, 2, 8, args.temp, args.top_p, 0, 0, 5000)

    # Sequential B=1 x 8 (matched seeds 7000 + i*997)
    seq_wall, seq_toks = 0.0, 0
    seq_lane0_ids, seq_lane0_logits = None, None
    for i in range(8):
        r1 = generate_siblings_batched(decoder, p0, 1, args.sys_steps, args.temp, args.top_p, 0, 0, 7000 + i * 997, collect_expert_stats=(i == 0))
        seq_wall += r1["wall_s"]
        seq_toks += r1["total_tokens"]
        if i == 0:
            seq_lane0_ids = r1["gen_ids"][0]
            seq_lane0_logits = r1["step0_lane0_logits"]
    seq_tps = round(seq_toks / max(seq_wall, 1e-6), 2)

    # Batched B=4 x 2
    b4_wall, b4_toks = 0.0, 0
    b4_reuses = []
    for half in range(2):
        r4 = generate_siblings_batched(decoder, p0, 4, args.sys_steps, args.temp, args.top_p, 0, 0, 7000 + half * 4 * 997, collect_expert_stats=True)
        b4_wall += r4["wall_s"]
        b4_toks += r4["total_tokens"]
        b4_reuses.append(r4["mean_of_ratios_reuse"])
    b4_tps = round(b4_toks / max(b4_wall, 1e-6), 2)

    # Batched B=8 x 1
    r8 = generate_siblings_batched(decoder, p0, 8, args.sys_steps, args.temp, args.top_p, 0, 0, 7000, collect_expert_stats=True)
    b8_tps = r8["tok_per_s"]
    b8_speedup = round(b8_tps / max(seq_tps, 1e-6), 3)
    b4_speedup = round(b4_tps / max(seq_tps, 1e-6), 3)
    lane0_logit_diff = float((seq_lane0_logits - r8["step0_lane0_logits"]).abs().max().item())
    lane0_exact_match_prefix = 0
    for a, b in zip(seq_lane0_ids, r8["gen_ids"][0]):
        if a == b:
            lane0_exact_match_prefix += 1
        else:
            break

    sys_bench = {
        "sys_steps": args.sys_steps,
        "seq_b1x8_wall_s": round(seq_wall, 3),
        "seq_b1x8_toks": seq_toks,
        "seq_b1x8_tps": seq_tps,
        "batched_b4x2_wall_s": round(b4_wall, 3),
        "batched_b4x2_tps": b4_tps,
        "batched_b4_speedup_vs_seq": b4_speedup,
        "batched_b4_mean_of_ratios_reuse": round(sum(b4_reuses) / len(b4_reuses), 3),
        "batched_b8x1_wall_s": r8["wall_s"],
        "batched_b8x1_toks": r8["total_tokens"],
        "batched_b8x1_tps": b8_tps,
        "batched_b8_speedup_vs_seq": b8_speedup,
        "batched_b8_mean_unique_experts": r8["mean_unique_experts"],
        "batched_b8_ratio_of_means_reuse": r8["ratio_of_means_reuse"],
        "batched_b8_mean_of_ratios_reuse": r8["mean_of_ratios_reuse"],
        "lane0_step0_max_abs_logit_diff": round(lane0_logit_diff, 6),
        "lane0_matched_rng_prefix_len": lane0_exact_match_prefix,
        "systems_pass_b8_1p5x_tps_and_2x_reuse": (b8_speedup >= 1.5) and (r8["mean_of_ratios_reuse"] >= 2.0),
    }
    print(json.dumps(sys_bench, indent=2), flush=True)

    # =========================================================================
    # PART 2: 12 UNSEEN LCB_HARD TASKS — B=8 EXACT SIBLINGS + PUBLIC-ONLY SELECTOR + OFFLINE DEEPCONF
    # =========================================================================
    print("\n=== EXP C PART 2: 12 UNSEEN LCB_HARD TASKS (B=8 EXACT SIBLINGS + OFFLINE DEEPCONF) ===", flush=True)
    task_rows = []
    for t_idx, ex in enumerate(tasks):
        pids = encode_prompt(ex["prompt"])
        pub_examples = extract_public_examples(ex["prompt"])
        res = generate_siblings_batched(
            decoder, pids, 8, args.max_new, args.temp, args.top_p,
            args.think_cap, args.think_reserve, seed_base=80000 + t_idx * 10000,
            collect_expert_stats=(t_idx < 3),
        )
        lanes = []
        for l_idx in range(8):
            gids = res["gen_ids"][l_idx]
            lps = res["token_lps"][l_idx]
            txt = fast_tok._enc.decode(gids)
            code = L2.extract_py_block(txt.split("</think>")[-1] if "</think>" in txt else txt)
            syn_ok, n_pub = check_public_smoke(code, pub_examples)
            hidden_pass = L2.eval_python_task_code(ex, code)
            mean_lp = sum(lps) / max(1, len(lps))
            # Prefix confidence at checkpoints for offline DeepConf simulation
            conf_at = {}
            for cp in (256, 384, 512):
                seg = lps[: min(len(lps), cp)]
                conf_at[str(cp)] = round(sum(seg) / max(1, len(seg)), 5)
            lanes.append({
                "lane": l_idx,
                "n_toks": len(gids),
                "think_toks": gids.index(THINK_CLOSE) if THINK_CLOSE in gids else len(gids),
                "think_forced": res["think_forced"][l_idx],
                "syntax_ok": syn_ok,
                "n_public_pass": n_pub,
                "mean_logprob": round(mean_lp, 5),
                "conf_at": conf_at,
                "hidden_pass": hidden_pass,
            })

        # Public-only selection (NO hidden test access!): rank by (n_public_pass, syntax_ok, mean_logprob)
        b1_pass = lanes[0]["hidden_pass"]
        b4_best = max(lanes[:4], key=lambda r: (r["n_public_pass"], int(r["syntax_ok"]), r["mean_logprob"]))
        b8_best = max(lanes, key=lambda r: (r["n_public_pass"], int(r["syntax_ok"]), r["mean_logprob"]))
        oracle_b4 = any(r["hidden_pass"] for r in lanes[:4])
        oracle_b8 = any(r["hidden_pass"] for r in lanes)
        task_rows.append({
            "id": ex["id"],
            "n_public_examples": len(pub_examples[2]),
            "wall_s": res["wall_s"],
            "tok_per_s": res["tok_per_s"],
            "b8_reuse_mor": res["mean_of_ratios_reuse"],
            "b1_pass": b1_pass,
            "b4_public_selected_pass": b4_best["hidden_pass"],
            "b8_public_selected_pass": b8_best["hidden_pass"],
            "oracle_b4_pass": oracle_b4,
            "oracle_b8_pass": oracle_b8,
            "lanes": lanes,
        })
        print(
            f"  [{t_idx+1:2d}/12] {ex['id']}: B1={b1_pass} B4_pub={b4_best['hidden_pass']} B8_pub={b8_best['hidden_pass']} "
            f"oracle8={oracle_b8} (pub_ex={len(pub_examples[2])} {res['wall_s']}s {res['tok_per_s']} tok/s)",
            flush=True,
        )

    # Offline DeepConf pruning simulation across checkpoints (cp in {256, 384, 512}, keep top k in {2, 4})
    full_tokens = sum(sum(l["n_toks"] for l in r["lanes"]) for r in task_rows)
    b8_pub_solves = sum(1 for r in task_rows if r["b8_public_selected_pass"])
    deepconf_grid = []
    for cp in (256, 384, 512):
        for keep_k in (2, 4):
            sim_toks = 0
            sim_solves = 0
            for r in task_rows:
                ranked = sorted(r["lanes"], key=lambda l: l["conf_at"][str(cp)], reverse=True)
                kept = ranked[:keep_k]
                pruned = ranked[keep_k:]
                sim_toks += sum(l["n_toks"] for l in kept) + sum(min(l["n_toks"], cp) for l in pruned)
                best_k = max(kept, key=lambda l: (l["n_public_pass"], int(l["syntax_ok"]), l["mean_logprob"]))
                if best_k["hidden_pass"]:
                    sim_solves += 1
            savings_pct = round(100.0 * (1.0 - sim_toks / max(1, full_tokens)), 2)
            deepconf_grid.append({
                "prune_at_tok": cp,
                "keep_k": keep_k,
                "sim_tokens": sim_toks,
                "token_savings_pct": savings_pct,
                "public_selected_solves": sim_solves,
                "lost_solves_vs_full_b8": b8_pub_solves - sim_solves,
                "deepconf_pass": (savings_pct >= 25.0) and (sim_solves >= b8_pub_solves),
            })

    b1_solves = sum(1 for r in task_rows if r["b1_pass"])
    b4_pub_solves = sum(1 for r in task_rows if r["b4_public_selected_pass"])
    or4_solves = sum(1 for r in task_rows if r["oracle_b4_pass"])
    or8_solves = sum(1 for r in task_rows if r["oracle_b8_pass"])

    out = {
        "systems_benchmark": sys_bench,
        "intelligence_summary": {
            "n_tasks": len(task_rows),
            "b1_lane0_solves": b1_solves,
            "b4_public_selected_solves": b4_pub_solves,
            "b8_public_selected_solves": b8_pub_solves,
            "b8_gain_vs_b1": b8_pub_solves - b1_solves,
            "intelligence_pass_ge_3_gain": (b8_pub_solves - b1_solves) >= 3,
            "oracle_b4_pass_at_4": or4_solves,
            "oracle_b8_pass_at_8": or8_solves,
            "full_b8_total_tokens": full_tokens,
        },
        "offline_deepconf_grid": deepconf_grid,
        "tasks": task_rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== EXP C EXACT SIBLING BATCHING SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in out.items() if k != "tasks"}, indent=2), flush=True)
    print("STATUS: EXP_C_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
