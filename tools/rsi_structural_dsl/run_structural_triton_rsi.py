#!/usr/bin/env python3
"""Preregistered Structural Triton Evolution Experiment (per gpt-6.3-astra 2026-12-23).

8 paired seeds x 5 rounds x 3 proposals x 5 arms = 600 structural evaluations:
  - Arm U : Uniform legal program sampling (no inheritance, 0 LLM calls)
  - Arm E : Uniform legal mutations of incumbent (stochastic evolution, 0 LLM calls)
  - Arm F : Qwen4 + measurement history (no parent source)
  - Arm R : Qwen4 + incumbent source + feedback (recursive inheritance)
  - Arm T : Launch-only autotuning on fixed baseline skeleton (60 matched launch trials)

Every structural proposal receives 4 legal launch configs [(16,2),(32,4),(64,2),(64,4)].
All finalists (plus every promoted R lineage step for recursive-depth auditing!) are confirmed
with 40 interleaved L2-flushed A/B pairs on 8 SEALED confirmation workloads.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_loop1_kernel_rsi as L1
import structural_triton_dsl as DSL


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ssh_exec(session: str, remote_cmd: str, *, stdin_text: Optional[str] = None, timeout_s: int = 300) -> subprocess.CompletedProcess:
    return L1._ssh_exec(session, remote_cmd, stdin_text=stdin_text, timeout_s=timeout_s)


def upload_dsl_worker(session: str) -> None:
    p0 = ssh_exec(session, "mkdir -p /content/rsi_dsl", timeout_s=30)
    if p0.returncode != 0:
        raise RuntimeError(f"mkdir failed: {p0.stderr}")
    for fname in ("structural_triton_dsl.py", "dsl_gpu_worker.py"):
        src = (Path(__file__).resolve().parent / fname).read_text(encoding="utf-8")
        p = ssh_exec(session, f"cat > /content/rsi_dsl/{fname}", stdin_text=src, timeout_s=45)
        if p.returncode != 0:
            raise RuntimeError(f"upload {fname} failed: {p.stderr}")


def run_remote_worker(session: str, mode: str, payload: Dict[str, Any], n_pairs: int = 10, timeout_s: int = 420) -> Dict[str, Any]:
    p_up = ssh_exec(session, "cat > /content/rsi_dsl/in.json", stdin_text=json.dumps(payload), timeout_s=45)
    if p_up.returncode != 0:
        raise RuntimeError(f"upload in.json failed: {p_up.stderr}")
    p_run = ssh_exec(
        session,
        f"python3 /content/rsi_dsl/dsl_gpu_worker.py --mode {mode} --in-json /content/rsi_dsl/in.json --out-json /content/rsi_dsl/out.json --n-pairs {n_pairs}",
        timeout_s=timeout_s,
    )
    if p_run.returncode != 0:
        raise RuntimeError(f"remote worker mode={mode} failed rc={p_run.returncode}: {(p_run.stderr or p_run.stdout)[-600:]}")
    p_dl = ssh_exec(session, "cat /content/rsi_dsl/out.json", timeout_s=45)
    if p_dl.returncode != 0:
        raise RuntimeError(f"download out.json failed: {p_dl.stderr}")
    return json.loads(p_dl.stdout)


DSL_SYSTEM_PROMPT = """You are an expert GPU systems architect designing a composable structural optimization program for Qwen4-35B-A3B's 3-bit packed MoE kernel (gs=64) on NVIDIA L4/T4.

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


def build_llm_prompt(
    *,
    arm: str,
    incumbent_prog: Optional[Dict[str, Any]],
    incumbent_metrics: Optional[Dict[str, Any]],
    history: List[Dict[str, Any]],
    round_idx: int,
    cand_idx: int,
) -> str:
    hist_lines = []
    for h in history[-9:]:
        if h.get("ok"):
            ps = h.get("per_shape") or {}
            b1g = ps.get("B1_gate_512x2048", {}).get("speedup", 0)
            b8g = ps.get("B8_gate_512x2048", {}).get("speedup", 0)
            b8d = ps.get("B8_down_2048x512", {}).get("speedup", 0)
            hist_lines.append(
                f"- {h['tag']}: geomean={h['geomean_speedup']:.4f}x (B1_gate={b1g:.2f}x B8_gate={b8g:.2f}x B8_down={b8d:.2f}x) "
                f"bn={h.get('block_n')} nw={h.get('num_warps')}"
            )
        else:
            hist_lines.append(f"- {h['tag']}: INVALID ({str(h.get('error', ''))[:100]})")
    hist_txt = "\n".join(hist_lines) if hist_lines else "(none yet — Round 1)"

    directives = [
        "Specialize small-M/large-K vs large-M/high-reuse regimes using a branch node with distinct leaf optimizations.",
        "Improve memory bandwidth & cache locality (uint32_aligned, evict_w, unroll_groups, expert_grouped/expert_sorted, or schedule).",
        "Compose a refined depth-2 dispatch tree targeting whichever workload shape currently has the lowest speedup.",
    ]
    directive = directives[cand_idx % len(directives)]

    if arm == "R" and incumbent_prog is not None:
        ps = (incumbent_metrics or {}).get("per_shape") or {}
        per_str = ", ".join(f"{k}={v.get('speedup', 0):.3f}x" for k, v in ps.items())
        return (
            f"Round {round_idx + 1}, Proposal {cand_idx + 1} (Recursive Inheritance).\n"
            f"Current best incumbent program (geomean={(incumbent_metrics or {}).get('geomean_speedup', 1.0):.4f}x; {per_str}):\n"
            f"```json\n{json.dumps(incumbent_prog, indent=2)}\n```\n\n"
            f"Recent measurement log:\n{hist_txt}\n\n"
            f"Directive: {directive}\n"
            "Make a concrete structural improvement over the incumbent (do NOT return an identical copy). "
            "Output ONLY ONE ```json ... ``` block."
        )
    else:
        return (
            f"Round {round_idx + 1}, Proposal {cand_idx + 1} (Fresh Proposal with Measurement History, no incumbent source).\n"
            f"Recent measurement log:\n{hist_txt}\n\n"
            f"Directive: {directive}\n"
            "Propose a high-performing legal structural JSON program maximizing geometric-mean speedup across all 6 workloads. "
            "Output ONLY ONE ```json ... ``` block."
        )


def paired_onesided_permutation_p(a: List[float], b: List[float]) -> float:
    """Exact paired one-sided permutation test for H1: mean(a - b) > 0 (2^n exact for n<=16)."""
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
    ap = argparse.ArgumentParser(description="Astra's 8-seed x 5-arm Structural Triton Evolution Study.")
    ap.add_argument("--colab-session", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--local-model", default="qwen4-35b-a3b")
    ap.add_argument("--n-seeds", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--proposals-per-round", type=int, default=3)
    ap.add_argument("--max-new-llm-calls", type=int, default=0)
    ap.add_argument("--max-new-ue-seeds", type=int, default=0)
    ap.add_argument("--pilot-only", action="store_true")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "study_state.json"
    state: Dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    eval_cache: Dict[str, Any] = state.setdefault("prog_eval_cache", {})
    llm_cache: Dict[str, Any] = state.setdefault("llm_cache", {})

    def save_state() -> None:
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    upload_dsl_worker(args.colab_session)

    # =========================================================================
    # 0. PILOT GATE: 100 uniform legal programs, >=60% executable & exact!
    # =========================================================================
    if "pilot_gate" not in state:
        print("=== PILOT GATE: 100 UNIFORM LEGAL STRUCTURAL PROGRAMS ===", flush=True)
        rng_p = random.Random(20261223)
        pilot_progs = [DSL.sample_uniform_program(rng_p) for _ in range(100)]
        pilot_res = run_remote_worker(args.colab_session, "pilot", {"programs": pilot_progs}, timeout_s=300)
        state["pilot_gate"] = pilot_res
        save_state()
        print(f"Pilot Gate: {pilot_res['n_valid']}/{pilot_res['n_total']} ({100*pilot_res['valid_rate']:.1f}%) PASS={pilot_res['pilot_pass_60pct']}", flush=True)
        if not pilot_res.get("pilot_pass_60pct"):
            print("PILOT GATE FAILED (<60% valid)! Aborting before 5-arm study.", flush=True)
            return 2
    else:
        pr = state["pilot_gate"]
        print(f"Loaded cached Pilot Gate: {pr['n_valid']}/{pr['n_total']} ({100*pr['valid_rate']:.1f}%) PASS={pr['pilot_pass_60pct']}", flush=True)

    if args.pilot_only:
        print("STATUS: PILOT_COMPLETE", flush=True)
        return 0

    # =========================================================================
    # 1. ARM T: LAUNCH-ONLY AUTOTUNING (60 trials on fixed baseline skeleton)
    # =========================================================================
    if "arm_T" not in state:
        print("\n=== ARM T: LAUNCH-ONLY AUTOTUNING (60 trials on fixed baseline skeleton) ===", flush=True)
        t_res = run_remote_worker(args.colab_session, "autotune60", {}, n_pairs=10, timeout_s=420)
        state["arm_T"] = t_res
        save_state()
    else:
        t_res = state["arm_T"]
    print(f"Arm T best dev: bn={t_res['best']['block_n']} nw={t_res['best']['num_warps']} ns={t_res['best']['num_stages']} geomean={t_res['best']['geomean_speedup']}x", flush=True)

    # Helper to evaluate a batch of structural programs with caching by canonical program JSON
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
            # Batch in chunks of 16 to keep each remote call fast (<2 min)
            for i in range(0, len(to_run), 16):
                chunk = to_run[i : i + 16]
                res = run_remote_worker(args.colab_session, "eval_batch", {"items": chunk}, n_pairs=6, timeout_s=420)
                for row in res["results"]:
                    ck = row["tag"]
                    rec = {k: v for k, v in row.items() if k != "tag"}
                    eval_cache[ck] = rec
                    for tg in key_to_tags[ck]:
                        out[tg] = copy.deepcopy(rec)
                save_state()
        return out

    # Evaluate baseline once for reference
    base_eval = eval_programs_batch([("base", DSL.BASELINE_PROGRAM)])["base"]
    print(f"Baseline dev sanity: geomean={base_eval.get('geomean_speedup')}x bn={base_eval.get('block_n')} nw={base_eval.get('num_warps')}", flush=True)

    # =========================================================================
    # 2. ARMS U & E (ZERO LLM CALLS — checkpointed per seed!)
    # =========================================================================
    ue_seeds: Dict[str, Any] = state.setdefault("arms_UE", {})
    ue_budget = args.max_new_ue_seeds if args.max_new_ue_seeds > 0 else 10**9
    ue_done_now = 0
    if len(ue_seeds) < args.n_seeds:
        print(f"\n=== ARMS U (Uniform) & E (Stochastic Mutation) across {args.n_seeds} paired seeds (budget={ue_budget}) ===", flush=True)
        for s in range(args.n_seeds):
            if str(s) in ue_seeds:
                continue
            if ue_done_now >= ue_budget:
                print(f"STATUS: PARTIAL_UE (completed {len(ue_seeds)}/{args.n_seeds} U/E seeds)", flush=True)
                return 0
            ue_done_now += 1
            rng_u = random.Random(50000 + s * 131)
            u_progs = [(f"s{s}_U_{k}", DSL.sample_uniform_program(rng_u)) for k in range(args.rounds * args.proposals_per_round)]
            u_evals = eval_programs_batch(u_progs)
            u_best_prog, u_best_res = DSL.BASELINE_PROGRAM, base_eval
            u_valid = 0
            for tg, pr in u_progs:
                r = u_evals[tg]
                if r.get("ok"):
                    u_valid += 1
                    if r["geomean_speedup"] > u_best_res["geomean_speedup"]:
                        u_best_prog, u_best_res = pr, r

            # Arm E: 5 rounds x 3 uniform mutations of incumbent
            rng_e = random.Random(60000 + s * 131)
            e_inc_prog, e_inc_res = DSL.BASELINE_PROGRAM, base_eval
            e_valid = 0
            e_lineage = [{"round": 0, "program": e_inc_prog, "dev_geomean": e_inc_res["geomean_speedup"], "block_n": e_inc_res["block_n"], "num_warps": e_inc_res["num_warps"]}]
            for r_idx in range(args.rounds):
                r_cands = [(f"s{s}_E_r{r_idx}_c{c}", DSL.mutate_program_uniform(e_inc_prog, rng_e)) for c in range(args.proposals_per_round)]
                r_evals = eval_programs_batch(r_cands)
                best_r_prog, best_r_res = e_inc_prog, e_inc_res
                for tg, pr in r_cands:
                    rv = r_evals[tg]
                    if rv.get("ok"):
                        e_valid += 1
                        if rv["geomean_speedup"] > best_r_res["geomean_speedup"]:
                            best_r_prog, best_r_res = pr, rv
                if best_r_res["geomean_speedup"] > e_inc_res["geomean_speedup"] + 1e-4:
                    e_inc_prog, e_inc_res = best_r_prog, best_r_res
                    e_lineage.append({"round": r_idx + 1, "program": e_inc_prog, "dev_geomean": e_inc_res["geomean_speedup"], "block_n": e_inc_res["block_n"], "num_warps": e_inc_res["num_warps"]})

            ue_seeds[str(s)] = {
                "U": {"valid": u_valid, "total": args.rounds * args.proposals_per_round, "best_prog": u_best_prog, "best_dev": u_best_res},
                "E": {"valid": e_valid, "total": args.rounds * args.proposals_per_round, "best_prog": e_inc_prog, "best_dev": e_inc_res, "lineage": e_lineage},
            }
            save_state()
            print(f"  [Seed {s}] U dev={u_best_res['geomean_speedup']:.4f}x (v={u_valid}/15) | E dev={e_inc_res['geomean_speedup']:.4f}x (v={e_valid}/15, steps={len(e_lineage)-1})", flush=True)
        if len(ue_seeds) < args.n_seeds:
            print(f"STATUS: PARTIAL_UE (completed {len(ue_seeds)}/{args.n_seeds} U/E seeds)", flush=True)
            return 0

    # =========================================================================
    # 3. ARMS F & R (PURE QWEN4 — resumable with --max-new-llm-calls)
    # =========================================================================
    llm_budget = [args.max_new_llm_calls if args.max_new_llm_calls > 0 else 10**9]
    fr_seeds: Dict[str, Any] = state.setdefault("arms_FR", {})

    print(f"\n=== ARMS F (Qwen4 + History) & R (Qwen4 + Incumbent + Feedback) across {args.n_seeds} seeds (budget={llm_budget[0]}) ===", flush=True)
    for s in range(args.n_seeds):
        s_key = str(s)
        s_rec = fr_seeds.setdefault(s_key, {})

        for arm in ("F", "R"):
            if arm in s_rec and s_rec[arm].get("done"):
                continue
            inc_prog = DSL.BASELINE_PROGRAM
            inc_res = base_eval
            best_prog = DSL.BASELINE_PROGRAM
            best_res = base_eval
            history: List[Dict[str, Any]] = []
            lineage = [{"round": 0, "program": inc_prog, "dev_geomean": inc_res["geomean_speedup"], "block_n": inc_res["block_n"], "num_warps": inc_res["num_warps"]}]
            n_valid = 0
            n_dups = 0
            seen_keys = set()
            total_prompt_tok = 0
            total_comp_tok = 0
            total_llm_s = 0.0

            for r_idx in range(args.rounds):
                import concurrent.futures

                round_jobs = []
                for c_idx in range(args.proposals_per_round):
                    tag = f"s{s}_{arm}_r{r_idx+1}_c{c_idx+1}"
                    if tag in llm_cache:
                        round_jobs.append((c_idx, tag, llm_cache[tag], None))
                    else:
                        if llm_budget[0] <= 0:
                            print(f"STATUS: PARTIAL (paused before {tag})", flush=True)
                            return 0
                        llm_budget[0] -= 1
                        u_prompt = build_llm_prompt(
                            arm=arm,
                            incumbent_prog=inc_prog if arm == "R" else None,
                            incumbent_metrics=inc_res if arm == "R" else None,
                            history=history,
                            round_idx=r_idx,
                            cand_idx=c_idx,
                        )
                        seed_val = (70000 if arm == "F" else 80000) + s * 211 + r_idx * 17 + c_idx
                        round_jobs.append((c_idx, tag, None, (u_prompt, seed_val)))

                uncached = [(tag, job_spec) for _, tag, cached, job_spec in round_jobs if cached is None]
                if uncached:
                    def _run_one(item):
                        tg, (up, sd) = item
                        raw, meta = L1.call_local_llm(
                            args.base_url, args.local_model, DSL_SYSTEM_PROMPT, up,
                            temperature=0.7, max_tokens=2048,
                            seed=sd,
                            timeout_s=180.0,
                        )
                        prog, perr = DSL.extract_json_program(raw)
                        return tg, {"raw_len": len(raw), "llm": meta, "program": prog, "parse_err": perr}

                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(uncached)) as ex:
                        for tg, entry in ex.map(_run_one, uncached):
                            llm_cache[tg] = entry
                    save_state()

                round_cands = []
                for _, tag, _, _ in round_jobs:
                    c_entry = llm_cache[tag]
                    meta = c_entry.get("llm") or {}
                    total_prompt_tok += int(meta.get("prompt_tokens", 0))
                    total_comp_tok += int(meta.get("completion_tokens", 0))
                    total_llm_s += float(meta.get("wall_s", 0.0))
                    round_cands.append((tag, c_entry))

                # Evaluate all 3 proposals in this round in ONE warm GPU batch!
                to_eval = []
                for tag, c_entry in round_cands:
                    if c_entry["program"] is not None:
                        to_eval.append((tag, c_entry["program"]))
                batch_res = eval_programs_batch(to_eval) if to_eval else {}

                best_r_prog, best_r_res = inc_prog, inc_res
                for tag, c_entry in round_cands:
                    prog = c_entry["program"]
                    if prog is None:
                        rv = {"ok": False, "error": c_entry["parse_err"]}
                    else:
                        rv = batch_res[tag]
                        ok_g, _ = DSL.validate_program(prog)
                        if ok_g:
                            ck = DSL.canonical_key(prog)
                            if ck in seen_keys:
                                n_dups += 1
                            seen_keys.add(ck)
                    history.append({"tag": tag, **rv})
                    if rv.get("ok"):
                        n_valid += 1
                        if rv["geomean_speedup"] > best_res["geomean_speedup"]:
                            best_prog, best_res = prog, rv
                        if rv["geomean_speedup"] > best_r_res["geomean_speedup"]:
                            best_r_prog, best_r_res = prog, rv
                    print(
                        f"  [{tag}] ok={rv.get('ok')} gm={rv.get('geomean_speedup', 0.0):.4f}x "
                        f"err={str(rv.get('error', ''))[:60]}",
                        flush=True,
                    )

                if arm == "R" and best_r_res["geomean_speedup"] > inc_res["geomean_speedup"] + 1e-4:
                    inc_prog, inc_res = best_r_prog, best_r_res
                    lineage.append({
                        "round": r_idx + 1,
                        "program": inc_prog,
                        "dev_geomean": inc_res["geomean_speedup"],
                        "block_n": inc_res["block_n"],
                        "num_warps": inc_res["num_warps"],
                    })

            s_rec[arm] = {
                "done": True,
                "valid": n_valid,
                "total": args.rounds * args.proposals_per_round,
                "duplicates": n_dups,
                "best_prog": inc_prog if arm == "R" else best_prog,
                "best_dev": inc_res if arm == "R" else best_res,
                "lineage": lineage if arm == "R" else [],
                "llm_cost": {
                    "prompt_tokens": total_prompt_tok,
                    "completion_tokens": total_comp_tok,
                    "wall_s": round(total_llm_s, 1),
                },
            }
            save_state()
            print(
                f"  -> [Seed {s} Arm {arm}] DONE dev_gm={s_rec[arm]['best_dev']['geomean_speedup']:.4f}x "
                f"valid={n_valid}/{args.rounds * args.proposals_per_round} dups={n_dups}",
                flush=True,
            )

    # =========================================================================
    # 4. SEALED CONFIRMATION (40 interleaved A/B pairs on 8 sealed workloads!)
    #    Confirms ALL 5 arms' finalists + EVERY promoted R lineage step!
    # =========================================================================
    if "sealed_confirm" not in state:
        print("\n=== SEALED CONFIRMATION GATE (40 pairs x 8 sealed workloads, finalists + R lineages) ===", flush=True)
        confirm_items = []
        # Arm T finalist
        confirm_items.append({
            "tag": "arm_T",
            "program": t_res["best"]["program"],
            "block_n": t_res["best"]["block_n"],
            "num_warps": t_res["best"]["num_warps"],
        })
        for s in range(args.n_seeds):
            sk = str(s)
            for arm, rec in (
                ("U", state["arms_UE"][sk]["U"]),
                ("E", state["arms_UE"][sk]["E"]),
                ("F", state["arms_FR"][sk]["F"]),
                ("R", state["arms_FR"][sk]["R"]),
            ):
                confirm_items.append({
                    "tag": f"s{s}_{arm}",
                    "program": rec["best_prog"],
                    "block_n": rec["best_dev"]["block_n"],
                    "num_warps": rec["best_dev"]["num_warps"],
                })
            # Also confirm EVERY intermediate R lineage step for independent recursive-depth verification!
            for idx_l, step in enumerate(state["arms_FR"][sk]["R"]["lineage"]):
                confirm_items.append({
                    "tag": f"s{s}_R_lin{idx_l}",
                    "program": step["program"],
                    "block_n": step["block_n"],
                    "num_warps": step["num_warps"],
                })
        # Run in chunks of 12 with per-chunk checkpointing to stay well under 420s timeout
        confirm_map: Dict[str, Any] = state.setdefault("sealed_confirm_partial", {})
        pending_items = [it for it in confirm_items if it["tag"] not in confirm_map]
        for i in range(0, len(pending_items), 12):
            chunk = pending_items[i : i + 12]
            res = run_remote_worker(args.colab_session, "confirm", {"items": chunk}, n_pairs=40, timeout_s=420)
            for row in res["results"]:
                confirm_map[row["tag"]] = row
            save_state()
        state["sealed_confirm"] = confirm_map
        save_state()
    else:
        confirm_map = state["sealed_confirm"]

    # =========================================================================
    # 5. AGGREGATE PREREGISTERED ACCEPTANCE METRICS & HOLM-ADJUSTED TESTS
    # =========================================================================
    per_seed = []
    vals_by_arm: Dict[str, List[float]] = {a: [] for a in ("U", "E", "F", "R", "T")}
    valid_by_arm: Dict[str, Tuple[int, int]] = {}
    t_gm = float(confirm_map["arm_T"]["geomean_speedup"])
    r_two_step_seeds = 0

    for arm in ("U", "E", "F", "R"):
        vt, tt = 0, 0
        for s in range(args.n_seeds):
            src = state["arms_UE"][str(s)][arm] if arm in ("U", "E") else state["arms_FR"][str(s)][arm]
            vt += src["valid"]
            tt += src["total"]
        valid_by_arm[arm] = (vt, tt)

    for s in range(args.n_seeds):
        sk = str(s)
        row = {"seed": s, "T": t_gm}
        vals_by_arm["T"].append(t_gm)
        for arm in ("U", "E", "F", "R"):
            gm = float(confirm_map[f"s{s}_{arm}"]["geomean_speedup"]) if confirm_map[f"s{s}_{arm}"].get("ok") else 0.0
            row[arm] = gm
            vals_by_arm[arm].append(gm)
        # Audit independent recursive depth on R lineage!
        lin = state["arms_FR"][sk]["R"]["lineage"]
        lin_gms = [float(confirm_map[f"s{s}_R_lin{i}"]["geomean_speedup"]) for i in range(len(lin))]
        lin_keys = [DSL.canonical_key(step["program"]) for step in lin]
        # Count successive distinct structural improvements of >= +1% each (ratio >= 1.01)
        succ_steps = 0
        prev_gm = lin_gms[0] if lin_gms else 1.0
        seen_lin = {lin_keys[0]} if lin_keys else set()
        for i in range(1, len(lin_gms)):
            if lin_keys[i] not in seen_lin and lin_gms[i] >= prev_gm * 1.01:
                succ_steps += 1
                prev_gm = lin_gms[i]
                seen_lin.add(lin_keys[i])
        row["R_confirmed_lineage_gms"] = [round(x, 4) for x in lin_gms]
        row["R_successive_1pct_steps"] = succ_steps
        if succ_steps >= 2:
            r_two_step_seeds += 1
        per_seed.append(row)

    raw_p = {
        "R_gt_U": paired_onesided_permutation_p(vals_by_arm["R"], vals_by_arm["U"]),
        "R_gt_E": paired_onesided_permutation_p(vals_by_arm["R"], vals_by_arm["E"]),
        "R_gt_F": paired_onesided_permutation_p(vals_by_arm["R"], vals_by_arm["F"]),
        "E_gt_U": paired_onesided_permutation_p(vals_by_arm["E"], vals_by_arm["U"]),
        "R_gt_T": paired_onesided_permutation_p(vals_by_arm["R"], vals_by_arm["T"]),
    }
    holm_p = holm_adjust(raw_p)

    def summarize_arm(arm: str) -> Dict[str, Any]:
        vs = vals_by_arm[arm]
        out = {
            "mean_sealed_geomean": round(statistics.mean(vs), 4),
            "median_sealed_geomean": round(statistics.median(vs), 4),
            "min_sealed_geomean": round(min(vs), 4),
            "max_sealed_geomean": round(max(vs), 4),
        }
        if arm in valid_by_arm:
            v, t = valid_by_arm[arm]
            out["valid_yield"] = f"{v}/{t} ({100.0 * v / max(1, t):.1f}%)"
        if arm in ("F", "R"):
            out["total_llm_prompt_tok"] = sum(state["arms_FR"][str(s)][arm]["llm_cost"]["prompt_tokens"] for s in range(args.n_seeds))
            out["total_llm_comp_tok"] = sum(state["arms_FR"][str(s)][arm]["llm_cost"]["completion_tokens"] for s in range(args.n_seeds))
            out["total_llm_wall_s"] = round(sum(state["arms_FR"][str(s)][arm]["llm_cost"]["wall_s"] for s in range(args.n_seeds)), 1)
            out["total_duplicates"] = sum(state["arms_FR"][str(s)][arm]["duplicates"] for s in range(args.n_seeds))
        return out

    summary = {
        "completed_at": now_iso(),
        "gpu_name": state["pilot_gate"]["gpu_name"],
        "act_dtype": state["pilot_gate"]["act_dtype"],
        "n_seeds": args.n_seeds,
        "rounds": args.rounds,
        "proposals_per_round": args.proposals_per_round,
        "pilot_gate": {k: v for k, v in state["pilot_gate"].items() if k != "failures"},
        "arms": {a: summarize_arm(a) for a in ("U", "E", "F", "R", "T")},
        "arm_T_best_cfg": {
            "block_n": t_res["best"]["block_n"],
            "num_warps": t_res["best"]["num_warps"],
            "num_stages": t_res["best"]["num_stages"],
            "sealed_geomean": t_gm,
            "sealed_ci95": [confirm_map["arm_T"]["ci95_low"], confirm_map["arm_T"]["ci95_high"]],
        },
        "paired_onesided_perm_p_raw": raw_p,
        "paired_onesided_perm_p_holm": holm_p,
        "recursive_depth_R_seeds_with_2_succ_1pct_steps": f"{r_two_step_seeds}/{args.n_seeds}",
        "per_seed": per_seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== STRUCTURAL TRITON EVOLUTION (8 SEEDS x 5 ARMS) FINAL SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_seed"}, indent=2), flush=True)
    print("STATUS: COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
