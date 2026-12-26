#!/usr/bin/env python3
"""Campaign #4 — Track 1: Zero-Frontier TTSP + TCS Adversarial Self-Play vs Compute-Matched B=12 Blind.

Apples-to-apples on Campaign #3's exact N=60 disjoint LCB-v6 Hard splits (dev_20 + sealed_40):
  - Reuses the exact cached Wave-1 60x8=480 sibling pool from Bet 1 (100% paired).
  - Phase 1A (Split-Role TCS Verifier Hardening on public-passing tasks):
      * Role 1 (Candidate-BLIND): 2 independent naive/brute-force small-N oracles (accepted ONLY
        if passing 100% of official public tests; double-oracle consensus preferred) + blind
        small-N & max-N stress input generator.
      * Role 2 (Candidate-CONDITIONED): adversarial hacker script targeting surviving siblings'
        edge cases, crashes, or O(N^2) TLEs.
      * Anti-false-negative guard: oracle counterexamples require a public-verified blind oracle
        to succeed cleanly; stress failures require TLE (>2.5s) or differential crash where
        another valid solver succeeds on the exact same input.
  - Phase 1B (Simultaneous 8-lane batch on llama-server -np 8 for all non-clean tasks):
      * 4 fresh independent blind siblings (compute-matched B=12 blind control).
      * 4 TTSP counterexample-guided revision siblings seeing ONLY the best Wave-1 attempt +
        verifiable public/oracle/TLE witness (ZERO hidden test access).
  - Offline grading computes exact paired McNemar stats:
      B=8 vs B=12 blind vs B=8+TCS (Phase 1A) vs B=8+TTSP(4), plus public-verifier precision
      (FP catch rate & TP false-negative rate).
"""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
for p in ("/content/local_frontier_lab", "/home/antigravity/local-frontier-lab"):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)
import task_loader as TL

SOLVER_SYSTEM_PROMPT = (
    "You are an expert competitive programmer. Solve the problem in Python 3. "
    "Return one complete, self-contained ```python ... ``` code block implementing the exact required interface "
    "(stdin/stdout or the required `class Solution` method). Do not include explanations outside the final code block."
)

BRUTE_FORCE_SYSTEM_PROMPT = (
    "You are a formal verification engineer. Write the SIMPLEST, most obviously correct brute-force / naive "
    "Python 3 reference solution for small inputs (exponential or O(N^3) is completely fine as long as it is "
    "100% faithful to the exact problem definition and handles all edge cases). "
    "Implement the exact required interface (stdin/stdout or `class Solution` method). "
    "Return ONLY one ```python ... ``` code block."
)

INPUT_GEN_SYSTEM_PROMPT = (
    "You are a competitive programming test-case author. Write a self-contained Python 3 script that prints ONE "
    "JSON object to stdout with keys `small_inputs` (list of 10-12 distinct valid small/edge-case test input "
    "strings with small N <= 10 so brute-force runs fast) and `stress_inputs` (list of 2-3 valid large/worst-case "
    "test input strings near the problem's upper constraints to detect O(N^2) TLE). "
    "Every string MUST strictly follow the exact input format of the sample cases (for functional tasks, one JSON "
    "argument per line). Use deterministic `random.seed(42)`. Print ONLY valid JSON to stdout. "
    "Return ONLY one ```python ... ``` code block."
)

HACK_GEN_SYSTEM_PROMPT = (
    "You are an adversarial Codeforces hacker. Given a problem and one or two candidate Python solutions that "
    "passed the sample cases, find subtle edge cases, off-by-one bugs, tie/duplicate traps, overflow/modulo bugs, "
    "or worst-case O(N^2) inputs that BREAK the candidate(s). Write a self-contained Python 3 script that prints "
    "ONE JSON object to stdout with key `hack_inputs` (list of 6-8 valid test input strings: half small N<=12 "
    "targeted edge cases for oracle verification, half medium/large stress cases). Every input MUST strictly obey "
    "the problem constraints and exact input format. Print ONLY valid JSON to stdout. "
    "Return ONLY one ```python ... ``` code block."
)

TTSP_REVISION_SYSTEM_PROMPT = (
    "You are an expert competitive programmer debugging a failed Python 3 solution. "
    "You are given the problem, a prior attempt, and a concrete failing test case, counterexample, or TLE trace. "
    "Identify the exact algorithmic or edge-case root cause, redesign the algorithm if needed, and return ONE "
    "complete, self-contained corrected ```python ... ``` code block implementing the exact required interface."
)


def extract_python_code(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def normalize_code_hash(code: str) -> str:
    norm = re.sub(r"#[^\n]*", "", code)
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def norm_stdout(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in s.strip().splitlines())


def call_llama_chat(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    seed: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout_s: int = 360,
    enable_thinking: bool = True,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "cache_prompt": True,
    }
    if not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        data = json.loads(r.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = data.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "wall_s": round(wall_s, 3),
    }


def grade_code_on_task(task: TL.Task, code: str, *, run_hidden: bool = True) -> Tuple[bool, str, Optional[bool], str]:
    if not code.strip():
        return False, "Empty code output", (False if run_hidden else None), "Empty code output"
    try:
        compile(code, "solution.py", "exec")
    except SyntaxError as e:
        msg = f"SyntaxError: {e}"
        return False, msg, (False if run_hidden else None), msg
    with tempfile.TemporaryDirectory(prefix=f"c4t1_{task.task_id}_") as td:
        ws = Path(td) / "ws"
        task.materialize(ws)
        (ws / "solution.py").write_text(code, encoding="utf-8")
        pub_ok, pub_out = task.check_public(ws)
        if not run_hidden:
            return pub_ok, pub_out[:1200], None, ""
        _, hid_ok, hid_out = task.check_hidden(ws)
        return pub_ok, pub_out[:1200], hid_ok, hid_out[:400]


def _task_mode_and_fn(task: TL.Task) -> Tuple[str, str]:
    pub = task.raw.get("public_cases") or []
    mode = pub[0].get("testtype", "stdin") if pub else "stdin"
    fn_name = task.raw.get("fn_name") or ""
    if mode == "functional" and not fn_name:
        m = re.search(r"FN_NAME\s*=\s*['\"]([^'\"]+)['\"]", task.raw.get("public_test_py", ""))
        if m:
            fn_name = m.group(1)
    return mode, fn_name


def run_code_on_input(task: TL.Task, code: str, inp: str, timeout_s: float = 2.0) -> Tuple[str, str]:
    """Execute candidate/oracle code on a single synthetic input string.

    Returns (status, output_or_error) where status in {'ok', 'timeout', 'error'}.
    """
    mode, fn_name = _task_mode_and_fn(task)
    with tempfile.TemporaryDirectory(prefix="c4_run_") as td:
        tdp = Path(td)
        (tdp / "solution.py").write_text(code, encoding="utf-8")
        if mode == "stdin":
            try:
                p = subprocess.run(
                    [sys.executable, "solution.py"],
                    cwd=tdp,
                    input=inp,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return "timeout", f"Timed out after {timeout_s:.1f}s"
            if p.returncode != 0:
                return "error", (p.stderr or f"exit={p.returncode}")[-400:]
            return "ok", norm_stdout(p.stdout)
        else:
            runner = (
                "import importlib.util, json, sys\n"
                "spec = importlib.util.spec_from_file_location('solution', 'solution.py')\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                f"fn = getattr(mod, {fn_name!r}, None)\n"
                f"if fn is None and hasattr(mod, 'Solution'): fn = getattr(mod.Solution(), {fn_name!r}, None)\n"
                "args = [json.loads(ln) for ln in sys.stdin.read().strip().splitlines()]\n"
                "res = fn(*args)\n"
                "print(json.dumps(res, sort_keys=True))\n"
            )
            try:
                p = subprocess.run(
                    [sys.executable, "-c", runner],
                    cwd=tdp,
                    input=inp,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return "timeout", f"Timed out after {timeout_s:.1f}s"
            if p.returncode != 0:
                return "error", (p.stderr or f"exit={p.returncode}")[-400:]
            return "ok", p.stdout.strip()


def run_generator_script(script_code: str, expected_keys: Tuple[str, ...], mode: str, n_pub_lines: int) -> Dict[str, List[str]]:
    """Run a synthetic input generator script safely and return format-validated input strings."""
    out: Dict[str, List[str]] = {k: [] for k in expected_keys}
    if not script_code.strip():
        return out
    try:
        compile(script_code, "gen.py", "exec")
    except SyntaxError:
        return out
    with tempfile.TemporaryDirectory(prefix="c4_gen_") as td:
        p_file = Path(td) / "gen.py"
        p_file.write_text(script_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "gen.py"],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=4.0,
            )
        except subprocess.TimeoutExpired:
            return out
        if proc.returncode != 0 or not proc.stdout.strip():
            return out
        raw = proc.stdout.strip()
        s_idx, e_idx = raw.find("{"), raw.rfind("}")
        if s_idx == -1 or e_idx <= s_idx:
            return out
        try:
            data = json.loads(raw[s_idx : e_idx + 1])
        except ValueError:
            return out
        if not isinstance(data, dict):
            return out
        for k in expected_keys:
            vals = data.get(k) or []
            if not isinstance(vals, list):
                continue
            seen = set()
            for v in vals:
                if not isinstance(v, str):
                    continue
                cleaned = v.replace("\r\n", "\n")
                if not cleaned.strip() or len(cleaned) > 250_000:
                    continue
                if mode == "functional":
                    lines = cleaned.strip().splitlines()
                    if n_pub_lines > 0 and len(lines) != n_pub_lines:
                        continue
                    try:
                        for ln in lines:
                            json.loads(ln)
                    except ValueError:
                        continue
                else:
                    if not cleaned.endswith("\n"):
                        cleaned += "\n"
                if cleaned not in seen:
                    seen.add(cleaned)
                    out[k].append(cleaned)
    return out


def format_public_samples_preview(task: TL.Task) -> str:
    pub = task.raw.get("public_cases") or []
    parts = []
    for i, c in enumerate(pub[:3]):
        parts.append(f"Sample {i+1} input:\n{c['input'][:400]}\nSample {i+1} output:\n{c['output'][:200]}")
    return "\n\n".join(parts)


def exact_mcnemar(a_wins: List[bool], b_wins: List[bool]) -> Tuple[int, int, float]:
    """Return (b_only, a_only, two_sided_exact_p) comparing B vs A."""
    b_only = sum(1 for a, b in zip(a_wins, b_wins) if (not a) and b)
    a_only = sum(1 for a, b in zip(a_wins, b_wins) if a and (not b))
    n = b_only + a_only
    if n == 0:
        return 0, 0, 1.0
    k = min(b_only, a_only)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n))
    return b_only, a_only, round(p, 6)


def load_manifest_tasks(manifest_path: Path, split: str) -> List[Tuple[str, TL.Task]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_lcb = TL.load_lcb_v6_tasks(difficulties=("hard", "medium"), limit=300, seed="all-lookup")
    by_qid: Dict[str, TL.Task] = {}
    for t in all_lcb:
        qid = str(t.raw.get("question_id") or t.task_id.replace("lcb_hard_", "").replace("lcb_medium_", ""))
        by_qid[qid] = t
    out = []
    for row in manifest[split]:
        qid = str(row["question_id"])
        out.append((split, by_qid[qid]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Campaign #4 Track 1: TTSP + TCS Zero-Frontier Self-Play")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--wave1-state", required=True, help="Cached Campaign #3 Bet 1 bet1_state.json for this split")
    ap.add_argument("--split", required=True, choices=["fresh_hard_dev_20", "fresh_hard_sealed_40"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--oracle-max-tokens", type=int, default=3072)
    ap.add_argument("--require-double-oracle", action="store_true", help="Only accept small-N oracle cases where 2 blind brute-force solvers agree")
    ap.add_argument("--save-thinking", action="store_true", help="Store full reasoning traces (use on dev_20 only for Track 2 harvesting)")
    ap.add_argument("--limit", type=int, default=60)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wave1_state = json.loads(Path(args.wave1_state).read_text(encoding="utf-8"))["tasks"]
    tasks = load_manifest_tasks(Path(args.manifest), args.split)[: args.limit]
    print(f"[Track1] Loaded {len(tasks)} tasks for split={args.split} (require_double_oracle={args.require_double_oracle})", flush=True)

    state_path = out_dir / "track1_state.json"
    state: Dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"split": args.split, "tasks": {}}

    for idx, (_, task) in enumerate(tasks, 1):
        if task.task_id in state["tasks"]:
            continue
        t0 = time.monotonic()
        w1 = wave1_state[task.task_id]
        w1_lanes: List[Dict[str, Any]] = w1["lanes"]
        pub_lanes = [l for l in w1_lanes if l["public_ok"]]
        mode, fn_name = _task_mode_and_fn(task)
        pub_cases = task.raw.get("public_cases") or []
        n_pub_lines = len(pub_cases[0]["input"].strip().splitlines()) if (mode == "functional" and pub_cases) else 0
        prompt_text = task.raw["problem_md"] + "\n\nStarter file (`solution.py`):\n```python\n" + task.raw["starter_file"] + "\n```"
        samples_preview = format_public_samples_preview(task)
        seed_base = 400000 + idx * 1000

        # =========================================================================
        # PHASE 1A: Split-Role TCS Verifier Hardening (only when >=1 Wave-1 pub pass)
        # =========================================================================
        phase1a_meta: Dict[str, Any] = {
            "ran": False,
            "valid_bfs": 0,
            "oracle_cases_total": 0,
            "double_oracle_cases": 0,
            "stress_cases_total": 0,
            "clean_lanes": [],
            "rejected_lanes": [],
            "verified_clean": False,
            "selected_lane": None,
            "witness_kind": None,
            "witness_text": "",
        }
        oracle_cases: List[Tuple[str, str, str]] = []  # (inp, expected_out, tier)
        stress_inputs_all: List[str] = []
        all_diff_inputs: List[str] = []

        if pub_lanes:
            phase1a_meta["ran"] = True
            # Distinct public-passing candidates for candidate-conditioned hacker
            uniq_pub: List[Dict[str, Any]] = []
            seen_h = set()
            for l in pub_lanes:
                if l["code_hash"] not in seen_h:
                    seen_h.add(l["code_hash"])
                    uniq_pub.append(l)

            cand_block = f"### Candidate 1\n```python\n{uniq_pub[0]['code'][:4500]}\n```"
            if len(uniq_pub) >= 2:
                cand_block += f"\n\n### Candidate 2\n```python\n{uniq_pub[1]['code'][:4500]}\n```"

            blind_gen_prompt = (
                f"{prompt_text}\n\nExact sample format reference:\n{samples_preview}\n\n"
                f"Mode: {mode}" + (f" (function `{fn_name}`, exactly {n_pub_lines} JSON line(s) per input)" if mode == "functional" else " (raw stdin)")
            )
            hack_prompt = (
                f"{prompt_text}\n\nExact sample format reference:\n{samples_preview}\n\n"
                f"{cand_block}\n\n"
                f"Mode: {mode}" + (f" (function `{fn_name}`, exactly {n_pub_lines} JSON line(s) per input)" if mode == "functional" else " (raw stdin)")
            )

            # Fire 4 concurrent Phase-1A calls: 2 candidate-blind brute-force oracles (4096 tok) + fast blind generator (no-think) + deep candidate-conditioned hacker (4096 tok)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                f_bf0 = ex.submit(call_llama_chat, args.base_url, args.model, BRUTE_FORCE_SYSTEM_PROMPT, prompt_text, seed_base + 11, 0.25, 0.95, args.max_tokens)
                f_bf1 = ex.submit(call_llama_chat, args.base_url, args.model, BRUTE_FORCE_SYSTEM_PROMPT, prompt_text, seed_base + 23, 0.45, 0.95, args.max_tokens)
                f_gen = ex.submit(call_llama_chat, args.base_url, args.model, INPUT_GEN_SYSTEM_PROMPT, blind_gen_prompt, seed_base + 37, 0.3, 0.95, 2048, 360, False)
                f_hck = ex.submit(call_llama_chat, args.base_url, args.model, HACK_GEN_SYSTEM_PROMPT, hack_prompt, seed_base + 53, 0.4, 0.95, args.max_tokens, 360, True)
                r_bf0, r_bf1, r_gen, r_hck = f_bf0.result(), f_bf1.result(), f_gen.result(), f_hck.result()

            # Validate candidate-blind brute-force oracles on official public cases ONLY
            valid_bfs: List[str] = []
            for r_bf in (r_bf0, r_bf1):
                bf_code = extract_python_code(r_bf["content"])
                pub_ok, _, _, _ = grade_code_on_task(task, bf_code, run_hidden=False)
                if pub_ok:
                    valid_bfs.append(bf_code)
            phase1a_meta["valid_bfs"] = len(valid_bfs)

            # Execute generator scripts safely
            gen_parsed = run_generator_script(extract_python_code(r_gen["content"]), ("small_inputs", "stress_inputs"), mode, n_pub_lines)
            hck_parsed = run_generator_script(extract_python_code(r_hck["content"]), ("hack_inputs",), mode, n_pub_lines)
            # Fallback: if blind generator script produced nothing, try no-think hack script too
            if not gen_parsed["small_inputs"] and not hck_parsed["hack_inputs"]:
                r_gen2 = call_llama_chat(args.base_url, args.model, INPUT_GEN_SYSTEM_PROMPT, blind_gen_prompt, seed_base + 71, 0.5, 0.95, 2048, 180, False)
                gen_parsed = run_generator_script(extract_python_code(r_gen2["content"]), ("small_inputs", "stress_inputs"), mode, n_pub_lines)

            small_pool = gen_parsed["small_inputs"][:10] + [x for x in hck_parsed["hack_inputs"] if len(x) <= 2000][:6]
            # Deduplicate small_pool
            small_dedup: List[str] = []
            for x in small_pool:
                if x not in small_dedup:
                    small_dedup.append(x)

            stress_pool = gen_parsed["stress_inputs"][:3] + [x for x in hck_parsed["hack_inputs"] if len(x) > 100][:4]
            for x in stress_pool:
                if x not in stress_inputs_all:
                    stress_inputs_all.append(x)

            phase1a_meta["gen_small_count"] = len(small_dedup)
            phase1a_meta["gen_hack_count"] = len(hck_parsed["hack_inputs"])

            # Build soundness-verified oracle cases from candidate-blind brute-force solvers
            if valid_bfs:
                for inp in small_dedup[:12]:
                    if len(valid_bfs) >= 2:
                        st0, out0 = run_code_on_input(task, valid_bfs[0], inp, timeout_s=1.5)
                        st1, out1 = run_code_on_input(task, valid_bfs[1], inp, timeout_s=1.5)
                        if st0 == "ok" and st1 == "ok" and out0 == out1:
                            oracle_cases.append((inp, out0, "double_oracle"))
                    elif not args.require_double_oracle:
                        st0, out0 = run_code_on_input(task, valid_bfs[0], inp, timeout_s=1.5)
                        if st0 == "ok":
                            oracle_cases.append((inp, out0, "single_oracle"))

            # Sort verified oracle cases shortest-first so TTSP always receives minimal counterexamples!
            oracle_cases.sort(key=lambda x: len(x[0]))
            phase1a_meta["oracle_cases_total"] = len(oracle_cases)
            phase1a_meta["double_oracle_cases"] = sum(1 for _, _, tier in oracle_cases if tier == "double_oracle")
            phase1a_meta["stress_cases_total"] = len(stress_inputs_all)
            all_diff_inputs = [inp for inp, _, _ in oracle_cases] + small_dedup[:6]

            # Evaluate every public-passing Wave-1 candidate on oracle_cases & stress_inputs_all
            # First run stress_inputs across all pub_lanes so we can apply the anti-phantom-crash differential guard
            stress_matrix: Dict[int, List[Tuple[str, str]]] = {}
            for l in pub_lanes:
                stress_matrix[l["lane"]] = [run_code_on_input(task, l["code"], sinp, timeout_s=2.5) for sinp in stress_inputs_all]

            # A stress input is crash-verified ONLY if >=1 candidate (or a valid bf) succeeded on it
            stress_input_valid_for_crash = []
            for s_i, sinp in enumerate(stress_inputs_all):
                any_ok = any(stress_matrix[l["lane"]][s_i][0] == "ok" for l in pub_lanes)
                stress_input_valid_for_crash.append(any_ok)

            lane_eval: Dict[int, Dict[str, Any]] = {}
            for l in pub_lanes:
                ln_id = l["lane"]
                fail_kind, fail_detail = None, ""
                # 1. Check soundness-verified blind oracle cases
                for o_inp, o_exp, o_tier in oracle_cases:
                    st, got = run_code_on_input(task, l["code"], o_inp, timeout_s=2.0)
                    if st == "timeout":
                        fail_kind, fail_detail = "oracle_tle", f"Timeout on small input:\n{o_inp[:300]}"
                        break
                    if st != "ok":
                        fail_kind, fail_detail = "oracle_crash", f"Runtime crash on valid small input:\n{o_inp[:300]}\nError: {got}"
                        break
                    if got != o_exp:
                        fail_kind = f"{o_tier}_mismatch"
                        fail_detail = (
                            f"Counterexample input:\n{o_inp[:400]}\n"
                            f"Verified brute-force reference output: {o_exp[:200]!r}\n"
                            f"Your candidate output: {got[:200]!r}"
                        )
                        break
                # 2. Check stress TLE or differential-verified crash
                if fail_kind is None:
                    for s_i, sinp in enumerate(stress_inputs_all):
                        st, got = stress_matrix[ln_id][s_i]
                        if st == "timeout":
                            fail_kind = "stress_tle"
                            fail_detail = f"Time Limit Exceeded (>2.5s) on large/stress input (len={len(sinp)} chars, prefix={sinp[:200]!r}). Algorithm is asymptotically too slow."
                            break
                        if st == "error" and stress_input_valid_for_crash[s_i]:
                            fail_kind = "stress_diff_crash"
                            fail_detail = f"Runtime crash on valid stress input (other candidates succeeded on this input):\n{sinp[:300]}\nError: {got}"
                            break
                lane_eval[ln_id] = {"clean": fail_kind is None, "fail_kind": fail_kind, "fail_detail": fail_detail}

            clean_lanes = [l for l in pub_lanes if lane_eval[l["lane"]]["clean"]]
            rejected_lanes = [l for l in pub_lanes if not lane_eval[l["lane"]]["clean"]]
            phase1a_meta["clean_lanes"] = [l["lane"] for l in clean_lanes]
            phase1a_meta["rejected_lanes"] = [
                {"lane": l["lane"], "kind": lane_eval[l["lane"]]["fail_kind"]} for l in rejected_lanes
            ]

            if clean_lanes:
                # Differential consensus tie-breaker among clean candidates on small_dedup
                if len(clean_lanes) >= 2 and all_diff_inputs:
                    outs_by_lane: Dict[int, List[Optional[str]]] = {}
                    for l in clean_lanes:
                        outs = []
                        for dinp in all_diff_inputs[:8]:
                            st, g = run_code_on_input(task, l["code"], dinp, timeout_s=1.5)
                            outs.append(g if st == "ok" else None)
                        outs_by_lane[l["lane"]] = outs
                    scores: Dict[int, int] = {l["lane"]: 0 for l in clean_lanes}
                    for d_i in range(len(all_diff_inputs[:8])):
                        cnt = Counter(outs_by_lane[l["lane"]][d_i] for l in clean_lanes if outs_by_lane[l["lane"]][d_i] is not None)
                        for l in clean_lanes:
                            v = outs_by_lane[l["lane"]][d_i]
                            if v is not None:
                                scores[l["lane"]] += cnt[v]
                    chosen_1a = max(clean_lanes, key=lambda l: (scores[l["lane"]], -l["lane"]))
                else:
                    chosen_1a = clean_lanes[0]
                phase1a_meta["verified_clean"] = True
                phase1a_meta["selected_lane"] = chosen_1a["lane"]
            else:
                # Every public-passing lane was caught by oracle or stress! Pick strongest witness for Phase 1B.
                rep = rejected_lanes[0]
                phase1a_meta["witness_kind"] = lane_eval[rep["lane"]]["fail_kind"]
                phase1a_meta["witness_text"] = lane_eval[rep["lane"]]["fail_detail"]

        # =========================================================================
        # PHASE 1B: Paired Compute-Matched B=12 Blind vs B=8+TTSP(4) Guided Revision
        # Runs whenever Phase 1A did NOT produce a verified-clean solution!
        # =========================================================================
        blind_lanes_out: List[Dict[str, Any]] = []
        ttsp_lanes_out: List[Dict[str, Any]] = []

        if not phase1a_meta["verified_clean"]:
            # Build TTSP revision prompt using ONLY verifiable local feedback (ZERO hidden test access!)
            if pub_lanes:
                prior_lane = pub_lanes[0]
                witness_header = f"Your prior solution passed the sample cases, but FAILED verification ({phase1a_meta['witness_kind']}):\n{phase1a_meta['witness_text']}"
            else:
                prior_lane = w1_lanes[0]
                # Prefer a syntactically valid failing lane if lane 0 was empty/syntax error
                for l in w1_lanes:
                    if l["code"].strip() and not l["public_out"].startswith("SyntaxError"):
                        prior_lane = l
                        break
                witness_header = f"Your prior solution FAILED the public sample tests:\n{prior_lane['public_out'][:1000]}"

            ttsp_user_prompt = (
                f"{prompt_text}\n\n"
                f"### Prior Failed Attempt\n```python\n{prior_lane['code'][:5000]}\n```\n\n"
                f"### Concrete Failure Witness\n{witness_header}\n\n"
                f"Carefully diagnose why the prior attempt failed on this witness, fix the underlying algorithm or edge case, "
                f"and output the complete corrected Python 3 solution in one ```python ... ``` code block."
            )

            # Fire ALL 8 lanes (4 blind control + 4 TTSP revision) in ONE concurrent batch against llama-server -np 8!
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                blind_futs = [
                    ex.submit(
                        call_llama_chat, args.base_url, args.model,
                        SOLVER_SYSTEM_PROMPT, prompt_text,
                        seed_base + (8 + i) * 997, 0.6, 0.95, args.max_tokens
                    )
                    for i in range(4)
                ]
                ttsp_futs = [
                    ex.submit(
                        call_llama_chat, args.base_url, args.model,
                        TTSP_REVISION_SYSTEM_PROMPT, ttsp_user_prompt,
                        seed_base + 50000 + i * 997, 0.6, 0.95, args.max_tokens
                    )
                    for i in range(4)
                ]
                raw_blind = [f.result() for f in blind_futs]
                raw_ttsp = [f.result() for f in ttsp_futs]

            def _grade_and_check_oracle(raw_item: Dict[str, Any], lane_idx: int, check_local_oracle: bool) -> Dict[str, Any]:
                code = extract_python_code(raw_item["content"])
                pub_ok, pub_out, hid_ok, hid_out = grade_code_on_task(task, code, run_hidden=True)
                local_clean = False
                if pub_ok:
                    local_clean = True
                    if check_local_oracle:
                        for o_inp, o_exp, _ in oracle_cases:
                            st, got = run_code_on_input(task, code, o_inp, timeout_s=2.0)
                            if st != "ok" or got != o_exp:
                                local_clean = False
                                break
                        if local_clean:
                            for sinp in stress_inputs_all:
                                st, _ = run_code_on_input(task, code, sinp, timeout_s=2.5)
                                if st == "timeout":
                                    local_clean = False
                                    break
                row = {
                    "lane": lane_idx,
                    "finish_reason": raw_item["finish_reason"],
                    "completion_tokens": raw_item["completion_tokens"],
                    "wall_s": raw_item["wall_s"],
                    "code": code,
                    "code_hash": normalize_code_hash(code),
                    "public_ok": pub_ok,
                    "local_clean": local_clean,
                    "public_out": pub_out[:500],
                    "hidden_ok": bool(hid_ok),
                    "hidden_out": hid_out[:300],
                    "reasoning_len": len(raw_item["reasoning"]),
                }
                if args.save_thinking and bool(hid_ok):
                    row["reasoning"] = raw_item["reasoning"]
                return row

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as gex:
                bf = [gex.submit(_grade_and_check_oracle, rb, 8 + i, False) for i, rb in enumerate(raw_blind)]
                tf = [gex.submit(_grade_and_check_oracle, rt, i, True) for i, rt in enumerate(raw_ttsp)]
                blind_lanes_out = [f.result() for f in bf]
                ttsp_lanes_out = [f.result() for f in tf]

        # =========================================================================
        # Compute strictly zero-leakage selected outcomes for all 4 arms
        # =========================================================================
        # 1. B=8 baseline (exact Campaign #3)
        b8_sel = pub_lanes[0] if pub_lanes else w1_lanes[0]
        b8_hid = bool(b8_sel["hidden_ok"])

        # 2. B=12 blind control (wave1[0..7] + blind[0..3], first public pass)
        all_blind = w1_lanes + blind_lanes_out
        b12_pub = [l for l in all_blind if l["public_ok"]]
        b12_sel = b12_pub[0] if b12_pub else all_blind[0]
        b12_hid = bool(b12_sel["hidden_ok"])
        o12_hid = any(l["hidden_ok"] for l in all_blind)

        # 3. Phase 1A pure verifier hardening (on Wave 1 only)
        if phase1a_meta["verified_clean"]:
            p1a_sel = next(l for l in w1_lanes if l["lane"] == phase1a_meta["selected_lane"])
            p1a_accepted = True
            p1a_hid = bool(p1a_sel["hidden_ok"])
        else:
            p1a_accepted = False
            p1a_hid = b8_hid  # fallback if forced to submit

        # 4. B=8 + TTSP(4) treatment (zero hidden leakage)
        if phase1a_meta["verified_clean"]:
            ttsp_sel = next(l for l in w1_lanes if l["lane"] == phase1a_meta["selected_lane"])
            ttsp_accepted = True
            ttsp_source = "wave1_clean"
        else:
            clean_ttsp = [l for l in ttsp_lanes_out if l["local_clean"]]
            pub_ttsp = [l for l in ttsp_lanes_out if l["public_ok"]]
            if clean_ttsp:
                ttsp_sel = clean_ttsp[0]
                ttsp_accepted = True
                ttsp_source = "ttsp_clean"
            elif pub_ttsp and not pub_lanes:
                # Previously 0/8 public pass -> TTSP now passes all public tests!
                ttsp_sel = pub_ttsp[0]
                ttsp_accepted = True
                ttsp_source = "ttsp_pub_rescue"
            elif pub_lanes:
                ttsp_sel = pub_lanes[0]
                ttsp_accepted = False
                ttsp_source = "wave1_unverified_fallback"
            else:
                ttsp_sel = w1_lanes[0]
                ttsp_accepted = False
                ttsp_source = "unresolved"
        ttsp_hid = bool(ttsp_sel["hidden_ok"])
        ttsp_oracle = any(l["hidden_ok"] for l in (w1_lanes + ttsp_lanes_out))

        wall_s = round(time.monotonic() - t0, 1)
        state["tasks"][task.task_id] = {
            "task_id": task.task_id,
            "mode": mode,
            "b8_pub_count": len(pub_lanes),
            "b8_hid": b8_hid,
            "b12_blind_hid": b12_hid,
            "b12_oracle_hid": o12_hid,
            "p1a_accepted": p1a_accepted,
            "p1a_hid": p1a_hid,
            "ttsp_accepted": ttsp_accepted,
            "ttsp_source": ttsp_source,
            "ttsp_hid": ttsp_hid,
            "ttsp_oracle_hid": ttsp_oracle,
            "phase1a": phase1a_meta,
            "blind_lanes": blind_lanes_out,
            "ttsp_lanes": ttsp_lanes_out,
            "wall_s": wall_s,
        }
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(
            f"[{idx:2d}/{len(tasks)}] {task.task_id:22s} B8={int(b8_hid)} B12={int(b12_hid)} "
            f"TTSP={int(ttsp_hid)} (src={ttsp_source}, bfs={phase1a_meta['valid_bfs']}, "
            f"oc={phase1a_meta['oracle_cases_total']}, clean1a={int(p1a_accepted)}) wall={wall_s}s",
            flush=True,
        )

    # Aggregate summary
    rows = list(state["tasks"].values())
    n = len(rows)
    b8_arr = [r["b8_hid"] for r in rows]
    b12_arr = [r["b12_blind_hid"] for r in rows]
    ttsp_arr = [r["ttsp_hid"] for r in rows]
    o12_arr = [r["b12_oracle_hid"] for r in rows]
    ot_arr = [r["ttsp_oracle_hid"] for r in rows]

    # Precision metrics on Phase 1A (Wave 1 public-passers)
    w1_pub_rows = [r for r in rows if r["b8_pub_count"] > 0]
    w1_tp = [r for r in w1_pub_rows if r["b8_hid"]]
    w1_fp = [r for r in w1_pub_rows if not r["b8_hid"]]
    p1a_acc_rows = [r for r in w1_pub_rows if r["p1a_accepted"]]
    p1a_acc_tp = sum(1 for r in p1a_acc_rows if r["p1a_hid"])
    fp_caught = sum(1 for r in w1_fp if not r["p1a_accepted"])
    tp_false_rej = sum(1 for r in w1_tp if not r["p1a_accepted"])

    ttsp_acc_rows = [r for r in rows if r["ttsp_accepted"]]
    ttsp_acc_tp = sum(1 for r in ttsp_acc_rows if r["ttsp_hid"])

    summary = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split": args.split,
        "n": n,
        "b8_hid": f"{sum(b8_arr)}/{n} ({100*sum(b8_arr)/max(1,n):.1f}%)",
        "b12_blind_hid": f"{sum(b12_arr)}/{n} ({100*sum(b12_arr)/max(1,n):.1f}%)",
        "b12_oracle_hid": f"{sum(o12_arr)}/{n} ({100*sum(o12_arr)/max(1,n):.1f}%)",
        "ttsp_hid": f"{sum(ttsp_arr)}/{n} ({100*sum(ttsp_arr)/max(1,n):.1f}%)",
        "ttsp_oracle_hid": f"{sum(ot_arr)}/{n} ({100*sum(ot_arr)/max(1,n):.1f}%)",
        "mcnemar_ttsp_vs_b8": exact_mcnemar(b8_arr, ttsp_arr),
        "mcnemar_ttsp_vs_b12_blind": exact_mcnemar(b12_arr, ttsp_arr),
        "mcnemar_b12_blind_vs_b8": exact_mcnemar(b8_arr, b12_arr),
        "phase1a_precision": {
            "baseline_pub_precision": f"{len(w1_tp)}/{len(w1_pub_rows)} ({100*len(w1_tp)/max(1,len(w1_pub_rows)):.1f}%)",
            "phase1a_clean_precision": f"{p1a_acc_tp}/{len(p1a_acc_rows)} ({100*p1a_acc_tp/max(1,len(p1a_acc_rows)):.1f}%)",
            "fp_caught": f"{fp_caught}/{len(w1_fp)}",
            "tp_false_rejected": f"{tp_false_rej}/{len(w1_tp)}",
        },
        "ttsp_accepted_precision": f"{ttsp_acc_tp}/{len(ttsp_acc_rows)} ({100*ttsp_acc_tp/max(1,len(ttsp_acc_rows)):.1f}%)",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRACK 1 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
