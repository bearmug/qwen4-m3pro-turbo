#!/usr/bin/env python3
"""Stage 2 (Bet 3) — Minimal Frontier Intervention + Grok 4.7 Provider-Diversity Gate.

Implements both gpt-6.3-astra's preregistered compression ladder and grok-4.7's blind active-placebo control
on strictly fresh disjoint LiveCodeBench v6 stuck checkpoints exported by `run_bet1_parallel_60.py`:

Paired arms on every frozen stuck checkpoint (exact same local Qwen4 executor, max_tokens=4096, offline check_hidden):
  1. local_retry             : Local Qwen4 retries given its failed code + public error trace (0 frontier tokens)
  2. placebo_other_invariant : Length-matched real invariant from a DIFFERENT problem (active placebo control!)
  3. astra_48                : gpt-6.3-astra ultra-compressed diagnosis (<= 48 words: 1 invariant or counterexample)
  4. astra_128               : gpt-6.3-astra compressed diagnosis (<= 128 words: root cause + fix outline, no code)
  5. astra_600               : gpt-6.3-astra full diagnosis (<= 600 words, original Track A protocol, no full code)
  6. grok_128                : grok-4.7 compressed diagnosis (<= 128 words, provider-diversity test)
  7. astra_128_rep           : second independent gpt-6.3-astra <=128-word call (tests diversity vs resampling!)

Preregistered advance criteria (gpt-6.3-astra + grok-4.7):
  - Compressed hint beats BOTH local_retry (+>=10 pp) AND placebo_other_invariant (paired exact McNemar).
  - Recovery ratio R = (S_comp - S_local) / (S_600 - S_local) >= 0.75 while cutting frontier tokens >= 50%.
  - Grok diversity credit requires unique recoveries over Astra + Astra_rep on paired checkpoints.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/antigravity/local-frontier-lab")
sys.path.insert(0, "/home/antigravity/rsi-lab")
import task_loader as TL
from run_bet1_parallel_60 import extract_python_code, grade_code_on_task, SYSTEM_PROMPT


def exact_mcnemar(a: List[bool], b: List[bool]) -> Tuple[int, int, float]:
    """Return (a_only_wins, b_only_wins, two_sided_exact_p)."""
    w_a = sum(1 for x, y in zip(a, b) if x and not y)
    w_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = w_a + w_b
    if n == 0:
        return 0, 0, 1.0
    k = min(w_a, w_b)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return w_a, w_b, round(min(1.0, p), 6)


def call_local_qwen(
    base_url: str,
    model: str,
    user_prompt: str,
    seed: int,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    timeout_s: int = 360,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "seed": seed,
        "cache_prompt": True,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        data = json.loads(r.read().decode("utf-8"))
    wall_s = round(time.monotonic() - t0, 3)
    msg = data["choices"][0]["message"]
    usage = data.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "wall_s": wall_s,
    }


def call_codex_astra(prompt: str, timeout_s: int = 180) -> Tuple[str, float]:
    t0 = time.monotonic()
    out = ""
    for attempt in range(2):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            out_path = Path(tf.name)
        try:
            proc = subprocess.run(
                ["codex", "exec", "--skip-git-repo-check", "-m", "gpt-6.3-astra", "-o", str(out_path), "-"],
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            out = out_path.read_text(encoding="utf-8").strip() if out_path.exists() else ""
            if not out:
                out = (proc.stdout or "").strip()
            if out:
                break
        except subprocess.TimeoutExpired:
            out = ""
        finally:
            out_path.unlink(missing_ok=True)
        time.sleep(2)
    return out, round(time.monotonic() - t0, 2)


def call_grok_cli(prompt: str, timeout_s: int = 150) -> Tuple[str, float]:
    t0 = time.monotonic()
    out = ""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write(prompt)
        pf = tf.name
    try:
        proc = subprocess.run(
            [
                "grok", "--no-memory", "--no-subagents", "--disable-web-search", "--permission-mode", "dontAsk",
                "--tools", "", "--reasoning-effort", "low", "--max-turns", "1",
                "-m", "grok-4.7", "--prompt-file", pf,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = (proc.stdout or "").strip()
    except subprocess.TimeoutExpired:
        out = ""
    finally:
        Path(pf).unlink(missing_ok=True)
    return out, round(time.monotonic() - t0, 2)


def build_frontier_diag_prompt(problem_md: str, failed_code: str, public_err: str, word_cap: int) -> str:
    if word_cap <= 48:
        style = (
            "Respond in AT MOST 48 WORDS total. Give ONLY the single crucial missing algorithmic invariant "
            "or a minimal counterexample exposing the bug. Do NOT write Python code."
        )
    elif word_cap <= 128:
        style = (
            "Respond in AT MOST 128 WORDS total. State: (1) exact bug/wrong assumption in the attempt, "
            "(2) the exact algorithmic invariant/fix needed. Do NOT write full solution code."
        )
    else:
        style = (
            "Respond in AT MOST 600 WORDS total. Diagnose why the attempt failed the public test, "
            "explain the exact algorithmic fix, complexity, and edge cases. Do NOT output a full copy-paste solution."
        )
    return (
        f"A local coding model failed the public test on this competitive programming problem.\n"
        f"{style} Answer directly in plain text in a single turn; do NOT invoke tools or say you will reproduce/check anything.\n\n"
        f"## Problem\n{problem_md[:5000]}\n\n"
        f"## Failed Attempt (`solution.py`)\n```python\n{failed_code[:3500]}\n```\n\n"
        f"## Public Test Failure Output\n```\n{public_err[:1200]}\n```\n"
    )


def build_retry_prompt(problem_md: str, starter: str, failed_code: str, public_err: str, hint: str | None) -> str:
    base = (
        f"{problem_md}\n\nStarter file (`solution.py`):\n```python\n{starter}\n```\n\n"
        f"Your previous attempt failed public tests:\n```python\n{failed_code}\n```\n"
        f"Public test error:\n```\n{public_err}\n```\n"
    )
    if hint:
        base += f"\nExternal diagnosis:\n{hint}\n"
    base += "\nFix the bug and return one complete, self-contained ```python ... ``` solution."
    return base


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 2 (Bet 3): Minimal Frontier Intervention Gate.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--checkpoints", required=True, help="Path to bet3_fresh_stuck_checkpoints.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--hint-workers", type=int, default=5)
    ap.add_argument("--hints-only", action="store_true", help="Collect & cache frontier hints without calling local LLM.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpts = json.loads(Path(args.checkpoints).read_text(encoding="utf-8"))[: args.limit]

    all_lcb = TL.load_lcb_v6_tasks(difficulties=("hard", "medium"), limit=300, seed="all-lookup")
    by_tid = {t.task_id: t for t in all_lcb}
    missing = [c["task_id"] for c in ckpts if c["task_id"] not in by_tid]
    assert not missing, f"Missing task_ids: {missing[:5]}"
    print(f"[Bet3] Loaded {len(ckpts)} fresh stuck checkpoints", flush=True)
    if args.dry_run:
        print("BET3_DRY_RUN_OK")
        return 0

    state_path = out_dir / "bet3_state.json"
    state: Dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"hints": {}, "evals": {}}

    # Phase 1: Collect & cache all frontier hints in parallel per checkpoint (0 GPU needed)
    hint_specs = [
        ("astra_48", call_codex_astra, 48),
        ("astra_128", call_codex_astra, 128),
        ("astra_600", call_codex_astra, 600),
        ("grok_128", call_grok_cli, 128),
        ("astra_128_rep", call_codex_astra, 128),
    ]
    for idx, c in enumerate(ckpts, 1):
        tid = c["task_id"]
        hrec = state["hints"].setdefault(tid, {})
        needed = [(n, fn, cap) for (n, fn, cap) in hint_specs if n not in hrec]
        if needed:
            task = by_tid[tid]
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.hint_workers, len(needed))) as ex:
                futs = {
                    ex.submit(fn, build_frontier_diag_prompt(task.raw["problem_md"], c["lane0_code"], c["lane0_public_out"], cap)): n
                    for (n, fn, cap) in needed
                }
                for f in concurrent.futures.as_completed(futs):
                    n = futs[f]
                    txt, ws = f.result()
                    hrec[n] = {"text": txt, "words": len(txt.split()), "chars": len(txt), "wall_s": ws}
            state_path.write_text(json.dumps(state), encoding="utf-8")
        print(
            f"[Bet3 Hints {idx:2d}/{len(ckpts)}] {tid}: "
            f"a48={hrec['astra_48']['words']}w a128={hrec['astra_128']['words']}w "
            f"a600={hrec['astra_600']['words']}w g128={hrec['grok_128']['words']}w "
            f"a128r={hrec['astra_128_rep']['words']}w",
            flush=True,
        )

    if args.hints_only:
        print("BET3_HINTS_ONLY_COMPLETE", flush=True)
        return 0

    # Phase 2: Fire all 7 paired local Qwen4 recovery arms concurrently against llama-server -np 8!
    arm_names = ["local_retry", "placebo_other_invariant", "astra_48", "astra_128", "astra_600", "grok_128", "astra_128_rep"]
    for idx, c in enumerate(ckpts):
        tid = c["task_id"]
        task = by_tid[tid]
        other_tid = ckpts[(idx + 1) % len(ckpts)]["task_id"]
        # Length-matched active placebo: genuine ~128w diagnosis from a DIFFERENT problem
        placebo_txt = state["hints"][other_tid]["astra_128"]["text"]
        erec = state["evals"].setdefault(tid, {})

        pending_arms = [(a_i, arm) for a_i, arm in enumerate(arm_names) if arm not in erec]
        if pending_arms:
            t_ck = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(pending_arms)) as ex:
                futs = {}
                for a_i, arm in pending_arms:
                    hint = None if arm == "local_retry" else (placebo_txt if arm == "placebo_other_invariant" else state["hints"][tid][arm]["text"])
                    up = build_retry_prompt(task.raw["problem_md"], task.raw["starter_file"], c["lane0_code"], c["lane0_public_out"], hint)
                    futs[ex.submit(call_local_qwen, args.base_url, args.model, up, 200000 + idx * 100 + a_i, args.max_tokens)] = arm
                raw_results = {futs[f]: f.result() for f in concurrent.futures.as_completed(futs)}

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as gex:
                gfuts = {}
                codes = {}
                for arm, res in raw_results.items():
                    code = extract_python_code(res["content"])
                    codes[arm] = code
                    gfuts[gex.submit(grade_code_on_task, task, code)] = arm
                for f in concurrent.futures.as_completed(gfuts):
                    arm = gfuts[f]
                    pub_ok, _, hid_ok, hid_out = f.result()
                    res = raw_results[arm]
                    erec[arm] = {
                        "public_ok": pub_ok,
                        "hidden_ok": hid_ok,
                        "hidden_err": hid_out,
                        "completion_tokens": res["completion_tokens"],
                        "wall_s": res["wall_s"],
                    }
            state_path.write_text(json.dumps(state), encoding="utf-8")
            batch_dt = round(time.monotonic() - t_ck, 1)
        else:
            batch_dt = 0.0

        line = " ".join(f"{a[:6]}={int(erec[a]['hidden_ok'])}" for a in arm_names)
        print(f"[Bet3 Eval {idx+1:2d}/{len(ckpts)}] {tid:22s}: {line} ({batch_dt}s)", flush=True)

    # Phase 3: Compute summary & exact paired McNemar stats
    n = len(ckpts)
    bools = {a: [state["evals"][c["task_id"]][a]["hidden_ok"] for c in ckpts] for a in arm_names}
    rates = {a: {"solved": sum(bools[a]), "total": n, "pct": round(100.0 * sum(bools[a]) / max(1, n), 1)} for a in arm_names}
    s_loc = sum(bools["local_retry"])
    s_600 = sum(bools["astra_600"])
    denom = s_600 - s_loc

    # Unique Grok recoveries over {astra_128, astra_128_rep}
    grok_unique = sum(
        1 for i in range(n)
        if bools["grok_128"][i] and (not bools["astra_128"][i]) and (not bools["astra_128_rep"][i])
    )
    astra_rep_unique = sum(
        1 for i in range(n)
        if bools["astra_128_rep"][i] and (not bools["astra_128"][i])
    )

    summary = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_checkpoints": n,
        "rates": rates,
        "mean_hint_words": {
            k: round(sum(state["hints"][c["task_id"]][k]["words"] for c in ckpts) / max(1, n), 1)
            for k in ("astra_48", "astra_128", "astra_600", "grok_128", "astra_128_rep")
        },
        "recovery_ratio_R_vs_600": {
            k: (round((sum(bools[k]) - s_loc) / denom, 3) if denom > 0 else None)
            for k in ("astra_48", "astra_128", "grok_128", "placebo_other_invariant")
        },
        "mcnemar_vs_local": {k: exact_mcnemar(bools[k], bools["local_retry"]) for k in arm_names if k != "local_retry"},
        "mcnemar_vs_placebo": {k: exact_mcnemar(bools[k], bools["placebo_other_invariant"]) for k in ("astra_48", "astra_128", "astra_600", "grok_128")},
        "provider_diversity": {
            "grok_unique_over_astra128_and_rep": grok_unique,
            "astra_rep_unique_over_astra128": astra_rep_unique,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== BET 3 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
