#!/usr/bin/env python3
"""Campaign #4 — Track 2 Data Harvester: Verified Full <think> + Code Trajectories on Strictly Disjoint Train Tasks.

Harvests ONLY from `train_hard` + `train_medium` in `c4_splits_manifest.json`
(100% mathematically disjoint from `sealed_40`, `bet4_eval_12`, and `dev_lockbox_16`):
  1. Self-verified hard positives via B=8 concurrent rollouts on disjoint Hard/Medium train tasks
     (keeps full `reasoning_content` <think> + verified `code` passing the training task's full unit tests;
     ZERO buggy public-only false positives!).
  2. Astra-diagnosed self-generated <think> + code traces on 0/8-hard disjoint train tasks
     (feeds cached ~600w Astra algorithmic diagnosis -> Qwen4 writes its OWN <think> + code ->
     kept ONLY if 100% verified on the training task's full unit tests!).
  3. Variable-budget frozen-base <think> + code replay anchors spanning short (<600w), medium (600-1400w),
     and long (>1400w) thinking traces so Track 2 <think>-span KL preserves variable-budget scaling.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

for p in ("/content/local_frontier_lab", "/home/antigravity/local-frontier-lab"):
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)
import task_loader as TL

SOLVER_SYSTEM_PROMPT = (
    "You are an expert competitive programmer. Solve the problem in Python 3. "
    "Return one complete, self-contained ```python ... ``` code block implementing the exact required interface "
    "(stdin/stdout or the required `class Solution` method). Do not include explanations outside the final code block."
)


def extract_python_code(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def call_llama_chat(
    base_url: str,
    model: str,
    user_prompt: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    timeout_s: int = 360,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SOLVER_SYSTEM_PROMPT},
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
    choice = data["choices"][0]
    msg = choice["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": int((data.get("usage") or {}).get("completion_tokens", 0)),
        "wall_s": round(time.monotonic() - t0, 2),
    }


def verify_full_train_task(task: TL.Task, code: str) -> bool:
    """Verify training trajectory against the training task's full test suite (zero buggy code in train set)."""
    if not code.strip():
        return False
    try:
        compile(code, "solution.py", "exec")
    except SyntaxError:
        return False
    with tempfile.TemporaryDirectory(prefix=f"harv_{task.task_id}_") as td:
        ws = Path(td) / "ws"
        task.materialize(ws)
        (ws / "solution.py").write_text(code, encoding="utf-8")
        pub_ok, hid_ok, _ = task.check_hidden(ws)
        return bool(pub_ok and hid_ok)


def main() -> int:
    ap = argparse.ArgumentParser(description="Harvest verified <think>+code training trajectories on disjoint tasks.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--c4-manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-siblings", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-hard-tasks", type=int, default=32)
    ap.add_argument("--max-med-tasks", type=int, default=24)
    args = ap.parse_args()

    manifest = json.loads(Path(args.c4_manifest).read_text(encoding="utf-8"))
    sealed_qids = set(manifest["sealed_40_qids"])
    b4_eval_tids = set(manifest["bet4_eval_12_tids"])
    lockbox_qids = {r["question_id"] for r in manifest["dev_lockbox_16"]}
    cached_hints: Dict[str, str] = manifest.get("cached_dev20_astra600_hints") or {}

    all_lcb = TL.load_lcb_v6_tasks(difficulties=("hard", "medium"), limit=500, seed="c4-harvest")
    by_qid: Dict[str, TL.Task] = {}
    for t in all_lcb:
        qid = str(t.raw.get("question_id") or t.task_id.replace("lcb_hard_", "").replace("lcb_medium_", ""))
        by_qid[qid] = t

    train_rows = manifest["train_hard"][: args.max_hard_tasks] + manifest["train_medium"][: args.max_med_tasks]
    # Hard anti-leakage assertion
    for r in train_rows:
        assert r["question_id"] not in sealed_qids, f"LEAK sealed_40: {r}"
        assert r["task_id"] not in b4_eval_tids, f"LEAK bet4_eval_12: {r}"
        assert r["question_id"] not in lockbox_qids, f"LEAK dev_lockbox_16: {r}"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {
        "train_traces": [],
        "replay_anchors": [],
        "done_tids": [],
    }
    done = set(state["done_tids"])
    print(f"[Harvest] Disjoint train queue={len(train_rows)} (already done={len(done)}, cached_astra_hints={len(cached_hints)})", flush=True)

    for idx, r in enumerate(train_rows, 1):
        tid, qid = r["task_id"], r["question_id"]
        if tid in done:
            continue
        task = by_qid[qid]
        prompt_text = task.raw["problem_md"] + "\n\nStarter file (`solution.py`):\n```python\n" + task.raw["starter_file"] + "\n```"
        seed_base = 700000 + idx * 1000
        t0 = time.monotonic()

        # If cached Astra_600 hint exists (dev_20 hard tasks!), run 4 blind + 4 hint-assisted in ONE batch!
        hint = cached_hints.get(tid)
        if hint:
            hint_prompt = (
                f"{prompt_text}\n\n"
                f"Algorithmic guidance (use this to derive your own step-by-step reasoning and clean Python 3 code):\n{hint}"
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                bf = [ex.submit(call_llama_chat, args.base_url, args.model, prompt_text, seed_base + i * 997, 0.6, args.max_tokens) for i in range(4)]
                hf = [ex.submit(call_llama_chat, args.base_url, args.model, hint_prompt, seed_base + 5000 + i * 997, 0.55, args.max_tokens) for i in range(4)]
                blind_res = [f.result() for f in bf]
                hint_res = [f.result() for f in hf]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.n_siblings) as ex:
                bf = [ex.submit(call_llama_chat, args.base_url, args.model, prompt_text, seed_base + i * 997, 0.6, args.max_tokens) for i in range(args.n_siblings)]
                blind_res = [f.result() for f in bf]
                hint_res = []

        # Grade all lanes concurrently
        def _check(item: Dict[str, Any], source: str) -> Tuple[bool, Dict[str, Any]]:
            code = extract_python_code(item["content"])
            ok = verify_full_train_task(task, code)
            return ok, {
                "id": tid,
                "question_id": qid,
                "difficulty": task.raw.get("difficulty", "unknown"),
                "source": source,
                "prompt": prompt_text,
                "thinking": item["reasoning"].strip(),
                "code": code,
                "completion_tokens": item["completion_tokens"],
                "think_chars": len(item["reasoning"].strip()),
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as gex:
            b_chk = [gex.submit(_check, it, "self_blind") for it in blind_res]
            h_chk = [gex.submit(_check, it, "astra_guided_self_think") for it in hint_res]
            b_graded = [f.result() for f in b_chk]
            h_graded = [f.result() for f in h_chk]

        b_wins = [rec for ok, rec in b_graded if ok and len(rec["thinking"]) >= 80]
        h_wins = [rec for ok, rec in h_graded if ok and len(rec["thinking"]) >= 80]
        b_pass_rate = len(b_wins) / max(1, len(b_graded))

        # Partition cleanly:
        # - Hard positive (0 < b_pass_rate <= 0.5) OR Astra-guided rescue (b_pass_rate == 0 and h_wins) -> train_traces!
        # - Easy/solid self-solve (b_pass_rate > 0.5) -> replay_anchors (frozen-base <think> distribution anchor!)
        added_train, added_rep = 0, 0
        if b_wins and b_pass_rate <= 0.5:
            # Keep up to 2 diverse hard-positive verified traces
            b_wins.sort(key=lambda x: x["think_chars"])
            for rec in b_wins[:2]:
                rec["base_pass_rate"] = round(b_pass_rate, 3)
                state["train_traces"].append(rec)
                added_train += 1
        elif (not b_wins) and h_wins:
            # All-fail rescued via Astra diagnosis -> Qwen4's own <think>+code!
            h_wins.sort(key=lambda x: x["think_chars"])
            for rec in h_wins[:2]:
                rec["base_pass_rate"] = 0.0
                state["train_traces"].append(rec)
                added_train += 1
        elif b_wins and b_pass_rate > 0.5:
            # High-confidence native solve -> ideal frozen-base <think> KL replay anchor!
            # Pick median-length thinking trace to preserve variable budget spectrum
            b_wins.sort(key=lambda x: x["think_chars"])
            rec = b_wins[len(b_wins) // 2]
            rec["base_pass_rate"] = round(b_pass_rate, 3)
            state["replay_anchors"].append(rec)
            added_rep += 1
            # Also add a second distinct-length trace as train trace if hard difficulty
            if task.raw.get("difficulty") == "hard" and len(b_wins) >= 2:
                rec2 = b_wins[0]
                rec2["base_pass_rate"] = round(b_pass_rate, 3)
                state["train_traces"].append(rec2)
                added_train += 1

        done.add(tid)
        state["done_tids"] = sorted(done)
        out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(
            f"[{idx:2d}/{len(train_rows)}] {tid:22s} b_wins={len(b_wins)}/{len(b_graded)} h_wins={len(h_wins)}/{len(h_graded)} "
            f"+train={added_train} +rep={added_rep} (totals: train={len(state['train_traces'])}, rep={len(state['replay_anchors'])}) wall={time.monotonic()-t0:.1f}s",
            flush=True,
        )

    print(
        f"[Harvest DONE] train_traces={len(state['train_traces'])}, replay_anchors={len(state['replay_anchors'])}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
