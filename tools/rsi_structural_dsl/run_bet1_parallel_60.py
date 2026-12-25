#!/usr/bin/env python3
"""Stage 1A (Bet 1) — 60-Task Fresh Disjoint Exact Parallel Reasoning Gate (B=1/2/4/8)
+ Automatic Zero-Leakage Export of Fresh Stuck Checkpoints (Bet 3) & Fresh Verified Solutions (Bet 2).

Uses local-frontier-lab/task_loader.py with strict public-vs-hidden verifier separation:
  - Selection uses ONLY `task.check_public(ws)` (ZERO hidden-test access!).
  - Offline grading uses `task.check_hidden(ws)`.
  - Loads strictly disjoint tasks from `lcb_v6_fresh_manifest.json` (20 fresh dev + 40 fresh sealed).
  - Fires B=8 concurrent sibling completions per task against `llama-server -np 8` with shared prefix
    and deterministic per-lane seeds (`seed_base + lane * 997`).
  - Resumable JSONL/JSON state after every task so zero compute is ever lost.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/home/antigravity/local-frontier-lab")
import task_loader as TL


SYSTEM_PROMPT = (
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


def normalize_code_hash(code: str) -> str:
    norm = re.sub(r"#[^\n]*", "", code)
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12]


def call_llama_chat(
    base_url: str,
    model: str,
    prompt: str,
    seed: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout_s: int = 360,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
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


def grade_code_on_task(task: TL.Task, code: str) -> Tuple[bool, str, bool, str]:
    """Run public verifier (visible to selector) and independent hidden verifier (offline only)."""
    if not code.strip():
        return False, "Empty code output", False, "Empty code output"
    try:
        compile(code, "solution.py", "exec")
    except SyntaxError as e:
        msg = f"SyntaxError: {e}"
        return False, msg, False, msg
    with tempfile.TemporaryDirectory(prefix=f"bet1_{task.task_id}_") as td:
        ws = Path(td) / "ws"
        task.materialize(ws)
        (ws / "solution.py").write_text(code, encoding="utf-8")
        pub_ok, pub_out = task.check_public(ws)
        _, hid_ok, hid_out = task.check_hidden(ws)
        return pub_ok, pub_out[:1200], hid_ok, hid_out[:400]


def load_manifest_tasks(manifest_path: Path, split: str) -> List[Tuple[str, TL.Task]]:
    """Load exact manifest question_ids via task_loader's LCB v6 builder (zero leakage)."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_lcb = TL.load_lcb_v6_tasks(difficulties=("hard", "medium"), limit=300, seed="all-lookup")
    by_qid: Dict[str, TL.Task] = {}
    for t in all_lcb:
        qid = str(t.raw.get("question_id") or t.task_id.replace("lcb_hard_", "").replace("lcb_medium_", ""))
        by_qid[qid] = t

    keys = ["fresh_hard_dev_20", "fresh_hard_sealed_40"] if split == "all_hard" else [split]
    out: List[Tuple[str, TL.Task]] = []
    for k in keys:
        for row in manifest[k]:
            qid = str(row["question_id"])
            if qid not in by_qid:
                raise KeyError(f"Manifest question_id {qid} missing from LCB v6 loader")
            out.append((k, by_qid[qid]))
    return out


def select_first_public_pass(lanes: List[Dict[str, Any]], k: int) -> Dict[str, Any]:
    """Deterministic public-only selector over lanes [0..k-1]: pick first lane passing public tests, else lane 0."""
    sub = lanes[:k]
    for ln in sub:
        if ln["public_ok"]:
            return ln
    return sub[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 1A (Bet 1): 60-Task Fresh LCB-v6 Parallel Reasoning Gate.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--manifest", default="/home/antigravity/rsi-lab/runs/stage1_manifests/lcb_v6_fresh_manifest.json")
    ap.add_argument("--split", default="all_hard", choices=["all_hard", "fresh_hard_dev_20", "fresh_hard_sealed_40"])
    ap.add_argument("--n-siblings", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true", help="Only verify manifest & task loading without calling LLM.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_manifest_tasks(Path(args.manifest), args.split)[: args.limit]
    print(f"[Bet1] Loaded {len(tasks)} disjoint fresh tasks (split={args.split})", flush=True)
    if args.dry_run:
        print("DRY_RUN_OK sample:", [(sp, t.task_id) for sp, t in tasks[:5]])
        return 0

    state_path = out_dir / "bet1_state.json"
    state: Dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"tasks": {}}

    for idx, (sp_name, task) in enumerate(tasks, 1):
        if task.task_id in state["tasks"]:
            continue
        t_start = time.monotonic()
        prompt_text = task.raw["problem_md"] + "\n\nStarter file (`solution.py`):\n```python\n" + task.raw["starter_file"] + "\n```"
        seed_base = 100000 + idx * 1000

        # Fire B=8 siblings concurrently against llama-server -np 8
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.n_siblings) as ex:
            futs = [
                ex.submit(
                    call_llama_chat,
                    args.base_url,
                    args.model,
                    prompt_text,
                    seed_base + lane * 997,
                    args.temperature,
                    args.top_p,
                    args.max_tokens,
                )
                for lane in range(args.n_siblings)
            ]
            raw_lanes = [f.result() for f in futs]

        # Grade all 8 lanes in parallel on CPU
        lanes_out = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as gex:
            codes = [extract_python_code(r["content"]) for r in raw_lanes]
            gfuts = [gex.submit(grade_code_on_task, task, c) for c in codes]
            grades = [f.result() for f in gfuts]

        for lane_i, (r, code, (pub_ok, pub_out, hid_ok, hid_out)) in enumerate(zip(raw_lanes, codes, grades)):
            lanes_out.append({
                "lane": lane_i,
                "seed": seed_base + lane_i * 997,
                "finish_reason": r["finish_reason"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "wall_s": r["wall_s"],
                "code": code,
                "code_hash": normalize_code_hash(code),
                "public_ok": pub_ok,
                "public_out": pub_out,
                "hidden_ok": hid_ok,
                "hidden_out": hid_out,
                "reasoning_len": len(r["reasoning"]),
                "content": r["content"],
            })

        batch_wall = round(time.monotonic() - t_start, 2)
        b1_hid = lanes_out[0]["hidden_ok"]
        b2_sel = select_first_public_pass(lanes_out, 2)
        b4_sel = select_first_public_pass(lanes_out, 4)
        b8_sel = select_first_public_pass(lanes_out, 8)
        oracle8 = any(ln["hidden_ok"] for ln in lanes_out)
        uniq_hashes = len({ln["code_hash"] for ln in lanes_out if ln["code"].strip()})

        rec = {
            "task_id": task.task_id,
            "question_id": str(task.raw.get("question_id", "")),
            "split": sp_name,
            "platform": task.raw.get("platform", ""),
            "batch_wall_s": batch_wall,
            "total_comp_toks": sum(ln["completion_tokens"] for ln in lanes_out),
            "unique_code_hashes": uniq_hashes,
            "b1_public": lanes_out[0]["public_ok"],
            "b1_hidden": b1_hid,
            "b2_selected_hidden": b2_sel["hidden_ok"],
            "b4_selected_hidden": b4_sel["hidden_ok"],
            "b8_selected_hidden": b8_sel["hidden_ok"],
            "b8_selected_public": b8_sel["public_ok"],
            "oracle_pass8": oracle8,
            "n_public_pass": sum(int(ln["public_ok"]) for ln in lanes_out),
            "n_hidden_pass": sum(int(ln["hidden_ok"]) for ln in lanes_out),
            "lanes": lanes_out,
        }
        state["tasks"][task.task_id] = rec
        state_path.write_text(json.dumps(state), encoding="utf-8")
        print(
            f"[{idx:2d}/{len(tasks)}] {task.task_id:24s} ({sp_name[-6:]}) "
            f"B1={int(b1_hid)} B2={int(b2_sel['hidden_ok'])} B4={int(b4_sel['hidden_ok'])} "
            f"B8={int(b8_sel['hidden_ok'])} O8={int(oracle8)} pub={rec['n_public_pass']}/8 "
            f"uniq={uniq_hashes}/8 wall={batch_wall}s",
            flush=True,
        )

    # Compute final summary + export Bet 3 stuck checkpoints & Bet 2 fresh verified traces
    rows = list(state["tasks"].values())
    n = len(rows)

    def split_stats(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        m = len(sub)
        if m == 0:
            return {"n": 0}
        b1 = sum(int(r["b1_hidden"]) for r in sub)
        b2 = sum(int(r["b2_selected_hidden"]) for r in sub)
        b4 = sum(int(r["b4_selected_hidden"]) for r in sub)
        b8 = sum(int(r["b8_selected_hidden"]) for r in sub)
        o8 = sum(int(r["oracle_pass8"]) for r in sub)
        pub_sel = sum(int(r["b8_selected_public"]) for r in sub)
        pub_tp = sum(int(r["b8_selected_public"] and r["b8_selected_hidden"]) for r in sub)
        tot_wall = sum(r["batch_wall_s"] for r in sub)
        tot_toks = sum(r["total_comp_toks"] for r in sub)
        return {
            "n": m,
            "b1_hidden": f"{b1}/{m} ({100*b1/m:.1f}%)",
            "b2_pub_sel_hidden": f"{b2}/{m} ({100*b2/m:.1f}%)",
            "b4_pub_sel_hidden": f"{b4}/{m} ({100*b4/m:.1f}%)",
            "b8_pub_sel_hidden": f"{b8}/{m} ({100*b8/m:.1f}%)",
            "oracle_pass8": f"{o8}/{m} ({100*o8/m:.1f}%)",
            "b8_minus_b1_pp": round(100.0 * (b8 - b1) / m, 2),
            "public_verifier_precision": f"{pub_tp}/{pub_sel} ({100*pub_tp/max(1,pub_sel):.1f}%)",
            "mean_unique_code_hashes": round(sum(r["unique_code_hashes"] for r in sub) / m, 2),
            "agg_tok_per_s": round(tot_toks / max(tot_wall, 1e-6), 2),
        }

    summary = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_tasks": n,
        "all": split_stats(rows),
        "dev_20": split_stats([r for r in rows if r["split"] == "fresh_hard_dev_20"]),
        "sealed_40": split_stats([r for r in rows if r["split"] == "fresh_hard_sealed_40"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export Bet 3 fresh stuck checkpoints (lane 0 failed public tests -> eligible stuck checkpoint!)
    stuck = []
    verified_fresh = []
    for r in rows:
        l0 = r["lanes"][0]
        if not l0["public_ok"]:
            stuck.append({
                "task_id": r["task_id"],
                "question_id": r["question_id"],
                "split": r["split"],
                "platform": r["platform"],
                "lane0_code": l0["code"],
                "lane0_public_out": l0["public_out"],
                "b8_solved_without_frontier": r["b8_selected_hidden"],
            })
        good_lanes = [ln for ln in r["lanes"] if ln["hidden_ok"]]
        if good_lanes:
            # Deduplicate by code_hash for fresh non-repeated traces (arXiv:2609.33559)
            seen_h = set()
            unique_good = []
            for ln in good_lanes:
                if ln["code_hash"] not in seen_h:
                    seen_h.add(ln["code_hash"])
                    unique_good.append({"lane": ln["lane"], "code_hash": ln["code_hash"], "code": ln["code"], "content": ln["content"]})
            verified_fresh.append({"task_id": r["task_id"], "split": r["split"], "unique_solutions": unique_good})

    (out_dir / "bet3_fresh_stuck_checkpoints.json").write_text(json.dumps(stuck, indent=2), encoding="utf-8")
    (out_dir / "bet2_fresh_verified_solutions.json").write_text(json.dumps(verified_fresh, indent=2), encoding="utf-8")
    print("\n=== BET 1 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Exported {len(stuck)} fresh stuck checkpoints (Bet 3) & {len(verified_fresh)} fresh verified tasks (Bet 2).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
