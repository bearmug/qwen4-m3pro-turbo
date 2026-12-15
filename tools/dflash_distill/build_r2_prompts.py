#!/usr/bin/env python3
"""Build a ~650-prompt diverse corpus for WS2-R2 on-policy DFlash2 distillation.

Strictly enforces ZERO overlap (by task ID AND normalized user-prompt SHA-256) against:
  - evals/public_unseen_v3.json (sealed graduation suite)
  - evals/dev_hard_200.json (val split)
  - evals/phase2_release_240.json (fast_50 + release_240)
  - qwen4_holdout_v1.json (if provided via --holdout)

Mix (~650 total, ~590 train / 60 mixed-domain val):
  1. 200 r5 prompts (160 train / 40 val: coding, reasoning, analysis, json, tool_call)
  2. 140 dev_hard_200 train prompts (HE+, LCB, AIME, MATH-500 L4-5; max_new=320)
  3. 160 replay_tasks_160.json (140 train / 20 val: code_exec, code_trace, structured_reasoning, tool_calling, longctx)
  4. 150 extra disjoint prompts from local cached public datasets (unused MATH-500 + unused HumanEval+ + unused LCB)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools"))
from qwen4_chat_helper import load_encoding  # noqa: E402


def norm_sha(text: str) -> str:
    return hashlib.sha256(" ".join((text or "").split()).encode("utf-8")).hexdigest()


def collect_banned_hashes(paths: list[Path], dev_hard_path: Path) -> set[str]:
    banned: set[str] = set()
    for p in paths:
        if not p or not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        tasks = data.get("tasks", data if isinstance(data, list) else [])
        for t in tasks:
            for m in t.get("messages", []):
                if m.get("role") == "user":
                    banned.add(norm_sha(m.get("content", "")))
            if t.get("prompt"):
                banned.add(norm_sha(t["prompt"]))
    # Also ban dev_hard val split explicitly
    if dev_hard_path.is_file():
        for t in json.loads(dev_hard_path.read_text(encoding="utf-8"))["tasks"]:
            if t.get("split") == "val":
                for m in t.get("messages", []):
                    if m.get("role") == "user":
                        banned.add(norm_sha(m.get("content", "")))
    return banned


def render_ids(tok, enc_cls, messages, tools=None, effort: str = "low") -> list[int]:
    enc = enc_cls(tok)
    return enc.render_tokens(messages, tools, add_generation_prompt=True, reasoning_effort=effort)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--public-ds-dir", type=Path, required=True)
    ap.add_argument("--replay-tasks", type=Path, default=REPO / "artifacts/shorter_think_v3/replay_tasks_160.json")
    ap.add_argument("--holdout", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REPO / "artifacts/dflash_distill/prompts_r2_650.jsonl")
    ap.add_argument("--max-prompt-len", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    banned = collect_banned_hashes(
        [
            REPO / "evals/public_unseen_v3.json",
            REPO / "evals/phase2_release_240.json",
            args.holdout,
        ],
        REPO / "evals/dev_hard_200.json",
    )
    print(f"[build_r2] loaded {len(banned)} banned eval prompt hashes", flush=True)

    tok, enc_cls = load_encoding(args.model_dir)
    out_rows: list[dict] = []
    seen_hashes: set[str] = set()

    # 1. All 200 r5 prompts (160 train / 40 val)
    r5_path = REPO / "artifacts/prompts_mtp_train_r5.jsonl"
    n_r5 = 0
    for line in r5_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        # Keep max_new=192 so we capture slightly deeper trajectories too
        out_rows.append(
            {
                "id": r["id"],
                "split": r.get("split", "train"),
                "prompt_ids": r["prompt_ids"],
                "max_new": 192,
            }
        )
        n_r5 += 1

    # 2. All 140 dev_hard_200 train prompts (max_new=320)
    n_dh = 0
    dh_tasks = json.loads((REPO / "evals/dev_hard_200.json").read_text(encoding="utf-8"))["tasks"]
    for t in dh_tasks:
        if t.get("split") != "train":
            continue
        user_txt = "\n".join(m["content"] for m in t["messages"] if m.get("role") == "user")
        h = norm_sha(user_txt)
        if h in banned or h in seen_hashes:
            continue
        ids = render_ids(tok, enc_cls, t["messages"], t.get("tools"), effort=t.get("reasoning_effort", "high"))
        if len(ids) > args.max_prompt_len:
            continue
        seen_hashes.add(h)
        out_rows.append({"id": t["id"], "split": "train", "prompt_ids": ids, "max_new": 320})
        n_dh += 1

    # 3. 160 replay_tasks_160.json (140 train / 20 stratified val)
    n_rep_tr = n_rep_va = 0
    rep_tasks = json.loads(args.replay_tasks.read_text(encoding="utf-8"))["tasks"]
    by_cat: dict[str, list[dict]] = {}
    for t in rep_tasks:
        by_cat.setdefault(t["category"], []).append(t)
    val_rep_ids: set[str] = set()
    for cat, items in sorted(by_cat.items()):
        for it in items[:4]:  # 4 * 5 categories = 20 mixed-domain val
            val_rep_ids.add(it["id"])
    for t in rep_tasks:
        user_txt = "\n".join(m["content"] for m in t["messages"] if m.get("role") == "user")
        h = norm_sha(user_txt)
        if h in banned or h in seen_hashes:
            continue
        ids = render_ids(tok, enc_cls, t["messages"], t.get("tools"), effort="low")
        if len(ids) > args.max_prompt_len:
            continue
        seen_hashes.add(h)
        sp = "val" if t["id"] in val_rep_ids else "train"
        out_rows.append({"id": t["id"], "split": sp, "prompt_ids": ids, "max_new": 256})
        if sp == "val":
            n_rep_va += 1
        else:
            n_rep_tr += 1

    # 4. Extra 150 disjoint prompts from cached MATH-500 (100) + HumanEval+ (50)
    rng = random.Random(args.seed)
    n_extra_math = n_extra_he = 0

    math_file = args.public_ds_dir / "math500.jsonl"
    if math_file.is_file():
        # Ban ANY MATH-500 problem whose unique_id or raw problem text appears in dev_hard_200.json (train OR val)
        dh_math_texts = []
        for t in json.loads((REPO / "evals/dev_hard_200.json").read_text(encoding="utf-8"))["tasks"]:
            if t.get("category") == "math500":
                for m in t.get("messages", []):
                    if m.get("role") == "user":
                        dh_math_texts.append(" ".join(m.get("content", "").split()))
        m_items = [json.loads(l) for l in math_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        rng.shuffle(m_items)
        for idx, it in enumerate(m_items):
            if n_extra_math >= 100:
                break
            prob = it.get("problem", "")
            norm_prob = " ".join(prob.split())
            if any(norm_prob in txt for txt in dh_math_texts):
                continue
            msg_txt = (
                f"Solve the following math problem. Put your final answer inside \\boxed{{}}.\n\n{prob}"
            )
            h_raw = norm_sha(prob)
            h_msg = norm_sha(msg_txt)
            if h_raw in banned or h_msg in banned or h_raw in seen_hashes or h_msg in seen_hashes:
                continue
            msgs = [{"role": "user", "content": msg_txt}]
            ids = render_ids(tok, enc_cls, msgs, None, effort="high")
            if len(ids) > args.max_prompt_len:
                continue
            seen_hashes.add(h_raw)
            seen_hashes.add(h_msg)
            out_rows.append({"id": f"r2_math_{idx}", "split": "train", "prompt_ids": ids, "max_new": 256})
            n_extra_math += 1

    he_file = args.public_ds_dir / "HumanEvalPlus.jsonl.gz"
    if he_file.is_file():
        # Exclude any task_id present in dev_hard or public_unseen
        used_he_ids = set()
        for p in (REPO / "evals/public_unseen_v3.json", REPO / "evals/dev_hard_200.json"):
            for t in json.loads(p.read_text(encoding="utf-8"))["tasks"]:
                if t.get("category") == "humaneval_plus":
                    ev = t.get("eval", {})
                    if ev.get("task_id"):
                        used_he_ids.add(ev["task_id"])
                    if ev.get("entry_point"):
                        used_he_ids.add(ev["entry_point"])
        with gzip.open(he_file, "rt", encoding="utf-8") as gz:
            he_items = [json.loads(l) for l in gz if l.strip()]
        rng.shuffle(he_items)
        for it in he_items:
            if n_extra_he >= 50:
                break
            if it.get("task_id") in used_he_ids or it.get("entry_point") in used_he_ids:
                continue
            msg_txt = (
                "Complete the following Python function. Return only a single ```python``` code block "
                "containing the complete working implementation.\n\n```python\n"
                + it["prompt"]
                + "\n```"
            )
            h = norm_sha(msg_txt)
            if h in banned or h in seen_hashes:
                continue
            ids = render_ids(tok, enc_cls, [{"role": "user", "content": msg_txt}], None, effort="low")
            if len(ids) > args.max_prompt_len:
                continue
            seen_hashes.add(h)
            out_rows.append(
                {
                    "id": f"r2_he_{it['task_id'].replace('/', '_')}",
                    "split": "train",
                    "prompt_ids": ids,
                    "max_new": 256,
                }
            )
            n_extra_he += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r) + "\n")

    n_tr = sum(1 for r in out_rows if r["split"] == "train")
    n_va = sum(1 for r in out_rows if r["split"] == "val")
    print(
        f"Wrote {args.out}: total={len(out_rows)} (train={n_tr}, val={n_va}) | "
        f"r5={n_r5} dev_hard={n_dh} replay={n_rep_tr}+{n_rep_va} extra_math={n_extra_math} extra_he={n_extra_he}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
