#!/usr/bin/env python3
"""Build a 260-prompt prose/science/instruction-following corpus for v5 DFlash2 pilot.

Strictly disjoint (by dataset ID AND normalized prompt/question SHA-256) from:
  - artifacts/smooth_public_600.json
  - artifacts/public_adapter_ab_180.json
  - evals/phase2_release_240.json
  - evals/dev_hard_200.json
  - Zero GPQA-Diamond rows (keeps GPQA 100% unseen OOD!).

Mix (260 total = 220 train + 40 val, all rendered at reasoning_effort="high"):
  1. 160 MMLU-Pro (140 train + 20 val) stratified across all 14 domains (max_new=384)
  2.  72 IFEval   ( 60 train + 12 val) long-form instruction-following prose (max_new=384)
  3.  28 CRUXEval ( 20 train +  8 val) code-execution reasoning prose (max_new=320)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools"))
from qwen4_chat_helper import load_encoding  # noqa: E402


def norm_sha(text: str) -> str:
    return hashlib.sha256(" ".join((text or "").split()).encode("utf-8")).hexdigest()


def fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int = 100) -> list[dict]:
    qs = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4-m3pro-turbo/v5"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    return [row["row"] for row in data.get("rows", [])]


def collect_banned(paths: list[Path]) -> tuple[set[str], set[str]]:
    banned_sha: set[str] = set()
    banned_ids: set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        tasks = data.get("tasks", data if isinstance(data, list) else [])
        for t in tasks:
            if t.get("id"):
                banned_ids.add(str(t["id"]))
            if t.get("source_id"):
                banned_ids.add(str(t["source_id"]))
            if t.get("question_id") is not None:
                banned_ids.add(f"mmlu_{t['question_id']}")
            if t.get("key") is not None:
                banned_ids.add(f"ifeval_{t['key']}")
            for k in ("prompt", "question", "code"):
                if t.get(k):
                    banned_sha.add(norm_sha(str(t[k])))
            for m in t.get("messages", []):
                if m.get("role") == "user" and m.get("content"):
                    banned_sha.add(norm_sha(str(m["content"])))
    return banned_sha, banned_ids


def format_mmlu_prompt(question: str, options: list[str]) -> str:
    letters = "ABCDEFGHIJ"
    lines = [question.strip(), ""]
    for i, opt in enumerate(options[: len(letters)]):
        lines.append(f"{letters[i]}. {str(opt).strip()}")
    lines.append("")
    lines.append("Solve carefully and end with `Final Answer: X` where X is the single correct option letter.")
    return "\n".join(lines)


def format_crux_prompt(code: str, inp: str) -> str:
    return (
        "Given the following Python function and input, determine the exact Python return value.\n\n"
        f"```python\n{code.strip()}\n```\n\n"
        f"Input: `f({inp})`\n\n"
        "Trace step by step and wrap only the final Python literal output inside `[ANSWER]...[/ANSWER]`."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp")),
    )
    ap.add_argument("--out", type=Path, default=REPO / "artifacts/dflash_distill/prompts_v5_prose_260.jsonl")
    ap.add_argument("--max-prompt-len", type=int, default=1400)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    banned_sha, banned_ids = collect_banned(
        [
            REPO / "artifacts/smooth_public_600.json",
            REPO / "artifacts/public_adapter_ab_180.json",
            REPO / "evals/phase2_release_240.json",
            REPO / "evals/dev_hard_200.json",
        ]
    )
    print(f"[build_prose] loaded {len(banned_sha)} banned hashes, {len(banned_ids)} banned IDs", flush=True)

    tok, enc_cls = load_encoding(args.model_dir)
    seen: set[str] = set()
    rows_out: list[dict] = []

    def add_prompt(pid: str, prompt_text: str, split: str, max_new: int, domain: str, effort: str = "high") -> bool:
        sh = norm_sha(prompt_text)
        if sh in banned_sha or sh in seen:
            return False
        enc = enc_cls(tok)
        ids = enc.render_tokens([{"role": "user", "content": prompt_text}], None, add_generation_prompt=True, reasoning_effort=effort)
        if not ids or len(ids) > args.max_prompt_len:
            return False
        seen.add(sh)
        rows_out.append({
            "id": pid,
            "split": split,
            "domain": domain,
            "max_new": max_new,
            "prompt_ids": ids,
        })
        return True

    # 1. MMLU-Pro: fetch 1200 rows from diverse offsets in [2000..11500] (disjoint from early slices)
    mmlu_by_cat: dict[str, list[dict]] = defaultdict(list)
    offsets = list(range(2400, 11800, 700))
    for off in offsets:
        batch = fetch_hf_rows("TIGER-Lab/MMLU-Pro", "default", "test", off, 100)
        for row in batch:
            qid = row.get("question_id")
            qtxt = str(row.get("question") or "")
            if f"mmlu_{qid}" in banned_ids or norm_sha(qtxt) in banned_sha:
                continue
            p_txt = format_mmlu_prompt(qtxt, row.get("options") or [])
            if norm_sha(p_txt) in banned_sha:
                continue
            cat = str(row.get("category") or "other")
            mmlu_by_cat[cat].append({"qid": qid, "cat": cat, "prompt": p_txt})
    cats = sorted(mmlu_by_cat.keys())
    for c in cats:
        rng.shuffle(mmlu_by_cat[c])
    mmlu_picked: list[dict] = []
    idx = 0
    while len(mmlu_picked) < 160 and any(mmlu_by_cat[c] for c in cats):
        c = cats[idx % len(cats)]
        idx += 1
        if mmlu_by_cat[c]:
            mmlu_picked.append(mmlu_by_cat[c].pop())
    rng.shuffle(mmlu_picked)
    n_mmlu_tr = n_mmlu_va = 0
    for item in mmlu_picked:
        sp = "val" if n_mmlu_va < 20 else "train"
        if add_prompt(f"v5_mmlu_{item['qid']}", item["prompt"], sp, 384, f"mmlu:{item['cat']}"):
            if sp == "val":
                n_mmlu_va += 1
            else:
                n_mmlu_tr += 1
    print(f"[build_prose] MMLU-Pro added: train={n_mmlu_tr}, val={n_mmlu_va} across {len(cats)} cats", flush=True)

    # 2. IFEval: fetch all 541 rows, filter strictly against banned hashes/keys
    ifeval_pool: list[dict] = []
    for off in range(0, 541, 100):
        batch = fetch_hf_rows("google/IFEval", "default", "train", off, 100)
        for row in batch:
            key = row.get("key")
            ptxt = str(row.get("prompt") or "")
            if f"ifeval_{key}" in banned_ids or norm_sha(ptxt) in banned_sha:
                continue
            ifeval_pool.append({"key": key, "prompt": ptxt})
    rng.shuffle(ifeval_pool)
    n_if_tr = n_if_va = 0
    for item in ifeval_pool:
        if n_if_tr >= 60 and n_if_va >= 12:
            break
        sp = "val" if n_if_va < 12 else "train"
        # Mix 50% direct prose (effort="off") and 50% thinking prose (effort="high")
        eff = "off" if ((n_if_va if sp == "val" else n_if_tr) % 2 == 0) else "high"
        if add_prompt(f"v5_ifeval_{item['key']}", item["prompt"], sp, 384, f"ifeval:{eff}", effort=eff):
            if sp == "val":
                n_if_va += 1
            else:
                n_if_tr += 1
    print(f"[build_prose] IFEval added: train={n_if_tr}, val={n_if_va}", flush=True)

    # 3. CRUXEval-O: fetch rows 200..600, filter strictly against banned IDs/code hashes
    crux_pool: list[dict] = []
    for off in (200, 350, 500):
        batch = fetch_hf_rows("cruxeval-org/cruxeval", "default", "test", off, 100)
        for row in batch:
            cid = str(row.get("id") or "")
            code = str(row.get("code") or "")
            inp = str(row.get("input") or "")
            if cid in banned_ids or f"crux_{cid}" in banned_ids or norm_sha(code) in banned_sha:
                continue
            ptxt = format_crux_prompt(code, inp)
            if norm_sha(ptxt) in banned_sha:
                continue
            crux_pool.append({"cid": cid, "prompt": ptxt})
    rng.shuffle(crux_pool)
    n_cx_tr = n_cx_va = 0
    for item in crux_pool:
        if n_cx_tr >= 20 and n_cx_va >= 8:
            break
        sp = "val" if n_cx_va < 8 else "train"
        if add_prompt(f"v5_crux_{item['cid']}", item["prompt"], sp, 320, "cruxeval"):
            if sp == "val":
                n_cx_va += 1
            else:
                n_cx_tr += 1
    print(f"[build_prose] CRUXEval added: train={n_cx_tr}, val={n_cx_va}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    n_tr = sum(r["split"] == "train" for r in rows_out)
    n_va = sum(r["split"] == "val" for r in rows_out)
    print(f"[build_prose] WROTE {len(rows_out)} prompts (train={n_tr}, val={n_va}) -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
