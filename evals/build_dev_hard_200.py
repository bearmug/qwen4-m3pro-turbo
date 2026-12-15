#!/usr/bin/env python3
"""Build disjoint 200-task hard dev suite (100 code + 100 math) for Sprint 2 WS1 RL & DEER v2.

Strictly disjoint from frozen evals/public_unseen_v3.json (verified by assertion):
  - 40 HumanEval+ (disjoint from the 30 in public_unseen_v3)
  - 60 LiveCodeBench test6 (disjoint from the 30 in public_unseen_v3)
  - 30 AIME 2024+2025 (the exact 30 NOT in public_unseen_v3)
  - 70 MATH-500 Level 4-5 integer-answer problems

Assigns deterministic train (140: 70 code + 70 math) / val (60: 30 code + 30 math) splits.
Writes evals/dev_hard_200.json and evals/DEV_HARD_MANIFEST.sha256.
"""
import argparse
import gzip
import hashlib
import json
import random
import re
from pathlib import Path

from build_public_unseen_v3 import _decode_lcb_private, _verify_humaneval_canonical

SEED = 20261215
HERE = Path(__file__).resolve().parent
MAX_PLUS_INPUTS = 100


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    pub = json.loads((HERE / "public_unseen_v3.json").read_text(encoding="utf-8"))
    used_he = {t["eval"]["task_id"] for t in pub["tasks"] if t["category"] == "humaneval_plus"}
    used_lcb = {str(t["eval"]["question_id"]) for t in pub["tasks"] if t["category"] == "livecodebench"}
    used_aime = {t["id"] for t in pub["tasks"] if t["category"] == "aime"}

    rng = random.Random(SEED)
    tasks = []

    # 1. 40 disjoint HumanEval+
    with gzip.open(args.src_dir / "HumanEvalPlus.jsonl.gz", "rt", encoding="utf-8") as fh:
        he_rows = [json.loads(line) for line in fh if line.strip()]
    he_rows = [r for r in he_rows if r["task_id"] not in used_he]
    he_rows.sort(key=lambda r: int(r["task_id"].split("/")[1]))
    for idx in sorted(rng.sample(range(len(he_rows)), 40)):
        r = he_rows[idx]
        base_inp = list(r.get("base_input") or [])
        plus_inp = list(r.get("plus_input") or [])
        if len(plus_inp) > MAX_PLUS_INPUTS:
            sub_rng = random.Random(SEED + int(r["task_id"].split("/")[1]))
            plus_inp = [plus_inp[i] for i in sorted(sub_rng.sample(range(len(plus_inp)), MAX_PLUS_INPUTS))]
        all_inp = base_inp + plus_inp
        _verify_humaneval_canonical(r, all_inp)
        prompt = (
            "Complete the following Python function. Return only valid Python code inside a single "
            "```python code block (including any necessary imports and the exact function signature).\n\n"
            f"```python\n{r['prompt'].rstrip()}\n```"
        )
        tasks.append({
            "id": f"dev_he_{r['task_id'].replace('/', '_').lower()}",
            "category": "humaneval_plus",
            "stratum": "humaneval_plus_v0.1.10",
            "reasoning_effort": "high",
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
            "eval": {
                "type": "humaneval_plus",
                "task_id": r["task_id"],
                "prompt": r["prompt"],
                "entry_point": r["entry_point"],
                "canonical_solution": r["canonical_solution"],
                "test": r["test"],
                "atol": float(r.get("atol") or 0.0),
                "inputs": all_inp,
            },
        })

    # 2. 60 disjoint LiveCodeBench test6
    lcb_rows = [
        json.loads(line)
        for line in (args.src_dir / "lcb_test6_compact.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    lcb_valid = []
    for r in sorted(lcb_rows, key=lambda x: str(x["question_id"])):
        if str(r["question_id"]) in used_lcb:
            continue
        pub_tc = json.loads(r["public_test_cases"]) if isinstance(r["public_test_cases"], str) else r["public_test_cases"]
        priv_tc = _decode_lcb_private(r.get("private_test_cases", ""))
        if pub_tc and priv_tc and len(json.dumps(priv_tc)) <= 200000:
            lcb_valid.append((r, pub_tc, priv_tc))
    rng.shuffle(lcb_valid)
    lcb_picked = sorted(lcb_valid[:60], key=lambda x: str(x[0]["question_id"]))
    for r, pub_tc, priv_tc in lcb_picked:
        starter = (r.get("starter_code") or "").strip()
        meta = json.loads(r["metadata"]) if isinstance(r.get("metadata"), str) and r["metadata"].strip() else (r.get("metadata") or {})
        tests = pub_tc + priv_tc[:16]
        if starter:
            prompt = (
                "Solve the following programming problem in Python 3. Implement the required method inside "
                "`class Solution` matching the starter code. Return only the complete Python code inside a single "
                "```python code block.\n\n"
                f"Problem:\n{r['question_content'].strip()}\n\nStarter code:\n```python\n{starter}\n```"
            )
        else:
            prompt = (
                "Solve the following competitive programming problem in Python 3. Read from standard input (stdin) "
                "and write to standard output (stdout). Return only the complete Python code inside a single "
                "```python code block.\n\n"
                f"Problem:\n{r['question_content'].strip()}"
            )
        tasks.append({
            "id": f"dev_lcb_{r['platform']}_{r['difficulty']}_{r['question_id']}",
            "category": "livecodebench",
            "stratum": f"{r['platform']}_{r['difficulty']}",
            "reasoning_effort": "high",
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
            "eval": {
                "type": "livecodebench",
                "question_id": str(r["question_id"]),
                "platform": r["platform"],
                "difficulty": r["difficulty"],
                "starter_code": starter,
                "func_name": meta.get("func_name"),
                "tests": tests,
            },
        })

    # 3. 30 disjoint AIME 2024+2025
    a24 = json.loads((args.src_dir / "aime_2024.json").read_text(encoding="utf-8"))
    a25 = json.loads((args.src_dir / "aime_2025.json").read_text(encoding="utf-8"))
    for r in sorted(a24, key=lambda x: int(x["id"])):
        pub_id = f"aime24_{int(r['id']):02d}"
        if pub_id in used_aime:
            continue
        prompt = (
            "Solve the following math competition problem. The answer is a non-negative integer from 000 to 999. "
            "Put your final integer answer inside \\boxed{}.\n\n"
            f"{r['problem'].strip()}"
        )
        tasks.append({
            "id": f"dev_{pub_id}",
            "category": "aime",
            "stratum": "aime_2024",
            "reasoning_effort": "high",
            "max_tokens": 6144,
            "messages": [{"role": "user", "content": prompt}],
            "eval": {"type": "aime", "year": 2024, "answer": int(str(r["answer"]).strip())},
        })
    for r in sorted(a25, key=lambda x: int(x["problem_idx"])):
        pub_id = f"aime25_{int(r['problem_idx']):02d}"
        if pub_id in used_aime:
            continue
        prompt = (
            "Solve the following math competition problem. The answer is a non-negative integer from 000 to 999. "
            "Put your final integer answer inside \\boxed{}.\n\n"
            f"{r['problem'].strip()}"
        )
        tasks.append({
            "id": f"dev_{pub_id}",
            "category": "aime",
            "stratum": "aime_2025",
            "reasoning_effort": "high",
            "max_tokens": 6144,
            "messages": [{"role": "user", "content": prompt}],
            "eval": {"type": "aime", "year": 2025, "answer": int(str(r["answer"]).strip())},
        })

    # 4. 70 MATH-500 Level 4-5 integer-answer problems
    m500 = [
        json.loads(line)
        for line in (args.src_dir / "math500.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hard_int = [
        r for r in m500
        if int(r.get("level", 0)) >= 4 and re.fullmatch(r"-?\d+", str(r.get("answer", "")).strip())
    ]
    hard_int.sort(key=lambda r: str(r.get("unique_id", r["problem"][:64])))
    for idx in sorted(rng.sample(range(len(hard_int)), 70)):
        r = hard_int[idx]
        ans = int(str(r["answer"]).strip())
        uid = re.sub(r"[^a-zA-Z0-9_]+", "_", str(r.get("unique_id", f"idx_{idx}"))).strip("_").lower()
        prompt = (
            "Solve the following math problem. The final answer is an integer. "
            "Put your final integer answer inside \\boxed{}.\n\n"
            f"{r['problem'].strip()}"
        )
        tasks.append({
            "id": f"dev_math500_{uid}",
            "category": "math500",
            "stratum": f"level_{r['level']}_{r.get('subject', 'math').lower().replace(' ', '_')}",
            "reasoning_effort": "high",
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
            "eval": {"type": "aime", "year": 0, "level": int(r["level"]), "answer": ans},
        })

    # Assign deterministic train (140) / val (60) splits balanced by category
    val_quotas = {"humaneval_plus": 15, "livecodebench": 15, "aime": 10, "math500": 20}
    for cat, q in val_quotas.items():
        idxs = [i for i, t in enumerate(tasks) if t["category"] == cat]
        val_set = set(rng.sample(idxs, q))
        for i in idxs:
            tasks[i]["split"] = "val" if i in val_set else "train"

    # Strict disjointness verification against frozen public_unseen_v3.json
    assert len(tasks) == 200, f"expected 200 tasks, got {len(tasks)}"
    assert not ({t["eval"]["task_id"] for t in tasks if t["category"] == "humaneval_plus"} & used_he)
    assert not ({str(t["eval"]["question_id"]) for t in tasks if t["category"] == "livecodebench"} & used_lcb)
    assert not ({t["id"].removeprefix("dev_") for t in tasks if t["category"] == "aime"} & used_aime)

    payload = {
        "name": "dev_hard_200",
        "seed": SEED,
        "n_tasks": len(tasks),
        "splits": {
            "train": sum(1 for t in tasks if t["split"] == "train"),
            "val": sum(1 for t in tasks if t["split"] == "val"),
        },
        "categories": {
            cat: sum(1 for t in tasks if t["category"] == cat)
            for cat in ("humaneval_plus", "livecodebench", "aime", "math500")
        },
        "tasks": tasks,
    }
    suite_bytes = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    out_path = args.out_dir / "dev_hard_200.json"
    out_path.write_bytes(suite_bytes)
    sha = hashlib.sha256(suite_bytes).hexdigest()
    (args.out_dir / "DEV_HARD_MANIFEST.sha256").write_text(f"{sha}  dev_hard_200.json\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(suite_bytes)/1024:.1f} KiB, {len(tasks)} tasks, splits={payload['splits']}, cats={payload['categories']}) sha256={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
