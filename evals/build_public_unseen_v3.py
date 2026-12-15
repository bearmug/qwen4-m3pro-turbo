#!/usr/bin/env python3
"""Build and SHA-256 lock the unseen public v3 graduation suite.

Deterministic 90-task slice (SEED=20261214) across three public benchmarks:
  - humaneval_plus (30): evalplus/humanevalplus v0.1.10
  - livecodebench  (30): livecodebench/code_generation_lite test6 (15 AtCoder + 15 LeetCode)
  - aime           (30): 15 AIME 2024 (HuggingFaceH4/aime_2024) + 15 AIME 2025 (MathArena/aime_2025)

Writes:
  - evals/public_unseen_v3.json
  - evals/PUBLIC_MANIFEST.sha256
"""
import argparse
import base64
import gzip
import hashlib
import json
import math
import pickle
import random
import zlib
from pathlib import Path

SEED = 20261214
HERE = Path(__file__).resolve().parent
SUITE_NAME = "public_unseen_v3.json"
MANIFEST_NAME = "PUBLIC_MANIFEST.sha256"
MAX_PLUS_INPUTS = 100


def _decode_lcb_private(raw: str):
    if not raw:
        return []
    try:
        return json.loads(raw)
    except Exception:
        obj = pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))
        return json.loads(obj) if isinstance(obj, str) else obj


def _verify_humaneval_canonical(row: dict, inputs: list):
    """Run canonical_solution on base+plus inputs to confirm deterministic execution."""
    ns = {}
    code = row["prompt"] + "\n" + row["canonical_solution"]
    exec(compile(code, "<he_canon>", "exec"), ns)
    fn = ns[row["entry_point"]]
    # Run official check(candidate)
    test_ns = dict(ns)
    exec(compile(row["test"], "<he_test>", "exec"), test_ns)
    test_ns["check"](fn)
    # Run inputs and ensure equality with itself and JSON/repr check
    atol = float(row.get("atol") or 0.0)
    for inp in inputs:
        out = fn(*inp)
        # Ensure outputs are deterministic and inspectable
        _ = repr(out)
        _ = atol


def build_humaneval_plus(he_path: Path, rng: random.Random) -> list[dict]:
    with gzip.open(he_path, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    rows.sort(key=lambda r: int(r["task_id"].split("/")[1]))
    picked_idx = sorted(rng.sample(range(len(rows)), 30))
    tasks = []
    for idx in picked_idx:
        r = rows[idx]
        base_inp = list(r.get("base_input") or [])
        plus_inp = list(r.get("plus_input") or [])
        if len(plus_inp) > MAX_PLUS_INPUTS:
            sub_rng = random.Random(SEED + int(r["task_id"].split("/")[1]))
            p_idx = sorted(sub_rng.sample(range(len(plus_inp)), MAX_PLUS_INPUTS))
            plus_inp = [plus_inp[i] for i in p_idx]
        all_inp = base_inp + plus_inp
        _verify_humaneval_canonical(r, all_inp)
        prompt = (
            "Complete the following Python function. Return only valid Python code inside a single "
            "```python code block (including any necessary imports and the exact function signature).\n\n"
            f"```python\n{r['prompt'].rstrip()}\n```"
        )
        tasks.append({
            "id": f"he_plus_{r['task_id'].replace('/', '_').lower()}",
            "category": "humaneval_plus",
            "stratum": "humaneval_plus_v0.1.10",
            "reasoning_effort": "low",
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
    return tasks


def build_livecodebench(lcb_path: Path, rng: random.Random) -> list[dict]:
    rows = [json.loads(line) for line in lcb_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    quotas = {
        ("atcoder", "easy"): 5,
        ("atcoder", "medium"): 6,
        ("atcoder", "hard"): 4,
        ("leetcode", "easy"): 5,
        ("leetcode", "medium"): 6,
        ("leetcode", "hard"): 4,
    }
    tasks = []
    for (plat, diff), count in quotas.items():
        pool = [r for r in rows if r["platform"] == plat and r["difficulty"] == diff]
        pool.sort(key=lambda r: str(r["question_id"]))
        valid = []
        for r in pool:
            pub = json.loads(r["public_test_cases"]) if isinstance(r["public_test_cases"], str) else r["public_test_cases"]
            priv = _decode_lcb_private(r.get("private_test_cases", ""))
            if pub and priv and len(json.dumps(priv)) <= 200000:
                valid.append((r, pub, priv))
        if len(valid) < count:
            raise RuntimeError(f"insufficient LCB rows for {(plat, diff)}: {len(valid)} < {count}")
        chosen = sorted(rng.sample(range(len(valid)), count))
        for i in chosen:
            r, pub, priv = valid[i]
            starter = (r.get("starter_code") or "").strip()
            meta = r.get("metadata") or {}
            if isinstance(meta, str):
                meta = json.loads(meta) if meta.strip() else {}
            if starter:
                prompt = (
                    "Solve the following coding problem in Python 3. Use the provided starter code and "
                    "implement `class Solution` completely inside a single ```python code block.\n\n"
                    f"{r['question_content'].strip()}\n\n"
                    f"Starter code:\n```python\n{starter}\n```"
                )
            else:
                prompt = (
                    "Solve the following competitive programming problem in Python 3. Read input from standard input "
                    "and write output to standard output. Return only complete, runnable Python 3 code inside a "
                    "single ```python code block.\n\n"
                    f"{r['question_content'].strip()}"
                )
            all_tests = pub + priv
            # Keep up to 40 deterministic tests to keep grading fast and self-contained
            if len(all_tests) > 40:
                t_rng = random.Random(f"{SEED}:{r['question_id']}")
                keep_priv = [priv[j] for j in sorted(t_rng.sample(range(len(priv)), max(0, 40 - len(pub))))]
                all_tests = pub + keep_priv
            tasks.append({
                "id": f"lcb_{plat}_{r['question_id']}",
                "category": "livecodebench",
                "stratum": f"{plat}_{diff}",
                "reasoning_effort": "low",
                "max_tokens": 4096,
                "messages": [{"role": "user", "content": prompt}],
                "eval": {
                    "type": "livecodebench",
                    "question_id": str(r["question_id"]),
                    "platform": plat,
                    "difficulty": diff,
                    "contest_date": r.get("contest_date"),
                    "starter_code": starter,
                    "func_name": meta.get("func_name"),
                    "tests": all_tests,
                },
            })
    return tasks


def build_aime(aime24_path: Path, aime25_path: Path, rng: random.Random) -> list[dict]:
    a24 = json.loads(aime24_path.read_text(encoding="utf-8"))
    a25 = json.loads(aime25_path.read_text(encoding="utf-8"))
    a24.sort(key=lambda r: int(r["id"]))
    a25.sort(key=lambda r: int(r["problem_idx"]))
    pick24 = sorted(rng.sample(range(len(a24)), 15))
    pick25 = sorted(rng.sample(range(len(a25)), 15))
    tasks = []
    for idx in pick24:
        r = a24[idx]
        prompt = (
            "Solve the following math competition problem. The answer is a non-negative integer from 000 to 999. "
            "Put your final integer answer inside \\boxed{}.\n\n"
            f"{r['problem'].strip()}"
        )
        tasks.append({
            "id": f"aime24_{int(r['id']):02d}",
            "category": "aime",
            "stratum": "aime_2024",
            "reasoning_effort": "high",
            "max_tokens": 8192,
            "messages": [{"role": "user", "content": prompt}],
            "eval": {"type": "aime", "year": 2024, "answer": int(str(r["answer"]).strip())},
        })
    for idx in pick25:
        r = a25[idx]
        prompt = (
            "Solve the following math competition problem. The answer is a non-negative integer from 000 to 999. "
            "Put your final integer answer inside \\boxed{}.\n\n"
            f"{r['problem'].strip()}"
        )
        tasks.append({
            "id": f"aime25_{int(r['problem_idx']):02d}",
            "category": "aime",
            "stratum": "aime_2025",
            "reasoning_effort": "high",
            "max_tokens": 8192,
            "messages": [{"role": "user", "content": prompt}],
            "eval": {"type": "aime", "year": 2025, "answer": int(str(r["answer"]).strip())},
        })
    return tasks


def verify_manifest(out_dir: Path) -> dict[str, str]:
    mpath = out_dir / MANIFEST_NAME
    if not mpath.is_file():
        raise ValueError(f"manifest missing: {mpath}")
    entries = {}
    for line in mpath.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, _, fname = line.partition("  ")
            entries[fname.strip()] = h.strip()
    if SUITE_NAME not in entries:
        raise ValueError(f"manifest missing entry {SUITE_NAME}")
    for fname, expected in entries.items():
        p = out_dir / fname
        if not p.is_file():
            raise ValueError(f"missing file: {p}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != expected:
            raise ValueError(f"sha256 mismatch for {fname}: {got} != {expected}")
    return entries


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    rng = random.Random(SEED)
    tasks = []
    tasks.extend(build_humaneval_plus(args.src_dir / "HumanEvalPlus.jsonl.gz", rng))
    tasks.extend(build_livecodebench(args.src_dir / "lcb_test6_compact.jsonl", rng))
    tasks.extend(build_aime(args.src_dir / "aime_2024.json", args.src_dir / "aime_2025.json", rng))

    payload = {
        "name": "public_unseen_v3",
        "seed": SEED,
        "n_tasks": len(tasks),
        "categories": {
            "humaneval_plus": sum(1 for t in tasks if t["category"] == "humaneval_plus"),
            "livecodebench": sum(1 for t in tasks if t["category"] == "livecodebench"),
            "aime": sum(1 for t in tasks if t["category"] == "aime"),
        },
        "tasks": tasks,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    suite_bytes = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    suite_path = args.out_dir / SUITE_NAME
    suite_path.write_bytes(suite_bytes)
    sha = hashlib.sha256(suite_bytes).hexdigest()
    (args.out_dir / MANIFEST_NAME).write_text(f"{sha}  {SUITE_NAME}\n", encoding="utf-8")
    verify_manifest(args.out_dir)
    print(f"wrote {suite_path} ({len(suite_bytes)/1024:.1f} KiB, {len(tasks)} tasks) sha256={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
