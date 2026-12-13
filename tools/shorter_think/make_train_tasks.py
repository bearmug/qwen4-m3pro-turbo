#!/usr/bin/env python3
"""Generate 160 fresh oracle-verified training tasks for the shorter-thinking LoRA.

Reuses the generators + graders of evals/build_phase2_eval.py but with a different seed (20261212 vs 20261210),
fresh ``train_*`` ids, a compact longctx size ladder, and hard zero-overlap assertions (ids + prompt hashes)
against the sealed holdout (qwen4_holdout_v1.json) and evals/phase2_release_240.json.
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "evals"))
import build_phase2_eval as B  # noqa: E402

SEED = 20261212
RELEASE_PATH = ROOT / "evals" / "phase2_release_240.json"
HOLDOUT_PATH = B.HOLDOUT_PATH
COUNTS = {"code_exec": 36, "code_trace": 36, "structured_reasoning": 36, "tool_calling": 32, "longctx_extract": 20}
# compact longctx contexts (estimated tokens ~350..700) so prompt+response fits in <=1024 tokens
TRAIN_LONG_SIZES = [380, 440, 500, 560, 620, 660]
LONG_MIN_EST, LONG_MAX_EST = 350, 700


def _sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fingerprints_of_tasks(tasks):
    """(ids, hashes): full-prompt hash + hash of every user message (system prompts are shared boilerplate)."""
    ids, hashes = set(), set()
    for t in tasks:
        ids.add(t["id"])
        hashes.add(B.prompt_hash(t["messages"]))
        for m in t["messages"]:
            if m.get("role") == "user":
                hashes.add(_sha(m["content"]))
    return ids, hashes


def reference_fingerprints(holdout_path=HOLDOUT_PATH, release_path=RELEASE_PATH):
    h_ids, h_hashes = B.holdout_fingerprints(holdout_path)
    rel = json.loads(Path(release_path).read_text(encoding="utf-8"))["tasks"]
    r_ids, r_hashes = fingerprints_of_tasks(rel)
    return h_ids | r_ids, h_hashes | r_hashes


def task_overlaps(task, ref_ids, ref_hashes, check_id=True):
    if check_id and task["id"] in ref_ids:
        return True
    if B.prompt_hash(task["messages"]) in ref_hashes:
        return True
    return any(m.get("role") == "user" and _sha(m["content"]) in ref_hashes for m in task["messages"])


def assert_no_overlap(tasks, holdout_path=HOLDOUT_PATH, release_path=RELEASE_PATH):
    ref_ids, ref_hashes = reference_fingerprints(holdout_path, release_path)
    for t in tasks:
        assert t["id"] not in ref_ids, f"id overlap: {t['id']}"
        assert B.prompt_hash(t["messages"]) not in ref_hashes, f"prompt overlap: {t['id']}"
        for m in t["messages"]:
            if m.get("role") == "user":
                assert _sha(m["content"]) not in ref_hashes, f"user-message overlap: {t['id']}"


def _gen_pool():
    """Run the eval generators under SEED=20261212 and the compact longctx ladder (restored afterwards)."""
    old_seed, old_sizes = B.SEED, B.LONG_SIZES
    B.SEED, B.LONG_SIZES = SEED, TRAIN_LONG_SIZES
    try:
        return {
            "code_exec": B.gen_code_exec(),
            "code_trace": B.gen_code_trace(),
            "structured_reasoning": B.gen_reasoning(),
            "tool_calling": B.gen_tool_calling(),
            "longctx_extract": B.gen_longctx(),
        }
    finally:
        B.SEED, B.LONG_SIZES = old_seed, old_sizes


def generate(holdout_path=HOLDOUT_PATH, release_path=RELEASE_PATH):
    ref_ids, ref_hashes = reference_fingerprints(holdout_path, release_path)
    pool = _gen_pool()
    rng = random.Random(SEED)
    out, seen = [], set()
    for cat in B.CATEGORIES:
        cands = []
        for t in pool[cat]:
            ph = B.prompt_hash(t["messages"])
            if ph in seen or task_overlaps(t, ref_ids, ref_hashes, check_id=False):
                continue
            if cat == "longctx_extract" and not (LONG_MIN_EST <= t["est_tokens"] <= LONG_MAX_EST):
                continue
            cands.append(t)
        n = COUNTS[cat]
        if len(cands) < n:
            raise RuntimeError(f"{cat}: only {len(cands)} non-overlapping candidates, need {n}")
        picked = [cands[i] for i in sorted(rng.sample(range(len(cands)), n))]
        for i, t in enumerate(picked):
            t = dict(t)
            t["source_id"] = t["id"]
            t["id"] = f"train_{cat}_{i:03d}"
            seen.add(B.prompt_hash(t["messages"]))
            out.append(t)
    assert len(out) == sum(COUNTS.values()) == 160
    assert len({t["id"] for t in out}) == 160
    assert len({B.prompt_hash(t["messages"]) for t in out}) == 160
    assert_no_overlap(out, holdout_path, release_path)
    return out


def dumps(tasks):
    obj = {"suite": "shorter_think_train_160", "seed": SEED, "n_tasks": len(tasks), "tasks": tasks}
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def grade_references(tasks):
    fails = []
    for t in tasks:
        content, calls, fr = B.reference_response(t)
        ok, reason = B.grade_task(t, content, calls, fr)
        if not ok:
            fails.append((t["id"], reason))
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--self-test", action="store_true", help="verify determinism, zero overlap and reference solutions")
    args = ap.parse_args(argv)
    tasks = generate()
    data = dumps(tasks)
    if args.self_test:
        assert data == dumps(generate()), "generator is not deterministic"
        fails = grade_references(tasks)
        print(f"reference solutions pass: {len(tasks) - len(fails)}/{len(tasks)}")
        for f in fails[:10]:
            print("  FAIL", f)
        if fails:
            return 1
        print("SELF-TEST PASSED")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    cats = {c: sum(1 for t in tasks if t["category"] == c) for c in B.CATEGORIES}
    print(f"wrote {len(tasks)} tasks to {args.out} {cats} sha256={hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
