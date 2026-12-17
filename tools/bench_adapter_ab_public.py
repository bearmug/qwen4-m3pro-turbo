#!/usr/bin/env python3
"""Paired A/B benchmark: Stock oQ3e (adapters OFF) vs v4.0.0 (GDN Q5 + LoRA ON) on unseen public suites.

Tests 180 deterministic tasks across 3 ungated public benchmarks:
  - GPQA-Diamond (60 PhD science reasoning MCQ from fingertap/GPQA-Diamond)
  - MMLU-Pro     (60 broad knowledge 10-choice MCQ across diverse categories from TIGER-Lab/MMLU-Pro)
  - IFEval       (60 verifiable instruction-following tasks from google/IFEval)

Strictly separate from evals/public_unseen_v3.json.
"""
import argparse
import json
import math
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "artifacts/public_adapter_ab_180.json"

SUPPORTED_IFEVAL = {
    "punctuation:no_comma",
    "length_constraints:number_words",
    "length_constraints:number_paragraphs",
    "length_constraints:number_sentences",
    "detectable_format:number_bullet_lists",
    "detectable_format:number_highlighted_sections",
    "detectable_format:title",
    "detectable_format:json_format",
    "keywords:existence",
    "keywords:forbidden_words",
    "keywords:frequency",
    "keywords:letter_frequency",
    "change_case:english_capital",
    "change_case:english_lowercase",
    "change_case:capital_word_frequency",
    "startend:end_checker",
    "startend:quotation",
    "detectable_content:postscript",
    "detectable_content:number_placeholders",
}


def _fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    )
    data = json.loads(urllib.request.urlopen(url, timeout=20).read().decode("utf-8"))
    return [r["row"] for r in data.get("rows", [])]


def build_suite(cache_path: Path, n_each: int = 60, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    tasks: list[dict] = []

    # 1. GPQA-Diamond (fetch all 198 in two 100-row calls, sample n_each)
    gpqa_rows = _fetch_rows("fingertap/GPQA-Diamond", "default", "test", 0, 100) + _fetch_rows(
        "fingertap/GPQA-Diamond", "default", "test", 100, 98
    )
    gpqa_idx = list(range(len(gpqa_rows)))
    rng.shuffle(gpqa_idx)
    for i in sorted(gpqa_idx[:n_each]):
        r = gpqa_rows[i]
        prompt = (
            "Answer the following multiple-choice science question. "
            "End your response with `Final Answer: X` where X is a single capital letter (A, B, C, or D).\n\n"
            + r["question"].strip()
        )
        tasks.append({
            "id": f"gpqa_{i:03d}",
            "suite": "gpqa_diamond",
            "category": "science",
            "prompt": prompt,
            "answer": str(r["answer"]).strip().upper(),
            "max_tokens": 4096,
            "reasoning_effort": "low",
        })

    # 2. MMLU-Pro (fetch strided slices across the 12,032 test rows to cover all 14 domains)
    mmlu_pool = []
    for off in range(0, 11800, 900):
        mmlu_pool.extend(_fetch_rows("TIGER-Lab/MMLU-Pro", "default", "test", off, 40))
    by_cat: dict[str, list[dict]] = {}
    for r in mmlu_pool:
        by_cat.setdefault(r.get("category", "other"), []).append(r)
    for c in by_cat:
        rng.shuffle(by_cat[c])
    cats = sorted(by_cat.keys())
    picked_mmlu = []
    ci = 0
    while len(picked_mmlu) < n_each and any(by_cat[c] for c in cats):
        c = cats[ci % len(cats)]
        if by_cat[c]:
            picked_mmlu.append(by_cat[c].pop())
        ci += 1
    letters = "ABCDEFGHIJ"
    for r in picked_mmlu:
        opts = "\n".join(f"{letters[j]}) {opt}" for j, opt in enumerate(r["options"]))
        max_l = letters[len(r["options"]) - 1]
        prompt = (
            f"Answer the following multiple-choice question. "
            f"End your response with `Final Answer: X` where X is a single capital letter (A-{max_l}).\n\n"
            f"{r['question'].strip()}\n\n{opts}"
        )
        tasks.append({
            "id": f"mmlu_pro_{r['question_id']}",
            "suite": "mmlu_pro",
            "category": r.get("category", "other"),
            "prompt": prompt,
            "answer": str(r["answer"]).strip().upper(),
            "max_tokens": 2048,
            "reasoning_effort": "low",
        })

    # 3. IFEval (fetch 300 rows, keep those where ALL constraints are in SUPPORTED_IFEVAL)
    ifeval_rows = []
    for off in (0, 100, 200):
        ifeval_rows.extend(_fetch_rows("google/IFEval", "default", "train", off, 100))
    valid_if = [
        r for r in ifeval_rows
        if r.get("instruction_id_list")
        and all(iid in SUPPORTED_IFEVAL for iid in r["instruction_id_list"])
    ]
    rng.shuffle(valid_if)
    for r in valid_if[:n_each]:
        tasks.append({
            "id": f"ifeval_{r['key']}",
            "suite": "ifeval",
            "category": "instruction_following",
            "prompt": r["prompt"],
            "instruction_id_list": r["instruction_id_list"],
            "kwargs": r["kwargs"],
            "max_tokens": 2048,
            "reasoning_effort": "low",
        })

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"seed": seed, "n": len(tasks), "tasks": tasks}, indent=2) + "\n", encoding="utf-8")
    print(f"Built {len(tasks)} tasks -> {cache_path}")
    return tasks


def strip_think(text: str) -> str:
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def grade_mcq(visible: str, expected: str) -> tuple[bool, str]:
    # Prefer explicit "Final Answer: X" or "\boxed{X}" or "Answer: X"
    for pat in [
        r"(?i)final\s+answer\s*[:\-]\s*\**\(?\s*([A-J])\s*\)?\**",
        r"\\boxed\{\s*([A-J])\s*\}",
        r"(?i)(?:the\s+)?(?:correct\s+)?answer\s+is\s*[:\-]?\s*\**\(?\s*([A-J])\s*\)?\**",
        r"(?m)^\s*\**([A-J])\**[\)\.\s]*$",
    ]:
        ms = re.findall(pat, visible)
        if ms:
            got = ms[-1].upper()
            return (got == expected), (f"ok:{got}" if got == expected else f"wrong:{got}!={expected}")
    # Fallback: last standalone capital letter A-J near end
    tail = visible[-120:]
    ms = re.findall(r"\b([A-J])\b", tail)
    if ms:
        got = ms[-1].upper()
        return (got == expected), (f"ok_tail:{got}" if got == expected else f"wrong_tail:{got}!={expected}")
    return False, "no_choice_extracted"


def _check_relation(val: int, target: int, rel: str) -> bool:
    rel = (rel or "at least").lower()
    if "at least" in rel:
        return val >= target
    if "less than" in rel:
        return val < target
    if "at most" in rel:
        return val <= target
    return val == target


def _check_ifeval_one(visible: str, iid: str, kw: dict) -> bool:
    kw = kw or {}
    if iid == "punctuation:no_comma":
        return "," not in visible
    if iid == "length_constraints:number_words":
        words = re.findall(r"\b\w+\b", visible)
        return _check_relation(len(words), int(kw.get("num_words", 0)), kw.get("relation", "at least"))
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\n", visible.strip()) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 0))
    if iid == "length_constraints:number_sentences":
        sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", visible.strip()) if s.strip()]
        return _check_relation(len(sents), int(kw.get("num_sentences", 0)), kw.get("relation", "at least"))
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-|•)\s+\S", visible)
        return len(bullets) == int(kw.get("num_bullets", 0))
    if iid == "detectable_format:number_highlighted_sections":
        hls = re.findall(r"\*[^*\n]+\*", visible)
        return len(hls) >= int(kw.get("num_highlights", 0))
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^>\n]+>>", visible))
    if iid == "detectable_format:json_format":
        cand = visible.strip()
        fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", cand, re.S | re.I)
        if fenced:
            cand = fenced[-1].strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False
    if iid == "keywords:existence":
        low = visible.lower()
        return all(str(w).lower() in low for w in (kw.get("keywords") or []))
    if iid == "keywords:forbidden_words":
        low = visible.lower()
        return all(str(w).lower() not in low for w in (kw.get("forbidden_words") or []))
    if iid == "keywords:frequency":
        w = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(w)}\b", visible.lower())) if w else 0
        return _check_relation(cnt, int(kw.get("frequency", 0)), kw.get("relation", "at least"))
    if iid == "keywords:letter_frequency":
        ch = str(kw.get("letter", "")).lower()
        cnt = visible.lower().count(ch) if ch else 0
        return _check_relation(cnt, int(kw.get("let_frequency", 0)), kw.get("let_relation", "at least"))
    if iid == "change_case:english_capital":
        letters = [c for c in visible if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)
    if iid == "change_case:english_lowercase":
        letters = [c for c in visible if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)
    if iid == "change_case:capital_word_frequency":
        caps = [w for w in re.findall(r"\b[A-Za-z]{2,}\b", visible) if w.isupper()]
        return _check_relation(len(caps), int(kw.get("capital_frequency", 0)), kw.get("capital_relation", "at least"))
    if iid == "startend:end_checker":
        ep = str(kw.get("end_phrase", "")).strip()
        return visible.rstrip().rstrip('"').rstrip("'").endswith(ep)
    if iid == "startend:quotation":
        s = visible.strip()
        return len(s) >= 2 and s[0] == '"' and s[-1] == '"'
    if iid == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).strip()
        return marker.lower() in visible.lower()
    if iid == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\]\n]+\]", visible)
        return len(phs) >= int(kw.get("num_placeholders", 0))
    return False


def grade_ifeval(visible: str, iids: list[str], kwargs_list: list[dict]) -> tuple[bool, str]:
    failed = []
    for iid, kw in zip(iids, kwargs_list):
        if not _check_ifeval_one(visible, iid, kw):
            failed.append(iid)
    return (len(failed) == 0), ("ok" if not failed else "failed:" + ",".join(failed))


def run_eval(
    url: str,
    model_id: str,
    tasks: list[dict],
    out_path: Path,
    think_budget_reserve: int = 0,
    think_loop_min_tokens: int = 0,
    think_loop_repeat_12gram: int = 0,
) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, t in enumerate(tasks, 1):
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": t["prompt"]}],
                "max_tokens": t["max_tokens"],
                "temperature": 0.0,
                "reasoning_effort": t["reasoning_effort"],
                "stream": False,
            }
            if think_budget_reserve > 0:
                payload["think_budget_reserve"] = think_budget_reserve
            if think_loop_min_tokens > 0 and think_loop_repeat_12gram > 1:
                payload["think_loop_min_tokens"] = think_loop_min_tokens
                payload["think_loop_repeat_12gram"] = think_loop_repeat_12gram
            t0 = time.perf_counter()
            req = urllib.request.Request(
                url.rstrip("/") + "/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-oMLX-Cache-Store": "off"},
            )
            try:
                with urllib.request.urlopen(req, timeout=240.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                dt = time.perf_counter() - t0
                ch = (data.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                content = msg.get("content") or ""
                fr = ch.get("finish_reason") or "unknown"
                u = data.get("usage") or {}
                visible = strip_think(content)
                if fr != "stop" and t["suite"] == "ifeval":
                    passed, reason = False, f"non_stop:{fr}"
                elif t["suite"] in ("gpqa_diamond", "mmlu_pro"):
                    passed, reason = grade_mcq(visible, t["answer"])
                else:
                    passed, reason = grade_ifeval(visible, t["instruction_id_list"], t["kwargs"])
            except Exception as exc:
                dt = time.perf_counter() - t0
                fr, u, content = "error", {}, ""
                passed, reason = False, f"err:{exc}"

            det = u.get("completion_tokens_details") or {}
            prop, acc = u.get("mtp_drafts_proposed"), u.get("mtp_drafts_accepted")
            row = {
                "event": "case",
                "id": t["id"],
                "suite": t["suite"],
                "category": t["category"],
                "pass": bool(passed),
                "reason": reason,
                "finish_reason": fr,
                "completion_tokens": int(u.get("completion_tokens", 0) or 0),
                "reasoning_tokens": int(det.get("reasoning_tokens", 0) or 0),
                "wall_s": round(dt, 4),
                "decode_tok_s": u.get("generation_tokens_per_second"),
                "mtp_accept": (acc / prop) if prop else None,
                "think_budget_forced": bool(u.get("think_budget_forced", False)),
            }
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(
                f"[{idx:3d}/{len(tasks)}] {row['id']:16s} {'PASS' if passed else 'FAIL'} ({reason[:32]}) "
                f"th={row['reasoning_tokens']:4d} tok={row['completion_tokens']:4d} wall={dt:5.1f}s",
                flush=True,
            )

        by_suite = {}
        for r in rows:
            s = by_suite.setdefault(r["suite"], {"n": 0, "passed": 0, "wall_s": 0.0, "think": 0, "decs": []})
            s["n"] += 1
            s["passed"] += int(r["pass"])
            s["wall_s"] += r["wall_s"]
            s["think"] += r["reasoning_tokens"]
            if r["decode_tok_s"]:
                s["decs"].append(r["decode_tok_s"])
        for s in by_suite.values():
            s["wall_s"] = round(s["wall_s"], 2)
            s["med_dec"] = round(statistics.median(s["decs"]), 2) if s["decs"] else None
            del s["decs"]
        summ = {
            "event": "summary",
            "n": len(rows),
            "passed": sum(int(r["pass"]) for r in rows),
            "total_wall_s": round(sum(r["wall_s"] for r in rows), 2),
            "total_reasoning_tokens": sum(r["reasoning_tokens"] for r in rows),
            "by_suite": by_suite,
        }
        fh.write(json.dumps(summ) + "\n")
    print("\nSUMMARY:", json.dumps(summ, indent=2))
    return summ


def compare(a_path: Path, b_path: Path) -> None:
    def load(p):
        return {r["id"]: r for r in map(json.loads, p.read_text().splitlines()) if r.get("event") == "case"}
    a, b = load(a_path), load(b_path)
    common = sorted(set(a) & set(b))
    print(f"Paired comparison (n={len(common)}): A={a_path.name} vs B={b_path.name}")
    for suite in ("gpqa_diamond", "mmlu_pro", "ifeval", "OVERALL"):
        ids = common if suite == "OVERALL" else [i for i in common if a[i]["suite"] == suite]
        if not ids:
            continue
        pa = sum(int(a[i]["pass"]) for i in ids)
        pb = sum(int(b[i]["pass"]) for i in ids)
        wins = sum(int(b[i]["pass"] and not a[i]["pass"]) for i in ids)
        losses = sum(int(not b[i]["pass"] and a[i]["pass"]) for i in ids)
        wa = sum(a[i]["wall_s"] for i in ids)
        wb = sum(b[i]["wall_s"] for i in ids)
        ta = sum(a[i]["reasoning_tokens"] for i in ids)
        tb = sum(b[i]["reasoning_tokens"] for i in ids)
        # Exact two-sided McNemar p-value
        k = wins + losses
        if k > 0:
            lo = min(wins, losses)
            pval = min(1.0, 2.0 * sum(math.comb(k, j) for j in range(lo + 1)) / (2 ** k))
        else:
            pval = 1.0
        print(
            f"  {suite:14s}: A={pa:3d}/{len(ids):3d} ({100*pa/len(ids):5.1f}%) -> B={pb:3d}/{len(ids):3d} ({100*pb/len(ids):5.1f}%) "
            f"| +{wins}/-{losses} (p={pval:.3f}) | wall {wa:6.1f}s -> {wb:6.1f}s ({wa/wb:.2f}x) | think {ta} -> {tb}"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--n-each", type=int, default=60)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model-id", default="qwen4-35b-a3b-turbo")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--suite-filter", choices=["gpqa_diamond", "mmlu_pro", "ifeval"], default=None)
    ap.add_argument("--think-budget-reserve", type=int, default=0)
    ap.add_argument("--think-loop-min-tokens", type=int, default=0)
    ap.add_argument("--think-loop-repeat-12gram", type=int, default=0)
    ap.add_argument("--compare", nargs=2, type=Path)
    args = ap.parse_args()

    if args.compare:
        compare(args.compare[0], args.compare[1])
        return 0
    if not args.cache.exists():
        tasks = build_suite(args.cache, n_each=args.n_each)
    else:
        tasks = json.loads(args.cache.read_text(encoding="utf-8"))["tasks"]
    if args.suite_filter:
        tasks = [t for t in tasks if t["suite"] == args.suite_filter]
    if args.build_only:
        return 0
    if not args.out:
        raise SystemExit("--out required")
    run_eval(
        args.url,
        args.model_id,
        tasks,
        args.out,
        think_budget_reserve=args.think_budget_reserve,
        think_loop_min_tokens=args.think_loop_min_tokens,
        think_loop_repeat_12gram=args.think_loop_repeat_12gram,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
