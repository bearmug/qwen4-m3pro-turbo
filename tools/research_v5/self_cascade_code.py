#!/usr/bin/env python3
"""Strictly fail-closed, prompt-only public-example verifier and Self-Cascade audit.

FIREWALL GUARANTEE:
  `verify_candidate_prompt_only(user_prompt, candidate_text, timeout_s)` receives ONLY
  the raw user prompt string and raw candidate response string. It NEVER accesses
  task["eval"], hidden test cases, canonical solutions, or difficulty metadata.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def extract_python_code(text: str) -> str:
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    return blocks[-1].strip() if blocks else text.strip()


def _normalize_py_literals(s: str) -> str:
    s = re.sub(r"\btrue\b", "True", s)
    s = re.sub(r"\bfalse\b", "False", s)
    s = re.sub(r"\bnull\b", "None", s)
    return s


def _clean_expected_str(s: str) -> str:
    s = s.strip()
    # Strip trailing inline comment like "# explanation" unless inside quotes
    if "#" in s and not (s.startswith(("'", '"')) and s.endswith(("'", '"'))):
        s = s.split("#", 1)[0].strip()
    return _normalize_py_literals(s)


def _parse_he_examples(starter_block: str, entry: str) -> list[tuple[str, str]]:
    """Parse public examples from a HumanEval docstring (>>>, ==>, =>, ==, ->)."""
    examples: list[tuple[str, str]] = []
    lines = starter_block.splitlines()

    # 1. Standard doctest >>> expr \n expected
    i = 0
    while i < len(lines):
        m = re.match(r"^\s*>>>\s*(.+?)\s*$", lines[i])
        if m and i + 1 < len(lines):
            expr = m.group(1).strip()
            exp_lines = []
            i += 1
            while i < len(lines):
                s = lines[i].strip()
                if not s or s.startswith(">>>") or s.startswith('"""') or s.startswith("'''"):
                    break
                exp_lines.append(s)
                i += 1
            if exp_lines:
                exp = _clean_expected_str(" ".join(exp_lines))
                try:
                    ast.parse(expr, mode="eval")
                    ast.literal_eval(exp)
                    examples.append((expr, exp))
                except Exception:
                    pass
            continue
        i += 1
    if examples:
        return examples

    # 2. Inline forms: func(...) ==>|=>|==|->|➞|returns|should return|= exp
    pat = re.compile(
        rf"(?m)^\s*(?:assert\s+)?({re.escape(entry)}\s*\([^\n]*?\))\s*(?:==>|=>|==|->|➞|should\s+return|returns|=)\s*([^\n]+?)\s*$"
    )
    for m in pat.finditer(starter_block):
        expr = m.group(1).strip()
        exp = _clean_expected_str(m.group(2).rstrip("."))
        try:
            ast.parse(expr, mode="eval")
            ast.literal_eval(exp)
            examples.append((expr, exp))
        except Exception:
            continue
    if examples:
        return examples

    # 3. Single-arg Input: / Output: inside HumanEval docstring (e.g. humaneval_107)
    for m in re.finditer(
        r"(?is)Input\s*:\s*([^\n]+)\n\s*Output\s*:\s*([^\n]+)", starter_block
    ):
        inp = _clean_expected_str(m.group(1))
        exp = _clean_expected_str(m.group(2))
        expr = f"{entry}({inp})"
        try:
            ast.parse(expr, mode="eval")
            ast.literal_eval(exp)
            examples.append((expr, exp))
        except Exception:
            continue
    return examples


def _parse_leetcode_examples(prompt: str) -> tuple[str, list[tuple[str, str]]] | None:
    """Parse class Solution method name and Example N: Input/Output pairs from prompt."""
    lc_m = re.search(r"class\s+Solution\b[\s\S]*?def\s+(\w+)\s*\(\s*self\b", prompt)
    if not lc_m:
        return None
    method = lc_m.group(1)
    examples: list[tuple[str, str]] = []
    # Match Example N: ... Input: ... Output: ...
    ex_pat = re.compile(
        r"(?im)^\s*Example\s+\d+\s*:?\s*\n(.*?)(?=^\s*(?:Example\s+\d+\s*:?|Constraints\s*:|Follow[- ]?up|Note\s*:)|\Z)",
        re.S,
    )
    for m in ex_pat.finditer(prompt):
        blk = m.group(1)
        im = re.search(r"(?im)^\s*Input\s*:\s*(.+?)\s*$", blk)
        om = re.search(r"(?im)^\s*Output\s*:\s*(.+?)\s*$", blk)
        if not (im and om):
            continue
        inp_raw = _normalize_py_literals(im.group(1).strip())
        out_raw = _clean_expected_str(om.group(1))
        # Validate that inp_raw parses as Python call arguments `f(<inp_raw>)` and out_raw as literal
        try:
            ast.parse(f"__f({inp_raw})", mode="eval")
            ast.literal_eval(out_raw)
            examples.append((inp_raw, out_raw))
        except Exception:
            continue
    if not examples:
        return None
    return method, examples


def _parse_stdio_examples(prompt: str) -> list[tuple[str, str]]:
    """Parse AtCoder / CP Sample Input N / Sample Output N pairs (with or without colons)."""
    norm = prompt.replace("\r\n", "\n").replace("\r", "\n")
    in_pat = re.compile(
        r"(?im)^\s*Sample\s+Input\s+(\d+)\s*:?\s*\n+(.*?)(?=^\s*Sample\s+Output\s+\d+\s*:?)",
        re.S,
    )
    out_pat = re.compile(
        r"(?im)^\s*Sample\s+Output\s+(\d+)\s*:?\s*\n+(.*?)(?=^\s*(?:Sample\s+Input\s+\d+\s*:?|Constraints\b|Note\b|Explanation\b|Input\s+Format|Output\s+Format)|\Z)",
        re.S,
    )
    ins = {m.group(1): m.group(2).strip() for m in in_pat.finditer(norm)}
    outs = {}
    for m in out_pat.finditer(norm):
        raw_out = m.group(2).strip()
        # AtCoder Sample Output blocks always end at the first blank line before any prose explanation.
        raw_out = re.split(r"\n\s*\n", raw_out, maxsplit=1)[0].strip()
        outs[m.group(1)] = raw_out
    pairs = []
    for k in sorted(ins, key=lambda x: int(x)):
        if k in outs and ins[k] != "" and outs[k] != "":
            pairs.append((ins[k] + "\n", outs[k]))
    return pairs


def parse_public_examples(user_prompt: str) -> dict | None:
    """Extract public examples strictly from raw user_prompt text."""
    # 1. AtCoder / stdio Sample Input/Output
    stdio_pairs = _parse_stdio_examples(user_prompt)
    if stdio_pairs:
        return {"kind": "stdio", "examples": stdio_pairs}

    # 2. LeetCode class Solution + Example N
    lc = _parse_leetcode_examples(user_prompt)
    if lc is not None:
        method, examples = lc
        return {"kind": "leetcode", "method": method, "examples": examples}

    # 3. HumanEval starter block + docstring examples
    starter_m = re.search(r"```(?:python|py)?\s*\n(.*?)```", user_prompt, re.S | re.I)
    if starter_m:
        starter = starter_m.group(1)
        entry_m = re.search(r"def\s+(\w+)\s*\(", starter)
        if entry_m:
            entry = entry_m.group(1)
            he_examples = _parse_he_examples(starter, entry)
            if he_examples:
                return {"kind": "humaneval", "starter": starter, "entry": entry, "examples": he_examples}
    return None


def verify_candidate_prompt_only(
    user_prompt: str, candidate_text: str, timeout_s: float = 5.0
) -> tuple[bool, str, int]:
    """Fail-closed isolated execution of candidate code on ONLY prompt-extracted public examples."""
    code = extract_python_code(candidate_text)
    if not code:
        return False, "empty_code", 0
    try:
        ast.parse(code)
    except SyntaxError:
        return False, "syntax_error", 0

    parsed = parse_public_examples(user_prompt)
    if not parsed or not parsed.get("examples"):
        return False, "no_public_examples", 0

    kind = parsed["kind"]
    examples = parsed["examples"]
    n_ex = len(examples)

    if kind == "stdio":
        with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
            tf.write(code)
            script_path = Path(tf.name)
        try:
            for idx, (inp, exp_out) in enumerate(examples):
                try:
                    res = subprocess.run(
                        [sys.executable, str(script_path)],
                        input=inp,
                        text=True,
                        capture_output=True,
                        timeout=timeout_s,
                    )
                except subprocess.TimeoutExpired:
                    return False, f"timeout@{idx}", n_ex
                if res.returncode != 0:
                    return False, f"runtime_error@{idx}", n_ex
                got_norm = "\n".join(line.rstrip() for line in res.stdout.strip().splitlines())
                exp_norm = "\n".join(line.rstrip() for line in exp_out.strip().splitlines())
                if got_norm != exp_norm:
                    return False, f"example_mismatch@{idx}", n_ex
            return True, "ok", n_ex
        finally:
            script_path.unlink(missing_ok=True)

    # Isolated subprocess runner for HumanEval and LeetCode
    if kind == "humaneval":
        entry = parsed["entry"]
        src = code if re.search(rf"\bdef\s+{re.escape(entry)}\s*\(", code) else (parsed["starter"] + "\n" + code)
        runner = f"""
import ast, math
from typing import *

def _eq(a, b, tol=1e-6):
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(_eq(x, y, tol) for x, y in zip(a, b))
    return a == b

ns = dict(globals())
exec(compile({json.dumps(src)}, "<cand>", "exec"), ns)
examples = {json.dumps(examples)}
for idx, (expr, exp_s) in enumerate(examples):
    got = eval(expr, ns)
    exp = ast.literal_eval(exp_s)
    if not _eq(got, exp, 1e-6):
        raise AssertionError(f"mismatch@{{idx}}: got={{got!r}} exp={{exp!r}}")
print("OK")
"""
    else:
        method = parsed["method"]
        runner = f"""
import ast, math
from typing import *
from collections import *
from functools import *
from itertools import *
import heapq, bisect

def _eq(a, b, tol=1e-5):
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(_eq(x, y, tol) for x, y in zip(a, b))
    return a == b

ns = dict(globals())
exec(compile({json.dumps(code)}, "<cand>", "exec"), ns)
Sol = ns["Solution"]
examples = {json.dumps(examples)}
for idx, (arg_s, exp_s) in enumerate(examples):
    sol = Sol()
    fn = getattr(sol, {json.dumps(method)})
    got = eval(f"__fn({{arg_s}})", {{"__fn": fn}})
    exp = ast.literal_eval(exp_s)
    if not _eq(got, exp, 1e-5):
        raise AssertionError(f"mismatch@{{idx}}: got={{got!r}} exp={{exp!r}}")
print("OK")
"""

    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(runner)
        runner_path = Path(tf.name)
    try:
        res = subprocess.run(
            [sys.executable, str(runner_path)],
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        if res.returncode == 0 and res.stdout.strip().endswith("OK"):
            return True, "ok", n_ex
        err_tail = (res.stderr or res.stdout or "").strip().splitlines()
        tag = "example_mismatch" if any("AssertionError" in x for x in err_tail) else "runtime_error"
        return False, tag, n_ex
    except subprocess.TimeoutExpired:
        return False, "timeout", n_ex
    finally:
        runner_path.unlink(missing_ok=True)


import urllib.request

# Import offline grader ONLY inside main() for post-hoc scoring of frozen final answers;
# verify_candidate_prompt_only() NEVER imports or touches eval/grader fields.


def _call_chat_completion(url: str, payload: dict, headers: dict, timeout_s: float = 360.0) -> dict:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    ch = (data.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
        "finish_reason": ch.get("finish_reason") or "unknown",
        "usage": data.get("usage") or {},
        "wall_s": dt,
    }


def run_live_self_cascade(args) -> int:
    """Execute real live M6-B Self-Cascade (+ optional M1 ThinkLoopGuard) end-to-end on :8000.

    Strictly fail-closed:
      1. Run effort=off (greedy, n=1).
      2. Verify ONLY against public examples parsed from raw user_prompt.
      3. On ANY failure / truncation / missing examples, escalate independently to native effort
         with optional think_loop_min_tokens / think_loop_repeat_12gram / think_budget_reserve.
      4. Freeze final answer BEFORE grading offline with run_public_unseen_v3.grade_task.
    """
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "evals"))
    import run_public_unseen_v3 as R  # noqa: E402

    tasks = json.loads(args.suite_file.read_text(encoding="utf-8"))["tasks"]
    if args.split:
        tasks = [t for t in tasks if t.get("split") == args.split]
    if args.categories:
        cats = set(args.categories)
        tasks = [t for t in tasks if t["category"] in cats]

    headers = {} if args.allow_prefix_cache else {"X-oMLX-Cache-Store": "off"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.out.open("w", encoding="utf-8") as fh:
        for idx, t in enumerate(tasks, 1):
            user_prompt = [m["content"] for m in t["messages"] if m.get("role") == "user"][-1]
            max_tok = t["max_tokens"]
            native_effort = t["reasoning_effort"]

            # Step 1: fast effort=off attempt
            p_off = {
                "model": args.model_id,
                "messages": t["messages"],
                "max_tokens": max_tok,
                "temperature": 0.0,
                "reasoning_effort": "off",
                "stream": False,
            }
            r_off = _call_chat_completion(args.url, p_off, headers)

            # Step 2: prompt-only public-example verification (NEVER touches t["eval"])
            tv0 = time.perf_counter()
            if r_off["finish_reason"] != "stop":
                accepted, pub_why, n_ex = False, f"non_stop_finish:{r_off['finish_reason']}", 0
            else:
                accepted, pub_why, n_ex = verify_candidate_prompt_only(user_prompt, r_off["content"])
            verify_s = time.perf_counter() - tv0

            escalated = not accepted
            r_esc = None
            if escalated:
                p_esc = {
                    "model": args.model_id,
                    "messages": t["messages"],
                    "max_tokens": max_tok,
                    "temperature": 0.0,
                    "reasoning_effort": native_effort,
                    "stream": False,
                }
                if args.think_loop_min_tokens > 0 and args.think_loop_repeat_12gram > 1:
                    p_esc["think_loop_min_tokens"] = args.think_loop_min_tokens
                    p_esc["think_loop_repeat_12gram"] = args.think_loop_repeat_12gram
                if args.think_budget_reserve > 0:
                    p_esc["think_budget_reserve"] = args.think_budget_reserve
                r_esc = _call_chat_completion(args.url, p_esc, headers)

            # Freeze final answer BEFORE grading
            final_r = r_esc if escalated else r_off
            passed, grade_reason = R.grade_task(t, final_r["content"], final_r["finish_reason"])
            off_passed, _ = R.grade_task(t, r_off["content"], r_off["finish_reason"])
            total_wall = r_off["wall_s"] + verify_s + (r_esc["wall_s"] if r_esc else 0.0)
            esc_u = (r_esc["usage"] if r_esc else {}) or {}
            esc_think = ((esc_u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0
            row = {
                "event": "case",
                "id": t["id"],
                "category": t["category"],
                "pass": bool(passed),
                "reason": grade_reason,
                "off_pass": bool(off_passed),
                "accepted_off": bool(accepted),
                "escalated": bool(escalated),
                "public_verify_reason": pub_why,
                "n_public_examples": n_ex,
                "off_wall_s": round(r_off["wall_s"], 4),
                "verify_s": round(verify_s, 4),
                "esc_wall_s": round(r_esc["wall_s"], 4) if r_esc else 0.0,
                "total_wall_s": round(total_wall, 4),
                "esc_reasoning_tokens": int(esc_think),
                "esc_cached_tokens": int(((esc_u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0),
                "esc_think_budget_forced": bool(esc_u.get("think_budget_forced", False)),
            }
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            tag = "OFF-ACC" if accepted else f"ESC({pub_why})"
            print(
                f"[{idx}/{len(tasks)}] {t['id']} {'PASS' if passed else 'FAIL'} [{tag}] "
                f"off={r_off['wall_s']:.1f}s esc={row['esc_wall_s']:.1f}s tot={total_wall:.1f}s "
                f"th={esc_think} forced={row['esc_think_budget_forced']}",
                flush=True,
            )

        summ = {
            "event": "summary",
            "n": len(rows),
            "passed": sum(int(r["pass"]) for r in rows),
            "accepted_off": sum(int(r["accepted_off"]) for r in rows),
            "escalated": sum(int(r["escalated"]) for r in rows),
            "true_certifications": sum(int(r["accepted_off"] and r["pass"]) for r in rows),
            "false_certifications": sum(int(r["accepted_off"] and not r["pass"]) for r in rows),
            "esc_forced_count": sum(int(r["esc_think_budget_forced"]) for r in rows),
            "total_off_wall_s": round(sum(r["off_wall_s"] for r in rows), 2),
            "total_verify_s": round(sum(r["verify_s"] for r in rows), 2),
            "total_esc_wall_s": round(sum(r["esc_wall_s"] for r in rows), 2),
            "total_wall_s": round(sum(r["total_wall_s"] for r in rows), 2),
            "total_esc_reasoning_tokens": sum(r["esc_reasoning_tokens"] for r in rows),
        }
        fh.write(json.dumps(summ) + "\n")
    print("\nSUMMARY:", json.dumps(summ, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prompt-only public-example Self-Cascade audit / live runner")
    ap.add_argument("--audit-off", action="store_true")
    ap.add_argument("--run-live", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model-id", default="qwen4-35b-a3b-turbo")
    ap.add_argument("--suite-file", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--categories", nargs="*", default=["humaneval_plus", "livecodebench"])
    ap.add_argument("--think-loop-min-tokens", type=int, default=0)
    ap.add_argument("--think-loop-repeat-12gram", type=int, default=0)
    ap.add_argument("--think-budget-reserve", type=int, default=0)
    ap.add_argument("--allow-prefix-cache", action="store_true")
    ap.add_argument("--off-jsonl", type=Path, nargs="*", default=None)
    ap.add_argument("--base-jsonl", type=Path, nargs="*", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.run_live:
        return run_live_self_cascade(args)
    if not args.off_jsonl:
        raise SystemExit("--off-jsonl required for --audit-off")

    tasks = json.loads(args.suite_file.read_text(encoding="utf-8"))["tasks"]
    prompts = {
        t["id"]: [m["content"] for m in t["messages"] if m.get("role") == "user"][-1]
        for t in tasks
        if t.get("split") == args.split
    }

    off_rows = []
    for p in args.off_jsonl:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("event") == "case":
                off_rows.append(r)

    base_map = {}
    if args.base_jsonl:
        for p in args.base_jsonl:
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("event") == "case":
                    base_map[r["id"]] = r

    stats = {
        "total": 0,
        "accepted_off": 0,
        "escalated": 0,
        "true_certifications": 0,
        "false_certifications": 0,
        "false_cert_losses_vs_base": 0,
        "detected_off_failures": 0,
        "unnecessary_escalations": 0,
        "off_hidden_pass": 0,
        "base_hidden_pass": 0,
        "cascade_pass_if_escalate_to_base": 0,
        "off_wall_s": 0.0,
        "base_wall_s": 0.0,
        "cascade_wall_s_no_cache": 0.0,
        "verify_overhead_s": 0.0,
        "escalations_by_reason": {},
        "false_certification_ids": [],
        "false_cert_loss_ids": [],
        "unnecessary_escalation_ids": [],
    }

    for r in off_rows:
        tid = r["id"]
        off_pass = bool(r.get("pass"))
        fr = r.get("finish_reason") or "unknown"
        stats["total"] += 1
        stats["off_hidden_pass"] += int(off_pass)
        stats["off_wall_s"] += float(r.get("wall_s", 0.0) or 0.0)

        t0 = time.perf_counter()
        if fr != "stop":
            accepted, why, _ = False, f"non_stop_finish:{fr}", 0
        else:
            accepted, why, _ = verify_candidate_prompt_only(prompts.get(tid, ""), r.get("response", ""))
        dt = time.perf_counter() - t0
        stats["verify_overhead_s"] += dt

        if accepted:
            stats["accepted_off"] += 1
            if off_pass:
                stats["true_certifications"] += 1
            else:
                stats["false_certifications"] += 1
                stats["false_certification_ids"].append(tid)
        else:
            stats["escalated"] += 1
            stats["escalations_by_reason"][why] = stats["escalations_by_reason"].get(why, 0) + 1
            if off_pass:
                stats["unnecessary_escalations"] += 1
                stats["unnecessary_escalation_ids"].append((tid, why))
            else:
                stats["detected_off_failures"] += 1

        if tid in base_map:
            rb = base_map[tid]
            bpass = bool(rb.get("pass"))
            bwall = float(rb.get("wall_s", 0.0) or 0.0)
            stats["base_hidden_pass"] += int(bpass)
            stats["base_wall_s"] += bwall
            if accepted:
                stats["cascade_pass_if_escalate_to_base"] += int(off_pass)
                stats["cascade_wall_s_no_cache"] += float(r.get("wall_s", 0.0) or 0.0) + dt
                if not off_pass and bpass:
                    stats["false_cert_losses_vs_base"] += 1
                    stats["false_cert_loss_ids"].append(tid)
            else:
                stats["cascade_pass_if_escalate_to_base"] += int(bpass)
                stats["cascade_wall_s_no_cache"] += float(r.get("wall_s", 0.0) or 0.0) + dt + bwall

    for k in ("off_wall_s", "base_wall_s", "cascade_wall_s_no_cache", "verify_overhead_s"):
        stats[k] = round(stats[k], 3)
    if stats["base_wall_s"] > 0 and stats["cascade_wall_s_no_cache"] > 0:
        stats["cascade_speedup_no_cache"] = round(stats["base_wall_s"] / stats["cascade_wall_s_no_cache"], 3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
