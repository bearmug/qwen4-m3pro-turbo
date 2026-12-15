#!/usr/bin/env python3
"""Run / compare / gate the SHA-256-locked unseen public v3 graduation suite.

Categories: humaneval_plus (30), livecodebench (30), aime (30).
Zero tuning or RL reward usage is permitted against this suite.
"""
import argparse
import http.client
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_public_unseen_v3 as B  # noqa: E402

DEFAULT_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", str(ENGINE_ROOT / "models/qwen4-oq3e-text-mtp")))
DEFAULT_MTP = "artifacts/distill_r5/mtp_override.safetensors"
GATE_OVERALL_PP = 2.0
GATE_CATEGORY_PP = 8.0
RESPONSE_TRUNC = 4000
REQUEST_TIMEOUT_S = 360.0


def load_suite(evals_dir: Path = HERE, suite_file: Path | None = None):
    if suite_file is not None:
        raw = suite_file.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        import hashlib
        return data["tasks"], {suite_file.name: hashlib.sha256(raw).hexdigest()}
    try:
        manifest = B.verify_manifest(evals_dir)
    except ValueError as exc:
        raise SystemExit(f"PUBLIC UNSEEN SUITE INTEGRITY FAILURE: {exc}")
    data = json.loads((evals_dir / B.SUITE_NAME).read_text(encoding="utf-8"))
    return data["tasks"], manifest


def strip_think(text: str):
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return text, "unclosed_think_block"
    return text, None


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def grade_humaneval_plus(task: dict, visible: str, finish_reason: str):
    if finish_reason != "stop":
        return False, f"non_stop_finish:{finish_reason}"
    ev = task["eval"]
    code = extract_python_code(visible)
    if not code:
        return False, "empty_code"
    if f"def {ev['entry_point']}" not in code:
        candidate_src = ev["prompt"] + "\n" + code
    else:
        candidate_src = code

    runner = f"""
import json, math, sys
from typing import *

cand_src = {json.dumps(candidate_src)}
canon_src = {json.dumps(ev['prompt'] + chr(10) + ev['canonical_solution'])}
test_src = {json.dumps(ev['test'])}
entry = {json.dumps(ev['entry_point'])}
inputs = json.loads({json.dumps(json.dumps(ev['inputs']))})
atol = {repr(float(ev.get('atol') or 0.0))}

c_ns = {{}}
exec(compile(cand_src, "<cand>", "exec"), c_ns)
cand_fn = c_ns[entry]

t_ns = dict(c_ns)
exec(compile(test_src, "<test>", "exec"), t_ns)
t_ns["check"](cand_fn)

r_ns = {{}}
exec(compile(canon_src, "<canon>", "exec"), r_ns)
canon_fn = r_ns[entry]

def eq(a, b):
    if atol > 0 and isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= atol
    if atol > 0 and isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(eq(x, y) for x, y in zip(a, b))
    return a == b

for idx, inp in enumerate(inputs):
    got = cand_fn(*inp)
    exp = canon_fn(*inp)
    if not eq(got, exp):
        raise AssertionError(f"plus_input mismatch at {{idx}}: got={{got!r}} exp={{exp!r}}")
print("OK")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(runner)
        tf_path = tf.name
    try:
        res = subprocess.run([sys.executable, tf_path], capture_output=True, text=True, timeout=15.0)
        if res.returncode == 0 and res.stdout.strip().endswith("OK"):
            return True, "ok"
        err = (res.stderr or res.stdout or "exec_failed").strip().splitlines()
        return False, f"exec_fail:{err[-1][:140] if err else 'rc=' + str(res.returncode)}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, f"runner_error:{exc}"[:140]
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


def _norm_stdout(s: str) -> str:
    lines = [ln.rstrip() for ln in (s or "").replace("\r\n", "\n").strip().splitlines()]
    return "\n".join(lines)


def grade_livecodebench(task: dict, visible: str, finish_reason: str):
    if finish_reason != "stop":
        return False, f"non_stop_finish:{finish_reason}"
    ev = task["eval"]
    code = extract_python_code(visible)
    if not code:
        return False, "empty_code"
    tests = ev["tests"]
    if ev.get("starter_code"):
        func_name = ev.get("func_name")
        if not func_name:
            return False, "missing_func_name"
        runner = f"""
import json, math, collections, heapq, bisect, itertools, functools
from typing import *

sol_src = {json.dumps(code)}
ns = {{
    "List": List, "Optional": Optional, "Dict": Dict, "Tuple": Tuple, "Set": Set, "Any": Any,
    "collections": collections, "math": math, "heapq": heapq, "bisect": bisect,
    "itertools": itertools, "functools": functools, "defaultdict": collections.defaultdict,
    "Counter": collections.Counter, "deque": collections.deque,
}}
exec(compile(sol_src, "<lcb_sol>", "exec"), ns)
sol = ns["Solution"]()
fn = getattr(sol, {json.dumps(func_name)})
tests = json.loads({json.dumps(json.dumps(tests))})
for idx, tc in enumerate(tests):
    args = [json.loads(line) for line in tc["input"].splitlines() if line.strip() != ""]
    exp = json.loads(tc["output"])
    got = fn(*args)
    if got != exp:
        raise AssertionError(f"test {{idx}} mismatch: got={{got!r}} exp={{exp!r}}")
print("OK")
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(runner)
            tf_path = tf.name
        try:
            res = subprocess.run([sys.executable, tf_path], capture_output=True, text=True, timeout=20.0)
            if res.returncode == 0 and res.stdout.strip().endswith("OK"):
                return True, "ok"
            err = (res.stderr or res.stdout or "lcb_fail").strip().splitlines()
            return False, f"lcb_func_fail:{err[-1][:140] if err else res.returncode}"
        except subprocess.TimeoutExpired:
            return False, "timeout"
        finally:
            try:
                os.unlink(tf_path)
            except OSError:
                pass
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tf_path = tf.name
        try:
            for idx, tc in enumerate(tests):
                res = subprocess.run(
                    [sys.executable, tf_path],
                    input=tc["input"],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                )
                if res.returncode != 0:
                    err = (res.stderr or "").strip().splitlines()
                    return False, f"runtime_err@{idx}:{err[-1][:100] if err else res.returncode}"
                if _norm_stdout(res.stdout) != _norm_stdout(tc["output"]):
                    return False, f"wrong_answer@{idx}"
            return True, "ok"
        except subprocess.TimeoutExpired:
            return False, "timeout"
        finally:
            try:
                os.unlink(tf_path)
            except OSError:
                pass


def _extract_last_boxed(text: str):
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def grade_aime(task: dict, visible: str, finish_reason: str):
    if finish_reason != "stop":
        return False, f"non_stop_finish:{finish_reason}"
    expected = int(task["eval"]["answer"])
    cand = _extract_last_boxed(visible)
    if cand is None:
        nums = re.findall(r"(?<![A-Za-z0-9_])-?\d+(?![A-Za-z0-9_])", visible)
        cand = nums[-1] if nums else ""
    cleaned = re.sub(r"\\text\{([^}]*)\}", r"\1", cand or "")
    cleaned = cleaned.replace(",", "").replace("$", "").strip()
    m = re.search(r"-?\d+", cleaned)
    if not m:
        return False, f"no_integer_boxed:{cand[:40]!r}"
    try:
        val = int(m.group(0))
    except ValueError:
        return False, "int_parse_err"
    return (val == expected), ("ok" if val == expected else f"wrong:{val}!={expected}")


def grade_task(task: dict, content: str, finish_reason: str = "stop"):
    visible, err = strip_think(content)
    if err:
        return False, err
    kind = task["eval"]["type"]
    if kind == "humaneval_plus":
        return grade_humaneval_plus(task, visible, finish_reason)
    if kind == "livecodebench":
        return grade_livecodebench(task, visible, finish_reason)
    if kind == "aime":
        return grade_aime(task, visible, finish_reason)
    return False, f"unknown_eval_type:{kind}"


def stream_chat(base_url, payload, headers=None, timeout=REQUEST_TIMEOUT_S):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    begin = time.monotonic()
    reasoning, content = [], []
    finish, usage, error = None, {}, None
    try:
        with opener.open(req, timeout=timeout) as resp:
            for line in resp:
                if time.monotonic() - begin > timeout:
                    raise TimeoutError(f"request exceeded {timeout}s")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                row = json.loads(data)
                if "error" in row:
                    raise ValueError(f"server_error:{row['error']}")
                if row.get("usage"):
                    usage = row["usage"]
                choices = row.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason") is not None:
                    finish = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                if delta.get("content"):
                    content.append(delta["content"])
    except urllib.error.HTTPError as exc:
        error = f"http_{exc.code}:{exc.read().decode('utf-8', errors='replace')[:300]}"
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError, TimeoutError) as exc:
        error = f"transport_error:{exc}"[:300]
    return {
        "reasoning": "".join(reasoning),
        "content": "".join(content),
        "finish_reason": finish,
        "usage": usage,
        "error": error,
        "wall_s": time.monotonic() - begin,
    }


def _med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def summarize(cases):
    cats = {}
    for c in cases:
        d = cats.setdefault(c["category"], {"n": 0, "passed": 0})
        d["n"] += 1
        d["passed"] += 1 if c["pass"] else 0
    for d in cats.values():
        d["rate"] = d["passed"] / d["n"] if d["n"] else None
    n, passed = len(cases), sum(1 for c in cases if c["pass"])
    prop = sum(c.get("mtp_drafts_proposed") or 0 for c in cases)
    acc = sum(c.get("mtp_drafts_accepted") or 0 for c in cases)
    return {
        "n": n, "passed": passed, "pass_rate": (passed / n) if n else None, "by_category": cats,
        "median_prefill_tok_s": _med([c.get("prefill_tok_s") for c in cases]),
        "median_decode_tok_s": _med([c.get("decode_tok_s") for c in cases]),
        "total_reasoning_tokens": sum(c.get("reasoning_tokens") or 0 for c in cases),
        "total_completion_tokens": sum(c.get("completion_tokens") or 0 for c in cases),
        "total_wall_s": round(sum(c.get("wall_s") or 0 for c in cases), 3),
        "mtp_accept_rate": (acc / prop) if prop else None,
    }


def load_results(path):
    out = {"start": None, "cases": {}, "summary": None}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ev = row.get("event")
            if ev == "start" and out["start"] is None:
                out["start"] = row
            elif ev == "case":
                out["cases"][row["id"]] = row
            elif ev == "summary":
                out["summary"] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Run / compare / gate public_unseen_v3")
    ap.add_argument("--backend", choices=["url", "turbo"], default="url")
    ap.add_argument("--url", help="base URL when --backend url")
    ap.add_argument("--model-id", default="qwen4-35b-a3b-turbo")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default=None, choices=(None, "low", "high", "xhigh", "off"))
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--category", default=None, choices=("humaneval_plus", "livecodebench", "aime", "math500"))
    ap.add_argument("--suite-file", type=Path, default=None, help="override suite JSON (e.g. evals/dev_hard_200.json)")
    ap.add_argument("--split", default=None, choices=(None, "train", "val"))
    ap.add_argument("--only-ids", action="append")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--evals-dir", type=Path, default=HERE)
    args = ap.parse_args()

    if args.compare:
        ra, rb = load_results(args.compare[0]), load_results(args.compare[1])
        common = sorted(set(ra["cases"]) & set(rb["cases"]))
        sa, sb = summarize([ra["cases"][i] for i in common]), summarize([rb["cases"][i] for i in common])
        print(f"A: {sa['passed']}/{sa['n']} wall={sa['total_wall_s']}s think={sa['total_reasoning_tokens']} dec={sa['median_decode_tok_s']}")
        print(f"B: {sb['passed']}/{sb['n']} wall={sb['total_wall_s']}s think={sb['total_reasoning_tokens']} dec={sb['median_decode_tok_s']}")
        for cat in sorted(set(sa["by_category"]) | set(sb["by_category"])):
            da, db = sa["by_category"].get(cat, {}), sb["by_category"].get(cat, {})
            print(f"  {cat:16s} {da.get('passed')}/{da.get('n')} -> {db.get('passed')}/{db.get('n')}")
        return 0

    if not args.out:
        raise SystemExit("--out required")
    if args.backend == "url" and not args.url:
        raise SystemExit("--url required for --backend url")
    if args.backend != "url":
        raise SystemExit("use --backend url against a dedicated server for clean provenance")

    tasks, manifest = load_suite(args.evals_dir, args.suite_file)
    if args.split:
        tasks = [t for t in tasks if t.get("split") == args.split]
    if args.category:
        tasks = [t for t in tasks if t["category"] == args.category]
    if args.only_ids:
        keep = {x.strip() for chunk in args.only_ids for x in chunk.split(",") if x.strip()}
        tasks = [t for t in tasks if t["id"] in keep]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and not args.resume:
        raise SystemExit(f"refusing to overwrite {args.out}")
    done = set(load_results(args.out)["cases"]) if (args.resume and args.out.exists()) else set()
    todo = [t for t in tasks if t["id"] not in done]
    mode = "a" if args.resume and args.out.exists() else "w"
    headers = {"X-oMLX-Cache-Store": "off"}
    with args.out.open(mode, encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.time(), "event": "start" if mode == "w" else "resume",
                             "suite": "public_unseen_v3", "manifest": manifest, "n_tasks": len(tasks)}) + "\n")
        fh.flush()
        for idx, t in enumerate(todo, 1):
            effort = args.reasoning_effort if args.reasoning_effort is not None else t["reasoning_effort"]
            max_tok = args.max_tokens if args.max_tokens is not None else t["max_tokens"]
            payload = {
                "model": args.model_id,
                "messages": t["messages"],
                "max_tokens": max_tok,
                "temperature": args.temperature,
                "reasoning_effort": effort,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            resp = stream_chat(args.url, payload, headers, REQUEST_TIMEOUT_S)
            if resp["error"]:
                passed, reason = False, resp["error"]
            else:
                passed, reason = grade_task(t, resp["content"], resp["finish_reason"] or "unknown")
            usage = resp["usage"] or {}
            details = usage.get("completion_tokens_details") or {}
            prop, acc = usage.get("mtp_drafts_proposed"), usage.get("mtp_drafts_accepted")
            row = {
                "ts": time.time(), "event": "case",
                "id": t["id"], "category": t["category"], "stratum": t["stratum"],
                "pass": bool(passed), "reason": reason, "finish_reason": resp["finish_reason"],
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens", 0),
                "reasoning_tokens": details.get("reasoning_tokens", 0) or 0,
                "wall_s": round(resp["wall_s"], 4),
                "prefill_tok_s": usage.get("prompt_tokens_per_second"),
                "decode_tok_s": usage.get("generation_tokens_per_second"),
                "mtp_drafts_proposed": prop, "mtp_drafts_accepted": acc,
                "mtp_accept": (acc / prop) if prop else None,
                "response": resp["content"][:RESPONSE_TRUNC],
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{idx}/{len(todo)}] {row['id']} {'PASS' if passed else 'FAIL'} ({reason}) "
                  f"tok={row['completion_tokens']} think={row['reasoning_tokens']} wall={row['wall_s']:.1f}s", flush=True)
        cases = list(load_results(args.out)["cases"].values())
        summ = summarize(cases)
        fh.write(json.dumps({"ts": time.time(), "event": "summary", **summ}) + "\n")
        fh.flush()
    print(f"\noverall {summ['passed']}/{summ['n']} ({100*summ['pass_rate']:.1f}%) "
          f"dec={summ['median_decode_tok_s']} think={summ['total_reasoning_tokens']} wall={summ['total_wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
