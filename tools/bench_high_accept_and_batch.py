#!/usr/bin/env python3
"""High-acceptance public benchmarks (HumanEval+ 164, BFCL v3 120) & real Batched n=1/4/8 benchmark.

Supports:
  --build-only          Download & cache evalplus/humanevalplus (164) + BFCL v3 (120)
  --suite humaneval_plus  Run full 164-task official EvalPlus HumanEval+
  --suite bfcl            Run 120-task official BFCL v3 (50 simple + 50 multiple + 20 parallel)
  --suite batch           Run real n=1 serial vs n=4 batched vs n=8 batched on 20 tasks (10 GPQA + 10 HE+)
  --compare A B           Paired McNemar + wall-clock + decode TPS + accept comparison
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HE_CACHE = ROOT / "artifacts/public_humaneval_plus_164.json"
BFCL_CACHE = ROOT / "artifacts/public_bfcl_v3_120.json"
GPQA_CACHE = ROOT / "artifacts/public_adapter_ab_180.json"


def _fetch_json(url: str):
    return json.loads(urllib.request.urlopen(url, timeout=25).read().decode("utf-8"))


def _fetch_text(url: str) -> str:
    return urllib.request.urlopen(url, timeout=25).read().decode("utf-8")


def build_humaneval_plus(cache_path: Path = HE_CACHE) -> list[dict]:
    rows = []
    for off, length in ((0, 100), (100, 64)):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=evalplus/humanevalplus&config=default&split=test&offset={off}&length={length}"
        )
        rows.extend(r["row"] for r in _fetch_json(url)["rows"])
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"n": len(rows), "tasks": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"Cached HumanEval+: {len(rows)} tasks -> {cache_path}")
    return rows


def _norm_schema(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "type" and isinstance(v, str):
                mapping = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
                out[k] = mapping.get(v.lower(), v.lower())
            else:
                out[k] = _norm_schema(v)
        return out
    if isinstance(obj, list):
        return [_norm_schema(x) for x in obj]
    return obj


def build_bfcl(cache_path: Path = BFCL_CACHE, seed: int = 42) -> list[dict]:
    base = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
    rng = random.Random(seed)
    specs = [("simple", 50), ("multiple", 50), ("parallel", 20)]
    tasks = []
    for sub, count in specs:
        q_lines = [json.loads(l) for l in _fetch_text(f"{base}/BFCL_v3_{sub}.json").splitlines() if l.strip()]
        a_lines = [json.loads(l) for l in _fetch_text(f"{base}/possible_answer/BFCL_v3_{sub}.json").splitlines() if l.strip()]
        amap = {r["id"]: r["ground_truth"] for r in a_lines}
        valid = [r for r in q_lines if r["id"] in amap]
        rng.shuffle(valid)
        for r in sorted(valid[:count], key=lambda x: x["id"]):
            tools = []
            for fn in r["function"]:
                params = _norm_schema(fn.get("parameters") or {"type": "object", "properties": {}})
                tools.append({
                    "type": "function",
                    "function": {
                        "name": fn["name"],
                        "description": fn.get("description", ""),
                        "parameters": params,
                    },
                })
            msgs = r["question"][0] if isinstance(r["question"][0], list) else r["question"]
            tasks.append({
                "id": f"bfcl_{r['id']}",
                "category": sub,
                "messages": msgs,
                "tools": tools,
                "ground_truth": amap[r["id"]],
            })
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"seed": seed, "n": len(tasks), "tasks": tasks}, indent=2) + "\n", encoding="utf-8")
    print(f"Cached BFCL v3: {len(tasks)} tasks -> {cache_path}")
    return tasks


def strip_think(text: str) -> str:
    text = text or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def extract_python_code(text: str) -> str:
    vis = strip_think(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", vis, re.S | re.I)
    return blocks[-1].strip() if blocks else vis.strip()


def grade_humaneval_plus(task: dict, content: str, finish_reason: str) -> tuple[bool, str]:
    if finish_reason != "stop":
        return False, f"non_stop:{finish_reason}"
    code = extract_python_code(content)
    if not code:
        return False, "empty_code"
    entry = task["entry_point"]
    cand_src = code if re.search(rf"\bdef\s+{re.escape(entry)}\s*\(", code) else (task["prompt"] + "\n" + code)
    runner = f"""
import base64, sys
cand_src = base64.b64decode({repr(cand_src.encode('utf-8'))}).decode('utf-8') if False else {json.dumps(cand_src, ensure_ascii=False)}
test_src = {json.dumps(task['test'], ensure_ascii=False)}
entry = {json.dumps(entry, ensure_ascii=False)}
ns = {{}}
exec(compile(cand_src, "<cand>", "exec"), ns)
cand_fn = ns[entry]
tns = dict(ns)
exec(compile(test_src, "<test>", "exec"), tns)
tns["check"](cand_fn)
print("OK")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(runner)
        p = Path(tf.name)
    try:
        res = subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=15.0)
        if res.returncode == 0 and res.stdout.strip().endswith("OK"):
            return True, "ok"
        tail = (res.stderr or res.stdout or "").strip().splitlines()
        return False, f"exec_fail:{tail[-1][:80] if tail else 'rc=' + str(res.returncode)}"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        p.unlink(missing_ok=True)


def _val_matches(got, allowed_list) -> bool:
    for exp in allowed_list:
        if got == exp:
            return True
        if isinstance(got, (int, float)) and not isinstance(got, bool) and isinstance(exp, (int, float)) and not isinstance(exp, bool):
            if math.isclose(float(got), float(exp), rel_tol=1e-4, abs_tol=1e-4):
                return True
        if isinstance(got, str) and isinstance(exp, str) and got.strip().lower() == exp.strip().lower():
            return True
        if isinstance(got, (list, tuple)) and isinstance(exp, (list, tuple)) and len(got) == len(exp):
            if all(_val_matches(g, [e]) for g, e in zip(got, exp)):
                return True
    return False


def _match_one_call(pred_name: str, pred_args: dict, gt_item: dict) -> bool:
    if len(gt_item) != 1:
        return False
    gt_name, gt_params = next(iter(gt_item.items()))
    if pred_name != gt_name:
        return False
    if not isinstance(pred_args, dict):
        return False
    # Check no unexpected extra keys
    for k in pred_args:
        if k not in gt_params:
            return False
    # Check every expected key
    for k, allowed in gt_params.items():
        if k not in pred_args or pred_args[k] is None:
            if "" in allowed or None in allowed:
                continue
            return False
        if not _val_matches(pred_args[k], allowed):
            return False
    return True


def grade_bfcl(task: dict, msg: dict, finish_reason: str) -> tuple[bool, str]:
    tcs = msg.get("tool_calls") or []
    if not tcs:
        return False, f"no_tool_calls:{finish_reason}"
    parsed = []
    for tc in tcs:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_a = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
        except Exception:
            return False, "bad_json_args"
        parsed.append((name, args))
    gt_list = task["ground_truth"]
    if len(parsed) != len(gt_list):
        return False, f"count_mismatch:{len(parsed)}!={len(gt_list)}"
    # Greedy bipartite matching (small n <= 4)
    used = [False] * len(gt_list)
    for pn, pa in parsed:
        hit = False
        for j, gt in enumerate(gt_list):
            if not used[j] and _match_one_call(pn, pa, gt):
                used[j] = True
                hit = True
                break
        if not hit:
            return False, f"mismatch:{pn}"
    return True, "ok"


def _post(url: str, payload: dict, timeout_s: float = 240.0) -> tuple[dict, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-oMLX-Cache-Store": "off"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.perf_counter() - t0


def run_humaneval_plus(
    url: str,
    model_id: str,
    out_path: Path,
    effort: str = "low",
    think_budget_reserve: int = 0,
    think_loop_min_tokens: int = 0,
    think_loop_repeat_12gram: int = 0,
) -> dict:
    tasks = json.loads(HE_CACHE.read_text(encoding="utf-8"))["tasks"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, t in enumerate(tasks, 1):
            prompt = (
                "Complete the following Python function. Return only valid Python code inside a single "
                "```python code block (including any necessary imports and the exact function signature).\n\n"
                f"```python\n{t['prompt']}\n```"
            )
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 2048,
                "temperature": 0.0,
                "reasoning_effort": effort,
                "stream": False,
            }
            if think_budget_reserve > 0:
                payload["think_budget_reserve"] = think_budget_reserve
            if think_loop_min_tokens > 0 and think_loop_repeat_12gram > 1:
                payload["think_loop_min_tokens"] = think_loop_min_tokens
                payload["think_loop_repeat_12gram"] = think_loop_repeat_12gram
            data, dt = _post(url, payload)
            ch = (data.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            fr = ch.get("finish_reason") or "unknown"
            u = data.get("usage") or {}
            passed, reason = grade_humaneval_plus(t, msg.get("content") or "", fr)
            det = u.get("completion_tokens_details") or {}
            prop, acc = u.get("mtp_drafts_proposed"), u.get("mtp_drafts_accepted")
            row = {
                "event": "case",
                "id": t["task_id"],
                "pass": bool(passed),
                "reason": reason,
                "finish_reason": fr,
                "prompt_tokens": int(u.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(u.get("completion_tokens", 0) or 0),
                "reasoning_tokens": int(det.get("reasoning_tokens", 0) or 0),
                "wall_s": round(dt, 4),
                "prefill_tok_s": u.get("prompt_tokens_per_second"),
                "decode_tok_s": u.get("generation_tokens_per_second"),
                "ttft_s": u.get("time_to_first_token"),
                "mtp_drafts_proposed": prop,
                "mtp_drafts_accepted": acc,
                "mtp_accept": (acc / prop) if prop else None,
                "think_budget_forced": bool(u.get("think_budget_forced", False)),
            }
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if idx <= 10 or idx % 20 == 0 or not passed or idx == len(tasks):
                print(
                    f"[{idx:3d}/{len(tasks)}] {row['id']:14s} {'PASS' if passed else 'FAIL'} ({reason[:32]}) "
                    f"th={row['reasoning_tokens']:4d} tok={row['completion_tokens']:4d} dec={row['decode_tok_s'] or 0:5.1f} wall={dt:4.1f}s",
                    flush=True,
                )
        summ = _summarize(rows)
        fh.write(json.dumps(summ) + "\n")
    print("\nSUMMARY:", json.dumps(summ, indent=2))
    return summ


def run_bfcl(url: str, model_id: str, out_path: Path, effort: str = "low") -> dict:
    tasks = json.loads(BFCL_CACHE.read_text(encoding="utf-8"))["tasks"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, t in enumerate(tasks, 1):
            payload = {
                "model": model_id,
                "messages": t["messages"],
                "tools": t["tools"],
                "max_tokens": 1024,
                "temperature": 0.0,
                "reasoning_effort": effort,
                "stream": False,
            }
            data, dt = _post(url, payload)
            ch = (data.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            fr = ch.get("finish_reason") or "unknown"
            u = data.get("usage") or {}
            passed, reason = grade_bfcl(t, msg, fr)
            det = u.get("completion_tokens_details") or {}
            prop, acc = u.get("mtp_drafts_proposed"), u.get("mtp_drafts_accepted")
            row = {
                "event": "case",
                "id": t["id"],
                "category": t["category"],
                "pass": bool(passed),
                "reason": reason,
                "finish_reason": fr,
                "prompt_tokens": int(u.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(u.get("completion_tokens", 0) or 0),
                "reasoning_tokens": int(det.get("reasoning_tokens", 0) or 0),
                "wall_s": round(dt, 4),
                "prefill_tok_s": u.get("prompt_tokens_per_second"),
                "decode_tok_s": u.get("generation_tokens_per_second"),
                "ttft_s": u.get("time_to_first_token"),
                "mtp_drafts_proposed": prop,
                "mtp_drafts_accepted": acc,
                "mtp_accept": (acc / prop) if prop else None,
                "think_budget_forced": bool(u.get("think_budget_forced", False)),
            }
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if idx <= 10 or idx % 20 == 0 or not passed or idx == len(tasks):
                print(
                    f"[{idx:3d}/{len(tasks)}] {row['id']:18s} {'PASS' if passed else 'FAIL'} ({reason[:28]}) "
                    f"th={row['reasoning_tokens']:3d} tok={row['completion_tokens']:3d} dec={row['decode_tok_s'] or 0:5.1f} wall={dt:4.1f}s",
                    flush=True,
                )
        summ = _summarize(rows)
        fh.write(json.dumps(summ) + "\n")
    print("\nSUMMARY:", json.dumps(summ, indent=2))
    return summ


def _extract_mcq(text: str) -> str | None:
    vis = strip_think(text)
    for pat in [
        r"(?i)final\s+answer\s*[:\-]\s*\**\(?\s*([A-D])\s*\)?\**",
        r"\\boxed\{\s*([A-D])\s*\}",
        r"(?i)(?:the\s+)?(?:correct\s+)?answer\s+is\s*[:\-]?\s*\**\(?\s*([A-D])\s*\)?\**",
    ]:
        ms = re.findall(pat, vis)
        if ms:
            return ms[-1].upper()
    ms = re.findall(r"\b([A-D])\b", vis[-120:])
    return ms[-1].upper() if ms else None


def run_batch_compare(
    url: str,
    model_id: str,
    out_path: Path,
    think_budget_reserve: int = 0,
    think_loop_min_tokens: int = 0,
    think_loop_repeat_12gram: int = 0,
    gpqa_max_tokens: int = 2048,
    he_max_tokens: int = 1536,
    skip_serial: bool = False,
) -> dict:
    """Interleaved n=1 (serial x4) vs batched n=4 vs batched n=8 on 20 real public tasks (10 GPQA + 10 HE+)."""
    he_all = json.loads(HE_CACHE.read_text(encoding="utf-8"))["tasks"]
    gpqa_all = [t for t in json.loads(GPQA_CACHE.read_text(encoding="utf-8"))["tasks"] if t["suite"] == "gpqa_diamond"]

    # Pick 10 diverse HE+ (including long-think tricky ones) and 10 GPQA (including length-capped ones!)
    he_pick_ids = {
        "HumanEval/32", "HumanEval/76", "HumanEval/94", "HumanEval/116", "HumanEval/124",
        "HumanEval/130", "HumanEval/132", "HumanEval/134", "HumanEval/145", "HumanEval/163",
    }
    he_tasks = [t for t in he_all if t["task_id"] in he_pick_ids][:10]
    gpqa_pick_ids = {
        "gpqa_000", "gpqa_010", "gpqa_012", "gpqa_015", "gpqa_030",
        "gpqa_069", "gpqa_101", "gpqa_102", "gpqa_103", "gpqa_111",
    }
    gpqa_tasks = [t for t in gpqa_all if t["id"] in gpqa_pick_ids][:10]

    items = []
    for t in he_tasks:
        prompt = (
            "Complete the following Python function. Return only valid Python code inside a single "
            "```python code block (including any necessary imports and the exact function signature).\n\n"
            f"```python\n{t['prompt']}\n```"
        )
        items.append({"id": t["task_id"], "kind": "he", "prompt": prompt, "raw": t, "max_tokens": he_max_tokens})
    for t in gpqa_tasks:
        items.append({"id": t["id"], "kind": "gpqa", "prompt": t["prompt"], "raw": t, "max_tokens": gpqa_max_tokens})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, it in enumerate(items, 1):
            base_payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": it["prompt"]}],
                "max_tokens": it["max_tokens"],
                "temperature": 0.6,
                "top_p": 0.95,
                "reasoning_effort": "low",
                "stream": False,
            }
            if think_budget_reserve > 0:
                base_payload["think_budget_reserve"] = think_budget_reserve
            if think_loop_min_tokens > 0 and think_loop_repeat_12gram > 1:
                base_payload["think_loop_min_tokens"] = think_loop_min_tokens
                base_payload["think_loop_repeat_12gram"] = think_loop_repeat_12gram
            # 1. Serial n=1 x 4 (optional; skip when doing direct batched-OFF vs batched-ON A/B)
            ser_walls, ser_toks, ser_choices = [], [], []
            if not skip_serial:
                for s in range(4):
                    d, dt = _post(url, {**base_payload, "n": 1, "seed": 100 + s})
                    ser_walls.append(dt)
                    u = d.get("usage") or {}
                    ser_toks.append(int(u.get("completion_tokens", 0) or 0))
                    ch = d["choices"][0]
                    ser_choices.append((ch["message"].get("content") or "", ch.get("finish_reason") or "stop"))

            # 2. Batched n=4
            d4, dt4 = _post(url, {**base_payload, "n": 4, "seed": 100})
            u4 = d4.get("usage") or {}
            c4 = [(c["message"].get("content") or "", c.get("finish_reason") or "stop") for c in d4["choices"]]

            # 3. Batched n=8
            d8, dt8 = _post(url, {**base_payload, "n": 8, "seed": 100})
            u8 = d8.get("usage") or {}
            c8 = [(c["message"].get("content") or "", c.get("finish_reason") or "stop") for c in d8["choices"]]

            def score_group(choices):
                if it["kind"] == "he":
                    res = [grade_humaneval_plus(it["raw"], txt, fr)[0] for txt, fr in choices]
                    return {"pass1": res[0], "any_pass": any(res), "n_pass": sum(res)}
                ans = it["raw"]["answer"]
                preds = [_extract_mcq(txt) for txt, _ in choices]
                valid = [p for p in preds if p is not None]
                maj = collections.Counter(valid).most_common(1)[0][0] if valid else None
                return {"pass1": preds[0] == ans, "maj_pass": maj == ans, "any_pass": ans in preds, "n_pass": sum(p == ans for p in preds)}

            s_ser4 = score_group(ser_choices) if ser_choices else None
            s_b4 = score_group(c4)
            s_b8 = score_group(c8)
            ser4_wall = sum(ser_walls)
            ser4_tok = sum(ser_toks)
            b4_tok = int(u4.get("completion_tokens", 0) or 0)
            b8_tok = int(u8.get("completion_tokens", 0) or 0)
            b4_forced = bool(u4.get("think_budget_forced", False))
            b8_forced = bool(u8.get("think_budget_forced", False))

            row = {
                "event": "case",
                "id": it["id"],
                "kind": it["kind"],
                "ser4_wall_s": round(ser4_wall, 3),
                "ser4_tokens": ser4_tok,
                "ser4_eff_tok_s": round(ser4_tok / ser4_wall, 2) if ser4_wall else 0.0,
                "b4_wall_s": round(dt4, 3),
                "b4_tokens": b4_tok,
                "b4_eff_tok_s": round(b4_tok / dt4, 2) if dt4 else 0.0,
                "b4_decode_tok_s": u4.get("generation_tokens_per_second"),
                "b8_wall_s": round(dt8, 3),
                "b8_tokens": b8_tok,
                "b8_eff_tok_s": round(b8_tok / dt8, 2) if dt8 else 0.0,
                "b8_decode_tok_s": u8.get("generation_tokens_per_second"),
                "speedup_b4_vs_ser4": round(ser4_wall / dt4, 3) if dt4 else 0.0,
                "est_speedup_b8_vs_ser8": round((2.0 * ser4_wall) / dt8, 3) if dt8 else 0.0,
                "ser4_score": s_ser4,
                "b4_score": s_b4,
                "b8_score": s_b8,
                "b4_forced": b4_forced,
                "b8_forced": b8_forced,
            }
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(
                f"[{idx:2d}/{len(items)}] {it['id']:14s} ser4={ser4_wall:5.1f}s ({row['ser4_eff_tok_s']:5.1f} t/s) "
                f"| b4={dt4:5.1f}s ({row['b4_eff_tok_s']:5.1f} t/s, {row['speedup_b4_vs_ser4']:.2f}x) "
                f"| b8={dt8:5.1f}s ({row['b8_eff_tok_s']:5.1f} t/s, ~{row['est_speedup_b8_vs_ser8']:.2f}x) "
                f"| b4={s_b4} b8={s_b8}",
                flush=True,
            )

        tot_s4_w = sum(r["ser4_wall_s"] for r in rows)
        tot_b4_w = sum(r["b4_wall_s"] for r in rows)
        tot_b8_w = sum(r["b8_wall_s"] for r in rows)
        tot_s4_t = sum(r["ser4_tokens"] for r in rows)
        tot_b4_t = sum(r["b4_tokens"] for r in rows)
        tot_b8_t = sum(r["b8_tokens"] for r in rows)
        he_rows = [r for r in rows if r["kind"] == "he"]
        gp_rows = [r for r in rows if r["kind"] == "gpqa"]
        summ = {
            "event": "summary",
            "n": len(rows),
            "ser4_total_wall_s": round(tot_s4_w, 2),
            "b4_total_wall_s": round(tot_b4_w, 2),
            "b8_total_wall_s": round(tot_b8_w, 2),
            "ser4_agg_tok_s": round(tot_s4_t / tot_s4_w, 2) if tot_s4_w else 0.0,
            "b4_agg_tok_s": round(tot_b4_t / tot_b4_w, 2) if tot_b4_w else 0.0,
            "b8_agg_tok_s": round(tot_b8_t / tot_b8_w, 2) if tot_b8_w else 0.0,
            "wall_speedup_b4_vs_ser4": round(tot_s4_w / tot_b4_w, 3) if tot_b4_w else 0.0,
            "wall_speedup_b8_vs_est_ser8": round((2.0 * tot_s4_w) / tot_b8_w, 3) if tot_b8_w else 0.0,
            "he_pass1": sum(int(r["b4_score"]["pass1"]) for r in he_rows),
            "he_pass4": sum(int(r["b4_score"]["any_pass"]) for r in he_rows),
            "he_pass8": sum(int(r["b8_score"]["any_pass"]) for r in he_rows),
            "gpqa_pass1": sum(int(r["b4_score"]["pass1"]) for r in gp_rows),
            "gpqa_maj4": sum(int(r["b4_score"]["maj_pass"]) for r in gp_rows),
            "gpqa_maj8": sum(int(r["b8_score"]["maj_pass"]) for r in gp_rows),
            "gpqa_pass8": sum(int(r["b8_score"]["any_pass"]) for r in gp_rows),
        }
        fh.write(json.dumps(summ) + "\n")
    print("\nBATCH SUMMARY:", json.dumps(summ, indent=2))
    return summ


def _summarize(rows: list[dict]) -> dict:
    tot_tok = sum(r["completion_tokens"] for r in rows)
    tot_dec_s = sum(r["completion_tokens"] / r["decode_tok_s"] for r in rows if r.get("decode_tok_s") and r["completion_tokens"])
    tot_prop = sum((r.get("mtp_drafts_proposed") or 0) for r in rows)
    tot_acc = sum((r.get("mtp_drafts_accepted") or 0) for r in rows)
    decs = [r["decode_tok_s"] for r in rows if r.get("decode_tok_s")]
    pfs = [r["prefill_tok_s"] for r in rows if r.get("prefill_tok_s")]
    ttfts = [r["ttft_s"] for r in rows if r.get("ttft_s")]
    return {
        "event": "summary",
        "n": len(rows),
        "passed": sum(int(r["pass"]) for r in rows),
        "pass_rate": round(sum(int(r["pass"]) for r in rows) / len(rows), 4) if rows else 0.0,
        "total_wall_s": round(sum(r["wall_s"] for r in rows), 2),
        "total_reasoning_tokens": sum(r["reasoning_tokens"] for r in rows),
        "total_completion_tokens": tot_tok,
        "med_ttft_ms": round(1000.0 * statistics.median(ttfts), 1) if ttfts else None,
        "med_prefill_tok_s": round(statistics.median(pfs), 1) if pfs else None,
        "med_decode_tok_s": round(statistics.median(decs), 2) if decs else None,
        "agg_decode_tok_s": round(tot_tok / tot_dec_s, 2) if tot_dec_s else None,
        "accept_pct": round(100.0 * tot_acc / tot_prop, 2) if tot_prop else None,
    }


def compare(a_path: Path, b_path: Path) -> None:
    def load(p):
        return {r["id"]: r for r in map(json.loads, p.read_text().splitlines()) if r.get("event") == "case"}
    a, b = load(a_path), load(b_path)
    common = sorted(set(a) & set(b))
    sa, sb = _summarize([a[i] for i in common]), _summarize([b[i] for i in common])
    wins = sum(int(b[i]["pass"] and not a[i]["pass"]) for i in common)
    losses = sum(int(not b[i]["pass"] and a[i]["pass"]) for i in common)
    k = wins + losses
    pval = min(1.0, 2.0 * sum(math.comb(k, j) for j in range(min(wins, losses) + 1)) / (2 ** k)) if k else 1.0
    print(f"A ({a_path.name}): {sa['passed']}/{sa['n']} ({100*sa['pass_rate']:.1f}%) wall={sa['total_wall_s']}s med_dec={sa['med_decode_tok_s']} agg_dec={sa['agg_decode_tok_s']} acc={sa['accept_pct']}% med_ttft={sa['med_ttft_ms']}ms")
    print(f"B ({b_path.name}): {sb['passed']}/{sb['n']} ({100*sb['pass_rate']:.1f}%) wall={sb['total_wall_s']}s med_dec={sb['med_decode_tok_s']} agg_dec={sb['agg_decode_tok_s']} acc={sb['accept_pct']}% med_ttft={sb['med_ttft_ms']}ms")
    print(f"Paired: +{wins}/-{losses} (McNemar p={pval:.3f}) | Wall speedup A/B = {sa['total_wall_s']/sb['total_wall_s']:.2f}x | Decode speedup = {sb['agg_decode_tok_s']/sa['agg_decode_tok_s']:.2f}x")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--suite", choices=["humaneval_plus", "bfcl", "batch"])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model-id", default="qwen4-35b-a3b-turbo")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--think-budget-reserve", type=int, default=0)
    ap.add_argument("--think-loop-min-tokens", type=int, default=0)
    ap.add_argument("--think-loop-repeat-12gram", type=int, default=0)
    ap.add_argument("--skip-serial", action="store_true")
    ap.add_argument("--compare", nargs=2, type=Path)
    args = ap.parse_args()
    if args.compare:
        compare(args.compare[0], args.compare[1])
        return 0
    if not HE_CACHE.exists():
        build_humaneval_plus()
    if not BFCL_CACHE.exists():
        build_bfcl()
    if args.build_only:
        return 0
    if not args.suite or not args.out:
        raise SystemExit("--suite and --out required")
    if args.suite == "humaneval_plus":
        run_humaneval_plus(
            args.url,
            args.model_id,
            args.out,
            think_budget_reserve=args.think_budget_reserve,
            think_loop_min_tokens=args.think_loop_min_tokens,
            think_loop_repeat_12gram=args.think_loop_repeat_12gram,
        )
    elif args.suite == "bfcl":
        run_bfcl(args.url, args.model_id, args.out)
    else:
        run_batch_compare(
            args.url,
            args.model_id,
            args.out,
            think_budget_reserve=args.think_budget_reserve,
            think_loop_min_tokens=args.think_loop_min_tokens,
            think_loop_repeat_12gram=args.think_loop_repeat_12gram,
            skip_serial=args.skip_serial,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
