#!/usr/bin/env python3
"""Rejection-sample shortest-correct self-generated Qwen4-35B-A3B traces (ToS-clean self-distillation).

Pass 1: brevity-nudged greedy; Pass 2: brevity-nudged temp 0.6 seed 42; Pass 3: un-nudged greedy.
The temporary brevity system message is STRIPPED from the saved record: prompt_ids are rendered from the
standard un-nudged task messages, response_ids from the verified assistant turn.
"""
import os
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "tools"))
import build_phase2_eval as B  # noqa: E402
import run_phase2_eval as R  # noqa: E402

DEFAULT_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp"))
DEFAULT_MTP = "artifacts/distill_r3/mtp_override.safetensors"
NUDGE = ("Think very briefly inside <think> (aim for 15-50 words, no repetition or redundant re-checking), "
         "then immediately give the exact final answer.")
THINK_OPEN_ID = 248068
IM_END_ID = 248046
REASONING_EFFORT = "low"
PASSES = {
    1: dict(nudge=True, temperature=0.0, max_tokens=768, seed=None),
    2: dict(nudge=True, temperature=0.6, max_tokens=1024, seed=42),
    3: dict(nudge=False, temperature=0.0, max_tokens=1536, seed=None),
}


def nudged_messages(messages):
    return [{"role": "system", "content": NUDGE}] + list(messages)


def strip_nudge(messages):
    """Remove the temporary brevity system message (exact-match, leading position only)."""
    msgs = list(messages)
    if msgs and msgs[0].get("role") == "system" and msgs[0].get("content") == NUDGE:
        msgs = msgs[1:]
    return msgs


def build_payload(task, model_id, spec):
    msgs = nudged_messages(task["messages"]) if spec["nudge"] else list(task["messages"])
    payload = {
        "model": model_id, "messages": msgs, "max_tokens": spec["max_tokens"], "temperature": spec["temperature"],
        "reasoning_effort": REASONING_EFFORT, "stream": True, "stream_options": {"include_usage": True},
    }
    if spec["seed"] is not None:
        payload["seed"] = spec["seed"]
    if task.get("tools"):
        payload["tools"] = task["tools"]
    return payload


def render_example(tok, encoder_cls, task, reasoning, content, tool_calls):
    """Return (prompt_ids, response_ids, reasoning_tokens, visible_tokens) from the UN-nudged prompt + assistant turn."""
    enc = encoder_cls(tok)
    base = strip_nudge(task["messages"])
    tools = task.get("tools")
    prompt_ids = enc.render_tokens(base, tools, add_generation_prompt=True, reasoning_effort=REASONING_EFFORT)
    asst = {"role": "assistant", "content": content or "", "reasoning_content": (reasoning or "").strip()}
    if tool_calls:
        asst["tool_calls"] = tool_calls
    full = enc.render_tokens(base + [asst], tools, add_generation_prompt=False, reasoning_effort=REASONING_EFFORT)
    if full[:len(prompt_ids)] != prompt_ids:
        raise ValueError("prompt/full prefix mismatch")
    resp = full[len(prompt_ids):]
    # encoder appends a non-trainable "\n" after <|im_end|>; response ends exactly at <|im_end|>
    while resp and resp[-1] != IM_END_ID:
        resp = resp[:-1]
    if not resp or prompt_ids[-1] != THINK_OPEN_ID:
        raise ValueError("misaligned boundaries")
    think_close = tok.tokenize_segment("</think>", allow_special=True)[0]
    try:
        reasoning_tokens = resp.index(think_close)
    except ValueError:
        reasoning_tokens = len(resp)
    visible = max(0, len(resp) - reasoning_tokens - 2)
    return prompt_ids, resp, reasoning_tokens, visible


def make_record(tok, encoder_cls, task, source_pass, resp):
    p, r, rt, vt = render_example(tok, encoder_cls, task, resp["reasoning"], resp["content"], resp["tool_calls"])
    return {"id": task["id"], "category": task["category"], "source_pass": source_pass, "prompt_ids": p,
            "response_ids": r, "reasoning_tokens": rt, "visible_tokens": vt, "total_len": len(p) + len(r)}


def attempt(task, base_url, model_id, spec):
    payload = build_payload(task, model_id, spec)
    resp = R.stream_chat(base_url, payload)
    if resp["error"]:
        return False, resp["error"], resp
    ok, reason = B.grade_task(task, resp["content"], resp["tool_calls"], resp["finish_reason"] or "unknown")
    return bool(ok), reason, resp


def summarize(records, n_tasks, n_failed):
    rt = [r["reasoning_tokens"] for r in records]
    by_pass = {p: sum(1 for r in records if r["source_pass"] == p) for p in (1, 2, 3)}
    return {
        "n_tasks": n_tasks, "n_kept": len(records), "n_failed": n_failed,
        "pass_rate": (len(records) / n_tasks) if n_tasks else 0.0,
        "median_reasoning_tokens": statistics.median(rt) if rt else None,
        "mean_reasoning_tokens": (sum(rt) / len(rt)) if rt else None,
        "by_pass": by_pass,
    }


def load_jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--engine", type=Path, default=Path("build/qwen4_engine"))
    ap.add_argument("--mtp-override", default=DEFAULT_MTP)
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--max-tasks", type=int, default=0, help="0 = all")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--load-timeout", type=float, default=600.0)
    args = ap.parse_args(argv)

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))["tasks"]
    if args.max_tasks > 0:
        tasks = tasks[:args.max_tasks]
    engine = args.engine if args.engine.is_absolute() else ROOT / args.engine
    if not engine.is_file():
        raise SystemExit(f"engine binary not found: {engine}")
    out_path = args.out if args.out.is_absolute() else Path.cwd() / args.out
    fail_path = out_path.with_suffix(".failed.jsonl")
    if out_path.exists() and not args.resume:
        raise SystemExit(f"refusing to overwrite {out_path} (use --resume)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = load_jsonl(out_path) if args.resume else []
    failed = load_jsonl(fail_path) if args.resume else []
    done = {r["id"] for r in records} | {r["id"] for r in failed}

    from qwen4_chat_helper import load_encoding
    tok, encoder_cls = load_encoding(args.model_dir)

    todo = [t for t in tasks if t["id"] not in done]
    proc, srv_log = None, None
    mode = "a" if args.resume else "w"
    try:
        R.check_no_active_gpu_servers()
        port = args.port or R.find_free_port()
        base_url = f"http://127.0.0.1:{port}"
        mtp = Path(args.mtp_override)
        mtp = mtp if mtp.is_absolute() else ROOT / mtp
        cmd = [str(engine), "--model", str(args.model_dir), "--serve", "--host", "127.0.0.1", "--port", str(port),
               "--max-seq", str(args.ctx_size), "--python", sys.executable, "--mtp-override", str(mtp)]
        srv_log = out_path.with_suffix(".server.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        load_s = R.wait_healthy(base_url, proc, args.load_timeout)
        print(f"server ready in {load_s:.1f}s; {len(todo)} tasks to do ({len(done)} already done)", flush=True)
        model_id = args.model_dir.name
        t0 = time.monotonic()
        with out_path.open(mode, encoding="utf-8") as fh, fail_path.open(mode, encoding="utf-8") as ff:
            for i, task in enumerate(todo, start=1 + len(done)):
                kept = None
                for p in (1, 2, 3):
                    ok, reason, resp = attempt(task, base_url, model_id, PASSES[p])
                    if ok:
                        try:
                            kept = make_record(tok, encoder_cls, task, p, resp)
                        except ValueError as exc:
                            print(f"  render error {task['id']} pass={p}: {exc}", flush=True)
                            continue
                        break
                if kept is None:
                    failed.append({"id": task["id"], "category": task["category"]})
                    ff.write(json.dumps(failed[-1]) + "\n")
                    ff.flush()
                    print(f"[{i}/{len(tasks)}] {task['id']} FAIL (all 3 passes)", flush=True)
                    continue
                records.append(kept)
                fh.write(json.dumps(kept) + "\n")
                fh.flush()
                print(f"[{i}/{len(tasks)}] {task['id']} PASS pass={kept['source_pass']} "
                      f"think={kept['reasoning_tokens']} vis={kept['visible_tokens']}", flush=True)
        summ = summarize(records, len(done) + len(todo), len(failed))
        summ["wall_s"] = round(time.monotonic() - t0, 1)
        print("SUMMARY " + json.dumps(summ), flush=True)
    finally:
        R.stop_process(proc)
        if srv_log is not None:
            srv_log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
