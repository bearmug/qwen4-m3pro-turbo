#!/usr/bin/env python3
"""Run / compare / gate the sealed Phase 2 eval suite (temperature 0, auto-graded).

Run:      run_phase2_eval.py --suite fast --backend turbo --out runs/base.jsonl
Compare:  run_phase2_eval.py --compare A.jsonl B.jsonl
Gate:     run_phase2_eval.py --gate BASELINE.jsonl CANDIDATE.jsonl
"""
import argparse
import http.client
import json
import math
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_phase2_eval as B  # noqa: E402

DEFAULT_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp"))
DEFAULT_MTP = "artifacts/distill_r3/mtp_override.safetensors"
SUITE_FILES = {"fast": B.FAST_NAME, "release": B.RELEASE_NAME}
GATE_OVERALL_PP = 2.0
GATE_CATEGORY_PP = 8.0
RESPONSE_TRUNC = 4000
REQUEST_TIMEOUT_S = 300.0


# ---------------------------------------------------------------------------
# Suite loading
# ---------------------------------------------------------------------------

def load_suite(suite, evals_dir=HERE):
    """Verify MANIFEST.sha256 (hard fail on mismatch) and return (tasks, manifest)."""
    try:
        manifest = B.verify_manifest(evals_dir)
    except ValueError as exc:
        raise SystemExit(f"SEALED SUITE INTEGRITY FAILURE: {exc}")
    data = json.loads((Path(evals_dir) / SUITE_FILES[suite]).read_text(encoding="utf-8"))
    return data["tasks"], manifest


# ---------------------------------------------------------------------------
# Streaming request
# ---------------------------------------------------------------------------

def stream_chat(base_url, payload, headers=None, timeout=REQUEST_TIMEOUT_S):
    """POST a streaming chat completion; return the accumulated response dict."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
                                 headers=hdrs, method="POST")
    begin = time.monotonic()
    reasoning, content, calls = [], [], {}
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
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name") and fn["name"] != slot["name"]:
                        slot["name"] += fn["name"]
                    if fn.get("arguments") is not None:
                        a = fn["arguments"]
                        slot["arguments"] += a if isinstance(a, str) else json.dumps(a)
    except urllib.error.HTTPError as exc:
        error = f"http_{exc.code}:{exc.read().decode('utf-8', errors='replace')[:300]}"
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError, TimeoutError) as exc:
        error = f"transport_error:{exc}"[:300]
    tool_calls = [{"id": s["id"] or f"call_{i}", "type": "function", "function": {"name": s["name"], "arguments": s["arguments"]}}
                  for i, s in sorted(calls.items())]
    return {"reasoning": "".join(reasoning), "content": "".join(content), "tool_calls": tool_calls, "finish_reason": finish,
            "usage": usage, "error": error, "wall_s": time.monotonic() - begin}


def build_payload(task, model_id, args):
    payload = {
        "model": model_id,
        "messages": task["messages"],
        "max_tokens": args.n_predict,
        "temperature": args.temperature,
        "reasoning_effort": args.reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if task.get("tools"):
        payload["tools"] = task["tools"]
    return payload


def make_case(task, resp):
    usage = resp["usage"] or {}
    details = usage.get("completion_tokens_details") or {}
    proposed, accepted = usage.get("mtp_drafts_proposed"), usage.get("mtp_drafts_accepted")
    if resp["error"]:
        passed, reason = False, resp["error"]
    else:
        passed, reason = B.grade_task(task, resp["content"], resp["tool_calls"], resp["finish_reason"] or "unknown")
    text = resp["content"]
    if resp["tool_calls"]:
        text = (text + "\n" if text else "") + "TOOL_CALLS: " + json.dumps(resp["tool_calls"], ensure_ascii=False)
    return {
        "id": task["id"], "category": task["category"], "stratum": task.get("stratum"),
        "pass": bool(passed), "reason": reason, "finish_reason": resp["finish_reason"],
        "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens", 0),
        "reasoning_tokens": details.get("reasoning_tokens", 0) or 0,
        "wall_s": round(resp["wall_s"], 4),
        "prefill_tok_s": usage.get("prompt_tokens_per_second"), "decode_tok_s": usage.get("generation_tokens_per_second"),
        "mtp_drafts_proposed": proposed, "mtp_drafts_accepted": accepted,
        "mtp_accept": (accepted / proposed) if proposed else None,
        "response": text[:RESPONSE_TRUNC],
    }


# ---------------------------------------------------------------------------
# Statistics / reporting
# ---------------------------------------------------------------------------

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


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def load_results(path):
    """Parse a results JSONL -> {'start':..., 'cases': {id: row}, 'summary': row or None}."""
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


def _pct(x):
    return "n/a" if x is None else f"{100 * x:5.1f}%"


def compare(path_a, path_b, out=print):
    ra, rb = load_results(path_a), load_results(path_b)
    ids_a, ids_b = set(ra["cases"]), set(rb["cases"])
    common = sorted(ids_a & ids_b)
    if ids_a != ids_b:
        out(f"WARNING: task sets differ (only A: {len(ids_a - ids_b)}, only B: {len(ids_b - ids_a)}); comparing {len(common)} common tasks")
    ca = [ra["cases"][i] for i in common]
    cb = [rb["cases"][i] for i in common]
    sa, sb = summarize(ca), summarize(cb)
    out(f"A: {path_a}\nB: {path_b}\n")
    out(f"{'category':24s} {'A':>16s} {'B':>16s} {'delta(pp)':>10s}")
    cats = sorted(set(sa["by_category"]) | set(sb["by_category"]))
    for cat in cats:
        da, db = sa["by_category"].get(cat), sb["by_category"].get(cat)
        fa = f"{da['passed']}/{da['n']} {_pct(da['rate'])}" if da else "-"
        fb = f"{db['passed']}/{db['n']} {_pct(db['rate'])}" if db else "-"
        dl = f"{100 * (db['rate'] - da['rate']):+.1f}" if da and db else "-"
        out(f"{cat:24s} {fa:>16s} {fb:>16s} {dl:>10s}")
    dl = 100 * (sb["pass_rate"] - sa["pass_rate"]) if sa["n"] else float("nan")
    fa_all = f"{sa['passed']}/{sa['n']} {_pct(sa['pass_rate'])}"
    fb_all = f"{sb['passed']}/{sb['n']} {_pct(sb['pass_rate'])}"
    out(f"{'OVERALL':24s} {fa_all:>16s} {fb_all:>16s} {dl:+10.1f}")
    diffs = [i for i in common if ra["cases"][i]["pass"] != rb["cases"][i]["pass"]]
    out(f"\nTasks that differ ({len(diffs)}):")
    for i in diffs:
        a, b = ra["cases"][i], rb["cases"][i]
        out(f"  {i}: A={'PASS' if a['pass'] else 'FAIL'}({a['reason']}) B={'PASS' if b['pass'] else 'FAIL'}({b['reason']})")
    return {"a": sa, "b": sb, "differ": diffs}


def gate(path_base, path_cand, out=print):
    rb, rc = load_results(path_base), load_results(path_cand)
    ids_b, ids_c = set(rb["cases"]), set(rc["cases"])
    common = sorted(ids_b & ids_c)
    if not common:
        raise SystemExit("gate: no common task ids between baseline and candidate")
    if ids_b != ids_c:
        out(f"WARNING: task sets differ (only baseline: {len(ids_b - ids_c)}, only candidate: {len(ids_c - ids_b)}); gating on {len(common)} common tasks")
    cb = [rb["cases"][i] for i in common]
    cc = [rc["cases"][i] for i in common]
    sb, sc = summarize(cb), summarize(cc)
    out(f"RULE: PASS iff candidate overall pass rate >= baseline - {GATE_OVERALL_PP:.1f} pp AND no category drops by more than {GATE_CATEGORY_PP:.1f} pp.")
    out(f"baseline : {path_base}\ncandidate: {path_cand}\n")
    eps = 1e-9
    overall_delta = 100 * (sc["pass_rate"] - sb["pass_rate"])
    overall_ok = overall_delta >= -GATE_OVERALL_PP - eps
    out(f"overall: baseline {sb['passed']}/{sb['n']} ({100 * sb['pass_rate']:.1f}%) -> candidate {sc['passed']}/{sc['n']} ({100 * sc['pass_rate']:.1f}%)  delta {overall_delta:+.1f} pp  [{'ok' if overall_ok else 'VIOLATION'}]")
    cat_ok, cat_deltas = True, {}
    for cat in sorted(sb["by_category"]):
        db, dc = sb["by_category"][cat], sc["by_category"].get(cat)
        if dc is None:
            continue
        d = 100 * (dc["rate"] - db["rate"])
        cat_deltas[cat] = d
        ok = d >= -GATE_CATEGORY_PP - eps
        cat_ok &= ok
        out(f"  {cat:24s} {db['passed']:>3}/{db['n']:<3} -> {dc['passed']:>3}/{dc['n']:<3} delta {d:+6.1f} pp  [{'ok' if ok else 'VIOLATION'}]")
    bcount = sum(1 for i in common if rb["cases"][i]["pass"] and not rc["cases"][i]["pass"])
    ccount = sum(1 for i in common if not rb["cases"][i]["pass"] and rc["cases"][i]["pass"])
    p = mcnemar_exact(bcount, ccount)
    out(f"\npaired discordant: b (baseline pass, candidate fail) = {bcount}, c (baseline fail, candidate pass) = {ccount}; McNemar exact two-sided p = {p:.4f}")
    rt_b, rt_c = sb["total_reasoning_tokens"], sc["total_reasoning_tokens"]
    ratio = (rt_c / rt_b) if rt_b else None
    out(f"reasoning tokens: baseline {rt_b}, candidate {rt_c}, ratio candidate/baseline = {'n/a' if ratio is None else f'{ratio:.3f}'}")
    speed = (sb["total_wall_s"] / sc["total_wall_s"]) if sc["total_wall_s"] else None
    out(f"wall-clock: baseline {sb['total_wall_s']:.1f}s, candidate {sc['total_wall_s']:.1f}s, speedup = {'n/a' if speed is None else f'{speed:.3f}x'}")
    verdict = overall_ok and cat_ok
    out(f"\nVERDICT: {'PASS' if verdict else 'FAIL'}")
    return {"verdict": verdict, "overall_delta_pp": overall_delta, "category_delta_pp": cat_deltas, "b": bcount, "c": ccount,
            "p_value": p, "reasoning_ratio": ratio, "speedup": speed}


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def check_no_active_gpu_servers():
    res = subprocess.run(["pgrep", "-fl", "llama-server|omlx|qwen4_engine"], capture_output=True, text=True, timeout=5)
    if res.returncode == 0 and res.stdout.strip():
        raise SystemExit(f"refusing to launch: active GPU process detected:\n{res.stdout.strip()}")


def wait_healthy(base_url, proc, timeout_s):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with opener.open(base_url + "/health", timeout=2) as r:
                data = json.loads(r.read().decode("utf-8"))
            if data.get("status") == "healthy" and (data.get("engine_pool") or {}).get("loaded_count", 1) >= 1:
                return time.monotonic() - start
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError):
            time.sleep(0.2)
    raise RuntimeError(f"server never became healthy within {timeout_s}s")


def stop_process(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


def parse_only_ids(raw):
    if not raw:
        return None
    ids = {x.strip() for chunk in raw for x in chunk.split(",") if x.strip()}
    return ids or None


def build_parser():
    ap = argparse.ArgumentParser(description="Sealed Phase 2 eval runner / comparator / gate")
    ap.add_argument("--suite", choices=["fast", "release"], default="fast")
    ap.add_argument("--backend", choices=["turbo", "omlx", "url"], default="turbo")
    ap.add_argument("--url", help="base URL of a running OpenAI-compatible server (backend=url)")
    ap.add_argument("--model-id", default=None, help="model name sent in requests (default: model-dir name / 'qwen4')")
    ap.add_argument("--out", type=Path, help="output JSONL path")
    ap.add_argument("--resume", action="store_true", help="append to an existing --out, skipping completed ids")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default="low", choices=("low", "high", "xhigh", "off"))
    ap.add_argument("--ctx-size", type=int, default=16384)
    ap.add_argument("--n-predict", type=int, default=2048)
    ap.add_argument("--mtp-override", default=DEFAULT_MTP)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--engine", type=Path, default=ENGINE_ROOT / "build" / "qwen4_engine")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--load-timeout", type=float, default=240.0)
    ap.add_argument("--only-ids", action="append", help="comma-separated task ids (repeatable)")
    ap.add_argument("--evals-dir", type=Path, default=HERE)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--gate", nargs=2, metavar=("BASELINE", "CANDIDATE"))
    return ap


def emit(fh, event, **fields):
    fh.write(json.dumps({"ts": time.time(), "event": event, **fields}, ensure_ascii=False) + "\n")
    fh.flush()


def run_suite(args, tasks, manifest, base_url, fh, cmd=None, load_s=None):
    model_id = args.model_id or (args.model_dir.name if args.backend == "turbo" else "qwen4")
    headers = {"X-oMLX-Cache-Store": "off"}
    done = set()
    if args.resume and args.out.exists():
        done = set(load_results(args.out)["cases"])
    todo = [t for t in tasks if t["id"] not in done]
    for i, task in enumerate(todo, 1):
        resp = stream_chat(base_url, build_payload(task, model_id, args), headers, REQUEST_TIMEOUT_S)
        case = make_case(task, resp)
        emit(fh, "case", **case)
        print(f"[{i}/{len(todo)}] {case['id']} {'PASS' if case['pass'] else 'FAIL'} ({case['reason']}) "
              f"finish={case['finish_reason']} tok={case['completion_tokens']} think={case['reasoning_tokens']} wall={case['wall_s']:.1f}s", flush=True)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.compare:
        compare(*args.compare)
        return 0
    if args.gate:
        return 0 if gate(*args.gate)["verdict"] else 1
    if args.out is None:
        raise SystemExit("--out is required when running a suite")
    if args.backend == "omlx":
        raise SystemExit("backend 'omlx' is not supported by this runner (oMLX parity is handled by the Holdout harness). "
                         "Start an oMLX server yourself and use --backend url --url http://127.0.0.1:PORT")
    if args.backend == "url" and not args.url:
        raise SystemExit("--backend url requires --url")
    tasks, manifest = load_suite(args.suite, args.evals_dir)
    only = parse_only_ids(args.only_ids)
    if only is not None:
        unknown = only - {t["id"] for t in tasks}
        if unknown:
            raise SystemExit(f"unknown ids for suite {args.suite}: {sorted(unknown)[:5]}")
        tasks = [t for t in tasks if t["id"] in only]
    out_path = args.out if args.out.is_absolute() else Path.cwd() / args.out
    if out_path.exists() and not args.resume:
        raise SystemExit(f"refusing to overwrite existing {out_path} (use --resume to continue it)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out = out_path
    proc, srv_log, cmd = None, None, None
    mode = "a" if args.resume and out_path.exists() else "w"
    try:
        with out_path.open(mode, encoding="utf-8") as fh:
            if args.backend == "turbo":
                if not args.engine.is_file():
                    raise SystemExit(f"engine binary not found: {args.engine}")
                check_no_active_gpu_servers()
                port = args.port or find_free_port()
                base_url = f"http://127.0.0.1:{port}"
                mtp = Path(args.mtp_override)
                mtp = mtp if mtp.is_absolute() else ENGINE_ROOT / mtp
                cmd = [str(args.engine), "--model", str(args.model_dir), "--serve", "--host", "127.0.0.1", "--port", str(port),
                       "--max-seq", str(args.ctx_size), "--python", sys.executable, "--mtp-override", str(mtp)]
                srv_log = out_path.with_suffix(".server.log").open("w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            else:
                base_url = args.url.rstrip("/")
            emit(fh, "start" if mode == "w" else "resume", suite=args.suite, backend=args.backend, base_url=base_url, cmd=cmd,
                 temperature=args.temperature, reasoning_effort=args.reasoning_effort, ctx_size=args.ctx_size,
                 n_predict=args.n_predict, n_tasks=len(tasks), manifest=manifest, model_dir=str(args.model_dir))
            load_s = wait_healthy(base_url, proc, args.load_timeout) if proc is not None else None
            if load_s is not None:
                emit(fh, "ready", load_s=load_s)
            run_suite(args, tasks, manifest, base_url, fh)
            fh.flush()
            cases = list(load_results(out_path)["cases"].values())
            summ = summarize(cases)
            emit(fh, "summary", **summ)
    finally:
        stop_process(proc)
        if srv_log is not None:
            srv_log.close()
    print(f"\noverall {summ['passed']}/{summ['n']} ({100 * summ['pass_rate']:.1f}%)")
    for cat, d in sorted(summ["by_category"].items()):
        print(f"  {cat:24s} {d['passed']}/{d['n']}")
    print(f"median decode tok/s={summ['median_decode_tok_s']} prefill tok/s={summ['median_prefill_tok_s']} "
          f"thinking tokens={summ['total_reasoning_tokens']} wall={summ['total_wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
