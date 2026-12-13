#!/usr/bin/env python3
"""Greedy (temperature 0) Holdout v1 runner for Turbo engine or oMLX, plus --compare."""

import os
import argparse
import http.client
import json
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parent.parent
SPRINT_DIR = Path(os.environ.get("QWEN4_HOLDOUT_DIR", "./holdout_v1"))
DEFAULT_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp"))
DEFAULT_HOLDOUT = SPRINT_DIR / "qwen4_holdout_v1.json"
OMLX_BIN = "/opt/homebrew/bin/omlx"
REQUEST_TIMEOUT_S = 120.0
REASONING_CHARS = 4000

sys.path.insert(0, str(SPRINT_DIR))
import qwen4_eval  # noqa: E402
import qwen4_omlx_holdout_run as holdout_ref  # noqa: E402


# ---------------------------------------------------------------- payload / SSE

def build_payload(model_id, messages, max_tokens, temperature, reasoning_effort):
    body = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0 if temperature <= 0 else float(temperature),
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature > 0:
        body.update({"top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 318})
    return body


def _err_result(cached, task, reason, begin):
    return {
        "n_prompt": None, "cache_n": None, "prefill_tok_s": None, "ttft_s": None,
        "decode_tok_s": None, "wall_s": time.monotonic() - begin,
        "behavior": False if task is not None else None,
        "transport": False if task is not None else None,
        "error_reason": reason, "stop_type": "error", "n_decoded": 0,
        "reasoning_tokens": 0, "visible_text": "", "reasoning_text": "",
    }


def parse_stream(lines, task, begin=None, now=time.monotonic, stopped=None):
    """Consume SSE byte lines; return result dict (graded when task is not None)."""
    begin = now() if begin is None else begin
    first = None
    reasoning_pieces, visible_pieces = [], []
    finish_reason = None
    usage = {}
    for line in lines:
        if stopped is not None and stopped.is_set():
            raise RuntimeError("request_timeout_or_guard_stop")
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        row = json.loads(payload)
        if "error" in row:
            raise ValueError(f"server_error:{row['error']}")
        if row.get("usage"):
            usage = row["usage"]
        choices = row.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        if choice.get("finish_reason") is not None:
            finish_reason = choice["finish_reason"]
        delta = choice.get("delta") or {}
        r_part, c_part = delta.get("reasoning_content"), delta.get("content")
        if (r_part or c_part) and first is None:
            first = now()
        if r_part:
            reasoning_pieces.append(r_part)
        if c_part:
            visible_pieces.append(c_part)

    wall_s = now() - begin
    reasoning_text = "".join(reasoning_pieces)
    visible_text = "".join(visible_pieces)
    if not reasoning_text and ("<think>" in visible_text or "</think>" in visible_text):
        reasoning_text, visible_text, saw_end = holdout_ref._split_inline_think(visible_text)
        saw_start = True
    else:
        saw_start = bool(reasoning_text)
        saw_end = bool(reasoning_text and visible_text.strip())

    stop_type = {"stop": "eos", "length": "limit"}.get(finish_reason, finish_reason or "unknown")
    can_evaluate = saw_end or not saw_start
    eval_text = visible_text if can_evaluate else ("<think>" + reasoning_text)
    if task is not None:
        behavior, transport, _parsed, error_reason = qwen4_eval.grade_response(
            task, eval_text, saw_end, stop_type
        )
    else:
        behavior = transport = error_reason = None

    n_decoded = usage.get("completion_tokens", 0)
    pt = usage.get("prompt_tokens_details") or {}
    ct = usage.get("completion_tokens_details") or {}
    client_ttft = None if first is None else first - begin
    server_ttft = usage.get("time_to_first_token")
    return {
        "n_prompt": usage.get("prompt_tokens"),
        "cache_n": pt.get("cached_tokens"),
        "prefill_tok_s": usage.get("prompt_tokens_per_second"),
        "ttft_s": server_ttft if server_ttft is not None else client_ttft,
        "decode_tok_s": usage.get("generation_tokens_per_second"),
        "wall_s": wall_s,
        "behavior": behavior,
        "transport": transport,
        "error_reason": error_reason,
        "stop_type": stop_type,
        "n_decoded": n_decoded,
        "reasoning_tokens": ct.get("reasoning_tokens") or 0,
        "visible_text": visible_text if can_evaluate else "",
        "reasoning_text": reasoning_text,
    }


def run_case(send, model_id, task, messages, cached, n_predict, reasoning_effort,
             temperature, request_deadline, stopped):
    begin = time.monotonic()
    request_deadline[0] = begin + REQUEST_TIMEOUT_S
    headers = {"Content-Type": "application/json"}
    if not cached:
        headers["X-oMLX-Cache-Store"] = "off"
    body = build_payload(model_id, messages, n_predict, temperature, reasoning_effort)
    try:
        with send("/v1/chat/completions", body, headers=headers, timeout=REQUEST_TIMEOUT_S) as resp:
            res = parse_stream(resp, task, begin=begin, stopped=stopped)
    except (urllib.error.HTTPError, urllib.error.URLError, http.client.HTTPException, OSError) as exc:
        if stopped.is_set():
            raise RuntimeError("request_timeout_or_guard_stop") from exc
        if isinstance(exc, urllib.error.HTTPError):
            reason = f"http_{exc.code}:{exc.read().decode('utf-8', errors='replace')[:300]}"
        else:
            reason = f"transport_error:{exc}"[:300]
        return _err_result(cached, task, reason, begin)
    except ValueError as exc:
        if stopped.is_set():
            raise RuntimeError("request_timeout_or_guard_stop") from exc
        return _err_result(cached, task, str(exc)[:300], begin)
    if stopped.is_set():
        raise RuntimeError("request_timeout_or_guard_stop")
    return res


# ---------------------------------------------------------------- compare

def load_case_events(path):
    cases = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("event") == "case" and row.get("phase") in ("cold", "warm_cold_control", "warm"):
            cases[(row["phase"], row["id"])] = row
    return cases


def _score(cases, phases):
    rows = [r for (ph, _), r in cases.items() if ph in phases]
    return {
        "n": len(rows),
        "behavior": sum(1 for r in rows if r.get("behavior")),
        "transport": sum(1 for r in rows if r.get("transport")),
    }


def _res(r):
    if r is None:
        return "MISSING"
    b = "PASS" if r.get("behavior") else "FAIL"
    t = "ok" if r.get("transport") else "bad"
    return f"{b}/{t} ({r.get('reason', r.get('error_reason'))})"


def compare_files(path_a, path_b, out=print):
    a, b = load_case_events(path_a), load_case_events(path_b)
    out(f"A={path_a}\nB={path_b}")
    for label, phases in (("cold", ("cold",)), ("warm", ("warm",)), ("warm_cold_control", ("warm_cold_control",))):
        sa, sb = _score(a, phases), _score(b, phases)
        out(
            f"{label}: A behavior {sa['behavior']}/{sa['n']} transport {sa['transport']}/{sa['n']} | "
            f"B behavior {sb['behavior']}/{sb['n']} transport {sb['transport']}/{sb['n']}"
        )
    keys = sorted(set(a) | set(b))
    out("\nDisagreements (id, A, B):")
    n_dis = 0
    for k in keys:
        ra, rb = a.get(k), b.get(k)
        if ra is None or rb is None or bool(ra.get("behavior")) != bool(rb.get("behavior")) \
                or bool(ra.get("transport")) != bool(rb.get("transport")):
            n_dis += 1
            out(f"  [{k[0]}] {k[1]} | A: {_res(ra)} | B: {_res(rb)}")
    if not n_dis:
        out("  (none)")
    out("\nvisible_text byte-identical per task:")
    identical = 0
    both = 0
    for k in keys:
        ra, rb = a.get(k), b.get(k)
        if ra is None or rb is None:
            continue
        both += 1
        same = ra.get("visible_text", "").encode("utf-8") == rb.get("visible_text", "").encode("utf-8")
        identical += same
        out(f"  [{k[0]}] {k[1]}: {'IDENTICAL' if same else 'DIFFERENT'}")
    out(f"identical {identical}/{both}")
    return {"disagreements": n_dis, "identical": identical, "compared": both}


# ---------------------------------------------------------------- runner

def find_free_loopback_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def check_no_active_gpu_servers():
    res = subprocess.run(["pgrep", "-fl", "llama-server|omlx|qwen4_engine"],
                         capture_output=True, text=True, timeout=5)
    if res.returncode == 0 and res.stdout.strip():
        raise SystemExit(f"refusing to launch: active GPU process detected:\n{res.stdout.strip()}")


def write_omlx_configs(base_dir, model_dir, model_id, port, ctx_size, temperature):
    holdout_ref._write_omlx_runtime_configs(
        base_dir=base_dir, model_dir=model_dir, model_id=model_id, port=port,
        ctx_size=ctx_size, mtp_depth="3", ple_offload=True, memory_guard="balanced",
        chunked_prefill=False,
    )
    sp = base_dir / "settings.json"
    settings = json.loads(sp.read_text(encoding="utf-8"))
    settings["sampling"]["temperature"] = float(temperature)
    sp.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def omlx_command(runtime_dir, port):
    return [
        OMLX_BIN, "serve", "--base-path", str(runtime_dir), "--model-dir", str(runtime_dir / "models"),
        "--host", "127.0.0.1", "--port", str(port), "--max-concurrent-requests", "1",
        "--embedding-batch-size", "1", "--memory-guard", "balanced",
        "--paged-ssd-cache-dir", str(runtime_dir / "paged_ssd_cache"),
        "--paged-ssd-cache-max-size", "2GB", "--hot-cache-max-size", "0",
        "--initial-cache-blocks", "16", "--no-hf-cache", "--headless",
        "--sse-keepalive-mode", "off", "--log-level", "info",
    ]


def turbo_command(args, port):
    return [
        str(args.engine), "--model", str(args.model_dir), "--serve", "--host", "127.0.0.1",
        "--port", str(port), "--max-seq", str(args.ctx_size),
        "--mtp-override", str(args.mtp_override), "--python", sys.executable,
    ]


def _med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def summarize_cases(rows):
    out = {}
    for phase in ("cold", "warm_cold_control", "warm"):
        ph = [r for r in rows if r.get("phase") == phase]
        out[phase] = {
            "n": len(ph),
            "behavior": sum(1 for r in ph if r.get("behavior")),
            "transport": sum(1 for r in ph if r.get("transport")),
            "median_prefill_tok_s": _med([r.get("prefill_tok_s") for r in ph]),
            "median_decode_tok_s": _med([r.get("decode_tok_s") for r in ph]),
        }
    return out


def run(args):
    if not args.engine.is_file() and args.backend == "turbo":
        raise SystemExit(f"engine binary not found: {args.engine}")
    out_path = args.out if args.out.is_absolute() else ENGINE_ROOT / args.out
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out_path}")
    check_no_active_gpu_servers()

    holdout = qwen4_eval.load_holdout(DEFAULT_HOLDOUT)
    only_ids = holdout_ref._parse_only_ids(args.only_ids)
    cold_tasks = holdout["cold_tasks"]
    warm_prefixes = holdout.get("warm_prefixes", {})
    warm_pairs = holdout.get("warm_pairs", [])
    if only_ids is not None:
        cold_tasks = [t for t in cold_tasks if t["id"] in only_ids]
        warm_pairs = [p for p in warm_pairs if p["id"] in only_ids]
        if not cold_tasks and not warm_pairs:
            raise SystemExit(f"--only-ids matched no tasks: {sorted(only_ids)}")
    if args.skip_warm:
        warm_pairs = []

    model_dir = args.model_dir.resolve()
    model_id = model_dir.name
    initial = holdout_ref.guard.metrics()
    if initial["free_percent"] < args.min_free_percent or initial["disk_gib"] < 15:
        raise SystemExit(f"memory preflight failed: {initial}")

    port = find_free_loopback_port()
    base_url = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def send(path, payload=None, headers=None, timeout=15):
        h = dict(headers or {})
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        if data is not None:
            h.setdefault("Content-Type", "application/json")
        return opener.open(urllib.request.Request(base_url + path, data=data, headers=h), timeout=timeout)

    runtime_dir = None
    if args.backend == "omlx":
        runtime_dir = Path(tempfile.mkdtemp(prefix="omlx-greedy-"))
        cmd = omlx_command(runtime_dir, port)
    else:
        cmd = turbo_command(args, port)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".server.log")
    stopped, done = threading.Event(), threading.Event()
    deadline = [time.monotonic() + 180.0]
    lock = threading.Lock()
    case_rows = []
    state = {"swap0": initial["swap_mib"]}
    proc = None
    aborted = None
    try:
        if runtime_dir is not None:
            write_omlx_configs(runtime_dir, model_dir, model_id, port, args.ctx_size, args.temperature)
        with out_path.open("x", encoding="utf-8") as fh, log_path.open("w", encoding="utf-8") as srv_log:
            def emit(event, **fields):
                with lock:
                    fh.write(json.dumps({"ts": time.time(), "event": event, **fields}, ensure_ascii=False) + "\n")
                    fh.flush()

            emit("start", backend=args.backend, temperature=args.temperature, config={
                "ctx_size": args.ctx_size, "n_predict": args.n_predict,
                "reasoning_effort": args.reasoning_effort, "model_dir": str(model_dir),
                "mtp_override": str(args.mtp_override) if args.backend == "turbo" else None,
                "mtp_depth": "3", "ple_offload": True, "chunked_prefill": False,
                "only_ids": sorted(only_ids) if only_ids else None, "skip_warm": args.skip_warm,
                "cmd": cmd, "preflight": initial,
            })
            proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, text=True,
                                    start_new_session=True)

            def safe_stop():
                if proc.poll() is None:
                    try:
                        holdout_ref.guard.stop(proc)
                    except ProcessLookupError:
                        pass

            def monitor_loop():
                while not done.wait(2.0):
                    try:
                        m = holdout_ref.guard.metrics()
                        delta = m["swap_mib"] - initial["swap_mib"]
                        if m["free_percent"] < min(15, args.min_free_percent) or delta > 1024 \
                                or time.monotonic() > deadline[0]:
                            emit("guard_stop", swap_delta=round(delta, 2), **m)
                            stopped.set()
                            safe_stop()
                            return
                    except Exception as exc:  # noqa: BLE001
                        emit("guard_error", err=str(exc))

            monitor = threading.Thread(target=monitor_loop, daemon=True)
            monitor.start()
            try:
                start = time.monotonic()
                ready = False
                while proc.poll() is None and not stopped.is_set() and time.monotonic() - start < 600:
                    try:
                        with send("/health", timeout=2) as r:
                            data = json.loads(r.read().decode("utf-8"))
                        if data.get("status") == "healthy" and (data.get("engine_pool") or {}).get("loaded_count", 0) >= 1:
                            ready = True
                            break
                    except (urllib.error.URLError, http.client.HTTPException, OSError, json.JSONDecodeError):
                        time.sleep(0.2)
                if not ready:
                    raise RuntimeError(f"server never became healthy, rc={proc.poll()}")
                deadline[0] = time.monotonic() + REQUEST_TIMEOUT_S
                emit("ready", load_s=time.monotonic() - start)

                def run_and_log(phase, task_id, task, messages, cached, n_pred, extra=None):
                    if stopped.is_set():
                        return None
                    res = run_case(send, model_id, task, messages, cached, n_pred,
                                   args.reasoning_effort, args.temperature, deadline, stopped)
                    deadline[0] = time.monotonic() + REQUEST_TIMEOUT_S
                    m = holdout_ref.guard.metrics()
                    row = {
                        "id": task_id, "phase": phase,
                        "behavior": res["behavior"], "transport": res["transport"],
                        "reason": res["error_reason"], "stop_type": res["stop_type"],
                        "visible_text": res["visible_text"],
                        "reasoning_text": res["reasoning_text"][:REASONING_CHARS],
                        "prompt_tokens": res["n_prompt"], "cached_tokens": res["cache_n"],
                        "completion_tokens": res["n_decoded"], "reasoning_tokens": res["reasoning_tokens"],
                        "ttft_s": res["ttft_s"], "prefill_tok_s": res["prefill_tok_s"],
                        "decode_tok_s": res["decode_tok_s"], "wall_s": res["wall_s"],
                        "swap_delta_mib": round(m["swap_mib"] - state["swap0"], 2),
                    }
                    if extra:
                        row.update(extra)
                    case_rows.append(row)
                    emit("case", **row)
                    print(f"[{phase}] {task_id}: beh={row['behavior']} tr={row['transport']} "
                          f"cached={row['cached_tokens']} reason={row['reason']}", flush=True)
                    return row

                for task in cold_tasks:
                    row = run_and_log("cold", task["id"], task, task["messages"], False, args.n_predict)
                    if row and row["stop_type"] != "error":
                        assert row["cached_tokens"] == 0, f"cold {task['id']} cached_tokens={row['cached_tokens']}"

                if warm_pairs:
                    for pair in warm_pairs:
                        row = run_and_log("warm_cold_control", pair["id"], pair, pair["messages"], False,
                                          args.n_predict, {"prefix_id": pair["prefix_id"]})
                        if row and row["stop_type"] != "error":
                            assert row["cached_tokens"] == 0, f"warm_cold_control {pair['id']} cached_tokens={row['cached_tokens']}"
                    for pid in sorted(warm_prefixes):
                        if not any(p["prefix_id"] == pid for p in warm_pairs):
                            continue
                        prime = [
                            {"role": "system", "content": warm_prefixes[pid]["system_prompt"]},
                            {"role": "user", "content": 'Acknowledge the context by replying with {"ready": true} only.'},
                        ]
                        run_and_log("warm_prime", f"prime_{pid}", None, prime, True,
                                    min(128, args.n_predict), {"prefix_id": pid})
                    for pair in warm_pairs:
                        row = run_and_log("warm", pair["id"], pair, pair["messages"], True,
                                          args.n_predict, {"prefix_id": pair["prefix_id"]})
                        if row and row["stop_type"] != "error":
                            assert row["cached_tokens"] is not None and row["cached_tokens"] > 0, \
                                f"warm {pair['id']} cached_tokens={row['cached_tokens']}"
                if not stopped.is_set():
                    emit("complete")
            except RuntimeError as exc:
                if not stopped.is_set():
                    raise
                aborted = str(exc)
                emit("aborted", reason=aborted)
            finally:
                done.set()
                safe_stop()
                monitor.join(timeout=8)
                emit("summary", backend=args.backend, temperature=args.temperature,
                     aborted=aborted, **summarize_cases(case_rows))
    finally:
        if proc is not None and proc.poll() is None:
            try:
                holdout_ref.guard.stop(proc)
            except Exception:  # noqa: BLE001
                pass
        if runtime_dir is not None:
            shutil.rmtree(runtime_dir, ignore_errors=True)
    return 1 if aborted else 0


def build_parser():
    ap = argparse.ArgumentParser(description="Greedy Holdout v1 runner (turbo or omlx)")
    ap.add_argument("--backend", choices=("turbo", "omlx"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--n-predict", type=int, default=1536)
    ap.add_argument("--reasoning-effort", default="low", choices=("low", "high", "xhigh", "off"))
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--engine", type=Path, default=ENGINE_ROOT / "build" / "qwen4_engine")
    ap.add_argument("--mtp-override", type=Path,
                    default=ENGINE_ROOT / "artifacts" / "distill_r3" / "mtp_override.safetensors")
    ap.add_argument("--min-free-percent", type=float, default=20)
    ap.add_argument("--skip-warm", action="store_true")
    ap.add_argument("--only-ids", action="append")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.compare:
        compare_files(*args.compare)
        return 0
    if not args.backend or not args.out:
        ap.error("--backend and --out are required unless --compare is used")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
