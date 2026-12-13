#!/usr/bin/env python3
"""Run Qwen4 Holdout v1 against qwen4_engine --serve using the immutable holdout harness."""

import argparse
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parent.parent
SPRINT_DIR = Path(os.environ.get("QWEN4_HOLDOUT_DIR", "./holdout_v1"))
DEFAULT_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp"))
DEFAULT_HOLDOUT = SPRINT_DIR / "qwen4_holdout_v1.json"

sys.path.insert(0, str(SPRINT_DIR))
import qwen4_eval  # noqa: E402
import qwen4_omlx_holdout_run as holdout_ref  # noqa: E402


def find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def check_no_active_gpu_servers() -> None:
    res = subprocess.run(
        ["pgrep", "-fl", "llama-server|omlx|qwen4_engine"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if res.returncode == 0 and res.stdout.strip():
        raise SystemExit(f"refusing to launch: active GPU process detected:\n{res.stdout.strip()}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Qwen4 Holdout v1 against standalone qwen4_engine --serve")
    ap.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    ap.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--engine", type=Path, default=ENGINE_ROOT / "build" / "qwen4_engine")
    ap.add_argument("--ctx-size", type=int, default=8192)
    ap.add_argument("--n-predict", type=int, default=1536)
    ap.add_argument("--reasoning-effort", default="low", choices=("low", "high", "xhigh", "off"))
    ap.add_argument("--port", type=int, default=0, help="127.0.0.1 port (0 = ephemeral)")
    ap.add_argument("--only-ids", action="append", help="Comma-separated cold task IDs to run")
    ap.add_argument("--warm-only-ids", action="append", help="Comma-separated warm pair IDs to run")
    ap.add_argument("--skip-cold", action="store_true")
    ap.add_argument("--skip-warm", action="store_true")
    args = ap.parse_args()

    if not args.engine.is_file():
        raise SystemExit(f"engine binary not found: {args.engine}")
    check_no_active_gpu_servers()

    holdout = qwen4_eval.load_holdout(args.holdout)
    cold_tasks = holdout["cold_tasks"]
    only_ids = holdout_ref._parse_only_ids(args.only_ids)
    if args.skip_cold:
        cold_tasks = []
    elif only_ids is not None:
        cold_tasks = [t for t in cold_tasks if t["id"] in only_ids]

    warm_prefixes = holdout.get("warm_prefixes", {})
    warm_pairs = holdout.get("warm_pairs", [])
    warm_only_ids = holdout_ref._parse_only_ids(args.warm_only_ids)
    if args.skip_warm:
        warm_pairs = []
    elif warm_only_ids is not None:
        warm_pairs = [p for p in warm_pairs if p["id"] in warm_only_ids]

    out_path = args.out if args.out.is_absolute() else (ENGINE_ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.with_suffix(".server.log")

    initial = holdout_ref.guard.metrics()
    initial_pageouts = holdout_ref.vm_pageouts()
    if initial["free_percent"] < 40 or initial["disk_gib"] < 15:
        raise SystemExit(f"memory preflight failed: {initial}")
    preflight = dict(initial)
    preflight["ok"] = True

    port = args.port if args.port > 0 else find_free_loopback_port()
    base_url = f"http://127.0.0.1:{port}"
    model_id = args.model_dir.name
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def send(path, payload=None, headers=None, timeout=90):
        req_headers = dict(headers or {})
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        if data is not None and "Content-Type" not in req_headers:
            req_headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=data,
            headers=req_headers,
            method="POST" if data is not None else "GET",
        )
        return opener.open(req, timeout=timeout)

    def emit(fh, event, **fields):
        row = {"ts": time.time(), "event": event, **fields}
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()

    cmd = [
        str(args.engine),
        "--model",
        str(args.model_dir),
        "--serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-seq",
        str(args.ctx_size),
        "--python",
        sys.executable,
    ]

    stopped = threading.Event()
    done = threading.Event()
    request_deadline = [time.monotonic() + 90.0]
    post_load = {"swap_mib": initial["swap_mib"], "pageouts": initial_pageouts, "ready": False}
    aborted_err = None

    with out_path.open("w", encoding="utf-8") as fh, log_path.open("w", encoding="utf-8") as srv_log:
        emit(
            fh,
            "start",
            model_dir=str(args.model_dir),
            model_id=model_id,
            ctx_size=args.ctx_size,
            mtp_depth="3",
            ple_offload=True,
            reasoning_effort=args.reasoning_effort,
            n_predict=args.n_predict,
            preflight=preflight,
            initial_pageouts=initial_pageouts,
            cmd=cmd,
        )

        start = time.monotonic()
        proc = subprocess.Popen(
            cmd, stdout=srv_log, stderr=subprocess.STDOUT, text=True, start_new_session=True
        )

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
                    rss = holdout_ref.proc_rss_kib(proc.pid) if proc.poll() is None else None
                    emit(
                        fh,
                        "resource",
                        rss_kib=rss,
                        swap_delta=round(m["swap_mib"] - initial["swap_mib"], 2),
                        steady_swap_delta_mib=round(m["swap_mib"] - post_load["swap_mib"], 2) if post_load["ready"] else None,
                        **m,
                    )
                    if m["free_percent"] < 15 or (m["swap_mib"] - initial["swap_mib"]) > 1024:
                        emit(fh, "guard_stop", reason="memory_ceiling", **m)
                        stopped.set()
                        safe_stop()
                        return
                    if time.monotonic() > request_deadline[0]:
                        emit(fh, "guard_stop", reason="request_timeout_90s", **m)
                        stopped.set()
                        safe_stop()
                        return
                except Exception as exc:
                    emit(fh, "guard_error", err=str(exc))

        monitor = threading.Thread(target=monitor_loop, daemon=True)
        monitor.start()

        try:
            ready = False
            while time.monotonic() - start < 60.0 and proc.poll() is None and not stopped.is_set():
                try:
                    with send("/health", timeout=2) as r:
                        data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "healthy" and (data.get("engine_pool") or {}).get("loaded_count", 0) >= 1:
                        ready = True
                        break
                except (urllib.error.URLError, http.client.HTTPException, OSError, json.JSONDecodeError):
                    time.sleep(0.05)

            if not ready:
                raise RuntimeError(f"qwen4_engine server never became healthy, rc={proc.poll()}")

            load_s = time.monotonic() - start
            post_load_m = holdout_ref.guard.metrics()
            post_load_po = holdout_ref.vm_pageouts()
            post_load["swap_mib"] = post_load_m["swap_mib"]
            post_load["pageouts"] = post_load_po
            post_load["ready"] = True
            request_deadline[0] = time.monotonic() + 90.0
            emit(
                fh,
                "ready",
                load_s=load_s,
                rss_kib=holdout_ref.proc_rss_kib(proc.pid),
                post_load_swap_mib=post_load_m["swap_mib"],
                post_load_pageouts=post_load_po,
                preload_swap_delta_mib=round(post_load_m["swap_mib"] - initial["swap_mib"], 2),
                preload_pageouts_delta=(post_load_po - initial_pageouts) if (post_load_po is not None and initial_pageouts is not None) else None,
                **post_load_m,
            )

            def run_and_log(phase, task_id, task_obj, messages, cached, n_pred, extra=None):
                if stopped.is_set():
                    return None
                res = holdout_ref.run_chat_case(
                    send=send,
                    model_id=model_id,
                    task=task_obj,
                    messages=messages,
                    cached=cached,
                    n_predict=n_pred,
                    reasoning_effort=args.reasoning_effort,
                    request_deadline=request_deadline,
                    stopped=stopped,
                )
                request_deadline[0] = time.monotonic() + 90.0
                usage = res.get("timing") or {}
                if usage.get("mtp_drafts_proposed") is not None:
                    res["draft_n"] = usage.get("mtp_drafts_proposed")
                    res["draft_accepted"] = usage.get("mtp_drafts_accepted")
                    rounds = usage.get("mtp_rounds") or 0
                    if rounds > 0:
                        res["mtp_tok_per_cycle"] = (res.get("n_decoded") or 0) / rounds

                post_m = holdout_ref.guard.metrics()
                post_po = holdout_ref.vm_pageouts()
                post_rss = holdout_ref.proc_rss_kib(proc.pid) if proc.poll() is None else None
                payload = {
                    "phase": phase,
                    "id": task_id,
                    "load_s": load_s,
                    "rss_kib": post_rss,
                    "swap_mib": post_m["swap_mib"],
                    "swap_delta": round(post_m["swap_mib"] - initial["swap_mib"], 2),
                    "steady_swap_delta_mib": round(post_m["swap_mib"] - post_load["swap_mib"], 2),
                    "free_percent": post_m["free_percent"],
                    "vm_stat_pageouts_delta": (post_po - initial_pageouts) if (post_po is not None and initial_pageouts is not None) else None,
                    "steady_pageouts_delta": (post_po - post_load["pageouts"]) if (post_po is not None and post_load["pageouts"] is not None) else None,
                }
                if extra:
                    payload.update(extra)
                payload.update(res)
                emit(fh, "result", **payload)
                draft_str = f" draft={res['draft_accepted']}/{res['draft_n']}" if res.get("draft_n") is not None else ""
                print(
                    f"[{phase}] {task_id}: n_prompt={res['n_prompt']} cached={res['cache_n']} "
                    f"prefill={holdout_ref.fmt_num(res['prefill_tok_s'], 1)} decode={holdout_ref.fmt_num(res['decode_tok_s'], 1)}{draft_str} "
                    f"wall={res['wall_s']:.2f}s beh={res['behavior']} tr={res['transport']} err={res['error_reason']}",
                    flush=True,
                )
                return res

            for task in cold_tasks:
                if stopped.is_set():
                    break
                res = run_and_log(
                    phase="cold",
                    task_id=task["id"],
                    task_obj=task,
                    messages=task["messages"],
                    cached=False,
                    n_pred=args.n_predict,
                    extra={
                        "category": task["category"],
                        "length_bin": task["length_bin"],
                        "est_tokens": task["est_tokens"],
                    },
                )
                if res is not None and res.get("stop_type") != "error":
                    assert res["cache_n"] == 0, f"cold task {task['id']} had cached_tokens={res['cache_n']}"

            if not args.skip_warm and warm_pairs:
                needed_prefixes = [
                    pid for pid in sorted(warm_prefixes.keys())
                    if any(p["prefix_id"] == pid for p in warm_pairs)
                ]
                for pair in warm_pairs:
                    if stopped.is_set():
                        break
                    c_res = run_and_log(
                        phase="warm_cold_control",
                        task_id=pair["id"],
                        task_obj=pair,
                        messages=pair["messages"],
                        cached=False,
                        n_pred=args.n_predict,
                        extra={"prefix_id": pair["prefix_id"], "category": pair["category"]},
                    )
                    if c_res is not None and c_res.get("stop_type") != "error":
                        assert c_res["cache_n"] == 0, f"warm_cold_control {pair['id']} had cached_tokens={c_res['cache_n']}"

                for prefix_id in needed_prefixes:
                    if stopped.is_set():
                        break
                    prime_msgs = [
                        {"role": "system", "content": warm_prefixes[prefix_id]["system_prompt"]},
                        {"role": "user", "content": 'Acknowledge the context by replying with {"ready": true} only.'},
                    ]
                    run_and_log(
                        phase="warm_prime",
                        task_id=f"prime_{prefix_id}",
                        task_obj=None,
                        messages=prime_msgs,
                        cached=True,
                        n_pred=min(128, args.n_predict),
                        extra={"prefix_id": prefix_id},
                    )

                for pair in warm_pairs:
                    if stopped.is_set():
                        break
                    w_res = run_and_log(
                        phase="warm",
                        task_id=pair["id"],
                        task_obj=pair,
                        messages=pair["messages"],
                        cached=True,
                        n_pred=args.n_predict,
                        extra={"prefix_id": pair["prefix_id"], "category": pair["category"]},
                    )
                    if w_res is not None and w_res.get("stop_type") != "error":
                        assert w_res["cache_n"] is not None and w_res["cache_n"] > 0, (
                            f"warm task {pair['id']} had cached_tokens={w_res['cache_n']}"
                        )

            if not stopped.is_set():
                emit(fh, "complete")
        except RuntimeError as exc:
            if not stopped.is_set():
                raise
            aborted_err = str(exc)
            emit(fh, "aborted", reason=aborted_err)
        finally:
            done.set()
            safe_stop()
            monitor.join(timeout=8)
            post_po = holdout_ref.vm_pageouts()
            emit(
                fh,
                "closed",
                returncode=proc.poll(),
                vm_stat_pageouts_delta=(post_po - initial_pageouts) if (post_po is not None and initial_pageouts is not None) else None,
                **holdout_ref.guard.metrics(),
            )

    holdout_ref.summarize_jsonl(out_path)
    if aborted_err:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
