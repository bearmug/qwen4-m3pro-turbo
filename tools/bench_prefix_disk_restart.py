#!/usr/bin/env python3
"""Disk prefix cache restart benchmark (stdlib only).

Run with: /opt/homebrew/Cellar/omlx/0.8.6rc1/libexec/bin/python tools/bench_prefix_disk_restart.py --out <json>

Launches build/qwen4_engine --serve with --prefix-cache-dir <tmp>, sends requests at temperature 0, stops the
server, starts a fresh one on the same cache dir and checks that the prefix is restored from disk.

Tests: 1 holdout prefix, 2 agent-sized (~19K token) prefix, 3 multi-turn across restart, 4 corrupted cache file.
Exit code 0 only if every test passes.
"""

import argparse
import json
import os
import random
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parent.parent
SPRINT_DIR = Path(os.environ.get("QWEN4_HOLDOUT_DIR", "./holdout_v1"))
DEFAULT_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp"))
DEFAULT_HOLDOUT = SPRINT_DIR / "qwen4_holdout_v1.json"
DEFAULT_MTP = "artifacts/distill_r3/mtp_override.safetensors"
REQUEST_TIMEOUT_S = 900.0

VOCAB = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec "
    "romeo sierra tango uniform victor whiskey xray yankee zulu cache buffer stream token window layer kernel "
    "socket thread queue index table column record schema query filter merge split commit branch deploy rollback "
    "retry timeout backoff latency throughput bandwidth payload header cookie session tenant region cluster node "
    "shard replica leader follower snapshot journal ledger invoice account balance refund ticket priority severity "
    "owner reviewer approval policy audit secret rotate expire renew verify sign encrypt decrypt compress archive "
    "restore backup monitor metric alert pager runbook incident postmortem budget quota limit burst steady"
).split()


def check_no_active_gpu_servers():
    res = subprocess.run(["pgrep", "-fl", "llama-server|omlx|qwen4_engine"], capture_output=True, text=True)
    # pgrep never matches itself, but this script's own parent command line must not contain those words either.
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    if lines:
        raise SystemExit("refusing to run: active GPU/engine process detected:\n" + "\n".join(lines))


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Server:
    def __init__(self, args, cache_dir, max_seq, log_path):
        self.args = args
        self.cache_dir = cache_dir
        self.max_seq = max_seq
        self.log_path = log_path
        self.proc = None
        self.log_fh = None
        self.port = find_free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def start(self):
        env = dict(os.environ)
        env["QWEN4_MTP_OVERRIDE"] = str(self.args.mtp_override)
        env.pop("QWEN4_PREFIX_CACHE_DIR", None)
        cmd = [str(self.args.engine), "--model", str(self.args.model_dir), "--serve", "--host", "127.0.0.1",
               "--port", str(self.port), "--max-seq", str(self.max_seq),
               "--prefix-cache-dir", str(self.cache_dir), "--python", sys.executable]
        self.log_fh = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT, env=env,
                                     cwd=str(ENGINE_ROOT), start_new_session=True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 600:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early rc={self.proc.returncode}, see {self.log_path}")
            try:
                with self.opener.open(self.base + "/health", timeout=2) as r:
                    data = json.loads(r.read().decode("utf-8"))
                if data.get("status") == "healthy":
                    return time.monotonic() - t0
            except (urllib.error.URLError, OSError, ValueError):
                time.sleep(0.25)
        raise RuntimeError("server never became healthy")

    def health(self):
        with self.opener.open(self.base + "/health", timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))

    def chat(self, messages, max_tokens):
        payload = {"model": "qwen4", "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
                   "stream": False}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        t0 = time.monotonic()
        try:
            with self.opener.open(req, timeout=REQUEST_TIMEOUT_S) as r:
                status = r.status
                body = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return {"status": exc.code, "error": exc.read().decode("utf-8", "replace")[:500],
                    "wall_s": time.monotonic() - t0}
        usage = body.get("usage") or {}
        msg = (body.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        return {
            "status": status,
            "content": content,
            "reasoning": reasoning,
            "text": reasoning + "\x00" + content,
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "source": usage.get("prefix_cache_source"),
            "disk_restore_ms": usage.get("prefix_disk_restore_ms"),
            "ttft_s": usage.get("time_to_first_token"),
            "completion_tokens": usage.get("completion_tokens"),
            "wall_s": time.monotonic() - t0,
        }

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=30)
        if self.log_fh:
            self.log_fh.close()
            self.log_fh = None


def with_server(args, cache_dir, max_seq, log_path, fn):
    srv = Server(args, cache_dir, max_seq, log_path)
    try:
        load_s = srv.start()
        return fn(srv, load_s)
    finally:
        srv.stop()


def synth_text(n_words, seed, title):
    rng = random.Random(seed)
    lines = [f"# {title}"]
    words = 0
    i = 0
    while words < n_words:
        i += 1
        k = rng.randint(12, 28)
        sent = " ".join(rng.choice(VOCAB) for _ in range(k))
        lines.append(f"R-{i:05d}: {sent}.")
        words += k + 1
    return "\n".join(lines)


def q4pc_files(d):
    return sorted(Path(d).rglob("*.q4pc"), key=lambda p: p.stat().st_size)


def two_run(args, cache_dir, max_seq, tag, tmp, messages, max_tokens):
    """Run 1 cold (saves to disk), restart, run 2 on the same dir. Returns (r1, r2)."""
    out = {}

    def run1(srv, _load):
        out["r1"] = srv.chat(messages, max_tokens)
        out["entries_after_r1"] = srv.health().get("disk_prefix_cache_entries")

    def run2(srv, _load):
        out["entries_at_r2_start"] = srv.health().get("disk_prefix_cache_entries")
        out["r2"] = srv.chat(messages, max_tokens)

    with_server(args, cache_dir, max_seq, tmp / f"{tag}_run1.log", run1)
    with_server(args, cache_dir, max_seq, tmp / f"{tag}_run2.log", run2)
    return out


def slim(r):
    return {k: v for k, v in r.items() if k not in ("text", "content", "reasoning")}


def test_holdout(args, tmp, holdout):
    pair = next(p for p in holdout["warm_pairs"] if p["id"] == "warm_a_01")
    messages = pair["messages"]
    cache_dir = tmp / "cache_t1"
    cache_dir.mkdir()
    o = two_run(args, cache_dir, 16384, "t1", tmp, messages, 128)
    r1, r2 = o["r1"], o["r2"]
    checks = {
        "r1_ok": r1.get("status") == 200,
        "r2_ok": r2.get("status") == 200,
        "source_disk": r2.get("source") == "disk",
        "cached_gt0": (r2.get("cached_tokens") or 0) > 0,
        "identical": r1.get("text") == r2.get("text") and r1.get("text") is not None,
    }
    return {"name": "holdout_prefix", "checks": checks, "pass": all(checks.values()),
            "r1": slim(r1), "r2": slim(r2), "entries": [o["entries_after_r1"], o["entries_at_r2_start"]],
            "messages": messages, "baseline_text": r1.get("text"), "cache_dir": str(cache_dir)}


def test_agent_prefix(args, tmp, state):
    target = 19000
    cache_dir = tmp / "cache_t2"
    cache_dir.mkdir()
    user = [{"role": "user", "content": "Summarize rule R-00003 in one short sentence."}]
    n_words = int(target / 1.35)
    holder = {}

    def run1(srv, _load):
        nonlocal n_words
        for attempt in range(3):
            sysmsg = ("You are an autonomous coding agent. Tool descriptions and rules follow.\n"
                      + synth_text(n_words, 1000 + attempt, f"Tools and rules (attempt {attempt})"))
            messages = [{"role": "system", "content": sysmsg}] + user
            r = srv.chat(messages, 64)
            holder["attempts"] = holder.get("attempts", []) + [{"n_words": n_words, "seed": 1000 + attempt,
                                                                 "prompt_tokens": r.get("prompt_tokens"),
                                                                 "status": r.get("status")}]
            pt = r.get("prompt_tokens")
            if r.get("status") != 200 or pt is None:
                break
            holder["messages"], holder["r1"] = messages, r
            state["tok_per_word"] = pt / max(1, n_words)
            if 18600 <= pt <= 24000:
                break
            n_words = int(n_words * (target + 400) / pt)
        holder["entries_after_r1"] = srv.health().get("disk_prefix_cache_entries")

    def run2(srv, _load):
        holder["entries_at_r2_start"] = srv.health().get("disk_prefix_cache_entries")
        holder["r2"] = srv.chat(holder["messages"], 64)

    with_server(args, cache_dir, 32768, tmp / "t2_run1.log", run1)
    if "messages" not in holder:
        return {"name": "agent_prefix_19k", "checks": {"run1": False}, "pass": False, "attempts": holder.get("attempts")}
    with_server(args, cache_dir, 32768, tmp / "t2_run2.log", run2)
    r1, r2 = holder["r1"], holder["r2"]
    checks = {
        "r1_ok": r1.get("status") == 200,
        "r2_ok": r2.get("status") == 200,
        "source_disk": r2.get("source") == "disk",
        "cached_gt18000": (r2.get("cached_tokens") or 0) > 18000,
        "identical": r1.get("text") == r2.get("text") and r1.get("text") is not None,
    }
    return {"name": "agent_prefix_19k", "checks": checks, "pass": all(checks.values()),
            "r1": slim(r1), "r2": slim(r2), "attempts": holder.get("attempts"),
            "entries": [holder["entries_after_r1"], holder["entries_at_r2_start"]]}


def test_multiturn(args, tmp, state):
    tpw = state.get("tok_per_word") or 1.35
    cache_dir = tmp / "cache_t3"
    cache_dir.mkdir()
    sys_words = int(4300 / tpw)
    usr_words = int(1800 / tpw)
    sysmsg = "You are a careful assistant. Reference material follows.\n" + synth_text(sys_words, 31, "Reference")
    user1 = "Context notes:\n" + synth_text(usr_words, 32, "Notes") + "\nQuestion: what does note R-00002 say? Answer briefly."
    msgs1 = [{"role": "system", "content": sysmsg}, {"role": "user", "content": user1}]
    holder = {}

    def run1(srv, _load):
        holder["r1"] = srv.chat(msgs1, 48)
        holder["entries_after_r1"] = srv.health().get("disk_prefix_cache_entries")

    def run2(srv, _load):
        reply = holder["r1"].get("content") or "OK"
        msgs2 = msgs1 + [{"role": "assistant", "content": reply},
                         {"role": "user", "content": "Thanks. Now say 'done' and nothing else."}]
        holder["entries_at_r2_start"] = srv.health().get("disk_prefix_cache_entries")
        holder["r2"] = srv.chat(msgs2, 32)

    with_server(args, cache_dir, 16384, tmp / "t3_run1.log", run1)
    with_server(args, cache_dir, 16384, tmp / "t3_run2.log", run2)
    r1, r2 = holder["r1"], holder["r2"]
    checks = {
        "r1_ok": r1.get("status") == 200,
        "r2_ok": r2.get("status") == 200,
        "turn1_prompt_ge_5600": (r1.get("prompt_tokens") or 0) >= 5600,
        "source_disk": r2.get("source") == "disk",
        "cached_ge5000": (r2.get("cached_tokens") or 0) >= 5000,
    }
    return {"name": "multiturn_restart", "checks": checks, "pass": all(checks.values()),
            "r1": slim(r1), "r2": slim(r2), "entries": [holder["entries_after_r1"], holder["entries_at_r2_start"]]}


def test_corruption(args, tmp, t1):
    cache_dir = Path(t1["cache_dir"])
    files = q4pc_files(cache_dir)
    if not files:
        return {"name": "corruption", "checks": {"have_q4pc_file": False}, "pass": False}
    victim = files[-1]
    size = victim.stat().st_size
    with open(victim, "r+b") as fh:
        fh.seek(size // 2)
        b = fh.read(1)
        fh.seek(size // 2)
        fh.write(bytes([b[0] ^ 0xFF]))
    holder = {}

    def run(srv, _load):
        holder["r"] = srv.chat(t1["messages"], 128)
        holder["alive"] = srv.proc.poll() is None

    with_server(args, cache_dir, 16384, tmp / "t4_run.log", run)
    r = holder["r"]
    checks = {
        "http_200": r.get("status") == 200,
        "source_none": r.get("source") == "none",
        "server_alive": bool(holder.get("alive")),
        "identical_to_cold": r.get("text") == t1["baseline_text"] and r.get("text") is not None,
    }
    return {"name": "corruption", "checks": checks, "pass": all(checks.values()), "r": slim(r),
            "victim": victim.name, "victim_bytes": size}


def fmt(v, nd=2):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Disk prefix cache restart benchmark")
    ap.add_argument("--engine", type=Path, default=ENGINE_ROOT / "build" / "qwen4_engine")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--mtp-override", type=Path, default=Path(DEFAULT_MTP))
    ap.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="", help="comma list of tests to run: 1,2,3,4 (4 needs 1)")
    args = ap.parse_args(argv)
    if not args.mtp_override.is_absolute():
        args.mtp_override = ENGINE_ROOT / args.mtp_override
    if not args.engine.is_file():
        raise SystemExit(f"engine binary not found: {args.engine}")
    only = {s.strip() for s in args.only.split(",") if s.strip()} or {"1", "2", "3", "4"}
    check_no_active_gpu_servers()

    with open(args.holdout, encoding="utf-8") as fh:
        holdout = json.load(fh)

    tmp = Path(tempfile.mkdtemp(prefix="q4-prefix-disk-bench-"))
    results = []
    state = {}
    try:
        t1 = None
        if "1" in only or "4" in only:
            t1 = test_holdout(args, tmp, holdout)
            if "1" in only:
                results.append(t1)
        if "2" in only:
            results.append(test_agent_prefix(args, tmp, state))
        if "3" in only:
            results.append(test_multiturn(args, tmp, state))
        if "4" in only and t1 is not None:
            results.append(test_corruption(args, tmp, t1))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for r in results:
        r.pop("messages", None)
        r.pop("baseline_text", None)
    ok = bool(results) and all(r["pass"] for r in results)
    report = {"ok": ok, "results": results, "ts": time.time()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'test':20} {'pass':5} {'src':5} {'cached':>7} {'ttft1_s':>8} {'ttft2_s':>8} {'disk_ms':>8}  failed_checks")
    for r in results:
        r1, r2 = r.get("r1") or {}, r.get("r2") or r.get("r") or {}
        failed = [k for k, v in r["checks"].items() if not v]
        print(f"{r['name']:20} {str(r['pass']):5} {fmt(r2.get('source')):5} {fmt(r2.get('cached_tokens')):>7} "
              f"{fmt(r1.get('ttft_s'), 3):>8} {fmt(r2.get('ttft_s'), 3):>8} {fmt(r2.get('disk_restore_ms'), 1):>8}  "
              f"{','.join(failed)}")
    print("OVERALL:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
