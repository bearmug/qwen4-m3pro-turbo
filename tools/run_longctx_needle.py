#!/usr/bin/env python3
"""Real 32K / 64K / 128K / 150K Needle-in-a-Haystack + speed + RSS/swap benchmark for qwen4-m3pro-turbo."""
from __future__ import annotations

import os
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import qwen4_chat_helper as QH  # noqa: E402
HELPER = REPO / "tools" / "qwen4_chat_helper.py"
DEFAULT_MODEL = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp"))

FILLER_PARAGRAPHS = [
    "Telemetry snapshot: cluster eu-north-2 processed 14,820 RPC calls/sec with median latency 11.4 ms, p95 28.9 ms, and zero dropped heartbeats across 18 worker nodes.",
    "Architecture note: separating control-plane state reconciliation from data-plane packet forwarding keeps tail latency bounded even during schema migrations and rolling container restarts.",
    "Storage compaction report: LSM level-2 merged 4.2 GiB of immutable SSTables in 9.3 seconds using background I/O throttling capped at 180 MiB/s to protect foreground read queries.",
    "Compiler pipeline log: loop invariant code motion and scalar replacement eliminated 63% of temporary stack allocations inside the vectorized inner transform kernel.",
    "Reliability review: circuit breakers remained closed across all downstream payment gateways; synthetic canary probes verified TLS certificate rotation 72 hours ahead of expiry.",
    "Scheduling digest: work-stealing queues balanced 9,412 short-lived batch tasks across 12 performance cores with 98.4% L2 cache hit rate and minimal cross-socket lock contention.",
    "Observability summary: structured JSON logs indexed by trace_id and span_id compressed at 6.8:1 under zstd level 3 while retaining sub-second full-text search on recent 24h partitions.",
    "Hardware characterization: unified memory subsystems avoid PCIe staging copies by sharing page tables between CPU and GPU command queues, making memory bandwidth the primary decode limiter.",
]


def make_haystack(target_tokens: int, depth: float, needle_key: str, needle_val: str, tok_proc) -> list[int]:
    needle_line = (
        f"\n[release-manifest] Subsystem {needle_key} was tagged as {needle_val} "
        f"after passing all 48 integration checks with p99 latency 14.2 ms and zero packet drops.\n"
    )
    question = (
        f"From the engineering log archive above, what exact release tag was assigned to subsystem {needle_key}, "
        f"and what were its integration check and latency metrics? State the exact tag first, then summarize the key telemetry themes in 3 concise bullet points."
    )

    def encode(n_paras: int) -> list[int]:
        pos = max(1, min(n_paras - 1, int(n_paras * depth)))
        parts = []
        for i in range(n_paras):
            if i == pos:
                parts.append(needle_line)
            p = FILLER_PARAGRAPHS[i % len(FILLER_PARAGRAPHS)]
            parts.append(f"[entry {i:05d}] {p}")
        content = "\n".join(parts) + "\n\n" + question
        req = {
            "op": "encode_chat",
            "messages": [{"role": "user", "content": content}],
            "reasoning_effort": "low",
        }
        tok_proc.stdin.write(json.dumps(req) + "\n")
        tok_proc.stdin.flush()
        resp = json.loads(tok_proc.stdout.readline())
        assert resp.get("ok"), resp
        return resp["ids"]

    # Binary search / proportional fit for exact token count
    est = max(20, target_tokens // 38)
    ids = encode(est)
    for _ in range(4):
        if abs(len(ids) - target_tokens) <= max(128, int(0.015 * target_tokens)):
            break
        est = max(10, int(est * target_tokens / max(1, len(ids))))
        ids = encode(est)
    return ids


def decode_ids(ids: list[int], enc) -> str:
    return enc._enc.decode([int(t) for t in ids])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=163840)
    ap.add_argument("--lengths", default="32768,65536,131072,150000")
    ap.add_argument("--decode", type=int, default=96)
    ap.add_argument("--mtp-override", default=str(REPO / "artifacts/distill_r3/mtp_override.safetensors"))
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out-jsonl", type=Path, default=REPO / "artifacts/longctx_needle_prompts.jsonl")
    ap.add_argument("--reuse-jsonl", action="store_true")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    cases = [
        (32768, 0.50, "nordic-storage-32k", "v4.12.7-cobalt-7492"),
        (65536, 0.20, "nordic-router-64k", "v3.8.4-amber-5831"),
        (131072, 0.50, "nordic-index-128k", "v5.2.1-quartz-9164"),
        (150000, 0.80, "nordic-cache-150k", "v6.0.9-silver-3048"),
    ]
    selected = []
    for i, L in enumerate(lengths):
        match = [c for c in cases if c[0] == L]
        if match:
            selected.append(match[0])
        else:
            selected.append((L, 0.50, f"NORD-{L}", f"KEY-{L}-991{i}"))

    enc_obj, _ = QH.load_encoding(args.model)
    tok_proc = subprocess.Popen(
        [sys.executable, str(HELPER), "--model", str(args.model)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        ready = json.loads(tok_proc.stdout.readline())
        assert ready.get("ready"), ready
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if not (args.reuse_jsonl and args.out_jsonl.exists()):
            with open(args.out_jsonl, "w") as f:
                for L, depth, key, val in selected:
                    ids = make_haystack(L, depth, key, val, tok_proc)
                    job = {
                        "id": f"needle_{L}_d{int(depth*100)}",
                        "prompt_ids": ids,
                        "needle": val,
                        "max_new": args.decode,
                    }
                    f.write(json.dumps(job) + "\n")
                    print(f"[prep] {job['id']}: tokens={len(ids)} depth={int(depth*100)}% needle={val}", flush=True)
        else:
            print(f"[prep] reusing {args.out_jsonl}", flush=True)

        cmd = [
            str(REPO / "build/bench_longctx"),
            "--ctx", str(args.ctx),
            "--model", str(args.model),
            "--prompt-json", str(args.out_jsonl),
            "--decode", str(args.decode),
        ]
        if args.mtp_override and Path(args.mtp_override).exists():
            cmd += ["--mtp-override", args.mtp_override]
        print("[run]", " ".join(cmd), flush=True)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        passed = 0
        total = 0
        for line in proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("{"):
                obj = json.loads(line)
                txt = decode_ids(obj["generated_ids"], enc_obj)
                ok = obj["needle"] in txt
                total += 1
                passed += int(ok)
                clean = txt.replace("\n", " ")[:180]
                print(f"[needle] {obj['id']}: {'PASS' if ok else 'FAIL'} (expected={obj['needle']}) | out={clean!r}", flush=True)
            else:
                print(line, flush=True)
        rc = proc.wait()
        print(f"\n=== LONG-CONTEXT NEEDLE SUMMARY: {passed}/{total} PASS (rc={rc}) ===", flush=True)
        return 0 if (rc == 0 and passed == total) else 1
    finally:
        tok_proc.stdin.close()
        tok_proc.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
