#!/usr/bin/env python3
"""Opaque black-box 3-way E2E headline comparison (identical client-measured SSE streaming telemetry).

Runs the exact same 60 public tasks (30 HumanEval+ + 30 BFCL v3: 15 simple + 10 multiple + 5 parallel)
against any OpenAI-compatible server using stream=True + stream_options.include_usage=True,
recording identical client-measured TTFT, decode tok/s, wall_s, tokens, and accuracy.
"""
import argparse
import http.client
import json
import statistics
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_high_accept_and_batch as B  # noqa: E402

SKIP_HE_SURROGATE = {"HumanEval/12", "HumanEval/28", "HumanEval/74", "HumanEval/161"}


def load_60_tasks() -> list[dict]:
    he_all = [t for t in json.loads(B.HE_CACHE.read_text(encoding="utf-8"))["tasks"] if t["task_id"] not in SKIP_HE_SURROGATE]
    bfcl_all = json.loads(B.BFCL_CACHE.read_text(encoding="utf-8"))["tasks"]

    # Deterministic strided 30 HumanEval+ across the 160 clean tasks
    step = len(he_all) / 30.0
    he_30 = [he_all[int(i * step)] for i in range(30)]

    # Deterministic 30 BFCL v3: 15 simple + 10 multiple + 5 parallel
    bf_simple = [t for t in bfcl_all if t["category"] == "simple"][:15]
    bf_mult = [t for t in bfcl_all if t["category"] == "multiple"][:10]
    bf_par = [t for t in bfcl_all if t["category"] == "parallel"][:5]

    tasks = []
    for t in he_30:
        prompt = (
            "Complete the following Python function. Return only valid Python code inside a single "
            "```python code block (including any necessary imports and the exact function signature).\n\n"
            f"```python\n{t['prompt']}\n```"
        )
        tasks.append({"id": t["task_id"], "suite": "humaneval_plus", "raw": t, "prompt": prompt})
    for t in bf_simple + bf_mult + bf_par:
        tasks.append({"id": t["id"], "suite": "bfcl", "raw": t})
    return tasks


def stream_chat(base_url: str, payload: dict, timeout_s: float = 240.0) -> dict:
    u = urllib.parse.urlparse(base_url)
    conn = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port or 8000, timeout=timeout_s)
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "X-oMLX-Cache-Store": "off"}
    t0 = time.perf_counter()
    ttft = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_map: dict[int, dict] = {}
    finish_reason = None
    usage = None
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HTTP {resp.status}: {err_body}")
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_s = line[5:].strip()
            if data_s == "[DONE]":
                break
            ev = json.loads(data_s)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            ct = delta.get("content") or ""
            tcs = delta.get("tool_calls") or []
            if ttft is None and (rc or ct or tcs):
                ttft = time.perf_counter() - t0
            if rc:
                reasoning_parts.append(rc)
            if ct:
                content_parts.append(ct)
            for tc in tcs:
                idx = int(tc.get("index", 0))
                slot = tc_map.setdefault(idx, {"id": tc.get("id", ""), "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
    finally:
        conn.close()

    total_wall = time.perf_counter() - t0
    if ttft is None:
        ttft = total_wall
    tool_calls = [tc_map[k] for k in sorted(tc_map)]
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason or "unknown",
        "usage": usage or {},
        "ttft_s": ttft,
        "wall_s": total_wall,
    }


def run_arm(url: str, model_id: str, out_path: Path, extra_effort: bool = True) -> dict:
    tasks = load_60_tasks()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 1 warmup call (excluded from stats) so lazy JIT / metal pipelines are warm for all runtimes equally
    _ = stream_chat(url, {
        "model": model_id,
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    })

    rows = []
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, t in enumerate(tasks, 1):
            if t["suite"] == "humaneval_plus":
                payload = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": t["prompt"]}],
                    "max_tokens": 2048,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            else:
                payload = {
                    "model": model_id,
                    "messages": t["raw"]["messages"],
                    "tools": t["raw"]["tools"],
                    "max_tokens": 1024,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            if extra_effort:
                payload["reasoning_effort"] = "low"

            r = stream_chat(url, payload)
            if t["suite"] == "humaneval_plus":
                passed, reason = B.grade_humaneval_plus(t["raw"], r["content"], r["finish_reason"])
            else:
                msg = {"content": r["content"], "tool_calls": r["tool_calls"]}
                passed, reason = B.grade_bfcl(t["raw"], msg, r["finish_reason"])

            u = r["usage"]
            comp = int(u.get("completion_tokens", 0) or 0)
            det = u.get("completion_tokens_details") or {}
            reas = int(det.get("reasoning_tokens", 0) or 0)
            dec_s = max(1e-4, r["wall_s"] - r["ttft_s"])
            client_dec_tps = ((comp - 1) / dec_s) if comp > 1 else (comp / dec_s)
            srv_dec_tps = u.get("generation_tokens_per_second")

            row = {
                "event": "case",
                "id": t["id"],
                "suite": t["suite"],
                "pass": bool(passed),
                "reason": reason,
                "finish_reason": r["finish_reason"],
                "prompt_tokens": int(u.get("prompt_tokens", 0) or 0),
                "completion_tokens": comp,
                "reasoning_tokens": reas,
                "ttft_s": round(r["ttft_s"], 4),
                "wall_s": round(r["wall_s"], 4),
                "client_decode_tok_s": round(client_dec_tps, 2),
                "server_decode_tok_s": srv_dec_tps,
            }
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if idx <= 5 or idx % 10 == 0 or not passed or idx == len(tasks):
                print(
                    f"[{idx:2d}/{len(tasks)}] {row['id']:18s} {'PASS' if passed else 'FAIL'} ({reason[:24]}) "
                    f"tok={comp:4d} ttft={1000*row['ttft_s']:5.0f}ms dec={row['client_decode_tok_s']:5.1f} wall={row['wall_s']:4.1f}s",
                    flush=True,
                )

        summ = summarize_rows(rows)
        fh.write(json.dumps(summ) + "\n")
    print("\nSUMMARY:", json.dumps(summ, indent=2))
    return summ


def summarize_rows(rows: list[dict]) -> dict:
    def sub(xs):
        tot_tok = sum(r["completion_tokens"] for r in xs)
        tot_dec_s = sum(max(1e-4, r["wall_s"] - r["ttft_s"]) for r in xs)
        tot_wall = sum(r["wall_s"] for r in xs)
        return {
            "n": len(xs),
            "passed": sum(int(r["pass"]) for r in xs),
            "pass_rate": round(sum(int(r["pass"]) for r in xs) / len(xs), 4) if xs else 0.0,
            "total_wall_s": round(tot_wall, 2),
            "total_tokens": tot_tok,
            "med_ttft_ms": round(1000.0 * statistics.median(r["ttft_s"] for r in xs), 1) if xs else None,
            "med_client_dec_tok_s": round(statistics.median(r["client_decode_tok_s"] for r in xs), 2) if xs else None,
            "agg_client_dec_tok_s": round(tot_tok / tot_dec_s, 2) if tot_dec_s else None,
        }
    return {
        "event": "summary",
        "overall": sub(rows),
        "humaneval_plus": sub([r for r in rows if r["suite"] == "humaneval_plus"]),
        "bfcl": sub([r for r in rows if r["suite"] == "bfcl"]),
    }


def compare_three(paths: list[tuple[str, Path]]) -> None:
    print(f"\n{'Arm':28s} | {'Pass':8s} | {'Wall':8s} | {'HE+ Med/Agg':15s} | {'BFCL Med/Agg':15s} | {'Med TTFT':8s} | {'Tokens':7s}")
    print("-" * 105)
    for lbl, p in paths:
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        cases = [r for r in rows if r.get("event") == "case"]
        s = summarize_rows(cases)
        ov, he, bf = s["overall"], s["humaneval_plus"], s["bfcl"]
        print(
            f"{lbl:28s} | {ov['passed']:2d}/{ov['n']:2d}    | {ov['total_wall_s']:6.1f}s | "
            f"{he['med_client_dec_tok_s']:5.1f}/{he['agg_client_dec_tok_s']:5.1f} t/s | "
            f"{bf['med_client_dec_tok_s']:5.1f}/{bf['agg_client_dec_tok_s']:5.1f} t/s | "
            f"{ov['med_ttft_ms']:6.0f}ms | {ov['total_tokens']:7d}"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model-id", required=False)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-effort", action="store_true")
    ap.add_argument("--compare", nargs="+", help="label=path pairs")
    args = ap.parse_args()
    if args.compare:
        pairs = [(x.split("=", 1)[0], Path(x.split("=", 1)[1])) for x in args.compare]
        compare_three(pairs)
        return 0
    if not args.model_id or not args.out:
        raise SystemExit("--model-id and --out required")
    run_arm(args.url, args.model_id, args.out, extra_effort=not args.no_effort)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
