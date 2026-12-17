#!/usr/bin/env python3
"""Benchmark & analyze Batched Plurality Quorum Early-Stop + DeepConf shadow confidence.

Runs paired B=4 and B=8 arms (Quorum OFF vs Quorum ON) with Windowed ThinkLoopGuard,
and evaluates:
  1. Exact wall-clock savings and paired accuracy of Irreversible Plurality Quorum.
  2. Offline DeepConf (arXiv:2508.15260) confidence-weighted voting (conf_min_win64,
     conf_tail128, conf_mean, sampled_prob_mean) and top-k% low-confidence trace filtering.
  3. Memory footprint (RSS, phys_footprint, metal_allocated) and macOS swap delta.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import bench_adapter_ab_public as ab  # noqa: E402


def swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else 0.0


def fetch_health(url: str) -> dict:
    with urllib.request.urlopen(f"{url}/health", timeout=10) as r:
        return json.loads(r.read().decode())


def post_chat(url: str, payload: dict, timeout: float = 900.0) -> tuple[dict, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-oMLX-Cache-Store": "off"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return data, time.perf_counter() - t0


def extract_mcq_letter(text: str) -> str:
    """Mirror src/batch_quorum.h extract_mcq_letter() exactly (no loose tail fallback)."""
    if not text:
        return ""
    # 1. \boxed{X} or \boxed{(X)} or \boxed{X.}
    idx = text.rfind("\\boxed{")
    if idx >= 0:
        i = idx + 7
        depth = 1
        body = []
        while i < len(text):
            c = text[i]
            if c == "{":
                depth += 1
                body.append(c)
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
                body.append(c)
            else:
                body.append(c)
            i += 1
        if depth == 0:
            b = "".join(body).strip()
            for pref in ("\\text{", "\\mathrm{", "\\textbf{"):
                if b.startswith(pref) and b.endswith("}"):
                    b = b[len(pref):-1].strip()
            b = b.strip("$").strip()
            if len(b) == 1 and "A" <= b <= "J":
                return b
            if len(b) == 3 and b[0] == "(" and "A" <= b[1] <= "J" and b[2] == ")":
                return b[1]
            if len(b) >= 2 and "A" <= b[0] <= "J" and b[1] in ".) :":
                return b[0]
    # 2. Explicit answer cues (matching src/batch_quorum.h:258-259)
    low = text.lower()
    for cue in ("final answer is", "the correct answer is", "correct answer is", "answer is",
                "final answer:", "the answer:", "answer:"):
        p = low.rfind(cue)
        if p < 0:
            continue
        i = p + len(cue)
        for _ in range(24):
            if i >= len(text):
                break
            if low.startswith("option", i) or low.startswith("choice", i):
                i += 6
                continue
            if text[i] in " \t:*([$'`\"":
                i += 1
                continue
            break
        if i < len(text) and "A" <= text[i] <= "J":
            if i + 1 >= len(text) or not text[i + 1].isalnum():
                return text[i]
    # 3. Last line standalone (X) / **X** / X / X.
    tail = text.strip().rsplit("\n", 1)[-1].strip()
    tail = tail.lstrip("*`($").rstrip("*`).$")
    if len(tail) == 1 and "A" <= tail <= "J":
        return tail
    return ""


def vote_weighted(votes: list[tuple[str, float]]) -> str:
    if not votes:
        return ""
    totals: dict[str, float] = defaultdict(float)
    for ans, w in votes:
        if ans:
            totals[ans] += max(0.0, float(w))
    if not totals:
        return ""
    return max(totals.items(), key=lambda kv: (kv[1], kv[0]))[0]


def run_arm(
    url: str,
    tasks: list[dict],
    n: int,
    quorum_mode: str,
    out_path: Path,
    *,
    temperature: float,
    seed: int,
    max_tokens: int,
    reserve: int,
    loop_min: int,
    loop_rep: int,
    loop_win: int,
    loop_span: int,
) -> list[dict]:
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("event") != "summary" and "id" in r:
                done[r["id"]] = r

    swap0 = swap_used_mb()
    h0 = fetch_health(url)
    rows: list[dict] = []

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode_flag = "a" if done else "w"
    with out_path.open(mode_flag) as f:
        for idx, t in enumerate(tasks, 1):
            tid = t["id"]
            if tid in done:
                rows.append(done[tid])
                continue
            payload = {
                "model": "qwen4-35b-a3b-turbo",
                "messages": [{"role": "user", "content": t["prompt"]}],
                "n": n,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "seed": seed,
                "think_budget_reserve": reserve,
                "think_loop_min_tokens": loop_min,
                "think_loop_repeat_12gram": loop_rep,
                "think_loop_window": loop_win,
                "think_loop_min_span": loop_span,
            }
            if quorum_mode and quorum_mode != "off":
                payload["quorum_mode"] = quorum_mode

            resp, wall_s = post_chat(url, payload)
            u = resp.get("usage", {})
            expected = str(t["answer"]).strip().upper()
            lanes = []
            for ch in resp.get("choices", []):
                content = (ch.get("message") or {}).get("content") or ""
                fin = ch.get("finish_reason") or ""
                ans = extract_mcq_letter(content) if fin == "stop" else ""
                conf = ch.get("confidence") or {}
                lanes.append({
                    "index": ch.get("index"),
                    "finish_reason": fin,
                    "answer": ans,
                    "pass": (ans == expected),
                    "confidence": conf,
                })

            valid_unweighted = [(l["answer"], 1.0) for l in lanes if l["finish_reason"] == "stop" and l["answer"]]
            maj_ans = vote_weighted(valid_unweighted)
            maj_pass = (maj_ans == expected)
            pass1 = bool(lanes and lanes[0]["pass"])
            pass_any = any(l["pass"] for l in lanes)

            rec = {
                "id": tid,
                "suite": t.get("suite", "gpqa_diamond"),
                "expected": expected,
                "n": n,
                "quorum_mode": quorum_mode,
                "wall_s": round(wall_s, 4),
                "completion_tokens": u.get("completion_tokens", 0),
                "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                "gen_tok_s": round(float(u.get("generation_tokens_per_second") or 0.0), 2),
                "think_budget_forced": bool(u.get("think_budget_forced", False)),
                "quorum_stopped": bool(u.get("quorum_stopped", False)),
                "quorum_winner": u.get("quorum_winner", ""),
                "quorum_votes": int(u.get("quorum_votes", 0)),
                "quorum_lanes_cancelled": int(u.get("quorum_lanes_cancelled", 0)),
                "maj_answer": maj_ans,
                "maj_pass": maj_pass,
                "pass1": pass1,
                "pass_any": pass_any,
                "lanes": lanes,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            rows.append(rec)
            print(
                f"[{n}x {quorum_mode:3s} {idx:2d}/{len(tasks)}] {tid:10s} "
                f"maj={'PASS' if maj_pass else 'FAIL'} ({maj_ans or '-'}/{expected}) "
                f"wall={wall_s:6.1f}s tok={rec['completion_tokens']:5d} "
                f"tps={rec['gen_tok_s']:6.1f} qstop={int(rec['quorum_stopped'])} "
                f"canc={rec['quorum_lanes_cancelled']} forced={int(rec['think_budget_forced'])}",
                flush=True,
            )

        swap1 = swap_used_mb()
        h1 = fetch_health(url)
        summary = {
            "event": "summary",
            "n_tasks": len(rows),
            "n": n,
            "quorum_mode": quorum_mode,
            "maj_pass": sum(r["maj_pass"] for r in rows),
            "pass1": sum(r["pass1"] for r in rows),
            "pass_any": sum(r["pass_any"] for r in rows),
            "wall_s": round(sum(r["wall_s"] for r in rows), 2),
            "total_completion_tokens": sum(r["completion_tokens"] for r in rows),
            "quorum_stopped_count": sum(r["quorum_stopped"] for r in rows),
            "quorum_lanes_cancelled_total": sum(r["quorum_lanes_cancelled"] for r in rows),
            "swap_before_mb": swap0,
            "swap_after_mb": swap1,
            "swap_delta_mb": round(swap1 - swap0, 2),
            "health_before": {k: h0.get(k) for k in ("rss_mib", "phys_footprint_mib", "metal_allocated_mib")},
            "health_after": {k: h1.get(k) for k in ("rss_mib", "phys_footprint_mib", "metal_allocated_mib")},
        }
        f.write(json.dumps(summary) + "\n")
        f.flush()
    return rows


def analyze_deepconf(rows: list[dict], label: str) -> None:
    if not rows:
        return
    n = len(rows)
    schemes = {
        "unweighted_maj": lambda ls: vote_weighted([(l["answer"], 1.0) for l in ls]),
        "w_conf_min64": lambda ls: vote_weighted([(l["answer"], l["confidence"].get("conf_min_win64", 0.0)) for l in ls]),
        "w_conf_min256": lambda ls: vote_weighted([(l["answer"], l["confidence"].get("conf_min_win256", 0.0)) for l in ls]),
        "w_conf_tail128": lambda ls: vote_weighted([(l["answer"], l["confidence"].get("conf_tail128", 0.0)) for l in ls]),
        "w_conf_mean": lambda ls: vote_weighted([(l["answer"], l["confidence"].get("conf_mean", 0.0)) for l in ls]),
        "w_sampled_prob": lambda ls: vote_weighted([(l["answer"], l["confidence"].get("sampled_prob_mean", 0.0)) for l in ls]),
        "top50_min64_maj": lambda ls: vote_weighted(
            [(l["answer"], l["confidence"].get("conf_min_win64", 0.0))
             for l in sorted(ls, key=lambda x: x["confidence"].get("conf_min_win64", 0.0), reverse=True)[: max(1, (len(ls) + 1) // 2)]]
        ),
        "top50_tail128_maj": lambda ls: vote_weighted(
            [(l["answer"], l["confidence"].get("conf_tail128", 0.0))
             for l in sorted(ls, key=lambda x: x["confidence"].get("conf_tail128", 0.0), reverse=True)[: max(1, (len(ls) + 1) // 2)]]
        ),
    }
    print(f"\n=== DeepConf Offline Voting Analysis ({label}, N={n}) ===")
    for name, fn in schemes.items():
        hits = 0
        for r in rows:
            valid = [l for l in r["lanes"] if l["finish_reason"] == "stop" and l["answer"]]
            if fn(valid) == r["expected"]:
                hits += 1
        print(f"  {name:20s}: {hits:2d}/{n} ({100.0 * hits / n:5.1f}%)")


def compare_pair(off_rows: list[dict], on_rows: list[dict], label: str) -> None:
    by_off = {r["id"]: r for r in off_rows}
    by_on = {r["id"]: r for r in on_rows}
    ids = [r["id"] for r in off_rows if r["id"] in by_on]
    n = len(ids)
    off_acc = sum(by_off[i]["maj_pass"] for i in ids)
    on_acc = sum(by_on[i]["maj_pass"] for i in ids)
    wins = sum(by_on[i]["maj_pass"] and not by_off[i]["maj_pass"] for i in ids)
    losses = sum(by_off[i]["maj_pass"] and not by_on[i]["maj_pass"] for i in ids)
    w_off = sum(by_off[i]["wall_s"] for i in ids)
    w_on = sum(by_on[i]["wall_s"] for i in ids)
    t_off = sum(by_off[i]["completion_tokens"] for i in ids)
    t_on = sum(by_on[i]["completion_tokens"] for i in ids)
    qstops = sum(by_on[i]["quorum_stopped"] for i in ids)
    canc = sum(by_on[i]["quorum_lanes_cancelled"] for i in ids)
    red_pct = 100.0 * (w_off - w_on) / max(1e-9, w_off)
    print(f"\n=== PAIRED QUORUM COMPARISON ({label}, N={n}) ===")
    print(f"  Accuracy : {off_acc}/{n} ({100*off_acc/n:.1f}%) -> {on_acc}/{n} ({100*on_acc/n:.1f}%)  (+{wins}/-{losses})")
    print(f"  Wall     : {w_off:.1f}s -> {w_on:.1f}s  ({w_off/max(1e-9, w_on):.2f}x, -{red_pct:.1f}%)")
    print(f"  Tokens   : {t_off} -> {t_on}  (-{100*(t_off-t_on)/max(1,t_off):.1f}%)")
    print(f"  Quorum   : triggered {qstops}/{n} ({100*qstops/n:.1f}%), cancelled {canc} straggler lanes")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--cache", default="artifacts/public_adapter_ab_180.json")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--ns", default="4,8", help="Comma-separated batch sizes")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reserve", type=int, default=1024)
    ap.add_argument("--loop-min", type=int, default=1024)
    ap.add_argument("--loop-rep", type=int, default=3)
    ap.add_argument("--loop-win", type=int, default=512)
    ap.add_argument("--loop-span", type=int, default=1)
    ap.add_argument("--out-prefix", default="results/v5_quorum_gpqa")
    args = ap.parse_args()

    all_tasks = json.loads(Path(args.cache).read_text())["tasks"]
    tasks = [t for t in all_tasks if t["id"].startswith("gpqa_")][: args.limit]
    print(f"Loaded {len(tasks)} GPQA-Diamond tasks from {args.cache}")

    for n_str in args.ns.split(","):
        n = int(n_str.strip())
        p_off = Path(f"{args.out_prefix}_n{n}_off.jsonl")
        p_on = Path(f"{args.out_prefix}_n{n}_on.jsonl")
        off_rows = run_arm(
            args.url, tasks, n, "off", p_off,
            temperature=args.temperature, seed=args.seed, max_tokens=args.max_tokens,
            reserve=args.reserve, loop_min=args.loop_min, loop_rep=args.loop_rep,
            loop_win=args.loop_win, loop_span=args.loop_span,
        )
        on_rows = run_arm(
            args.url, tasks, n, "mcq", p_on,
            temperature=args.temperature, seed=args.seed, max_tokens=args.max_tokens,
            reserve=args.reserve, loop_min=args.loop_min, loop_rep=args.loop_rep,
            loop_win=args.loop_win, loop_span=args.loop_span,
        )
        compare_pair(off_rows, on_rows, f"GPQA-{len(tasks)} B={n}")
        analyze_deepconf(off_rows, f"GPQA-{len(tasks)} B={n} Quorum-OFF")
        analyze_deepconf(on_rows, f"GPQA-{len(tasks)} B={n} Quorum-ON")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
