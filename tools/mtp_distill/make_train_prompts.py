#!/usr/bin/env python3
"""Generate 40 diverse NON-holdout coding / reasoning / tool-use prompts -> prompts_mtp_train.jsonl (tokenized through
tools/qwen4_chat_helper.py, the same chat encoder the engine uses). Hard-fails on ANY overlap with qwen4_holdout_v1.json."""

from __future__ import annotations

import os
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HELPER = HERE.parent / "qwen4_chat_helper.py"
SPRINT_DIR = Path(os.environ.get("QWEN4_HOLDOUT_DIR", "./holdout_v1"))
DEFAULT_HOLDOUT = SPRINT_DIR / "qwen4_holdout_v1.json"
DEFAULT_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp"))

CODE = [
    "Write a Python function that merges overlapping intervals and returns them sorted. Include type hints and three pytest cases.",
    "Implement an LRU cache in Rust without external crates, with O(1) get and put. Explain the ownership choices.",
    "Port this idea to TypeScript: a debounced async search box that cancels stale requests with AbortController.",
    "Write a SQL query that returns, per customer, the second most recent order date, handling customers with a single order.",
    "Give me a Go worker pool that processes jobs from a channel with graceful shutdown on context cancellation.",
    "Refactor a 200-line bash deployment script into small functions with set -euo pipefail and a trap for cleanup. Show the skeleton.",
    "Write a C++17 template for a fixed-capacity ring buffer with iterators and constexpr size queries.",
    "Explain and implement Dijkstra's algorithm with a binary heap in Python, then discuss when A* is preferable.",
    "Write a regular expression plus validation code that parses semantic version strings including pre-release and build metadata.",
    "Create a minimal Dockerfile and compose file for a FastAPI service with Postgres, healthchecks, and a non-root user.",
    "Implement a trie with prefix counting in Java and show how to extend it for autocomplete ranking.",
    "Find the bug: a Python generator-based pipeline silently drops the last batch when the input length is not divisible by the batch size.",
    "Write a Kotlin coroutine flow that retries with exponential backoff and jitter, and unit test it with virtual time.",
    "Design a rate limiter (token bucket) in Swift that is safe under concurrency using actors.",
    "Show how to memory-map a large binary file in C and iterate over fixed-size records safely, handling a truncated tail.",
]
REASON = [
    "A train leaves at 9:40 travelling 72 km/h; a second leaves the same station at 10:10 at 96 km/h on the same track. When does the second catch up and how far from the station?",
    "Three boxes are labeled apples, oranges, and mixed, and every label is wrong. You may draw one fruit from one box. How do you fix all labels? Justify each step.",
    "Estimate how many piano tuners work in a city of two million people. State assumptions and give a plausible range.",
    "Prove that the sum of the first n odd numbers equals n squared using induction, then give a geometric argument.",
    "A bag has 5 red and 7 blue marbles. Two are drawn without replacement. What is the probability they differ in color? Show the calculation two ways.",
    "Compare breadth-first and depth-first search for finding the shortest path in an unweighted graph and explain why one is correct and the other is not.",
    "Explain why the Monty Hall problem favors switching, then explain why people find it unintuitive.",
    "You have 8 identical-looking coins and one is slightly heavier. Find it with a balance scale in the fewest weighings and explain why that is optimal.",
    "Summarize the trade-offs between eventual and strong consistency for a shopping cart service and recommend one with reasons.",
    "Derive the time complexity of building a binary heap from an unsorted array of n elements and explain why it is not n log n.",
]
TOOLS_WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}]
TOOLS_FILES = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a UTF-8 text file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command and return stdout", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
TOOLS_CAL = [{"type": "function", "function": {"name": "create_event", "description": "Create a calendar event", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "start": {"type": "string"}, "duration_min": {"type": "integer"}}, "required": ["title", "start"]}}}]
TOOLS = [
    ("What's the weather in Lisbon right now, and should I pack an umbrella for tomorrow's walking tour?", TOOLS_WEATHER),
    ("Compare today's weather in Osaka and Vancouver in celsius and tell me which is nicer for a picnic.", TOOLS_WEATHER),
    ("Open the file src/config.yaml, tell me which keys look misconfigured, then list the five largest files under ./logs.", TOOLS_FILES),
    ("Find out which process is listening on port 8080 and read its startup script at /opt/app/start.sh.", TOOLS_FILES),
    ("Check how much disk space is left, and if less than 10 GB read /var/log/cleanup.log to see why.", TOOLS_FILES),
    ("Schedule a 45 minute design review next Tuesday at 14:30 titled 'Search relevance review' and another for the day after at 10:00.", TOOLS_CAL),
    ("Book a 30 minute dentist reminder for 2026-03-14 at 08:15, then a follow-up two weeks later.", TOOLS_CAL),
    ("Use whatever tools you need to tell me the Python version installed here and whether pytest is available.", TOOLS_FILES),
]
CHAT = [
    "Draft a polite but firm email asking a vendor to fix a recurring invoice error, with a clear deadline.",
    "Explain how a CPU cache hierarchy works to a smart teenager, using a library analogy, in under 250 words.",
    "Give me a 5-day beginner strength training plan with sets, reps, and simple swaps for a bad knee.",
    "Translate this to idiomatic Spanish and French, keeping the tone casual: 'Heads up, the build is flaky again; rerun it before you panic.'",
    "Write a short story opening (about 150 words) set on a research station where the clocks disagree.",
    "What are the main differences between Postgres and SQLite, and when should a small team pick each?",
    "Outline a rollout plan for migrating a monolith's authentication to OIDC with minimal downtime.",
]


def build_prompts():
    out = []
    for i, t in enumerate(CODE):
        out.append({"id": f"code_{i:02d}", "category": "coding", "messages": [{"role": "user", "content": t}], "tools": None})
    for i, t in enumerate(REASON):
        out.append({"id": f"reason_{i:02d}", "category": "reasoning", "messages": [{"role": "user", "content": t}], "tools": None})
    for i, (t, tools) in enumerate(TOOLS):
        out.append({"id": f"tool_{i:02d}", "category": "tool_use", "messages": [{"role": "user", "content": t}], "tools": tools})
    for i, t in enumerate(CHAT):
        out.append({"id": f"chat_{i:02d}", "category": "chat", "messages": [{"role": "user", "content": t}], "tools": None})
    return out


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def collect_strings(obj, acc):
    if isinstance(obj, str):
        acc.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_strings(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            collect_strings(v, acc)
    return acc


def shingles(s: str, n: int = 6):
    w = _norm(s).split()
    return {" ".join(w[i : i + n]) for i in range(max(0, len(w) - n + 1))}


def check_no_overlap(prompts, holdout_strings):
    """Zero tolerance: no exact/containment match and no shared 6-word shingle with any holdout string."""
    hold_norm = [_norm(h) for h in holdout_strings if len(h.strip()) >= 20]
    hold_sh = set()
    for h in holdout_strings:
        hold_sh |= shingles(h)
    bad = []
    for p in prompts:
        txt = " ".join(m["content"] for m in p["messages"])
        nt = _norm(txt)
        if any(nt == h or nt in h or h in nt for h in hold_norm) or (shingles(txt) & hold_sh):
            bad.append(p["id"])
    return bad


def tokenize(prompts, model_dir: Path, python: str):
    proc = subprocess.Popen([python, str(HELPER), "--model", str(model_dir)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        ready = json.loads(proc.stdout.readline())
        if not ready.get("ready"):
            raise SystemExit(f"tokenizer helper failed: {ready}")
        for p in prompts:
            req = {"op": "encode_chat", "messages": p["messages"], "reasoning_effort": "low"}
            if p["tools"]:
                req["tools"] = p["tools"]
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            if not resp.get("ok"):
                raise SystemExit(f"tokenize failed for {p['id']}: {resp.get('error')}")
            p["prompt_ids"] = resp["ids"]
            p["max_new"] = 200
            p["starts_in_think"] = resp["starts_in_think"]
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
    return prompts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=HERE / "prompts_mtp_train.jsonl")
    ap.add_argument("--python", default=sys.executable, help="interpreter that has tiktoken")
    ap.add_argument("--no-tokenize", action="store_true")
    args = ap.parse_args()

    prompts = build_prompts()
    assert len(prompts) == 40, len(prompts)
    hold = collect_strings(json.loads(args.holdout.read_text()), [])
    bad = check_no_overlap(prompts, hold)
    if bad:
        raise SystemExit(f"OVERLAP with holdout (refusing to write): {bad}")
    print(f"[prompts] {len(prompts)} prompts, 0 overlap vs {len(hold)} holdout strings")
    if not args.no_tokenize:
        tokenize(prompts, args.model_dir, args.python)
    with open(args.out, "w") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[prompts] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
