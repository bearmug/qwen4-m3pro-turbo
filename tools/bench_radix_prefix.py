#!/usr/bin/env python3
"""Measure live radix prefix reuse on a qwen4_engine --serve endpoint."""

import argparse
import json
from pathlib import Path
import re
from statistics import median
import sys
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


RADIX_FIELDS = (
    "radix_prefix_cache_nodes",
    "radix_prefix_cache_bytes",
    "radix_shared_bytes_saved",
)
CACHE_HEADER = "X-oMLX-Cache-Store"
SYSTEM = (
    "You are reviewing Linden, a Python service for background jobs. Use the repository "
    "snapshot and the user's branch notes. When asked for a label or identifier, "
    "return just that value, without Markdown or explanation.\n\n"
    "# Repository snapshot: linden/\n"
)
# Rough tokenizer proxy: split snake case and digit runs, group common operators,
# and count line breaks and indentation. The report uses server counts for measurements.
TOKEN_ESTIMATE = re.compile(r"[A-Za-z]+|[0-9]|->|==|!=|<=|>=|\n|(?m:^ +)|[^\s]")


def estimate_tokens(text):
    return len(TOKEN_ESTIMATE.findall(text))


def repository_context(target):
    areas = ("dispatch", "ledger", "archive", "catalog", "billing", "importer", "search", "reports")
    jobs = ("delivery", "receipt", "export", "refresh", "reconcile", "cleanup", "settlement")
    sections = [SYSTEM]
    size = estimate_tokens(SYSTEM)
    i = 0
    while size < target:
        area = areas[i % len(areas)]
        job = jobs[(i // len(areas)) % len(jobs)]
        module = f"{job}_{i // (len(areas) * len(jobs)) + 1}"
        backoff = 5 + i * 7 % 85
        block = f'''
## linden/{area}/{module}.py
```python
from linden.events import Job, Outcome
from linden.{area}.store import Store

QUEUE = "{area}.{module}"
RETRY_DELAY = {backoff}


def process(job: Job, store: Store) -> Outcome:
    """Apply {job} once per account and request key."""
    if not job.account_id:
        return Outcome.reject("missing account")
    with store.transaction(job.account_id) as tx:
        previous = tx.lookup(job.request_key)
        if previous is not None:
            return Outcome.replay(previous)
        if not tx.ready(QUEUE):
            return Outcome.retry_after(RETRY_DELAY)
        receipt = tx.apply(job.payload)
        tx.record(job.request_key, receipt)
        return Outcome.accept(receipt)
```
The {area} worker polls `{area}.{module}`. Failed writes are retried by the
scheduler; a completed receipt remains visible until the account is archived.
'''
        count = estimate_tokens(block)
        if size + count - target > target - size:
            break
        sections.append(block)
        size += count
        i += 1
    return "".join(sections), size


BRANCHES = (
    ("Delivery", "dispatch/delivery_1.py", "a replay after a worker restart", "REPLAY", "QUEUED"),
    ("Ledger", "ledger/receipt_1.py", "a request with no account identifier", "REJECT", "QUEUED"),
    ("Archive", "archive/export_1.py", "a stopped export queue", "RETRY", "COMPLETE"),
    ("Catalog", "catalog/refresh_1.py", "a refresh for a new request key", "ACCEPT", "COMPLETE"),
)


def branch_query(branch):
    area, path, scenario, label, old_label = BRANCHES[branch]
    return f'''{area} worker review — branch ticket {branch}
File under review: linden/{path}

The incident concerns {scenario}. The worker itself is not being changed in
this patch. We are checking the mapping from the worker outcome to the label
that the scheduler writes into its audit stream. A runbook example still uses
{old_label}, which came from the legacy scheduler before labels reflected the
worker outcome. Preserve the existing request key, account identifier, and
transaction boundary while reviewing the change.

Acceptance notes:
- The first event in the fixture is setup; do not report the setup label.
- The next event is the worker result. Its expected label is {label}.
- The final event is a metric sample, not a second result. Do not copy its tags.
- The harness compares the label as a case-sensitive string and treats extra
  explanation as a mismatch. Do not include an event body or a timestamp.
- If a comment in the snapshot mentions the older label, the fixture here
  takes precedence. There is no requirement to edit the comment today.

For this branch, what is the exact expected worker-result label?'''


def follow_up(branch):
    area, _, _, _, _ = BRANCHES[branch]
    return f'''Follow-up for the {area} review: the same fixture is now part of a daily
replay job. We kept the setup event and the metric sample so we can detect a
regression if either is mistaken for the result. The replay job resets its
local clock and assigns new trace identifiers, but it does not rename outcome
labels. The audit stream has both executions side by side; the second run
uses the same account and request key as the first fixture. For this review
we are checking just the expected label from the earlier fixture, not the
order of audit events or the behavior of a second transaction.
Return that same exact expected label on its own.'''


class Server:
    def __init__(self, base_url, timeout):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}))

    def request(self, path, payload=None, bypass=False):
        headers, data = {}, None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        if bypass:
            # server.mm gates both restore and save on this one header.
            headers[CACHE_HEADER] = "off"
        request = Request(self.base_url + path, data=data, headers=headers)
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"{path}: HTTP {exc.code}: {exc.read(1024).decode(errors='replace')}") from exc

    def health(self):
        health = self.request("/health")
        if health.get("status") != "healthy" or any(key not in health for key in RADIX_FIELDS):
            raise RuntimeError("/health is not healthy or is missing radix counters; use a Track 2A server")
        return health

    def turn(self, phase, branch, model, messages, bypass=False):
        response = self.request("/v1/chat/completions", {
            "model": model, "messages": messages, "stream": False,
            "temperature": 0.0, "max_tokens": 32, "reasoning_effort": "off",
        }, bypass=bypass)
        usage = response["usage"]
        content = response["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise RuntimeError(f"phase {phase}, branch {branch}: expected text content, got {content!r}")
        turn = {
            "phase": phase, "branch": branch, "cache_bypassed": bypass, "content": content,
            "ttft_s": usage["time_to_first_token"], "prefill_tok_s": usage["prompt_tokens_per_second"],
            "prompt_tokens": usage["prompt_tokens"], "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
            "prefix_cache_source": usage["prefix_cache_source"], "health": self.health(),
        }
        print(f"Phase {phase}, branch {branch}: TTFT {turn['ttft_s']:.4f}s, "
              f"prefill {turn['prefill_tok_s']:.1f} tok/s, cached {turn['cached_tokens']}/"
              f"{turn['prompt_tokens']} ({turn['prefix_cache_source']})", file=sys.stderr, flush=True)
        return turn


def radix(health):
    return {key: health[key] for key in RADIX_FIELDS}


def benchmark(args):
    server = Server(args.base_url, args.timeout)
    initial = server.health()
    model = args.model or initial["model"]
    shared, estimated = repository_context(args.shared_tokens)
    queries = [branch_query(i) for i in range(len(BRANCHES))]
    prompts = [[{"role": "system", "content": shared}, {"role": "user", "content": query}]
               for query in queries]

    cold = server.turn(1, 0, model, prompts[0], bypass=True)
    populated = [server.turn(2, i, model, prompt) for i, prompt in enumerate(prompts)]
    root_hits = populated[1:]  # Branch 0 seeds the tree; it is not a warm sample.
    root_tokens = max(turn["cached_tokens"] for turn in root_hits)
    continuations = []
    for i in (0, 2):
        history = prompts[i] + [{"role": "assistant", "content": populated[i]["content"]},
                                {"role": "user", "content": follow_up(i)}]
        continuations.append(server.turn(3, i, model, history))
    bypass = server.turn(4, 2, model, prompts[2], bypass=True)

    nodes, _, saved = RADIX_FIELDS
    warm_health = populated[-1]["health"]
    final = bypass["health"]
    checks = {
        "cold_branch0_bypassed": cold["cached_tokens"] == 0 and cold["prefix_cache_source"] == "none"
        and radix(initial) == radix(cold["health"]),
        "branch0_populated_from_cold": populated[0]["cached_tokens"] == 0,
        "branch0_greedy_parity": cold["content"] == populated[0]["content"],
        "branches_share_ram_root": all(t["prefix_cache_source"] == "ram"
                                       and t["cached_tokens"] == root_tokens > 0
                                       and 0 < t["prompt_tokens"] - root_tokens <= 512 for t in root_hits),
        "branch_snapshots_admitted": all(b["health"][nodes] > a[nodes] for a, b in zip(
            [cold["health"]] + [t["health"] for t in populated], populated)) and warm_health[saved] > 0,
        # Health has no eviction counter. Probe residency of both revisited branch
        # tails (not just the root), and reject a drop in observed node counts.
        "continuations_reused_branch_tails": all(t["prefix_cache_source"] == "ram" and
                                                t["cached_tokens"] > root_tokens for t in continuations),
        "continuation_nodes_nondecreasing": warm_health[nodes] <= continuations[0]["health"][nodes]
        <= continuations[1]["health"][nodes],
        "cold_branch2_bypassed": bypass["cached_tokens"] == 0 and bypass["prefix_cache_source"] == "none"
        and radix(continuations[-1]["health"]) == radix(final),
        "branch2_greedy_parity": bypass["content"] == populated[2]["content"],
    }
    warm_ttft = median(t["ttft_s"] for t in root_hits)
    return {
        "base_url": server.base_url, "model": model, "shared_tokens_target": args.shared_tokens,
        "shared_tokens_estimated": estimated, "branch_tokens_estimated": list(map(estimate_tokens, queries)),
        "follow_up_tokens_estimated": {i: estimate_tokens(follow_up(i)) for i in (0, 2)},
        "initial_health": initial, "ref_branch0_text": cold["content"],
        "turns": [cold, *populated, *continuations, bypass], "checks": checks, "passed": all(checks.values()),
        "summary": {
            "cold_ttft_s": cold["ttft_s"], "warm_branch_median_ttft_s": warm_ttft,
            "ttft_speedup_x": cold["ttft_s"] / warm_ttft if warm_ttft > 0 else None,
            **radix(final),
            "greedy_parity": all(checks[k] for k in ("cold_branch0_bypassed", "branch0_greedy_parity",
                                                     "cold_branch2_bypassed", "branch2_greedy_parity")),
        },
    }


def print_summary(report):
    s = report["summary"]
    nodes, used, saved = RADIX_FIELDS
    speedup = s["ttft_speedup_x"]
    print("\n| Metric | Value |\n| --- | ---: |")
    for metric, value in (
        ("Cold TTFT", f"{s['cold_ttft_s']:.4f} s"),
        ("Warm Branch Median TTFT", f"{s['warm_branch_median_ttft_s']:.4f} s"),
        ("TTFT Speedup (x)", f"{speedup:.2f}x" if speedup is not None else "n/a"),
        ("Radix Nodes", s[nodes]),
        ("Radix RAM (MiB)", f"{s[used] / 2**20:.2f}"),
        ("Shared Bytes Saved (MiB)", f"{s[saved] / 2**20:.2f}"),
        ("Greedy Parity", "PASS" if s["greedy_parity"] else "FAIL"),
    ):
        print(f"| {metric} | {value} |")
    print("\nWarm median: phase 2 branches 1–3 (excludes the branch 0 seed). Radix counters: end of run.")
    print("Continuation residency is checked via RAM branch-tail hits; /health has no eviction counter.")
    if not report["passed"]:
        print("Failed checks: " + ", ".join(key for key, passed in report["checks"].items() if not passed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Start a fresh, idle server without disk prefix caching and with ample context (e.g. --max-seq 16384) "
        "and RAM cache budget (QWEN4_PREFIX_CACHE_MIB). Set QWEN4_PREFIX_SAVE_TAIL_MIN=64 on the server: "
        "the default 1024 skips these short branch tails. Restart before each run."
    ))
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="server origin (default: %(default)s)")
    parser.add_argument("--model", help="request model ID (default: /health model)")
    parser.add_argument("--shared-tokens", type=int, default=12000,
                        help="approximate shared system/context tokens (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=900, help="HTTP timeout in seconds (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=Path("results/v4_track2a_radix_bench.json"),
                        help="JSON report path (default: %(default)s)")
    args = parser.parse_args()
    if args.shared_tokens <= 0 or args.timeout <= 0:
        parser.error("--shared-tokens and --timeout must be positive")
    try:
        report = benchmark(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 2
    print_summary(report)
    print(f"Report: {args.out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
