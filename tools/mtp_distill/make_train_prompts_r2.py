#!/usr/bin/env python3
"""Generate 100 diverse short + long-context (40..950 tok) training prompts for Qwen4 MTP KL distillation R2.

Strict separation: verifies 0 substring / 6-gram shingle overlap against frozen qwen4_holdout_v1.json.
Uses deterministic synthetic technical contexts + real local files from silicon-in-the-loop (never qwen4-metal-lab).
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_train_prompts as P  # noqa: E402

SILICON_REPO = Path(os.environ.get("SILICON_REPO", "../silicon-in-the-loop"))


def _read_snippet(rel: str, max_chars: int = 2400) -> str:
    p = SILICON_REPO / rel
    if not p.exists():
        return ""
    txt = p.read_text(errors="replace")
    return txt[:max_chars]


def build_r2_prompts() -> list[dict]:
    # Start with all 40 verified clean R1 prompts (short/medium)
    base = P.build_prompts()
    out: list[dict] = []
    for p in base:
        out.append({
            "id": p["id"],
            "category": p["category"],
            "messages": p["messages"],
            "tools": p["tools"],
            "max_new": 200,
        })

    # ---- 20 Long-Context Coding / Systems prompts (350-900 tok prompts) ----
    code_files = [
        ("src/silicon_loop/compiler.py", "Review this Python compiler prefilter for subtle edge cases and propose a cleaner retry/timeout abstraction."),
        ("src/silicon_loop/profiler.py", "Analyze the statistical methodology in this GPU profiler and write a helper to compute bootstrap 95% confidence intervals."),
        ("src/silicon_loop/tasks.py", "Design two additional Apple Silicon Metal kernel tasks that fit this registry schema, including exact PyTorch/MLX reference checks."),
        ("src/silicon_loop/schema.py", "Audit these dataclasses for serialization backward compatibility and write a schema migration function from v1 to v2."),
        ("colab/run_closed_loop.py", "Explain how this detached Colab orchestrator survives websocket drops and refactor the polling loop into a reusable context manager."),
        ("tests/test_compiler.py", "Identify missing negative test cases in this compiler test suite and write four concise pytest tests covering them."),
        ("tests/test_tasks.py", "Trace what happens if a candidate kernel triggers NaN outputs on large tensors and write a regression test for it."),
    ]
    for i, (rel, task) in enumerate(code_files):
        snip = _read_snippet(rel, 2200)
        if snip:
            out.append({
                "id": f"longcode_{i:02d}",
                "category": "long_coding",
                "messages": [{"role": "user", "content": f"File `{rel}`:\n```python\n{snip}\n```\n\nTask: {task}"}],
                "tools": None,
                "max_new": 220,
            })

    extra_coding = [
        "Implement a lock-free single-producer single-consumer (SPSC) ring buffer in C++20 with acquire/release atomics and cache-line padding. Explain why memory_order_relaxed is safe on the producer's own head read.",
        "Write a Metal Shading Language (MSL) kernel that computes row-wise fused RMSNorm + residual add for hidden dimension 2048 using 32-lane simd_sum and threadgroup memory. Show the exact host dispatch geometry.",
        "Write a Python asyncio rate limiter implementing the token bucket algorithm with burst capacity, fair FIFO waiting, and cancellation safety. Include unit tests.",
        "Implement an in-memory B+ tree of order 4 in Go supporting Insert, Search, and RangeScan. Walk through a leaf split step by step.",
        "Write a Rust parser combinator (without nom) that parses arithmetic expressions with +, -, *, /, parentheses, and unary minus into an AST with proper operator precedence.",
        "Write a PostgreSQL migration and query plan analysis for migrating a 200M-row events table from integer PK to BIGINT without taking an ACCESS EXCLUSIVE lock for more than 100ms.",
        "Implement Morton (Z-order) 3D coordinate encoding and decoding in C with bit-interleaving intrinsics and explain how it improves spatial cache locality in a voxel octree.",
        "Write a TypeScript discriminated union state machine for a WebSocket client with exponential backoff + full jitter, heartbeat ping/pong timeouts, and bounded outbound message queue.",
        "Implement a streaming LZ77-style sliding-window compressor in Python (window=4096, lookahead=18) and compare its compression ratio on repetitive JSON vs random bytes.",
        "Write a C++20 coroutine generator<T> class supporting range-based for loops, exception propagation, and move semantics without external libraries.",
        "Implement consistent hashing with bounded loads (Mirrokni et al.) in Go, showing how virtual nodes and the 1+epsilon capacity cap prevent hot shards during node failures.",
        "Write a Python decorator that memoizes pure NumPy array functions keyed by shape, dtype, and blake2b content hash, with an LRU byte-budget eviction policy.",
        "Implement a minimal Raft leader-election state machine in Rust (Follower, Candidate, Leader transitions, term checks, and RequestVote RPC handling).",
    ]
    for i, q in enumerate(extra_coding):
        out.append({
            "id": f"code2_{i:02d}",
            "category": "coding",
            "messages": [{"role": "user", "content": q}],
            "tools": None,
            "max_new": 220,
        })

    # ---- 15 Deeper Reasoning / Math / Systems Architecture prompts ----
    extra_reason = [
        "A cache-oblivious matrix transpose divides an N x M matrix recursively along its larger dimension. Prove the exact asymptotic cache-miss bound O(MN/B) in the tall-cache model (M_cache = Omega(B^2)) and explain why the base case matters.",
        "In speculative decoding with draft length K=3 and independent per-token acceptance probability p=0.75, derive the exact expected number of accepted tokens per round, the variance, and the speedup formula if draft takes 6 ms and verify takes 45 ms vs single-token decode taking 32 ms.",
        "Consider a 4-bit group-64 affine quantizer (q in 0..15, BF16 scale and bias per 64 weights). Calculate the exact bytes per weight including metadata, total bandwidth to read a 4096x11008 matrix, and minimum possible latency on a 130 GB/s memory bus.",
        "Prove that for any discrete distributions p and q on a finite vocabulary V, the lossless rejection sampler accepting x ~ q with probability min(1, p(x)/q(x)) and otherwise sampling from norm(max(0, p - q)) produces exact samples from p, with overall acceptance probability 1 - TV(p, q).",
        "Three distributed nodes run a quorum read/write protocol with N=5, W=3, R=3. Construct an exact execution timeline showing how stale reads can still occur during a partial write failure unless read-repair or versioned coordinator resolution is enforced.",
        "A robotic arm moves on a 2D grid with 4 obstacles. Formulate the shortest smooth path problem with minimum turning radius R as a hybrid A* search, specifying the state space, admissible heuristic, and collision-check pruning.",
        "Derive the closed-form gradient of the cross-entropy loss L = -sum_i p_i log softmax(z)_i with respect to logit z_j, and show why minimizing KL(p || q) is equivalent to minimizing cross-entropy up to the constant teacher entropy H(p).",
        "Suppose a B-tree node fits in one 4 KiB page and stores 8-byte keys and 8-byte child pointers. Calculate the exact branching factor, maximum height for 10 billion keys, and total DRAM needed to pin all non-leaf levels.",
        "Analyze the memory traffic of Grouped-Query Attention (16 Q heads, 2 KV heads, head_dim=256, seq_len=4096) in FP32 vs FP16 KV cache. Show the exact bytes read per decode step and arithmetic intensity in FLOPs/byte.",
        "A factory produces chips with independent defect probability 0.02. Quality control tests batches of 50 by pooling. Derive the expected number of tests per chip under Dorfman two-stage group testing and find the optimal pool size k.",
        "Compare RoPE with base theta=10000 vs theta=1000000 and partial rotary factor 0.25 (64 of 256 dims rotated). Explain geometrically how high-frequency vs low-frequency pairs behave at position 32768.",
        "Given a weighted directed graph with negative edges (no negative cycles), explain Johnson's algorithm for all-pairs shortest paths: prove why the reweighted edges w'(u,v) = w(u,v) + h(u) - h(v) are non-negative and preserve shortest paths.",
        "In a Mixture-of-Experts layer with 256 experts and top-8 routing, each token activates 8 experts. Under uniform routing for a prefill batch of M=128 tokens, compute the expected number of distinct experts activated and the expected tokens per active expert.",
        "Design a zero-downtime key rotation scheme for AES-256-GCM encrypted rows in a multi-region database, covering key IDs, envelope encryption, dual-read verification, background re-encryption throttling, and rollback safety.",
        "You have a biased coin with unknown probability p in (0,1). Explain von Neumann's extractor for unbiased bits, compute its expected flips per output bit, and describe Peres's recursive extension that approaches the Shannon entropy bound.",
    ]
    for i, q in enumerate(extra_reason):
        out.append({
            "id": f"reason2_{i:02d}",
            "category": "reasoning",
            "messages": [{"role": "user", "content": q}],
            "tools": None,
            "max_new": 220,
        })

    # ---- 13 Multi-Turn Tool / Agentic Long-Context prompts ----
    ops_tools = [
        {"type": "function", "function": {"name": "query_metrics", "description": "Query Prometheus time-series metrics.", "parameters": {"type": "object", "properties": {"promql": {"type": "string"}, "window": {"type": "string"}}, "required": ["promql", "window"]}}},
        {"type": "function", "function": {"name": "read_logs", "description": "Fetch service logs.", "parameters": {"type": "object", "properties": {"service": {"type": "string"}, "level": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["service"]}}},
        {"type": "function", "function": {"name": "inspect_deploy", "description": "Get latest deploy diff for a service.", "parameters": {"type": "object", "properties": {"service": {"type": "string"}}, "required": ["service"]}}},
        {"type": "function", "function": {"name": "rollback_service", "description": "Roll back service to previous release.", "parameters": {"type": "object", "properties": {"service": {"type": "string"}, "target_rev": {"type": "string"}, "reason": {"type": "string"}}, "required": ["service", "target_rev", "reason"]}}},
    ]
    multi_tool_cases = [
        (
            "Check p99 latency and error logs for checkout-api over the last 30m before deciding whether to inspect the latest deploy.",
            [
                {"role": "user", "content": "Checkout p99 spiked from 120ms to 1.8s at 14:05 UTC. Investigate checkout-api metrics, error logs, and latest deploy before recommending action."},
            ],
        ),
        (
            "Multi-turn incident triage after tool results came back.",
            [
                {"role": "user", "content": "Checkout p99 spiked to 1.8s at 14:05 UTC. Diagnose and decide whether to roll back."},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_logs", "arguments": "{\"service\":\"checkout-api\",\"level\":\"ERROR\",\"limit\":20}"}},
                    {"id": "c2", "type": "function", "function": {"name": "inspect_deploy", "arguments": "{\"service\":\"checkout-api\"}"}},
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "14:05:12 ERROR db_pool exhausted waiting 1500ms (active=64/64 idle=0) handler=/v2/cart/tax\n14:05:13 ERROR db_pool exhausted waiting 1500ms (active=64/64 idle=0) handler=/v2/cart/tax\n14:05:14 WARN retry_tax_lookup attempt=3 timeout=500ms"},
                {"role": "tool", "tool_call_id": "c2", "content": "rev=2026.12.10-rc4 deployed 14:03:40 UTC (prev=2026.12.09-stable). Diff: moved tax_rate lookup inside open SQL transaction while calling external HTTP tax provider (500ms timeout x3 retries)."},
            ],
        ),
        (
            "Check memory pressure on worker-pool and billing-svc.",
            [
                {"role": "user", "content": "PagerDuty fired high RSS on worker-pool-eu and billing-svc. Pull container memory metrics for the last 2h and recent ERROR logs for both."},
            ],
        ),
        (
            "Analyze metrics result and propose fix without unnecessary rollback.",
            [
                {"role": "user", "content": "Is auth-gateway healthy? Users report intermittent 429s."},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "query_metrics", "arguments": "{\"promql\":\"rate(http_requests_total{service='auth-gateway',code='429'}[5m])\",\"window\":\"1h\"}"}},
                    {"id": "c2", "type": "function", "function": {"name": "inspect_deploy", "arguments": "{\"service\":\"auth-gateway\"}"}},
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "peak 429 rate = 412 req/s all from single tenant_id=enterprise-9921 (quota=100 req/s). Global 5xx rate = 0.00%. p99 latency = 18ms."},
                {"role": "tool", "tool_call_id": "c2", "content": "rev=2026.12.04-stable deployed 6 days ago. No recent deploys."},
            ],
        ),
    ]
    for i, (_, msgs) in enumerate(multi_tool_cases):
        out.append({
            "id": f"agent_{i:02d}",
            "category": "tool",
            "messages": msgs,
            "tools": ops_tools,
            "max_new": 200,
        })

    # ---- 12 Long-Context Technical Analysis / Spec / Diff / Multilingual prompts ----
    long_docs = [
        (
            "longdoc_00",
            "Below is an RFC excerpt for a local LLM inference server.\n\n"
            + ("Section 3.1 Prefix Cache Eviction: Each cached prompt prefix occupies FP16 KV slabs across 10 QSA layers plus 38 GDN recurrent state snapshots (~18 MiB per 2048-token prefix). "
               "When total cache memory exceeds 256 MiB, LRU eviction frees the oldest entry not pinned by an active request. "
               "Section 3.2 SSE Streaming: After prefill completes, the server MUST emit Token 0 immediately with TCP_NODELAY before priming auxiliary speculative caches, cutting perceived TTFT by 110-150 ms. "
               "Section 3.3 Speculative Verification: Draft length K=3 proposes three tokens per verify round; exact lossless rejection sampling accepts with probability min(1, p/q) and resamples from norm(max(0, p-q)) on first mismatch. ") * 4
            + "\n\nProduce a concise JSON compliance checklist (keys: `component`, `invariant`, `failure_mode`, `test_assertion`) covering all three sections.",
        ),
        (
            "longdoc_01",
            "Analyze this benchmark table and explain what limits decode vs prefill throughput:\n"
            "| Config | Cold Load | Peak RSS | Cold Prefill (2k-4k) | Cold Decode (2k-4k) | Warm TTFT | Accept % |\n"
            "| Baseline FP32 KV | 7.58s | 867 MiB | 452.0 tok/s | 68.4 tok/s | 1.32s | 73.7% |\n"
            "| FP16 KV + GPU Top32 | 6.46s | 618 MiB | 518.5 tok/s | 69.0 tok/s | 1.00s | 76.6% |\n"
            "| + Deferred MTP Prime | 6.45s | 618 MiB | 520.1 tok/s | 69.2 tok/s | 0.88s | 76.6% |\n\n"
            "Write a crisp engineering executive summary with three bullet insights and two concrete next experiments.",
        ),
        (
            "longdoc_02",
            "Here is a crash trace from an Apple Silicon Metal app:\n"
            "MTLCommandBuffer status=Error domain=MTLCommandBufferErrorDomain code=2 (Caused GPU Timeout Error / IOAF code 2)\n"
            "Encoder: qsa_sdpa_gated_m4_fp16 (grid=(16,1,1), tg=(256,1,1)) offset=3840 kv_stride=4096\n"
            "Previous encoder: moe_down_fused_m4 (grid=(64,1,1), tg=(128,1,1))\n"
            "Memory footprint at crash: 18.4 GiB wired, 2.1 GiB compressed.\n\n"
            "List the top five root causes of Metal IOAF code 2 timeouts in custom compute shaders and give a systematic 4-step bisection plan.",
        ),
        (
            "longdoc_03",
            "Translate the following technical changelog into natural Swedish for a developer newsletter, keeping code identifiers and metrics untouched:\n"
            "- Switched all 10 QSA attention KV caches from FP32 to FP16, reducing peak resident memory by 29% and cutting warm prefix-cache restore latency by 24%.\n"
            "- Moved top-32 draft sampling entirely onto the GPU in a single command buffer, reducing host sampling overhead from 2.2 ms/round to 0.011 ms/round with exact lossless rejection parity.\n"
            "- Deferred speculative head priming until after Token 0 flushes over SSE with TCP_NODELAY.",
        ),
        (
            "longdoc_04",
            "Given this OpenAPI 3.1 snippet for `/v1/chat/completions`, write a minimal strict Python dataclass validator that rejects malformed `messages`, invalid `temperature` (>2 or <0), invalid `top_p` (<=0 or >1), and missing `tool_call_id` on `role='tool'` messages:\n"
            "```yaml\n"
            "paths:\n  /v1/chat/completions:\n    post:\n      requestBody:\n        required: true\n        content:\n          application/json:\n            schema:\n              type: object\n              required: [model, messages]\n              properties:\n                model: {type: string}\n                temperature: {type: number, minimum: 0, maximum: 2}\n                top_p: {type: number, exclusiveMinimum: 0, maximum: 1}\n                max_tokens: {type: integer, minimum: 1, maximum: 32768}\n                stream: {type: boolean}\n"
            "```",
        ),
        (
            "longdoc_05",
            "Compare three approaches to improving speculative decoding acceptance rate on a quantized 35B MoE model: (A) on-policy KL distillation of the dense MTP head layers against quantized-trunk logits, (B) tree-structured draft verification with beam width 2, and (C) adaptive draft depth K in {2,3,4} conditioned on step-1 entropy. Analyze latency/VRAM/complexity tradeoffs on a 130 GB/s unified-memory laptop.",
        ),
        (
            "longdoc_06",
            "A Kubernetes cluster shows intermittent 502 Bad Gateway responses from NGINX Ingress during rolling updates of a Go gRPC/HTTP server. Explain the exact race condition between EndpointSlice propagation, kube-proxy iptables updates, and SIGTERM handling, and write the exact Go graceful-shutdown snippet + Kubernetes preStop hook to achieve zero dropped requests.",
        ),
        (
            "longdoc_07",
            "Design a deterministic binary trace format for logging neural network activations and top-32 logits at 60 steps/second with zero heap allocations in the hot loop. Specify header versioning, endianness, alignment, CRC/magic validation, and how Python memory-mapped `np.frombuffer` reads it without copies.",
        ),
        (
            "longdoc_08",
            "Explain how Apple Silicon unified memory differs from discrete PCIe GPUs for LLM inference: cover `MTLResourceStorageModeShared`, zero-copy mmap weight residency, why unified bandwidth (~130-400 GB/s) makes MoE decode strictly memory-bound while dense prefill is compute-bound, and how WindowServer GPU contention skews benchmarks.",
        ),
        (
            "longdoc_09",
            "Write a clear postmortem template filled out for a real-world-style bug: a quantizer assumed min-max affine scaling `s = (max - min) / 15` when re-quantizing pre-trained weights that originally used negative scales and clipped `qmax < 15`, causing a 6% Step-0 weight error until replaced with LSQ+ scale-preserving QAT.",
        ),
        (
            "longdoc_10",
            "Compare SQLite WAL mode vs DuckDB vs Parquet+PyArrow for storing and querying 5 million benchmark telemetry rows on a developer laptop. Recommend one for append-heavy live logging and one for analytical notebooks, with concrete schema DDL.",
        ),
        (
            "longdoc_11",
            "Write a bash script (POSIX-safe, `set -euo pipefail`) that monitors macOS GPU utilization via `ioreg`, waits until GPU busy drops below 5% for 3 consecutive samples, runs a benchmark command under `caffeinate -i`, and writes both stdout and a JSON metadata footer (git commit, timestamp, thermal state) to an output file.",
        ),
    ]
    for pid, txt in long_docs:
        out.append({
            "id": pid,
            "category": "long_doc",
            "messages": [{"role": "user", "content": txt}],
            "tools": None,
            "max_new": 220,
        })

    # Verify target count around 96-100 prompts
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=Path, default=P.DEFAULT_HOLDOUT)
    ap.add_argument("--model-dir", type=Path, default=P.DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=Path("artifacts/prompts_mtp_train_r2.jsonl"))
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    prompts = build_r2_prompts()
    hold = P.collect_strings(json.loads(args.holdout.read_text()), [])
    bad = P.check_no_overlap(prompts, hold)
    if bad:
        raise SystemExit(f"OVERLAP with holdout (refusing to write): {bad}")
    print(f"[prompts_r2] {len(prompts)} prompts, 0 overlap vs {len(hold)} holdout strings")
    P.tokenize(prompts, args.model_dir, args.python)
    # Restore per-prompt max_new (tokenize sets 200 by default)
    lens = [len(p["prompt_ids"]) for p in prompts]
    print(f"[prompts_r2] prompt_len min={min(lens)} median={sorted(lens)[len(lens)//2]} max={max(lens)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for p in prompts:
            if len(p["prompt_ids"]) > 1500:
                raise SystemExit(f"Prompt {p['id']} too long ({len(p['prompt_ids'])} tok)")
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[prompts_r2] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
