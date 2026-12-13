# Execution-Certified Inference — OpenAI-compatible local coordinator

A stdlib-only HTTP proxy (`127.0.0.1:8010` → upstream `127.0.0.1:8000` by default)
that lets any local OpenAI-compatible LLM answer some questions with
**execution-backed** outputs instead of autoregressive guessing.

```bash
python3 tools/exec_certified/server.py --port 8010 --upstream http://127.0.0.1:8000 \
    --modes direct_trace,program_aided     # or --modes all / --modes direct_trace / --modes none
python3 -m unittest discover -s tools/exec_certified -p 'test_*.py' -v
```

## Routes

| Mode | Trigger (general, no benchmark-specific rules) | Behaviour |
|---|---|---|
| `direct_trace` | last user message has a ```` ```python ```` block, asks about output/prints/returns/trace, and does **not** ask to write/fix/implement code | Snippet runs in sandbox. If OK, upstream only formats the verified stdout (`temperature=0`, `enable_thinking=false`, capped `max_tokens`). Otherwise falls back. |
| `program_aided` | no code block, prompt ≤ 12 000 chars, computational keywords (schedule, round-robin, makespan, simulate, permutation, JSON…) | Upstream writes one self-checking script → sandbox → at most **one** repair turn with the traceback → certified stdout is the answer. Otherwise falls back. |
| `passthrough` | everything else; **always** if `tools` present or prompt > 12 000 chars | Byte-exact forward (streams SSE when upstream streams). |

Any failed certification degrades to passthrough, so a request is never answered worse than by the upstream alone.

Responses stay OpenAI-compatible; certified responses add a top-level
`x_execution_certificate` object (`certificate_id, mode, source_sha256, ok, exit_code,
stdout, stderr, duration_ms, policy, timed_out, rejected_reason, attempts`).
With `stream: true`, certified answers are emitted as a minimal SSE stream.

Endpoints: `GET /health` (upstream health + `exec_certified: true` + counters
`total, direct_trace, program_aided, passthrough, cert_ok, cert_fallback`),
`GET /v1/models` (proxied), `POST /v1/chat/completions`, and any other `POST` (proxied).

## Sandbox (`sandbox.py`)

1. **Static AST check** (`check_python_safety(code) -> reason | None`): imports must be on
   an allow-list (`math, itertools, functools, collections, heapq, bisect, re, json, copy,
   operator, string, fractions, decimal, dataclasses, typing, enum, statistics, datetime,
   array, queue, random, …`); `os, sys, subprocess, socket, http, urllib, pathlib, time, …`
   are explicitly blocked. Rejected: `open, exec, eval, compile, __import__, input,
   breakpoint, globals, locals, vars`, any dunder name/attribute outside a small safe set,
   `getattr/setattr/delattr/hasattr` with non-constant or `_`-prefixed names, and
   `.format` combined with dunder-containing strings. Source > 64 KiB rejected.
2. **Isolated run**: `python3 -I -S -B` in a fresh temp dir (removed afterwards), `env` contains
   only `PYTHONHASHSEED=0`, its own process group (whole group SIGKILLed on timeout), 2 s wall
   timeout, `RLIMIT_CPU=2`, `RLIMIT_FSIZE=0`, `RLIMIT_NOFILE=16`, best-effort `RLIMIT_AS`,
   stdout/stderr capped at 64 KiB (output over the cap ⇒ `ok=false`).

## Design notes and limitations

- Limits are applied by a tiny `-c` bootstrap instead of `preexec_fn`, which is unsafe in
  multi-threaded servers.
- **macOS ignores `RLIMIT_AS`**: a memory bomb such as `[0]*10**9` is not capped by the
  kernel. The 2 s wall timeout bounds time, not memory. Treat the sandbox as a guard against
  accidents and careless model output, not a hostile-code boundary (for that, run the proxy
  inside a VM or container).
- Program-aided certification proves only that the model's *own* asserts hold. If the model
  encodes a wrong interpretation of the task, the certified answer will be wrong. Routing is
  keyword-based and can misfire; use `--modes` to ablate.
- `chat_template_kwargs: {"enable_thinking": false}` is sent only on the formatting call;
  servers that ignore unknown kwargs are unaffected.
- Python 3.9+ stdlib only; no pip dependencies.
