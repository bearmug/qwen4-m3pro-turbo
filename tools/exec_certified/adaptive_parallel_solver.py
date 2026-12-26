"""Adaptive parallel execution-certified solver for local Qwen4-35B-A3B.

Implements the Campaign #3 verified M3-Pro inference stack:
1. Adaptive exact concurrent sibling search (`B=2 -> 4 -> 8`) sharing an
   identical prompt prefix for KV/GDN prefix reuse and batched MoE expert
   sharing (`llama-server -np 8`, `oMLX`, or `qwen4-m3pro-turbo`).
2. Local adversarial & differential verification (inspired by ACE/TCS/TTSP)
   to reduce public-example false positives (61.3% precision in Campaign #3):
   generates boundary/stress probes, filters out candidates that crash or TLE,
   and breaks ties across surviving siblings via differential output consensus.
3. Residual-only frontier diagnosis escalation: triggered ONLY when all local
   waves fail, requesting a ~600-word algorithmic diagnosis (no full code)
   and regenerating locally with the same isolated verifier.

Never grades against hidden test data (`eval` or private test fields are never
read). Code `pass` strictly means verified against public examples and local
adversarial probes.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

if __package__:
    from . import router, sandbox, v4_hard_solver as v4
else:
    import router  # type: ignore
    import sandbox  # type: ignore
    import v4_hard_solver as v4  # type: ignore

CODE_SYSTEM_PROMPT = "Return the complete solution in one Python code block."
ADVERSARIAL_SYSTEM_PROMPT = (
    "You are an adversarial test generator. Given a coding problem, output ONLY "
    "a JSON array of edge-case or stress test inputs designed to expose off-by-one "
    "errors, boundary bugs, ties, overflow, or O(N^2) timeouts. Do not write code."
)
ESCALATE_REGEN_SYSTEM_PROMPT = (
    "Return the complete corrected solution in one Python code block. "
    "Apply the algorithmic diagnosis carefully and handle all edge cases."
)
DOUBLE_ORACLE_BF_SYSTEM_PROMPT = (
    "You are an independent naive reference solver. Given ONLY a coding problem, "
    "write a simple, obviously correct brute-force Python solution optimized for "
    "small inputs (clarity and exactness over asymptotic speed). Return the complete "
    "solution in one Python code block."
)
TTSP_REVISION_SYSTEM_PROMPT = (
    "Return the complete corrected solution in one Python code block. "
    "Fix the exact root cause exposed by the minimal failing counterexample without "
    "hardcoding any test cases."
)

JSON_BLOCK_RE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)```", re.S | re.I)

# Isolated probe runner using the same rlimits, AST safety, and import allow-list
# as v4_hard_solver._BOOTSTRAP, capturing normalized outputs for differential checks.
_PROBE_BOOTSTRAP = r'''
import ast, builtins, sys, resource, json, traceback, types
import typing, collections, math, heapq, bisect, itertools, functools
for name, limit in [('RLIMIT_CPU', 2), ('RLIMIT_FSIZE', 0), ('RLIMIT_NOFILE', 16),
                    ('RLIMIT_AS', 2 << 30), ('RLIMIT_CORE', 0)]:
    try:
        resource.setrlimit(getattr(resource, name), (limit, limit))
    except (AttributeError, ValueError, OSError):
        pass
source, action, fixture, allowed, blocked = sys.argv[1:]
sys.argv = ['snippet.py']
program = compile(source, '<snippet>', 'exec')
allowed, blocked = set(json.loads(allowed)), set(json.loads(blocked))

def recursion_limit(limit):
    sys.setrecursionlimit(min(limit, 100000))

stdio = types.SimpleNamespace(stdin=sys.stdin, stdout=sys.stdout,
                              setrecursionlimit=recursion_limit)

def import_allowed(name, globals=None, locals=None, fromlist=(), level=0):
    if not level and action == 'stdin' and name == 'sys':
        return stdio
    if level or name.split('.')[0] not in allowed:
        raise ImportError('module not allowed: ' + name)
    return builtins.__import__(name, globals, locals, fromlist, level)

safe = {k: v for k, v in vars(builtins).items() if k not in blocked}
safe['__import__'] = import_allowed
if action == 'stdin':
    safe['input'] = input
ns = {'__name__': '__main__', '__builtins__': safe}
if action == 'method':
    for name in ('List', 'Optional', 'Dict', 'Tuple', 'Set', 'Any'):
        ns[name] = getattr(typing, name)
    for module in (collections, math, heapq, bisect, itertools, functools):
        ns[module.__name__] = module
    for name in ('defaultdict', 'Counter', 'deque'):
        ns[name] = getattr(collections, name)
exec(program, ns)
if action == 'expr':
    expr = ast.literal_eval(fixture)
    actual = eval(compile(expr, '<adversarial probe>', 'eval'), ns)
    sys.stdout.write(repr(actual))
elif action == 'method':
    method, args, kwargs = ast.literal_eval(fixture)
    actual = getattr(ns['Solution'](), method)(*args, **kwargs)
    sys.stdout.write(repr(actual))
'''


@dataclass(frozen=True)
class AdaptiveConfig:
    """Configuration for adaptive parallel search and verification."""

    waves: Tuple[int, ...] = (2, 2, 4)  # Cumulative B=2 -> 4 -> 8
    temperatures: Tuple[float, ...] = (0.0, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6)
    reasoning_effort: str = "high"
    think_budget_reserve: int = v4.THINK_BUDGET_RESERVE
    max_tokens: int = 4096
    probe_max_tokens: int = 512
    probe_wall_timeout_s: float = 2.0
    max_adversarial_probes: int = 4
    enable_adversarial_check: bool = True
    enable_double_oracle: bool = False
    double_oracle_replenish_retries: int = 2
    enable_ttsp_revision: bool = False
    ttsp_revision_lanes: int = 4
    escalation_siblings: int = 2
    escalation_word_cap: int = 600
    extra_body: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Candidate:
    """A single generated sibling candidate and its public verification state."""

    index: int
    wave: int
    temperature: float
    finish_reason: str
    raw_text: str
    code: str
    public_reason: str
    public_detail: str
    public_passed: bool
    probe_outputs: List[Optional[str]] = field(default_factory=list)
    probe_failures: int = 0
    consensus_score: int = 0


EscalationFn = Callable[[str, List[v4.Example], List[str]], Optional[str]]


class _ThreadSafeRun:
    """Thread-safe OpenAI-compatible chat client with aggregated usage stats."""

    def __init__(self, client: Any, model: str, max_tokens: int, cfg: AdaptiveConfig):
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.cfg = cfg
        self.attempts = 0
        self.usage: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
    ) -> Tuple[str, str]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "temperature": temperature,
            "stream": False,
            "think_budget_reserve": self.cfg.think_budget_reserve,
            "reasoning_effort": reasoning_effort or self.cfg.reasoning_effort,
            "messages": messages,
        }
        if enable_thinking is False:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if self.cfg.extra_body:
            payload.update(self.cfg.extra_body)

        with self._lock:
            self.attempts += 1

        response = self.client.upstream_post(
            "/v1/chat/completions",
            payload,
            headers={"X-oMLX-Cache-Store": "off"},
        )
        try:
            with self._lock:
                router._add_usage(self.usage, response)
            choice = response["choices"][0]
            return choice["finish_reason"], router._choice_text(response)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            raise router.UpstreamError("invalid chat completion response") from exc


def _infer_task_kind(category: str, prompt: str, examples: Sequence[v4.Example]) -> Tuple[str, Optional[str]]:
    if examples:
        kind = examples[0].kind
        method_name = examples[0].given[0] if kind == "method" else None
        return kind, method_name
    if category == "humaneval_plus":
        return "expr", None
    method_name = v4._lcb_method(prompt)
    return ("method", method_name) if method_name else ("stdin", None)


def _extract_json_array(text: str) -> List[Any]:
    visible = v4.visible_text(text)
    candidates = JSON_BLOCK_RE.findall(visible)
    candidates.append(visible)
    for raw in candidates:
        raw = raw.strip()
        if not raw:
            continue
        start = raw.find("[")
        end = raw.rfind("]")
        if start == -1 or end == -1 or end <= start:
            continue
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, list):
                return parsed
        except ValueError:
            continue
    return []


def parse_adversarial_probes(
    raw_text: str,
    kind: str,
    *,
    method_name: Optional[str] = None,
    max_probes: int = 4,
) -> List[Any]:
    """Validate and normalize LLM-generated adversarial probe inputs safely."""
    items = _extract_json_array(raw_text)
    probes: List[Any] = []
    seen = set()

    for item in items:
        if len(probes) >= max_probes:
            break
        if kind == "stdin":
            val = item.get("stdin") if isinstance(item, dict) else item
            if not isinstance(val, str):
                continue
            cleaned = val.replace("\r\n", "\n")
            if not cleaned.strip() or len(cleaned) > 4096:
                continue
            if not cleaned.endswith("\n"):
                cleaned += "\n"
            if cleaned not in seen:
                seen.add(cleaned)
                probes.append(cleaned)
        elif kind == "expr":
            expr = item.get("expr") if isinstance(item, dict) else item
            if not isinstance(expr, str):
                continue
            expr = expr.strip()
            if not expr or len(expr) > 512:
                continue
            tree = v4._tree(expr, "eval")
            if tree is None or not isinstance(tree.body, ast.Call):
                continue
            if sandbox.check_python_safety(expr) is not None:
                continue
            if expr not in seen:
                seen.add(expr)
                probes.append(expr)
        elif kind == "method" and method_name:
            args: List[Any] = []
            kwargs: Dict[str, Any] = {}
            if isinstance(item, dict):
                if isinstance(item.get("args"), list):
                    args = item["args"]
                if isinstance(item.get("kwargs"), dict):
                    kwargs = item["kwargs"]
                elif "args" not in item and "kwargs" not in item:
                    kwargs = dict(item)
            elif isinstance(item, list):
                args = item
            else:
                continue
            key = json.dumps([args, kwargs], sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                probes.append((method_name, args, kwargs))
    return probes


def _run_probe(code: str, kind: str, probe: Any, timeout: float, *, stdio: bool) -> Tuple[str, str]:
    """Execute one candidate against one adversarial probe inside isolated sandbox."""
    if v4._safety_check(code, stdio=stdio) is not None:
        return "sandbox_rejected", ""
    fixture = "" if kind == "stdin" else repr(probe)
    cmd = [
        sys.executable, "-I", "-S", "-B", "-c", _PROBE_BOOTSTRAP,
        code, kind, fixture,
        json.dumps(sorted(sandbox.ALLOWED_MODULES)),
        json.dumps(sorted(sandbox.BLOCKED_BUILTINS)),
    ]
    if timeout <= 0:
        return "sandbox_timeout", ""
    try:
        with tempfile.TemporaryDirectory(prefix="exc_cert_probe_") as workdir, tempfile.TemporaryFile() as inp:
            if kind == "stdin":
                inp.write(str(probe).encode("utf-8"))
                inp.seek(0)
            with subprocess.Popen(
                cmd, cwd=workdir, env={"PYTHONHASHSEED": "0"}, stdin=inp,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                start_new_session=True,
            ) as proc:
                boxes: Tuple[List[Tuple[bytes, bool]], List[Tuple[bytes, bool]]] = ([], [])
                threads = [
                    threading.Thread(target=sandbox._pump, args=(pipe.fileno(), box), daemon=True)
                    for pipe, box in zip((proc.stdout, proc.stderr), boxes)
                ]
                for t in threads:
                    t.start()
                timed_out = False
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                finally:
                    sandbox._kill_group(proc)
                    proc.wait()
                    for t in threads:
                        t.join(timeout=1)
                (out, cut), _ = [box[0] if box else (b"", True) for box in boxes]
    except (OSError, ValueError):
        return "sandbox_error", ""
    if timed_out:
        return "sandbox_timeout", ""
    if cut or proc.returncode:
        return "execution_error", ""
    stdout = out.decode("utf-8", "replace")
    return "ok", v4._norm_stdout(stdout) if kind == "stdin" else stdout.strip()


def generate_adversarial_probes(
    run: _ThreadSafeRun,
    prompt: str,
    kind: str,
    *,
    method_name: Optional[str],
    max_probes: int,
    probe_max_tokens: int,
) -> List[Any]:
    """Ask the local model for a compact JSON list of adversarial edge-case inputs."""
    if kind == "stdin":
        fmt = 'a JSON array of raw stdin strings, e.g. ["0\\n", "1 1\\n"]'
    elif kind == "expr":
        fmt = 'a JSON array of Python call expression strings, e.g. ["f(0)", "f(-1)"]'
    else:
        fmt = f'a JSON array of argument lists or keyword dicts for `{method_name}`, e.g. [[[0]], [[1, 1]]]'
    user_msg = (
        f"Generate up to {max_probes} distinct adversarial boundary or stress inputs for this problem.\n"
        f"Return ONLY {fmt} inside a ```json block.\n\n"
        f"PROBLEM:\n{prompt}"
    )
    try:
        finish, text = run.chat(
            [
                {"role": "system", "content": ADVERSARIAL_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=probe_max_tokens,
            reasoning_effort="low",
            enable_thinking=False,
        )
    except router.UpstreamError:
        return []
    if finish != "stop":
        return []
    return parse_adversarial_probes(text, kind, method_name=method_name, max_probes=max_probes)


def evaluate_adversarial_consensus(
    survivors: List[Candidate],
    probes: Sequence[Any],
    *,
    kind: str,
    stdio: bool,
    timeout_s: float,
) -> Tuple[Optional[Candidate], bool, int]:
    """Run adversarial probes across public-passing survivors and rank by consensus.

    Returns ``(best_candidate, has_disagreement, rejected_count)``.
    A survivor that crashes or times out on any adversarial probe is disqualified
    when clean survivors exist; if all survivors fail probes, returns ``None`` so
    the outer solver can escalate to the next wave or frontier diagnosis.
    """
    if not survivors:
        return None, False, 0
    if not probes:
        # No adversarial probes available: keep deterministic/earliest public survivor.
        best = sorted(survivors, key=lambda c: (c.temperature > 0.0, c.index))[0]
        return best, False, 0

    for cand in survivors:
        if len(cand.probe_outputs) == len(probes):
            continue
        cand.probe_outputs = []
        cand.probe_failures = 0
        for probe in probes:
            status, out = _run_probe(cand.code, kind, probe, timeout_s, stdio=stdio)
            if status == "ok":
                cand.probe_outputs.append(out)
            else:
                cand.probe_outputs.append(None)
                cand.probe_failures += 1

    clean = [c for c in survivors if c.probe_failures == 0]
    rejected = len(survivors) - len(clean)
    if not clean:
        return None, False, rejected

    # Compute differential agreement score across all probes among clean survivors.
    has_disagreement = False
    for cand in clean:
        cand.consensus_score = 0

    for p_idx in range(len(probes)):
        counts = Counter(c.probe_outputs[p_idx] for c in clean)
        if len(counts) > 1:
            has_disagreement = True
        for cand in clean:
            cand.consensus_score += counts[cand.probe_outputs[p_idx]]

    # Rank by highest differential consensus, then deterministic temperature, then earliest sibling.
    ranked = sorted(clean, key=lambda c: (-c.consensus_score, c.temperature > 0.0, c.index))
    return ranked[0], has_disagreement, rejected


@dataclass
class DoubleOracleResult:
    """Outcome of candidate-blind split-role double-oracle verification."""

    bf_attempts: int = 0
    valid_bfs: int = 0
    replenished: bool = False
    oracle_cases: List[Tuple[Any, str]] = field(default_factory=list)
    rejected_count: int = 0
    counterexample: Optional[Tuple[Any, str, str, str]] = None  # (probe, expected, actual, buggy_code)


def _format_probe_for_prompt(kind: str, probe: Any) -> str:
    if kind == "stdin":
        return str(probe)
    if kind == "expr":
        return str(probe)
    return repr(probe)


def _candidate_passes_oracle_cases(
    code: str,
    oracle_cases: Sequence[Tuple[Any, str]],
    *,
    kind: str,
    stdio: bool,
    timeout_s: float,
) -> Tuple[bool, Optional[Tuple[Any, str, str]]]:
    """Check a single candidate against unanimous double-oracle cases.

    Returns ``(passed_all, shortest_counterexample)`` where a counterexample is
    ``(probe, expected_output, actual_output_or_status)``.
    """
    failures: List[Tuple[int, Any, str, str]] = []
    for probe, expected in oracle_cases:
        status, out = _run_probe(code, kind, probe, timeout_s, stdio=stdio)
        if status != "ok" or out != expected:
            actual = out if status == "ok" else f"<{status}>"
            size = len(_format_probe_for_prompt(kind, probe))
            failures.append((size, probe, expected, actual))
    if not failures:
        return True, None
    failures.sort(key=lambda item: item[0])
    _, probe, expected, actual = failures[0]
    return False, (probe, expected, actual)


def build_double_oracle_cases(
    run: _ThreadSafeRun,
    prompt: str,
    examples: List[v4.Example],
    probes: Sequence[Any],
    *,
    kind: str,
    stdio: bool,
    timeout_s: float,
    replenish_retries: int = 2,
) -> DoubleOracleResult:
    """Generate two independent candidate-blind naive reference solvers with adaptive replenishment.

    Implements the Campaign #4 Astra + Grok peer-reviewed protocol:
    - Strictly candidate-blind: prompts contain ONLY the problem statement, never candidate code.
    - Uses full ``run.max_tokens`` so thinking traces do not truncate reference code.
    - Attempts two initial independent seeds; if exactly 1 passes public examples
      (the stranded ``valid_bfs=1`` bottleneck holding 50% of Campaign #4 false positives),
      retries up to ``replenish_retries`` fresh seeds and stops immediately upon hitting 2.
    - Strict unanimous double-oracle gate: if ``len(valid_bfs) < 2``, returns immediately with
      zero oracle cases so downstream TTSP revision spends zero tokens.
    """
    result = DoubleOracleResult()
    if not examples or not probes:
        return result

    valid_codes: List[str] = []

    def _try_bf(seed_idx: int, temperature: float) -> Optional[str]:
        result.bf_attempts += 1
        user_msg = (
            f"Independent reference implementation #{seed_idx}. Write a simple, obviously "
            f"correct brute-force Python solution for small inputs.\n\nPROBLEM:\n{prompt}"
        )
        try:
            finish, text = run.chat(
                [
                    {"role": "system", "content": DOUBLE_ORACLE_BF_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=temperature,
            )
        except router.UpstreamError:
            return None
        if finish != "stop":
            return None
        code = v4.extract_python(text)
        if not code:
            return None
        reason, _ = v4.verify_code(code, examples, stdio=stdio)
        if reason != "public_examples_passed":
            return None
        return code

    # Initial 2 independent seeds. If seed 1 fails and no replenishment is allowed,
    # reaching 2 valid BFs is impossible, so skip seed 2 immediately.
    bf0 = _try_bf(1, 0.2)
    if bf0 is not None:
        valid_codes.append(bf0)
    if bf0 is not None or replenish_retries > 0:
        bf1 = _try_bf(2, 0.5)
        if bf1 is not None:
            valid_codes.append(bf1)

    # Adaptive candidate-blind reference-solver replenishment when stranded at valid_bfs == 1.
    if len(valid_codes) == 1 and replenish_retries > 0:
        replenish_temps = (0.7, 0.85, 0.95, 1.0)
        for r_idx in range(replenish_retries):
            temp = replenish_temps[min(r_idx, len(replenish_temps) - 1)]
            extra_bf = _try_bf(3 + r_idx, temp)
            if extra_bf is not None:
                valid_codes.append(extra_bf)
                result.replenished = True
                break

    result.valid_bfs = len(valid_codes)
    if len(valid_codes) < 2:
        return result

    # Keep ONLY probes where both independent public-passing BFs execute cleanly and agree verbatim.
    bf_a, bf_b = valid_codes[0], valid_codes[1]
    for probe in probes:
        st_a, out_a = _run_probe(bf_a, kind, probe, timeout_s, stdio=stdio)
        if st_a != "ok":
            continue
        st_b, out_b = _run_probe(bf_b, kind, probe, timeout_s, stdio=stdio)
        if st_b == "ok" and out_a == out_b:
            result.oracle_cases.append((probe, out_a))
    return result


def filter_by_double_oracle(
    survivors: List[Candidate],
    oracle_result: DoubleOracleResult,
    *,
    kind: str,
    stdio: bool,
    timeout_s: float,
) -> List[Candidate]:
    """Filter public-passing survivors against unanimous double-oracle cases.

    Records rejected count and shortest counterexample on ``oracle_result``.
    If ``oracle_result.oracle_cases`` is empty, returns ``survivors`` untouched.
    """
    if not oracle_result.oracle_cases or not survivors:
        return list(survivors)

    passed: List[Candidate] = []
    shortest_ce: Optional[Tuple[int, Any, str, str, str]] = None
    for cand in survivors:
        ok, ce = _candidate_passes_oracle_cases(
            cand.code,
            oracle_result.oracle_cases,
            kind=kind,
            stdio=stdio,
            timeout_s=timeout_s,
        )
        if ok:
            passed.append(cand)
        elif ce is not None:
            probe, expected, actual = ce
            size = len(_format_probe_for_prompt(kind, probe))
            if shortest_ce is None or size < shortest_ce[0]:
                shortest_ce = (size, probe, expected, actual, cand.code)

    oracle_result.rejected_count = len(survivors) - len(passed)
    if not passed and shortest_ce is not None:
        _, probe, expected, actual, buggy_code = shortest_ce
        oracle_result.counterexample = (probe, expected, actual, buggy_code)
    return passed


def _run_ttsp_revisions(
    run: _ThreadSafeRun,
    messages: List[Dict[str, Any]],
    *,
    wave_idx: int,
    start_index: int,
    lanes: int,
    buggy_code: str,
    counterexample_desc: str,
    examples: List[v4.Example],
    stdio: bool,
) -> List[Candidate]:
    """Run concurrent predicate-gated TTSP self-play revision lanes from a minimal counterexample."""
    rev_messages = [
        {"role": "system", "content": TTSP_REVISION_SYSTEM_PROMPT},
        *messages,
        {
            "role": "user",
            "content": (
                "A previous candidate failed on a verified minimal counterexample.\n\n"
                f"FAILING CANDIDATE:\n```python\n{buggy_code}\n```\n\n"
                f"MINIMAL COUNTEREXAMPLE:\n{counterexample_desc}\n\n"
                "Identify the algorithmic bug and return the complete corrected Python solution."
            ),
        },
    ]
    rev_temps = tuple(0.2 + 0.2 * min(i, 3) for i in range(max(1, lanes)))
    return _generate_wave(
        run,
        rev_messages,
        wave_idx=wave_idx,
        start_index=start_index,
        count=max(1, lanes),
        temperatures=rev_temps,
        examples=examples,
        stdio=stdio,
    )


def _generate_wave(
    run: _ThreadSafeRun,
    base_messages: List[Dict[str, Any]],
    *,
    wave_idx: int,
    start_index: int,
    count: int,
    temperatures: Sequence[float],
    examples: List[v4.Example],
    stdio: bool,
) -> List[Candidate]:
    """Fire ``count`` concurrent sibling completions sharing the exact prompt prefix."""

    def _one(offset: int) -> Candidate:
        idx = start_index + offset
        temp = temperatures[idx] if idx < len(temperatures) else 0.6
        finish, text = run.chat(base_messages, temperature=temp)
        code = v4.extract_python(text)
        reason, detail = v4.verify_code(code, examples, stdio=stdio)
        if finish != "stop":
            reason = "length" if finish == "length" else "non_stop_finish"
            detail = f"Completion did not stop normally (finish_reason={finish!r})." + (f"\n{detail}" if detail else "")
        return Candidate(
            index=idx,
            wave=wave_idx,
            temperature=temp,
            finish_reason=finish,
            raw_text=text,
            code=code,
            public_reason=reason,
            public_detail=detail,
            public_passed=(reason == "public_examples_passed"),
        )

    if count <= 1:
        return [_one(0)]
    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(_one, offset) for offset in range(count)]
        return [f.result() for f in futures]


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return " ".join(words[:max_words]).strip()


def make_cli_escalation_fn(command: Sequence[str], *, word_cap: int = 600, timeout_s: float = 120.0) -> EscalationFn:
    """Create a pluggable residual-only diagnosis escalator backed by a CLI command.

    The command receives the structured diagnosis prompt on stdin and returns
    an algorithmic diagnosis (<= word_cap words, no full code) on stdout.
    Compatible with ``grok``, ``codex``, or any custom diagnosis wrapper.
    """

    def _escalate(prompt: str, examples: List[v4.Example], diagnostics: List[str]) -> Optional[str]:
        diag_summary = "\n".join(f"- {d[:300]}" for d in diagnostics[:4]) or "- all local siblings failed public/adversarial checks"
        diagnosis_prompt = (
            f"Provide a crisp algorithmic diagnosis (max {word_cap} words) for why local attempts failed "
            f"this coding problem. Identify the exact mathematical invariant, data structure, complexity "
            f"trap, and boundary edge cases. Do NOT write a complete code solution.\n\n"
            f"PROBLEM:\n{prompt}\n\n"
            f"PUBLIC EXAMPLES COUNT: {len(examples)}\n"
            f"LOCAL FAILURE DIAGNOSTICS:\n{diag_summary}\n"
        )
        try:
            proc = subprocess.run(
                list(command),
                input=diagnosis_prompt,
                text=True,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return _truncate_words(proc.stdout.strip(), word_cap)

    return _escalate


def solve_task_adaptive(
    task: Dict[str, Any],
    *,
    url: str = router.DEFAULT_UPSTREAM,
    model: str = "qwen4-35b-a3b-turbo",
    config: Optional[AdaptiveConfig] = None,
    client: Any = None,
    escalate_fn: Optional[EscalationFn] = None,
) -> Dict[str, Any]:
    """Solve a coding task using adaptive B=2->4->8 search + adversarial verification + residual escalation."""
    cfg = config or AdaptiveConfig()
    t0 = time.monotonic()
    category = task["category"]
    messages = [{"role": m["role"], "content": m["content"]} for m in task["messages"]]
    prompt = "\n".join(m["content"] for m in messages if m["role"] == "user")
    route = "code" if category in v4.CODE else "unsupported"

    row: Dict[str, Any] = {
        "event": "case",
        "exec_certified": True,
        "solver": "adaptive_parallel_v2" if (cfg.enable_double_oracle or cfg.enable_ttsp_revision) else "adaptive_parallel_v1",
        "id": task["id"],
        "category": category,
        "route": route,
        "pass": False,
        "reason": "unsupported_category",
        "pass_basis": (
            "double_oracle_and_adversarial"
            if cfg.enable_double_oracle
            else ("public_and_adversarial" if cfg.enable_adversarial_check else "public_examples")
        ),
        "wave_solved": None,
        "siblings_generated": 0,
        "public_pass_count": 0,
        "adversarial_probes": 0,
        "adversarial_rejected": 0,
        "differential_disagreement": False,
        "double_oracle_bf_attempts": 0,
        "double_oracle_valid_bfs": 0,
        "double_oracle_replenished": False,
        "double_oracle_cases": 0,
        "double_oracle_rejected": 0,
        "ttsp_triggered": False,
        "ttsp_trigger_reason": "",
        "ttsp_lanes_run": 0,
        "escalation_used": False,
        "escalation_words": 0,
    }
    if route != "code":
        row["wall_s"] = round(time.monotonic() - t0, 6)
        return row

    examples = v4.extract_he_examples(prompt) if category == "humaneval_plus" else v4.extract_lcb_examples(prompt)
    stdio = category == "livecodebench" and v4._lcb_method(prompt) is None
    kind, method_name = _infer_task_kind(category, prompt, examples)
    row["public_examples"] = len(examples)

    run = _ThreadSafeRun(
        client if client is not None else router.Router(router.RouterConfig(upstream=url)),
        model,
        task.get("max_tokens", cfg.max_tokens),
        cfg,
    )
    base_messages = [{"role": "system", "content": CODE_SYSTEM_PROMPT}, *messages]

    all_candidates: List[Candidate] = []
    probes: Optional[List[Any]] = None
    chosen: Optional[Candidate] = None
    last_disagreement = False
    total_rejected = 0
    oracle_result: Optional[DoubleOracleResult] = None
    solved_via_double_oracle = False
    solved_via_ttsp = False

    try:
        for wave_idx, wave_size in enumerate(cfg.waves, start=1):
            wave_cands = _generate_wave(
                run,
                base_messages,
                wave_idx=wave_idx,
                start_index=len(all_candidates),
                count=wave_size,
                temperatures=cfg.temperatures,
                examples=examples,
                stdio=stdio,
            )
            all_candidates.extend(wave_cands)
            survivors = [c for c in all_candidates if c.public_passed]
            row["siblings_generated"] = len(all_candidates)
            row["public_pass_count"] = len(survivors)

            if not survivors:
                # If safety rejection or missing examples occurred universally, no point escalating waves.
                if all(c.public_reason in {"sandbox_rejected", "no_public_examples"} for c in wave_cands):
                    break
                continue

            if (cfg.enable_adversarial_check or cfg.enable_double_oracle) and probes is None:
                probes = generate_adversarial_probes(
                    run,
                    prompt,
                    kind,
                    method_name=method_name,
                    max_probes=cfg.max_adversarial_probes,
                    probe_max_tokens=cfg.probe_max_tokens,
                )
                row["adversarial_probes"] = len(probes)

            best, disagreed, rejected = evaluate_adversarial_consensus(
                survivors,
                probes or [],
                kind=kind,
                stdio=stdio,
                timeout_s=cfg.probe_wall_timeout_s,
            )
            last_disagreement = disagreed
            total_rejected = rejected
            row["adversarial_rejected"] = total_rejected
            row["differential_disagreement"] = last_disagreement

            is_final_wave = wave_idx == len(cfg.waves)
            if best is not None and (not disagreed or is_final_wave):
                chosen = best
                row["wave_solved"] = wave_idx
                break

        # Stage 2: Candidate-blind split-role double-oracle verification with adaptive replenishment.
        # Grok predicate gate: skip BF generation completely when no candidate passed public examples.
        public_survivors = [c for c in all_candidates if c.public_passed]
        if cfg.enable_double_oracle and public_survivors and examples:
            if probes is None:
                probes = generate_adversarial_probes(
                    run,
                    prompt,
                    kind,
                    method_name=method_name,
                    max_probes=cfg.max_adversarial_probes,
                    probe_max_tokens=cfg.probe_max_tokens,
                )
                row["adversarial_probes"] = len(probes)
            oracle_result = build_double_oracle_cases(
                run,
                prompt,
                examples,
                probes or [],
                kind=kind,
                stdio=stdio,
                timeout_s=cfg.probe_wall_timeout_s,
                replenish_retries=cfg.double_oracle_replenish_retries,
            )
            row["double_oracle_bf_attempts"] = oracle_result.bf_attempts
            row["double_oracle_valid_bfs"] = oracle_result.valid_bfs
            row["double_oracle_replenished"] = oracle_result.replenished
            row["double_oracle_cases"] = len(oracle_result.oracle_cases)

            if oracle_result.oracle_cases:
                oracle_survivors = filter_by_double_oracle(
                    public_survivors,
                    oracle_result,
                    kind=kind,
                    stdio=stdio,
                    timeout_s=cfg.probe_wall_timeout_s,
                )
                row["double_oracle_rejected"] = oracle_result.rejected_count
                if oracle_survivors:
                    best, disagreed, rejected = evaluate_adversarial_consensus(
                        oracle_survivors,
                        probes or [],
                        kind=kind,
                        stdio=stdio,
                        timeout_s=cfg.probe_wall_timeout_s,
                    )
                    if best is not None:
                        chosen = best
                        solved_via_double_oracle = True
                        row["differential_disagreement"] = disagreed
                    else:
                        chosen = None
                else:
                    # All public-passing candidates failed unanimous double-oracle checks.
                    chosen = None

        # Stage 2B: Predicate-gated TTSP self-play revision.
        # Grok predicate gate: fire ONLY when a concrete minimal counterexample exists:
        # (a) all candidates failed public examples, OR
        # (b) valid_bfs >= 2 and unanimous double-oracle rejected all public survivors.
        if cfg.enable_ttsp_revision and chosen is None and examples:
            ce_buggy_code: Optional[str] = None
            ce_desc: Optional[str] = None
            trigger_reason = ""
            if not public_survivors:
                failing = [
                    c for c in all_candidates
                    if c.code and c.public_reason not in {"sandbox_rejected", "no_public_examples"}
                ]
                if failing:
                    failing.sort(key=lambda c: (len(c.public_detail or ""), c.index))
                    seed_cand = failing[0]
                    ce_buggy_code = seed_cand.code
                    ce_desc = f"Public example failure ({seed_cand.public_reason}): {seed_cand.public_detail}"
                    trigger_reason = "public_failure"
            elif oracle_result is not None and oracle_result.valid_bfs >= 2 and oracle_result.counterexample is not None:
                probe, expected, actual, buggy_code = oracle_result.counterexample
                ce_buggy_code = buggy_code
                ce_desc = (
                    f"Input: {_format_probe_for_prompt(kind, probe)}\n"
                    f"Expected (unanimous double oracle): {expected}\n"
                    f"Actual candidate output: {actual}"
                )
                trigger_reason = "double_oracle_counterexample"

            if ce_buggy_code is not None and ce_desc is not None:
                row["ttsp_triggered"] = True
                row["ttsp_trigger_reason"] = trigger_reason
                row["ttsp_lanes_run"] = max(1, cfg.ttsp_revision_lanes)
                ttsp_wave_idx = len(cfg.waves) + 1
                ttsp_cands = _run_ttsp_revisions(
                    run,
                    messages,
                    wave_idx=ttsp_wave_idx,
                    start_index=len(all_candidates),
                    lanes=cfg.ttsp_revision_lanes,
                    buggy_code=ce_buggy_code,
                    counterexample_desc=ce_desc,
                    examples=examples,
                    stdio=stdio,
                )
                all_candidates.extend(ttsp_cands)
                row["siblings_generated"] = len(all_candidates)
                row["public_pass_count"] = sum(1 for c in all_candidates if c.public_passed)
                ttsp_survivors = [c for c in ttsp_cands if c.public_passed]
                if ttsp_survivors and oracle_result is not None and oracle_result.oracle_cases:
                    ttsp_survivors = [
                        c for c in ttsp_survivors
                        if _candidate_passes_oracle_cases(
                            c.code,
                            oracle_result.oracle_cases,
                            kind=kind,
                            stdio=stdio,
                            timeout_s=cfg.probe_wall_timeout_s,
                        )[0]
                    ]
                if ttsp_survivors:
                    if cfg.enable_adversarial_check and probes is None:
                        probes = generate_adversarial_probes(
                            run,
                            prompt,
                            kind,
                            method_name=method_name,
                            max_probes=cfg.max_adversarial_probes,
                            probe_max_tokens=cfg.probe_max_tokens,
                        )
                        row["adversarial_probes"] = len(probes)
                    best, disagreed, rejected = evaluate_adversarial_consensus(
                        ttsp_survivors,
                        probes or [],
                        kind=kind,
                        stdio=stdio,
                        timeout_s=cfg.probe_wall_timeout_s,
                    )
                    row["adversarial_rejected"] = total_rejected + rejected
                    row["differential_disagreement"] = disagreed
                    if best is not None:
                        chosen = best
                        solved_via_ttsp = True
                        row["wave_solved"] = ttsp_wave_idx

        # Stage 3: Residual-only frontier diagnosis escalation when local waves fail.
        if chosen is None and escalate_fn is not None and examples:
            diagnostics = [f"{c.public_reason}: {c.public_detail}" for c in all_candidates if not c.public_passed]
            if oracle_result is not None and oracle_result.counterexample is not None:
                probe, expected, actual, _ = oracle_result.counterexample
                diagnostics.insert(
                    0,
                    f"double_oracle_mismatch on {_format_probe_for_prompt(kind, probe)[:120]}: "
                    f"expected {expected[:80]}, got {actual[:80]}",
                )
            if not diagnostics and total_rejected > 0:
                diagnostics = [f"{total_rejected} public-passing sibling(s) crashed or timed out on adversarial probes"]
            diagnosis = escalate_fn(prompt, examples, diagnostics)
            if diagnosis:
                diagnosis = _truncate_words(diagnosis, cfg.escalation_word_cap)
                row["escalation_used"] = True
                row["escalation_words"] = len(diagnosis.split())
                esc_messages = [
                    {"role": "system", "content": ESCALATE_REGEN_SYSTEM_PROMPT},
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "Algorithmic diagnosis for this task (apply carefully and write the complete Python solution):\n"
                            f"{diagnosis}"
                        ),
                    },
                ]
                esc_wave_idx = len(cfg.waves) + (2 if row["ttsp_triggered"] else 1)
                esc_cands = _generate_wave(
                    run,
                    esc_messages,
                    wave_idx=esc_wave_idx,
                    start_index=len(all_candidates),
                    count=max(1, cfg.escalation_siblings),
                    temperatures=(0.0, 0.4, 0.6, 0.6),
                    examples=examples,
                    stdio=stdio,
                )
                all_candidates.extend(esc_cands)
                row["siblings_generated"] = len(all_candidates)
                esc_survivors = [c for c in esc_cands if c.public_passed]
                row["public_pass_count"] = sum(1 for c in all_candidates if c.public_passed)
                if esc_survivors:
                    if cfg.enable_adversarial_check and probes is None:
                        probes = generate_adversarial_probes(
                            run,
                            prompt,
                            kind,
                            method_name=method_name,
                            max_probes=cfg.max_adversarial_probes,
                            probe_max_tokens=cfg.probe_max_tokens,
                        )
                        row["adversarial_probes"] = len(probes)
                    best, disagreed, rejected = evaluate_adversarial_consensus(
                        esc_survivors,
                        probes or [],
                        kind=kind,
                        stdio=stdio,
                        timeout_s=cfg.probe_wall_timeout_s,
                    )
                    row["adversarial_rejected"] = total_rejected + rejected
                    row["differential_disagreement"] = disagreed
                    if best is not None:
                        chosen = best
                        row["wave_solved"] = esc_wave_idx

        if chosen is not None:
            if row["escalation_used"]:
                pass_reason = "escalated_verified"
            elif solved_via_ttsp:
                pass_reason = (
                    "double_oracle_ttsp_passed"
                    if row["ttsp_trigger_reason"] == "double_oracle_counterexample"
                    else "public_ttsp_passed"
                )
            elif solved_via_double_oracle:
                pass_reason = "double_oracle_verified"
            elif probes:
                pass_reason = "adversarial_consensus_passed"
            else:
                pass_reason = "public_examples_passed"
            row.update(
                {
                    "pass": True,
                    "solution": chosen.code,
                    "finish_reason": chosen.finish_reason,
                    "reason": pass_reason,
                    "detail": "",
                    "consensus_score": chosen.consensus_score,
                }
            )
        elif all_candidates:
            last = all_candidates[-1]
            if oracle_result is not None and oracle_result.counterexample is not None:
                reason = "double_oracle_rejected"
                detail = "All public-passing candidates disagreed with unanimous double-oracle reference solvers."
            elif row["public_pass_count"] > 0:
                reason = "adversarial_probe_failed"
                detail = "All public-passing candidates crashed or timed out on local adversarial probes."
            else:
                reason = last.public_reason
                detail = last.public_detail
            row.update(
                {
                    "pass": False,
                    "solution": last.code,
                    "finish_reason": last.finish_reason,
                    "reason": reason,
                    "detail": detail,
                }
            )
    except router.UpstreamError as exc:
        row.update(reason="upstream_error", detail=str(exc))

    row.update(
        attempts=run.attempts,
        completion_tokens=run.usage.get("completion_tokens"),
        reasoning_tokens=run.usage.get("completion_tokens_details", {}).get("reasoning_tokens"),
        wall_s=round(time.monotonic() - t0, 6),
    )
    return row


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=router.DEFAULT_UPSTREAM)
    parser.add_argument("--suite-file", type=Path, default=Path("evals/dev_hard_200.json"))
    parser.add_argument("--split", choices=["val"], default="val")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-id", default="qwen4-35b-a3b-turbo")
    parser.add_argument("--waves", default="2,2,4", help="Comma-separated concurrent sibling wave sizes (default: 2,2,4 -> B=2->4->8)")
    parser.add_argument("--no-adversarial", action="store_true", help="Disable local adversarial probe & differential consensus check")
    parser.add_argument("--max-probes", type=int, default=4)
    parser.add_argument("--double-oracle", action="store_true", help="Enable candidate-blind split-role double-oracle verification with adaptive replenishment")
    parser.add_argument("--double-oracle-replenish-retries", type=int, default=2, help="Fresh-seed retries when stranded at valid_bfs=1 (default: 2)")
    parser.add_argument("--ttsp-revisions", type=int, default=0, help="Enable predicate-gated TTSP self-play revision lanes (e.g. 4)")
    parser.add_argument("--escalate-cmd", nargs="+", help="Optional CLI command for residual-only ~600-word algorithmic diagnosis")
    parser.add_argument("--only-ids", nargs="+", action="extend")
    args = parser.parse_args(argv)

    try:
        waves = tuple(int(x.strip()) for x in args.waves.split(",") if x.strip())
        if not waves or any(w <= 0 for w in waves):
            raise ValueError("--waves must contain positive integers")
        suite_path, out = v4._dev_path(args.suite_file), v4._dev_path(args.out)
        if out.exists():
            parser.error(f"refusing to overwrite {out}")
        with suite_path.open(encoding="utf-8") as fh:
            suite = json.load(fh)
        keep = {token.strip() for group in args.only_ids or [] for token in group.split(",") if token.strip()}
        tasks = [t for t in suite["tasks"] if t.get("split") == args.split and (not keep or t["id"] in keep)]
        if not tasks:
            parser.error("no matching validation tasks")

        cfg = AdaptiveConfig(
            waves=waves,
            enable_adversarial_check=not args.no_adversarial,
            max_adversarial_probes=args.max_probes,
            enable_double_oracle=args.double_oracle,
            double_oracle_replenish_retries=max(0, args.double_oracle_replenish_retries),
            enable_ttsp_revision=args.ttsp_revisions > 0,
            ttsp_revision_lanes=max(1, args.ttsp_revisions) if args.ttsp_revisions > 0 else 4,
        )
        esc_fn = make_cli_escalation_fn(args.escalate_cmd) if args.escalate_cmd else None
        client = router.Router(router.RouterConfig(upstream=args.url))
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as fh:
            for task in tasks:
                row = solve_task_adaptive(
                    task,
                    model=args.model_id,
                    config=cfg,
                    client=client,
                    escalate_fn=esc_fn,
                )
                fh.write(json.dumps(row) + "\n")
                fh.flush()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
