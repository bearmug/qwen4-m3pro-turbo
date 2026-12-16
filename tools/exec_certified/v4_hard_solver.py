"""Dev-only execution-assisted solver v4.1; never grades against hidden test data.

Code `pass` means public examples passed. Math `pass` means an answer was
selected, not that it matches a reference. Neither is a benchmark score.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import doctest
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time

if __package__:
    from . import router, sandbox
else:
    import router
    import sandbox

CODE = {"humaneval_plus", "livecodebench"}
MATH = {"aime", "math500"}
PY_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.S | re.I)
THINK_BUDGET_RESERVE = 1024
WALL_TIMEOUT = 5.0


@dataclass(frozen=True)
class Example:
    kind: str  # expr, method, or stdin
    given: object
    expected: object


def _tree(text, mode="exec"):
    try:
        return ast.parse(text, mode=mode)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _literal(node, *, json_names=False):
    if json_names:
        class Names(ast.NodeTransformer):
            def visit_Name(self, name):
                values = {"true": True, "false": False, "null": None}
                return ast.Constant(values[name.id]) if name.id in values else name

        node = Names().visit(node)
    return ast.literal_eval(node)


def extract_he_examples(prompt: str) -> list[Example]:
    """Use doctest and literal-return assertions, not arbitrary doctest code."""
    blocks = PY_BLOCK.findall(prompt)
    trees = [tree for block in blocks if (tree := _tree(block)) is not None]
    names = {node.name for tree in trees for node in tree.body if isinstance(node, ast.FunctionDef)}
    out = []

    def add(expr, expected):
        tree = _tree(expr.strip(), "eval")
        if tree is None or not isinstance(tree.body, ast.Call):
            return
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        if names and not any(isinstance(c.func, ast.Name) and c.func.id in names for c in calls):
            return
        if sandbox.check_python_safety(expr.strip()) is not None:
            return
        try:
            value = ast.literal_eval(expected.strip())
        except (ValueError, SyntaxError, RecursionError):
            return
        example = Example("expr", expr.strip(), value)
        if example not in out:
            out.append(example)

    texts = [doc for tree in trees for node in tree.body
             if isinstance(node, ast.FunctionDef) and (doc := ast.get_docstring(node))]
    texts.append(prompt)
    equality = re.compile(r"\s*(?:>>>\s*)?(?:assert\s+)?(.+\))\s*(?:==>|==|=>|=|➞)\s*(.+)")
    for text in texts:
        try:
            for example in doctest.DocTestParser().get_examples(text):
                # A plain assertion directly after the expected value is not
                # part of the output, even though doctest treats it as such.
                want = example.want.splitlines()
                while want and equality.fullmatch(want[-1]):
                    want.pop()
                add(example.source, "\n".join(want))
        except ValueError:
            pass  # unsupported doctest formatting
        for line in text.splitlines():
            match = equality.fullmatch(line)
            if match:
                add(*match.groups())
    return out


_SAMPLE_HEADER = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:\*{1,2})?(?P<label>(?:sample[ \t]+)?(?:input|output))"
    r"(?:[ \t]+(?P<number>\d+))?(?:\*{1,2})?[ \t]*(?::[ \t]*(?:\*{1,2})?(?P<inline>.*))?$",
    re.I,
)
_END_SAMPLE = re.compile(r"^\s*[#* ]*(?:examples?\b|explanation\b|notes?\b|constraints\b|starter code\b)", re.I)


def _sample_value(lines):
    while lines and not lines[0].strip():
        lines = lines[1:]
    if lines and lines[0].lstrip().startswith("```"):
        end = next((i for i, line in enumerate(lines[1:], 1) if line.lstrip().startswith("```")), len(lines))
        return "\n".join(lines[1:end])
    end = next((i for i, line in enumerate(lines) if not line.strip()), len(lines))
    return "\n".join(lines[:end])


def _lcb_method(prompt):
    starter = re.split(r"\bstarter code\s*:", prompt, flags=re.I)
    if len(starter) < 2:
        return None
    match = re.search(r"\bdef\s+([A-Za-z_]\w*)\s*\(\s*self\b", starter[-1])
    return match[1] if match else None


def extract_lcb_examples(prompt: str) -> list[Example]:
    """Parse adjacent sample pairs, including LeetCode named literal inputs."""
    method = _lcb_method(prompt)
    sections = []
    active = None
    fenced = False
    in_example = False
    for line in prompt.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        match = _SAMPLE_HEADER.fullmatch(line) if not fenced else None
        if match:
            label, number, inline = match.group("label", "number", "inline")
            if number or label.lower().startswith("sample") or inline is not None or method or in_example:
                active = [] if inline is None or not inline.strip() else [inline]
                sections.append((label.lower().split()[-1], number, active))
        elif not fenced and _END_SAMPLE.match(line):
            if active is not None:
                sections.append(("boundary", None, []))
            active = None
            in_example = bool(re.match(r"^\s*[#* ]*examples?\b", line, re.I))
        elif active is not None:
            active.append(line)

    out = []
    for (a, n, given), (b, m, expected) in zip(sections, sections[1:]):
        if (a, b) != ("input", "output") or n != m:
            continue
        given, expected = _sample_value(given), _sample_value(expected)
        if method:
            call = _tree(f"f({given})", "eval")
            want = _tree(expected, "eval")
            if call is None or want is None or not isinstance(call.body, ast.Call):
                continue
            try:
                args = [_literal(node, json_names=True) for node in call.body.args]
                if any(kw.arg is None for kw in call.body.keywords):
                    continue
                kwargs = {kw.arg: _literal(kw.value, json_names=True) for kw in call.body.keywords}
                out.append(Example("method", (method, args, kwargs), _literal(want.body, json_names=True)))
            except (ValueError, SyntaxError, RecursionError):
                continue
        elif given or expected:
            out.append(Example("stdin", given + "\n" if given else "", expected))
    return out


def visible_text(text: str) -> str:
    text = router._strip_think(text)
    return re.split(r"<think\b[^>]*>", text, maxsplit=1, flags=re.I)[0].strip()


def extract_python(text: str) -> str:
    visible = visible_text(text)
    blocks = PY_BLOCK.findall(visible)
    return (blocks[-1] if blocks else visible).strip()


def extract_boxed(text: str) -> str | None:
    visible = visible_text(text)
    matches = list(re.finditer(r"\\boxed\s*\{", visible))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    for i in range(start, len(visible)):
        if visible[i] == "{" and visible[i - 1] != "\\":
            depth += 1
        elif visible[i] == "}" and visible[i - 1] != "\\":
            depth -= 1
            if not depth:
                return visible[start:i].strip() or None
    return None


def _answer(text):
    # Both dev math categories ask for an integer. Also preserve other boxed
    # forms for comparison rather than guessing equivalence using floats.
    if not text:
        return None
    cleaned = re.sub(r"\\text\{([^{}]*)\}", r"\1", text).strip().replace("−", "-")
    if re.fullmatch(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)", cleaned):
        try:
            return str(int(cleaned.replace(",", "")))
        except ValueError:
            return None
    return re.sub(r"\s+", "", cleaned) or None


# Same AST policy, isolated interpreter, process-group cleanup, rlimits and
# bounded capture as sandbox.execute, with a five-second public-check budget
# and explicit stdin. Like that runner, this is not a hardened OS sandbox.
_BOOTSTRAP = r'''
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
try:
    program = compile(source, '<snippet>', 'exec')
except SyntaxError:
    traceback.print_exc()
    sys.exit(65)
if action == 'syntax':
    sys.exit(0)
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
if action in ('expr', 'method'):
    # The fixture repr is created from literal values and validated public expressions.
    given, expected = ast.literal_eval(fixture)
    if action == 'expr':
        actual = eval(compile(given, '<public example>', 'eval'), ns)
    else:
        method, args, kwargs = given
        actual = getattr(ns['Solution'](), method)(*args, **kwargs)
    if actual != expected:
        raise AssertionError(f'public example {given!r}: actual={actual!r}, expected={expected!r}')
'''


def _safety_check(code, *, stdio=False):
    if not stdio:
        return sandbox.check_python_safety(code)
    if len(code.encode("utf-8", "replace")) > sandbox.MAX_SOURCE_BYTES:
        return f"source exceeds {sandbox.MAX_SOURCE_BYTES} bytes"
    tree = _tree(code)
    if tree is None:
        return sandbox.check_python_safety(code)

    class PermitStdio(ast.NodeTransformer):
        def visit_Import(self, node):
            aliases = [alias for alias in node.names if alias.name != "sys"]
            return ast.Import(names=aliases) if aliases else ast.Pass()

        def visit_ImportFrom(self, node):
            if not node.level and node.module == "sys" and all(
                alias.name in {"stdin", "stdout", "setrecursionlimit"} for alias in node.names
            ):
                return ast.Pass()
            return node

        def visit_Name(self, node):
            return ast.Name(id="_v4_input", ctx=node.ctx) if node.id == "input" else node

    try:
        return sandbox.check_python_safety(ast.unparse(PermitStdio().visit(tree)))
    except RecursionError:
        return "unparseable source: RecursionError"


def _run_python(code, action, timeout, example=None):
    fixture = repr((example.given, example.expected)) if action in {"expr", "method"} else ""
    cmd = [sys.executable, "-I", "-S", "-B", "-c", _BOOTSTRAP, code, action, fixture,
           json.dumps(sorted(sandbox.ALLOWED_MODULES)), json.dumps(sorted(sandbox.BLOCKED_BUILTINS))]
    if timeout <= 0:
        return "sandbox_timeout", "public checks exceeded the wall budget", ""
    try:
        with tempfile.TemporaryDirectory(prefix="exc_cert_v4_") as workdir, tempfile.TemporaryFile() as inp:
            if action == "stdin":
                inp.write(example.given.encode("utf-8"))
                inp.seek(0)
            with subprocess.Popen(cmd, cwd=workdir, env={"PYTHONHASHSEED": "0"}, stdin=inp,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  start_new_session=True) as proc:
                boxes = ([], [])
                threads = [threading.Thread(target=sandbox._pump, args=(pipe.fileno(), box), daemon=True)
                           for pipe, box in zip((proc.stdout, proc.stderr), boxes)]
                for thread in threads:
                    thread.start()
                timed_out = False
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                finally:
                    sandbox._kill_group(proc)
                    proc.wait()
                    for thread in threads:
                        thread.join(timeout=1)
                (out, cut), (err, err_cut) = [box[0] if box else (b"", True) for box in boxes]
    except (OSError, ValueError) as exc:
        return "sandbox_error", str(exc), ""
    stdout, stderr = (data.decode("utf-8", "replace") for data in (out, err))
    if err_cut:
        stderr += "\n[stderr truncated]"
    if timed_out:
        return "sandbox_timeout", stderr or "execution timed out", stdout
    if proc.returncode == 65:
        return "syntax_error", stderr, stdout
    if cut or proc.returncode:
        return "execution_error", stderr or ("stdout exceeded cap" if cut else f"exit {proc.returncode}"), stdout
    return "ok", "", stdout


def _norm_stdout(text):
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").strip().splitlines())


def verify_code(code: str, examples: list[Example], *, stdio=False):
    """Return a reason and diagnostic, with a single deadline across cases."""
    if not code:
        return "empty_code", "no Python solution extracted"
    deadline = time.monotonic() + WALL_TIMEOUT
    reason = _safety_check(code, stdio=stdio)
    if reason:
        if reason.startswith("SyntaxError:"):
            # Compile only; never execute source that failed the AST policy.
            _, traceback, _ = _run_python(code, "syntax", deadline - time.monotonic())
            return "syntax_error", traceback or reason
        return "sandbox_rejected", reason
    for example in examples or [None]:
        kind = example.kind if example else "syntax"
        status, detail, stdout = _run_python(code, kind, deadline - time.monotonic(), example)
        if status != "ok":
            if example and status in {"execution_error", "sandbox_timeout"}:
                return "public_example_failed", f"Public example {example.given!r}\n{detail}"
            return status, detail
        if kind == "stdin" and _norm_stdout(stdout) != _norm_stdout(example.expected):
            return "public_example_failed", (
                f"stdin={example.given!r}\nactual={stdout!r}\nexpected={example.expected!r}"
            )
    return ("public_examples_passed", "") if examples else ("no_public_examples", "syntax checked only")


class _Run:
    def __init__(self, client, model, messages, max_tokens):
        self.client, self.model, self.messages = client, model, messages
        self.max_tokens = max_tokens
        self.attempts = 0
        self.usage = {}

    def chat(self, system, *, reasoning_effort, temperature=0.0, extra=()):
        self.attempts += 1
        payload = {
            "model": self.model, "max_tokens": self.max_tokens, "temperature": temperature, "stream": False,
            "think_budget_reserve": THINK_BUDGET_RESERVE, "reasoning_effort": reasoning_effort,
            "messages": [{"role": "system", "content": system}, *self.messages, *extra],
        }
        response = self.client.upstream_post("/v1/chat/completions", payload,
                                             headers={"X-oMLX-Cache-Store": "off"})
        try:
            router._add_usage(self.usage, response)
            choice = response["choices"][0]
            return choice["finish_reason"], router._choice_text(response)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            raise router.UpstreamError("invalid chat completion response") from exc


def _solve_code(run, category, prompt, row):
    examples = extract_he_examples(prompt) if category == "humaneval_plus" else extract_lcb_examples(prompt)
    stdio = category == "livecodebench" and _lcb_method(prompt) is None
    system = "Return the complete solution in one Python code block."
    row.update(public_examples=len(examples), pass_basis="public_examples")
    messages = []
    for turn, effort in enumerate(("medium", "high")):
        finish, text = run.chat(system, reasoning_effort=effort, extra=messages)
        code = extract_python(text)
        row.update(solution=code, finish_reason=finish)
        reason, detail = verify_code(code, examples, stdio=stdio)
        if finish != "stop":
            reason = "length" if finish == "length" else "non_stop_finish"
            detail = f"Completion did not stop normally (finish_reason={finish!r})." + (f"\n{detail}" if detail else "")
        row.update({"pass": reason == "public_examples_passed", "reason": reason, "detail": detail})
        if turn or (finish == "stop" and reason not in {"syntax_error", "public_example_failed"}):
            return
        row["repair_used"] = True
        visible = visible_text(text)
        messages = [{"role": "assistant", "content": visible}] if visible else []
        messages.append({"role": "user", "content": f"Address this failure and return the complete code: {reason}\n{detail}"})


def _solve_math(run, k, row):
    system = r"Put the final answer in \boxed{...}."
    row["pass_basis"] = "math_answer_selected"
    votes = []
    for i in range(3):
        finish, text = run.chat(system if not i else system + " Solve independently.",
                                reasoning_effort="high" if not i else "medium",
                                temperature=0.0 if not i else 0.6)
        answer = _answer(extract_boxed(text)) if finish == "stop" else None
        if answer is not None:
            votes.append(answer)
        row["votes"] = list(votes)
        if i == 0 and k == 1 and answer is not None:
            row.update({"pass": True, "reason": "boxed_answer", "answer": answer})
            return
    counts = Counter(votes)
    if counts and (majority := counts.most_common(1)[0])[1] >= 2:
        row.update({"pass": True, "reason": "majority_vote", "answer": majority[0]})
    elif not votes:
        row["reason"] = "no_valid_boxed_answer"
    elif len(votes) == 1:
        row.update({"pass": True, "reason": "single_valid_vote", "answer": votes[0]})
    else:
        candidates = sorted(counts)
        instruction = (
            f"Independently compute the answer to the original problem using Python to resolve a tie: "
            f"{json.dumps(candidates)}. Return one fenced Python script, using only pure computation. "
            "Do not hard-code a candidate answer. Print only the computed answer."
        )
        finish, text = run.chat("Return the requested Python script.", reasoning_effort="medium",
                                extra=[{"role": "user", "content": instruction}])
        script = extract_python(text)
        row["reason"] = "math_tie_unresolved"
        if finish == "stop" and script and _safety_check(script) is None:
            status, _, stdout = _run_python(script, "math", WALL_TIMEOUT)
            selected = _answer(stdout.strip()) if status == "ok" and len(stdout.splitlines()) == 1 else None
            if selected in candidates:
                row.update({"pass": True, "reason": "numeric_tiebreak", "answer": selected})


def solve_task(task, *, url=router.DEFAULT_UPSTREAM, model="qwen4-35b-a3b-turbo", math_verify_k=1,
               client=None):
    """Solve using only task ID, category, token limit and public chat messages."""
    if math_verify_k not in {1, 3}:
        raise ValueError("math_verify_k must be 1 or 3")
    t0 = time.monotonic()
    category = task["category"]
    messages = [{"role": m["role"], "content": m["content"]} for m in task["messages"]]
    prompt = "\n".join(m["content"] for m in messages if m["role"] == "user")
    route = "code" if category in CODE else "math" if category in MATH else "unsupported"
    row = {"event": "case", "exec_certified": True, "id": task["id"], "category": category,
           "route": route, "pass": False, "reason": "unsupported_category", "repair_used": False}
    run = _Run(client if client is not None else router.Router(router.RouterConfig(upstream=url)),
               model, messages, task.get("max_tokens", 4096))
    try:
        if route == "code":
            _solve_code(run, category, prompt, row)
        elif route == "math":
            _solve_math(run, math_verify_k, row)
    except router.UpstreamError as exc:
        row.update(reason="upstream_error", detail=str(exc))
    row.update(attempts=run.attempts, completion_tokens=run.usage.get("completion_tokens"),
               reasoning_tokens=run.usage.get("completion_tokens_details", {}).get("reasoning_tokens"),
               wall_s=round(time.monotonic() - t0, 6))
    return row


def _dev_path(path):
    if path.name == "public_unseen_v3.json":
        raise ValueError("reserved holdout path: use the dev suite only")
    resolved = path.resolve()
    if resolved.name == "public_unseen_v3.json":
        raise ValueError("reserved holdout path: use the dev suite only")
    return resolved


def _load_cases(path):
    with _dev_path(path).open(encoding="utf-8") as fh:
        return {row["id"]: row for line in fh if line.strip() if (row := json.loads(line)).get("event", "case") == "case"}


def compare(base, candidate):
    left, right = _load_cases(base), _load_cases(candidate)
    ids = left.keys() & right.keys()
    print(f"Matched tasks: {len(ids)}. Pass counts with different bases are not comparable.")
    for name, rows in (("BASE", left), ("CAND", right)):
        groups = {}
        for task_id in sorted(ids):
            row = rows[task_id]
            key = (row.get("category"), row.get("pass_basis") or "unspecified",
                   "exec_certified" if row.get("exec_certified") is True else "untagged")
            stats = groups.setdefault(key, Counter())
            stats.update(n=1, passed=int(row.get("pass") is True),
                         completion_tokens=row.get("completion_tokens") or 0,
                         reasoning_tokens=row.get("reasoning_tokens") or 0, wall_s=row.get("wall_s") or 0)
        print(json.dumps({"run": name, "groups": [dict(category=k[0], pass_basis=k[1], provenance=k[2],
                                                        **stats) for k, stats in groups.items()]}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=router.DEFAULT_UPSTREAM)
    parser.add_argument("--suite-file", type=Path, default=Path("evals/dev_hard_200.json"))
    parser.add_argument("--split", choices=["val"], default="val")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model-id", default="qwen4-35b-a3b-turbo")
    parser.add_argument("--math-verify-k", type=int, choices=[1, 3], default=1)
    parser.add_argument("--only-ids", nargs="+", action="extend")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "CAND"))
    args = parser.parse_args(argv)
    try:
        if args.compare:
            compare(*args.compare)
            return 0
        if args.out is None:
            parser.error("--out is required unless using --compare")
        suite_path, out = _dev_path(args.suite_file), _dev_path(args.out)
        if out.exists():
            parser.error(f"refusing to overwrite {out}")
        with suite_path.open(encoding="utf-8") as fh:
            suite = json.load(fh)
        keep = {token.strip() for group in args.only_ids or [] for token in group.split(",") if token.strip()}
        tasks = [t for t in suite["tasks"] if t.get("split") == args.split and (not keep or t["id"] in keep)]
        if not tasks:
            parser.error("no matching validation tasks")
        out.parent.mkdir(parents=True, exist_ok=True)
        client = router.Router(router.RouterConfig(upstream=args.url))
        with out.open("x", encoding="utf-8") as fh:
            for task in tasks:
                row = solve_task(task, model=args.model_id, math_verify_k=args.math_verify_k, client=client)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
