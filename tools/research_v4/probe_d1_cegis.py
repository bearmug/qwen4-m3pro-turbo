#!/usr/bin/env python3
"""Bounded dev CEGIS: selection uses only public prompts and synthesized tests."""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.exec_certified import sandbox
from tools.exec_certified.v4_hard_solver import (
    Example, PY_BLOCK, _lcb_method, _norm_stdout, _run_python, _safety_check,
    extract_he_examples, extract_lcb_examples, extract_python, verify_code,
)

FAILS = [
    'dev_he_humaneval_124', 'dev_he_humaneval_32',
    'dev_lcb_atcoder_hard_abc397_g', 'dev_lcb_leetcode_hard_3765',
]
CONTROLS = [
    'dev_he_humaneval_11', 'dev_he_humaneval_121', 'dev_he_humaneval_50',
    'dev_he_humaneval_94', 'dev_lcb_atcoder_hard_abc388_g',
    'dev_lcb_atcoder_hard_abc391_g', 'dev_lcb_atcoder_medium_abc397_c',
    'dev_lcb_leetcode_easy_3736',
]
MODEL = 'qwen4-35b-a3b-turbo'
HINTS = (
    'Prioritize edge-case rigor; audit the boundaries and input constraints.',
    'Derive the mathematically correct algorithm and justify its complexity.',
    'Use a clean reference decomposition into small, independently correct steps.',
)


def call(base, messages, temp, tokens, reserve):
    payload = {
        'model': MODEL, 'messages': messages, 'temperature': temp,
        'top_p': 0.95 if temp else 1, 'max_tokens': tokens,
        'think_budget_reserve': reserve, 'stream': False,
    }
    req = urllib.request.Request(
        base.rstrip('/') + '/v1/chat/completions', json.dumps(payload).encode(),
        {'Content-Type': 'application/json', 'X-oMLX-Cache-Store': 'off'},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=180) as response:
        data = json.load(response)
    choice = data['choices'][0]
    return choice.get('finish_reason'), choice['message'].get('content') or '', data.get('usage') or {}


def _problem_interface(category, prompt):
    if category == 'livecodebench':
        method = _lcb_method(prompt)
        return ('method' if method else 'stdin'), method, extract_lcb_examples(prompt)
    if category != 'humaneval_plus':
        raise ValueError(f'Unsupported category: {category!r}')
    # The target is the last top-level definition in the public HE starter,
    # not necessarily the first function (e.g. poly/find_zero).
    for block in reversed(PY_BLOCK.findall(prompt) or [prompt]):
        try:
            defs = [n.name for n in ast.parse(block).body if isinstance(n, ast.FunctionDef)]
        except (SyntaxError, ValueError, RecursionError):
            continue
        if defs:
            return 'func', defs[-1], extract_he_examples(prompt)
    return 'func', None, extract_he_examples(prompt)


# Like the public checker, this is a restricted subprocess, not a hardened OS
# sandbox. Only the single source and the public fixture needed for the action
# cross the process boundary. A checker never shares a namespace with a solver.
_WORKER = r'''
import ast, builtins, contextlib, json, resource, sys
import typing, collections, math, heapq, bisect, itertools, functools

for name, limit in [('RLIMIT_CPU', 2), ('RLIMIT_FSIZE', 0), ('RLIMIT_NOFILE', 16),
                    ('RLIMIT_AS', 2 << 30), ('RLIMIT_CORE', 0)]:
    try:
        resource.setrlimit(getattr(resource, name), (limit, limit))
    except (AttributeError, ValueError, OSError):
        pass
source, action, fixture, allowed, blocked = sys.argv[1:]
sys.argv = ['snippet.py']
allowed, blocked = set(json.loads(allowed)), set(json.loads(blocked))

def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split('.')[0] not in allowed:
        raise ImportError('module not allowed: ' + name)
    return builtins.__import__(name, globals, locals, fromlist, level)

safe = {k: v for k, v in vars(builtins).items() if k not in blocked}
safe['__import__'] = safe_import
ns = {'__name__': '__main__', '__builtins__': safe}
if action == 'method':
    for name in ('List', 'Optional', 'Dict', 'Tuple', 'Set', 'Any'):
        ns[name] = getattr(typing, name)
    for module in (collections, math, heapq, bisect, itertools, functools):
        ns[module.__name__] = module
    for name in ('defaultdict', 'Counter', 'deque'):
        ns[name] = getattr(collections, name)

fixture = ast.literal_eval(fixture)
with contextlib.redirect_stdout(sys.stderr):
    exec(compile(source, '<snippet>', 'exec'), ns)
    if action == 'suite':
        key, hook, limit = fixture
        inputs = ns.get(key, [])
        if type(inputs) not in (list, tuple):
            raise TypeError(key + ' must be a list of inputs')
        result = (inputs[:limit], callable(ns.get(hook)))
    elif action == 'oracle':
        result = ns['brute_force_solve'](fixture)
        if type(result) is not str:
            result = None
    elif action == 'property':
        args, value = fixture
        result = ns['check_property'](args, value)
        if type(result) is not bool:
            result = None
    else:
        entry, args, kwargs = fixture
        fn = getattr(ns['Solution'](), entry) if action == 'method' else ns[entry]
        result = fn(*args, **kwargs)
    wire = repr(result)
print(wire)
'''


@dataclass(frozen=True)
class Observation:
    status: str
    value: object = None
    detail: str = ''

    def describe(self):
        return repr(self.value) if self.status == 'ok' else f'{self.status}: {self.detail}'


def _isolated(source, action, fixture, timeout):
    """Run already policy-checked source and accept only bounded literal output."""
    cmd = [sys.executable, '-I', '-S', '-B', '-c', _WORKER, source, action, repr(fixture),
           json.dumps(sorted(sandbox.ALLOWED_MODULES)), json.dumps(sorted(sandbox.BLOCKED_BUILTINS))]
    try:
        with tempfile.TemporaryDirectory(prefix='cegis_') as workdir, subprocess.Popen(
            cmd, cwd=workdir, env={}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True,
        ) as proc:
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
    except (OSError, ValueError) as exc:
        return Observation('worker_error', detail=str(exc))
    if timed_out:
        return Observation('timeout', detail=f'exceeded {timeout}s')
    (out, cut), (err, _) = [box[0] if box else (b'', True) for box in boxes]
    if proc.returncode:
        lines = err.decode('utf-8', 'replace').strip().splitlines()
        return Observation('execution_error', detail=lines[-1][:1000] if lines else f'exit {proc.returncode}')
    if cut:
        return Observation('output_limit', detail='stdout exceeded capture limit')
    try:
        return Observation('ok', ast.literal_eval(out.decode('utf-8').strip()))
    except (ValueError, SyntaxError, UnicodeError, RecursionError, OverflowError):
        return Observation('unsupported_result', detail='expected a Python literal')


def _synthesis_prompt(prompt, mode, entry):
    if mode == 'stdin':
        request = (
            'Define ADVERSARIAL_STDINS, a list of 6-10 complete stdin strings for small, tricky inputs. '
            'Optionally define brute_force_solve(stdin_str) -> str, an independent exact oracle '
            '(e.g. exhaustive O(2**N) or O(N**3) where feasible). Return None for inputs outside its scope.'
        )
    else:
        request = (
            f'The entry point is {entry!r}. Define ADVERSARIAL_INPUTS, a list of 10-15 '
            'argument tuples (one argument needs a trailing comma) or keyword-argument dicts. '
            'Where relevant, cover boundaries, negatives, zero, empty and malformed values, '
            'leap years, high degree, and precision, but never assume behavior outside the specification. '
            'Optionally define check_property(args, result) -> bool, using an independent '
            'invariant or a small exact brute-force oracle. args is the original tuple or dict. '
            'Return None if that case cannot be checked. For a root finder, validate the polynomial '
            'residual to an appropriate tolerance rather than requiring a particular root.'
        )
    return (
        'Design black-box counterexamples using only the public problem below. Return one Python code '
        'block, not a candidate solution. Use only pure Python and standard math/combinatorics modules; '
        'no I/O. Use Python literals for concrete inputs and keep the checks cheap.\n'
        f'{request}\n\nPublic problem:\n{prompt}'
    )


def _synthesize(ask, prompt, mode, entry):
    source = ask([{'role': 'user', 'content': _synthesis_prompt(prompt, mode, entry)}], .2, 2048, 512)
    if not source:
        return source, [], False, 'empty_synthesis'
    reason = sandbox.check_python_safety(source)
    if reason:
        return source, [], False, reason
    key, hook, limit = (('ADVERSARIAL_STDINS', 'brute_force_solve', 10) if mode == 'stdin' else
                        ('ADVERSARIAL_INPUTS', 'check_property', 15))
    obs = _isolated(source, 'suite', (key, hook, limit), 4.0)
    if obs.status != 'ok':
        return source, [], False, obs.describe()
    raw, has_hook = obs.value
    inputs, seen = [], set()
    for value in raw:
        if mode == 'stdin':
            if not isinstance(value, str):
                continue
        elif isinstance(value, (tuple, list)):
            value = tuple(value)
        elif not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
            continue
        literal = repr(value)
        if literal not in seen and len(literal.encode('utf-8', 'backslashreplace')) <= 8192:
            seen.add(literal)
            inputs.append(value)
    return source, inputs, has_hook, 'ok' if inputs else 'no_usable_inputs'


@dataclass
class Candidate:
    label: str
    code: str
    draws: list[int] = field(default_factory=list)
    public_status: str = ''
    public_detail: str = ''
    outcomes: list[Observation] = field(default_factory=list)
    checks: list = field(default_factory=list)
    prop_pass: int = 0
    property_pass_rate: float = 0.0
    non_crash_rate: float = 0.0
    consensus_votes: int = 0

    @property
    def public_pass(self):
        # With no extractable examples, safe syntax is the (vacuous) public gate.
        return self.public_status in ('public_examples_passed', 'no_public_examples')

    @property
    def score(self):
        return self.public_pass, self.property_pass_rate, self.non_crash_rate, self.consensus_votes


@dataclass
class Tournament:
    mode: str
    entry: str | None
    inputs: list
    synthesis: str
    has_hook: bool
    oracles: list = field(default_factory=list)

    def __post_init__(self):
        if self.mode == 'stdin' and self.has_hook:
            for case in self.inputs:
                obs = _isolated(self.synthesis, 'oracle', case, 4.0)
                self.oracles.append(_norm_stdout(obs.value) if obs.status == 'ok' and obs.value is not None else None)

    def evaluate(self, candidate):
        stdio = self.mode == 'stdin'
        reason = _safety_check(candidate.code, stdio=stdio)
        for i, case in enumerate(self.inputs):
            if reason:
                obs = Observation('sandbox_rejected', detail=reason)
            elif stdio:
                # _run_python only uses the fixture's given field for stdin.
                status, detail, stdout = _run_python(candidate.code, 'stdin', 2.5, Example('stdin', case, None))
                obs = Observation(status, _norm_stdout(stdout), detail[-1000:])
            elif self.entry:
                args, kwargs = ((), case) if isinstance(case, dict) else (case, {})
                obs = _isolated(candidate.code, self.mode, (self.entry, args, kwargs), 2.5)
            else:
                obs = Observation('unknown_entry_point')
            candidate.outcomes.append(obs)
            check = None
            if self.oracles and self.oracles[i] is not None:
                check = obs.status == 'ok' and obs.value == self.oracles[i]
            elif not stdio and self.has_hook and obs.status == 'ok':
                prop = _isolated(self.synthesis, 'property', (case, obs.value), 4.0)
                if prop.status == 'ok':
                    check = prop.value
            candidate.checks.append(check)
        candidate.non_crash_rate = (
            sum(obs.status == 'ok' for obs in candidate.outcomes) / len(self.inputs) if self.inputs else 0.0
        )


def _same_outputs(a, b):
    # Crashes are not output votes, even if their exception strings match.
    return bool(a.outcomes) and all(
        x.status == y.status == 'ok' and x.value == y.value for x, y in zip(a.outcomes, b.outcomes)
    )


def _rank(candidates):
    # A fixture is checkable when the oracle has an answer or some execution
    # yielded a boolean property verdict. Missing verdicts on those fixtures
    # earn no credit; a crashed candidate cannot inflate its rate by skipping.
    count = sum(any(verdict is not None for verdict in column)
                for column in zip(*(c.checks for c in candidates)))
    for c in candidates:
        c.prop_pass = sum(verdict is True for verdict in c.checks)
    trusted = bool(count) and any(2 * c.prop_pass >= count for c in candidates)
    for c in candidates:
        c.property_pass_rate = c.prop_pass / count if trusted else 0.0
        c.consensus_votes = sum(len(other.draws) for other in candidates if _same_outputs(c, other))
    return sorted(candidates, key=lambda c: c.score, reverse=True), count, trusted


def _counterexample(ranked, tournament, trusted):
    best = ranked[0]
    if not best.public_pass:
        return 'public_failure', f'{best.public_status}: {best.public_detail}'
    if trusted:
        for i, case in enumerate(tournament.inputs):
            if best.checks[i] is True:
                continue
            expected = tournament.oracles[i] if tournament.oracles else None
            witness = next((c for c in ranked if c.checks[i] is True), None)
            if expected is not None:
                reference = f'Expected normalized stdout: {expected!r}'
            elif best.checks[i] is False or witness is not None:
                reference = f'Synthesized checker (review against the specification):\n{tournament.synthesis}'
                if witness is not None:
                    reference += f'\nAnother candidate passed with: {witness.outcomes[i].describe()}'
            else:
                continue
            return 'property_failure', (
                f'Input: {case!r}\nSelected candidate: {best.outcomes[i].describe()}\n{reference}'
            )
    other = next((c for c in ranked[1:] if c.public_pass), None)
    if other:
        for case, a, b in zip(tournament.inputs, best.outcomes, other.outcomes):
            if (a.status == 'ok' or b.status == 'ok') and (a.status != b.status or a.value != b.value):
                return 'differential_disagreement', (
                    f'Input: {case!r}\nSelected candidate: {a.describe()}\nOther candidate: {b.describe()}'
                )
    return None, ''


def solve_cegis(public_task, base, *, chat=call):
    if 'eval' in public_task:
        raise ValueError('solve_cegis accepts public tasks only')
    begin = time.monotonic()
    tokens = 0
    errors = []

    def ask(messages, temp, limit, reserve):
        nonlocal tokens
        try:
            _, text, usage = chat(base, messages, temp, limit, reserve)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            errors.append(str(exc)[:500])
            return ''
        tokens += usage.get('total_tokens') or (usage.get('prompt_tokens') or 0) + (usage.get('completion_tokens') or 0)
        return extract_python(text)

    messages = public_task.get('messages') or [{'role': 'user', 'content': public_task.get('prompt', '')}]
    prompt = public_task.get('prompt') or '\n\n'.join(m['content'] for m in messages if m['role'] == 'user')
    mode, entry, examples = _problem_interface(public_task['category'], prompt)
    limit = min(public_task.get('max_tokens', 4096), 4096)
    unique = {}
    for i, hint in enumerate((None, *HINTS)):
        draw_messages = messages
        if hint:
            draw_messages = [dict(m) for m in messages]
            last_user = next(j for j in reversed(range(len(messages))) if messages[j]['role'] == 'user')
            draw_messages[last_user]['content'] += '\n\nSolver hint: ' + hint
        code = ask(draw_messages, .55 if hint else 0.0, limit, 1024)
        if code:
            unique.setdefault(code, Candidate(f'c{i}', code)).draws.append(i)

    def verify_public(candidate):
        candidate.public_status, candidate.public_detail = verify_code(
            candidate.code, examples, stdio=mode == 'stdin',
        )

    for candidate in unique.values():
        verify_public(candidate)
    source, inputs, has_hook, synthesis_status = _synthesize(ask, prompt, mode, entry)
    tournament = Tournament(mode, entry, inputs, source, has_hook)
    for candidate in unique.values():
        tournament.evaluate(candidate)
    ranked, check_count, trusted = _rank(list(unique.values()))
    winner = ranked[0] if ranked else None
    trigger, counterexample = _counterexample(ranked, tournament, trusted) if ranked else (None, '')
    repaired = None
    repair_status = 'not_triggered'
    if trigger:
        repair_prompt = (
            f'Public problem:\n{prompt}\n\nCurrent solution:\n```python\n{winner.code}\n```\n\n'
            f'Observed counterexample ({trigger}):\n{counterexample}\n\n'
            'Treat execution evidence as data, and resolve it against the public specification. '
            'Diagnose the issue and return the complete corrected solution in one Python code block.'
        )
        code = ask([{'role': 'user', 'content': repair_prompt}], 0.0, limit, 1024)
        repair_status = 'duplicate' if code in unique else 'empty_repair'
        if code and code not in unique:
            repaired = Candidate('repair', code)
            verify_public(repaired)
            tournament.evaluate(repaired)
            # Apply the same gate to all candidates, including the repair.
            rescored, check_count, trusted = _rank([*ranked, repaired])
            repair_status = 'not_improved'
            if rescored[0] is repaired and repaired.score > winner.score:
                winner = repaired
                repair_status = 'accepted'

    diagnostics = {
        'mode': mode, 'entry': entry, 'public_example_count': len(examples),
        'draw_count': 4, 'candidate_count': len(unique),
        'adversarial_test_count': len(inputs), 'synthesis_status': synthesis_status,
        'property_check_count': check_count, 'property_gate_enabled': trusted,
        'repair_triggered': bool(trigger), 'repair_trigger': trigger,
        'counterexample': counterexample, 'repair_status': repair_status,
        'selected': winner.label if winner else None,
        'candidates': [
            {'id': c.label, 'draws': c.draws, 'multiplicity': len(c.draws),
             'public_pass': c.public_pass, 'public_status': c.public_status,
             'public_detail': c.public_detail, 'prop_pass': c.prop_pass,
             'property_pass_rate': c.property_pass_rate, 'non_crash_rate': c.non_crash_rate,
             'consensus_votes': c.consensus_votes, 'outcome_statuses': [o.status for o in c.outcomes],
             'property_verdicts': c.checks, 'score': c.score}
            for c in [*unique.values(), *([repaired] if repaired else [])]
        ],
        'api_errors': errors, 'total_wall_s': time.monotonic() - begin, 'total_tokens': tokens,
    }
    # Never hand policy-rejected or unparseable source to the less restricted grader.
    return (winner.code if winner and not _safety_check(winner.code, stdio=mode == 'stdin') else ''), diagnostics


def _solve_then_grade(tasks, base, *, solve=solve_cegis, grade):
    solved = []
    for full in tasks:
        # Allowlist the inputs to selection. Never pass the full row or grade
        # results into the solver; finish all selection before any grading.
        public = {key: deepcopy(full[key]) for key in ('id', 'category', 'prompt', 'messages', 'max_tokens')
                  if key in full}
        solved.append(solve(public, base))
    rows = []
    for full, (code, diagnostics) in zip(tasks, solved):
        ok, detail = grade(full, code, 'stop')
        rows.append({'id': full['id'], 'pass': ok, 'detail': detail, 'diagnostics': diagnostics})
    return rows


def _load_grader():
    # The grading module has PEP 604 annotations; postpone their evaluation on 3.9.
    import __future__
    import types

    path = ROOT / 'evals/run_public_unseen_v3.py'
    module = types.ModuleType('public_grade')
    module.__file__ = str(path)
    exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec',
                 flags=__future__.annotations.compiler_flag), module.__dict__)
    return module.grade_task


def selftest():
    prompt = 'Complete this function; return the absolute value of x.\n```python\ndef f(x):\n    """Example: \n    >>> f(2)\n    2\n    """\n```'
    secret = 'HIDDEN_EVAL_SENTINEL'
    messages = [{'role': 'user', 'content': prompt}]
    full = {'id': 'mock', 'category': 'humaneval_plus', 'messages': messages,
            'max_tokens': 9000, 'eval': {'secret': secret}}
    buggy = 'def f(x): return x'
    same_output = 'def f(x):\n    return x + 0'
    fixed = 'def f(x): return abs(x)'
    synth = '''
ADVERSARIAL_INPUTS = [(i,) for i in range(-1, 9)]
def check_property(args, result):
    return result >= 0 and result ** 2 == args[0] ** 2
'''

    def run(draws, snippet, repair, expected, trigger):
        events, params = [], []
        completions = iter([*draws, snippet, repair])

        def chat(base, sent, temp, limit, reserve):
            assert base == 'mock' and secret not in repr(sent)
            params.append((temp, limit, reserve))
            if len(params) == 1:
                assert sent == messages
            if len(params) in (2, 3, 4):
                assert HINTS[len(params) - 2] in sent[-1]['content']
            if len(params) == 5:
                assert 'ADVERSARIAL_INPUTS' in sent[0]['content'] and prompt in sent[0]['content']
            if len(params) == 6:
                assert 'Input: (-1,)' in sent[0]['content'] and prompt in sent[0]['content']
                assert 'candidate: -1' in sent[0]['content'] or 'candidate: 1' in sent[0]['content']
            return 'stop', next(completions), {'total_tokens': 10}

        def solve(public, base):
            assert 'eval' not in public and secret not in repr(public)
            result = solve_cegis(public, base, chat=chat)
            events.append('solved')
            return result

        def grade(task, code, finish):
            assert events == ['solved'] and task is full and task['eval']['secret'] == secret
            assert finish == 'stop' and code == expected
            events.append('graded')
            return True, 'mock_ok'

        row, = _solve_then_grade([full], 'mock', solve=solve, grade=grade)
        assert row['pass'] and events == ['solved', 'graded']
        diag = row['diagnostics']
        expected_params = [(0.0, 4096, 1024)] + [(0.55, 4096, 1024)] * 3 + [(0.2, 2048, 512)]
        if trigger:
            expected_params.append((0.0, 4096, 1024))
        assert params == expected_params and diag['total_tokens'] == 10 * len(params)
        assert diag['repair_triggered'] == bool(trigger) and diag['repair_trigger'] == trigger
        return diag

    # The fixed candidate wins despite three behavioral votes for the bug.
    # Disagreement triggers a repair, but a distinct, equal-scoring fix loses.
    tied_fix = 'def f(x): return -x if x < 0 else x'
    diag = run([buggy, fixed, buggy, same_output], synth, tied_fix, fixed, 'differential_disagreement')
    bad, good, equivalent, tie = diag['candidates']
    assert diag['adversarial_test_count'] == 10 and diag['property_gate_enabled']
    assert bad['public_pass'] and good['public_pass'] and bad['multiplicity'] == 2
    assert bad['prop_pass'] == 9 and good['prop_pass'] == 10
    assert bad['consensus_votes'] == equivalent['consensus_votes'] == 3 and good['consensus_votes'] == 1
    assert tie['score'] == good['score'] and diag['repair_status'] == 'not_improved'

    # Without a fixed draw, the synthesized exact stdout oracle supplies a
    # counterexample even when all original draws agree. Check the repair wins.
    stdin_prompt = 'Read an integer and print its absolute value.\nSample Input 1\n```\n2\n```\nSample Output 1\n```\n2\n```'
    stdio_task = {'category': 'livecodebench', 'prompt': stdin_prompt}
    stdio_bug = 'print(int(input()))'
    stdio_fixed = 'print(abs(int(input())))'
    replies = iter([stdio_bug] * 4 + [
        'ADVERSARIAL_STDINS = [str(x) + "\\n" for x in range(-1, 5)]\n'
        'def brute_force_solve(text): return str(abs(int(text))) + "\\n"', stdio_fixed,
    ])

    def stdio_chat(base, sent, temp, limit, reserve):
        if len(sent) == 1 and 'Observed counterexample' in sent[0]['content']:
            assert "Input: '-1\\n'" in sent[0]['content'] and "stdout: '1'" in sent[0]['content']
        return 'stop', next(replies), {}

    code, diag = solve_cegis(stdio_task, 'mock', chat=stdio_chat)
    assert code == stdio_fixed and diag['repair_trigger'] == 'property_failure'
    assert diag['repair_status'] == 'accepted' and diag['candidates'][1]['prop_pass'] == 6
    diag = run([buggy] * 4, 'ADVERSARIAL_INPUTS = [', '', buggy, None)
    assert diag['synthesis_status'].startswith('SyntaxError:') and not diag['adversarial_test_count']
    broken = 'ADVERSARIAL_INPUTS = [(i,) for i in range(10)]\ndef check_property(args, result): return False'
    diag = run([buggy] * 4, broken, '', buggy, None)
    assert diag['property_check_count'] == 10 and not diag['property_gate_enabled']
    print('SELFTEST PASS')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--only-fails', action='store_true', help='run the four failures (default)')
    scope.add_argument('--all', action='store_true', help='include the eight passing controls')
    scope.add_argument('--tasks', help='comma-separated task IDs from the dev suite')
    parser.add_argument('--out', type=Path, default=Path('results/v4_probe_d1_cegis.json'))
    parser.add_argument('--base-url', default='http://127.0.0.1:8000')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return 0
    suite = json.loads((ROOT / 'evals/dev_hard_200.json').read_text(encoding='utf-8'))['tasks']
    by_id = {task['id']: task for task in suite if task['category'] in ('humaneval_plus', 'livecodebench')}
    ids = list(dict.fromkeys(t.strip() for t in args.tasks.split(','))) if args.tasks is not None else (
        FAILS + (CONTROLS if args.all else [])
    )
    if unknown := set(ids) - by_id.keys():
        parser.error(f'unknown or unsupported code task IDs: {", ".join(repr(x) for x in sorted(unknown))}')
    rows = _solve_then_grade([by_id[tid] for tid in ids], args.base_url, grade=_load_grader())
    out = {'results': rows, 'go': sum(r['pass'] for r in rows if r['id'] in FAILS) >= 2
           and all(r['pass'] for r in rows if r['id'] in CONTROLS)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, indent=2)
    args.out.write_text(text + '\n', encoding='utf-8')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
