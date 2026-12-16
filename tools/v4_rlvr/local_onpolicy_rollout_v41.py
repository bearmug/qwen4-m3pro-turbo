#!/usr/bin/env python3
"""Collect v4.1 on-policy native oQ3e rollouts. Use a disposable environment:
the upstream coding graders execute generated Python and are not sandboxes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import time
import urllib.request
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from colab_rollout_v4 import build_examples, eligible_long, write_json

REPO = Path(__file__).resolve().parents[2]
EVALS = REPO / 'evals'
HISTORY = REPO / 'artifacts/shorter_think_v3'
sys.path.insert(0, str(EVALS))
import build_phase2_eval as phase2  # noqa: E402

URL = 'http://127.0.0.1:8000/v1/chat/completions'
MODEL = 'qwen4-35b-a3b-turbo'
SCHEDULE = ((0.0, 0), (0.7, 512), (0.45, 768), (0.9, 256))
QUOTAS = {'code_trace': (36, 1024), 'aime': (20, 4096), 'livecodebench': (16, 3072),
          'math500': (8, 2048), 'humaneval_plus': (4, 1024)}


def suite(path):
    return json.loads(path.read_text(encoding='utf-8'))['tasks']


def fingerprints(tasks):
    # Generator source_id is a template index, not an identity (different seeds).
    for t in tasks:
        yield ('id', t['id'])
        yield ('prompt', phase2.prompt_hash(t['messages']))
        for m in t['messages']:
            if m['role'] == 'user':
                yield ('user', hashlib.sha256(m['content'].strip().encode()).hexdigest())


def select_tasks():
    dev = suite(EVALS / 'dev_hard_200.json')
    train = [t for t in dev if t.get('split') == 'train']
    traces = [t for t in suite(HISTORY / 'replay_tasks_160.json') if t['category'] == 'code_trace']
    if len(traces) != 36 or any(t['grader']['type'] != 'json_exact' or t.get('split', 'train') != 'train'
                                for t in traces):
        raise AssertionError('expected exactly 36 json_exact replay traces')
    with (HISTORY / 'hard_train_rollouts.jsonl').open() as f:
        single = {r['id'] for r in map(json.loads, f) if r['n_valid_cands'] == 1}
    unsolved = set((HISTORY / 'hard_unsolved_ids.txt').read_text().split())

    def priority(t):
        key = t['id']
        return (0 if key in single else 1 if key in unsolved else 2, key)

    tasks = []
    for category, (count, limit) in QUOTAS.items():
        pool = traces if category == 'code_trace' else sorted(
            (t for t in train if t['category'] == category), key=priority)
        tasks.extend(dict(t, split='train', max_tokens=limit) for t in pool[:count])
    if len(tasks) != 84 or len({t['id'] for t in tasks}) != 84:
        raise AssertionError('expected 84 unique train tasks')
    selected = set(fingerprints(tasks))
    for name, count in [('val60', 60), ('phase2_fast_50', 50), ('phase2_release_240', 240),
                        ('public_unseen_v3', 90)]:
        held = [t for t in dev if t.get('split') == 'val'] if name == 'val60' else suite(EVALS / f'{name}.json')
        overlap = selected.intersection(fingerprints(held))
        if len(held) != count or overlap:
            raise AssertionError(f'{name}: size={len(held)}, overlap={overlap}')
    return tasks


def payload(task, i, j):
    temp, reserve = SCHEDULE[j]
    return dict(model=MODEL, messages=task['messages'], max_tokens=task['max_tokens'], stream=False,
                return_token_ids=True, reasoning_effort=task.get('reasoning_effort', 'high'),
                temperature=temp, top_p=0.95, top_k=32, seed=20260412 + 4 * i + j,
                think_budget_reserve=reserve)


def request(body, timeout):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


def native_ids(row):
    for name in ('prompt_token_ids', 'completion_token_ids'):
        ids = row.get(name)
        if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids):
            raise AssertionError(f'missing or invalid native {name}')
    return row['prompt_token_ids'], row['completion_token_ids']


def grade(task, row):
    choice, = row['choices']
    text = choice['message'].get('content') or ''
    finish = choice['finish_reason']
    if task['category'] == 'code_trace':
        return phase2.grade_json(text, task['expected'], finish)
    from run_public_unseen_v3 import grade_task
    return grade_task(task, text, finish)


def sample(row):
    prompt, completion = native_ids(row)
    choice, = row['choices']
    reasoning = row['usage']['completion_tokens_details']['reasoning_tokens']
    if type(reasoning) is not int or not 0 <= reasoning <= len(completion):
        raise ValueError('invalid native reasoning count')
    return dict(sample=row['sample'], prompt_ids=prompt, response_ids=completion,
                reasoning_tokens=reasoning, text=choice['message'].get('content') or '',
                finish_reason=choice['finish_reason'], passed=row['passed'], grade_reason=row['grade_reason'])


def done(rows):
    if len(rows) >= len(SCHEDULE):
        return True
    good = [r['reasoning_tokens'] for r in rows if r['passed']]
    if good and len(good) < len(rows):
        return True
    return len(rows) == len(good) == 2 and eligible_long(min(good), max(good))


def journal(path, resume):
    """Only a final uncommitted (no newline) record can be discarded on restart."""
    if not resume or not path.exists():
        return
    with path.open('rb+') as f:
        while line := f.readline():
            if not line.endswith(b'\n'):
                f.truncate(f.tell() - len(line))
                break
            yield json.loads(line)


class WallLimit(BaseException):
    # Must escape the grader's `except Exception` and urllib's OSError handler.
    pass


@contextmanager
def until(deadline):
    def alarm(*_):
        raise WallLimit

    left = deadline - time.monotonic()
    if left <= 0:
        raise WallLimit
    previous = signal.signal(signal.SIGALRM, alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, left)
        yield left
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def draw(task, i, rows, remaining, deadline):
    # Reserve a full draw; never manufacture a length failure by shrinking max_tokens.
    # First prompt: byte-level BPE upper bound + chat template overhead.
    bound = len(rows[0]['prompt_ids']) if rows else sum(len(m['content'].encode()) + 512 for m in task['messages'])
    if bound + task['max_tokens'] > remaining:
        return None
    body = payload(task, i, len(rows))
    with until(deadline) as left:
        row = request(body, left + 1)  # let the wall alarm fire before socket timeout
    prompt, completion = native_ids(row)
    if len(prompt) > bound or len(completion) > task['max_tokens']:
        raise ValueError('native token count exceeded reserved draw')
    if rows and prompt != rows[0]['prompt_ids']:
        raise ValueError(f'inconsistent native prompts for {task["id"]}')
    row.update(task_id=task['id'], category=task['category'], task_index=i, sample=len(rows), request=body)
    return row


def collect(tasks, args):
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    raw = out / 'raw_rollouts.jsonl'
    summary_path = out / 'rollouts_summary.json'
    if not args.resume and any(out.iterdir()):
        raise FileExistsError('use an empty output directory or --resume')
    samples = {t['id']: [] for t in tasks}
    history = list(journal(raw, args.resume))
    elapsed = history[-1]['elapsed_s'] if history else 0.0
    if summary_path.exists():
        elapsed = max(elapsed, json.loads(summary_path.read_text())['wall_s'])
    started = time.monotonic() - elapsed
    deadline = started + 60 * args.max_wall_min
    tokens, stop = 0, 'complete'
    try:
        for row in history:
            i, j = row['task_index'], row['sample']
            task = tasks[i]
            rows = samples[task['id']]
            if (row['task_id'] != task['id'] or j != len(rows) or done(rows)
                    or row['request'] != payload(task, i, j)):
                raise ValueError(f'incompatible resume row at {i}:{j}')
            tokens += sum(map(len, native_ids(row)))
            if 'passed' not in row:
                # Interrupted during grading: finish this draw without resampling.
                if row is not history[-1]:
                    raise ValueError('ungraded interior journal entry')
                with until(deadline):
                    row['passed'], row['grade_reason'] = grade(task, row)
                row['elapsed_s'] = time.monotonic() - started
                write_json(raw, history, jsonl=True)
            rows.append(sample(row))

        with raw.open('a', encoding='utf-8') as f:
            for i, task in enumerate(tasks):
                rows = samples[task['id']]
                while not done(rows):
                    row = draw(task, i, rows, args.max_total_tokens - tokens, deadline)
                    if row is None:
                        stop = 'max_total_tokens'
                        break
                    tokens += sum(map(len, native_ids(row)))  # prompts and native EOS included
                    try:
                        with until(deadline):
                            row['passed'], row['grade_reason'] = grade(task, row)
                    finally:
                        # A wall interruption is not a failed answer or a timeout rescue.
                        row['elapsed_s'] = time.monotonic() - started
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                        f.flush()
                    rows.append(sample(row))
                    print(f'{i+1}/{len(tasks)} {task["id"]} j={row["sample"]} {row["grade_reason"]} tokens={tokens}',
                          flush=True)
                if stop != 'complete':
                    break
    except WallLimit:
        stop = 'max_wall_min'
    winners, pairs, summary = build_examples(tasks, samples, adaptive=True)
    summary.update(total_tokens=tokens, wall_s=time.monotonic() - started, stop_reason=stop)
    write_json(out / 'winners.jsonl', winners, jsonl=True)
    write_json(out / 'pairs.jsonl', pairs, jsonl=True)
    write_json(summary_path, summary)
    return summary


def selftest(tasks):
    assert Counter(t['category'] for t in tasks) == {k: v[0] for k, v in QUOTAS.items()}
    assert all(t['split'] == 'train' and t['max_tokens'] == QUOTAS[t['category']][1] for t in tasks)
    digest = hashlib.sha256('\n'.join(t['id'] for t in tasks).encode()).hexdigest()
    assert digest == '1e2a014185fd46f7ad530d0380a960ccd6abc139e8e08d6c11b81d9ad5a3544c'
    native = dict(prompt_token_ids=[1], completion_token_ids=[2])
    assert native_ids(native) == ([1], [2])
    for key in native:
        for bad in (None, [], [False], [-1], ['2']):
            try:
                native_ids({**native, key: bad})
            except AssertionError:
                continue
            raise AssertionError(f'accepted invalid {key}')
    text = '<think>ignore</think>' + json.dumps(tasks[0]['expected'])
    choice = dict(message={'content': text}, finish_reason='stop')
    assert grade(tasks[0], {'choices': [choice]})[0]
    choice['finish_reason'] = 'length'
    assert not grade(tasks[0], {'choices': [choice]})[0]

    def draw(j, n, passed=True, finish='stop'):
        return dict(sample=j, reasoning_tokens=n, passed=passed, finish_reason=finish,
                    prompt_ids=[1], response_ids=[2] * n, text='test')

    assert done([draw(0, 10), draw(1, 20)])
    assert not done([draw(0, 10), draw(1, 19)])
    assert done([draw(0, 10, False), draw(1, 10)])
    assert not done([draw(0, 10, False), draw(1, 10, False)])
    samples = {}
    for i, t in enumerate(tasks[:30]):
        rows = [draw(0, 10), draw(1, 19 if i == 20 else 20)]
        if i < 20:
            rows.append(draw(2, 30, False))
        if i < 5:
            rows.append(draw(3, 25, False, 'length'))
        samples[t['id']] = rows
    _, pairs, summary = build_examples(tasks, samples, adaptive=True)
    assert len({p['task_id'] for p in pairs}) == len(pairs) == 26
    assert summary['distinct_wrong_pairs'] == 20 and summary['timeout_rescue_pairs'] == 5
    assert summary['pre_gpu_gate_pass'] and all(p['pair_type'] == 'wrong' for p in pairs[:20])
    assert 4 * summary['n_pairs_correct_long'] <= len(pairs)
    assert all(p['y_long']['reasoning_tokens'] >= 2 * p['y_short']['reasoning_tokens'] for p in pairs[20:])
    samples[tasks[0]['id']].pop()
    assert not build_examples(tasks, samples, adaptive=True)[2]['pre_gpu_gate_pass']
    print('selftest passed: 84 tasks; zero val60/fast50/release240/public overlap; native IDs; wrong-first pairs; gate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--max-total-tokens', type=int, default=480000)
    parser.add_argument('--max-wall-min', type=float, default=120)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        selftest(select_tasks())
        return
    if not args.out_dir or not (0 < args.max_total_tokens <= 480000 and 0 < args.max_wall_min <= 120):
        parser.error('require --out-dir and positive budgets <= 480000 tokens and 120 minutes')
    if sys.version_info < (3, 10):
        parser.error('the dev grader requires Python 3.10+; use .venv/bin/python3')
    print(json.dumps(collect(select_tasks(), args), indent=2))


if __name__ == '__main__':
    main()
