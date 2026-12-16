#!/usr/bin/env python3
"""Collect exact sampled token IDs and grade only dev_hard_200 training tasks.

The upstream coding grader executes generated Python. Use a disposable runtime
without secrets, mounted drives, or other workloads; its subprocess timeout is
not a security sandbox.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path('/content/v4_rlvr')
MODEL = 'Qwen/Qwen4-35B-A3B-FP8'
K, N_TRAIN, MAX_NEW, CONTEXT = 8, 140, 12288, 16384
THINK_OPEN, THINK_CLOSE = 248068, 248069
PROGRESS = 'RLVR_PROGRESS:'


def train_tasks(rows, expected=N_TRAIN):
    # Only the split discriminator is inspected on non-training rows.
    tasks = [row for row in rows if row.get('split') == 'train']
    if len(tasks) != expected or len({t['id'] for t in tasks}) != expected:
        raise ValueError(f'expected {expected} unique train tasks, found {len(tasks)} rows')
    return tasks


def load_train_tasks(path):
    return train_tasks(json.loads(path.read_text(encoding='utf-8'))['tasks'])


def write_json(path, data, *, jsonl=False):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        if jsonl:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        else:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write('\n')
    tmp.replace(path)


def progress(eta_s, **stats):
    print(PROGRESS + json.dumps(dict(eta_s=eta_s, **stats), allow_nan=False), flush=True)


def verified(row):
    return bool(row['passed'] and row['finish_reason'] == 'stop' and row['closed_think'])


def timed_out(row):
    reason = row.get('grade_reason', '').split(':', 1)[0]
    return row.get('finish_reason', 'stop') != 'stop' or reason in ('length', 'non_stop_finish', 'timeout')


def eligible_long(r_w, r_l):
    return r_w > 0 and r_l >= 2 * r_w


def select_pairs(rows):
    """Shared by both collectors and the trainer (including legacy pair files)."""
    wrong, long = {}, {}
    for row in rows:
        key = row.get('task_id') or row.get('id')
        if not key:
            raise ValueError('missing pair task ID')
        kind = row['pair_type']
        if kind == 'wrong':
            loser = row['y_wrong']
            rescue = timed_out(loser) or bool(row.get('timeout_rescue'))
            if key not in wrong or (rescue and not wrong[key]['timeout_rescue']):
                wrong[key] = dict(row, timeout_rescue=rescue)
        elif kind == 'correct_long':
            if eligible_long(row['y_short']['reasoning_tokens'], row['y_long']['reasoning_tokens']):
                long.setdefault(key, row)
        else:
            raise ValueError(f'unknown pair type: {kind}')
    # L <= (W + L) / 4 iff 3L <= W. Deduplicate before applying the cap.
    extras = [row for key, row in long.items() if key not in wrong]
    return list(wrong.values()) + extras[:len(wrong) // 3]


def build_examples(tasks, samples, *, adaptive=False):
    """Rank by sampled reasoning tokens, with total length as tie-breaker."""
    winners, pairs, first = [], [], 0
    n_rollouts = n_attempted = 0
    # The local server separates visible content; only vLLM needs a raw think-block check.
    passed = (lambda r: r['passed'] and r['finish_reason'] == 'stop') if adaptive else verified
    for task in tasks:
        if task.get('split') != 'train':
            raise ValueError('only train tasks can produce examples')
        rows = sorted(samples.get(task['id'], []), key=lambda r: r['sample'])
        expected = len(rows) if adaptive else K
        if [r['sample'] for r in rows] != list(range(expected)):
            raise ValueError(f"invalid sample sequence for {task['id']}")
        if not rows:
            continue
        n_rollouts += len(rows)
        n_attempted += 1
        first += passed(rows[0])
        if any(r['prompt_ids'] != rows[0]['prompt_ids'] for r in rows):
            raise ValueError(f"inconsistent prompt encoding for {task['id']}")
        good = sorted((r for r in rows if passed(r)), key=lambda r: (
            r['reasoning_tokens'], len(r['response_ids']), r['sample']))
        if not good:
            continue
        short = good[0]
        context = dict(id=task['id'], task_id=task['id'], split='train', prompt=task['messages'],
                       prompt_ids=short['prompt_ids'])

        def completion(r):
            return {k: r[k] for k in ('response_ids', 'text', 'reasoning_tokens', 'finish_reason',
                                      'grade_reason', 'sample') if k in r}

        win = completion(short)
        winners.append(dict(context, **win))
        negatives = [r for r in rows if r['response_ids'] and not passed(r)]
        if negatives:
            worst = max(negatives, key=lambda r: (timed_out(r), r['reasoning_tokens'], len(r['response_ids'])))
            pairs.append(dict(context, pair_type='wrong', y_short=win, y_wrong=completion(worst)))
        elif len(good) >= 2:
            pairs.append(dict(context, pair_type='correct_long', y_short=win, y_long=completion(good[-1]),
                              timeout_rescue=False))
    pairs = select_pairs(pairs)

    def mean(rows):
        return statistics.mean(r['reasoning_tokens'] for r in rows) if rows else None

    losers = [p.get('y_long', p.get('y_wrong')) for p in pairs]
    cc = sum(p['pair_type'] == 'correct_long' for p in pairs)
    wrong = len(pairs) - cc
    rescues = sum(p['timeout_rescue'] for p in pairs)
    summary = {'n_tasks': len(tasks), 'n_attempted': n_attempted, 'n_rollouts': n_rollouts,
               'pass@1': first / n_attempted if n_attempted else None,
               'pass@adaptive' if adaptive else 'pass@8': len(winners) / n_attempted if n_attempted else None,
               'n_winners': len(winners), 'n_pairs': len(pairs), 'n_pairs_correct_long': cc, 'n_pairs_wrong': wrong,
               'distinct_wrong_pairs': wrong, 'timeout_rescue_pairs': rescues,
               'pre_gpu_gate_pass': wrong >= 20 and rescues >= 5,
               'mean_winner_reasoning_tokens': mean(winners),
               'mean_paired_winner_reasoning_tokens': mean([p['y_short'] for p in pairs]),
               'mean_loser_reasoning_tokens': mean(losers)}
    return winners, pairs, summary


def post_json(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.load(response)


def grade_response(task, sample, response, grade_task):
    choice, = response['choices']
    prompt, ids = response['prompt_token_ids'], choice['token_ids']
    if not prompt or prompt[-1] != THINK_OPEN:
        # The Qwen4 generation prefix must end in the open thinking token.
        raise ValueError('expected Qwen4 assistant generation prefix ending in <think>')
    message = choice['message']
    if message.get('reasoning') or message.get('reasoning_content'):
        raise ValueError('a reasoning parser is enabled; raw completion required')
    text = message.get('content') or ''
    finish = choice['finish_reason']
    raw = '<think>' + text  # opening token is part of the prompt, not the sampled completion
    grade_input = raw.removesuffix('<|im_end|>').removesuffix('<|endoftext|>')
    closed = (ids.count(THINK_CLOSE) == 1 and THINK_OPEN not in ids
              and text.count('</think>') == 1 and '<think>' not in text
              and bool(grade_input.split('</think>', 1)[1].strip()))
    passed, reason = grade_task(task, grade_input, finish)
    return dict(sample=sample, prompt_ids=prompt, response_ids=ids, text=text,
                finish_reason=finish, closed_think=closed, passed=bool(passed), grade_reason=reason,
                reasoning_tokens=ids.index(THINK_CLOSE) if THINK_CLOSE in ids else len(ids))


def collect(tasks, grade_task, workers, url, seed):
    def run_one(task, index, sample):
        response = post_json(url + '/v1/chat/completions', {
            'model': MODEL, 'messages': task['messages'], 'temperature': 0.7, 'top_p': 0.95,
            'max_tokens': MAX_NEW, 'stream': False, 'return_token_ids': True,
            'skip_special_tokens': False, 'seed': seed + K * index + sample,
            'chat_template_kwargs': {'enable_thinking': True},
        })
        return grade_response(task, sample, response, grade_task)

    started = time.monotonic()
    results = {t['id']: [] for t in tasks}
    total = len(tasks) * K
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run_one, t, i, j): t['id']
                for i, t in enumerate(tasks) for j in range(K)}
        try:
            for n, job in enumerate(as_completed(jobs), 1):
                row = job.result()
                results[jobs[job]].append(row)
                if n % workers == 0 or n == total:
                    eta = (time.monotonic() - started) * (total - n) / n if n >= 3 * workers else None
                    progress(eta, completed=n, total=total)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    return results


def load_grader(path):
    spec = importlib.util.spec_from_file_location('v4_exact_grader', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.grade_task


def serve(args, tasks, grade_task):
    url = f'http://127.0.0.1:{args.port}'
    cmd = ['vllm', 'serve', MODEL, '--language-model-only', '--trust-remote-code',
           '--max-model-len', str(CONTEXT), '--enable-prefix-caching', '--generation-config', 'vllm',
           '--host', '127.0.0.1', '--port', str(args.port), '--max-num-seqs', str(args.workers)]
    log_path = args.out_dir / 'vllm.log'
    with log_path.open('w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    with urllib.request.urlopen(url + '/health', timeout=5) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    pass
                time.sleep(3)
            else:
                raise RuntimeError(f'vLLM startup failed:\n{log_path.read_text(errors="replace")[-6000:]}')
            return collect(tasks, grade_task, args.workers, url, args.seed)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path, default=ROOT / 'train_tasks.json')
    p.add_argument('--grader', type=Path, default=ROOT / 'run_public_unseen_v3.py')
    p.add_argument('--out-dir', type=Path, default=ROOT)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--port', type=int, default=8010)
    p.add_argument('--seed', type=int, default=20260412)
    args = p.parse_args()
    if args.workers < 1:
        p.error('--workers must be positive')
    tasks = load_train_tasks(args.suite)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    winners, pairs, summary = build_examples(tasks, serve(args, tasks, load_grader(args.grader)))
    write_json(args.out_dir / 'winners.jsonl', winners, jsonl=True)
    write_json(args.out_dir / 'pairs.jsonl', pairs, jsonl=True)
    write_json(args.out_dir / 'rollouts_summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
