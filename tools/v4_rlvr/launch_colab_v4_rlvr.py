#!/usr/bin/env python3
"""Launch bounded Colab rollout/training and download successful stage outputs.

For both/train, --replay must be native Qwen4 prompt_ids/response_ids JSONL.
Train-only uses winners.jsonl and pairs.jsonl from --rollout-dir. Run in an
otherwise idle Colab account; use a disposable runtime (see rollout worker).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from colab_rollout_v4 import PROGRESS, ROOT, load_train_tasks, write_json

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REFERENCE = REPO / 'artifacts/shorter_think_lora/lora_r16.safetensors'
CLEANUP = 150
POLL = 15
PROJECTION_CAP = 75.0


def cli(args, timeout):
    p = subprocess.run(['colab', *map(str, args)], capture_output=True, text=True, timeout=timeout,
                       env=dict(os.environ, COLAB_CLI_RETRIES='1', NO_COLOR='1'))
    if p.returncode:
        raise RuntimeError(f'colab {args[0]} failed ({p.returncode}): {p.stderr or p.stdout}')
    return p.stdout


def usage_parse(text):
    patterns = (r'Current balance:\s*([\d.]+) compute units', r'Usage rate:\s*([\d.]+)/hr',
                r'Active assignments:\s*(\d+)')
    matches = [re.search(p, text) for p in patterns]
    if not all(matches):
        raise ValueError(f'cannot parse Colab usage: {text}')
    balance, rate, count = (m[1] for m in matches)
    balance, rate = float(balance), float(rate)
    if not all(math.isfinite(x) for x in (balance, rate)):
        raise ValueError('invalid Colab usage figures')
    return balance, rate, int(count)


class Budget:
    def __init__(self, wall_minutes, max_cu):
        self.deadline = time.monotonic() + 60 * wall_minutes
        self.cap = min(max_cu, PROJECTION_CAP)
        self.baseline = None
        self.start_attempt = None
        self.rate = self.debit = 0.0

    def spent(self):
        elapsed = 0.0 if self.start_attempt is None else time.monotonic() - self.start_attempt
        return max(self.debit, self.rate * elapsed / 3600)

    def remaining(self):
        cu_seconds = (self.cap - self.spent()) * 3600 / self.rate if self.rate else math.inf
        left = min(self.deadline - time.monotonic(), cu_seconds) - CLEANUP
        if left <= 0:
            raise TimeoutError('wall/CU budget exhausted (cleanup reserve retained)')
        return left

    def run(self, args, timeout):
        return cli(args, min(timeout, self.remaining()))

    def usage(self, before=False):
        text = self.run(['usage'], 20)
        balance, rate, count = usage_parse(text)
        print(text.strip(), flush=True)
        if before:
            if count != 0 or rate != 0 or balance < self.cap:
                raise RuntimeError('need zero active assignments and sufficient CU balance')
            self.baseline = balance
        else:
            if count != 1 or rate <= 0:
                raise RuntimeError(f'expected one metered assignment, got {count} at {rate} CU/h')
            self.rate = max(self.rate, rate + 0.01)  # displayed rate is rounded
            self.debit = max(self.debit, self.baseline - balance)
            self.remaining()

    def project(self, eta):
        if eta is None:
            return
        if not math.isfinite(eta) or eta < 0:
            raise ValueError('invalid worker ETA')
        projected = self.spent() + self.rate * (eta + CLEANUP) / 3600
        print(f'projected {projected:.2f} CU at {self.rate:.2f} CU/h (ETA {eta / 60:.1f} min)', flush=True)
        if projected > self.cap:
            raise TimeoutError(f'projected {projected:.2f} CU exceeds {self.cap:g} CU')
        if eta > self.remaining():
            raise TimeoutError('worker ETA exceeds remaining wall/CU budget')


def remote_py(b, session, code):
    with tempfile.NamedTemporaryFile('w', suffix='.py') as f:
        f.write(code)
        f.flush()
        return b.run(['exec', '-s', session, '-f', f.name, '--timeout', '25'], 35)


def upload(b, session, source, dest=None):
    b.run(['upload', '-s', session, source, ROOT / (dest or source.name)], 180)
    b.usage()


def download(b, session, name, out):
    tmp = out / (name + '.part')
    try:
        b.run(['download', '-s', session, ROOT / name, tmp], 300)
        tmp.replace(out / name)
    finally:
        tmp.unlink(missing_ok=True)
    b.usage()


# Same registry probe as the audit: do not infer Qwen4 support from version alone.
VLLM_PROBE = ('from vllm.model_executor.models import ModelRegistry as m; '
              'assert any("qwen4" in a.lower() for a in m.get_supported_archs())')


def execute_stage(b, session, name, args):
    py = 'python3 -u'
    pip = 'python3 -m pip install -q'
    probe = 'python3 -c ' + shlex.quote(VLLM_PROBE)
    if name == 'rollout':
        setup = (f'{pip} tiktoken && ({probe} || '
                 f'({pip} -U vllm && {probe}) || '
                 f'({pip} --pre -U vllm --extra-index-url https://wheels.vllm.ai/nightly && {probe}))')
    else:
        setup = f'{pip} safetensors huggingface_hub'
    worker = ROOT / ('colab_rollout_v4.py' if name == 'rollout' else 'colab_train_v4_lora.py')
    log, rc = str(ROOT / f'{name}.log'), str(ROOT / f'{name}.rc')
    cmd = f'{setup} && {py} ' + shlex.join([str(worker), *map(str, args)])
    wrapper = f'{cmd}; status=$?; echo "$status" > {shlex.quote(rc + ".tmp")}; mv {shlex.quote(rc + ".tmp")} {shlex.quote(rc)}'
    remote_py(b, session, f'''import subprocess
with open({log!r}, 'w') as stream:
    subprocess.Popen(['bash', '-c', {wrapper!r}], cwd={str(ROOT)!r},
                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
''')
    offset = 0
    tail = ''
    while True:
        time.sleep(min(POLL, b.remaining()))
        b.usage()
        stdout = remote_py(b, session, f'''import json
from pathlib import Path
with open({log!r}, 'rb') as f:
    f.seek({offset})
    data = f.read(65536)
    eof = f.tell() == Path({log!r}).stat().st_size
status = Path({rc!r})
print('POLL:' + json.dumps([len(data), data.decode('utf-8', 'replace'),
                           int(status.read_text()) if status.exists() and eof else None]))
''')
        read, data, status = json.loads(next(line[5:] for line in stdout.splitlines() if line.startswith('POLL:')))
        offset += read
        print(data, end='', flush=True)
        if status is not None:
            if status:
                raise RuntimeError(f'remote {name} worker failed (exit {status}); see log above')
            return
        lines = (tail + data).split('\n')
        tail = lines.pop()
        estimates = [json.loads(line[len(PROGRESS):])['eta_s'] for line in lines if line.startswith(PROGRESS)]
        if estimates:
            b.project(estimates[-1])


def stop_and_verify(session):
    for _ in range(3):
        try:
            print(cli(['stop', '-s', session], 25).strip(), flush=True)
        except Exception as exc:
            print(f'colab stop: {exc}', flush=True)
        try:
            text = cli(['usage'], 20)
            print(text.strip(), flush=True)
            _, rate, count = usage_parse(text)
            if count == 0 and rate == 0:
                return
        except Exception as exc:
            print(f'colab usage verification: {exc}', flush=True)
        time.sleep(2)
    raise RuntimeError('could not verify Active assignments: 0')


def download_training(b, session, out):
    for name in ('stage1_sft.safetensors', 'stage2_simpo.safetensors', 'train_summary.json'):
        download(b, session, name, out)
    summary = json.loads((out / 'train_summary.json').read_text())
    if summary['status'] != 'done':
        raise RuntimeError('training did not complete both epochs')
    # Avoid a redundant transfer of the compatibility alias.
    shutil.copyfile(out / 'stage2_simpo.safetensors', out / 'lora_v4_r16.safetensors')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['rollout', 'train', 'both'], default='both')
    p.add_argument('--gpu', choices=['AUTO', 'G4', 'H100', 'A100'], default='AUTO')
    p.add_argument('--max-cu', type=float, default=80.0)
    p.add_argument('--max-wall-min', type=float, default=180.0)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--rollout-dir', type=Path, help='existing rollout outputs for --stage train')
    p.add_argument('--replay', type=Path)
    p.add_argument('--init-lora', type=Path)
    a = p.parse_args()
    if not (0 < a.max_cu <= 80 and CLEANUP / 60 < a.max_wall_min <= 180 and a.workers >= 1):
        p.error('caps are 80 CU and 180 minutes; allow for cleanup and use positive --workers')
    rollout, train = a.stage != 'train', a.stage != 'rollout'
    stage_inputs = []
    if train:
        if a.replay is None:
            p.error('--replay is required for training')
        stage_inputs.extend([a.replay, REFERENCE, REPO / 'tools/counterfactual_lora/qwen4_cuda_trunk.py'])
        if a.init_lora is not None:
            stage_inputs.append(a.init_lora)
        if not rollout:
            if a.rollout_dir is None:
                p.error('--rollout-dir is required for train-only')
            stage_inputs.extend(a.rollout_dir / n for n in ('winners.jsonl', 'pairs.jsonl'))
    for path in stage_inputs:
        if not path.is_file():
            p.error(f'missing input {path}')
    tasks = load_train_tasks(REPO / 'evals/dev_hard_200.json') if rollout else None
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if any(a.out_dir.iterdir()):
        p.error('--out-dir must be empty')

    session = f'v4-rlvr-{uuid.uuid4().hex[:12]}'
    b = Budget(a.max_wall_min, a.max_cu)
    try:
        b.usage(before=True)
        b.start_attempt = time.monotonic()
        gpus = ['A100', 'H100', 'G4'] if a.gpu == 'AUTO' else [a.gpu]
        started_gpu = None
        last_err = None
        for g in gpus:
            try:
                print(f'trying Colab GPU={g} session={session}', flush=True)
                print(b.run(['start', '--gpu', g, '-s', session], 240).strip(), flush=True)
                started_gpu = g
                break
            except Exception as exc:
                last_err = exc
                print(f'GPU={g} unavailable: {exc}', flush=True)
        if not started_gpu:
            raise RuntimeError(f'no Colab GPU available ({gpus}): {last_err}')
        b.usage()
        remote_py(b, session, f'import os; os.makedirs({str(ROOT)!r}, exist_ok=False)')
        upload(b, session, HERE / 'colab_rollout_v4.py')
        if rollout:
            for name in ('run_public_unseen_v3.py', 'build_public_unseen_v3.py'):
                upload(b, session, REPO / 'evals' / name)
            # Never upload the original mixed-split file or the public holdout.
            with tempfile.TemporaryDirectory() as tmp:
                filtered = Path(tmp) / 'train_tasks.json'
                write_json(filtered, {'tasks': tasks})
                upload(b, session, filtered)
            execute_stage(b, session, 'rollout', ['--workers', a.workers])
            for name in ('winners.jsonl', 'pairs.jsonl', 'rollouts_summary.json'):
                download(b, session, name, a.out_dir)
        if train:
            upload(b, session, HERE / 'colab_train_v4_lora.py')
            for path in (REFERENCE, REPO / 'tools/counterfactual_lora/qwen4_cuda_trunk.py'):
                upload(b, session, path)
            if not rollout:
                for name in ('winners.jsonl', 'pairs.jsonl'):
                    upload(b, session, a.rollout_dir / name)
            upload(b, session, a.replay, 'replay.jsonl')
            args = ['--replay', ROOT / 'replay.jsonl']
            if a.init_lora is not None:
                upload(b, session, a.init_lora, 'init_lora.safetensors')
                args += ['--init-lora', ROOT / 'init_lora.safetensors']
            execute_stage(b, session, 'train', args)
            download_training(b, session, a.out_dir)
    finally:
        # Also stop after a timed-out/ambiguous start, never only on start success.
        stop_and_verify(session)


if __name__ == '__main__':
    main()
