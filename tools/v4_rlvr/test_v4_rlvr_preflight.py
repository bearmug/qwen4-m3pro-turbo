"""CPU-only checks; the real 12K CUDA gate runs in the training worker."""
import filecmp
import json
import math
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import colab_rollout_v4 as R
import colab_train_v4_lora as T
import launch_colab_v4_rlvr as launcher
import local_onpolicy_rollout_v41 as local

REPO = Path(__file__).resolve().parents[2]
REFERENCE = REPO / 'artifacts/shorter_think_lora/lora_r16.safetensors'


def test_train_only():
    class HeldOut:
        def get(self, field):
            assert field == 'split', 'accessed held-out payload'
            return 'val'

        def __getitem__(self, field):
            pytest.fail(f'accessed held-out payload: {field}')

    train = {'id': 'training', 'split': 'train'}
    rows = R.train_tasks([HeldOut(), train], expected=1)
    assert rows == [train]
    actual = R.load_train_tasks(REPO / 'evals/dev_hard_200.json')
    assert len(actual) == 140 and {t['split'] for t in actual} == {'train'}


def test_pairs_and_pass_rates():
    def row(i, r, passed=True, stop='stop', closed=True):
        return dict(sample=i, prompt_ids=[1], response_ids=[2] * (r + 3), text='raw',
                    reasoning_tokens=r, passed=passed, finish_reason=stop, closed_think=closed)

    tasks = [dict(id=str(i), split='train', messages=[]) for i in range(3)]
    samples = {
        '0': [row(0, 1, stop='length'), row(1, 100), row(2, 250), row(3, 5, closed=False)],
        '1': [row(0, 100), row(1, 149), row(2, 200, passed=False)],
        '2': [row(0, 4, stop='length'), row(1, 5, closed=False)],
    }
    for r in samples.values():
        r.extend(row(i, 1000, passed=False) for i in range(len(r), R.K))
    winners, pairs, s = R.build_examples(tasks, samples)
    assert [w['reasoning_tokens'] for w in winners] == [100, 100]
    assert [p['pair_type'] for p in pairs] == ['wrong', 'wrong']
    assert pairs[0]['timeout_rescue'] and pairs[0]['y_wrong']['finish_reason'] == 'length'
    assert not pairs[1]['timeout_rescue'] and pairs[1]['y_wrong']['reasoning_tokens'] == 1000
    assert s['pass@1'] == 1 / 3 and s['pass@8'] == 2 / 3
    assert s['n_winners'] == s['n_pairs_wrong'] == 2 and s['n_pairs_correct_long'] == 0
    assert s['mean_winner_reasoning_tokens'] == 100 and s['mean_loser_reasoning_tokens'] == 500.5


def test_training_filter_and_hyperparameters(tmp_path):
    assert (T.LR, T.KL_WEIGHT, T.RANK, T.ALPHA, T.ACCUM, T.CLIP, T.REPLAY_SIZE) == (1e-5, .5, 16, 16, 8, 1., 64)
    args = SimpleNamespace(winners=tmp_path / 'w', pairs=tmp_path / 'p', replay=tmp_path / 'r')
    anchor = dict(prompt_ids=[1], response_ids=[2], split='train')
    R.write_json(args.winners, [anchor], jsonl=True)
    R.write_json(args.replay, [anchor] * 64, jsonl=True)

    def pair(key, kind, n, finish='stop'):
        loser = dict(response_ids=[n], reasoning_tokens=n, finish_reason=finish)
        return dict(task_id=key, split='train', prompt_ids=[1], pair_type=kind,
                    y_short=dict(response_ids=[2], reasoning_tokens=10),
                    **{'y_wrong' if kind == 'wrong' else 'y_long': loser})

    rows = [pair('a', 'correct_long', 21), pair('b', 'correct_long', 19),
            pair('c', 'correct_long', 20), pair('d', 'correct_long', 21),
            pair('a', 'wrong', 5), pair('e', 'wrong', 3), pair('a', 'wrong', 4, 'length'),
            pair('f', 'wrong', 8)]
    R.write_json(args.pairs, rows, jsonl=True)
    _, pairs, replay = T.load_examples(args, 100)
    assert len(replay) == 64
    assert [(p[2], p[4]) for p in pairs] == [('wrong', 4), ('wrong', 3), ('wrong', 8), ('correct_long', 20)]
    assert R.select_pairs(rows[:4]) == []


def test_raw_grade_gate():
    calls = []

    def grader(task, text, finish):
        calls.append((text, finish))
        return True, 'mock-pass'

    def parse(ids, text, finish='stop'):
        response = dict(prompt_token_ids=[1, R.THINK_OPEN], choices=[dict(token_ids=ids,
                        finish_reason=finish, message={'content': text})])
        return R.grade_response({}, len(calls), response, grader)

    good = parse([2, R.THINK_CLOSE, 3], 'why</think>answer<|im_end|>')
    assert R.verified(good) and good['reasoning_tokens'] == 1
    assert not R.verified(parse([2, R.THINK_CLOSE, 3], 'why</think>answer', 'length'))
    assert not R.verified(parse([2, 3], 'why answer'))
    assert not R.verified(parse([2, 3], 'why</think>answer'))  # no sampled close token
    assert not R.verified(parse([R.THINK_OPEN, 2, R.THINK_CLOSE, 3], '<think>why</think>answer'))
    assert calls[0] == ('<think>why</think>answer', 'stop') and len(calls) == 5


def test_simpo_replay_kl_and_gradients():
    w = torch.tensor(-0.4, dtype=torch.float64, requires_grad=True)
    l = torch.tensor(-0.7, dtype=torch.float64, requires_grad=True)
    p, q = (0.8, 0.2), (0.3, 0.7)
    base, policy = (torch.tensor([x], dtype=torch.float64).log().requires_grad_() for x in (p, q))
    kl = T.replay_kl(base, policy)
    expected_kl = sum(a * math.log(a / b) for a, b in zip(p, q))
    assert kl.item() == pytest.approx(expected_kl)
    for kind, lam, gamma in [('correct_long', 0.1, 0.1 * math.log(2.5)), ('wrong', 0.4, 0.5)]:
        z = gamma - 2 * (-0.4 + 0.7)
        objective = T.stage2_loss(w, l, kind, 100, 250, kl)
        assert objective.item() == pytest.approx(0.4 + lam * math.log1p(math.exp(z)) + 0.5 * expected_kl)
        dw, dl, dq, db = torch.autograd.grad(objective, (w, l, policy, base), retain_graph=True, allow_unused=True)
        g = 2 * lam / (1 + math.exp(-z))
        assert dw.item() == pytest.approx(-1 - g) and dl.item() == pytest.approx(g)
        assert dq.tolist()[0] == pytest.approx([0.5 * (b - a) for a, b in zip(p, q)])
        assert db is None
    assert T.length_margin('wrong', 0, 0) == 0.5
    with pytest.raises(ValueError):
        T.length_margin('correct_long', 100, 199)


@pytest.mark.parametrize('kind', ['wrong', 'correct_long'])
def test_sequential_vjp(kind):
    params = torch.tensor([-0.4, -0.7, 0.1], requires_grad=True)
    # Use one parameter in all three branches to test gradient accumulation.
    scores = {'w': lambda: params[0] + params[2], 'l': lambda: params[1] + params[2]}
    scoring = SimpleNamespace(logp=lambda s: scores[s](), kl=lambda s: params.square().sum())
    loss = T.stage2_loss(scores['w'](), scores['l'](), kind, 10, 20, scoring.kl(None))
    expected, = torch.autograd.grad(loss / 8, params)
    measured = T.backward_pair(scoring, ('w', 'l', kind, 10, 20), None, 8)
    torch.testing.assert_close(measured, loss)
    torch.testing.assert_close(params.grad, expected)


def test_export_engine_contract(tmp_path):
    trunk = T.T
    c = trunk.TrunkConfig(lora_rank=16, lora_scale=1.0)

    def lin(k, n):
        return SimpleNamespace(K=k, N=n, pw=SimpleNamespace(w=torch.empty(0)))

    # Build shape-only projection stubs, but use the actual attach/export paths.
    model = trunk.Qwen4CudaTrunk.__new__(trunk.Qwen4CudaTrunk)
    torch.nn.Module.__init__(model)
    model.cfg = c
    model.layers = [SimpleNamespace(kind=kind, idx=i, attn=(SimpleNamespace(
        q_proj=lin(c.hid, 2 * c.qsa_hq * c.qsa_d), k_proj=lin(c.hid, c.qsa_hk * c.qsa_d),
        v_proj=lin(c.hid, c.qsa_hk * c.qsa_d), o_proj=lin(c.qsa_hq * c.qsa_d, c.hid))
        if kind == 'qsa' else SimpleNamespace(in_proj_qkv=lin(c.hid, c.conv_dim),
                                               out_proj=lin(c.vdim, c.hid))))
        for i, kind in enumerate(c.layer_types)]
    assert model.attach_lora() == 100
    args = SimpleNamespace(out_dir=tmp_path, reference=REFERENCE)
    metrics = dict(stage1={'mean_loss': 1.5}, stage2={'mean_loss': 1.0})
    first, second = tmp_path / 'stage1_sft.safetensors', tmp_path / 'stage2_simpo.safetensors'
    T.export_stage(model, args, 'stage1', metrics)
    assert first.is_file() and not second.exists()
    with torch.no_grad():
        model.lora_parameters()[0].fill_(0.25)
    T.export_stage(model, args, 'stage2', metrics)
    assert not filecmp.cmp(first, second, shallow=False)
    assert filecmp.cmp(second, tmp_path / 'lora_v4_r16.safetensors', shallow=False)
    for stage, out in [('stage1', first), ('stage2', second)]:
        assert metrics[stage]['checkpoint'] == str(out)
        assert metrics[stage]['export'] == {'modules': 100, 'tensors': 201}
        assert 'mean_loss' in metrics[stage]
        assert T.tensor_contract(out) == T.tensor_contract(REFERENCE)
        with T.safe_open(out, framework='pt') as f:
            assert f.get_tensor('lora_meta.scale').item() == 1.0


def test_train_downloads(tmp_path, monkeypatch):
    downloads = []

    def download(b, session, name, out):
        downloads.append(name)
        (out / name).write_text('{"status":"done"}' if name.endswith('.json') else name)

    monkeypatch.setattr(launcher, 'download', download)
    launcher.download_training(None, None, tmp_path)
    assert downloads == ['stage1_sft.safetensors', 'stage2_simpo.safetensors', 'train_summary.json']
    assert (tmp_path / 'lora_v4_r16.safetensors').read_text() == 'stage2_simpo.safetensors'


def test_local_schedule_and_resume(tmp_path, monkeypatch):
    tasks = local.select_tasks()[:2]
    calls = []

    def request(body, timeout):
        i, j = divmod(body['seed'] - 20260412, 4)
        calls.append((i, j))
        assert body['return_token_ids'] and not body['stream']
        assert (body['top_p'], body['top_k']) == (0.95, 32)
        assert (body['temperature'], body['think_budget_reserve']) == local.SCHEDULE[j]
        if len(calls) == 2:
            raise ConnectionError('interrupted')
        text = json.dumps(tasks[i]['expected']) if i == 0 and j == 1 else '{}'
        return dict(prompt_token_ids=[10], completion_token_ids=[20, j],
                    choices=[dict(message={'content': text}, finish_reason='length' if not j else 'stop')],
                    usage={'completion_tokens_details': {'reasoning_tokens': 1}})

    monkeypatch.setattr(local, 'request', request)
    args = SimpleNamespace(max_wall_min=120, max_total_tokens=480000, out_dir=tmp_path, resume=False)
    with pytest.raises(ConnectionError):
        local.collect(tasks, args)
    raw = tmp_path / 'raw_rollouts.jsonl'
    assert len(T.jsonl(raw)) == 1
    with raw.open('ab') as f:
        f.write(b'{"partial":')
    args.resume = True
    summary = local.collect(tasks, args)
    assert calls == [(0, 0), (0, 1), (0, 1), (1, 0), (1, 1), (1, 2), (1, 3)]
    assert summary['total_tokens'] == 18 and summary['timeout_rescue_pairs'] == 1
    assert not summary['pre_gpu_gate_pass']
    assert T.jsonl(tmp_path / 'winners.jsonl')[0]['response_ids'] == [20, 1]
    assert T.jsonl(tmp_path / 'pairs.jsonl')[0]['y_wrong']['response_ids'] == [20, 0]
    assert local.collect(tasks, args)['n_rollouts'] == len(T.jsonl(raw)) == 6 and len(calls) == 7


@pytest.mark.parametrize('tokens, wall, reason', [(1, 120, 'max_total_tokens'), (480000, 0, 'max_wall_min')])
def test_local_caps(tmp_path, tokens, wall, reason, monkeypatch):
    monkeypatch.setattr(local, 'request', lambda *_: pytest.fail('over budget'))
    args = SimpleNamespace(max_wall_min=wall, max_total_tokens=tokens, out_dir=tmp_path, resume=False)
    summary = local.collect(local.select_tasks(), args)
    assert summary['stop_reason'] == reason and summary['n_rollouts'] == 0


def test_grading_interrupted_then_resumed(tmp_path, monkeypatch):
    task = next(t for t in local.select_tasks() if t['category'] == 'math500')
    args = SimpleNamespace(max_wall_min=120, max_total_tokens=480000, out_dir=tmp_path, resume=False)
    calls = []

    def request(body, timeout):
        calls.append(body['seed'])
        text = str(task['eval']['answer']) if len(calls) == 1 else 'no answer'
        return dict(prompt_token_ids=[10], completion_token_ids=[20, 1],
                    choices=[dict(message={'content': text}, finish_reason='stop')],
                    usage={'completion_tokens_details': {'reasoning_tokens': 1}})

    monkeypatch.setattr(local, 'request', request)
    with monkeypatch.context() as patch:
        patch.setattr(local, 'grade', lambda *_: signal.raise_signal(signal.SIGALRM))
        summary = local.collect([task], args)
    assert summary['stop_reason'] == 'max_wall_min' and summary['total_tokens'] == 3
    assert summary['n_pairs'] == 0
    args.resume = True
    summary = local.collect([task], args)
    assert calls == [20260412, 20260413]
    assert summary['total_tokens'] == 6 and summary['n_pairs_wrong'] == 1
    assert summary['timeout_rescue_pairs'] == 0
    assert [r['passed'] for r in T.jsonl(tmp_path / 'raw_rollouts.jsonl')] == [True, False]


def test_missing_indexer_is_fatal():
    with pytest.raises(AssertionError, match=r'layers\.3\.self_attn\.indexer'):
        T.require_indexer_weights(T.T.DictSource({}), T.T.TrunkConfig())
