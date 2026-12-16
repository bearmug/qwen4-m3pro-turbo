#!/usr/bin/env python3
"""Sparse-QSA oQ3e trainer. Replay JSONL rows have prompt_ids and response_ids
(in the same native Qwen4 vocabulary as the rollout IDs), with one assistant
completion per row. No sequences are silently cropped or dropped.
"""
from __future__ import annotations

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse
import itertools
import json
import math
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint

from colab_rollout_v4 import CONTEXT, MAX_NEW, ROOT, eligible_long, progress, select_pairs, write_json

HERE = Path(__file__).resolve().parent
if not (HERE / 'qwen4_cuda_trunk.py').is_file():
    sys.path.insert(0, str(HERE.parent / 'counterfactual_lora'))
import qwen4_cuda_trunk as T

RANK, ALPHA, ACCUM, CLIP, LR = 16, 16, 8, 1.0, 1e-5
KL_WEIGHT = 0.5
REPLAY_SIZE = 64
HEAD_CHUNK = 128


def length_margin(kind, r_w, r_l):
    if kind == 'wrong':
        return 0.5
    if kind != 'correct_long' or not eligible_long(r_w, r_l):
        raise ValueError(f'invalid pair: {kind}, r_w={r_w}, r_l={r_l}')
    return 0.1 * math.log(max(1.0, r_l / max(1.0, r_w)))


def simpo(w, l, kind, r_w, r_l):
    gamma = length_margin(kind, r_w, r_l)
    lam = 0.4 if kind == 'wrong' else 0.1
    return -w + lam * F.softplus(gamma - 2.0 * (w - l))


def replay_kl(base_logits, policy_logits):
    return F.kl_div(policy_logits.log_softmax(-1), base_logits.detach().log_softmax(-1),
                    log_target=True, reduction='batchmean')


def stage2_loss(w, l, kind, r_w, r_l, kl):
    return simpo(w, l, kind, r_w, r_l) + KL_WEIGHT * kl


def tensor_contract(path):
    with safe_open(path, framework='pt', device='cpu') as f:
        return {key: (tuple(f.get_slice(key).get_shape()), f.get_slice(key).get_dtype()) for key in f.keys()}


def adapter_contract(model):
    result = {'lora_meta.scale': ((1,), 'F32')}
    for key, (_, _, ad) in model.lora_index.items():
        result[key + '.lora_a'] = (tuple(ad.A.shape), 'F16')
        result[key + '.lora_b'] = (tuple(ad.B.shape), 'F16')
    return result


def export_lora(model, path, reference):
    if adapter_contract(model) != tensor_contract(reference):
        raise ValueError('adapter differs from reference key/shape/dtype contract')
    for p in model.lora_parameters():
        if not bool(torch.isfinite(p).all()) or float(p.detach().abs().max()) > torch.finfo(torch.float16).max:
            raise ValueError('cannot export nonfinite or overflowing FP16 adapter')
    T.export_engine_lora(model, path)
    if tensor_contract(path) != tensor_contract(reference):
        raise ValueError('export differs from reference key/shape/dtype contract')
    return T.validate_engine_lora(path, model.cfg)


def export_stage(model, args, stage, metrics):
    filename = {'stage1': 'stage1_sft.safetensors', 'stage2': 'stage2_simpo.safetensors'}[stage]
    path = args.out_dir / filename
    contract = export_lora(model, path, args.reference)
    metrics[stage].update(checkpoint=str(path), export=contract)
    if stage == 'stage2':
        shutil.copyfile(path, args.out_dir / 'lora_v4_r16.safetensors')
        metrics['export'] = contract  # legacy summary key


def warm_start(model, path):
    if tensor_contract(path) != adapter_contract(model):
        raise ValueError('init LoRA differs from expected key/shape/dtype contract')
    with safe_open(path, framework='pt', device='cpu') as f:
        scale = f.get_tensor('lora_meta.scale').item()
        if not math.isfinite(scale):
            raise ValueError('nonfinite init LoRA scale')
        state = {}
        for key in model.lora_index:
            # Preserve the initial delta even if the source used a different alpha.
            state[key + '.A'] = f.get_tensor(key + '.lora_a').float()
            state[key + '.B'] = f.get_tensor(key + '.lora_b').float() * (scale / (ALPHA / RANK))
        if not all(torch.isfinite(x).all() for x in state.values()):
            raise ValueError('nonfinite init LoRA')
        model.load_lora_state(state)


def require_indexer_weights(src, cfg):
    needed = ('index_qk_proj.weight', 'q_layernorm.weight', 'k_layernorm.weight')
    missing = [key for i, kind in enumerate(cfg.layer_types) if kind == 'qsa'
               for name in needed if not src.has(key := f'{T.LM}layers.{i}.self_attn.indexer.{name}')]
    if missing:
        raise AssertionError(f'missing sparse QSA indexer weights: {missing}')


@dataclass(frozen=True)
class Sequence:
    ids: list[int]
    prompt_len: int


def sequence(prompt, completion, vocab):
    if not isinstance(prompt, list) or not isinstance(completion, list) or not prompt or not completion:
        raise ValueError('prompt_ids and response_ids must be nonempty lists')
    ids = prompt + completion
    if len(ids) > CONTEXT or any(type(i) is not int or not 0 <= i < vocab for i in ids):
        raise ValueError(f'invalid sequence of {len(ids)} tokens (context limit {CONTEXT})')
    return Sequence(ids, len(prompt))


def jsonl(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def load_examples(args, vocab):
    wrows, prows, rrows = (jsonl(p) for p in (args.winners, args.pairs, args.replay))
    if not wrows or not prows or not rrows:
        raise ValueError('both training stages require nonempty winners, pairs, and replay')
    if any(row.get('split') != 'train' for row in wrows + prows):
        raise ValueError('winner and pair rows must be train-only')
    if any(row.get('split', 'train') != 'train' for row in rrows):
        raise ValueError('replay with an explicit split must be train-only')
    if len(rrows) != REPLAY_SIZE:
        raise ValueError(f'expected {REPLAY_SIZE} replay rows, got {len(rrows)}')
    prows = select_pairs(prows)
    if not prows:
        raise ValueError('no eligible preference pairs after correctness-first filtering')
    winners = [sequence(r['prompt_ids'], r['response_ids'], vocab) for r in wrows]
    replay = [sequence(r['prompt_ids'], r['response_ids'], vocab) for r in rrows]
    pairs = []
    for r in prows:
        kind = r['pair_type']
        w, l = r['y_short'], r['y_long' if kind == 'correct_long' else 'y_wrong']
        counts = w['reasoning_tokens'], l['reasoning_tokens']
        length_margin(kind, *counts)
        pairs.append((sequence(r['prompt_ids'], w['response_ids'], vocab),
                      sequence(r['prompt_ids'], l['response_ids'], vocab), kind, *counts))
    return winners, pairs, replay


def logits(rows, weight):
    return (rows.to(weight.dtype) @ weight.t()).float()


def mean_logp_chunk(rows, targets, weight):
    return -F.cross_entropy(logits(rows, weight), targets, reduction='sum')


def kl_chunk(policy, base, weight):
    # The base branch is frozen; only policy receives gradients.
    return replay_kl(logits(base, weight), logits(policy, weight)) * len(policy)


class Scorer:
    def __init__(self, model, ple, weight, device):
        self.model, self.ple, self.weight, self.device = model, ple, weight, device

    def hidden(self, seq):
        ids = torch.tensor([seq.ids], device=self.device)
        lengths = torch.tensor([len(seq.ids)], device=self.device)
        emb = self.ple.embed([seq.ids], len(seq.ids), self.device)
        return self.model.forward_hidden(ids, lengths, emb)[0, seq.prompt_len - 1:-1], ids[0, seq.prompt_len:]

    def reduce_head(self, fn, a, b):
        sums = []
        for x, y in zip(a.split(HEAD_CHUNK), b.split(HEAD_CHUNK), strict=True):
            if torch.is_grad_enabled():
                value = checkpoint(fn, x, y, self.weight, use_reentrant=False, preserve_rng_state=False)
            else:
                value = fn(x, y, self.weight)
            sums.append(value)
        return torch.stack(sums).sum() / len(a)

    def logp(self, seq):
        hidden, targets = self.hidden(seq)
        return self.reduce_head(mean_logp_chunk, hidden, targets)

    def kl(self, seq):
        self.model.set_lora_enabled(False)
        try:
            with torch.no_grad():
                base, _ = self.hidden(seq)
        finally:
            self.model.set_lora_enabled(True)
        policy, _ = self.hidden(seq)
        return self.reduce_head(kl_chunk, policy, base)


def preflight(scoring, params, seed):
    rng = random.Random(seed)
    ids = [rng.randrange(scoring.model.cfg.vocab) for _ in range(MAX_NEW)]
    seq = Sequence(ids, MAX_NEW // 4)
    if not scoring.model.grad_checkpoint:
        raise AssertionError('preflight requires gradient checkpointing')
    scoring.ple.build_cache([ids])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    loss = -scoring.logp(seq)
    loss.backward()
    if not all(p.grad is not None for p in params):
        raise AssertionError('preflight did not reach all LoRA parameters')
    norm = torch.nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True)
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    if not bool(torch.isfinite(loss)) or float(norm) <= 0:
        raise AssertionError(f'preflight failed: loss={loss.item()}, grad_norm={norm.item()}')
    for p in params:
        p.grad = None
    metrics = dict(T=MAX_NEW, loss=loss.item(), grad_norm=norm.item(), seconds=seconds,
                   tok_s=MAX_NEW / seconds, peak_vram_gib=torch.cuda.max_memory_reserved() / 2**30,
                   peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
    print('preflight:', json.dumps(metrics), flush=True)
    return metrics


def backward_pair(scoring, pair, anchor, divisor):
    w_seq, l_seq, kind, rw, rl = pair
    # Keep at most one long trunk graph live. Compute the loser value without
    # grad, backprop through winner, then recompute loser with its exact VJP.
    with torch.no_grad():
        l = scoring.logp(l_seq)
    l = l.detach().requires_grad_()
    pref = simpo(scoring.logp(w_seq), l, kind, rw, rl)
    (pref / divisor).backward()
    scoring.logp(l_seq).backward(l.grad)
    kl = scoring.kl(anchor)
    (KL_WEIGHT * kl / divisor).backward()
    return pref.detach() + KL_WEIGHT * kl.detach()


def train_epoch(name, items, step, cost, opt, params, future_work=0):
    total_work = sum(map(cost, items))
    done_work = 0
    loss_sum = 0.0
    n = len(items)
    start = time.monotonic()
    for i in range(0, n, ACCUM):
        batch = items[i:i + ACCUM]
        opt.zero_grad(set_to_none=True)
        for item in batch:
            loss_sum += float(step(item, len(batch)).detach())
            done_work += cost(item)
        if not math.isfinite(loss_sum):
            raise RuntimeError(f'{name}: nonfinite loss at example {i + 1}')
        gn = torch.nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True)
        opt.step()
        done = i + len(batch)
        eta = (time.monotonic() - start) / done_work * (total_work - done_work + future_work)
        progress(eta, stage=name, completed=done, total=n, loss=loss_sum / done, grad_norm=float(gn))
    return dict(examples=n, updates=math.ceil(n / ACCUM), mean_loss=loss_sum / n, seconds=time.monotonic() - start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--winners', type=Path, default=ROOT / 'winners.jsonl')
    p.add_argument('--pairs', type=Path, default=ROOT / 'pairs.jsonl')
    p.add_argument('--replay', type=Path, required=True)
    p.add_argument('--init-lora', type=Path)
    p.add_argument('--reference', type=Path, default=ROOT / 'lora_r16.safetensors')
    p.add_argument('--model-dir', type=Path, help='local pinned-format oQ3e snapshot; otherwise download pinned revision')
    p.add_argument('--out-dir', type=Path, default=ROOT)
    p.add_argument('--seed', type=int, default=20260412)
    p.add_argument('--preflight-only', action='store_true')
    args = p.parse_args()
    started = time.monotonic()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA with BF16 support required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.model_dir is None:
        from huggingface_hub import snapshot_download
        args.model_dir = Path(snapshot_download(T.PINNED_REPO, revision=T.PINNED_REV,
                                                allow_patterns=['*.json', '*.safetensors']))
    device = torch.device('cuda')
    cfg = T.TrunkConfig(lora_rank=RANK, lora_scale=ALPHA / RANK)
    src = T.ShardedSource(args.model_dir)
    require_indexer_weights(src, cfg)
    model = T.build_trunk(src, cfg, device, with_lora=True, lora_seed=args.seed, log=lambda s: print(s, flush=True))
    if cfg.qsa_top_k != 512 or any(b.attn.indexer is None for b in model.layers if b.kind == 'qsa'):
        raise AssertionError('every QSA layer must have a top-512 sparse indexer')
    if adapter_contract(model) != tensor_contract(args.reference):
        raise ValueError('attached LoRA does not match the engine reference')
    if args.init_lora is not None:
        warm_start(model, args.init_lora)
    model.grad_checkpoint = True
    model.train()
    params = model.lora_parameters()
    scoring = Scorer(model, T.load_ple_table(src, cfg), model.head_weight(), device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / 'train_summary.json'
    metrics = dict(status='preflight_ok', preflight=preflight(scoring, params, args.seed),
                   lr=LR, kl_weight=KL_WEIGHT, grad_accum=ACCUM, clip=CLIP, rank=RANK, alpha=ALPHA)
    write_json(summary_path, metrics)
    if args.preflight_only:
        return

    winners, pairs, replay = load_examples(args, cfg.vocab)
    scoring.ple.build_cache([s.ids for s in winners + replay] + [s.ids for p in pairs for s in p[:2]])
    rng = random.Random(args.seed)
    sft = winners + replay
    rng.shuffle(sft)
    rng.shuffle(pairs)
    rng.shuffle(replay)
    preference = list(zip(pairs, itertools.cycle(replay)))
    opt = torch.optim.AdamW(params, lr=LR)

    def sft_step(seq, divisor):
        loss = -scoring.logp(seq)
        (loss / divisor).backward()
        return loss

    def pref_work(item):
        w, l = item[0][:2]
        r = item[1]
        # Rough forward+backward-token proxy (extra no-grad loser/base forwards).
        return len(w.ids) + 1.5 * (len(l.ids) + len(r.ids))

    metrics['stage1'] = train_epoch('winner_sft', sft, sft_step, lambda s: len(s.ids), opt, params,
                                    future_work=sum(map(pref_work, preference)))
    export_stage(model, args, 'stage1', metrics)
    metrics.update(status='stage1_done', n_winners=len(winners), n_pairs=len(pairs), n_replay=len(replay),
                   n_pairs_wrong=sum(p[2] == 'wrong' for p in pairs))
    write_json(summary_path, metrics)
    metrics['stage2'] = train_epoch('simpo_replay_kl', preference, lambda item, d: backward_pair(scoring, *item, d),
                                    pref_work, opt, params)
    export_stage(model, args, 'stage2', metrics)
    metrics.update(status='done', total_wall_s=time.monotonic() - started)
    write_json(summary_path, metrics)


if __name__ == '__main__':
    main()
