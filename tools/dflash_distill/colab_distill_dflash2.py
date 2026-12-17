#!/usr/bin/env python3
"""On-policy Q4_g64-QAT distillation trainer for DFlash2DraftModel on Colab GPU."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from dflash2_torch import (
    BLOCK_SIZE,
    SELECTOR_TOP_K,
    DFlash2DraftModel,
    TraceSeq,
    evaluate_dflash_on_traces,
    load_embed_lm_pack,
    load_q4dt,
)


def fake_quant_q4_g64_ste(w: torch.Tensor) -> torch.Tensor:
    """Runtime affine Q4_g64: round BF16 source, scale and bias before coding."""
    assert w.shape[-1] % 64 == 0, f"K={w.shape[-1]} not divisible by 64"
    with torch.no_grad():
        src = w.to(torch.bfloat16).float().reshape(-1, 64)
        mn = src.amin(dim=-1, keepdim=True)
        mx = src.amax(dim=-1, keepdim=True)
        sc = ((mx - mn) / 15.0).bfloat16().float()
        bias = mn.bfloat16().float()
        inv = torch.where(sc > 0.0, sc.reciprocal(), 0.0)
        q = torch.round((src - bias) * inv).clamp(0.0, 15.0)
        wq = (q * sc + bias).reshape(w.shape)
    if not torch.is_grad_enabled() or not w.requires_grad:
        return wq
    wf = w.float()
    return wq + (wf - wf.detach())


class QatLinearWrapper:
    """Temporarily replaces Linear weights with STE Q4_g64 views during a forward pass."""

    def __init__(self, model: DFlash2DraftModel, enabled: bool = True):
        self.model = model
        self.enabled = enabled
        self.linears: List[nn.Linear] = []
        for m in model.modules():
            if isinstance(m, nn.Linear):
                self.linears.append(m)

    def apply_forward(self, fn):
        if not self.enabled:
            return fn()
        saved_w = [lin.weight for lin in self.linears]
        prev_qat_cb = self.model.candidate_selector.qat_codebooks
        try:
            for lin in self.linears:
                lin._parameters["weight"] = fake_quant_q4_g64_ste(lin._parameters["weight"])
            self.model.candidate_selector.qat_codebooks = True
            return fn()
        finally:
            for lin, w in zip(self.linears, saved_w):
                lin._parameters["weight"] = w
            self.model.candidate_selector.qat_codebooks = prev_qat_cb


@torch.no_grad()
def evaluate_q4_runtime(
    model: DFlash2DraftModel,
    seqs: List[TraceSeq],
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    device: torch.device,
    stride: int = 2,
    batch_anchors: int = 64,
    quantize_eval: bool = True,
    max_batches_per_seq: int | None = None,
) -> Dict[str, object]:
    """Evaluate with the same compute dtype as training, optionally with runtime QAT."""
    qat = QatLinearWrapper(model, enabled=quantize_eval)
    with torch.amp.autocast(device.type, dtype=embed_weight.dtype, enabled=(embed_weight.dtype != torch.float32)):
        return qat.apply_forward(lambda: evaluate_dflash_on_traces(
            model, seqs, embed_weight, lm_head_weight, device, stride, batch_anchors,
            max_batches_per_seq=max_batches_per_seq,
        ))


def build_pos_weights(K: int, gamma: float, device: torch.device) -> torch.Tensor:
    w = torch.tensor([gamma**k for k in range(K)], dtype=torch.float32, device=device)
    return w / w.mean()


@torch.no_grad()
def first_mismatch_weights(logits, targets, valid, pos_weights, boost=2.0):
    """Boost only the first valid raw greedy miss; valid positions average one."""
    weights = pos_weights.unsqueeze(0) * valid
    if boost != 1.0:
        mismatch = logits.detach().argmax(dim=-1).ne(targets) & valid
        first = mismatch & (mismatch.cumsum(dim=-1) == 1)
        weights = weights * (1.0 + (boost - 1.0) * first)
    return weights * (valid.sum(dim=-1, keepdim=True) / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12))


def compute_step_loss(
    model: DFlash2DraftModel,
    seq: TraceSeq,
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    pos_weights: torch.Tensor,
    device: torch.device,
    batch_anchors: int = 32,
    kd_temp: float = 1.5,
    ce_weight: float = 0.65,
    kd_weight: float = 0.35,
    sel_weight: float = 0.35,
    rng: random.Random | None = None,
    first_mismatch_boost: float = 2.0,
    smoke_full_batch: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    K = BLOCK_SIZE - 1
    L = seq.prompt_len + seq.gen_len
    max_anchor = L - 2  # at least 1 target token (p+1 < L)
    if max_anchor < seq.prompt_len:
        zero = torch.zeros((), device=device, requires_grad=True)
        return zero, {"ce": 0.0, "kd": 0.0, "sel": 0.0}

    all_anchors = list(range(seq.prompt_len, max_anchor + 1))
    if smoke_full_batch:
        anchors = all_anchors[-batch_anchors:]
        anchors += [anchors[-1]] * (batch_anchors - len(anchors))
    elif len(all_anchors) > batch_anchors:
        # Depth-stratified sampling across 3 terciles (early / mid / late generation depth)
        r_pick = rng if rng is not None else random
        n_all = len(all_anchors)
        t1 = n_all // 3
        t2 = (2 * n_all) // 3
        buckets = [all_anchors[:t1], all_anchors[t1:t2], all_anchors[t2:]]
        anchors = []
        rem = batch_anchors
        for bi, b in enumerate(buckets):
            want = rem // (len(buckets) - bi)
            take = min(len(b), want)
            if take > 0:
                anchors.extend(r_pick.sample(b, take))
            rem -= take
        if rem > 0:
            picked = set(anchors)
            pool = [a for a in all_anchors if a not in picked]
            anchors.extend(r_pick.sample(pool, min(len(pool), rem)))
        anchors.sort()
    else:
        anchors = all_anchors

    ctx_h = seq.dequant_ctx_hid(device=device, dtype=embed_weight.dtype)
    ctx_kv = model.build_context_kv(ctx_h)

    toks_t = torch.from_numpy(seq.tokens).to(device=device, dtype=torch.long)
    ap = torch.tensor(anchors, dtype=torch.long, device=device)
    at = toks_t[ap]

    final_h, sel_h = model.forward_blocks(at, ap, ctx_kv, embed_weight, block_size=BLOCK_SIZE)
    logits = F.linear(final_h, lm_head_weight)  # [B, K, V]

    B = ap.shape[0]
    offs = torch.arange(1, K + 1, device=device).unsqueeze(0)  # [1, K]
    tgt_pos = ap.unsqueeze(1) + offs                           # [B, K]
    valid = tgt_pos < L                                        # [B, K]
    tgt_pos_safe = tgt_pos.clamp(max=L - 1)
    tgt_tok = toks_t[tgt_pos_safe]                             # [B, K]
    gen_idx = (tgt_pos_safe - seq.prompt_len).clamp(min=0, max=seq.gen_len - 1)  # [B, K]

    pw = first_mismatch_weights(logits, tgt_tok, valid, pos_weights, first_mismatch_boost)
    pw_sum = pw.sum().clamp(min=1e-6)

    # 1. Exact full-vocab CE loss against on-policy target token
    logits_f = logits.float()
    ce_per = F.cross_entropy(
        logits_f.view(B * K, -1),
        tgt_tok.view(B * K),
        reduction="none",
    ).view(B, K)
    loss_ce = (ce_per * pw).sum() / pw_sum

    # 2. Teacher top-16 KL distillation loss
    t16_ids = torch.from_numpy(seq.top16_ids).to(device=device, dtype=torch.long)[gen_idx]          # [B, K, 16]
    t16_lgt = torch.from_numpy(seq.top16_logits_f16).to(device=device, dtype=torch.float32)[gen_idx]  # [B, K, 16]
    s16_lgt = logits_f.gather(2, t16_ids)  # [B, K, 16]
    p_teach = F.softmax(t16_lgt / kd_temp, dim=-1)
    log_p_teach = F.log_softmax(t16_lgt / kd_temp, dim=-1)
    log_p_stud = F.log_softmax(s16_lgt / kd_temp, dim=-1)
    kl_per = (p_teach * (log_p_teach - log_p_stud)).sum(dim=-1) * (kd_temp * kd_temp)
    loss_kd = (kl_per * pw).sum() / pw_sum

    # 3. Candidate selector residual reranking loss over student top-16 (ensuring GT is present)
    with torch.no_grad():
        top_vals, top_ids = torch.topk(logits_f.detach(), k=SELECTOR_TOP_K, dim=-1)  # [B, K, 16]
        in_top = (top_ids == tgt_tok.unsqueeze(-1)).any(dim=-1)                      # [B, K]
        gt_val = logits_f.detach().gather(2, tgt_tok.unsqueeze(-1)).squeeze(-1)      # [B, K]
        cand_ids = top_ids.clone()
        cand_vals = top_vals.clone()
        miss = ~in_top
        cand_ids[:, :, -1] = torch.where(miss, tgt_tok, cand_ids[:, :, -1])
        cand_vals[:, :, -1] = torch.where(miss, gt_val, cand_vals[:, :, -1])
        gt_slot = (cand_ids == tgt_tok.unsqueeze(-1)).long().argmax(dim=-1)          # [B, K]

        # Teacher-forced predecessor token for step k: tokens[p + k]
        prev_pos = (ap.unsqueeze(1) + torch.arange(K, device=device).unsqueeze(0)).clamp(max=L - 1)
        prev_toks = toks_t[prev_pos]  # [B, K]

    edge = model.candidate_selector.edge_scores(prev_toks, sel_h, cand_ids)  # [B, K, 16]
    with torch.amp.autocast(device.type, enabled=False):
        sel_scores = cand_vals.float() + edge.float()
        sel_per = F.cross_entropy(
            sel_scores.view(B * K, SELECTOR_TOP_K),
            gt_slot.view(B * K),
            reduction="none",
        ).view(B, K)
    loss_sel = (sel_per * pw).sum() / pw_sum

    total = ce_weight * loss_ce + kd_weight * loss_kd + sel_weight * loss_sel
    return total, {
        "ce": float(loss_ce.item()),
        "kd": float(loss_kd.item()),
        "sel": float(loss_sel.item()),
    }


GIB = 2**30
T4_RESERVED_LIMIT = 12 * GIB
V3_R2_VAL_COUNT = 60


@dataclass(frozen=True)
class ComputeProfile:
    dtype: torch.dtype
    batch_anchors: int
    grad_accum: int
    low_memory_cuda: bool


def compute_profile(device: torch.device) -> ComputeProfile:
    low_memory_cuda = False
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        low_memory_cuda = (p.major < 8 or p.total_memory < 20 * GIB
                           or not torch.cuda.is_bf16_supported(including_emulation=False))
    # Turing T4 (SM 7.5) lacks native BF16 and Qwen4 hidden states exceed FP16 max (65504),
    # so run T4 in exact IEEE-754 FP32 with batch_anchors=4, grad_accum=4 (~9.3 GiB peak VRAM).
    return ComputeProfile(torch.float32 if low_memory_cuda else torch.bfloat16,
                          4 if low_memory_cuda else 32,
                          4 if low_memory_cuda else 2,
                          low_memory_cuda)


def prompt_prefixes(seq_id: str):
    # Q4DT stores the prompt id in seq_id. Accept delimited variant suffixes,
    # not arbitrary string prefixes (e.g. train_1 must not match train_10).
    yield seq_id
    for m in reversed(list(re.finditer(r"[-_:/@.#|]", seq_id))):
        if m.start():
            yield seq_id[:m.start()]


def prompt_id(seq_id: str) -> str:
    # Recognize sibling variants (prompt:short vs prompt:long) without
    # collapsing distinct prompts which happen to share an underscore prefix.
    return re.split(r"[:/@.#|]|__|[-_](?=(?:short|long)(?:[-_\d]|$))", seq_id, maxsplit=1)[0]


def merge_trace_replacements(base: List[TraceSeq], replacements: List[TraceSeq]) -> Tuple[List[TraceSeq], int]:
    base_by_id = {s.seq_id: i for i, s in enumerate(base)}
    if len(base_by_id) != len(base):
        raise ValueError("duplicate sequence IDs in base traces")
    val_before = [s for s in base if s.split_val == 1]
    if len(val_before) != V3_R2_VAL_COUNT:
        raise ValueError(f"expected {V3_R2_VAL_COUNT} v3_r2 validation sequences, got {len(val_before)}")

    families = {}
    for i, seq in enumerate(base):
        families.setdefault(prompt_id(seq.seq_id), []).append(i)
    merged = base.copy()
    replaced = set()
    for seq in replacements:
        if seq.split_val != 0:
            continue
        idx = next((base_by_id[p] for p in prompt_prefixes(seq.seq_id) if p in base_by_id), None)
        if idx is None:
            # Also accept a replacement named by the prompt ID when the base
            # trace carries a variant suffix.
            matches = [i for sid, i in base_by_id.items() if seq.seq_id in prompt_prefixes(sid)]
            if not matches:
                matches = families.get(prompt_id(seq.seq_id), [])
            if len(matches) > 1:
                raise ValueError(f"ambiguous prompt ID in replacement: {seq.seq_id}")
            idx = matches[0] if matches else None
        if idx is None or base[idx].split_val != 0:
            continue
        if idx in replaced:
            raise ValueError(f"multiple replacements for {base[idx].seq_id}")
        if seq.gen_len < BLOCK_SIZE:
            raise ValueError(f"replacement is too short to train: {seq.seq_id}")
        merged[idx] = seq
        replaced.add(idx)

    val_after = [s for s in merged if s.split_val == 1]
    if ([s.seq_id for s in val_after] != [s.seq_id for s in val_before]
            or any(a is not b for a, b in zip(val_before, val_after))):
        raise AssertionError("v3_r2 validation sequences changed during trace replacement")
    return merged, len(replaced)


@torch.no_grad()
def finish_optimizer_step(model, optimizer, scaler, init_params, ema_params,
                          anchor_wd, codebook_anchor_wd, ema_decay, next_step):
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    exp_prefixes = tuple(f"layers.{i}." for i in getattr(model, "expanded_layer_indices", ()))
    for name, p in model.named_parameters():
        if p.grad is not None:
            if exp_prefixes and name.startswith(exp_prefixes):
                wd = 0.0  # Do not pull newly inserted identity-residual layers back to zero.
            else:
                wd = codebook_anchor_wd if "codebook" in name else anchor_wd
            if wd > 0.0:
                ref = init_params[name]
                if ref.device != p.device:
                    ref = ref.to(p.device, non_blocking=True)
                p.grad.add_(p.detach() - ref, alpha=wd)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled())
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    if scaler.get_scale() < old_scale:
        return False  # GradScaler skipped Adam; do not advance EMA or the LR schedule.
    if ema_params is not None:
        decay = min(ema_decay, (1.0 + next_step) / (10.0 + next_step))
        for name, p in model.named_parameters():
            if name in ema_params:
                ema_t = ema_params[name]
                src = p.detach() if ema_t.device == p.device else p.detach().to(ema_t.device)
                ema_t.mul_(decay).add_(src, alpha=1.0 - decay)
    return True


@torch.no_grad()
def make_eval_copy(model, device, dtype: torch.dtype = torch.bfloat16):
    # Stage reduced weights on CPU rather than first duplicating the FP32 model
    # on CUDA. Frozen codebooks are shared read-only with the training model.
    memo = {id(p): nn.Parameter(p.detach().to(device="cpu", dtype=dtype, copy=True),
                                 requires_grad=False) if p.requires_grad else p
            for p in model.parameters()}
    memo.update({id(b): b.detach().to(device="cpu", copy=True) for b in model.buffers()})
    return copy.deepcopy(model, memo).to(device=device).eval()


@contextmanager
def sample_nvml_peak(device):
    """Poll device-wide NVML usage via nvidia-smi, without a Python NVML dependency."""
    peak = [None]
    uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    index = torch.cuda.current_device() if device.index is None else device.index
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu_id = (f"GPU-{str(uuid).removeprefix('GPU-')}" if uuid else
              visible.split(",")[index].strip() if visible else str(index))
    cmd = ["nvidia-smi", "-i", gpu_id, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    probe_errors = (subprocess.SubprocessError, OSError, ValueError)

    def sample():
        used = int(subprocess.check_output(cmd, text=True, timeout=2).strip()) * 2**20
        peak[0] = max(peak[0] or 0, used)

    try:
        sample()
    except probe_errors as exc:
        print(f"[smoke] NVML unavailable: {exc}", flush=True)
        yield peak
        return
    stop = threading.Event()
    errors = []

    def poll():
        try:
            while not stop.wait(0.1):
                sample()
        except probe_errors as exc:
            errors.append(exc)

    worker = threading.Thread(target=poll, daemon=True)
    worker.start()
    try:
        yield peak
    finally:
        stop.set()
        worker.join()
    if errors:
        raise RuntimeError("NVML failed during the memory smoke gate") from errors[0]
    try:
        sample()
    except probe_errors as exc:
        raise RuntimeError("NVML failed at the end of the memory smoke gate") from exc


def smoke_gate(model, optimizer, scaler, init_params, train_seqs, val_seqs,
               step_loss, eval_copy, finish_step, device, grad_accum, reserved_limit=None,
               eval_dtype: torch.dtype = torch.bfloat16):
    """Exercise the longest traces with real Adam state live during evaluation."""
    length = lambda s: s.prompt_len + s.gen_len
    longest_train = max(train_seqs, key=length)
    longest_eval = max((*train_seqs, *val_seqs), key=length)
    print(f"[smoke] train={longest_train.seq_id}:{length(longest_train)} "
          f"eval={longest_eval.seq_id}:{length(longest_eval)}", flush=True)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    draft = None
    try:
        with sample_nvml_peak(device) as nvml_peak:
            for _ in range(8):
                for _ in range(grad_accum):
                    loss, _ = step_loss(longest_train)
                    if not torch.isfinite(loss).item():
                        raise RuntimeError("non-finite worst-length forward loss")
                    scaler.scale(loss / grad_accum).backward()
                    del loss
                if finish_step(None, 1):
                    break
            else:
                raise RuntimeError("GradScaler could not complete a worst-length Adam step")
            draft = make_eval_copy(model, device, dtype=eval_dtype)
            eval_copy(draft, [longest_eval], stride=1, max_batches_per_seq=1)
            torch.cuda.synchronize(device)
        reserved = torch.cuda.max_memory_reserved(device)
        nvml_log = f"{nvml_peak[0]/GIB:.2f} GiB" if nvml_peak[0] is not None else "unavailable"
        print(f"[smoke] peak reserved={reserved/GIB:.2f} GiB, NVML={nvml_log}", flush=True)
        if reserved_limit is not None and max(reserved, nvml_peak[0] or 0) > reserved_limit:
            raise RuntimeError(f"worst-length memory smoke gate exceeded {reserved_limit/GIB:.1f} GiB")
    finally:
        # Do not train on the smoke batch or retain its Adam moments.
        del draft
        optimizer.zero_grad(set_to_none=True)
        optimizer.state.clear()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in init_params:
                    p.copy_(init_params[name])
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True, nargs="+", help="One or more Q4DT v1 trace files")
    ap.add_argument("--replace-traces", nargs="+", default=[], help="Q4DT train replacements for v3_r2")
    ap.add_argument("--init-weights", required=True, help="Pretrained DFlash2 model.safetensors")
    ap.add_argument("--embed-lm", required=True, help="embed_lm_pack.safetensors")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-layers", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--passes-per-epoch", type=int, default=1)
    ap.add_argument("--batch-anchors", type=int, help="default: 32, or 8 in T4 mode")
    ap.add_argument("--grad-accum", type=int, help="default: 2")
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--codebook-lr-mult", type=float, default=0.2)
    ap.add_argument("--min-lr", type=float, default=4e-6)
    ap.add_argument("--warmup-frac", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--anchor-wd", type=float, default=0.005)
    ap.add_argument("--codebook-anchor-wd", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--pos-gamma", type=float, default=0.85)
    ap.add_argument("--kd-temp", type=float, default=1.5)
    ap.add_argument("--ce-weight", type=float, default=0.65)
    ap.add_argument("--kd-weight", type=float, default=0.35)
    ap.add_argument("--sel-weight", type=float, default=0.35)
    ap.add_argument("--first-mismatch-boost", type=float, default=2.0, help="1 disables the mismatch boost")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--eval-stride", type=int, default=2)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--no-qat", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-gain", type=float, default=0.05)
    ap.add_argument("--time-budget-s", type=float, default=4800.0)
    args = ap.parse_args()
    if not math.isfinite(args.first_mismatch_boost) or args.first_mismatch_boost < 1:
        ap.error("--first-mismatch-boost must be finite and >= 1")
    positive = (args.epochs, args.passes_per_epoch, args.eval_every, args.eval_stride, args.patience)
    if min(*positive, *(v for v in (args.batch_anchors, args.grad_accum) if v is not None)) < 1:
        ap.error("epochs, passes, batch size, accumulation and eval intervals must be positive")

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        # The attention and selector FP32 islands should not use TF32 matmuls.
        torch.set_float32_matmul_precision("highest")

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    profile = compute_profile(device)
    dtype = profile.dtype
    if args.batch_anchors is None:
        args.batch_anchors = profile.batch_anchors
    if args.grad_accum is None:
        args.grad_accum = profile.grad_accum
    print(f"[dflash_distill] device={device} dtype={dtype} qat={not args.no_qat} "
          f"T4_mode={profile.low_memory_cuda} batch={args.batch_anchors} accum={args.grad_accum}", flush=True)

    seqs: List[TraceSeq] = []
    for tp in args.traces:
        part = load_q4dt(tp)
        print(f"[dflash_distill] loaded {tp}: {len(part)} seqs", flush=True)
        seqs.extend(part)
        del part

    n_replaced = 0
    if args.replace_traces:
        replacements = [s for path in args.replace_traces for s in load_q4dt(path)]
        seqs, n_replaced = merge_trace_replacements(seqs, replacements)
        print(f"[dflash_distill] replaced {n_replaced} train sequences; "
              f"all {V3_R2_VAL_COUNT} v3_r2 validation sequences unchanged", flush=True)
        del replacements
    train_seqs = [s for s in seqs if s.split_val == 0 and s.gen_len >= BLOCK_SIZE]
    val_seqs = [s for s in seqs if s.split_val == 1]
    if not train_seqs or not val_seqs or any(s.gen_len < BLOCK_SIZE for s in val_seqs):
        raise RuntimeError("need nonempty train and validation splits with usable validation traces")
    print(
        f"[dflash_distill] train={len(train_seqs)} ({sum(s.gen_len for s in train_seqs)} gen toks) "
        f"val={len(val_seqs)} ({sum(s.gen_len for s in val_seqs)} gen toks)",
        flush=True,
    )

    embed_w, lm_w = load_embed_lm_pack(args.embed_lm, device=device, dtype=dtype)
    print(f"[dflash_distill] loaded frozen embed {tuple(embed_w.shape)} & lm_head {tuple(lm_w.shape)}", flush=True)

    # Keep FP32 master weights (and FP32 RoPE frequencies), including on T4.
    model = DFlash2DraftModel(num_layers=args.num_layers).to(dtype=torch.float32)
    model.load_from_safetensors(args.init_weights, device=torch.device("cpu"))
    print(f"[dflash_distill] initialized {args.num_layers}-layer DFlash2DraftModel from {args.init_weights}", flush=True)
    model.to(device=device)
    if profile.low_memory_cuda:
        model.candidate_selector.predecessor_codebook.requires_grad_(False)
        model.candidate_selector.successor_codebook.requires_grad_(False)
    # On low-VRAM GPUs (e.g. 15 GiB T4), keep init_params and ema_params on CPU to save ~2.5-3.0 GiB VRAM.
    aux_dev = torch.device("cpu") if profile.low_memory_cuda else device
    init_params = {k: v.detach().to(device=aux_dev, copy=True) for k, v in model.named_parameters() if v.requires_grad}
    ema_params = {k: v.clone() for k, v in init_params.items()}

    # Parameter groups: lower LR on huge 248320x256 codebooks
    cb_params = []
    trunk_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "codebook" in name:
            cb_params.append(p)
        else:
            trunk_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": cb_params, "lr": args.lr * args.codebook_lr_mult, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        eps=1e-8,
        foreach=False if profile.low_memory_cuda else None,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16), init_scale=1024.0)

    steps_per_epoch = math.ceil((len(train_seqs) * args.passes_per_epoch) / args.grad_accum)
    total_opt_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = max(1, int(total_opt_steps * args.warmup_frac))

    def set_lr(step: int) -> float:
        if step < warmup_steps:
            scale = float(step + 1) / float(warmup_steps)
        else:
            prog = (step - warmup_steps + 1) / max(1, total_opt_steps - warmup_steps)
            scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        lr_cur = args.min_lr + (args.lr - args.min_lr) * scale
        optimizer.param_groups[0]["lr"] = lr_cur
        optimizer.param_groups[1]["lr"] = lr_cur * args.codebook_lr_mult
        return lr_cur

    pos_weights = build_pos_weights(BLOCK_SIZE - 1, args.pos_gamma, device)
    qat_wrap = QatLinearWrapper(model, enabled=not args.no_qat)
    rng = random.Random(args.seed + 1337)

    def step_loss(seq, rng, *, smoke_full_batch=False):
        with torch.amp.autocast(device.type, dtype=dtype, enabled=(dtype != torch.float32)):
            return qat_wrap.apply_forward(lambda: compute_step_loss(
                model, seq, embed_w, lm_w, pos_weights, device,
                batch_anchors=args.batch_anchors, kd_temp=args.kd_temp, ce_weight=args.ce_weight,
                kd_weight=args.kd_weight, sel_weight=args.sel_weight, rng=rng,
                first_mismatch_boost=args.first_mismatch_boost, smoke_full_batch=smoke_full_batch,
            ))

    def eval_copy(draft, seqs, *, stride=args.eval_stride, **kwargs):
        return evaluate_q4_runtime(draft, seqs, embed_w, lm_w, device, stride=stride,
                                   batch_anchors=args.batch_anchors, **kwargs)

    def finish_step(ema, next_step):
        return finish_optimizer_step(model, optimizer, scaler, init_params, ema,
                                     args.anchor_wd, args.codebook_anchor_wd, args.ema_decay, next_step)

    t_train_start = time.monotonic()
    if device.type == "cuda":
        try:
            lim_t4 = int(13.5 * GIB) if args.num_layers > 5 else T4_RESERVED_LIMIT
            smoke_gate(model, optimizer, scaler, init_params, train_seqs, val_seqs,
                       lambda seq: step_loss(seq, None, smoke_full_batch=True),
                       eval_copy, finish_step, device, args.grad_accum,
                       reserved_limit=lim_t4 if profile.low_memory_cuda else None,
                       eval_dtype=dtype)
        except RuntimeError as exc:
            raise SystemExit(f"[smoke FAILED] {exc}") from None

    val_prose = [s for s in val_seqs if str(s.seq_id).startswith("v5_")]
    val_r2 = [s for s in val_seqs if not str(s.seq_id).startswith("v5_")]
    t0 = time.monotonic()
    eval_model = make_eval_copy(model, device, dtype=dtype)
    base_unquantized = eval_copy(eval_model, val_seqs, quantize_eval=False)
    base_q4 = eval_copy(eval_model, val_seqs)
    if val_prose and val_r2:
        b_r2 = eval_copy(eval_model, val_r2)
        b_pr = eval_copy(eval_model, val_prose)
        print(f"[step 0 split] r2_val({len(val_r2)}): R_sel={b_r2['R_sel']:.4f} | prose_val({len(val_prose)}): R_sel={b_pr['R_sel']:.4f}", flush=True)
    del eval_model
    print(
        f"[step 0] {dtype}: R_raw={base_unquantized['R_raw']:.4f} R_sel={base_unquantized['R_sel']:.4f} | "
        f"Q4_g64+Q8: R_raw={base_q4['R_raw']:.4f} R_sel={base_q4['R_sel']:.4f} "
        f"surv_sel={[round(x, 3) for x in base_q4['surv_sel']]} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )

    best_r = float(base_q4["R_sel"])
    best_metrics = base_q4
    best_source = "step0_init"
    best_sd_bf16: Dict[str, torch.Tensor] | None = None
    no_improve_evals = 0
    history = [{"epoch": 0, "base_unquantized": base_unquantized, "base_q4": base_q4}]

    opt_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        order: List[TraceSeq] = []
        for _ in range(args.passes_per_epoch):
            idxs = list(range(len(train_seqs)))
            rng.shuffle(idxs)
            order.extend(train_seqs[i] for i in idxs)

        ep_ce = ep_kd = ep_sel = 0.0
        ep_n = 0
        optimizer.zero_grad(set_to_none=True)
        t_ep = time.time()

        time_up = False
        lr_cur = set_lr(opt_step)
        for i, seq in enumerate(order):
            if time.monotonic() - t_train_start >= args.time_budget_s:
                time_up = True
                optimizer.zero_grad(set_to_none=True)
                break
            loss, stats = step_loss(seq, rng)
            group_size = min(args.grad_accum, len(order) - (i // args.grad_accum) * args.grad_accum)
            scaler.scale(loss / group_size).backward()
            del loss
            ep_ce += stats["ce"]
            ep_kd += stats["kd"]
            ep_sel += stats["sel"]
            ep_n += 1

            is_step = ((i + 1) % args.grad_accum == 0) or (i + 1 == len(order))
            if is_step:
                lr_cur = set_lr(opt_step)
                if finish_step(ema_params, opt_step + 1):
                    opt_step += 1

        if time_up or time.monotonic() - t_train_start >= args.time_budget_s:
            print(f"[time budget] stopping in epoch {epoch}; exporting last validated best", flush=True)
            break
        print(
            f"[epoch {epoch:02d}/{args.epochs}] step={opt_step}/{total_opt_steps} lr={lr_cur:.2e} "
            f"ce={ep_ce/max(1,ep_n):.4f} kd={ep_kd/max(1,ep_n):.4f} sel={ep_sel/max(1,ep_n):.4f} "
            f"({time.time()-t_ep:.1f}s)",
            flush=True,
        )

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            t_ev = time.time()
            # Evaluate live weights (Q4_g64+Q8)
            with torch.no_grad():
                eval_model = make_eval_copy(model, device, dtype=dtype)
                m_live = eval_copy(eval_model, val_seqs)
                # Evaluate EMA weights (Q4_g64+Q8), leaving shared frozen codebooks alone.
                for name, p in eval_model.named_parameters():
                    if name in ema_params:
                        p.copy_(ema_params[name])
                m_ema = eval_copy(eval_model, val_seqs)
                if val_prose and val_r2:
                    e_r2 = eval_copy(eval_model, val_r2)
                    e_pr = eval_copy(eval_model, val_prose)
                    print(f"  [val ep {epoch:02d} split EMA] r2_val: R_sel={e_r2['R_sel']:.4f} | prose_val: R_sel={e_pr['R_sel']:.4f}", flush=True)
                del eval_model
                if device.type == "mps":
                    torch.mps.empty_cache()

            print(
                f"  [val ep {epoch:02d}] LIVE Q4: R_raw={m_live['R_raw']:.4f} R_sel={m_live['R_sel']:.4f} | "
                f"EMA Q4: R_raw={m_ema['R_raw']:.4f} R_sel={m_ema['R_sel']:.4f} "
                f"surv_sel={[round(x, 3) for x in m_ema['surv_sel']]} ({time.time()-t_ev:.1f}s)",
                flush=True,
            )
            history.append({"epoch": epoch, "live_q4": m_live, "ema_q4": m_ema})

            cand_r, cand_m, cand_src = (
                (float(m_ema["R_sel"]), m_ema, f"epoch{epoch}_ema")
                if float(m_ema["R_sel"]) >= float(m_live["R_sel"])
                else (float(m_live["R_sel"]), m_live, f"epoch{epoch}_live")
            )
            if cand_r > best_r + 1e-4:
                best_r = cand_r
                best_metrics = cand_m
                best_source = cand_src
                no_improve_evals = 0
                best_sd_bf16 = model.export_state_dict_bf16()
                if "ema" in cand_src:
                    for k, v in ema_params.items():
                        best_sd_bf16[k] = v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
                print(
                    f"  [NEW BEST] {best_source}: R_sel={best_r:.4f} "
                    f"(+{best_r - float(base_q4['R_sel']):.4f} vs step0)",
                    flush=True,
                )
            else:
                no_improve_evals += 1
                if no_improve_evals >= args.patience:
                    print(f"  [early stop] no val improvement for {args.patience} evals", flush=True)
                    break

        if time.monotonic() - t_train_start >= args.time_budget_s:
            print(f"[time budget] reached {args.time_budget_s:.0f}s after epoch {epoch}; stopping cleanly", flush=True)
            break

    gain = best_r - float(base_q4["R_sel"])
    exported = False
    model_sha256 = None
    model_bytes = 0
    out_weights = os.path.join(args.out_dir, "model.safetensors")
    if best_sd_bf16 is not None and gain >= args.min_gain:
        save_file(best_sd_bf16, out_weights)
        h = hashlib.sha256()
        with open(out_weights, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        model_sha256 = h.hexdigest()
        model_bytes = os.path.getsize(out_weights)
        exported = True
        print(f"[EXPORT OK] wrote {out_weights} ({model_bytes} B, sha256={model_sha256[:16]}..., {best_source}, gain=+{gain:.4f})", flush=True)
    else:
        print(
            f"[EXPORT SKIPPED] gain={gain:+.4f} < min_gain={args.min_gain:.4f} (best_source={best_source})",
            flush=True,
        )

    # Compute conditional M=12 kill-gate extrapolation from empirical survival tail
    surv = best_metrics["surv_sel"]
    tail_ratio = (surv[6] / max(1e-6, surv[5])) if len(surv) >= 7 else 0.0
    r12_extrap = best_r + sum(surv[6] * (tail_ratio**j) for j in range(1, 5))

    summary = {
        "exported": exported,
        "model_sha256": model_sha256,
        "model_bytes": model_bytes,
        "best_source": best_source,
        "base_unquantized": base_unquantized,
        "compute_dtype": str(dtype),
        "replaced_train_sequences": n_replaced,
        "base_q4": base_q4,
        "best_q4": best_metrics,
        "gain_r_sel_q4": gain,
        "r12_geometric_extrap": r12_extrap,
        "m12_kill_gate_pass": r12_extrap >= 7.2,
        "elapsed_sec": time.monotonic() - t_train_start,
        "args": vars(args),
        "history": history,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[DONE] base_R={base_q4['R_sel']:.4f} -> best_R={best_r:.4f} (gain={gain:+.4f}), "
        f"R12_extrap={r12_extrap:.3f} (gate>=7.2: {r12_extrap >= 7.2}), elapsed={time.monotonic()-t_train_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
