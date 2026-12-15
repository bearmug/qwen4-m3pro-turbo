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
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from dflash2_torch import (
    BLOCK_SIZE,
    HIDDEN_SIZE,
    SELECTOR_TOP_K,
    DFlash2DraftModel,
    TraceSeq,
    evaluate_dflash_on_traces,
    load_embed_lm_pack,
    load_q4dt,
)


def fake_quant_q4_g64_ste(w: torch.Tensor) -> torch.Tensor:
    """Exact MLX affine Q4_g64 fake-quantization with Straight-Through Estimator."""
    orig_shape = w.shape
    K = orig_shape[-1]
    assert K % 64 == 0, f"K={K} not divisible by 64"
    wf = w.float().view(-1, K // 64, 64)
    mn = wf.amin(dim=-1, keepdim=True)
    mx = wf.amax(dim=-1, keepdim=True)
    sc = (mx - mn) / 15.0
    inv = torch.where(sc > 0.0, 1.0 / sc, torch.zeros_like(sc))
    q = torch.round((wf - mn) * inv).clamp(0.0, 15.0)
    wq = (q * sc + mn).view(orig_shape).to(w.dtype)
    return w + (wq - w).detach()


def fake_quant_q8_row_ste(w: torch.Tensor) -> torch.Tensor:
    """Exact symmetric per-row Q8 fake-quantization with STE (matches quantize_codebook_q8)."""
    wf = w.float()
    mx = wf.abs().amax(dim=-1, keepdim=True)
    sc = mx / 127.0
    inv = torch.where(sc > 0.0, 1.0 / sc, torch.zeros_like(sc))
    q = torch.round(wf * inv).clamp(-127.0, 127.0)
    wq = (q * sc).to(w.dtype)
    return w + (wq - w).detach()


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
) -> Dict[str, object]:
    """Evaluate acceptance under exact Q4_g64 + Q8 Metal runtime quantization."""
    if not quantize_eval:
        return evaluate_dflash_on_traces(model, seqs, embed_weight, lm_head_weight, device, stride, batch_anchors)
    qat = QatLinearWrapper(model, enabled=True)
    return qat.apply_forward(
        lambda: evaluate_dflash_on_traces(model, seqs, embed_weight, lm_head_weight, device, stride, batch_anchors)
    )


def build_pos_weights(K: int, gamma: float, device: torch.device) -> torch.Tensor:
    w = torch.tensor([gamma**k for k in range(K)], dtype=torch.float32, device=device)
    return w / w.mean()


def compute_step_loss(
    model: DFlash2DraftModel,
    seq: TraceSeq,
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    pos_weights: torch.Tensor,
    device: torch.device,
    batch_anchors: int = 48,
    kd_temp: float = 1.5,
    ce_weight: float = 0.5,
    kd_weight: float = 0.5,
    sel_weight: float = 0.25,
    rng: random.Random | None = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    K = BLOCK_SIZE - 1
    L = seq.prompt_len + seq.gen_len
    max_anchor = L - 2  # at least 1 target token (p+1 < L)
    if max_anchor < seq.prompt_len:
        zero = torch.zeros((), device=device, requires_grad=True)
        return zero, {"ce": 0.0, "kd": 0.0, "sel": 0.0}

    all_anchors = list(range(seq.prompt_len, max_anchor + 1))
    if len(all_anchors) > batch_anchors:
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

    pw = pos_weights.unsqueeze(0).expand(B, K) * valid.float()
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
    sel_scores = cand_vals + edge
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True, nargs="+", help="One or more Q4DT v1 trace files")
    ap.add_argument("--init-weights", required=True, help="Pretrained DFlash2 model.safetensors")
    ap.add_argument("--embed-lm", required=True, help="embed_lm_pack.safetensors")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--passes-per-epoch", type=int, default=2)
    ap.add_argument("--batch-anchors", type=int, default=48)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--codebook-lr-mult", type=float, default=0.2)
    ap.add_argument("--min-lr", type=float, default=1.0e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--anchor-wd", type=float, default=0.01)
    ap.add_argument("--codebook-anchor-wd", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--pos-gamma", type=float, default=0.85)
    ap.add_argument("--kd-temp", type=float, default=1.5)
    ap.add_argument("--ce-weight", type=float, default=0.5)
    ap.add_argument("--kd-weight", type=float, default=0.5)
    ap.add_argument("--sel-weight", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--eval-stride", type=int, default=2)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--no-qat", action="store_true")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-gain", type=float, default=0.05)
    ap.add_argument("--time-budget-s", type=float, default=4800.0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    dtype = torch.bfloat16
    print(f"[dflash_distill] device={device} dtype={dtype} qat={not args.no_qat}", flush=True)

    seqs: List[TraceSeq] = []
    for tp in args.traces:
        part = load_q4dt(tp)
        print(f"[dflash_distill] loaded {tp}: {len(part)} seqs", flush=True)
        seqs.extend(part)

    train_seqs = [s for s in seqs if s.split_val == 0 and s.gen_len >= 8]
    val_seqs = [s for s in seqs if s.split_val == 1 and s.gen_len >= 8]
    if not val_seqs:
        raise RuntimeError("No validation sequences (split_val == 1) found!")
    print(
        f"[dflash_distill] train={len(train_seqs)} ({sum(s.gen_len for s in train_seqs)} gen toks) "
        f"val={len(val_seqs)} ({sum(s.gen_len for s in val_seqs)} gen toks)",
        flush=True,
    )

    embed_w, lm_w = load_embed_lm_pack(args.embed_lm, device=device, dtype=dtype)
    print(f"[dflash_distill] loaded frozen embed {tuple(embed_w.shape)} & lm_head {tuple(lm_w.shape)}", flush=True)

    model = DFlash2DraftModel().to(device=device, dtype=dtype)
    model.load_from_safetensors(args.init_weights, device=device, dtype=dtype)

    # Keep FP32 master weights for clean optimizer updates (BF16 forward via autocast/cast)
    model = model.float()
    init_params: Dict[str, torch.Tensor] = {
        k: v.detach().clone() for k, v in model.named_parameters()
    }
    ema_params: Dict[str, torch.Tensor] = {
        k: v.detach().clone() for k, v in model.named_parameters()
    }

    # Step-0 baseline evaluation (BF16 and Q4_g64+Q8 runtime)
    t0 = time.time()
    with torch.no_grad():
        eval_model = copy.deepcopy(model).to(dtype=dtype)
        base_bf16 = evaluate_q4_runtime(
            eval_model, val_seqs, embed_w, lm_w, device, stride=args.eval_stride, quantize_eval=False
        )
        base_q4 = evaluate_q4_runtime(
            eval_model, val_seqs, embed_w, lm_w, device, stride=args.eval_stride, quantize_eval=True
        )
        del eval_model
    print(
        f"[step 0] BF16: R_raw={base_bf16['R_raw']:.4f} R_sel={base_bf16['R_sel']:.4f} | "
        f"Q4_g64+Q8: R_raw={base_q4['R_raw']:.4f} R_sel={base_q4['R_sel']:.4f} "
        f"surv_sel={[round(x, 3) for x in base_q4['surv_sel']]} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # Parameter groups: lower LR on huge 248320x256 codebooks
    cb_params = []
    trunk_params = []
    for name, p in model.named_parameters():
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
    )

    steps_per_epoch = math.ceil((len(train_seqs) * args.passes_per_epoch) / args.grad_accum)
    total_opt_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = max(1, int(total_opt_steps * args.warmup_frac))

    def set_lr(step: int) -> float:
        if step < warmup_steps:
            scale = float(step + 1) / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
            scale = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        lr_cur = args.min_lr + (args.lr - args.min_lr) * scale
        optimizer.param_groups[0]["lr"] = lr_cur
        optimizer.param_groups[1]["lr"] = lr_cur * args.codebook_lr_mult
        return lr_cur

    pos_weights = build_pos_weights(BLOCK_SIZE - 1, args.pos_gamma, device)
    qat_wrap = QatLinearWrapper(model, enabled=not args.no_qat)
    rng = random.Random(args.seed + 1337)

    best_r = float(base_q4["R_sel"])
    best_metrics = base_q4
    best_source = "step0_init"
    best_sd_bf16: Dict[str, torch.Tensor] | None = None
    no_improve_evals = 0
    history = [{"epoch": 0, "base_bf16": base_bf16, "base_q4": base_q4}]

    opt_step = 0
    t_train_start = time.time()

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

        for i, seq in enumerate(order):
            with torch.amp.autocast(device.type, dtype=dtype, enabled=(device.type in ("cuda", "mps"))):
                loss, stats = qat_wrap.apply_forward(
                    lambda: compute_step_loss(
                        model,
                        seq,
                        embed_w,
                        lm_w,
                        pos_weights,
                        device,
                        batch_anchors=args.batch_anchors,
                        kd_temp=args.kd_temp,
                        ce_weight=args.ce_weight,
                        kd_weight=args.kd_weight,
                        sel_weight=args.sel_weight,
                        rng=rng,
                    )
                )

            (loss / args.grad_accum).backward()
            ep_ce += stats["ce"]
            ep_kd += stats["kd"]
            ep_sel += stats["sel"]
            ep_n += 1

            is_step = ((i + 1) % args.grad_accum == 0) or (i + 1 == len(order))
            if is_step:
                # Add exact L2 anchor gradient directly to avoid storing extra graph memory
                if args.anchor_wd > 0.0 or args.codebook_anchor_wd > 0.0:
                    with torch.no_grad():
                        for name, p in model.named_parameters():
                            if p.grad is None:
                                continue
                            awd = args.codebook_anchor_wd if "codebook" in name else args.anchor_wd
                            if awd > 0.0:
                                p.grad.add_(p.data - init_params[name], alpha=awd)

                lr_cur = set_lr(opt_step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                # EMA update
                decay = min(args.ema_decay, (1.0 + opt_step) / (10.0 + opt_step))
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        ema_params[name].mul_(decay).add_(p.data, alpha=1.0 - decay)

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
                live_bf16 = copy.deepcopy(model).to(dtype=dtype)
                m_live = evaluate_q4_runtime(
                    live_bf16, val_seqs, embed_w, lm_w, device, stride=args.eval_stride, quantize_eval=True
                )
                # Evaluate EMA weights (Q4_g64+Q8)
                for name, p in live_bf16.named_parameters():
                    p.data.copy_(ema_params[name].to(dtype=dtype))
                m_ema = evaluate_q4_runtime(
                    live_bf16, val_seqs, embed_w, lm_w, device, stride=args.eval_stride, quantize_eval=True
                )
                del live_bf16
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
                if "ema" in cand_src:
                    best_sd_bf16 = {
                        k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
                        for k, v in ema_params.items()
                    }
                else:
                    best_sd_bf16 = model.export_state_dict_bf16()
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

        if time.time() - t_train_start >= args.time_budget_s:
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
        "base_bf16": base_bf16,
        "base_q4": base_q4,
        "best_q4": best_metrics,
        "gain_r_sel_q4": gain,
        "r12_geometric_extrap": r12_extrap,
        "m12_kill_gate_pass": r12_extrap >= 7.2,
        "elapsed_sec": time.time() - t_train_start,
        "args": vars(args),
        "history": history,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[DONE] base_R={base_q4['R_sel']:.4f} -> best_R={best_r:.4f} (gain={gain:+.4f}), "
        f"R12_extrap={r12_extrap:.3f} (gate>=7.2: {r12_extrap >= 7.2}), elapsed={time.time()-t_train_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
