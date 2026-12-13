#!/usr/bin/env python3
"""Colab-side multi-step (k=1,2,3) self-rollout KL distillation of the dense MTP layers.

Pipeline: load pack -> Step-0 golden parity gate (cos >= 0.99 on h_out and top-32 logits, hard stop otherwise) ->
train ONLY the ~25 MB dense tensors (switch_mlp experts, embeddings, draft lm_head frozen) against the trunk's top-32
distribution at temp=1.0 / top_k=20 / top_p=0.95 -> re-quantize to the ORIGINAL MLX affine formats ->
mtp_override.safetensors + distill_metrics.json.

  python colab_distill_mtp.py --pack mtp_pack.safetensors --traces traces.bin --golden mtp_golden.bin --out-dir out
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_mtp_torch as Q  # noqa: E402


# --------------------------------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------------------------------
def build_targets(rec: np.ndarray, fmt: str, temperature: float, top_k: int, top_p: float):
    """Per record: teacher top-32 -> (draft rows [L,32] long (-1 = outside the 96k shortlist), probs [L,32])."""
    lg = Q.act_to_f32(rec["lg"], fmt)
    p = Q.sparse_target(lg, temperature, top_k, top_p)
    rows = Q.vocab_to_draft_row(rec["ids"].astype(np.int64))
    p = np.where(rows >= 0, p, 0.0)
    s = p.sum(-1, keepdims=True)
    p = np.where(s > 0, p / np.maximum(s, 1e-30), 0.0).astype(np.float32)
    return rows.astype(np.int64), p


def seq_total_len(seq) -> int:
    return seq.total_len if isinstance(seq, Q.CompactTraceSeq) else len(seq.rec)


def _compact_window(seq: "Q.CompactTraceSeq", fmt: str, start: int, length: int):
    """Reconstruct rows [start, start+length) of [prefix | tail | decode] without copying the shared prefix wholesale."""
    end = start + length
    pl, tl = seq.prefix_len, len(seq.tail)
    segs = []  # (array, is_decode)
    off = 0
    for arr, is_dec in ((seq.prefix, False), (seq.tail, False), (seq.decode, True)):
        if arr is None or len(arr) == 0:
            continue
        lo, hi = max(start, off), min(end, off + len(arr))
        if lo < hi:
            segs.append((arr[lo - off : hi - off], is_dec))
        off += len(arr)
    pos = np.concatenate([a["pos"] for a, _ in segs]).astype(np.int64)
    tok_in = np.concatenate([a["tok_in"] for a, _ in segs]).astype(np.int64)
    nxt = np.concatenate([a["next_tok"] for a, _ in segs]).astype(np.int64)
    h = np.concatenate([Q.dequant_h_q8(a["h_scales"], a["h_q8"]) for a, _ in segs], 0)
    ids = np.concatenate([a["ids"] if d else np.full((len(a), 32), -1, np.int32) for a, d in segs], 0)
    lg = np.concatenate([a["lg"] if d else np.zeros((len(a), 32), np.uint16) for a, d in segs], 0)
    return pos, tok_in, nxt, h, ids, lg


def make_example(seq, fmt: str, sampling: dict, start: int, length: int, device):
    """Window [start, start+length) of a TraceSeq (Q4MT) or CompactTraceSeq (Q4M2). `decode_start` = index of the first
    valid (decode) row in the window (all earlier rows are prompt rows with valid == 0)."""
    if isinstance(seq, Q.CompactTraceSeq):
        pos, tok_in, nxt, h, ids, lg = _compact_window(seq, fmt, start, length)
    else:
        rec = seq.rec[start : start + length]
        pos, tok_in, nxt, ids, lg = rec["pos"], rec["tok_in"], rec["next_tok"], rec["ids"], rec["lg"]
        h = Q.act_to_f32(rec["h"], fmt)
    rows, p = build_targets({"lg": lg, "ids": ids}, fmt, **sampling)
    valid = (ids[:, 0] >= 0).astype(np.float32)
    nz = np.flatnonzero(valid)
    decode_start = int(nz[0]) if len(nz) else len(valid)
    t = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
    return {
        "h": t(h),
        "tok_in": t(tok_in.astype(np.int64)),
        "tok_next": t(nxt.astype(np.int64)),
        "pos": t(pos.astype(np.int64)),
        "rows": t(rows),
        "p": t(p),
        "valid": t(valid),
        "L": len(valid),
        "decode_start": decode_start,
    }


def kl_terms(logits: torch.Tensor, rows: torch.Tensor, p: torch.Tensor, temperature: float = 1.0, top_k: int = 20, top_p: float = 0.95):
    """KL(teacher || student) over the teacher's sparse support (student = softmax over the full 98,580 draft vocab),
    plus exact expected speculative acceptance sum_v min(p(v), q(v)) under the full student softmax."""
    lse = torch.logsumexp(logits, -1)
    logq = logits.gather(1, rows.clamp(min=0)) - lse[:, None]
    p = p * (rows >= 0)
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
    ce = -(p * logq).sum(-1)
    agree = (logits.argmax(-1) == rows[:, 0]).float()
    # Expected acceptance probability under exact target p vs draft softmax q (scaled by temperature)
    if temperature != 1.0:
        lse_t = torch.logsumexp(logits / temperature, -1)
        q_prob = torch.exp(logits.gather(1, rows.clamp(min=0)) / temperature - lse_t[:, None]) * (rows >= 0)
    else:
        q_prob = torch.exp(logq) * (rows >= 0)
    exp_acc = torch.minimum(p, q_prob.detach()).sum(-1)
    return ce - ent, ce, agree, exp_acc


DEFAULT_WEIGHTS = (1.0, 0.7, 0.5, 0.40, 0.30)  # kmax==3 keeps the historical (1.0, 0.7, 0.5)


def depth_weights(kmax: int):
    w = list(DEFAULT_WEIGHTS[:kmax])
    while len(w) < kmax:
        w.append(w[-1] * 0.75)
    return tuple(w)


def multi_step_loss(model: Q.MtpHeadTorch, ex: dict, kmax: int = 3, weights=None, forced: bool = False):
    """Self-rollout: step k+1 consumes step k's own h_out (4 streams) and its own argmax draft token; its attention sees the
    real MTP rows (<= base) plus the speculative chain rows. Steps >= 2 are masked where the draft chain already diverged from
    the actual tokens (those positions are rejected by the verifier at inference). forced=True teacher-forces the token."""
    weights = depth_weights(kmax) if weights is None else weights
    model.clear_cache()
    L = ex["L"]
    dev = ex["h"].device
    base = torch.arange(L, device=dev)
    # Step 1 over ALL rows: k_r/v_r hold the complete exact prompt+decode MTP KV cache.
    h_out_all, k_r, v_r = model.step_rows(ex["h"], ex["tok_in"], ex["pos"], base)
    ds = int(ex.get("decode_start", 0))
    if ds > 0:
        assert float(ex["valid"][:ds].sum()) == 0.0, "decode_start skips rows with valid targets"
    total, stats = 0.0, {}
    D = L - ds
    if D <= 0:
        return h_out_all.sum() * 0.0, stats
    # Everything after the K/V build only needs the decode rows (rows < ds have valid == 0 -> zero loss contribution).
    h_out = h_out_all[ds:]
    rows_d, p_d, valid_d = ex["rows"][ds:], ex["p"][ds:], ex["valid"][ds:]
    tok_next_d, pos_d, base_d = ex["tok_next"][ds:], ex["pos"][ds:], base[ds:]
    chain = ()
    mask = valid_d.clone()
    for k in range(1, kmax + 1):
        d = k - 1
        R = D - d  # base rows whose teacher record i+d exists
        if R <= 0:
            break
        logits = model.logits(h_out[:R])
        kl, ce, agree, exp_acc = kl_terms(logits, rows_d[d : d + R], p_d[d : d + R])
        m = mask[:R] * valid_d[d : d + R]
        denom = m.sum().clamp_min(1.0)
        total = total + weights[k - 1] * (ce * m).sum() / denom
        stats[f"kl{k}"] = float((kl.detach() * m).sum() / denom)
        stats[f"agree{k}"] = float((agree * m).sum() / denom)
        stats[f"exp_acc{k}"] = float((exp_acc * m).sum() / denom)
        stats[f"n{k}"] = float(m.sum())
        if k == kmax or R - 1 <= 0:
            break
        draft = torch.from_numpy(Q.draft_row_to_vocab(logits.detach().argmax(-1).cpu().numpy())).to(dev)
        actual = tok_next_d[d : d + R]  # token that step k tries to predict (record i+d's next_tok)
        if not forced:
            mask = m * (draft == actual).float()
        else:
            mask = m
        toks = actual[: R - 1] if forced else draft[: R - 1]
        mask = mask[: R - 1]
        R2 = R - 1
        h_out, kn, vn = model.step_rows(
            h_out[:R2].reshape(R2, Q.HYPER), toks, pos_d[:R2] + k, base_d[:R2], K_real=k_r, V_real=v_r,
            chain=tuple((ck[:R2], cv[:R2]) for ck, cv in chain),
        )
        chain = tuple((ck[:R2], cv[:R2]) for ck, cv in chain) + ((kn, vn),)
        # NOTE: step_rows appended its own (k,v) internally for attention; we keep it for the following step's chain.
    return total, stats


@torch.no_grad()
def evaluate(model, seqs, fmt, sampling, max_len, kmax, device):
    agg = {}
    for seq in seqs:
        tl = seq_total_len(seq)
        L = min(tl, max_len)
        if L < kmax + 2:
            continue
        ex = make_example(seq, fmt, sampling, tl - L, L, device)
        _, st = multi_step_loss(model, ex, kmax)
        for k, v in st.items():
            agg.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--golden", default=None)
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-len", type=int, default=512, help="rows per window; <=512 keeps dense attention == sparse==0 QSA")
    ap.add_argument("--kmax", type=int, default=3)
    ap.add_argument("--forced-prob", type=float, default=0.3)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup-steps", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--anchor-wd", type=float, default=1e-3, help="L2 regularization toward initial pre-trained weights")
    ap.add_argument("--no-qat", action="store_true")
    ap.add_argument("--act-fmt", default="fp16", choices=["bf16", "fp16"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--parity-threshold", type=float, default=0.99)
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--no-parity-gate", action="store_true", help="DANGEROUS: train even if golden parity fails")
    ap.add_argument("--time-budget-s", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--init-override", default=None, help="warm-start from an mtp_override.safetensors (e.g. distill_r3)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics: dict = {"args": vars(args), "device": dev}

    t0 = time.time()
    pack = Q.Pack.load(Path(args.pack))
    exp_dt = torch.bfloat16 if (dev != "cuda" or torch.cuda.is_bf16_supported()) else torch.float16
    model = Q.MtpHeadTorch(pack, device=dev, qat=not args.no_qat, expert_dtype=exp_dt)
    print(f"[load] {time.time() - t0:.1f}s  experts={model.n_experts} expert_dtype={exp_dt} trainable_tensors={len(model.names)}")

    # ---- Step 0: golden parity gate ----
    if args.golden:
        par = Q.golden_parity(model, Q.read_golden(args.golden), args.act_fmt, args.parity_threshold)
        metrics["parity"] = par
        (out / "distill_metrics.json").write_text(json.dumps(metrics, indent=1))
        if not par["pass"] and not args.no_parity_gate:
            print("[parity] FAILED (cos < threshold): refusing to train", file=sys.stderr)
            raise SystemExit(2)
    elif not args.no_parity_gate:
        print("[parity] --golden missing: refusing to train without the Step-0 gate", file=sys.stderr)
        raise SystemExit(2)
    if args.parity_only:
        return
    if args.init_override:  # after the golden gate (which validates the base pack); anchors/best-state start from the warm-start
        model.load_override(args.init_override)
        print(f"[init] warm-start from override {args.init_override}")

    # ---- data (stratified eval split across categories) ----
    seqs = [s for s in Q.read_traces(args.traces) if seq_total_len(s) >= args.kmax + 2]
    n_eval = max(1, min(36, len(seqs) // 10))
    eval_idx = {min(len(seqs) - 1, int((j + 0.5) * len(seqs) / n_eval)) for j in range(n_eval)}
    train_seqs = [s for i, s in enumerate(seqs) if i not in eval_idx]
    eval_seqs = [s for i, s in enumerate(seqs) if i in eval_idx]
    sampling = dict(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    print(f"[data] train_seqs={len(train_seqs)} eval_seqs={len(eval_seqs)} (eval_idx={sorted(eval_idx)})")
    metrics["kl_before"] = evaluate(model, eval_seqs, args.act_fmt, sampling, args.max_len, args.kmax, dev)
    print("[eval] before", metrics["kl_before"])

    # ---- train ----
    ap_w = list(model.plist.parameters())
    ap_sb = list(model.slist.parameters()) + list(model.blist.parameters())
    p0_w = [p.detach().clone() for p in ap_w]
    opt = torch.optim.AdamW(
        [{"params": ap_w, "lr": args.lr}, {"params": ap_sb, "lr": args.lr * 0.25}],
        weight_decay=0.0,
        betas=(0.9, 0.98),
    )

    wts = depth_weights(args.kmax)

    def val_score(ev: dict) -> float:
        return sum(w * ev.get(f"kl{k}", 99.0) for k, w in enumerate(wts, 1))

    best_score = val_score(metrics["kl_before"])
    best_step = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_hist = [{"step": 0, "score": best_score, **metrics["kl_before"]}]

    hist = []
    ga = max(1, args.grad_accum)
    for step in range(1, args.steps + 1):
        if step <= args.warmup_steps:
            mult = float(step) / max(1, args.warmup_steps)
        else:
            prog = float(step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            mult = 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * mult
        opt.param_groups[1]["lr"] = args.lr * 0.25 * mult
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        st = {}
        for _ in range(ga):
            seq = random.choice(train_seqs)
            tl = seq_total_len(seq)
            L = min(tl, args.max_len)
            start = tl - L  # slice from the END so every decode row is kept
            ex = make_example(seq, args.act_fmt, sampling, start, L, dev)
            model.clear_cache()
            loss, st = multi_step_loss(model, ex, args.kmax, forced=random.random() < args.forced_prob)
            if args.anchor_wd > 0.0:
                reg = sum((p - p0).pow(2).sum() for p, p0 in zip(ap_w, p0_w))
                loss = loss + 0.5 * args.anchor_wd * reg
            (loss / ga).backward()
            step_loss += float(loss.detach()) / ga
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        hist.append({"step": step, "loss": step_loss, **st})
        if step % 10 == 0 or step == 1:
            print(f"[train] {step}/{args.steps} lr={opt.param_groups[0]['lr']:.2e} loss={step_loss:.4f} " + " ".join(f"{k}={v:.3f}" for k, v in st.items() if k.startswith(("kl", "exp_acc"))), flush=True)
        if step % max(1, args.eval_every) == 0 or step == args.steps:
            ev = evaluate(model, eval_seqs, args.act_fmt, sampling, args.max_len, args.kmax, dev)
            sc = val_score(ev)
            eval_hist.append({"step": step, "score": sc, **ev})
            improved = sc < best_score
            if improved:
                best_score = sc
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"[eval] step={step} score={sc:.4f} best={best_score:.4f}@{best_step} {'*BEST*' if improved else ''} {ev}", flush=True)
        if args.time_budget_s and time.time() - t0 > args.time_budget_s:
            print("[train] time budget reached")
            break
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.clear_cache()
    metrics["best_step"] = best_step
    metrics["best_val_score"] = best_score
    metrics["eval_history"] = eval_hist
    metrics["history_tail"] = hist[-50:]
    metrics["kl_after"] = evaluate(model, eval_seqs, args.act_fmt, sampling, args.max_len, args.kmax, dev)
    print(f"[eval] final (restored best@{best_step})", metrics["kl_after"])

    # ---- re-quantize + export ----
    tensors = model.export_override()
    meta = {"format": "mlx", "producer": "mtp_distill"}
    ov = out / "mtp_override.safetensors"
    Q.st_write(ov, tensors, meta)
    # exported-vs-training-weights check (what the engine will dequantize vs what the QAT forward used)
    worst = 0.0
    for name, (bits, gs, K, N) in model.meta.items():
        dq = Q.dequantize_mlx_affine(tensors[name + ".weight"][2], tensors[name + ".scales"][2], tensors[name + ".biases"][2], bits, gs, K)
        qi = model.qindex[name]
        ref = Q.fake_quant_sb(model.plist[model.index[name]].detach().cpu(), model.slist[qi].detach().cpu(), model.blist[qi].detach().cpu(), bits, gs)
        worst = max(worst, float((dq - ref).abs().max()))
    metrics["export_max_dequant_err_vs_qat"] = worst
    metrics["override_bytes"] = ov.stat().st_size
    metrics["tensors"] = len(tensors)
    metrics["elapsed_s"] = time.time() - t0
    (out / "distill_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"[done] {ov} ({ov.stat().st_size / 1e6:.1f} MB) export_err={worst:.3g}")


if __name__ == "__main__":
    main()
