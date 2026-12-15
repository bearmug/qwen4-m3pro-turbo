#!/usr/bin/env python3
"""WS1 ThinkPrune / Correctness-Gated RFT + Length-Preference (SimPO-lite) MLX QLoRA Trainer.

Updated per pi-astra audit (01M9WNR9Y4WYXHFF0ADWQJN4QE):
  - TRUE L2 anchor regularization INSIDE loss_fn:
      L_anchor = 0.5 * anchor_wd * sum_i (||A_i - A0_i||_F^2 + ||B_i - B0_i||_F^2)
    so actual anchored gradients enter AdamW (not inert decoupled shrinkage).
  - Strict zero-swap guard: aborts if swap delta exceeds +64 MiB (not +1024 MiB).
  - Task-grouped train/val split (never leaks same task across splits).
  - Exports per-epoch checkpoints (`epoch1`, `epoch2`) + best-val so final winner is selected by
    paired execution + wall-clock on dev_hard_200 val + fast_50 (not val CE).
  - Supports merging `--traces` + `--replay-traces` at target hard/replay ratio (default 60/40).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

import train_mlx_lora as BASE

STRICT_SWAP_LIMIT_MIB = 64.0


def check_strict_swap(baseline_mib: float) -> tuple[float, float]:
    used = BASE.swap_used_mib()
    delta = used - baseline_mib
    if delta > STRICT_SWAP_LIMIT_MIB:
        raise SystemExit(
            f"ABORT (0-swap policy): swap grew +{delta:.1f} MiB "
            f"(used={used:.1f} base={baseline_mib:.1f} > +{STRICT_SWAP_LIMIT_MIB:.0f} MiB)"
        )
    return used, delta


def load_init_lora(adapters: dict, init_path: Path) -> list[tuple[str, mx.array, mx.array]]:
    """Load FP16 safetensors into adapters (FP32) and return ordered [(prefix, a0, b0)] snapshot."""
    weights = mx.load(str(init_path))
    loaded = 0
    snap = []
    for prefix, mod in adapters.items():
        ka = f"{prefix}.lora_a"
        kb = f"{prefix}.lora_b"
        if ka in weights and kb in weights:
            mod.lora_a = weights[ka].astype(mx.float32)
            mod.lora_b = weights[kb].astype(mx.float32)
            snap.append((prefix, mx.array(mod.lora_a), mx.array(mod.lora_b)))
            loaded += 1
        else:
            snap.append((prefix, mx.zeros_like(mod.lora_a), mx.zeros_like(mod.lora_b)))
    mx.eval([t for _, a0, b0 in snap for t in (a0, b0)])
    print(f"[init-lora] loaded {loaded}/{len(adapters)} adapters from {init_path}", flush=True)
    return snap


def load_jsonl_filtered(path: Path, max_seq: int) -> tuple[list[dict], int]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    kept, dropped = [], 0
    for r in rows:
        if len(r["prompt_ids"]) + len(r["response_ids"]) > max_seq:
            dropped += 1
            continue
        if r.get("lose_response_ids") and (len(r["prompt_ids"]) + len(r["lose_response_ids"]) > max_seq):
            r = dict(r)
            r["lose_response_ids"] = None
        kept.append(r)
    return kept, dropped


def grouped_split(rows: list[dict], seed: int, val_frac: float = 0.1) -> tuple[list[dict], list[dict]]:
    """Group split strictly by task_id so no task ever spans train and val."""
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        tid = str(r.get("task_id") or r["id"])
        by_task.setdefault(tid, []).append(r)
    tids = sorted(by_task.keys())
    random.Random(seed).shuffle(tids)
    n_val = max(1, round(val_frac * len(tids))) if len(tids) >= 5 else 0
    val_tids = set(tids[:n_val])
    train, val = [], []
    for tid in tids:
        (val if tid in val_tids else train).extend(by_task[tid])
    return train, val


def anchor_l2_loss(adapters: dict, init_snap: list[tuple[str, mx.array, mx.array]], anchor_wd: float) -> mx.array:
    if anchor_wd <= 0.0:
        return mx.array(0.0, dtype=mx.float32)
    sq = mx.array(0.0, dtype=mx.float32)
    for prefix, a0, b0 in init_snap:
        mod = adapters[prefix]
        da = mod.lora_a - a0
        db = mod.lora_b - b0
        sq = sq + mx.sum(da * da) + mx.sum(db * db)
    return 0.5 * anchor_wd * sq


def chunked_response_ce(model, inputs, targets, mask, resp_len: int, chunk_size: int = 128):
    """Exact response-only CE with checkpointed lm_head chunking (128 tokens -> ~127 MiB peak logits)."""
    out_obj = super(type(model), model).__call__(inputs, skip_logits=True, return_hidden=True)
    h = out_obj.hidden_states[-1]  # [1, T, 2048]
    h_resp = h[:, -resp_len:, :]
    t_resp = targets[:, -resp_len:]
    m_resp = mask[:, -resp_len:].astype(mx.float32)
    proj = model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head

    tot_ce = mx.array(0.0, dtype=mx.float32)
    for start in range(0, resp_len, chunk_size):
        end = min(resp_len, start + chunk_size)
        tc = t_resp[:, start:end]
        mc = m_resp[:, start:end]

        def _chunk_loss(hc, _tc=tc, _mc=mc):
            lg = proj(hc).astype(mx.float32)
            ce = nn.losses.cross_entropy(lg, _tc, reduction="none")
            return (ce * _mc).sum()

        tot_ce = tot_ce + mx.checkpoint(_chunk_loss)(h_resp[:, start:end, :])
    return tot_ce / mx.maximum(m_resp.sum(), 1.0)


def make_ce_and_anchor_grads(
    adapters: dict,
    init_snap: list[tuple[str, mx.array, mx.array]],
    anchor_wd: float,
):
    """Memory-optimal exact gradients: chunked-lm_head CE backward + exact L2 anchor backward.
    Allows sequential 2-pass exact chain-rule SimPO-lite gradients so two long forward graphs
    are NEVER held in unified memory simultaneously (strict 0-swap on 36 GiB M3 Pro).
    """
    def ce_fn(model, inputs, targets, mask, resp_len):
        mx.async_eval = lambda *a, **kw: None
        try:
            return chunked_response_ce(model, inputs, targets, mask, int(resp_len), chunk_size=128)
        finally:
            mx.async_eval = BASE._orig_async_eval

    def anchor_only_fn(model):
        return anchor_l2_loss(adapters, init_snap, anchor_wd)

    return ce_fn, anchor_only_fn


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, required=True, help="Hard verified ThinkPrune JSONL")
    ap.add_argument("--replay-traces", type=Path, default=None, help="Optional general replay JSONL (~40% mix)")
    ap.add_argument("--replay-ratio", type=float, default=0.40, help="Target replay share when --replay-traces given")
    ap.add_argument("--init-lora", type=Path, default=None, help="Warm-start LoRA safetensors")
    ap.add_argument("--out", type=Path, required=True, help="Output safetensors path (also writes _ep1/_ep2)")
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=BASE.DEFAULT_MODEL_DIR)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--anchor-wd", type=float, default=0.01)
    ap.add_argument("--pref-weight", type=float, default=0.10)
    ap.add_argument("--pref-beta", type=float, default=2.0)
    ap.add_argument("--pref-margin", type=float, default=0.10)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args(argv)

    hard_rows, hard_drop = load_jsonl_filtered(args.traces, args.max_seq)
    train_hard, val_hard = grouped_split(hard_rows, seed=args.seed)
    train_rows = list(train_hard)
    val_rows = list(val_hard)

    n_replay_used = 0
    if args.replay_traces is not None:
        rep_rows, rep_drop = load_jsonl_filtered(args.replay_traces, args.max_seq)
        rep_train, rep_val = grouped_split(rep_rows, seed=args.seed + 1)
        # Match target replay share (~40% of total train = 2/3 of hard count)
        target_rep = int(round(len(train_hard) * args.replay_ratio / max(1e-6, 1.0 - args.replay_ratio)))
        rng_m = random.Random(args.seed + 7)
        rng_m.shuffle(rep_train)
        picked_rep = rep_train[: min(len(rep_train), max(1, target_rep))]
        train_rows.extend(picked_rep)
        val_rows.extend(rep_val[: min(len(rep_val), max(1, len(val_hard)))])
        n_replay_used = len(picked_rep)
        print(
            f"[replay] kept={len(rep_rows)} (dropped={rep_drop}) used_train={n_replay_used} "
            f"share={100*n_replay_used/max(1,len(train_rows)):.1f}%",
            flush=True,
        )

    n_pairs = sum(1 for r in train_rows if r.get("lose_response_ids"))
    base_swap = BASE.swap_used_mib()
    print(
        f"[thinkprune] hard={len(hard_rows)} (drop={hard_drop}>{args.max_seq}) "
        f"train={len(train_rows)} (hard={len(train_hard)}, replay={n_replay_used}, pairs={n_pairs}) "
        f"val={len(val_rows)} base_swap={base_swap:.0f}MiB",
        flush=True,
    )
    if not train_rows:
        raise SystemExit("no training examples")
    check_strict_swap(base_swap)

    mx.random.seed(args.seed)
    if hasattr(mx, "set_cache_limit"):
        mx.set_cache_limit(1 << 30)  # 1 GiB Metal cache cap to guarantee 0 swap on 36 GiB M3 Pro
    lm = BASE.load_model(args.model_dir)
    adapters = BASE.wrap_lora(lm, args.rank, args.alpha)
    if args.init_lora is not None:
        init_snap = load_init_lora(adapters, args.init_lora)
    else:
        init_snap = [(p, mx.zeros_like(m.lora_a), mx.zeros_like(m.lora_b)) for p, m in adapters.items()]
        mx.eval([t for _, a0, b0 in init_snap for t in (a0, b0)])

    steps_per_epoch = math.ceil(len(train_rows) / args.grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)
    sched = optim.cosine_decay(args.lr, total_steps)
    opt = optim.AdamW(learning_rate=sched, weight_decay=args.weight_decay)

    plain_sft, anchor_fn = make_ce_and_anchor_grads(adapters, init_snap, args.anchor_wd)
    vg_ce = nn.value_and_grad(lm, plain_sft)
    vg_anchor = nn.value_and_grad(lm, anchor_fn)

    metrics = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "n_train": len(train_rows),
        "n_hard": len(train_hard),
        "n_replay": n_replay_used,
        "n_pairs": n_pairs,
        "n_val": len(val_rows),
        "val_history": [],
        "train_history": [],
        "checkpoints": [],
    }
    best = {"val": float("inf")}

    def run_val(step: int, tag: str) -> float | None:
        if not val_rows:
            return None
        v = BASE.eval_val(lm, plain_sft, val_rows)
        l2 = float(anchor_l2_loss(adapters, init_snap, 1.0).item())
        metrics["val_history"].append({"step": step, "tag": tag, "val_ce": v, "l2_dist_half": l2})
        print(f"[val] step={step} {tag} val_ce={v:.4f} 0.5*||dW||^2={l2:.4f}", flush=True)
        if step > 0 and v < best["val"]:
            best["val"] = v
            BASE.export_lora(args.out, adapters, args.rank, args.alpha)
            print(f"  saved best-ce -> {args.out}", flush=True)
        return v

    metrics["step0_val_ce"] = run_val(0, "init")
    step, t0 = 0, time.monotonic()
    rng = random.Random(args.seed)

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        acc, n_acc, loss_sum = None, 0, 0.0
        for j, idx in enumerate(order):
            BASE.set_grad_checkpoint(lm, True)
            ex = train_rows[idx]
            xw, yw, mw, rw = BASE.to_arrays(ex)
            ce_w, g_w = vg_ce(lm, xw, yw, mw, rw)
            mx.eval(ce_w, g_w)
            mx.clear_cache()

            if ex.get("lose_response_ids") and args.pref_weight > 0.0:
                xl, yl, ml, rl = BASE.to_arrays(
                    {"prompt_ids": ex["prompt_ids"], "response_ids": ex["lose_response_ids"]}
                )
                ce_l, g_l = vg_ce(lm, xl, yl, ml, rl)
                mx.eval(ce_l, g_l)
                mx.clear_cache()
                # Exact chain rule for L = ce_w + pref_weight * log(1 + exp(-(beta * (ce_l - ce_w) - margin)))
                z_val = args.pref_beta * (float(ce_l.item()) - float(ce_w.item())) - args.pref_margin
                sig = 1.0 / (1.0 + math.exp(min(60.0, max(-60.0, z_val))))  # sigmoid(-z)
                pref_val = math.log1p(math.exp(-z_val)) if z_val >= 0.0 else (-z_val + math.log1p(math.exp(z_val)))
                w_pos = 1.0 + args.pref_weight * args.pref_beta * sig
                w_neg = -args.pref_weight * args.pref_beta * sig
                loss_val = float(ce_w.item()) + args.pref_weight * pref_val
                grads = tree_map(lambda a, b: w_pos * a + w_neg * b, g_w, g_l)
                mx.eval(grads)
                del g_w, g_l
            else:
                loss_val = float(ce_w.item())
                grads = g_w

            loss_sum += loss_val
            acc = grads if acc is None else tree_map(lambda a, b: a + b, acc, grads)
            n_acc += 1
            mx.eval(acc)
            mx.clear_cache()

            last = j == len(order) - 1
            if n_acc == args.grad_accum or last:
                g = tree_map(lambda a: a / n_acc, acc)
                if args.anchor_wd > 0.0:
                    anc_l, g_anc = vg_anchor(lm)
                    mx.eval(anc_l, g_anc)
                    g = tree_map(lambda a, b: a + b, g, g_anc)
                g, gnorm = optim.clip_grad_norm(g, args.max_grad_norm)
                lr_cur = float(sched(step))
                opt.update(lm, g)
                mx.eval(lm.parameters(), opt.state)
                step += 1
                swap, swap_delta = check_strict_swap(base_swap)
                rec = {
                    "step": step,
                    "epoch": epoch,
                    "train_loss": loss_sum / n_acc,
                    "grad_norm": float(gnorm.item()),
                    "lr": lr_cur,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                }
                metrics["train_history"].append(rec)
                print(
                    f"[train] step={step}/{total_steps} ep={epoch} loss={rec['train_loss']:.4f} "
                    f"gnorm={rec['grad_norm']:.3f} lr={lr_cur:.2e} peak={BASE.peak_gb():.1f}GB "
                    f"swap={swap:.0f}MiB (+{swap_delta:.1f})",
                    flush=True,
                )
                acc, n_acc, loss_sum = None, 0, 0.0
                mx.clear_cache()

        run_val(step, f"epoch{epoch}")
        ep_path = args.out.with_name(f"{args.out.stem}_ep{epoch}{args.out.suffix}")
        BASE.export_lora(ep_path, adapters, args.rank, args.alpha)
        metrics["checkpoints"].append(str(ep_path))
        print(f"  saved epoch checkpoint -> {ep_path}", flush=True)

    if best["val"] == float("inf"):
        BASE.export_lora(args.out, adapters, args.rank, args.alpha)
    metrics.update(
        {
            "best_val_ce": None if best["val"] == float("inf") else best["val"],
            "steps": step,
            "peak_gb": BASE.peak_gb(),
            "wall_s": round(time.monotonic() - t0, 1),
        }
    )
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[DONE] steps={step} checkpoints={metrics['checkpoints']} out={args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
