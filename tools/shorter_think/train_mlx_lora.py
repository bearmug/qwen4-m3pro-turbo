#!/usr/bin/env python3
"""Native MLX QLoRA (rank-16, FP32 adapters, Option B) trainer for Qwen4-35B-A3B on an M3 Pro.

Run with /opt/homebrew/Cellar/omlx/0.8.6rc1/libexec/bin/python (mlx + mlx_vlm). Response-only cross-entropy,
AdamW + cosine schedule, grad accumulation, global grad-norm clipping, best-val checkpointing, swap guard.
Exports FP16 safetensors in the exact layout the C++ loader expects (201 tensors for r=16).
"""
import os
import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

DEFAULT_MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", "./models/qwen4-oq3e-text-mtp"))
SEED = 20261212
NUM_LAYERS = 40
SWAP_LIMIT_MIB = 1024.0
_orig_async_eval = mx.async_eval

# (module attr path inside layer, in_dim, out_dim)
GDN_TARGETS = [("in_proj_qkv", 2048, 8192), ("out_proj", 4096, 2048)]
QSA_TARGETS = [("q_proj", 2048, 8192), ("k_proj", 2048, 512), ("v_proj", 2048, 512), ("o_proj", 4096, 2048)]


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------

class LoraLinear(nn.Module):
    def __init__(self, base, in_d, out_d, r=16, scale=1.0):
        super().__init__()
        self.base = base
        self.scale = scale
        self.lora_a = mx.random.normal((r, in_d)).astype(mx.float32) * 0.01
        self.lora_b = mx.zeros((out_d, r), dtype=mx.float32)
        self.base.freeze()

    def __call__(self, x):
        y = self.base(x)
        dx = (x.astype(mx.float32) @ self.lora_a.T) @ self.lora_b.T
        return y + (self.scale * dx).astype(y.dtype)


def wrap_lora(lm, rank=16, alpha=16.0):
    """Freeze lm, wrap Option-B projections. Returns {tensor_prefix: LoraLinear}."""
    lm.freeze()
    scale = alpha / rank
    layers = (lm.model if hasattr(lm, "model") else lm).layers
    adapters = {}
    for l in range(len(layers)):
        layer = layers[l]
        if hasattr(layer, "linear_attn"):
            parent, group, targets = layer.linear_attn, "linear_attn", GDN_TARGETS
        elif hasattr(layer, "self_attn"):
            parent, group, targets = layer.self_attn, "self_attn", QSA_TARGETS
        else:
            continue
        for name, in_d, out_d in targets:
            wrapped = LoraLinear(getattr(parent, name), in_d, out_d, rank, scale)
            setattr(parent, name, wrapped)
            adapters[f"language_model.model.layers.{l}.{group}.{name}"] = wrapped
    return adapters


def export_lora(path, adapters, rank=16, alpha=16.0):
    """adapters: {prefix: object with lora_a [r,in], lora_b [out,r]}. Writes FP16 + lora_meta.scale F32 [1]."""
    tensors = {}
    for prefix, m in adapters.items():
        tensors[f"{prefix}.lora_a"] = mx.array(m.lora_a).astype(mx.float16)
        tensors[f"{prefix}.lora_b"] = mx.array(m.lora_b).astype(mx.float16)
    tensors["lora_meta.scale"] = mx.array([alpha / rank], dtype=mx.float32)
    mx.eval(list(tensors.values()))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path), tensors)
    return len(tensors)


# ---------------------------------------------------------------------------
# Data / loss
# ---------------------------------------------------------------------------

def build_example(prompt_ids, response_ids):
    """(inputs, targets, mask): mask=1 only where the target token belongs to the assistant response."""
    ids = list(prompt_ids) + list(response_ids)
    inputs, targets = ids[:-1], ids[1:]
    mask = [1.0 if (i + 1) >= len(prompt_ids) else 0.0 for i in range(len(inputs))]
    return inputs, targets, mask


def masked_ce(logits, targets, mask):
    """Mean per-token cross-entropy over masked positions. logits [B,T,V], targets [B,T], mask [B,T]."""
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="none")
    mask = mask.astype(mx.float32)
    return (ce * mask).sum() / mx.maximum(mask.sum(), 1.0)


def load_traces(path, max_seq):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    kept = [r for r in rows if len(r["prompt_ids"]) + len(r["response_ids"]) <= max_seq]
    return kept, len(rows) - len(kept)


def split_train_val(rows, seed=SEED):
    rows = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    n_val = max(1, round(0.1 * len(rows))) if len(rows) >= 2 else 0
    return rows[n_val:], rows[:n_val]


# ---------------------------------------------------------------------------
# System guards
# ---------------------------------------------------------------------------

def parse_swap_used_mib(text):
    m = re.search(r"used\s*=\s*([\d.]+)([MGK])", text)
    if not m:
        return 0.0
    v, u = float(m.group(1)), m.group(2)
    return v * {"K": 1 / 1024, "M": 1.0, "G": 1024.0}[u]


def swap_used_mib():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout
    return parse_swap_used_mib(out)


def check_swap(baseline_mib=0.0):
    used = swap_used_mib()
    delta = used - baseline_mib
    if delta > SWAP_LIMIT_MIB:
        raise SystemExit(f"ABORT: swap grew +{delta:.0f} MiB (used={used:.0f} base={baseline_mib:.0f} > +{SWAP_LIMIT_MIB:.0f} MiB)")
    return used, delta


def peak_gb():
    fn = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
    return fn() / 1e9


# ---------------------------------------------------------------------------
# Model loading (exact verified pure-MLX autodiff setup)
# ---------------------------------------------------------------------------

def load_model(model_dir):
    import mlx_vlm
    from omlx.engine import vlm as omlx_vlm
    from omlx.model_settings import ModelSettings
    from omlx.utils.model_loading import materialize_lazy_state, maybe_apply_pre_load_patches

    settings = ModelSettings(qwen4_ple_ssd_offload=True, mtp_enabled=False)
    maybe_apply_pre_load_patches(str(model_dir), model_settings=settings, for_vlm=True)
    from mlx_vlm.models.qwen3_5 import gated_delta as gd, language as q35l
    from mlx_vlm.models.qwen4_exp import language as q4l
    gd.gated_delta_kernel = gd.gated_delta_chunked
    _orig_gdu = gd.gated_delta_update

    def _gd_pure(*a, **kw):
        kw["use_kernel"] = False
        return _orig_gdu(*a, **kw)

    q35l.gated_delta_update = _gd_pure
    q4l.gated_delta_update = _gd_pure
    q4l.hc_fused.enabled = lambda *a, **kw: False
    q4l.hc_fused.write_enabled = lambda *a, **kw: False
    q4l.attn_fused.rows_available = lambda *a, **kw: False
    if hasattr(q4l, "_DEPTHWISE_CONV_STATE"):
        q4l._DEPTHWISE_CONV_STATE["enabled"] = False
    _orig_layer_call = q4l.Qwen4ExpDecoderLayer.__call__

    def _ckpt_layer_call(self, hidden_states, *args, **kwargs):
        if not getattr(self, "_use_ckpt", False):
            return _orig_layer_call(self, hidden_states, *args, **kwargs)

        def _inner(params, h):
            self.update(params)
            return _orig_layer_call(self, h, *args, **kwargs)

        return mx.checkpoint(_inner)(self.trainable_parameters(), hidden_states)

    q4l.Qwen4ExpDecoderLayer.__call__ = _ckpt_layer_call

    model_dir = Path(model_dir)
    with (
        omlx_vlm._strip_vision_config_if_orphaned(model_dir),
        omlx_vlm._force_qwen4_exp_sanitize_on_load(model_dir),
    ):
        loaded, _processor = mlx_vlm.load(str(model_dir), trust_remote_code=True, lazy=True)
    materialize_lazy_state(loaded)
    return getattr(loaded, "language_model", loaded)


def forward_logits(lm, inputs, logits_to_keep=None):
    out = lm(inputs, logits_to_keep=logits_to_keep) if logits_to_keep is not None else lm(inputs)
    return out.logits if hasattr(out, "logits") else out


def set_grad_checkpoint(lm, enabled: bool):
    layers = (lm.model if hasattr(lm, "model") else lm).layers
    for layer in layers:
        layer._use_ckpt = enabled


def make_loss_fn():
    def loss_fn(model, inputs, targets, mask, resp_len=None):
        mx.async_eval = lambda *a, **kw: None
        try:
            if resp_len is not None and resp_len > 0:
                logits = forward_logits(model, inputs, logits_to_keep=resp_len)
                return masked_ce(logits, targets[:, -resp_len:], mask[:, -resp_len:])
            logits = forward_logits(model, inputs)
            return masked_ce(logits, targets, mask)
        finally:
            mx.async_eval = _orig_async_eval
    return loss_fn


def to_arrays(ex):
    inputs, targets, mask = build_example(ex["prompt_ids"], ex["response_ids"])
    return mx.array([inputs]), mx.array([targets]), mx.array([mask]), len(ex["response_ids"])


def eval_val(lm, loss_fn, val_rows):
    set_grad_checkpoint(lm, False)
    tot, n = 0.0, 0
    for ex in val_rows:
        x, y, m, rlen = to_arrays(ex)
        loss = loss_fn(lm, x, y, m, rlen)
        mx.eval(loss)
        tot += loss.item() * rlen
        n += rlen
        mx.clear_cache()
    return tot / max(n, 1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq", type=int, default=1024)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=8, help="optimizer steps between val evals (epoch end always)")
    ap.add_argument("--kl-weight", type=float, default=0.0,
                    help="accepted for compatibility; NOT used (anchoring is via weight decay + low LR + clipping)")
    ap.add_argument("--max-steps", type=int, default=0, help="optimizer-step cap for smoke tests (0 = full)")
    args = ap.parse_args(argv)
    if args.kl_weight:
        print("warning: --kl-weight ignored (L2/weight-decay anchor is used instead)", flush=True)

    rows, dropped = load_traces(args.traces, args.max_seq)
    train_rows, val_rows = split_train_val(rows)
    base_swap = swap_used_mib()
    print(f"traces: kept {len(rows)} (dropped {dropped} > {args.max_seq}); train={len(train_rows)} val={len(val_rows)} base_swap={base_swap:.0f}MiB", flush=True)
    if not train_rows:
        raise SystemExit("no training examples")
    check_swap(base_swap)

    mx.random.seed(SEED)
    lm = load_model(args.model_dir)
    adapters = wrap_lora(lm, args.rank, args.alpha)
    n_params = sum(v.size for _, v in tree_flatten(lm.trainable_parameters()))
    print(f"adapters={len(adapters)} trainable_params={n_params} peak={peak_gb():.2f}GB", flush=True)

    steps_per_epoch = math.ceil(len(train_rows) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    sched = optim.cosine_decay(args.lr, max(total_steps, 1))
    opt = optim.AdamW(learning_rate=sched, weight_decay=args.weight_decay)
    loss_fn = make_loss_fn()
    vg = nn.value_and_grad(lm, loss_fn)

    metrics = {"args": {k: str(v) for k, v in vars(args).items()}, "n_train": len(train_rows), "n_val": len(val_rows),
               "val_history": [], "train_history": []}
    best = {"val": float("inf")}

    def run_val(step, tag):
        if not val_rows:
            return None
        v = eval_val(lm, loss_fn, val_rows)
        metrics["val_history"].append({"step": step, "tag": tag, "val_loss": v})
        print(f"[val] step={step} {tag} val_loss={v:.4f}", flush=True)
        if step > 0 and v < best["val"]:
            best["val"] = v
            n = export_lora(args.out, adapters, args.rank, args.alpha)
            print(f"  saved best checkpoint ({n} tensors) -> {args.out}", flush=True)
        return v

    metrics["step0_val_loss"] = run_val(0, "init")
    step, t0, done = 0, time.monotonic(), False
    rng = random.Random(SEED)
    for epoch in range(args.epochs):
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        acc, n_acc, loss_sum = None, 0, 0.0
        for j, idx in enumerate(order):
            set_grad_checkpoint(lm, True)
            x, y, m, rlen = to_arrays(train_rows[idx])
            loss, grads = vg(lm, x, y, m, rlen)
            mx.eval(loss, grads)
            loss_sum += loss.item()
            acc = grads if acc is None else tree_map(lambda a, b: a + b, acc, grads)
            n_acc += 1
            mx.eval(acc)
            mx.clear_cache()
            last = j == len(order) - 1
            if n_acc == args.grad_accum or last:
                g = tree_map(lambda a: a / n_acc, acc)
                g, gnorm = optim.clip_grad_norm(g, args.max_grad_norm)
                opt.update(lm, g)
                mx.eval(lm.parameters(), opt.state)
                step += 1
                rec = {"step": step, "epoch": epoch, "train_loss": loss_sum / n_acc, "grad_norm": float(gnorm.item()),
                       "lr": float(sched(step - 1)), "elapsed_s": round(time.monotonic() - t0, 1)}
                metrics["train_history"].append(rec)
                swap, swap_delta = check_swap(base_swap)
                print(f"[train] step={step}/{total_steps} ep={epoch} loss={rec['train_loss']:.4f} "
                      f"gnorm={rec['grad_norm']:.3f} peak={peak_gb():.1f}GB swap={swap:.0f}MiB (+{swap_delta:.0f})", flush=True)
                acc, n_acc, loss_sum = None, 0, 0.0
                mx.clear_cache()
                if args.max_steps and step >= args.max_steps:
                    done = True
                elif step % args.eval_every == 0 and not last:
                    run_val(step, "periodic")
            if done:
                break
        run_val(step, f"epoch{epoch + 1}")
        if done:
            break

    if best["val"] == float("inf"):  # no improvement over init / no val set: still export something loadable
        n = export_lora(args.out, adapters, args.rank, args.alpha)
        print(f"exported final adapters ({n} tensors)", flush=True)
    metrics.update({"best_val_loss": None if best["val"] == float("inf") else best["val"], "steps": step,
                    "peak_gb": peak_gb(), "wall_s": round(time.monotonic() - t0, 1)})
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"done: steps={step} best_val={metrics['best_val_loss']} out={args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
