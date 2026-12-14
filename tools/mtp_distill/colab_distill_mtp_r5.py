#!/usr/bin/env python3
"""R5 conservative R3-warm-start MTP distillation (Colab-side).

Fixes the R4 failure mode (kmax=4 diluted the production K=3 gradient; lr 1.5e-5 with no EMA regressed val 1.5801 -> 1.5896):
  * warm-start from artifacts/distill_r3/mtp_override.safetensors; the step-0 val score is measured BEFORE any gradient step,
    so R3 is the exact baseline of every comparison;
  * production kmax=3, depth weights (1.0, 0.7, 0.5), self-rollout KL (teacher-forced with prob --forced-prob) against production-trunk
    (z5_o5 + ST1) traces dumped by tools/dump_mtp_traces --format q4m2;
  * EMA of all trainable tensors (decay 0.995) updated EVERY optimizer step; raw AND EMA weights are scored on the held-out val split
    (the LAST --val-count=40 traces == the 40 val prompts of make_train_prompts_r5.py) every --eval-every=20 steps;
  * lr 8e-6 (15-step linear warmup -> cosine to 1e-6), L2 anchor to the R3 weights (anchor_wd 0.02), grad-clip 0.5, 200 steps;
  * strict gate: a checkpoint is exported ONLY if min(raw_val, ema_val) < step0_val (by > gate_min_delta=1e-5, i.e. above fp32
    round-off; the re-quantized export, reloaded and re-scored, must still be < step0_val). Otherwise NO mtp_override is written and distill_metrics.json says improved=false.

Export format is exactly qwen4_mtp_torch.MtpHeadTorch.export_override (U32 weights + BF16 scales/biases, same names/bits/groups as src/mtp.mm loads).

  python colab_distill_mtp_r5.py --pack mtp_base_pack.safetensors --traces traces_r5.bin --golden mtp_golden_r5.bin \
      --init-override init_override.safetensors --out-dir out
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_distill_mtp as D  # noqa: E402
import qwen4_mtp_torch as Q  # noqa: E402

KMAX = 3
DEPTH_WEIGHTS = (1.0, 0.7, 0.5)
assert D.depth_weights(KMAX) == DEPTH_WEIGHTS

DEFAULTS = dict(
    steps=200, lr=8e-6, lr_min=1e-6, warmup_steps=15, anchor_wd=0.02, grad_clip=0.5, ema_decay=0.995, eval_every=20,
    kmax=KMAX, val_count=40, expect_seqs=200, grad_accum=4, forced_prob=0.35, max_len=2048, seed=1234, act_fmt="fp16",
    temperature=1.0, top_k=20, top_p=0.95, time_budget_s=0.0, gate_min_delta=1e-5,
)


# --------------------------------------------------------------------------------------------------------------
# pure helpers (unit-tested on synthetic tensors)
# --------------------------------------------------------------------------------------------------------------
def lr_at(step: int, steps: int, lr: float, lr_min: float, warmup: int) -> float:
    """Linear warmup (step/warmup * lr) for step <= warmup, then cosine lr -> lr_min at step == steps."""
    if step <= warmup:
        return lr * float(step) / max(1, warmup)
    prog = min(1.0, float(step - warmup) / max(1, steps - warmup))
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * prog))


def val_score(ev: dict, kmax: int = KMAX) -> float:
    """Depth-weighted KL (lower is better): sum_k w_k * kl_k with w = (1.0, 0.7, 0.5)."""
    w = D.depth_weights(kmax)
    return float(sum(w[k - 1] * ev.get(f"kl{k}", float("inf")) for k in range(1, kmax + 1)))


def accept_proxy(ev: dict, kmax: int = KMAX) -> float:
    """Expected accepted draft tokens per verify (chain survival): a1 + a1*a2 + a1*a2*a3, a_k = exact expected acceptance at depth k."""
    tot, surv = 0.0, 1.0
    for k in range(1, kmax + 1):
        surv *= float(ev.get(f"exp_acc{k}", 0.0))
        tot += surv
    return tot


def anchor_penalty(params, anchors, wd: float) -> torch.Tensor:
    """0.5 * wd * sum ||p - p0||^2 (gradient wd * (p - p0))."""
    return 0.5 * wd * sum((p - p0).pow(2).sum() for p, p0 in zip(params, anchors))


class Ema:
    """Exponential moving average over every trainable tensor (weights, scales, biases). Initialised to the CURRENT weights
    (== the R3 warm-start), updated with shadow = decay*shadow + (1-decay)*param after every optimizer step."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().cpu().double().clone() for k, v in model.state_dict().items()}  # fp64 on CPU: no round-off drift, MPS-safe

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach().cpu().double(), alpha=1.0 - self.decay)

    @contextlib.contextmanager
    def applied(self, model: torch.nn.Module):
        """Temporarily load the EMA weights into the model (raw weights restored on exit)."""
        raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
        dev = next(iter(raw.values())).device if raw else torch.device("cpu")
        model.load_state_dict({k: v.to(dtype=raw[k].dtype).to(device=dev) for k, v in self.shadow.items()})
        model.clear_cache()
        try:
            yield
        finally:
            model.load_state_dict(raw)
            model.clear_cache()


def snapshot(model: torch.nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def split_traces(seqs: list, val_count: int, kmax: int = KMAX):
    """Trace order == prompt order (train rows first, the LAST val_count are the held-out val prompts)."""
    if val_count < 1 or len(seqs) <= val_count:
        raise SystemExit(f"need > {val_count} traces, got {len(seqs)}")
    ok = lambda s: D.seq_total_len(s) >= kmax + 2  # noqa: E731
    return [s for s in seqs[:-val_count] if ok(s)], [s for s in seqs[-val_count:] if ok(s)]


# --------------------------------------------------------------------------------------------------------------
# core loop
# --------------------------------------------------------------------------------------------------------------
def run_r5(model: Q.MtpHeadTorch, train_seqs: list, val_seqs: list, cfg: dict, dev, log=print) -> dict:
    """Returns {"metrics": {...}, "best_state": state_dict|None, "best_source": "raw"|"ema"|None}. `model` must already hold the
    R3 warm-start; nothing is updated before step0_val is measured."""
    c = {**DEFAULTS, **cfg}
    assert c["kmax"] == KMAX
    rng = random.Random(c["seed"])
    sampling = dict(temperature=c["temperature"], top_k=c["top_k"], top_p=c["top_p"])
    ev_fn = lambda: D.evaluate(model, val_seqs, c["act_fmt"], sampling, c["max_len"], KMAX, dev)  # noqa: E731

    # ---- step 0: R3 baseline, BEFORE any gradient update ----
    step0_ev = ev_fn()
    step0_val, step0_proxy = val_score(step0_ev), accept_proxy(step0_ev)
    log(f"[eval] step=0 (R3 warm-start) val={step0_val:.4f} accept_proxy={step0_proxy:.4f} {step0_ev}")
    state0 = snapshot(model)

    ap_w = list(model.plist.parameters())
    ap_sb = list(model.slist.parameters()) + list(model.blist.parameters())
    p0_w = [p.detach().clone() for p in ap_w]
    opt = torch.optim.AdamW([{"params": ap_w, "lr": c["lr"]}, {"params": ap_sb, "lr": c["lr"] * 0.25}], weight_decay=0.0, betas=(0.9, 0.98))
    ema = Ema(model, c["ema_decay"])

    hist, evals = [], [{"step": 0, "raw_val": step0_val, "ema_val": step0_val, "raw": step0_ev, "ema": step0_ev}]
    best = {"val": step0_val, "step": 0, "source": None, "state": None, "ev": None}
    best_raw_val = best_ema_val = None
    skipped, last_eval_step, t0 = 0, 0, time.time()

    def do_eval(step: int):
        nonlocal best_raw_val, best_ema_val, last_eval_step
        raw_ev = ev_fn()
        with ema.applied(model):
            ema_ev = ev_fn()
        rv, evl = val_score(raw_ev), val_score(ema_ev)
        best_raw_val = rv if best_raw_val is None else min(best_raw_val, rv)
        best_ema_val = evl if best_ema_val is None else min(best_ema_val, evl)
        evals.append({"step": step, "raw_val": rv, "ema_val": evl, "raw": raw_ev, "ema": ema_ev})
        cand, src = (evl, "ema") if evl <= rv else (rv, "raw")
        # strict selection gate: must beat the R3 baseline AND any earlier winner
        gate = math.isfinite(cand) and cand < step0_val - c["gate_min_delta"] and cand < best["val"]
        if gate:
            if src == "ema":
                with ema.applied(model):
                    st = snapshot(model)
            else:
                st = snapshot(model)
            best.update(val=cand, step=step, source=src, state=st, ev=ema_ev if src == "ema" else raw_ev)
        log(f"[eval] step={step} raw_val={rv:.4f} ema_val={evl:.4f} (step0={step0_val:.4f}) best={best['val']:.4f}@{best['step']}/{best['source']} {'*GATE*' if gate else ''}")
        last_eval_step = step

    ga = max(1, c["grad_accum"])
    for step in range(1, c["steps"] + 1):
        cur = lr_at(step, c["steps"], c["lr"], c["lr_min"], c["warmup_steps"])
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = cur, cur * 0.25
        opt.zero_grad(set_to_none=True)
        step_loss, st, bad = 0.0, {}, False
        for _ in range(ga):
            seq = train_seqs[rng.randrange(len(train_seqs))]
            tl = D.seq_total_len(seq)
            L = min(tl, c["max_len"])
            ex = D.make_example(seq, c["act_fmt"], sampling, tl - L, L, dev)  # slice from the END: every decode row kept
            model.clear_cache()
            loss, st = D.multi_step_loss(model, ex, KMAX, DEPTH_WEIGHTS, forced=rng.random() < c["forced_prob"])
            if c["anchor_wd"] > 0.0:
                loss = loss + anchor_penalty(ap_w, p0_w, c["anchor_wd"])
            if not torch.isfinite(loss):
                bad = True
                break
            (loss / ga).backward()
            step_loss += float(loss.detach()) / ga
        gnorm = float("nan")
        if not bad:
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"]))
            bad = not math.isfinite(gnorm)
        if bad:  # never apply a non-finite update
            skipped += 1
            opt.zero_grad(set_to_none=True)
        else:
            opt.step()
        ema.update(model)  # EMA every step (shadow == weights until the first real update)
        hist.append({"step": step, "loss": step_loss, "lr": cur, "grad_norm": gnorm, "skipped": bad, **st})
        if step % 10 == 0 or step == 1:
            log(f"[train] {step}/{c['steps']} lr={cur:.2e} loss={step_loss:.4f} gnorm={gnorm:.3f} " + " ".join(f"{k}={v:.3f}" for k, v in st.items() if k.startswith(("kl", "exp_acc"))))
        if step % max(1, c["eval_every"]) == 0:
            do_eval(step)
        if c["time_budget_s"] and time.time() - t0 > c["time_budget_s"]:
            log("[train] time budget reached")
            break
    if hist and last_eval_step != hist[-1]["step"]:
        do_eval(hist[-1]["step"])

    metrics = {
        "step0_val": step0_val, "step0_eval": step0_ev, "step0_accept_proxy": step0_proxy,
        "best_raw_val": best_raw_val, "best_ema_val": best_ema_val,
        "best_step": best["step"], "best_source": best["source"], "best_val": best["val"],
        "gate_passed": best["state"] is not None,
        "val_accept_proxy": accept_proxy(best["ev"]) if best["ev"] is not None else step0_proxy,
        "eval_history": evals, "history_tail": hist[-50:], "skipped_steps": skipped, "steps_run": len(hist),
        "depth_weights": list(DEPTH_WEIGHTS), "ema_decay": c["ema_decay"], "gate_min_delta": c["gate_min_delta"],
    }
    return {"metrics": metrics, "best_state": best["state"], "best_source": best["source"], "state0": state0}


# --------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--golden", default=None)
    ap.add_argument("--init-override", required=True, help="R3 mtp_override.safetensors (warm-start AND L2 anchor AND step-0 baseline)")
    ap.add_argument("--out-dir", default="out")
    for k, v in DEFAULTS.items():
        if k == "kmax":
            ap.add_argument("--kmax", type=int, default=KMAX, choices=[KMAX], help="production K=3 only")
        elif isinstance(v, str):
            ap.add_argument("--" + k.replace("_", "-"), default=v)
        else:
            ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    ap.add_argument("--no-qat", action="store_true")
    ap.add_argument("--parity-threshold", type=float, default=0.99)
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--no-parity-gate", action="store_true", help="DANGEROUS")
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = args.device
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ov_path = out / "mtp_override.safetensors"
    if ov_path.exists():
        ov_path.unlink()  # a stale file must never be mistaken for an R5 result
    metrics: dict = {"args": vars(args), "device": dev, "improved": False}
    t0 = time.time()

    pack = Q.Pack.load(Path(args.pack))
    exp_dt = torch.bfloat16 if (dev != "cuda" or torch.cuda.is_bf16_supported()) else torch.float16
    model = Q.MtpHeadTorch(pack, device=dev, qat=not args.no_qat, expert_dtype=exp_dt)
    print(f"[load] {time.time() - t0:.1f}s experts={model.n_experts} expert_dtype={exp_dt} trainable_tensors={len(model.names)}")

    model.load_override(args.init_override)
    print(f"[init] warm-start from {args.init_override}")

    if args.golden:  # Step-0 golden parity gate on the loaded R3 warm-start model (or base if golden matches base)
        par = Q.golden_parity(model, Q.read_golden(args.golden), args.act_fmt, args.parity_threshold)
        metrics["parity"] = par
        (out / "distill_metrics.json").write_text(json.dumps(metrics, indent=1))
        if not par["pass"] and not args.no_parity_gate:
            print("[parity] FAILED: refusing to train", file=sys.stderr)
            return 2
    elif not args.no_parity_gate:
        print("[parity] --golden missing: refusing to train without the Step-0 gate", file=sys.stderr)
        return 2
    if args.parity_only:
        return 0
    seqs = Q.read_traces(args.traces)
    if args.expect_seqs and len(seqs) != args.expect_seqs:
        print(f"[data] expected {args.expect_seqs} traces (160 train + 40 val), got {len(seqs)}", file=sys.stderr)
        return 3
    train_seqs, val_seqs = split_traces(seqs, args.val_count)
    print(f"[data] train_seqs={len(train_seqs)} val_seqs={len(val_seqs)} (val = last {args.val_count} traces)")
    metrics["n_train"], metrics["n_val"] = len(train_seqs), len(val_seqs)

    res = run_r5(model, train_seqs, val_seqs, {k: getattr(args, k) for k in DEFAULTS}, dev)
    metrics.update(res["metrics"])
    sampling = dict(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    step0_val = metrics["step0_val"]
    metrics["kl_before"] = metrics["step0_eval"]

    if res["best_state"] is None:
        print(f"[gate] NO candidate beat step0_val={step0_val:.4f} (best_raw={metrics['best_raw_val']}, best_ema={metrics['best_ema_val']}): not exporting; R3 stays")
        metrics["improved"] = False
    else:
        model.load_state_dict({k: v.to(dev) for k, v in res["best_state"].items()})
        model.clear_cache()
        tensors = model.export_override()
        Q.st_write(ov_path, tensors, {"format": "mlx", "producer": "mtp_distill_r5"})
        worst = 0.0
        for name, (bits, gs, K, N) in model.meta.items():
            dq = Q.dequantize_mlx_affine(tensors[name + ".weight"][2], tensors[name + ".scales"][2], tensors[name + ".biases"][2], bits, gs, K)
            qi = model.qindex[name]
            ref = Q.fake_quant_sb(model.plist[model.index[name]].detach().cpu(), model.slist[qi].detach().cpu(), model.blist[qi].detach().cpu(), bits, gs)
            worst = max(worst, float((dq - ref).abs().max()))
        # reload the artifact exactly as the engine will see it and re-score on val
        model.load_override(str(ov_path))
        exp_ev = D.evaluate(model, val_seqs, args.act_fmt, sampling, args.max_len, KMAX, dev)
        exp_val = val_score(exp_ev)
        metrics.update(val_exported=exp_val, kl_after=exp_ev, export_max_dequant_err_vs_qat=worst,
                       override_bytes=ov_path.stat().st_size, override_tensors=len(tensors),
                       override_sha256=hashlib.sha256(ov_path.read_bytes()).hexdigest())
        if exp_val < step0_val - args.gate_min_delta:
            metrics["improved"] = True
            metrics["val_accept_proxy"] = accept_proxy(exp_ev)
            print(f"[done] improved: step0={step0_val:.4f} -> exported={exp_val:.4f} (selected {res['best_source']}@{metrics['best_step']}), accept_proxy {metrics['step0_accept_proxy']:.4f} -> {metrics['val_accept_proxy']:.4f}")
        else:
            ov_path.unlink()
            metrics["improved"] = False
            print(f"[gate] re-quantized export regressed ({exp_val:.4f} >= step0 {step0_val:.4f}); override discarded")
    metrics["elapsed_s"] = time.time() - t0
    (out / "distill_metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"[metrics] improved={metrics['improved']} step0_val={step0_val:.4f} best_raw_val={metrics['best_raw_val']} best_ema_val={metrics['best_ema_val']} val_accept_proxy={metrics['val_accept_proxy']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
