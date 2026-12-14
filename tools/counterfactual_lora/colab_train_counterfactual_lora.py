#!/usr/bin/env python3
"""Colab A100 trainer: Experiment #3 Counterfactual State-Transition LoRA on the exact oQ3e CUDA trunk.

Loss per sequence:  CE_answer + 0.25*CE_witness + 0.10*L_flip   (pairs; L_flip = softplus(1 - logit_correct + logit_other) at the
first divergent response token, computed from the SAME forward pass => zero extra compute) ; anchors: assistant-only CE.
Update = 8 pairs (16 seqs) + 4 anchors = 20 sequences = 5 microbatches of 4 (2 whole pairs per pair-microbatch, 1 anchor microbatch),
AdamW(lr 7.5e-5, 25-step warmup, cosine -> 7.5e-6, wd 0.02, clip 1.0), 500 updates, validation every 50, best checkpoint kept.
A pre-flight gate (zero-B identity, golden parity vs the Metal engine, finite grads, peak VRAM, speed/CU projection) runs before step 1.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_cuda_trunk as T  # noqa: E402

W_WITNESS, W_FLIP = 0.25, 0.10
GIB = 2 ** 30


def log(msg: str) -> None:
    print(f"[cfl-train {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


# ==============================================================================================================
# data
# ==============================================================================================================
@dataclass
class Seq:
    ids: List[int]
    P: int  # prompt length
    resp: List[int]
    tc: int  # index of </think> inside resp (witness = resp[:tc], answer = resp[tc:])
    kind: str  # "pair" | "anchor"
    family: str = ""
    div: Optional[int] = None  # first divergent response index (pairs)
    partner_resp: Optional[List[int]] = None


def load_jsonl(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pair_to_seqs(rec: dict) -> List[Seq]:
    a, b = rec["members"]
    out = []
    for m, o in ((a, b), (b, a)):
        out.append(Seq(m["prompt_ids"] + m["response_ids"], len(m["prompt_ids"]), m["response_ids"], m["think_close"], "pair", rec["family"],
                       rec["first_div"], o["response_ids"]))
    return out


def anchor_to_seq(rec: dict) -> Seq:
    return Seq(rec["prompt_ids"] + rec["response_ids"], len(rec["prompt_ids"]), rec["response_ids"], rec["think_close"], "anchor", rec["anchor_type"])


def split_records(recs: List[dict]):
    return [r for r in recs if r["kind"] == "pair"], [r for r in recs if r["kind"] == "anchor"]


def update_schedule(n_pairs: int, n_anchors: int, updates: int, per_pairs: int, per_anchors: int, seed: int):
    """Epoch-1 schedule: every pair / anchor used once (500 x 8 = 4000 pairs, 500 x 4 = 2000 anchors)."""
    rng = random.Random(seed)
    pi, ai = list(range(n_pairs)), list(range(n_anchors))
    rng.shuffle(pi)
    rng.shuffle(ai)
    sched = []
    for u in range(updates):
        p = [pi[(u * per_pairs + k) % n_pairs] for k in range(per_pairs)]
        a = [ai[(u * per_anchors + k) % n_anchors] for k in range(per_anchors)]
        sched.append((p, a))
    return sched


def lr_at(u: int, total: int, lr: float, lr_min: float, warmup: int) -> float:
    if u < warmup:
        return lr * (u + 1) / warmup
    prog = (u - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))


# ==============================================================================================================
# forward + losses (importable on CPU for the unit tests)
# ==============================================================================================================
def _head_chunk(rows, tgt, ext, W):
    logits = (rows.to(W.dtype) @ W.t()).to(torch.float32)
    lse = torch.logsumexp(logits, dim=-1)
    return lse, logits.gather(1, tgt[:, None])[:, 0], logits.gather(1, ext[:, None])[:, 0], logits.argmax(-1)


def head_stats(rows, tgt, ext, W, chunk: int = 256, ckpt: bool = True):
    outs = [[], [], [], []]
    for i in range(0, rows.shape[0], chunk):
        a = (rows[i: i + chunk], tgt[i: i + chunk], ext[i: i + chunk], W)
        r = checkpoint(_head_chunk, *a, use_reentrant=False) if (ckpt and torch.is_grad_enabled()) else _head_chunk(*a)
        for o, x in zip(outs, r):
            o.append(x)
    return tuple(torch.cat(o) for o in outs)


def run_batch(model: T.Qwen4CudaTrunk, seqs: List[Seq], ple: T.PleTable, W: torch.Tensor, device, collect_argmax: bool = False,
              head_chunk: int = 256) -> dict:
    """One forward over `seqs` (pairs must be adjacent: [A1,B1,A2,B2,...]). Returns per-sequence loss pieces (graph attached)."""
    B = len(seqs)
    Tm = max(len(s.ids) for s in seqs)
    ids = torch.zeros(B, Tm, dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, : len(s.ids)] = torch.tensor(s.ids)
    lens = torch.tensor([len(s.ids) for s in seqs], device=device)
    pe = ple.embed([s.ids for s in seqs], Tm, device)
    hidden = model.forward_hidden(ids.to(device), lens, pe)
    rows, tgts, exts, sizes = [], [], [], []
    for b, s in enumerate(seqs):
        R = len(s.resp)
        rows.append(hidden[b, s.P - 1: s.P + R - 1])
        t = torch.tensor(s.resp, device=device)
        e = t.clone()
        if s.div is not None:
            e[s.div] = s.partner_resp[s.div]
        tgts.append(t)
        exts.append(e)
        sizes.append(R)
    lse, tl, el, am = head_stats(torch.cat(rows), torch.cat(tgts), torch.cat(exts), W, head_chunk)
    ce = lse - tl
    out = {"seq": []}
    off = 0
    for s, R in zip(seqs, sizes):
        c, tlg, elg, a = ce[off: off + R], tl[off: off + R], el[off: off + R], am[off: off + R]
        tgt = torch.tensor(s.resp, device=device)
        d = {"ce_all": c.mean(), "ce_wit": c[: s.tc].mean(), "ce_ans": c[s.tc:].mean(), "kind": s.kind, "family": s.family}
        if s.div is not None:
            d["flip"] = F.softplus(1.0 - (tlg[s.div] - elg[s.div]))
            d["div_ok"] = bool(a[s.div] == tgt[s.div])
        d["ans_exact"] = bool((a[s.tc:] == tgt[s.tc:]).all())
        d["all_exact"] = bool((a == tgt).all())
        d["n_tok"] = R
        out["seq"].append(d)
        off += R
    return out


def seq_loss(d: dict) -> torch.Tensor:
    if d["kind"] == "anchor":
        return d["ce_all"]
    return d["ce_ans"] + W_WITNESS * d["ce_wit"] + W_FLIP * d["flip"]


def microbatches(pair_seqs: List[List[Seq]], anchor_seqs: List[Seq], micro: int):
    mbs = []
    per = max(1, micro // 2)
    for i in range(0, len(pair_seqs), per):
        mbs.append([s for ps in pair_seqs[i: i + per] for s in ps])
    for i in range(0, len(anchor_seqs), micro):
        mbs.append(anchor_seqs[i: i + micro])
    return mbs


def train_update(model, ple, W, device, pair_seqs, anchor_seqs, micro: int) -> dict:
    """Accumulate gradients over the update's microbatches (loss normalised by total sequences). Returns scalar stats."""
    n_total = sum(len(p) for p in pair_seqs) + len(anchor_seqs)
    acc: Dict[str, float] = {"loss": 0.0, "ce_ans": 0.0, "ce_wit": 0.0, "flip": 0.0, "anchor_ce": 0.0}
    cnt = {"pair": 0, "anchor": 0}
    for mb in microbatches(pair_seqs, anchor_seqs, micro):
        r = run_batch(model, mb, ple, W, device)
        loss = sum(seq_loss(d) for d in r["seq"]) / n_total
        loss.backward()
        acc["loss"] += float(loss.detach())
        for d in r["seq"]:
            if d["kind"] == "pair":
                acc["ce_ans"] += float(d["ce_ans"].detach())
                acc["ce_wit"] += float(d["ce_wit"].detach())
                acc["flip"] += float(d["flip"].detach())
                cnt["pair"] += 1
            else:
                acc["anchor_ce"] += float(d["ce_all"].detach())
                cnt["anchor"] += 1
        del r, loss
    for k in ("ce_ans", "ce_wit", "flip"):
        acc[k] /= max(1, cnt["pair"])
    acc["anchor_ce"] /= max(1, cnt["anchor"])
    return acc


@torch.no_grad()
def evaluate(model, ple, W, device, val_pairs: List[dict], val_anchors: List[dict], batch_seqs: int = 8) -> dict:
    """Teacher-forced validation. Pair accuracy = BOTH members' answer tokens argmax-exact given the gold witness (== exact greedy
    answer decoding after the witness). Anchor CE = mean per-sequence assistant-only token CE."""
    model.eval()
    fam: Dict[str, List[bool]] = {}
    both, both_full, both_div, mem_acc, ce_ans, ce_wit, flips = [], [], [], [], [], [], []
    per = max(2, batch_seqs // 2 * 2)
    for i in range(0, len(val_pairs), per // 2):
        recs = val_pairs[i: i + per // 2]
        seqs = [s for r in recs for s in pair_to_seqs(r)]
        r = run_batch(model, seqs, ple, W, device)["seq"]
        for k, rec in enumerate(recs):
            a, b = r[2 * k], r[2 * k + 1]
            ok = a["ans_exact"] and b["ans_exact"]
            both.append(ok)
            both_full.append(a["all_exact"] and b["all_exact"])
            both_div.append(a["div_ok"] and b["div_ok"])
            mem_acc += [a["ans_exact"], b["ans_exact"]]
            fam.setdefault(rec["family"], []).append(ok)
            ce_ans += [float(a["ce_ans"]), float(b["ce_ans"])]
            ce_wit += [float(a["ce_wit"]), float(b["ce_wit"])]
            flips += [float(a["flip"]), float(b["flip"])]
    a_ce = []
    by_type: Dict[str, List[float]] = {}
    for i in range(0, len(val_anchors), batch_seqs):
        recs = val_anchors[i: i + batch_seqs]
        r = run_batch(model, [anchor_to_seq(x) for x in recs], ple, W, device)["seq"]
        for x, d in zip(recs, r):
            a_ce.append(float(d["ce_all"]))
            by_type.setdefault(x["anchor_type"], []).append(float(d["ce_all"]))
    model.train()
    mean = lambda v: float(np.mean(v)) if v else float("nan")  # noqa: E731
    return {"pair_both_correct": mean(both), "pair_member_correct": mean(mem_acc), "pair_both_div_correct": mean(both_div),
            "pair_both_full_exact": mean(both_full), "val_ce_answer": mean(ce_ans), "val_ce_witness": mean(ce_wit), "val_flip": mean(flips),
            "anchor_ce": mean(a_ce), "anchor_ce_by_type": {k: mean(v) for k, v in by_type.items()},
            "family_both_correct": {k: mean(v) for k, v in fam.items()}, "n_pairs": len(both), "n_anchors": len(a_ce)}


def stratified_subset(pairs: List[dict], n: int) -> List[dict]:
    if n >= len(pairs):
        return pairs
    by: Dict[str, List[dict]] = {}
    for p in pairs:
        by.setdefault(p["family"], []).append(p)
    per = max(1, n // max(1, len(by)))
    return [p for fam in sorted(by) for p in by[fam][:per]]


# ==============================================================================================================
# model / PLE setup
# ==============================================================================================================
def ensure_model(model_dir: Path, repo: str, rev: str) -> Path:
    if (model_dir / "model.safetensors.index.json").is_file():
        return model_dir
    from huggingface_hub import snapshot_download

    log(f"downloading {repo}@{rev} -> {model_dir} (~31 GB)")
    t0 = time.time()
    snapshot_download(repo, revision=rev, local_dir=str(model_dir), allow_patterns=["*.json", "*.safetensors"], max_workers=16)
    log(f"download done in {time.time() - t0:.0f}s")
    return model_dir


def cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64).reshape(-1), b.astype(np.float64).reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def golden_sequence(golden_dir: Path) -> list:
    """Token sequence the step0_* golden tensors correspond to: prompt + [first generated token].

    dump_golden.py prefills the prompt, then runs *decode step 0* on generated_ids[0] (position len(prompt)), so every
    step0_{layer_out_NN,final_mixed,logits} tensor is the state of that LAST token (with the prompt as context), NOT the last
    prompt token. Layout: layer_out = [hc=4, hid] flattened (8192); final_mixed = [hid] HC-mixer output (pre lm_head)."""
    ids = np.load(golden_dir / "prompt_ids.npy").astype(np.int64).reshape(-1).tolist()
    gen = np.load(golden_dir / "generated_ids.npy").astype(np.int64).reshape(-1)
    return ids + [int(gen[0])]


@torch.no_grad()
def golden_parity(model, ple_cfg_table: T.PleTable, W, device, golden_dir: Path) -> dict:
    """Compare against the Metal engine's recorded oQ3e reference (golden_ref/short_smoke_01).

    Forward prompt+[gen0]; the last row is compared with step0_layer_out_NN / step0_final_mixed / step0_logits (decode step 0 of
    gen0), and the second-to-last row (= last prompt token) with prefill_last_logits (top-1 must equal generated_ids[0])."""
    gen = np.load(golden_dir / "generated_ids.npy").astype(np.int64).reshape(-1)
    seq = golden_sequence(golden_dir)
    col: list = []
    t = torch.tensor(seq, device=device)[None]
    h = model.forward_hidden(t, torch.tensor([len(seq)], device=device), ple_cfg_table.embed([seq], len(seq), device), collect=col)
    lg = model.logits(h[0, -1:], W)[0].float().cpu().numpy()
    lg_prefill = model.logits(h[0, -2:-1], W)[0].float().cpu().numpy()
    layer_cos = []
    for l, hs in enumerate(col):
        p = golden_dir / f"step0_layer_out_{l:02d}.npy"
        if p.is_file():
            layer_cos.append(cos(hs[0].float().cpu().numpy(), np.load(p)))
    fm = golden_dir / "step0_final_mixed.npy"
    sl = golden_dir / "step0_logits.npy"
    if sl.is_file():
        ref_logits = np.load(sl).reshape(-1)
    elif fm.is_file():  # step0_logits.npy not shipped: rebuild the reference from the engine's own final-mixed row
        ref_logits = model.logits(torch.from_numpy(np.load(fm).reshape(1, -1)).to(device), W)[0].float().cpu().numpy()
    else:
        ref_logits = None
    top1 = int(lg.argmax())
    res = {"logit_cosine": cos(lg, ref_logits) if ref_logits is not None else None, "top1": top1,
           "golden_top1": int(gen[1]) if gen.size > 1 else int(ref_logits.argmax()) if ref_logits is not None else None,
           "layer_cos_min": min(layer_cos) if layer_cos else None, "layer_cos": [round(x, 5) for x in layer_cos]}
    res["top1_match"] = res["golden_top1"] is not None and top1 == res["golden_top1"]
    pl = golden_dir / "prefill_last_logits.npy"
    if pl.is_file():  # informational: the engine's M=40 prefill kernels are numerically looser than its M=1 decode path
        ref_pf = np.load(pl).reshape(-1)
        res["prefill_logit_cosine"] = cos(lg_prefill, ref_pf)
        res["prefill_top1_match"] = int(lg_prefill.argmax()) == int(gen[0])
        res["top1_match"] = bool(res["top1_match"] and res["prefill_top1_match"])
    if fm.is_file():
        res["final_mixed_cos"] = cos(h[0, -1].float().cpu().numpy(), np.load(fm))
    return res


class PreflightError(RuntimeError):
    pass


def preflight(model, ple, W, device, pair_recs, anchor_recs, args, metrics: dict, golden_dir: Optional[Path]) -> dict:
    """Fast gate before step 1: abort early (PreflightError) on any failure."""
    pf: dict = {}
    cuda = device.type == "cuda"
    init_state = model.lora_state()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    # 1) zero-B identity: LoRA(B=0) must reproduce the base logits bit-for-bit
    s0 = pair_to_seqs(pair_recs[0]) + [anchor_to_seq(anchor_recs[0])]
    with torch.no_grad():
        Tm = max(len(s.ids) for s in s0)
        ids = torch.zeros(len(s0), Tm, dtype=torch.long)
        for b, s in enumerate(s0):
            ids[b, : len(s.ids)] = torch.tensor(s.ids)
        lens = torch.tensor([len(s.ids) for s in s0], device=device)
        pe = ple.embed([s.ids for s in s0], Tm, device)
        hb = model.forward_hidden(ids.to(device), lens, pe)
        model.set_lora_enabled(False)
        h0 = model.forward_hidden(ids.to(device), lens, pe)
        model.set_lora_enabled(True)
        pf["zero_b_identity_max_abs"] = float((hb - h0).abs().max())
        pf["base_hidden_finite"] = bool(torch.isfinite(h0).all())
    if pf["zero_b_identity_max_abs"] != 0.0 or not pf["base_hidden_finite"]:
        raise PreflightError(f"zero-B identity failed: {pf}")
    # 2) golden parity vs the Metal engine reference (>= 99% logit cosine)
    if golden_dir is not None and (golden_dir / "prompt_ids.npy").is_file():
        gp = golden_parity(model, ple, W, device, golden_dir)
        pf["golden"] = gp
        log(f"golden parity: logit_cos={gp['logit_cosine']:.5f} top1_match={gp['top1_match']} layer_cos_min={gp['layer_cos_min']}")
        log(f"layer_cos[0..5] = {gp['layer_cos'][:5]} final_mixed_cos={gp.get('final_mixed_cos')} prefill_logit_cos={gp.get('prefill_logit_cosine')}")
        if gp["logit_cosine"] is None or gp["logit_cosine"] < args.min_logit_cos or not gp["top1_match"]:
            raise PreflightError(f"golden parity FAILED (cos {gp['logit_cosine']:.5f} < {args.min_logit_cos} or top1 mismatch): {gp}")
    else:
        log("WARNING: no golden reference provided; parity gate skipped")
        pf["golden"] = None
    # 3) finite grads + one timed update (first is warm-up)
    sched = update_schedule(len(pair_recs), len(anchor_recs), 3, args.pairs_per_update, args.anchors_per_update, args.seed + 1)
    times = []
    for u in range(2):
        p_idx, a_idx = sched[u]
        pair_seqs = [pair_to_seqs(pair_recs[i]) for i in p_idx]
        anchor_seqs = [anchor_to_seq(anchor_recs[i]) for i in a_idx]
        for p in model.lora_parameters():
            p.grad = None
        if cuda:
            torch.cuda.synchronize()
        t0 = time.time()
        st = train_update(model, ple, W, device, pair_seqs, anchor_seqs, args.micro)
        if cuda:
            torch.cuda.synchronize()
        times.append(time.time() - t0)
        grads = [p.grad for p in model.lora_parameters()]
        finite = all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
        gB = [p.grad.abs().max().item() for _, _, a in model.lora_index.values() for p in (a.B,)]
        pf[f"probe{u}"] = {"loss": st["loss"], "grads_finite": finite, "max_B_grad": max(gB), "min_B_grad_max": min(gB)}
        if not finite or not math.isfinite(st["loss"]):
            raise PreflightError(f"non-finite loss/grads at probe {u}: {pf}")
        if max(gB) == 0.0:
            raise PreflightError("all LoRA-B grads are exactly zero (graph disconnected?)")
        if u == 0:  # tiny SGD probe on B so that the A grads become informative on the next probe
            with torch.no_grad():
                for _, _, a in model.lora_index.values():
                    a.B.add_(a.B.grad, alpha=-1e-3)
    gA = [a.A.grad.abs().max().item() for _, _, a in model.lora_index.values()]
    pf["probe1_max_A_grad"] = max(gA)
    pf["A_grads_nonzero_after_probe"] = max(gA) > 0.0 and all(math.isfinite(x) for x in gA)
    if not pf["A_grads_nonzero_after_probe"]:
        raise PreflightError("LoRA-A grads vanished / non-finite after one B step")
    # restore pristine initialisation + clear grads
    model.load_lora_state(init_state)
    for p in model.lora_parameters():
        p.grad = None
    # 4) VRAM + speed + budget projection
    pf["s_per_update_warm"] = times[1]
    pf["s_per_update_cold"] = times[0]
    if cuda:
        pf["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / GIB
        pf["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
        if pf["peak_reserved_gib"] >= args.max_vram_gib:
            raise PreflightError(f"peak reserved VRAM {pf['peak_reserved_gib']:.1f} GiB >= {args.max_vram_gib} GiB")
    n_val = args.val_every and (args.updates // args.val_every + 1)
    val_seqs = 2 * min(len(pair_recs), args.val_pairs) + args.val_anchors
    est_val_s = val_seqs * (pf["s_per_update_warm"] / (2 * args.pairs_per_update + args.anchors_per_update)) * 0.34
    train_min = args.updates * pf["s_per_update_warm"] / 60.0
    val_min = (n_val or 0) * est_val_s / 60.0
    total_min = train_min + val_min
    pf["projected_train_min"], pf["projected_val_min"], pf["projected_total_min"] = train_min, val_min, total_min
    pf["projected_cu"] = total_min / 60.0 * args.cu_per_hour
    log(f"preflight: {pf['s_per_update_warm']:.2f}s/update warm; projected train {train_min:.0f} + val {val_min:.0f} = {total_min:.0f} min, "
        f"~{pf['projected_cu']:.1f} CU at {args.cu_per_hour} CU/h; peak VRAM {pf.get('peak_reserved_gib', 0):.1f} GiB reserved")
    if pf["s_per_update_warm"] > 60.0:
        raise PreflightError(f"{pf['s_per_update_warm']:.1f}s/update > hard speed ceiling 60.0s")
    if total_min > args.train_budget_min and not args.allow_slow:
        raise PreflightError(f"projected {total_min:.0f} min > train budget {args.train_budget_min} min")
    if pf["s_per_update_warm"] > args.max_s_per_update and not args.allow_slow:
        raise PreflightError(f"{pf['s_per_update_warm']:.1f}s/update > pilot gate {args.max_s_per_update}s (pass --allow-slow to override)")
    metrics["preflight"] = pf
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    return pf


# ==============================================================================================================
# main
# ==============================================================================================================
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/counterfactual_lora"))
    ap.add_argument("--model-dir", type=Path, default=Path("/content/oq3e"))
    ap.add_argument("--repo", default=T.PINNED_REPO)
    ap.add_argument("--rev", default=T.PINNED_REV)
    ap.add_argument("--golden-dir", type=Path, default=None)
    ap.add_argument("--updates", type=int, default=500)
    ap.add_argument("--pairs-per-update", type=int, default=8)
    ap.add_argument("--anchors-per-update", type=int, default=4)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--lr", type=float, default=7.5e-5)
    ap.add_argument("--lr-min", type=float, default=7.5e-6)
    ap.add_argument("--warmup", type=int, default=25)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--val-pairs", type=int, default=160, help="stratified validation pairs used for the periodic validations")
    ap.add_argument("--val-anchors", type=int, default=80)
    ap.add_argument("--seed", type=int, default=20261301)
    ap.add_argument("--min-vram-gib", type=float, default=38.0)
    ap.add_argument("--max-vram-gib", type=float, default=72.0)
    ap.add_argument("--min-logit-cos", type=float, default=0.99)
    ap.add_argument("--max-s-per-update", type=float, default=16.0)
    ap.add_argument("--allow-slow", action="store_true")
    ap.add_argument("--train-budget-min", type=float, default=140.0)
    ap.add_argument("--max-train-min", type=float, default=150.0, help="hard in-process cap on the training loop")
    ap.add_argument("--cu-per-hour", type=float, default=12.0, help="conservative A100 CU/h used only for the projection")
    ap.add_argument("--anchor-ce-max-ratio", type=float, default=1.05)
    ap.add_argument("--compute-dtype", choices=["bf16", "fp32"], default="bf16", help="dequantised-weight matmul dtype (fp32 = slow parity fallback)")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    t_start = time.time()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    vram = props.total_memory / GIB
    log(f"GPU {props.name} {vram:.1f} GiB bf16={torch.cuda.is_bf16_supported()}")
    if not torch.cuda.is_bf16_supported() or vram < args.min_vram_gib:
        raise SystemExit(f"need CUDA BF16 and >= {args.min_vram_gib} GiB VRAM (have {vram:.1f})")
    torch.backends.cuda.matmul.allow_tf32 = False  # fp32 islands (HC, router, LoRA) stay exact fp32
    torch.backends.cudnn.allow_tf32 = False
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict = {"args": {k: str(v) for k, v in vars(args).items()}, "status": "starting", "gpu": props.name, "vram_gib": vram, "history": [], "val": []}
    mpath = args.out_dir / "metrics.json"
    save_json(mpath, metrics)
    try:
        return _run(args, device, metrics, mpath, t_start)
    except PreflightError as e:
        metrics["status"] = "preflight_failed"
        metrics["error"] = str(e)
        save_json(mpath, metrics)
        log(f"PRE-FLIGHT ABORT: {e}")
        return 3
    except Exception as e:  # noqa: BLE001
        metrics["status"] = "error"
        metrics["error"] = repr(e)
        save_json(mpath, metrics)
        raise


def _run(args, device, metrics, mpath, t_start) -> int:
    train = load_jsonl(args.dataset_dir / "train.jsonl")
    val = load_jsonl(args.dataset_dir / "val.jsonl")
    pairs, anchors = split_records(train)
    vpairs, vanchors = split_records(val)
    log(f"dataset: train {len(pairs)} pairs + {len(anchors)} anchors; val {len(vpairs)} pairs + {len(vanchors)} anchors")
    assert max(len(s.ids) for r in pairs[:50] for s in pair_to_seqs(r)) <= 384
    metrics["data"] = {"train_pairs": len(pairs), "train_anchors": len(anchors), "val_pairs": len(vpairs), "val_anchors": len(vanchors)}
    model_dir = ensure_model(args.model_dir, args.repo, args.rev)
    src = T.ShardedSource(model_dir)
    cfg = T.TrunkConfig()
    t0 = time.time()
    model = T.build_trunk(src, cfg, device, with_lora=True, lora_seed=args.seed, log=log)
    model.set_compute_dtype(torch.bfloat16 if args.compute_dtype == "bf16" else torch.float32)
    torch.cuda.synchronize()
    log(f"trunk on device in {time.time() - t0:.0f}s: frozen packed {model.frozen_bytes() / GIB:.2f} GiB, allocated "
        f"{torch.cuda.memory_allocated() / GIB:.2f} GiB; LoRA modules={len(model.lora_index)} params={model.trainable_param_count()}")
    assert len(model.lora_index) == 100 and model.trainable_param_count() == 11_304_960 == T.expected_lora_trainable_params(cfg)
    ple_table = T.load_ple_table(src, cfg)
    corpus = [s.ids for r in train + val for s in (pair_to_seqs(r) if r["kind"] == "pair" else [anchor_to_seq(r)])]
    golden_dir = args.golden_dir
    if golden_dir is not None and (golden_dir / "prompt_ids.npy").is_file():
        corpus.append(golden_sequence(golden_dir))
    t0 = time.time()
    ple_table.build_cache(corpus, log=log)
    log(f"PLE cache built in {time.time() - t0:.0f}s")
    metrics["stage_s"] = {"load_and_ple": time.time() - t_start}
    W = model.head_weight()
    log(f"lm_head dequantised: {W.numel() * W.element_size() / GIB:.2f} GiB; allocated {torch.cuda.memory_allocated() / GIB:.2f} GiB")

    vp_sub = stratified_subset(vpairs, args.val_pairs)
    va_sub = vanchors[: args.val_anchors]
    if not args.skip_preflight:
        preflight(model, ple_table, W, device, pairs, anchors, args, metrics, golden_dir)
        save_json(mpath, metrics)
    if args.preflight_only:
        metrics["status"] = "preflight_ok"
        save_json(mpath, metrics)
        log("preflight-only: done")
        return 0

    # ---- baseline validation (initial anchor CE is the preservation reference) ----
    t0 = time.time()
    base = evaluate(model, ple_table, W, device, vp_sub, va_sub)
    base["update"] = 0
    base["val_wall_s"] = time.time() - t0
    metrics["baseline"] = base
    metrics["val"].append(base)
    log(f"baseline val: both_correct={base['pair_both_correct']:.3f} member={base['pair_member_correct']:.3f} anchor_ce={base['anchor_ce']:.4f} "
        f"({base['val_wall_s']:.0f}s)")
    save_json(mpath, metrics)
    anchor_ce0 = base["anchor_ce"]

    params = model.lora_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.wd)
    sched = update_schedule(len(pairs), len(anchors), args.updates, args.pairs_per_update, args.anchors_per_update, args.seed)
    best = {"score": (-1.0, 0.0), "update": 0}
    best_path = args.out_dir / "lora_best.pt"
    torch.save(model.lora_state(), best_path)  # update-0 (identity) fallback
    metrics["status"] = "training"
    t_train = time.time()
    model.train()
    ema = None
    for u in range(args.updates):
        if (time.time() - t_train) / 60.0 > args.max_train_min:
            log(f"in-process training cap {args.max_train_min} min reached at update {u}; stopping early")
            metrics["stopped_early_at"] = u
            break
        lr = lr_at(u, args.updates, args.lr, args.lr_min, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        p_idx, a_idx = sched[u]
        pair_seqs = [pair_to_seqs(pairs[i]) for i in p_idx]
        anchor_seqs = [anchor_to_seq(anchors[i]) for i in a_idx]
        opt.zero_grad(set_to_none=True)
        t0 = time.time()
        st = train_update(model, ple_table, W, device, pair_seqs, anchor_seqs, args.micro)
        gn = float(torch.nn.utils.clip_grad_norm_(params, args.clip))
        if not math.isfinite(gn):
            raise RuntimeError(f"non-finite grad norm at update {u}")
        opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        ema = dt if ema is None else 0.9 * ema + 0.1 * dt
        rec = {"update": u + 1, "lr": lr, "grad_norm": gn, "s": dt, **st}
        metrics["history"].append(rec)
        if (u + 1) % 5 == 0 or u < 3:
            eta = (args.updates - u - 1) * ema / 60.0
            log(f"upd {u + 1}/{args.updates} loss={st['loss']:.4f} ans={st['ce_ans']:.3f} wit={st['ce_wit']:.3f} flip={st['flip']:.3f} "
                f"anc={st['anchor_ce']:.3f} gn={gn:.3f} lr={lr:.2e} {dt:.1f}s eta~{eta:.0f}m mem={torch.cuda.max_memory_reserved() / GIB:.1f}GiB")
        if (u + 1) % args.val_every == 0 or (u + 1) == args.updates:
            full = (u + 1) == args.updates
            t0 = time.time()
            v = evaluate(model, ple_table, W, device, vpairs if full else vp_sub, vanchors if full else va_sub)
            v["update"], v["val_wall_s"], v["full_val"] = u + 1, time.time() - t0, full
            guard = v["anchor_ce"] <= args.anchor_ce_max_ratio * anchor_ce0
            v["anchor_guard_ok"] = guard
            metrics["val"].append(v)
            score = (v["pair_both_correct"] if guard else v["pair_both_correct"] - 10.0, -v["anchor_ce"])
            improved = score > best["score"]
            if improved:
                best = {"score": score, "update": u + 1}
                torch.save(model.lora_state(), best_path)
            log(f"VAL@{u + 1}: both_correct={v['pair_both_correct']:.3f} (base {base['pair_both_correct']:.3f}) member={v['pair_member_correct']:.3f} "
                f"anchor_ce={v['anchor_ce']:.4f} ({v['anchor_ce'] / anchor_ce0 * 100:.1f}% of init, guard={'ok' if guard else 'FAIL'}) "
                f"{'*BEST*' if improved else ''} ({v['val_wall_s']:.0f}s)")
            metrics["best"] = {"update": best["update"], "score": list(best["score"])}
            save_json(mpath, metrics)
    # ---- export best ----
    model.load_lora_state(torch.load(best_path))
    out_st = args.out_dir / "lora_r16.safetensors"
    n_t = T.export_engine_lora(model, out_st)
    val_info = T.validate_engine_lora(out_st, cfg)
    sha = hashlib.sha256(out_st.read_bytes()).hexdigest()
    bestv = next((v for v in metrics["val"] if v.get("update") == best["update"]), base)
    d_acc = bestv["pair_both_correct"] - base["pair_both_correct"]
    gate = {"pair_both_correct_gain_pp": 100 * d_acc, "gain_ge_5pp": d_acc >= 0.05, "anchor_ce_ratio": bestv["anchor_ce"] / anchor_ce0,
            "anchor_ce_le_105pct": bestv["anchor_ce"] <= 1.05 * anchor_ce0}
    metrics.update({"status": "done", "export": {"path": str(out_st), "tensors": n_t, "validated": val_info, "sha256": sha}, "pilot_gate": gate,
                    "total_wall_s": time.time() - t_start, "train_wall_s": time.time() - t_train})
    save_json(mpath, metrics)
    log(f"DONE best update {best['update']}: gate={gate}; exported {n_t} tensors sha={sha[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
