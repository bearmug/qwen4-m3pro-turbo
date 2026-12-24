#!/usr/bin/env python3
"""Loop 2 — Rescue-to-Absorption Diagnostic Pilot: QSA-Only (Q/V) LoRA + KL Anchor on Exact oQ3e.

Implements gpt-6.3-astra's preregistered anti-overfit, anti-collapse design directly on
`qwen4_cuda_trunk.py` (stock oQ3e, 30 GDN layers + 256 MoE experts 100% FROZEN):
  - Targets ONLY QSA `q_proj` and `v_proj` across the 10 full-attention layers
    (rank=4, alpha=8 => scale=2.0, dropout=0.05, LR=2e-5, grad_clip=1.0, 1 epoch).
  - Pre-flight Zero-B Identity Gate: asserts max_logit_diff == 0.0 before step 1.
  - Training data: assistant-only verified final code from Track A rescued wins + Loop 3 AZR
    verified wins (excluding private reasoning & failed attempts) mixed with >=25% verified
    Qwen-solo replay anchors.
  - Loss: per-example normalized assistant CE + 0.1 * KL(p_base || p_adapted) on replay anchors
    (computed via toggling `set_lora_enabled(False)` in-place -> zero duplicate VRAM!).
  - Strict paired held-out evaluation (`base` vs `adapted`) on disjoint unseen tasks measuring
    pass rate, median <think> token count, and regression gate.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path("/content/repo")
if not REPO.exists():
    REPO = Path("/home/antigravity/qwen4-m3pro-turbo")
for p in (
    REPO / "tools",
    REPO / "tools" / "counterfactual_lora",
    REPO / "tools" / "pareto_2bit",
    REPO / "tools" / "pareto_2bit_mech",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def attach_qsa_qv_lora(model, rank: int = 4, alpha: float = 8.0, dropout_p: float = 0.05, seed: int = 42) -> int:
    """Attach tiny LoRA ONLY to QSA q_proj and v_proj (all 30 GDN layers & 256 MoE experts frozen)."""
    import qwen4_cuda_trunk as T
    gen = torch.Generator().manual_seed(seed)
    scale = alpha / float(rank)
    model.lora_index = {}
    for blk in model.layers:
        if blk.kind != "qsa":
            continue
        for proj_name, lin in (("q_proj", blk.attn.q_proj), ("v_proj", blk.attn.v_proj)):
            dev = lin.pw.w.device
            ad = T.LoraAdapter(lin.K, lin.N, rank, scale, 0.01, gen).to(dev)
            if dropout_p > 0.0:
                ad._drop = nn.Dropout(p=dropout_p)
                orig_fwd = ad.forward

                def _drop_fwd(x, _orig=orig_fwd, _d=ad._drop):
                    return _orig(_d(x) if ad.training else x)

                ad.forward = _drop_fwd
            lin.lora = ad
            lin.lora_enabled = True
            model.lora_index[f"{T.LORA_PREFIX}{blk.idx}.self_attn.{proj_name}"] = (blk.idx, proj_name, ad)
    return len(model.lora_index)


def encode_chat_pair(fast_tok, encoder_cls, prompt: str, response: str) -> Tuple[List[int], int]:
    """Encode (user prompt, assistant response) using Qwen4ChatEncoder; return (full_ids, prompt_len)."""
    enc = encoder_cls(fast_tok)
    p_segs = enc.encode([{"role": "user", "content": prompt}], add_generation_prompt=True, reasoning_effort="low")
    p_ids: List[int] = []
    for seg in p_segs:
        if seg.text:
            p_ids.extend(fast_tok.tokenize_segment(seg.text, allow_special=seg.allow_special))
    # Close empty think block before verified final code (assistant-only clean code target)
    THINK_CLOSE = 248069
    EOS_IM_END = 248046
    r_ids = [THINK_CLOSE] + fast_tok.tokenize_segment("\n" + response.strip() + "\n", allow_special=False) + [EOS_IM_END]
    return p_ids + r_ids, len(p_ids)


def extract_py_block(raw: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", raw, re.S)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    return raw.strip() + "\n"


def eval_python_task_code(task: Dict[str, Any], code: str, timeout_s: int = 12) -> bool:
    """Grade generated Python code against task's independent hidden LCB v6 test suite."""
    with tempfile.TemporaryDirectory(prefix="l2_grd_") as td:
        tdp = Path(td)
        (tdp / "solution.py").write_text(code, encoding="utf-8")
        tdir = tdp / "tests"
        tdir.mkdir(exist_ok=True)
        (tdir / "_hidden_cases.json").write_text(json.dumps(task["private_cases"]), encoding="utf-8")
        (tdir / "test_hidden_runner.py").write_text(task["hidden_test_py"], encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "tests/test_hidden_runner.py"], cwd=td, capture_output=True, text=True, timeout=timeout_s)
            return p.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def run_absorption_pilot(args) -> Dict[str, Any]:
    import qwen4_cuda_trunk as T
    from cached_decoder import CachedQwen4Decoder, DynamicPleTable, THINK_CLOSE, EOS_TOKENS, ThinkGuard, enable_dense_weight_cache, disable_dense_weight_cache
    from qwen4_chat_helper import load_encoding
    from huggingface_hub import snapshot_download

    oq3e_dir = Path(args.work_dir) / "qwen4_oq3e"
    if not (oq3e_dir / "config.json").exists():
        print(f"[Loop2] Downloading {T.PINNED_REPO}@{T.PINNED_REV[:12]} -> {oq3e_dir}", flush=True)
        snapshot_download(repo_id=T.PINNED_REPO, revision=T.PINNED_REV, local_dir=str(oq3e_dir), ignore_patterns=["*.md", "*.txt"])

    fast_tok, encoder_cls = load_encoding(oq3e_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = T.TrunkConfig()
    src = T.ShardedSource(oq3e_dir)
    model = T.build_trunk(src, cfg, device=device, with_lora=False, log=lambda m: print(m, flush=True))
    ple_table = T.load_ple_table(src, cfg)
    dyn_ple = DynamicPleTable(ple_table)

    n_adapters = attach_qsa_qv_lora(model, rank=args.rank, alpha=args.alpha, dropout_p=0.05, seed=42)
    n_params = model.trainable_param_count()
    print(f"[Loop2] Attached QSA-only Q/V LoRA: {n_adapters} adapters, {n_params:,} trainable params (GDN & MoE 100% frozen)", flush=True)

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    train_rescues = dataset["train_rescues"]
    train_replays = dataset["train_replays"]
    eval_holdout = dataset["eval_holdout"]
    eval_regression = dataset["eval_regression"]
    print(f"[Loop2] Split sizes: train_rescues={len(train_rescues)} train_replays={len(train_replays)} holdout={len(eval_holdout)} reg={len(eval_regression)}", flush=True)

    # Helper to run differentiable forward logits ONLY on the sliced response span (uses grad_checkpoint=True)
    def trunk_logits(ids_seq: List[int], resp_start: int = 0) -> torch.Tensor:
        ids_t = torch.tensor([ids_seq], dtype=torch.long, device=device)
        lengths_t = torch.tensor([len(ids_seq)], dtype=torch.long, device=device)
        ple_e = dyn_ple.embed_sequence(ids_seq, device)
        mixed = model.forward_hidden(ids_t, lengths_t, ple_e)  # [1, T, hid], uses grad_checkpoint=True
        sl = mixed[0, resp_start : len(ids_seq) - 1]
        return model.logits(sl)  # [resp_len, V] fp32

    # Pre-flight Zero-B Identity Gate (always checked BEFORE loading or training)
    sample_ids, sample_plen = encode_chat_pair(fast_tok, encoder_cls, train_replays[0]["prompt"], train_replays[0]["code"])
    sample_ids = sample_ids[: min(len(sample_ids), 256)]
    sample_start = max(0, min(sample_plen - 1, len(sample_ids) - 16))
    with torch.no_grad():
        model.set_lora_enabled(False)
        l0 = trunk_logits(sample_ids, resp_start=sample_start)
        model.set_lora_enabled(True)
        l1 = trunk_logits(sample_ids, resp_start=sample_start)
        zero_b_diff = float((l0 - l1).abs().max().item())
        del l0, l1
    print(f"[Loop2] Pre-flight Zero-B identity max_abs_diff = {zero_b_diff:.8f}", flush=True)
    if zero_b_diff > 1e-5:
        raise RuntimeError(f"Zero-B identity failed: {zero_b_diff}")

    # Build tokenized training examples (capped at max_seq_len=1536 for clean L4/A100 VRAM)
    train_items = []
    for ex in train_rescues:
        ids, plen = encode_chat_pair(fast_tok, encoder_cls, ex["prompt"], ex["code"])
        if len(ids) <= args.max_seq_len and len(ids) > plen + 4:
            train_items.append({"ids": ids, "plen": plen, "is_replay": False, "id": ex.get("id", "rescue")})
    for ex in train_replays:
        ids, plen = encode_chat_pair(fast_tok, encoder_cls, ex["prompt"], ex["code"])
        if len(ids) <= args.max_seq_len and len(ids) > plen + 4:
            train_items.append({"ids": ids, "plen": plen, "is_replay": True, "id": ex.get("id", "replay")})

    train_logs = []
    if args.adapter_in and Path(args.adapter_in).exists():
        st = torch.load(args.adapter_in, map_location=device, weights_only=True)
        model.load_lora_state(st)
        train_s = 0.0
        print(f"[Loop2] Loaded pre-trained LoRA adapter from {args.adapter_in}", flush=True)
    else:
        print(f"[Loop2] Tokenized {len(train_items)} training items; starting QSA-only LoRA training ({args.epochs} epoch(s), lr={args.lr})...", flush=True)
        opt = torch.optim.AdamW(model.lora_parameters(), lr=args.lr, weight_decay=0.01)
        rng = random.Random(42)
        t_tr0 = time.monotonic()

        model.train()
        for ep in range(args.epochs):
            rng.shuffle(train_items)
            opt.zero_grad(set_to_none=True)
            accum = 0
            for step_i, item in enumerate(train_items):
                ids = item["ids"]
                plen = item["plen"]
                base_resp_lp = None
                if item["is_replay"] and args.kl_weight > 0.0:
                    with torch.no_grad():
                        model.set_lora_enabled(False)
                        lg_b = trunk_logits(ids, resp_start=plen - 1).float()
                        base_resp_lp = F.log_softmax(lg_b, dim=-1).detach()
                        del lg_b
                    model.set_lora_enabled(True)

                logits_resp = trunk_logits(ids, resp_start=plen - 1).float()
                targets = torch.tensor(ids[plen:], dtype=torch.long, device=device)
                ce_loss = F.cross_entropy(logits_resp, targets, reduction="mean")
                kl_val = 0.0
                total_loss = ce_loss
                if base_resp_lp is not None:
                    cand_lp = F.log_softmax(logits_resp, dim=-1)
                    kl_loss = (base_resp_lp.exp() * (base_resp_lp - cand_lp)).sum(-1).mean()
                    kl_val = float(kl_loss.item())
                    total_loss = ce_loss + args.kl_weight * kl_loss

                (total_loss / args.grad_accum).backward()
                accum += 1
                train_logs.append({"ep": ep + 1, "step": step_i + 1, "id": item["id"], "replay": item["is_replay"], "ce": round(float(ce_loss.item()), 4), "kl": round(kl_val, 5)})
                del logits_resp, total_loss, base_resp_lp

                if accum >= args.grad_accum or step_i == len(train_items) - 1:
                    torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    accum = 0
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            print(f"  [Loop2] Epoch {ep+1} done: mean_ce={sum(x['ce'] for x in train_logs)/max(1,len(train_logs)):.4f}", flush=True)

        train_s = round(time.monotonic() - t_tr0, 1)
        adapter_path = Path(args.out).with_suffix(".lora.pt")
        adapter_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.lora_state(), adapter_path)

    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Exact post-train diagnostic: measure base vs adapted CE and KL on train rescues & replays + adapter B norm!
    b_norms = [float(a.B.detach().float().norm().item()) for _, _, a in model.lora_index.values()]
    rescue_ce_b, rescue_ce_a, replay_kl_vals = [], [], []
    with torch.no_grad():
        for item in train_items:
            ids, plen = item["ids"], item["plen"]
            targets = torch.tensor(ids[plen:], dtype=torch.long, device=device)
            model.set_lora_enabled(False)
            lb = trunk_logits(ids, resp_start=plen - 1).float()
            ce_b = float(F.cross_entropy(lb, targets).item())
            lp_b = F.log_softmax(lb, dim=-1)
            model.set_lora_enabled(True)
            la = trunk_logits(ids, resp_start=plen - 1).float()
            ce_a = float(F.cross_entropy(la, targets).item())
            lp_a = F.log_softmax(la, dim=-1)
            kl = float((lp_b.exp() * (lp_b - lp_a)).sum(-1).mean().item())
            if item["is_replay"]:
                replay_kl_vals.append(kl)
            else:
                rescue_ce_b.append(ce_b)
                rescue_ce_a.append(ce_a)
            del lb, la, lp_b, lp_a
    mean_rb = sum(rescue_ce_b) / max(1, len(rescue_ce_b))
    mean_ra = sum(rescue_ce_a) / max(1, len(rescue_ce_a))
    mean_rkl = sum(replay_kl_vals) / max(1, len(replay_kl_vals))
    print(f"[Loop2-Diag] rescue_CE: base={mean_rb:.4f} -> adapted={mean_ra:.4f} (delta={mean_ra-mean_rb:+.4f}) | replay_KL={mean_rkl:.6f} | max_B_norm={max(b_norms):.6f}", flush=True)

    # STRICT PAIRED EVALUATION (Base lora=False vs Adapted lora=True on same oQ3e decoder with ThinkGuard!)
    decoder = CachedQwen4Decoder(model, dyn_ple, device=device)
    enable_dense_weight_cache(model, cd=torch.bfloat16)

    def eval_suite(tasks: List[Dict[str, Any]], lora_on: bool, label: str) -> List[Dict[str, Any]]:
        model.set_lora_enabled(lora_on)
        rows = []
        bs = max(1, int(args.eval_batch_size))
        for i in range(0, len(tasks), bs):
            chunk = tasks[i : i + bs]
            prompts_ids = []
            guards = []
            for ex in chunk:
                enc = encoder_cls(fast_tok)
                p_segs = enc.encode([{"role": "user", "content": ex["prompt"]}], add_generation_prompt=True, reasoning_effort="low")
                p_ids: List[int] = []
                for seg in p_segs:
                    if seg.text:
                        p_ids.extend(fast_tok.tokenize_segment(seg.text, allow_special=seg.allow_special))
                prompts_ids.append(p_ids)
                if args.think_cap > 0:
                    guards.append(ThinkGuard(in_think=True, cap=args.think_cap, reserve=args.think_reserve))
                else:
                    guards.append(None)
            t0 = time.monotonic()
            gens = decoder.generate_greedy_batch(prompts_ids, max_new_tokens=args.eval_max_new, guards=guards)
            dt = round(time.monotonic() - t0, 1)
            for ex, gen in zip(chunk, gens):
                gen_ids = gen["gen_ids"]
                think_toks = gen_ids.index(THINK_CLOSE) if THINK_CLOSE in gen_ids else len(gen_ids)
                text = fast_tok._enc.decode(gen_ids)
                code = extract_py_block(text.split("</think>")[-1] if "</think>" in text else text)
                passed = eval_python_task_code(ex, code)
                rows.append({
                    "id": ex["id"],
                    "passed": passed,
                    "think_toks": think_toks,
                    "closed_think": bool(gen.get("closed_think")),
                    "think_forced": bool(gen.get("think_forced")),
                    "total_toks": len(gen_ids),
                    "batch_wall_s": dt,
                })
                print(
                    f"  [Loop2-Eval {label} lora={lora_on}] {ex['id']}: pass={passed} think={think_toks} "
                    f"closed={gen.get('closed_think')} forced={gen.get('think_forced')} tot={len(gen_ids)} (batch {dt}s)",
                    flush=True,
                )
        return rows

    print("\n=== LOOP 2 PAIRED HELD-OUT & REGRESSION EVALUATION (ThinkGuard enabled) ===", flush=True)
    hold_base = eval_suite(eval_holdout, False, "holdout")
    hold_adapt = eval_suite(eval_holdout, True, "holdout")
    reg_base = eval_suite(eval_regression, False, "regression")
    reg_adapt = eval_suite(eval_regression, True, "regression")

    def med(vals: List[int]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return float(s[len(s) // 2])

    hb_p = sum(1 for r in hold_base if r["passed"])
    ha_p = sum(1 for r in hold_adapt if r["passed"])
    rb_p = sum(1 for r in reg_base if r["passed"])
    ra_p = sum(1 for r in reg_adapt if r["passed"])
    think_ratio = med([r["think_toks"] for r in hold_adapt]) / max(med([r["think_toks"] for r in hold_base]), 1.0)

    out = {
        "train_s": train_s,
        "n_adapters": n_adapters,
        "n_trainable_params": n_params,
        "zero_b_identity_diff": zero_b_diff,
        "n_train_items": len(train_items),
        "think_cap": args.think_cap,
        "think_reserve": args.think_reserve,
        "eval_max_new": args.eval_max_new,
        "diag_rescue_ce_base": round(mean_rb, 5),
        "diag_rescue_ce_adapted": round(mean_ra, 5),
        "diag_rescue_ce_delta": round(mean_ra - mean_rb, 5),
        "diag_replay_kl_post": round(mean_rkl, 6),
        "diag_max_lora_B_norm": round(max(b_norms), 6),
        "holdout_n": len(eval_holdout),
        "holdout_base_pass": hb_p,
        "holdout_adapted_pass": ha_p,
        "holdout_wins": sum(1 for a, b in zip(hold_base, hold_adapt) if (not a["passed"]) and b["passed"]),
        "holdout_losses": sum(1 for a, b in zip(hold_base, hold_adapt) if a["passed"] and (not b["passed"])),
        "regression_n": len(eval_regression),
        "regression_base_pass": rb_p,
        "regression_adapted_pass": ra_p,
        "median_think_ratio_adapted_vs_base": round(think_ratio, 3),
        "train_logs": train_logs,
        "holdout_base": hold_base,
        "holdout_adapted": hold_adapt,
        "regression_base": reg_base,
        "regression_adapted": reg_adapt,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== LOOP 2 ABSORPTION PILOT SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, indent=2), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Loop 2 QSA-only Q/V LoRA + KL Anchor Absorption Pilot on exact oQ3e.")
    ap.add_argument("--work-dir", default="/content/hf_models")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter-in", default="")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl-weight", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--eval-max-new", type=int, default=1024)
    ap.add_argument("--think-cap", type=int, default=512)
    ap.add_argument("--think-reserve", type=int, default=512)
    ap.add_argument("--eval-batch-size", type=int, default=6)
    args = ap.parse_args()
    run_absorption_pilot(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
