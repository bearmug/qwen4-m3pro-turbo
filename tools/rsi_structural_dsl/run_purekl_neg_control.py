#!/usr/bin/env python3
"""Causal Falsification Control for Pure-KL QSA-Only LoRA (Bet 2).

Tests whether Pure-KL QSA-only Q/V rank-4 LoRA's behavioral gain on unseen holdout
comes from genuine problem-solution algorithmic alignment OR merely from output-style /
conciseness / think-budget regularization:

1. Shuffled-Pairing Negative Control (exact same 8 rescue prompts, exact same 8 valid Python
   code solutions cyclicly shifted `code[(i + 1) % 8]`, exact same 8 pure-KL replay anchors,
   exact same lr=3e-4, 32 steps, seed=42). Destroys problem->algorithm semantics while
   preserving 100% identical token/format/length distribution.
2. Evaluates BOTH the matched shuffled-control checkpoint AND the loaded genuine Pure-KL
   checkpoint (if passed via `--genuine-ckpt`) + base on the exact 12 holdout + 6 regression
   tasks, saving full generated texts/codes and think-token statistics for qualitative audit.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

REPO = Path("/content/repo")
if not REPO.exists():
    REPO = Path("/home/antigravity/qwen4-m3pro-turbo")
for p in (
    REPO / "tools",
    REPO / "tools" / "counterfactual_lora",
    REPO / "tools" / "pareto_2bit",
    REPO / "tools" / "pareto_2bit_mech",
    Path(__file__).resolve().parent,
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_loop2_absorption_lora as L2
from run_loop2_purekl_gate import frozen_weights_digest, lora_effective_rank_stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/content/hf_models")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--genuine-ckpt", default="", help="Optional path to genuine Pure-KL ckpt to dump full traces.")
    ap.add_argument("--audit-ids", nargs="*", default=[], help="Optional subset of holdout IDs for base vs genuine diff audit.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--eval-max-new", type=int, default=1280)
    ap.add_argument("--think-cap", type=int, default=768)
    ap.add_argument("--think-reserve", type=int, default=512)
    ap.add_argument("--eval-batch-size", type=int, default=6)
    args = ap.parse_args()

    import qwen4_cuda_trunk as T
    from cached_decoder import CachedQwen4Decoder, DynamicPleTable, THINK_CLOSE, ThinkGuard, enable_dense_weight_cache
    from qwen4_chat_helper import load_encoding

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    oq3e_dir = Path(args.work_dir) / "qwen4_oq3e"
    fast_tok, encoder_cls = load_encoding(oq3e_dir)
    device = torch.device("cuda")
    cfg = T.TrunkConfig()
    src = T.ShardedSource(oq3e_dir)
    model = T.build_trunk(src, cfg, device=device, with_lora=False, log=lambda m: print(m, flush=True))
    ple_table = T.load_ple_table(src, cfg)
    dyn_ple = DynamicPleTable(ple_table)

    L2.attach_qsa_qv_lora(model, rank=args.rank, alpha=args.alpha, dropout_p=0.05, seed=42)
    frozen_hash_pre = frozen_weights_digest(model)

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    orig_rescues = dataset["train_rescues"]
    train_replays = dataset["train_replays"]
    eval_holdout = dataset["eval_holdout"]
    eval_regression = dataset["eval_regression"]

    # Cyclic shift by 1 so every rescue prompt gets an unrelated valid Python solution from a DIFFERENT problem
    n_r = len(orig_rescues)
    shuffled_rescues = []
    for i, ex in enumerate(orig_rescues):
        donor = orig_rescues[(i + 1) % n_r]
        shuffled_rescues.append({
            "id": f"shuf_{ex['id']}__from__{donor['id']}",
            "prompt": ex["prompt"],
            "code": donor["code"],
        })

    def trunk_logits(ids_seq: List[int], resp_start: int = 0) -> torch.Tensor:
        ids_t = torch.tensor([ids_seq], dtype=torch.long, device=device)
        lengths_t = torch.tensor([len(ids_seq)], dtype=torch.long, device=device)
        ple_e = dyn_ple.embed_sequence(ids_seq, device)
        mixed = model.forward_hidden(ids_t, lengths_t, ple_e)
        sl = mixed[0, resp_start : len(ids_seq) - 1]
        return model.logits(sl)

    train_items = []
    for is_rep, lst in ((False, shuffled_rescues), (True, train_replays)):
        for ex in lst:
            ids, plen = L2.encode_chat_pair(fast_tok, encoder_cls, ex["prompt"], ex["code"])
            assert len(ids) <= args.max_seq_len and len(ids) > plen + 4
            train_items.append({"ids": ids, "plen": plen, "is_replay": is_rep, "id": ex["id"]})

    # Pre-cache base log_probs for pure-KL replay items and base CE on shuffled items
    model.eval()
    model.set_lora_enabled(False)
    base_shuf_ces = []
    with torch.no_grad():
        for it in train_items:
            lg = trunk_logits(it["ids"], resp_start=it["plen"] - 1).float()
            tg = torch.tensor(it["ids"][it["plen"] :], dtype=torch.long, device=device)
            ce = float(F.cross_entropy(lg, tg).item())
            it["base_lp_cpu"] = F.log_softmax(lg, dim=-1).to(torch.bfloat16).cpu()
            if not it["is_replay"]:
                base_shuf_ces.append(ce)
            del lg
    base_shuf_ce = sum(base_shuf_ces) / len(base_shuf_ces)
    print(f"[NegCtrl] Step 0 base shuffled_CE={base_shuf_ce:.5f} frozen_hash={frozen_hash_pre}", flush=True)

    # Train exact 32 AdamW steps (4 epochs * 8 steps/epoch) with pure-KL replay
    model.set_lora_enabled(True)
    opt = torch.optim.AdamW(model.lora_parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(42)
    opt_step = 0
    t0 = time.monotonic()
    while opt_step < args.steps:
        model.train()
        order = list(range(len(train_items)))
        rng.shuffle(order)
        opt.zero_grad(set_to_none=True)
        accum = 0
        for idx in order:
            if opt_step >= args.steps:
                break
            it = train_items[idx]
            lg = trunk_logits(it["ids"], resp_start=it["plen"] - 1).float()
            if it["is_replay"]:
                blp = it["base_lp_cpu"].to(device=device, dtype=torch.float32)
                clp = F.log_softmax(lg, dim=-1)
                loss = args.kl_weight * (blp.exp() * (blp - clp)).sum(-1).mean()
                del blp, clp
            else:
                tg = torch.tensor(it["ids"][it["plen"] :], dtype=torch.long, device=device)
                loss = F.cross_entropy(lg, tg, reduction="mean")
            (loss / args.grad_accum).backward()
            accum += 1
            del lg, loss
            if accum >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
                opt_step += 1
                torch.cuda.empty_cache()

    # Measure final step-32 metrics
    model.eval()
    r_ces, rep_kls = [], []
    with torch.no_grad():
        for it in train_items:
            lg = trunk_logits(it["ids"], resp_start=it["plen"] - 1).float()
            if it["is_replay"]:
                blp = it["base_lp_cpu"].to(device=device, dtype=torch.float32)
                clp = F.log_softmax(lg, dim=-1)
                rep_kls.append(float((blp.exp() * (blp - clp)).sum(-1).mean().item()))
                del blp, clp
            else:
                tg = torch.tensor(it["ids"][it["plen"] :], dtype=torch.long, device=device)
                r_ces.append(float(F.cross_entropy(lg, tg).item()))
            del lg
    shuf_ce_final = sum(r_ces) / len(r_ces)
    rep_kl_final = sum(rep_kls) / len(rep_kls)
    erank = lora_effective_rank_stats(model)
    shuf_state = model.lora_state()
    torch.save(shuf_state, out_dir / "ckpt_shuffled_s32.lora.pt")
    print(
        f"[NegCtrl] Trained {opt_step} steps in {round(time.monotonic()-t0,1)}s: "
        f"shuf_CE={shuf_ce_final:.4f} (drop={base_shuf_ce-shuf_ce_final:+.4f}) "
        f"replay_KL={rep_kl_final:.6f} erank={erank['mean_eff_rank']:.2f}/{erank['min_eff_rank']:.2f}",
        flush=True,
    )

    frozen_hash_post = frozen_weights_digest(model)
    assert frozen_hash_pre == frozen_hash_post

    torch.cuda.empty_cache()
    decoder = CachedQwen4Decoder(model, dyn_ple, device=device)
    enable_dense_weight_cache(model, cd=torch.bfloat16)

    def eval_suite(tasks, lora_on: bool, label: str):
        model.set_lora_enabled(lora_on)
        rows = []
        bs = max(1, int(args.eval_batch_size))
        for i in range(0, len(tasks), bs):
            chunk = tasks[i : i + bs]
            prompts_ids, guards = [], []
            for ex in chunk:
                enc = encoder_cls(fast_tok)
                p_segs = enc.encode([{"role": "user", "content": ex["prompt"]}], add_generation_prompt=True, reasoning_effort="low")
                p_ids: List[int] = []
                for seg in p_segs:
                    if seg.text:
                        p_ids.extend(fast_tok.tokenize_segment(seg.text, allow_special=seg.allow_special))
                prompts_ids.append(p_ids)
                guards.append(ThinkGuard(in_think=True, cap=args.think_cap, reserve=args.think_reserve))
            t_b = time.monotonic()
            gens = decoder.generate_greedy_batch(prompts_ids, max_new_tokens=args.eval_max_new, guards=guards)
            dt = round(time.monotonic() - t_b, 1)
            for ex, gen in zip(chunk, gens):
                gen_ids = gen["gen_ids"]
                think_toks = gen_ids.index(THINK_CLOSE) if THINK_CLOSE in gen_ids else len(gen_ids)
                text = fast_tok._enc.decode(gen_ids)
                code = L2.extract_py_block(text.split("</think>")[-1] if "</think>" in text else text)
                passed = L2.eval_python_task_code(ex, code)
                rows.append({
                    "id": ex["id"],
                    "passed": passed,
                    "think_toks": think_toks,
                    "closed_think": bool(gen.get("closed_think")),
                    "think_forced": bool(gen.get("think_forced")),
                    "total_toks": len(gen_ids),
                    "batch_wall_s": dt,
                    "code": code,
                    "raw_tail": text[-800:],
                })
                print(f"  [NegCtrl {label}] {ex['id']}: pass={passed} think={think_toks} forced={gen.get('think_forced')} tot={len(gen_ids)} ({dt}s)", flush=True)
        return rows

    shuf_holdout = eval_suite(eval_holdout, True, "shuf_holdout")
    shuf_reg = eval_suite(eval_regression, True, "shuf_reg")

    # Dump base vs genuine Pure-KL solutions on flipped tasks for qualitative inspection
    genuine_audit = None
    if args.genuine_ckpt and Path(args.genuine_ckpt).exists():
        audit_tasks = [ex for ex in eval_holdout if (not args.audit_ids or ex["id"] in args.audit_ids)]
        base_audit = eval_suite(audit_tasks, False, "base_audit")
        st = torch.load(args.genuine_ckpt, map_location=device, weights_only=True)
        model.load_lora_state(st)
        gen_audit = eval_suite(audit_tasks, True, "genuine_audit")
        genuine_audit = {
            "audit_ids": [ex["id"] for ex in audit_tasks],
            "base_pass": sum(1 for r in base_audit if r["passed"]),
            "genuine_pass": sum(1 for r in gen_audit if r["passed"]),
            "base_rows": base_audit,
            "genuine_rows": gen_audit,
        }

    summary = {
        "frozen_hash": frozen_hash_post,
        "base_shuf_ce": round(base_shuf_ce, 5),
        "final_shuf_ce": round(shuf_ce_final, 5),
        "shuf_ce_drop": round(base_shuf_ce - shuf_ce_final, 5),
        "final_replay_kl": round(rep_kl_final, 6),
        "eff_rank": erank,
        "shuffled_control": {
            "holdout_pass": sum(1 for r in shuf_holdout if r["passed"]),
            "holdout_total": len(shuf_holdout),
            "holdout_mean_think_toks": round(sum(r["think_toks"] for r in shuf_holdout) / len(shuf_holdout), 1),
            "holdout_forced_count": sum(1 for r in shuf_holdout if r["think_forced"]),
            "reg_pass": sum(1 for r in shuf_reg if r["passed"]),
            "reg_total": len(shuf_reg),
            "holdout_rows": shuf_holdout,
            "reg_rows": shuf_reg,
        },
        "genuine_audit": genuine_audit,
    }
    (out_dir / "neg_control_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== NEGATIVE CONTROL COMPLETE: shuf_holdout={summary['shuffled_control']['holdout_pass']}/12 "
        f"(mean_think={summary['shuffled_control']['holdout_mean_think_toks']}, forced={summary['shuffled_control']['holdout_forced_count']}/12) "
        f"shuf_reg={summary['shuffled_control']['reg_pass']}/6 ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
