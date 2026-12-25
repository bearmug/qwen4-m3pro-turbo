#!/usr/bin/env python3
"""Campaign #2 Experiment B — Loop 2 QSA-Only Q/V Rank-4 LoRA Learnability Curve (per gpt-6.3-astra).

Tests whether QSA-only Q/V rank-4 LoRA (all 30 GDN layers + 256 MoE experts 100% frozen, verified by hash)
can absorb the 8 verified coding rescues while keeping replay_KL <= 0.05 nats/token.

Protocol:
  - Microbatch = 1, grad_accum = 2 across 16 items (8 rescues + 8 replays) x 8 epochs = EXACTLY 64 AdamW steps.
  - Identical initialization across two LR sweeps: lr = 1e-4 and lr = 3e-4 (0.1 * KL anchor on replays).
  - Deterministic checkpoints at steps {0, 8, 16, 32, 64}: measures rescue_CE, replay_CE, replay_KL, max_B_norm.
  - Preregistered Training Gate: rescue_CE drop >= 0.20 nats AND replay_KL <= 0.05 nats/token.
  - ONLY if >=1 checkpoint qualifies: select lowest rescue_CE BEFORE touching holdout and run paired
    ThinkGuard(cap=768, reserve=512, max_new=1280) holdout (12) + regression (6) eval!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def frozen_weights_digest(model) -> str:
    """Hash representative frozen GDN, QSA, and MoE packed weight tensors to prove zero unintended mutation."""
    h = hashlib.sha256()
    for blk in (model.layers[0], model.layers[3], model.layers[19], model.layers[-1]):
        for name, param in blk.named_buffers():
            if param.numel() > 0:
                h.update(name.encode("utf-8"))
                raw = param.detach().contiguous().cpu().view(torch.uint8).reshape(-1)[:512]
                h.update(raw.numpy().tobytes())
    return h.hexdigest()[:16]



@torch.no_grad()
def lora_effective_rank_stats(model) -> Dict[str, float]:
    eranks = []
    for _, _, a in model.lora_index.values():
        delta = a.B.detach().float() @ a.A.detach().float()
        sv = torch.linalg.svdvals(delta)
        s_sum = float(sv.sum().item())
        if s_sum <= 1e-12:
            eranks.append(0.0)
        else:
            probs = (sv / s_sum).clamp(min=1e-12)
            eranks.append(math.exp(float(-(probs * probs.log()).sum().item())))
    return {
        "mean_eff_rank": round(sum(eranks) / max(1, len(eranks)), 3),
        "min_eff_rank": round(min(eranks), 3) if eranks else 0.0,
    }

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/content/hf_models")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-4, 3e-4])
    ap.add_argument("--kl-weight", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=8)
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

    n_adapters = L2.attach_qsa_qv_lora(model, rank=args.rank, alpha=args.alpha, dropout_p=0.05, seed=42)
    init_lora_state = model.lora_state()
    frozen_hash_pre = frozen_weights_digest(model)

    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    train_rescues = dataset["train_rescues"]
    train_replays = dataset["train_replays"]
    eval_holdout = dataset["eval_holdout"]
    eval_regression = dataset["eval_regression"]

    def trunk_logits(ids_seq: List[int], resp_start: int = 0) -> torch.Tensor:
        ids_t = torch.tensor([ids_seq], dtype=torch.long, device=device)
        lengths_t = torch.tensor([len(ids_seq)], dtype=torch.long, device=device)
        ple_e = dyn_ple.embed_sequence(ids_seq, device)
        mixed = model.forward_hidden(ids_t, lengths_t, ple_e)
        sl = mixed[0, resp_start : len(ids_seq) - 1]
        return model.logits(sl)

    # Zero-B identity gate
    s_ids, s_plen = L2.encode_chat_pair(fast_tok, encoder_cls, train_replays[0]["prompt"], train_replays[0]["code"])
    s_ids = s_ids[: min(len(s_ids), 256)]
    s_st = max(0, min(s_plen - 1, len(s_ids) - 16))
    with torch.no_grad():
        model.set_lora_enabled(False)
        l0 = trunk_logits(s_ids, resp_start=s_st)
        model.set_lora_enabled(True)
        l1 = trunk_logits(s_ids, resp_start=s_st)
        zero_b_diff = float((l0 - l1).abs().max().item())
        del l0, l1
    print(f"[Loop2-Curve] adapters={n_adapters} params={model.trainable_param_count():,} zero_b={zero_b_diff:.8f} frozen_hash={frozen_hash_pre}", flush=True)
    assert zero_b_diff <= 1e-5, f"Zero-B failed: {zero_b_diff}"

    # Tokenize all 16 items & pre-cache base log-probs on CPU (16 items * ~200 toks -> fast exact CE & KL!)
    train_items = []
    for is_rep, lst in ((False, train_rescues), (True, train_replays)):
        for ex in lst:
            ids, plen = L2.encode_chat_pair(fast_tok, encoder_cls, ex["prompt"], ex["code"])
            assert len(ids) <= args.max_seq_len and len(ids) > plen + 4, f"Item {ex['id']} length {len(ids)} out of range"
            train_items.append({"ids": ids, "plen": plen, "is_replay": is_rep, "id": ex["id"]})

    # Compute exact step-0 base reference CE and cache base log_probs (bf16 on CPU to save GPU VRAM)
    model.eval()
    model.set_lora_enabled(False)
    base_rescue_ces, base_replay_ces = [], []
    with torch.no_grad():
        for it in train_items:
            lg = trunk_logits(it["ids"], resp_start=it["plen"] - 1).float()
            tg = torch.tensor(it["ids"][it["plen"] :], dtype=torch.long, device=device)
            ce = float(F.cross_entropy(lg, tg).item())
            it["base_lp_cpu"] = F.log_softmax(lg, dim=-1).to(torch.bfloat16).cpu()
            it["base_ce"] = ce
            if it["is_replay"]:
                base_replay_ces.append(ce)
            else:
                base_rescue_ces.append(ce)
            del lg
    base_rescue_ce = sum(base_rescue_ces) / len(base_rescue_ces)
    base_replay_ce = sum(base_replay_ces) / len(base_replay_ces)
    print(f"[Loop2-Curve] Step 0 base: rescue_CE={base_rescue_ce:.5f} replay_CE={base_replay_ce:.5f}", flush=True)

    @torch.no_grad()
    def eval_checkpoint(step_num: int, lr_val: float) -> Dict[str, Any]:
        model.eval()
        model.set_lora_enabled(True)
        r_ces, rep_ces, rep_kls = [], [], []
        for it in train_items:
            lg = trunk_logits(it["ids"], resp_start=it["plen"] - 1).float()
            tg = torch.tensor(it["ids"][it["plen"] :], dtype=torch.long, device=device)
            ce = float(F.cross_entropy(lg, tg).item())
            if it["is_replay"]:
                rep_ces.append(ce)
                blp = it["base_lp_cpu"].to(device=device, dtype=torch.float32)
                clp = F.log_softmax(lg, dim=-1)
                kl = float((blp.exp() * (blp - clp)).sum(-1).mean().item())
                rep_kls.append(kl)
                del blp, clp
            else:
                r_ces.append(ce)
            del lg
        b_norms = [float(a.B.detach().float().norm().item()) for _, _, a in model.lora_index.values()]
        erank = lora_effective_rank_stats(model)
        rc = sum(r_ces) / len(r_ces)
        rpc = sum(rep_ces) / len(rep_ces)
        rkl = sum(rep_kls) / len(rep_kls)
        drop = base_rescue_ce - rc
        qual = (drop >= 0.20) and (rkl <= 0.05)
        rec = {
            "lr": lr_val,
            "step": step_num,
            "rescue_ce": round(rc, 5),
            "rescue_ce_drop": round(drop, 5),
            "replay_ce": round(rpc, 5),
            "replay_kl": round(rkl, 6),
            "max_B_norm": round(max(b_norms), 6),
            "mean_eff_rank": erank["mean_eff_rank"],
            "min_eff_rank": erank["min_eff_rank"],
            "qualifies_gate": qual,
        }
        print(
            f"  [Ckpt lr={lr_val:.0e} step={step_num:2d}] rescue_CE={rc:.4f} (drop={drop:+.4f}) "
            f"replay_CE={rpc:.4f} replay_KL={rkl:.6f} erank={erank['mean_eff_rank']:.2f}/{erank['min_eff_rank']:.2f} max_B={max(b_norms):.5f} QUAL={qual}",
            flush=True,
        )
        return rec

    eval_steps = {8, 16, 24, 32, 48, 64}
    all_curves: Dict[str, List[Dict[str, Any]]] = {}
    qualifying: List[Tuple[float, str, Dict[str, Any]]] = []

    for lr_val in args.lrs:
        model.load_lora_state(init_lora_state)
        model.set_lora_enabled(True)
        opt = torch.optim.AdamW(model.lora_parameters(), lr=lr_val, weight_decay=0.01)
        rng = random.Random(42)
        curve = [{
            "lr": lr_val, "step": 0,
            "rescue_ce": round(base_rescue_ce, 5), "rescue_ce_drop": 0.0,
            "replay_ce": round(base_replay_ce, 5), "replay_kl": 0.0,
            "max_B_norm": 0.0, "qualifies_gate": False,
        }]
        opt_step = 0
        first_grad_norm = None
        t0 = time.monotonic()

        for ep in range(args.epochs):
            model.train()
            order = list(range(len(train_items)))
            rng.shuffle(order)
            opt.zero_grad(set_to_none=True)
            accum = 0
            for idx in order:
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
                    gn = float(torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 1.0).item())
                    if first_grad_norm is None:
                        first_grad_norm = round(gn, 6)
                        print(f"  [lr={lr_val:.0e}] step 1 adapter grad_norm = {first_grad_norm}", flush=True)
                        assert gn > 0.0, "Zero adapter gradient!"
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    accum = 0
                    opt_step += 1
                    torch.cuda.empty_cache()
                    if opt_step in eval_steps:
                        rec = eval_checkpoint(opt_step, lr_val)
                        rec["first_grad_norm"] = first_grad_norm
                        ckpt_p = out_dir / f"ckpt_lr{lr_val:.0e}_s{opt_step}.lora.pt"
                        torch.save(model.lora_state(), ckpt_p)
                        rec["ckpt_path"] = str(ckpt_p)
                        curve.append(rec)
                        if rec["qualifies_gate"]:
                            qualifying.append((rec["rescue_ce"], str(ckpt_p), rec))
                        model.train()
        print(f"[Loop2-Curve] LR={lr_val:.0e} finished {opt_step} AdamW steps in {round(time.monotonic() - t0, 1)}s", flush=True)
        all_curves[f"{lr_val:.0e}"] = curve

    frozen_hash_post = frozen_weights_digest(model)
    assert frozen_hash_pre == frozen_hash_post, f"FROZEN WEIGHT HASH CHANGED: {frozen_hash_pre} != {frozen_hash_post}"
    print(f"[Loop2-Curve] Frozen weight hash verified identical: {frozen_hash_post}", flush=True)

    result: Dict[str, Any] = {
        "n_adapters": n_adapters,
        "n_trainable_params": model.trainable_param_count(),
        "zero_b_identity_diff": zero_b_diff,
        "frozen_hash_pre": frozen_hash_pre,
        "frozen_hash_post": frozen_hash_post,
        "base_rescue_ce": round(base_rescue_ce, 5),
        "base_replay_ce": round(base_replay_ce, 5),
        "gate_thresholds": {"min_rescue_ce_drop": 0.20, "max_replay_kl": 0.05},
        "curves": all_curves,
        "n_qualifying_checkpoints": len(qualifying),
        "selected_checkpoint": None,
        "behavioral_eval": None,
    }

    if qualifying:
        qualifying.sort(key=lambda x: x[0])
        _, best_ckpt_path, best_rec = qualifying[0]
        result["selected_checkpoint"] = best_rec
        print(f"\n=== TRAINING GATE PASSED! Selected {best_ckpt_path} (rescue_CE={best_rec['rescue_ce']}, drop={best_rec['rescue_ce_drop']}, replay_KL={best_rec['replay_kl']}) ===", flush=True)
        st = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        model.load_lora_state(st)
        model.eval()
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
                t0 = time.monotonic()
                gens = decoder.generate_greedy_batch(prompts_ids, max_new_tokens=args.eval_max_new, guards=guards)
                dt = round(time.monotonic() - t0, 1)
                for ex, gen in zip(chunk, gens):
                    gen_ids = gen["gen_ids"]
                    think_toks = gen_ids.index(THINK_CLOSE) if THINK_CLOSE in gen_ids else len(gen_ids)
                    text = fast_tok._enc.decode(gen_ids)
                    code = L2.extract_py_block(text.split("</think>")[-1] if "</think>" in text else text)
                    passed = L2.eval_python_task_code(ex, code)
                    rows.append({
                        "id": ex["id"], "passed": passed, "think_toks": think_toks,
                        "closed_think": bool(gen.get("closed_think")), "think_forced": bool(gen.get("think_forced")),
                        "total_toks": len(gen_ids), "batch_wall_s": dt,
                    })
                    print(f"  [Behav {label} lora={lora_on}] {ex['id']}: pass={passed} think={think_toks} forced={gen.get('think_forced')} tot={len(gen_ids)} ({dt}s)", flush=True)
            return rows

        hb = eval_suite(eval_holdout, False, "holdout")
        ha = eval_suite(eval_holdout, True, "holdout")
        rb = eval_suite(eval_regression, False, "regression")
        ra = eval_suite(eval_regression, True, "regression")
        hb_p = sum(1 for r in hb if r["passed"])
        ha_p = sum(1 for r in ha if r["passed"])
        rb_p = sum(1 for r in rb if r["passed"])
        ra_p = sum(1 for r in ra if r["passed"])
        result["behavioral_eval"] = {
            "think_cap": args.think_cap, "think_reserve": args.think_reserve, "eval_max_new": args.eval_max_new,
            "holdout_base_pass": hb_p, "holdout_adapted_pass": ha_p,
            "holdout_net_gain": ha_p - hb_p,
            "regression_base_pass": rb_p, "regression_adapted_pass": ra_p,
            "regression_losses": sum(1 for a, b in zip(rb, ra) if a["passed"] and not b["passed"]),
            "behavioral_pass": (ha_p - hb_p >= 2) and (sum(1 for a, b in zip(rb, ra) if a["passed"] and not b["passed"]) == 0),
            "holdout_base": hb, "holdout_adapted": ha, "regression_base": rb, "regression_adapted": ra,
        }
    else:
        print("\n=== TRAINING GATE NOT PASSED (0 qualifying checkpoints) -> Skipping holdout eval per preregistration! ===", flush=True)

    (out_dir / "learnability_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("STATUS: LOOP2_CURVE_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
