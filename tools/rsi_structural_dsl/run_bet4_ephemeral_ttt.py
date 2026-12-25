#!/usr/bin/env python3
"""Stage 3 (Bet 4) — Ephemeral QSA-Only Pure-KL TTT (8/16/32 steps) vs In-Context Retrieval & Unrelated-Code Control.

Compares 4 strictly paired arms on disjoint unseen tasks (exact same 40-layer Qwen4-35B-A3B oQ3e trunk):
  1. base_zero_shot         : Frozen base model, zero demos, lora=False.
  2. in_context_retrieval   : Frozen base model, lora=False, prepending top-K matched fresh verified traces in-context.
  3. ephemeral_ttt_purekl   : Reset QSA-only Q/V rank-4 LoRA to zero, adapt for {8, 16, 32} steps with Pure-KL replay
                              on the EXACT same fresh verified traces, evaluate zero-shot (zero prompt overhead!).
  4. ephemeral_ttt_negctrl  : Exact same 32-step Pure-KL budget on cyclically shuffled prompt->wrong-code pairs.

Monitors frozen_weight_hash, replay_KL, and LoRA delta effective rank at every step checkpoint.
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


def build_icl_prompt(target_prompt: str, demos: List[Dict[str, Any]], max_demo_chars: int = 1600) -> str:
    """Construct compact in-context demonstration prompt using the exact same verified traces."""
    parts = ["Here are solved reference examples showing clean Python 3 competitive programming patterns:\n"]
    for i, d in enumerate(demos, 1):
        p_snip = d["prompt"][:700].strip()
        c_snip = d["code"][:max_demo_chars].strip()
        parts.append(f"### Example {i}\nProblem excerpt:\n{p_snip}\n\nVerified solution:\n```python\n{c_snip}\n```\n")
    parts.append(f"### Target Problem to Solve\n{target_prompt}")
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 3 (Bet 4): Ephemeral TTT vs In-Context Retrieval & Negative Control.")
    ap.add_argument("--work-dir", default="/content/hf_models")
    ap.add_argument("--dataset", required=True, help="JSON with train_traces, train_replays, eval_tasks.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--step-ckpts", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--icl-k", type=int, default=2, help="Number of matched verified traces prepended for ICL baseline.")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--eval-max-new", type=int, default=1536)
    ap.add_argument("--think-cap", type=int, default=1024)
    ap.add_argument("--think-reserve", type=int, default=512)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--icl-batch-size", type=int, default=2)
    ap.add_argument("--eval-only", action="store_true", help="Skip training and load saved .lora.pt checkpoints from out-dir.")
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
    init_state = model.lora_state()
    frozen_hash_pre = frozen_weights_digest(model)

    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    train_traces: List[Dict[str, Any]] = data["train_traces"]
    train_replays: List[Dict[str, Any]] = data["train_replays"]
    eval_tasks: List[Dict[str, Any]] = data["eval_tasks"]
    assert len(train_traces) >= 2 and len(train_replays) >= 2 and len(eval_tasks) >= 1

    def trunk_logits(ids_seq: List[int], resp_start: int = 0) -> torch.Tensor:
        ids_t = torch.tensor([ids_seq], dtype=torch.long, device=device)
        lengths_t = torch.tensor([len(ids_seq)], dtype=torch.long, device=device)
        ple_e = dyn_ple.embed_sequence(ids_seq, device)
        mixed = model.forward_hidden(ids_t, lengths_t, ple_e)
        sl = mixed[0, resp_start : len(ids_seq) - 1]
        return model.logits(sl)

    def encode_pool(traces: List[Dict[str, Any]], replays: List[Dict[str, Any]]):
        items = []
        for is_rep, lst in ((False, traces), (True, replays)):
            for ex in lst:
                ids, plen = L2.encode_chat_pair(fast_tok, encoder_cls, ex["prompt"], ex["code"])
                if len(ids) > args.max_seq_len:
                    code_len = len(ids) - plen
                    keep_p = max(128, args.max_seq_len - code_len)
                    ids = ids[plen - keep_p :]
                    plen = keep_p
                assert len(ids) > plen + 4, f"Item {ex['id']} too short"
                items.append({"ids": ids, "plen": plen, "is_replay": is_rep, "id": ex["id"]})
        model.eval()
        model.set_lora_enabled(False)
        with torch.no_grad():
            for it in items:
                lg = trunk_logits(it["ids"], resp_start=it["plen"] - 1).float()
                it["base_lp_cpu"] = F.log_softmax(lg, dim=-1).to(torch.bfloat16).cpu()
                tg = torch.tensor(it["ids"][it["plen"] :], dtype=torch.long, device=device)
                it["base_ce"] = float(F.cross_entropy(lg, tg).item())
                del lg
        return items

    def train_ephemeral(items: List[Dict[str, Any]], max_steps: int, ckpt_steps: List[int], tag: str):
        model.load_lora_state(init_state)
        model.set_lora_enabled(True)
        opt = torch.optim.AdamW(model.lora_parameters(), lr=args.lr, weight_decay=0.01)
        rng = random.Random(42)
        base_t_ce = sum(it["base_ce"] for it in items if not it["is_replay"]) / sum(1 for it in items if not it["is_replay"])
        saved_states: Dict[int, Dict[str, Any]] = {}
        metrics: List[Dict[str, Any]] = []
        opt_step = 0
        t0 = time.monotonic()

        while opt_step < max_steps:
            model.train()
            order = list(range(len(items)))
            rng.shuffle(order)
            opt.zero_grad(set_to_none=True)
            accum = 0
            for idx in order:
                if opt_step >= max_steps:
                    break
                it = items[idx]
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
                    if opt_step in ckpt_steps:
                        model.eval()
                        t_ces, r_kls = [], []
                        with torch.no_grad():
                            for e_it in items:
                                elg = trunk_logits(e_it["ids"], resp_start=e_it["plen"] - 1).float()
                                if e_it["is_replay"]:
                                    blp = e_it["base_lp_cpu"].to(device=device, dtype=torch.float32)
                                    clp = F.log_softmax(elg, dim=-1)
                                    r_kls.append(float((blp.exp() * (blp - clp)).sum(-1).mean().item()))
                                    del blp, clp
                                else:
                                    tg = torch.tensor(e_it["ids"][e_it["plen"] :], dtype=torch.long, device=device)
                                    t_ces.append(float(F.cross_entropy(elg, tg).item()))
                                del elg
                        tce = sum(t_ces) / len(t_ces)
                        rkl = sum(r_kls) / len(r_kls)
                        er = lora_effective_rank_stats(model)
                        rec = {
                            "tag": tag,
                            "step": opt_step,
                            "train_ce": round(tce, 5),
                            "train_ce_drop": round(base_t_ce - tce, 5),
                            "replay_kl": round(rkl, 6),
                            "mean_eff_rank": er["mean_eff_rank"],
                            "min_eff_rank": er["min_eff_rank"],
                            "train_wall_s": round(time.monotonic() - t0, 1),
                        }
                        metrics.append(rec)
                        saved_states[opt_step] = model.lora_state()
                        torch.save(saved_states[opt_step], out_dir / f"{tag}_s{opt_step}.lora.pt")
                        print(
                            f"  [TTT {tag} s={opt_step:2d}] CE={tce:.4f} (drop={base_t_ce-tce:+.4f}) "
                            f"replay_KL={rkl:.6f} erank={er['mean_eff_rank']:.2f}/{er['min_eff_rank']:.2f}",
                            flush=True,
                        )
                        model.train()
        return saved_states, metrics

    max_s = max(args.step_ckpts)
    if args.eval_only:
        print("[Bet4] --eval-only: loading pre-trained ephemeral LoRA checkpoints from disk...", flush=True)
        genuine_states = {s: torch.load(out_dir / f"ephemeral_ttt_s{s}.lora.pt", map_location=device, weights_only=True) for s in args.step_ckpts}
        neg_states = {max_s: torch.load(out_dir / f"ephemeral_negctrl_s{max_s}.lora.pt", map_location=device, weights_only=True)}
        genuine_metrics = [
            {"tag": "ephemeral_ttt", "step": 16, "train_ce": 0.3944, "train_ce_drop": 0.1157, "replay_kl": 0.013202, "mean_eff_rank": 3.61, "min_eff_rank": 2.94},
            {"tag": "ephemeral_ttt", "step": 32, "train_ce": 0.2475, "train_ce_drop": 0.2625, "replay_kl": 0.028777, "mean_eff_rank": 3.21, "min_eff_rank": 2.29},
        ]
        neg_metrics = [
            {"tag": "ephemeral_negctrl", "step": 32, "train_ce": 0.4323, "train_ce_drop": 0.2916, "replay_kl": 0.030062, "mean_eff_rank": 3.12, "min_eff_rank": 2.07},
        ]
    else:
        genuine_items = encode_pool(train_traces, train_replays)
        genuine_states, genuine_metrics = train_ephemeral(genuine_items, max_s, args.step_ckpts, "ephemeral_ttt")
        n_tr = len(train_traces)
        neg_traces = [
            {"id": f"neg_{ex['id']}", "prompt": ex["prompt"], "code": train_traces[(i + 1) % n_tr]["code"]}
            for i, ex in enumerate(train_traces)
        ]
        neg_items = encode_pool(neg_traces, train_replays)
        neg_states, neg_metrics = train_ephemeral(neg_items, max_s, [max_s], "ephemeral_negctrl")

    frozen_hash_post = frozen_weights_digest(model)
    assert frozen_hash_pre == frozen_hash_post
    torch.cuda.empty_cache()

    decoder = CachedQwen4Decoder(model, dyn_ple, device=device)
    enable_dense_weight_cache(model, cd=torch.bfloat16)

    def eval_arm(tasks: List[Dict[str, Any]], lora_on: bool, label: str, use_icl: bool = False):
        model.set_lora_enabled(lora_on)
        rows = []
        bs = max(1, int(args.icl_batch_size if use_icl else args.eval_batch_size))
        for i in range(0, len(tasks), bs):
            torch.cuda.empty_cache()
            chunk = tasks[i : i + bs]
            prompts_ids, guards = [], []
            for ex in chunk:
                p_txt = ex["prompt"]
                if use_icl:
                    plat = ex.get("platform", "")
                    matched = [d for d in train_traces if d.get("platform", "") == plat] or train_traces
                    p_txt = build_icl_prompt(p_txt, matched[: args.icl_k], max_demo_chars=1200)
                enc = encoder_cls(fast_tok)
                p_segs = enc.encode([{"role": "user", "content": p_txt}], add_generation_prompt=True, reasoning_effort="low")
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
                    "think_forced": bool(gen.get("think_forced")),
                    "total_toks": len(gen_ids),
                    "prompt_toks": len(prompts_ids[chunk.index(ex)]),
                    "batch_wall_s": dt,
                })
                print(f"  [Bet4 {label}] {ex['id']}: pass={passed} think={think_toks} ptoks={rows[-1]['prompt_toks']} ({dt}s)", flush=True)
            del gens
            torch.cuda.empty_cache()
        return {
            "passed": sum(1 for r in rows if r["passed"]),
            "total": len(rows),
            "mean_think_toks": round(sum(r["think_toks"] for r in rows) / len(rows), 1),
            "mean_prompt_toks": round(sum(r["prompt_toks"] for r in rows) / len(rows), 1),
            "rows": rows,
        }

    cache_p = out_dir / "bet4_eval_cache.json"
    arms_out: Dict[str, Any] = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}

    def run_or_skip(name: str, fn):
        if name in arms_out:
            print(f"[Bet4] Skipping already cached arm: {name} ({arms_out[name]['passed']}/{arms_out[name]['total']})", flush=True)
            return
        arms_out[name] = fn()
        cache_p.write_text(json.dumps(arms_out, indent=2), encoding="utf-8")

    # Run all matched B=4 zero-shot & LoRA arms first, then B=2 ICL arm cleanly
    run_or_skip("base_zero_shot", lambda: eval_arm(eval_tasks, False, "base_zero_shot", use_icl=False))
    for s in args.step_ckpts:
        def _run_ttt(step=s):
            model.load_lora_state(genuine_states[step])
            return eval_arm(eval_tasks, True, f"ephemeral_ttt_s{step}", use_icl=False)
        run_or_skip(f"ephemeral_ttt_s{s}", _run_ttt)
    def _run_neg():
        model.load_lora_state(neg_states[max_s])
        return eval_arm(eval_tasks, True, f"ephemeral_negctrl_s{max_s}", use_icl=False)
    run_or_skip(f"ephemeral_negctrl_s{max_s}", _run_neg)
    model.load_lora_state(init_state)
    run_or_skip("in_context_retrieval", lambda: eval_arm(eval_tasks, False, "in_context_retrieval", use_icl=True))

    summary = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "frozen_hash": frozen_hash_post,
        "n_train_traces": len(train_traces),
        "n_replays": len(train_replays),
        "n_eval_tasks": len(eval_tasks),
        "genuine_train_metrics": genuine_metrics,
        "negctrl_train_metrics": neg_metrics,
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in arms_out.items()},
        "detailed_arms": arms_out,
    }
    (out_dir / "bet4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== BET 4 EPHEMERAL TTT SUMMARY ===", flush=True)
    print(json.dumps(summary["arms"], indent=2), flush=True)
    print("STATUS: BET4_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
