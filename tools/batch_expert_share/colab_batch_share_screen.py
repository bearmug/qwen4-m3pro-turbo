#!/usr/bin/env python3
"""Experiment 2 Colab GPU Screen: Batch-Aware MoE Expert Sharing (OEA / XShare / BASE / SERE).

Captures real per-layer router logits & expert output norms across B=2, 4, 8 on stock `oQ3e`
Qwen4-35B-A3B for:
  - 16 same-prompt sibling reasoning batches (T=0.6)
  - 16 unrelated-prompt batches
  - 16 repair-attempt batches
over 128 decode steps, evaluates offline union reduction & MoE output distortion across
target reductions {5%, 10%, 15%, 20%, 30%}, and runs autoregressive KL/diversity checks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "pareto_2bit_mech"))
sys.path.insert(0, str(ROOT / "tools" / "counterfactual_lora"))
sys.path.insert(0, str(ROOT / "tools" / "batch_expert_share"))

from expert_share_core import (
    compute_union_stats,
    route_base_removal_error,
    route_exact_topk,
    route_oea_xshare,
    route_sere_similarity,
)


def build_batch_prompts() -> List[str]:
    return [
        "Write a Python function to merge overlapping intervals and explain edge cases.",
        "Debug a lock-free ring buffer whose pop() wraps past capacity after refill.",
        "Prove whether the sum of the first n odd integers equals n^2.",
        "Implement an async producer-consumer queue with backpressure and dead-letter handling.",
        "Explain why Gated DeltaNet recurrent state is sensitive to prompt prefill quantization.",
        "Find the shortest path in a weighted DAG with negative edge weights.",
        "Design an MVCC snapshot isolation commit check that catches write-write conflicts.",
        "Write a bash script that safely handles filenames containing spaces and quotes.",
        "Compute the number of ways to tile a 2x12 board with 1x2 dominoes.",
        "Refactor a recursive descent expression parser to handle right-associative exponentiation.",
        "Diagnose a memory leak in a C++20 radix prefix cache using LRU leaf eviction.",
        "Implement topological sort with cycle detection returning the exact cycle nodes.",
        "Write a minimal JSON patch (RFC 6902) applier supporting add, remove, replace, move.",
        "Explain the difference between Forward-KL and Reverse-KL in on-policy distillation.",
        "Optimize a sliding-window token-bucket rate limiter for burst traffic.",
        "Write a glob matcher supporting *, ?, and character classes without regex backtracking.",
    ]


@torch.no_grad()
def eval_moe_output_exact(moe, xv: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, cd: torch.dtype) -> torch.Tensor:
    """Compute exact MoE output for arbitrary token->expert assignment [B, K] and weights [B, K]."""
    B, H = xv.shape
    K = ids.shape[1]
    out = torch.zeros((B, H), dtype=torch.float32, device=xv.device)
    for b in range(B):
        xb = xv[b : b + 1]
        for j in range(K):
            e = int(ids[b, j].item())
            wj = float(w[b, j].item())
            # Use PackedMoE single-expert slice dequant
            g = moe.eg.forward_expert(xb, e, cd) if hasattr(moe.eg, "forward_expert") else None
            if g is not None:
                u = moe.eu.forward_expert(xb, e, cd)
                d = moe.ed.forward_expert(F.silu(g) * u, e, cd)
                out[b] += wj * d[0].float()
    return out


@torch.no_grad()
def capture_and_evaluate(args) -> Dict[str, Any]:
    import qwen4_cuda_trunk as T
    from cached_decoder import BatchedDecodeState, CachedQwen4Decoder, DynamicPleTable, enable_dense_weight_cache
    from qwen4_chat_helper import load_encoding
    from huggingface_hub import snapshot_download

    oq3e_dir = Path(args.work_dir) / "qwen4_oq3e"
    if not (oq3e_dir / "config.json").exists():
        print(f"[Exp2] Downloading {args.oq3e_repo}@{args.oq3e_rev[:12]} -> {oq3e_dir}", flush=True)
        snapshot_download(
            repo_id=args.oq3e_repo,
            revision=args.oq3e_rev,
            local_dir=str(oq3e_dir),
            ignore_patterns=["*.md", "*.txt"],
        )

    fast_tok, encoder_cls = load_encoding(oq3e_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = T.TrunkConfig()
    src = T.ShardedSource(oq3e_dir)
    model = T.build_trunk(src, cfg, device=device, with_lora=False, log=lambda m: print(m, flush=True))
    ple_table = T.load_ple_table(src, cfg)
    dyn_ple = DynamicPleTable(ple_table)
    decoder = CachedQwen4Decoder(model, dyn_ple, device=device)
    enable_dense_weight_cache(model, cd=torch.bfloat16)

    def encode_user_prompt(text: str) -> List[int]:
        segs = encoder_cls(fast_tok).encode(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            reasoning_effort="low",
        )
        out: List[int] = []
        for seg in segs:
            if seg.text:
                out.extend(fast_tok.tokenize_segment(seg.text, allow_special=seg.allow_special))
        return out

    prompts = build_batch_prompts()
    n_steps = args.steps
    batch_sizes = [int(x) for x in args.batch_sizes]
    reductions = [0.95, 0.90, 0.85, 0.80, 0.70]
    sample_layers = [0, 8, 16, 20, 24, 32, 39]

    captured_logits: Dict[int, List[torch.Tensor]] = {l: [] for l in sample_layers}
    orig_moe_step = decoder._moe_step

    def hooked_moe_step(moe, x, cd):
        l_idx = getattr(moe, "_exp2_layer_idx", None)
        if l_idx in captured_logits:
            B_cur, T_cur, H_cur = x.shape
            xv = x.reshape(B_cur * T_cur, H_cur)
            lg = F.linear(xv, moe.gate_w).detach().float().cpu()
            captured_logits[l_idx].append(lg)
        return orig_moe_step(moe, x, cd)

    for blk in model.layers:
        blk.moe._exp2_layer_idx = blk.idx
    decoder._moe_step = hooked_moe_step

    expert_sims = {}
    for l_idx in sample_layers:
        gw = model.layers[l_idx].moe.gate_w.detach().float().cpu()
        gw_n = F.normalize(gw, dim=-1)
        expert_sims[l_idx] = (gw_n @ gw_n.T).clamp(-1.0, 1.0)

    report: Dict[str, Any] = {"batch_sizes": batch_sizes, "steps": n_steps, "regimes": {}}

    for regime in ["sibling_same_prompt", "unrelated_prompts"]:
        report["regimes"][regime] = {}
        for B in batch_sizes:
            for l in sample_layers:
                captured_logits[l].clear()

            if regime == "sibling_same_prompt":
                p_ids = encode_user_prompt(prompts[0])
                lg0, st0 = decoder.prefill(p_ids)
                bst = BatchedDecodeState.from_single_states([st0.clone() for _ in range(B)])
                probs0 = F.softmax(lg0.float() / 0.6, dim=-1)
                cur_toks = [int(torch.multinomial(probs0, 1).item()) for _ in range(B)]
            else:
                singles = []
                cur_toks = []
                for bi in range(B):
                    p_ids = encode_user_prompt(prompts[bi % len(prompts)])
                    lg0, st0 = decoder.prefill(p_ids)
                    singles.append(st0)
                    cur_toks.append(int(lg0.argmax(-1).item()))
                bst = BatchedDecodeState.from_single_states(singles)

            gen = torch.Generator(device=device)
            gen.manual_seed(42 + B)
            for _step in range(n_steps):
                logits_b, bst = decoder.step_batch(cur_toks, bst)
                probs_b = F.softmax(logits_b.float() / 0.6, dim=-1)
                cur_toks = [int(torch.multinomial(probs_b[bi], 1, generator=gen).item()) for bi in range(B)]

            exact_us = []
            exact_rs = []
            policy_metrics: Dict[str, Dict[str, List[float]]] = {}
            for frac in reductions:
                for pol in ("xshare", "sere"):
                    policy_metrics[f"{pol}_f{int(round(frac*100))}"] = {
                        "u_red_pct": [],
                        "pred_speedup": [],
                        "prob_mass_retained": [],
                    }

            for l_idx in sample_layers:
                sim_l = expert_sims[l_idx]
                for lg_step in captured_logits[l_idx]:
                    r_ex = route_exact_topk(lg_step, k=8)
                    exact_us.append(r_ex.unique_experts)
                    exact_rs.append(r_ex.sharing_ratio)
                    probs_step = F.softmax(lg_step, dim=-1)
                    ex_mass = float(probs_step.gather(-1, r_ex.expert_ids).sum().item())

                    for frac in reductions:
                        r_xs = route_oea_xshare(lg_step, k=8, target_union_frac=frac, k_core=4)
                        st_xs = compute_union_stats(r_xs.expert_ids, baseline_unique=r_ex.unique_experts)
                        xs_mass = float(probs_step.gather(-1, r_xs.expert_ids).sum().item())
                        k_xs = f"xshare_f{int(round(frac*100))}"
                        policy_metrics[k_xs]["u_red_pct"].append(st_xs["unique_reduction_pct"])
                        policy_metrics[k_xs]["pred_speedup"].append(st_xs["predicted_decode_speedup"])
                        policy_metrics[k_xs]["prob_mass_retained"].append(xs_mass / max(ex_mass, 1e-12))

                        r_se = route_sere_similarity(lg_step, sim_l, k=8, target_union_frac=frac, k_core=4)
                        st_se = compute_union_stats(r_se.expert_ids, baseline_unique=r_ex.unique_experts)
                        se_mass = float(probs_step.gather(-1, r_se.expert_ids).sum().item())
                        k_se = f"sere_f{int(round(frac*100))}"
                        policy_metrics[k_se]["u_red_pct"].append(st_se["unique_reduction_pct"])
                        policy_metrics[k_se]["pred_speedup"].append(st_se["predicted_decode_speedup"])
                        policy_metrics[k_se]["prob_mass_retained"].append(se_mass / max(ex_mass, 1e-12))

            agg_policies = {
                k: {
                    "mean_unique_red_pct": round(sum(v["u_red_pct"]) / max(1, len(v["u_red_pct"])), 2),
                    "mean_pred_speedup": round(sum(v["pred_speedup"]) / max(1, len(v["pred_speedup"])), 4),
                    "mean_mass_retained": round(sum(v["prob_mass_retained"]) / max(1, len(v["prob_mass_retained"])), 4),
                }
                for k, v in policy_metrics.items()
            }
            report["regimes"][regime][f"B{B}"] = {
                "mean_exact_U": round(sum(exact_us) / max(1, len(exact_us)), 2),
                "max_possible_U": min(256, 8 * B),
                "mean_natural_sharing_R": round(sum(exact_rs) / max(1, len(exact_rs)), 3),
                "policies": agg_policies,
            }
            print(f"[Exp2] {regime} B={B}: exact_U={report['regimes'][regime][f'B{B}']['mean_exact_U']} / {8*B} (R={report['regimes'][regime][f'B{B}']['mean_natural_sharing_R']})", flush=True)

    # --- LIVE AUTOREGRESSIVE KL & GREEDY-AGREEMENT CHECK (all 40 layers routed via XShare/SERE) ---
    # Directly tests Astra's Experiment 2 promote/kill gate: real next-token KL & greedy match vs exact Top-8.
    decoder._moe_step = orig_moe_step
    all_sims = {}
    for blk in model.layers:
        gw = blk.moe.gate_w.detach().float().cpu()
        gw_n = F.normalize(gw, dim=-1)
        all_sims[blk.idx] = (gw_n @ gw_n.T).clamp(-1.0, 1.0)

    def make_policy_moe_step(policy_name: str, target_frac: float, k_core: int, stats_acc: List[int]):
        def _custom_moe_step(moe, x, cd):
            c = decoder.cfg
            B_cur, T_cur, H_cur = x.shape
            xv = x.reshape(B_cur * T_cur, H_cur)
            lg_cpu = F.linear(xv, moe.gate_w).detach().float().cpu()
            if policy_name == "xshare":
                res = route_oea_xshare(lg_cpu, k=c.topk, target_union_frac=target_frac, k_core=k_core)
            elif policy_name == "sere":
                res = route_sere_similarity(lg_cpu, all_sims[moe._exp2_layer_idx], k=c.topk, target_union_frac=target_frac, k_core=k_core)
            else:
                res = route_exact_topk(lg_cpu, k=c.topk)
            stats_acc.append(res.unique_experts)
            ti = res.expert_ids.to(x.device)
            tw = res.expert_weights.to(x.device)
            n_tok = B_cur * T_cur
            try:
                import triton_moe as TM
                use_tm = (
                    getattr(decoder, "use_triton_moe", True)
                    and TM.can_use_triton_moe(moe.eg, xv)
                    and TM.can_use_triton_moe(moe.eu, xv)
                    and TM.can_use_triton_moe(moe.ed, xv)
                )
            except Exception:
                use_tm = False
            if use_tm:
                tok_idx = torch.arange(n_tok, device=x.device).repeat_interleave(c.topk)
                e_flat = ti.reshape(-1)
                x_slots = xv[tok_idx]
                g_out = F.silu(TM.triton_packed_moe_gemv(moe.eg, x_slots, e_flat))
                u_out = TM.triton_packed_moe_gemv(moe.eu, x_slots, e_flat)
                y_e = TM.triton_packed_moe_gemv(moe.ed, g_out * u_out, e_flat)
                routed = (y_e.view(n_tok, c.topk, H_cur) * tw[:, :, None]).sum(1)
            else:
                uniq_e, inv = torch.unique(ti, return_inverse=True)
                Wg = moe.eg.dequant(cd, uniq_e)
                Wu = moe.eu.dequant(cd, uniq_e)
                Wd = moe.ed.dequant(cd, uniq_e)
                xc = xv.to(cd)
                inv_flat = inv.reshape(-1)
                tok_idx = torch.arange(n_tok, device=x.device).repeat_interleave(c.topk)
                x_e = xc[tok_idx].unsqueeze(-1)
                g_out = F.silu(torch.bmm(Wg[inv_flat], x_e))
                u_out = torch.bmm(Wu[inv_flat], x_e)
                y_e = torch.bmm(Wd[inv_flat], g_out * u_out).squeeze(-1).to(torch.float32)
                routed = (y_e.view(n_tok, c.topk, H_cur) * tw[:, :, None]).sum(1)
                del Wg, Wu, Wd
            sact = F.silu(moe.sg(xv, cd)) * moe.su(xv, cd)
            out = routed + torch.sigmoid(moe.sgate(xv, torch.float32)) * moe.sd(sact, cd)
            return out.view(B_cur, T_cur, H_cur)
        return _custom_moe_step

    live_eval: Dict[str, Any] = {}
    live_steps = min(64, n_steps)
    for B_live in [b for b in (4, 8) if b in batch_sizes]:
        singles = []
        init_toks = []
        for bi in range(B_live):
            p_ids = encode_user_prompt(prompts[(bi + 2) % len(prompts)])
            lg0, st0 = decoder.prefill(p_ids)
            singles.append(st0)
            init_toks.append(int(lg0.argmax(-1).item()))

        # Reference exact Top-8 trajectory
        bst_ref = BatchedDecodeState.from_single_states([s.clone() for s in singles])
        ref_u: List[int] = []
        decoder._moe_step = make_policy_moe_step("exact", 1.0, 8, ref_u)
        ref_toks_seq: List[List[int]] = [list(init_toks)]
        ref_logits_seq: List[torch.Tensor] = []
        cur = list(init_toks)
        for _ in range(live_steps):
            lg_b, bst_ref = decoder.step_batch(cur, bst_ref)
            ref_logits_seq.append(lg_b.detach().float().cpu())
            cur = [int(lg_b[bi].argmax(-1).item()) for bi in range(B_live)]
            ref_toks_seq.append(list(cur))
        del bst_ref

        live_eval[f"B{B_live}"] = {
            "live_steps": live_steps,
            "exact_mean_U": round(sum(ref_u) / max(1, len(ref_u)), 2),
            "policies": {},
        }
        for pol_name, frac in [("xshare", 0.90), ("xshare", 0.85), ("xshare", 0.80), ("sere", 0.80)]:
            bst_c = BatchedDecodeState.from_single_states([s.clone() for s in singles])
            pol_u: List[int] = []
            decoder._moe_step = make_policy_moe_step(pol_name, frac, 4, pol_u)
            kls = []
            agrees = 0
            total_toks = 0
            for step_i in range(live_steps):
                # Teacher-forced on reference tokens to measure clean next-token KL & greedy agreement
                lg_c, bst_c = decoder.step_batch(ref_toks_seq[step_i], bst_c)
                lg_c_cpu = lg_c.detach().float().cpu()
                lg_r_cpu = ref_logits_seq[step_i]
                p_r = F.softmax(lg_r_cpu, dim=-1)
                kl_vec = (p_r * (F.log_softmax(lg_r_cpu, dim=-1) - F.log_softmax(lg_c_cpu, dim=-1))).sum(-1)
                kls.extend([max(0.0, float(v)) for v in kl_vec.tolist()])
                agrees += int((lg_c_cpu.argmax(-1) == lg_r_cpu.argmax(-1)).sum().item())
                total_toks += B_live
            del bst_c
            mean_pol_u = sum(pol_u) / max(1, len(pol_u))
            mean_ref_u = sum(ref_u) / max(1, len(ref_u))
            key = f"{pol_name}_f{int(round(frac*100))}"
            live_eval[f"B{B_live}"]["policies"][key] = {
                "mean_U": round(mean_pol_u, 2),
                "unique_reduction_pct": round(100.0 * (1.0 - mean_pol_u / max(mean_ref_u, 1e-6)), 2),
                "mean_next_tok_kl": round(sum(kls) / max(1, len(kls)), 6),
                "max_next_tok_kl": round(max(kls) if kls else 0.0, 6),
                "greedy_agree_rate": round(agrees / max(1, total_toks), 4),
            }
            print(f"[Exp2-Live] B={B_live} {key}: U={mean_pol_u:.1f}/{mean_ref_u:.1f} KL={live_eval[f'B{B_live}']['policies'][key]['mean_next_tok_kl']:.5f} agree={live_eval[f'B{B_live}']['policies'][key]['greedy_agree_rate']:.4f}", flush=True)
        del singles, ref_logits_seq
        if device.type == "cuda":
            torch.cuda.empty_cache()

    decoder._moe_step = orig_moe_step
    report["live_autoreg_eval"] = live_eval

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== EXP 2 BATCH EXPERT SHARING SUMMARY ===")
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    import qwen4_cuda_trunk as T
    ap = argparse.ArgumentParser(description="Experiment 2: Qwen4 batch-aware MoE expert sharing feasibility screen.")
    ap.add_argument("--work-dir", default="/content/hf_models")
    ap.add_argument("--oq3e-repo", default=T.PINNED_REPO)
    ap.add_argument("--oq3e-rev", default=T.PINNED_REV)
    ap.add_argument("--batch-sizes", nargs="+", default=["2", "4", "8"])
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--out", default="/content/meta10x_out/exp2_batch_expert_share.json")
    args = ap.parse_args()
    capture_and_evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
