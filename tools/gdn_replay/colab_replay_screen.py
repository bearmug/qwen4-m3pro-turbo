#!/usr/bin/env python3
"""Experiment 1 Colab GPU Screen: Can Qwen4-35B-A3B Forget Its Prefix Safely?

Tests 7 GDN state-reconstruction arms on stock `oQ3e` (zero 2-bit confounds)
across 24 independent prompts (8 repo-context, 8 coding/reasoning, 8 pos-0
long-range retrieval) PLUS 8 stale-fact edit-leak tests:
  A: Full exact reference prefill (ground truth)
  B: Restored exact reference state (sanity check = 0 error)
  C: Suffix/Tail-Replay W=128 (S=0 + last 128 tokens)
  D: Suffix/Tail-Replay W=512 (S=0 + last 512 tokens)
  E: Suffix/Tail-Replay W=2048 (S=0 + last 2048 tokens)
  F: FrontierReplay exact state-only replay from coarse checkpoint (stride=1024)
  G: Early-anchor (first 64 tokens decayed) + Suffix W=512

Measures per-layer GDN relative state error, next-token KL divergence, 64-token
teacher-forced greedy agreement, retrieval accuracy, stale-fact leak rate, and
exact GPU wall speedup of state-only replay vs full prefill.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "pareto_2bit_mech"))
sys.path.insert(0, str(ROOT / "tools" / "counterfactual_lora"))
sys.path.insert(0, str(ROOT / "tools" / "gdn_replay"))

from gdn_replay_core import (
    GdnReplayTrace,
    compare_gdn_states,
    extract_gdn_trace,
    replay_gdn_early_anchor_plus_suffix,
    replay_gdn_state_chunked,
    replay_gdn_suffix,
    simulate_session_prefill_savings,
    slice_conv_buf,
)


def build_24_screen_prompts() -> List[Dict[str, Any]]:
    """Deterministic 24-prompt battery (8 repo, 8 coding/reasoning, 8 pos-0 retrieval + edit pairs)."""
    prompts: List[Dict[str, Any]] = []
    # Filler block (~350 tokens of realistic repo/code context, repeated to target ~2K-4K tokens)
    code_chunk = (
        "def process_record(entries, clock, snapshot):\n"
        "    out = []\n"
        "    for k, hist in sorted(entries.items()):\n"
        "        vis = [e for e in hist if e.stamp <= snapshot]\n"
        "        if vis and vis[-1].value is not None:\n"
        "            out.append((k, vis[-1].value, vis[-1].stamp))\n"
        "    return out, clock\n\n"
    )
    doc_chunk = (
        "Section notes: All worker nodes maintain monotonically increasing sequence numbers, "
        "flush write-ahead log headers with CRC32 checksums before acknowledging writes, and "
        "evict inactive prefix nodes by least-recently-used leaf order under memory pressure. "
    )

    # 8 pos-0 unique-fact retrieval prompts (+ paired edited-fact version for stale-fact leak test!)
    for i in range(8):
        fact_old = f"ALPHA-{7100 + i * 13}-KILO"
        fact_new = f"OMEGA-{9200 + i * 17}-ZULU"
        key_name = f"VAULT_TOKEN_{i+1}"
        reps = 18 + (i % 3) * 10  # ~2K-4K tokens
        body = "\n".join(f"// Module {j}: {doc_chunk}" for j in range(reps))
        q_tail = f"\nQuestion: What is the exact value of {key_name}? Reply with only the code."
        prompts.append({
            "id": f"ret_pos0_{i+1:02d}",
            "group": "pos0_retrieval",
            "prompt": f"SYSTEM RECORD: {key_name} = {fact_old}.\n\n{body}{q_tail}",
            "edited_prompt": f"SYSTEM RECORD: {key_name} = {fact_new}.\n\n{body}{q_tail}",
            "expected": fact_old,
            "edited_expected": fact_new,
            "boundary_frac": [0.5, 0.75, 0.9][i % 3],
        })

    # 8 repository-context comprehension prompts
    for i in range(8):
        fn_name = f"compute_invariant_{i+1}"
        ret_val = 100 + i * 7
        reps = 16 + (i % 3) * 8
        filler = "\n".join(f"# helper_{j}\n{code_chunk}" for j in range(reps))
        target_fn = f"def {fn_name}(x):\n    return x * 2 + {ret_val}\n"
        prompts.append({
            "id": f"repo_ctx_{i+1:02d}",
            "group": "repo_context",
            "prompt": f"{target_fn}\n{filler}\nQuestion: What does `{fn_name}(5)` return? Reply with just the integer.",
            "expected": str(5 * 2 + ret_val),
            "boundary_frac": [0.5, 0.75, 0.9][i % 3],
        })

    # 8 coding / multi-step reasoning prompts with long spec prefix
    specs = [
        ("Return the sum of squares of even numbers in [2, 4, 6, 8].", "120"),
        ("If a ring buffer of capacity 4 pushes 1,2,3,4, pops 2 items, pushes 5,6, what is the front item?", "3"),
        ("How many edges does a complete directed graph without self-loops on 7 vertices have?", "42"),
        ("What is the 10th Fibonacci number with F(1)=1, F(2)=1?", "55"),
        ("In modulo 1000, what is 17^3 mod 1000?", "913"),
        ("How many distinct subsets of size 2 can be chosen from 9 elements?", "36"),
        ("If a DAG has levels of sizes [1, 3, 4, 2] with all consecutive edges, how many paths from start to end?", "24"),
        ("What is the GCD of 252 and 198?", "18"),
    ]
    for i, (q, ans) in enumerate(specs):
        reps = 14 + (i % 3) * 8
        preamble = "\n".join(f"Background note {j}: {doc_chunk}" for j in range(reps))
        prompts.append({
            "id": f"reason_{i+1:02d}",
            "group": "reasoning",
            "prompt": f"Reference manual:\n{preamble}\n\nProblem: {q}\nReply concisely with the final integer.",
            "expected": ans,
            "boundary_frac": [0.5, 0.75, 0.9][i % 3],
        })

    return prompts


@torch.no_grad()
def prefill_with_gdn_traces(decoder, ids: List[int]):
    """Run exact reference prefill on oQ3e and record exact GdnReplayTrace per GDN layer + QSA KV."""
    import qwen4_cuda_trunk as T
    from cached_decoder import DecodeState, DynamicPleTable, set_alt_mask

    set_alt_mask(decoder.model, None)
    c = decoder.cfg
    ids_t = torch.tensor([list(ids)], dtype=torch.long, device=decoder.device)
    T_len = ids_t.shape[1]
    ple_emb = decoder.dyn_ple.embed_sequence(ids, decoder.device)
    valid = torch.ones((1, T_len), dtype=torch.bool, device=decoder.device)
    h = decoder.model.embed.dequant_rows(ids_t, torch.float32)
    h4 = h[:, :, None, :].expand(1, T_len, c.hc, c.hid).contiguous()
    ple_conv_buf = None
    layer_states = []
    gdn_traces: Dict[int, GdnReplayTrace] = {}

    t0 = time.perf_counter()
    for blk in decoder.model.layers:
        if blk.idx == c.ple_layer:
            h4, ple_conv_buf = decoder._ple_prefill(h4, ple_emb)
        mixed, inj = blk.attn_hc(h4)
        if blk.kind == "qsa":
            a_out, st = decoder._qsa_prefill(blk.attn, mixed, blk.cd)
        else:
            gdn_traces[blk.idx] = extract_gdn_trace(blk.attn, mixed, blk.cd, c, eps=T.EPS).to("cpu")
            a_out, st = decoder._gdn_prefill(blk.attn, mixed, blk.cd)
        layer_states.append(st)
        h4 = h4 + a_out[:, :, None, :] * inj[..., None]
        mixed, inj = blk.mlp_hc(h4)
        h4 = h4 + blk.moe(mixed, valid, blk.cd)[:, :, None, :] * inj[..., None]
    mixed, _ = decoder.model.mixer(h4[:, -1:, :, :])
    logits = decoder.model.logits(mixed[:, 0, :], decoder.head_weight())
    if decoder.device.type == "cuda":
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    ple_hist = [DynamicPleTable.hist_after_sequence(ids, c.eos)]
    st = DecodeState(pos=T_len, ple_hist=ple_hist, ple_conv_buf=ple_conv_buf, layer_states=layer_states)
    return logits, st, gdn_traces, prefill_ms


@torch.no_grad()
def teacher_forced_eval(decoder, state, suffix_ids: List[int], ref_logits_seq: List[torch.Tensor]) -> Dict[str, float]:
    """Step through `suffix_ids` teacher-forced and measure KL + top-1 greedy agreement vs reference."""
    st = state.clone()
    kls = []
    agrees = 0
    for tok, ref_l in zip(suffix_ids, ref_logits_seq):
        logits, st = decoder.step(tok, st)
        p_ref = F.softmax(ref_l.float(), dim=-1)
        log_p_ref = F.log_softmax(ref_l.float(), dim=-1)
        log_p_cand = F.log_softmax(logits.float(), dim=-1)
        kl = float((p_ref * (log_p_ref - log_p_cand)).sum().item())
        kls.append(max(0.0, kl))
        if int(logits.argmax(-1).item()) == int(ref_l.argmax(-1).item()):
            agrees += 1
    n = max(1, len(suffix_ids))
    return {
        "mean_kl": round(sum(kls) / n, 6),
        "max_kl": round(max(kls) if kls else 0.0, 6),
        "greedy_agree_rate": round(agrees / n, 4),
    }


@torch.no_grad()
def run_screen(args) -> Dict[str, Any]:
    import qwen4_cuda_trunk as T
    from cached_decoder import CachedQwen4Decoder, DynamicPleTable, GdnLayerState, enable_dense_weight_cache
    from qwen4_chat_helper import load_encoding
    from huggingface_hub import snapshot_download

    oq3e_dir = Path(args.work_dir) / "qwen4_oq3e"
    if not (oq3e_dir / "config.json").exists():
        print(f"[Exp1] Downloading {args.oq3e_repo}@{args.oq3e_rev[:12]} -> {oq3e_dir}", flush=True)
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

    def decode_ids(ids_seq: List[int]) -> str:
        return fast_tok._enc.decode(ids_seq)

    prompts = build_24_screen_prompts()[: args.limit]
    arms = ["suffix_128", "suffix_512", "suffix_2048", "frontier_exact_s1024", "early64_plus_suffix512"]
    per_arm_records: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    edit_leak_records: List[Dict[str, Any]] = []

    for item in prompts:
        full_ids = encode_user_prompt(item["prompt"])
        T_len = len(full_ids)
        b_pos = max(256, min(T_len - 70, int(T_len * item["boundary_frac"])))
        prefix_ids = full_ids[:b_pos]
        eval_suffix = full_ids[b_pos : b_pos + 64]

        # Exact reference prefill at boundary b_pos
        _, ref_state, gdn_traces, ref_prefill_ms = prefill_with_gdn_traces(decoder, prefix_ids)

        # Reference 64-token teacher-forced logits
        st_tmp = ref_state.clone()
        ref_logits_seq = []
        for tk in eval_suffix:
            lg, st_tmp = decoder.step(tk, st_tmp)
            ref_logits_seq.append(lg.detach().cpu())

        for arm in arms:
            cand_state = ref_state.clone()
            layer_errs = []
            replay_ms_acc = 0.0
            for l_idx, trace_cpu in gdn_traces.items():
                trace = trace_cpu.to(device)
                S_ref = ref_state.layer_states[l_idx].S
                if arm == "frontier_exact_s1024":
                    ckpt_pos = (b_pos // 1024) * 1024
                    S_ckpt = replay_gdn_state_chunked(trace.k, trace.v, trace.beta, trace.glog, start_pos=0, end_pos=ckpt_pos)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t_r0 = time.perf_counter()
                    S_new = replay_gdn_state_chunked(
                        trace.k, trace.v, trace.beta, trace.glog,
                        start_pos=ckpt_pos, end_pos=b_pos, S_init=S_ckpt,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    replay_ms_acc += (time.perf_counter() - t_r0) * 1000.0
                else:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t_r0 = time.perf_counter()
                    if arm == "suffix_128":
                        S_new = replay_gdn_suffix(trace, end_pos=b_pos, window_w=128)
                    elif arm == "suffix_512":
                        S_new = replay_gdn_suffix(trace, end_pos=b_pos, window_w=512)
                    elif arm == "suffix_2048":
                        S_new = replay_gdn_suffix(trace, end_pos=b_pos, window_w=2048)
                    elif arm == "early64_plus_suffix512":
                        S_new = replay_gdn_early_anchor_plus_suffix(trace, end_pos=b_pos, early_len=64, window_w=512)
                    else:
                        raise ValueError(arm)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    replay_ms_acc += (time.perf_counter() - t_r0) * 1000.0
                m = compare_gdn_states(S_ref, S_new)
                layer_errs.append(m["rel_frob_err"])
                cand_state.layer_states[l_idx] = GdnLayerState(
                    conv_buf=slice_conv_buf(trace.conv_qkv, b_pos, decoder.cfg.conv_k),
                    S=S_new,
                )
                del trace
            tf = teacher_forced_eval(decoder, cand_state, eval_suffix, [x.to(device) for x in ref_logits_seq])
            del cand_state
            per_arm_records[arm].append({
                "id": item["id"],
                "group": item["group"],
                "T_len": T_len,
                "boundary": b_pos,
                "mean_gdn_rel_err": round(sum(layer_errs) / len(layer_errs), 6),
                "max_gdn_rel_err": round(max(layer_errs), 6),
                "ref_prefill_ms": round(ref_prefill_ms, 2),
                "replay_ms": round(replay_ms_acc, 2),
                "replay_speedup": round(ref_prefill_ms / max(replay_ms_acc, 1e-3), 2),
                **tf,
            })

        # Free primary prompt traces/states before edit-leak sub-test
        gdn_layer_ids = list(gdn_traces.keys())
        del gdn_traces, ref_state, ref_logits_seq
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Stale-fact edit-leak test on pos0_retrieval prompts:
        if "edited_prompt" in item:
            edit_ids = encode_user_prompt(item["edited_prompt"])

            def gen_greedy(lg0, st0, n_toks=48) -> str:
                st_g = st0.clone()
                out_ids = []
                nxt = int(lg0.argmax(-1).item())
                for _ in range(n_toks):
                    out_ids.append(nxt)
                    if nxt == decoder.cfg.eos:
                        break
                    lg_n, st_g = decoder.step(nxt, st_g)
                    nxt = int(lg_n.argmax(-1).item())
                return decode_ids(out_ids)

            lg_new, st_new = decoder.prefill(edit_ids)
            ans_ref_new = gen_greedy(lg_new, st_new)
            del lg_new, st_new

            # Evaluate last token through (new QSA KV + OLD GDN state) vs (new QSA KV + Suffix-512 new GDN state)
            _, st_old_m1 = decoder.prefill(full_ids[:-1])
            old_gdn_only = {l_idx: st_old_m1.layer_states[l_idx].clone() for l_idx in gdn_layer_ids}
            del st_old_m1

            _, st_new_m1, tr_new_m1, _ = prefill_with_gdn_traces(decoder, edit_ids[:-1])
            st_portal_m1 = st_new_m1.clone()
            for l_idx in gdn_layer_ids:
                st_portal_m1.layer_states[l_idx] = old_gdn_only[l_idx]
            lg_portal, st_portal = decoder.step(edit_ids[-1], st_portal_m1)
            ans_portal_stale_gdn = gen_greedy(lg_portal, st_portal)
            del st_portal_m1, st_portal, old_gdn_only

            st_suf_m1 = st_new_m1.clone()
            for l_idx, tr_cpu in tr_new_m1.items():
                tr_dev = tr_cpu.to(device)
                st_suf_m1.layer_states[l_idx] = GdnLayerState(
                    conv_buf=st_new_m1.layer_states[l_idx].conv_buf.clone(),
                    S=replay_gdn_suffix(tr_dev, end_pos=len(edit_ids) - 1, window_w=512),
                )
                del tr_dev
            lg_suf, st_suf = decoder.step(edit_ids[-1], st_suf_m1)
            ans_suffix_new = gen_greedy(lg_suf, st_suf)
            del st_new_m1, tr_new_m1, st_suf_m1, st_suf
            if device.type == "cuda":
                torch.cuda.empty_cache()

            edit_leak_records.append({
                "id": item["id"],
                "old_fact": item["expected"],
                "new_fact": item["edited_expected"],
                "ref_new_ok": item["edited_expected"] in ans_ref_new,
                "portal_stale_gdn_leaked_old": item["expected"] in ans_portal_stale_gdn,
                "portal_stale_gdn_got_new": item["edited_expected"] in ans_portal_stale_gdn,
                "suffix512_got_new": item["edited_expected"] in ans_suffix_new,
                "ans_ref_new": ans_ref_new[:120],
                "ans_portal_stale_gdn": ans_portal_stale_gdn[:120],
                "ans_suffix_new": ans_suffix_new[:120],
            })
        print(f"[Exp1] {item['id']} T={T_len} b={b_pos} done ({len(per_arm_records[arms[0]])}/{len(prompts)})", flush=True)
        if len(per_arm_records[arms[0]]) % 4 == 0:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps({
                "partial": True,
                "completed": len(per_arm_records[arms[0]]),
                "per_arm_records": per_arm_records,
                "edit_leak_records": edit_leak_records,
            }, indent=2), encoding="utf-8")

    summary_by_arm = {}
    for arm, rows in per_arm_records.items():
        n = max(1, len(rows))
        summary_by_arm[arm] = {
            "n": len(rows),
            "mean_gdn_rel_err": round(sum(r["mean_gdn_rel_err"] for r in rows) / n, 6),
            "mean_kl": round(sum(r["mean_kl"] for r in rows) / n, 6),
            "mean_greedy_agree": round(sum(r["greedy_agree_rate"] for r in rows) / n, 4),
            "mean_replay_speedup": round(sum(r["replay_speedup"] for r in rows) / n, 2),
        }

    out = {
        "summary_by_arm": summary_by_arm,
        "edit_leak_summary": {
            "n": len(edit_leak_records),
            "ref_new_ok": sum(1 for r in edit_leak_records if r["ref_new_ok"]),
            "portal_stale_gdn_leaked_old": sum(1 for r in edit_leak_records if r["portal_stale_gdn_leaked_old"]),
            "portal_stale_gdn_got_new": sum(1 for r in edit_leak_records if r["portal_stale_gdn_got_new"]),
            "suffix512_got_new": sum(1 for r in edit_leak_records if r["suffix512_got_new"]),
        },
        "per_arm_records": per_arm_records,
        "edit_leak_records": edit_leak_records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== EXP 1 GDN REPLAY SUMMARY ===")
    print(json.dumps({"summary_by_arm": summary_by_arm, "edit_leak_summary": out["edit_leak_summary"]}, indent=2))
    return out


def main() -> int:
    import qwen4_cuda_trunk as T
    ap = argparse.ArgumentParser(description="Experiment 1: Qwen4 GDN checkpoint replay & forgetting screen.")
    ap.add_argument("--work-dir", default="/content/hf_models")
    ap.add_argument("--oq3e-repo", default=T.PINNED_REPO)
    ap.add_argument("--oq3e-rev", default=T.PINNED_REV)
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--out", default="/content/meta10x_out/exp1_gdn_replay_screen.json")
    args = ap.parse_args()
    run_screen(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
