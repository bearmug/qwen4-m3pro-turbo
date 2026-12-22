#!/usr/bin/env python3
"""Causal Prefill State-Transplant Dissection for Qwen4-35B-A3B 2-bit Thinking Bloat.

Given the Stage 4C double dissociation (pulse_prefill_only erases 92% of 2-bit thinking bloat
while pulse_hot_first_8 stays bloated), this script transplants individual prefill state
components from oQ3e into an all-q2 (100% 2-bit decode) run to isolate the exact causal carrier:

  1. transplant_pos0_only      : 2-bit GDN + 2-bit QSA KV + oQ3e pos-0 logits -> 100% 2-bit decode
  2. transplant_gdn_only       : oQ3e 30-layer GDN state + 2-bit QSA KV + 2-bit pos-0 logits -> 100% 2-bit decode
  3. transplant_qsa_only       : 2-bit GDN + oQ3e 10-layer QSA KV + 2-bit pos-0 logits -> 100% 2-bit decode
  4. transplant_gdn_plus_pos0  : oQ3e 30-layer GDN state + 2-bit QSA KV + oQ3e pos-0 logits -> 100% 2-bit decode
  5. transplant_qsa_plus_pos0  : 2-bit GDN + oQ3e 10-layer QSA KV + oQ3e pos-0 logits -> 100% 2-bit decode
  6. transplant_prefill_mid8   : prefill with L16..L23 at oQ3e (32 layers 2-bit) -> 100% 2-bit decode
  7. transplant_prefill_gdn_mid8_plus_qsa : oQ3e prefill for L16..L23 + all 10 QSA layers -> 100% 2-bit decode
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for _p in (
    HERE,
    REPO / "tools",
    REPO / "tools" / "counterfactual_lora",
    REPO / "tools" / "pareto_2bit",
    REPO / "evals",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cached_decoder as CD  # noqa: E402
import colab_gate0_and_mech as G0  # noqa: E402
import qwen4_cuda_trunk as T  # noqa: E402
from qwen4_chat_helper import load_encoding  # noqa: E402


@torch.no_grad()
def decode_from_states_batch(
    decoder: CD.CachedQwen4Decoder,
    prompts: Sequence[Sequence[int]],
    init_logits: List[torch.Tensor],
    init_states: List[CD.DecodeState],
    decode_mask: Sequence[bool],
    max_new_tokens: int = 2048,
) -> List[dict]:
    """Decode B lanes starting from pre-built (possibly transplanted) DecodeStates and initial logits."""
    N = len(prompts)
    bstate = CD.BatchedDecodeState.from_single_states([s.clone() for s in init_states])
    logits = torch.cat([lg.clone() for lg in init_logits], dim=0)
    active_orig = list(range(N))
    gen_ids: List[List[int]] = [[] for _ in range(N)]
    finish_reason: List[str] = ["length"] * N

    for step_idx in range(max_new_tokens):
        if not active_orig:
            break
        next_toks: List[int] = []
        keep_local: List[int] = []
        for loc_i, orig_i in enumerate(active_orig):
            tok = int(torch.argmax(logits[loc_i]).item())
            if tok in CD.EOS_TOKENS:
                finish_reason[orig_i] = "stop"
            else:
                gen_ids[orig_i].append(tok)
                if step_idx + 1 < max_new_tokens:
                    keep_local.append(loc_i)
                    next_toks.append(tok)
        if not keep_local:
            break
        if len(keep_local) < len(active_orig):
            bstate = bstate.select(keep_local)
            active_orig = [active_orig[i] for i in keep_local]
        logits, bstate = decoder.step_batch(next_toks, bstate, use_alt_mask=decode_mask)

    results = []
    for i in range(N):
        gids = gen_ids[i]
        tt = gids.index(CD.THINK_CLOSE) if CD.THINK_CLOSE in gids else (
            len(gids) if (prompts[i] and prompts[i][-1] == CD.THINK_OPEN) else 0
        )
        results.append(
            {
                "gen_ids": gids,
                "finish_reason": finish_reason[i],
                "n_gen": len(gids),
                "reasoning_tokens": tt,
                "closed_think": CD.THINK_CLOSE in gids,
                "think_forced": False,
            }
        )
    return results


def _state_to_device(st: CD.DecodeState, device) -> CD.DecodeState:
    new_layers = []
    for lst in st.layer_states:
        if isinstance(lst, CD.GdnLayerState):
            new_layers.append(CD.GdnLayerState(conv_buf=lst.conv_buf.to(device), S=lst.S.to(device)))
        else:
            new_layers.append(
                CD.QsaLayerState(
                    k_cache=lst.k_cache.to(device),
                    v_cache=lst.v_cache.to(device),
                    idx_raw_tail=None if lst.idx_raw_tail is None else lst.idx_raw_tail.to(device),
                    idx_bk=None if lst.idx_bk is None else lst.idx_bk.to(device),
                )
            )
    return CD.DecodeState(
        pos=st.pos,
        ple_hist=list(st.ple_hist),
        ple_conv_buf=None if st.ple_conv_buf is None else st.ple_conv_buf.to(device),
        layer_states=new_layers,
    )


def transplant_state(
    model: T.Qwen4CudaTrunk,
    q2_st: CD.DecodeState,
    ref_st: CD.DecodeState,
    take_gdn: bool,
    take_qsa: bool,
    take_ple: bool = False,
    device=None,
) -> CD.DecodeState:
    new_layers = []
    for l, blk in enumerate(model.layers):
        if blk.kind == "gdn":
            src = ref_st.layer_states[l] if take_gdn else q2_st.layer_states[l]
        else:
            src = ref_st.layer_states[l] if take_qsa else q2_st.layer_states[l]
        new_layers.append(src.clone())
    ple_buf = (ref_st.ple_conv_buf if take_ple else q2_st.ple_conv_buf)
    out = CD.DecodeState(
        pos=q2_st.pos,
        ple_hist=list(q2_st.ple_hist),
        ple_conv_buf=None if ple_buf is None else ple_buf.clone(),
        layer_states=new_layers,
    )
    return _state_to_device(out, device) if device is not None else out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/hf_models"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/qwen4_track_a/out_dissect"))
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "prefill_dissect_report.json"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu = torch.device("cpu")
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 2**30) if dev.type == "cuda" else 0.0
    print(f"[dissect] device={dev} vram={vram_gb:.1f} GiB", flush=True)

    oq3e_dir = args.work_dir / "qwen4_oq3e"
    fast_tok, encoder_cls = load_encoding(oq3e_dir)
    fast50 = {t["id"]: t for t in json.loads((REPO / "evals" / "phase2_fast_50.json").read_text())["tasks"]}
    tasks = [fast50[tid] for tid in G0.GATE0_TASK_IDS]
    prompts = [G0.encode_task(fast_tok, encoder_cls, t, reasoning_effort="low") for t in tasks]

    cfg = T.TrunkConfig()
    src = T.ShardedSource(oq3e_dir)
    model = T.build_trunk(src, cfg, device=dev, with_lora=False, log=lambda m: print(m, flush=True))
    ple_table = T.load_ple_table(src, cfg)
    dyn_ple = CD.DynamicPleTable(ple_table)
    decoder = CD.CachedQwen4Decoder(model, dyn_ple, device=dev)
    CD.enable_dense_weight_cache(model, cd=torch.bfloat16)

    all_base = [False] * cfg.n_layers
    all_q2 = [True] * cfg.n_layers

    # 1. Prefill all 8 prompts with oQ3e while oQ3e is on GPU; offload states to CPU immediately
    print("\n[dissect] Prefilling 8 prompts with oQ3e...", flush=True)
    ref_logits, ref_states = [], []
    for pids in prompts:
        lg, st = decoder.prefill(pids, use_alt_mask=all_base)
        ref_logits.append(lg.to(cpu))
        ref_states.append(_state_to_device(st, cpu))
        del lg, st
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Offload oQ3e routed experts on <32 GiB GPU and attach ALL 40 q2_g64 layers directly on GPU
    if dev.type == "cuda" and vram_gb < 32.0:
        for blk in model.layers:
            if blk.moe.eg.w.is_cuda:
                for pw in (blk.moe.eg, blk.moe.eu, blk.moe.ed):
                    pw.to("cpu")
                    pw.w, pw.s, pw.b = pw.w.pin_memory(), pw.s.pin_memory(), pw.b.pin_memory()
        torch.cuda.empty_cache()
    n_att = CD.attach_alt_routed_dir(model, args.q2_dir, device=dev)
    assert n_att == cfg.n_layers
    print(f"[dissect] attached {n_att} q2 layers on {dev}; vram={torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

    # 3. Prefill all 8 prompts with all_q2 and with prefill_mid8 (stored on CPU)
    print("[dissect] Prefilling 8 prompts with all_q2...", flush=True)
    q2_logits, q2_states = [], []
    for pids in prompts:
        lg, st = decoder.prefill(pids, use_alt_mask=all_q2)
        q2_logits.append(lg.to(cpu))
        q2_states.append(_state_to_device(st, cpu))
        del lg, st

    mid8_mask = [l not in set(range(16, 24)) for l in range(cfg.n_layers)]
    print("[dissect] Prefilling 8 prompts with mid8-restored...", flush=True)
    mid8_logits, mid8_states = [], []
    for pids in prompts:
        lg, st = decoder.prefill(pids, use_alt_mask=mid8_mask)
        mid8_logits.append(lg.to(cpu))
        mid8_states.append(_state_to_device(st, cpu))
        del lg, st
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Run the 6 causal state-transplant arms ONE AT A TIME on GPU (all decode 100% in 2-bit on GPU!)
    arms_builders = [
        ("transplant_pos0_only", lambda: ([x.to(dev) for x in ref_logits], [_state_to_device(q, dev) for q in q2_states])),
        ("transplant_gdn_only", lambda: ([x.to(dev) for x in q2_logits], [transplant_state(model, q, r, take_gdn=True, take_qsa=False, device=dev) for q, r in zip(q2_states, ref_states)])),
        ("transplant_qsa_only", lambda: ([x.to(dev) for x in q2_logits], [transplant_state(model, q, r, take_gdn=False, take_qsa=True, device=dev) for q, r in zip(q2_states, ref_states)])),
        ("transplant_gdn_plus_pos0", lambda: ([x.to(dev) for x in ref_logits], [transplant_state(model, q, r, take_gdn=True, take_qsa=False, device=dev) for q, r in zip(q2_states, ref_states)])),
        ("transplant_qsa_plus_pos0", lambda: ([x.to(dev) for x in ref_logits], [transplant_state(model, q, r, take_gdn=False, take_qsa=True, device=dev) for q, r in zip(q2_states, ref_states)])),
        ("transplant_prefill_mid8", lambda: ([x.to(dev) for x in mid8_logits], [_state_to_device(m, dev) for m in mid8_states])),
    ]

    report = {"task_ids": G0.GATE0_TASK_IDS, "arms": {}, "status": "running"}
    G0.save_json(report_path, report)

    for arm_name, build_fn in arms_builders:
        ilogits, istates = build_fn()
        ts = time.monotonic()
        gens = decode_from_states_batch(decoder, prompts, ilogits, istates, decode_mask=all_q2, max_new_tokens=args.max_new_tokens)
        del ilogits, istates
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        dt = time.monotonic() - ts
        agg_tps = sum(g["n_gen"] for g in gens) / max(dt, 1e-6)
        cases = []
        for task, gen in zip(tasks, gens):
            graded = G0.split_think_and_grade(fast_tok, task, gen["gen_ids"], gen["finish_reason"])
            cases.append({"id": task["id"], "category": task["category"], **graded})
            print(
                f"  [{arm_name:24s}] {task['id']:22s} pass={int(graded['pass'])} think={graded['reasoning_tokens']:4d} "
                f"tot={graded['total_gen_tokens']:4d} fr={graded['finish_reason']:10s} ({agg_tps:5.1f} agg tok/s, {dt:.1f}s)",
                flush=True,
            )
        n_pass = sum(int(c["pass"]) for c in cases)
        tot_think = sum(c["reasoning_tokens"] for c in cases)
        tot_gen = sum(c["total_gen_tokens"] for c in cases)
        report["arms"][arm_name] = {
            "arm": arm_name,
            "n_tasks": len(cases),
            "passed": n_pass,
            "total_reasoning_tokens": tot_think,
            "total_gen_tokens": tot_gen,
            "total_wall_s": round(dt, 2),
            "sec_per_solved": round(dt / max(1, n_pass), 2),
            "cases": cases,
        }
        G0.save_json(report_path, report)

    print("\n================ PREFILL STATE-TRANSPLANT DISSECTION ================", flush=True)
    for name, s in report["arms"].items():
        print(
            f"{name:26s} pass={s['passed']}/{s['n_tasks']} think={s['total_reasoning_tokens']:5d} "
            f"tot={s['total_gen_tokens']:5d} wall={s['total_wall_s']:6.1f}s",
            flush=True,
        )
    report["status"] = "done"
    G0.save_json(report_path, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
