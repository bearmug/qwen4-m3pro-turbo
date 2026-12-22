#!/usr/bin/env python3
"""Colab A100 runner for Track A Gate 0 (CUDA <-> Metal parity + Q2 reproduction) and
Mechanism Screen (matched-prefix diagnostics, 20% static precision restoration vs random controls,
and counterfactual precision pulses).

Saves incremental JSON checkpoints to --out-dir after every stage so partial results are never lost.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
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
import qwen4_cuda_trunk as T  # noqa: E402
import quant_2bit_core as qc  # noqa: E402
import build_phase2_eval as B  # noqa: E402
from qwen4_chat_helper import load_encoding  # noqa: E402
import make_calib_prompts as MCP  # noqa: E402

GATE0_TASK_IDS = [
    "p2_code_exec_032",             # base think 5   -> q2 654 (130.8x)
    "p2_code_exec_001",             # base think 3   -> q2 378 (126.0x)
    "p2_code_exec_007",             # base think 5   -> q2 502 (100.4x)
    "p2_tool_calling_021",          # base think 5   -> q2 99  (19.8x)
    "p2_code_exec_037",             # base think 312 -> q2 2048 (pass 1->0, length)
    "p2_code_trace_025",            # base think 641 -> q2 2048 (pass 1->0, length)
    "p2_code_trace_002",            # base think 135 -> q2 316  (pass 1->0, stop)
    "p2_code_trace_006",            # base think 252 -> q2 447  (pass 1->0, stop)
]


def save_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def encode_task(fast_tok, encoder_cls, task: dict, reasoning_effort: str = "low") -> List[int]:
    segments = encoder_cls(fast_tok).encode(
        list(task["messages"]),
        tools=task.get("tools"),
        add_generation_prompt=True,
        enable_thinking=None,
        reasoning_effort=reasoning_effort,
    )
    ids: List[int] = []
    for seg in segments:
        if seg.text:
            ids.extend(fast_tok.tokenize_segment(seg.text, allow_special=seg.allow_special))
    return ids


def decode_ids(fast_tok, ids: Sequence[int]) -> str:
    return fast_tok._enc.decode(list(ids))


def _find_tool_param_type(tools: Optional[List[dict]], fn_name: str, key: str) -> str:
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict) or fn.get("name") != fn_name:
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        ps = props.get(key)
        if isinstance(ps, dict):
            pt = ps.get("type")
            if isinstance(pt, str):
                return pt
            if isinstance(pt, list):
                non_null = [x for x in pt if x != "null"]
                return non_null[0] if non_null else "null"
    return ""


def parse_qwen4_tool_calls(visible: str, tools: Optional[List[dict]] = None) -> Tuple[List[dict], str]:
    """Exact Python port of parse_qwen4_tool_call in src/server.mm (XML + JSON fallback)."""
    import re

    calls: List[dict] = []
    # 1. Native Qwen4 XML: <tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>
    for m in re.finditer(r"<tool_call>(.*?)</tool_call>", visible, re.S):
        inner = m.group(1)
        fm = re.search(r"<function=([^>]+)>(.*)</function>", inner, re.S)
        if fm:
            name = fm.group(1).strip()
            body = fm.group(2)
            args_dict: dict = {}
            for pm in re.finditer(r"<parameter=([^>]+)>(.*?)</parameter>", body, re.S):
                key = pm.group(1)
                val = pm.group(2)
                if val.startswith("\r\n"):
                    val = val[2:]
                elif val.startswith("\n"):
                    val = val[1:]
                if val.endswith("\r\n"):
                    val = val[:-2]
                elif val.endswith("\n"):
                    val = val[:-1]
                ptype = _find_tool_param_type(tools, name, key)
                vtrim = val.strip()
                vlow = vtrim.lower()
                if ptype == "string":
                    args_dict[key] = val
                elif ptype == "boolean" and vlow in ("true", "false"):
                    args_dict[key] = (vlow == "true")
                elif (ptype in ("null", "")) and vlow in ("none", "null") and (ptype == "null" or vtrim == "None"):
                    args_dict[key] = None
                elif ptype == "" and vtrim in ("True", "False"):
                    args_dict[key] = (vtrim == "True")
                else:
                    try:
                        args_dict[key] = json.loads(val)
                    except Exception:
                        args_dict[key] = val
            calls.append(
                {
                    "id": f"call_{len(calls)}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
                }
            )
            continue
        # 2. Fallback JSON inside <tool_call>{...}</tool_call>
        jm = re.search(r"(\{.*\})", inner, re.S)
        if jm:
            try:
                obj = json.loads(jm.group(1))
                args = obj.get("arguments", {})
                calls.append(
                    {
                        "id": f"call_{len(calls)}",
                        "type": "function",
                        "function": {
                            "name": obj.get("name", ""),
                            "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                        },
                    }
                )
            except Exception:
                pass
    cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", visible, flags=re.S).strip()
    return calls, cleaned


def split_think_and_grade(fast_tok, task: dict, gen_ids: Sequence[int], finish_reason: str) -> dict:
    """Split <think>...</think> and grade using exact build_phase2_eval.grade_task."""
    if CD.THINK_CLOSE in gen_ids:
        idx = list(gen_ids).index(CD.THINK_CLOSE)
        think_ids = list(gen_ids[:idx])
        vis_ids = list(gen_ids[idx + 1 :])
    else:
        think_ids = list(gen_ids)
        vis_ids = []
    visible = decode_ids(fast_tok, vis_ids).strip()
    tool_calls, cleaned_vis = parse_qwen4_tool_calls(visible, task.get("tools"))
    eff_fr = "tool_calls" if tool_calls else finish_reason
    passed, reason = B.grade_task(task, cleaned_vis if tool_calls else visible, tool_calls, eff_fr)
    return {
        "pass": bool(passed),
        "reason": reason,
        "finish_reason": eff_fr,
        "reasoning_tokens": len(think_ids),
        "visible_tokens": len(vis_ids),
        "total_gen_tokens": len(gen_ids),
        "closed_think": CD.THINK_CLOSE in gen_ids,
        "visible_preview": visible[:500],
        "think_preview": decode_ids(fast_tok, think_ids[:80]),
    }


def eval_arm(
    decoder: CD.CachedQwen4Decoder,
    fast_tok,
    tasks: List[dict],
    prompt_map: Dict[str, List[int]],
    arm_name: str,
    use_alt_mask: Optional[Sequence[bool]],
    max_new_tokens: int = 2048,
    pulse_steps=None,
    pulse_mask=None,
    use_guard: bool = False,
    think_close_bias: float = 0.0,
    record_trace: bool = False,
    batch_size: int = 8,
) -> dict:
    t0 = time.monotonic()
    cases = []
    for b0 in range(0, len(tasks), batch_size):
        chunk_tasks = tasks[b0 : b0 + batch_size]
        chunk_prompts = [prompt_map[t["id"]] for t in chunk_tasks]
        guards = None
        if use_guard:
            res = CD.ThinkGuard.effective_reserve(max_new_tokens, 1024)
            guards = [
                CD.ThinkGuard(
                    in_think=(len(pids) > 0 and pids[-1] == CD.THINK_OPEN),
                    reserve=res,
                    loop_min_tokens=1024,
                    loop_repeat_12=3,
                    loop_window=512,
                    loop_min_span=10,
                )
                for pids in chunk_prompts
            ]
        ts = time.monotonic()
        gens = decoder.generate_greedy_batch(
            chunk_prompts,
            max_new_tokens=max_new_tokens,
            use_alt_mask=use_alt_mask,
            pulse_steps=pulse_steps,
            pulse_mask=pulse_mask,
            guards=guards,
            think_close_bias=think_close_bias,
        )
        dt = time.monotonic() - ts
        agg_toks = sum(g["n_gen"] for g in gens)
        agg_tps = agg_toks / max(dt, 1e-6)
        for task, gen in zip(chunk_tasks, gens):
            tid = task["id"]
            graded = split_think_and_grade(fast_tok, task, gen["gen_ids"], gen["finish_reason"])
            rec = {
                "id": tid,
                "category": task["category"],
                "wall_s": round(dt / len(chunk_tasks), 3),
                "tok_s": round(agg_tps, 2),
                "think_forced": gen["think_forced"],
                "gen_ids": gen["gen_ids"],
                **graded,
            }
            cases.append(rec)
            print(
                f"  [{arm_name}] {tid:22s} pass={int(rec['pass'])} think={rec['reasoning_tokens']:4d} "
                f"tot={rec['total_gen_tokens']:4d} fr={rec['finish_reason']:10s} (batch {agg_tps:5.1f} agg tok/s, {dt:.1f}s)",
                flush=True,
            )
    tot_wall = time.monotonic() - t0
    tot_think = sum(c["reasoning_tokens"] for c in cases)
    tot_gen = sum(c["total_gen_tokens"] for c in cases)
    n_pass = sum(int(c["pass"]) for c in cases)
    summary = {
        "arm": arm_name,
        "n_tasks": len(cases),
        "passed": n_pass,
        "total_reasoning_tokens": tot_think,
        "total_gen_tokens": tot_gen,
        "total_wall_s": round(tot_wall, 2),
        "sec_per_solved": round(tot_wall / max(1, n_pass), 2),
        "cases": [{k: v for k, v in c.items() if k != "gen_ids"} for c in cases],
    }
    return summary, {c["id"]: c["gen_ids"] for c in cases}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/track_a_out"))
    ap.add_argument("--work-dir", type=Path, default=Path("/content/hf_models"))
    ap.add_argument("--oq3e-repo", default=T.PINNED_REPO)
    ap.add_argument("--oq3e-rev", default=T.PINNED_REV)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--qat-steps", type=int, default=75)
    ap.add_argument("--skip-qat-if-present", action="store_true", default=True)
    ap.add_argument("--resume", action="store_true", default=False, help="Skip arms/stages already saved in gate0_mech_report.json")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "gate0_mech_report.json"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 2**30) if dev.type == "cuda" else 0.0
    print(f"[init] device={dev} gpu={gpu_name} vram={vram_gb:.1f} GiB resume={args.resume}", flush=True)

    if args.resume and report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["status"] = "running"
        print(f"[resume] loaded existing report with arms={list(report.get('arms', {}).keys())}", flush=True)
    else:
        report = {
            "gpu": gpu_name,
            "vram_gib": round(vram_gb, 2),
            "oq3e_repo": args.oq3e_repo,
            "oq3e_rev": args.oq3e_rev,
            "gate0_task_ids": GATE0_TASK_IDS,
            "arms": {},
            "diagnostics": {},
            "status": "running",
        }
    save_json(report_path, report)

    # 1. Download pinned oQ3e checkpoint (text + tokenizer + PLE) directly on Colab VM
    from huggingface_hub import snapshot_download

    oq3e_dir = args.work_dir / "qwen4_oq3e"
    t0 = time.monotonic()
    print(f"[dl] downloading {args.oq3e_repo}@{args.oq3e_rev[:12]} -> {oq3e_dir}", flush=True)
    snapshot_download(
        repo_id=args.oq3e_repo,
        revision=args.oq3e_rev,
        local_dir=str(oq3e_dir),
        ignore_patterns=["*.md", "*.txt"],
    )
    print(f"[dl] oQ3e ready in {time.monotonic() - t0:.1f}s", flush=True)

    # 2. Load tokenizer + fast_50 Gate 0 tasks + M3 Pro reference numbers
    fast_tok, encoder_cls = load_encoding(oq3e_dir)
    fast50 = json.loads((REPO / "evals" / "phase2_fast_50.json").read_text(encoding="utf-8"))["tasks"]
    by_id = {t["id"]: t for t in fast50}
    gate0_tasks = [by_id[tid] for tid in GATE0_TASK_IDS]
    prompt_map = {t["id"]: encode_task(fast_tok, encoder_cls, t, reasoning_effort="low") for t in gate0_tasks}

    # Load Mac M3 Pro reference metrics for direct Gate 0 comparison
    def _load_ref(path: Path) -> dict:
        out = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("id") in by_id:
                out[r["id"]] = {
                    "pass": bool(r.get("pass")),
                    "reasoning_tokens": r.get("reasoning_tokens", 0),
                    "finish_reason": r.get("finish_reason"),
                }
        return out

    report["m3pro_ref_oq3e"] = _load_ref(REPO / "results" / "p2_fast50_baseline_turbo_v3.jsonl")
    report["m3pro_ref_q2"] = _load_ref(REPO / "results" / "p2_track4a_q2_g64_fast50.jsonl")
    save_json(report_path, report)

    # 3. Build Qwen4CudaTrunk (exact oQ3e) + CachedQwen4Decoder
    t0 = time.monotonic()
    cfg = T.TrunkConfig()
    src = T.ShardedSource(oq3e_dir)
    model = T.build_trunk(src, cfg, device=dev, with_lora=False, log=lambda m: print(m, flush=True))
    ple_table = T.load_ple_table(src, cfg)
    dyn_ple = CD.DynamicPleTable(ple_table)
    decoder = CD.CachedQwen4Decoder(model, dyn_ple, device=dev)
    cached_b = CD.enable_dense_weight_cache(model, cd=torch.bfloat16)
    print(
        f"[load] trunk loaded in {time.monotonic() - t0:.1f}s; dense_cache={cached_b / 2**30:.2f} GiB; "
        f"vram_alloc={torch.cuda.memory_allocated() / 2**30:.2f} GiB",
        flush=True,
    )

    # 4. Gate 0A: oQ3e greedy parity on the 8 Gate 0 tasks
    all_base = [False] * cfg.n_layers
    base_gen_ids = None
    if args.resume and "oQ3e_stock" in report.get("arms", {}):
        print("\n=== GATE 0A: [resume] skipping oQ3e_stock (already saved) ===", flush=True)
        base_summary = report["arms"]["oQ3e_stock"]
    else:
        print("\n=== GATE 0A: oQ3e CUDA vs M3 Pro parity (8 tasks, batched B=8) ===", flush=True)
        base_summary, base_gen_ids = eval_arm(
            decoder, fast_tok, gate0_tasks, prompt_map, "oQ3e_stock", all_base, max_new_tokens=args.max_new_tokens
        )
        report["arms"]["oQ3e_stock"] = base_summary
        save_json(report_path, report)

    # Quick comparison vs M3 Pro
    for c in base_summary["cases"]:
        ref = report["m3pro_ref_oq3e"][c["id"]]
        print(
            f"  [parity] {c['id']:22s} CUDA pass={int(c['pass'])} think={c['reasoning_tokens']:4d} "
            f"| M3Pro pass={int(ref['pass'])} think={ref['reasoning_tokens']:4d}",
            flush=True,
        )

    # 5. Build Q4MC calibration pack on exact oQ3e (mirrors tools/dump_moe_calib.mm) + run 2-bit QAT
    q2_dir = args.out_dir / "q2_weights" / "q2_g64"
    have_all_q2 = all((q2_dir / f"layer_{l:02d}.safetensors").is_file() for l in range(cfg.n_layers))
    if not (args.skip_qat_if_present and have_all_q2):
        calib_prompts_path = args.out_dir / "calib_prompts.jsonl"
        calib_bin_path = args.out_dir / "moe_calib_pack.bin"
        if not calib_bin_path.is_file():
            print("\n=== Building Q4MC calibration pack from exact oQ3e ===", flush=True)
            cands = MCP.build_candidates()
            calib_seqs = []
            for pid, text in cands:
                ids = MCP.render_ids(fast_tok, encoder_cls, text)
                if MCP.MIN_TOK <= len(ids) <= MCP.MAX_TOK:
                    calib_seqs.append(ids)
            print(f"[calib] {len(calib_seqs)} prompts, dumping Q4MC (max_tokens=3072)...", flush=True)
            t0 = time.monotonic()
            info = CD.dump_q4mc_from_trunk(decoder, calib_seqs, calib_bin_path, max_tokens=3072, stride=1)
            print(f"[calib] Q4MC ready: {info} in {time.monotonic() - t0:.1f}s", flush=True)

        # Free GPU VRAM temporarily while colab_pareto_2bit_qat streams BF16 shards & runs 40-layer QAT
        print("\n=== Running 40-layer 2-bit/g64 GPTQ+LSQ+ QAT (exact pareto_2bit pipeline) ===", flush=True)
        CD.disable_dense_weight_cache(model)
        model.to("cpu")
        decoder._head_w = None
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        qat_tmp = args.work_dir / "qat_tmp"
        qat_tmp.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        qat_cmd = [
            sys.executable,
            str(REPO / "tools" / "pareto_2bit" / "colab_pareto_2bit_qat.py"),
            "--calib", str(calib_bin_path),
            "--out-dir", str(args.out_dir / "q2_weights"),
            "--groups", "64",
            "--qat-steps", str(args.qat_steps),
            "--work-dir", str(qat_tmp),
        ]
        subprocess.run(qat_cmd, check=True)
        print(f"[qat] 40-layer q2_g64 completed in {time.monotonic() - t0:.1f}s", flush=True)

        # Move dense trunk back to GPU. On <32 GiB GPUs (e.g., 22 GiB L4), keep base oQ3e routed
        # experts in pinned CPU RAM so ALL 40 q2_g64 routed layers (~9.4 GiB) fit directly on GPU!
        model.to(dev)
        if dev.type == "cuda" and vram_gb < 32.0:
            for blk in model.layers:
                for pw in (blk.moe.eg, blk.moe.eu, blk.moe.ed):
                    pw.to("cpu")
                    pw.w, pw.s, pw.b = pw.w.pin_memory(), pw.s.pin_memory(), pw.b.pin_memory()
            torch.cuda.empty_cache()
        CD.enable_dense_weight_cache(model, cd=torch.bfloat16)
        decoder._head_w = None

    # 6. Attach q2_g64 routed experts alongside oQ3e (simultaneous residency!)
    # If QAT was skipped on a <32 GiB GPU, offload base routed experts now so q2 fits on GPU.
    if dev.type == "cuda" and vram_gb < 32.0:
        for blk in model.layers:
            if blk.moe.eg.w.is_cuda:
                for pw in (blk.moe.eg, blk.moe.eu, blk.moe.ed):
                    pw.to("cpu")
                    pw.w, pw.s, pw.b = pw.w.pin_memory(), pw.s.pin_memory(), pw.b.pin_memory()
        torch.cuda.empty_cache()

    q2_metrics = json.loads((args.out_dir / "q2_weights" / "pareto_2bit_metrics.json").read_text(encoding="utf-8"))
    ref_metrics = json.loads((REPO / "results" / "p2_track4a_q2_g64_colab_metrics.json").read_text(encoding="utf-8"))
    report["q2_qat_summary"] = {
        "ref_oq3e_mean_cos": ref_metrics.get("oq3e_mean_cos"),
        "ref_q2_mean_cos": ref_metrics.get("q2_qat_mean_cos"),
        "q2_mean_cos": q2_metrics["candidates"]["q2_g64"].get("mean_val_cos"),
        "q2_mean_gptq_cos": q2_metrics["candidates"]["q2_g64"].get("mean_gptq_cos"),
    }
    n_att = CD.attach_alt_routed_dir(model, q2_dir, device=dev)
    assert n_att == cfg.n_layers, f"expected {cfg.n_layers} q2 layers, loaded {n_att}"
    print(
        f"[dual] attached {n_att} q2_g64 layers on {dev}; total vram_alloc={torch.cuda.memory_allocated() / 2**30:.2f} GiB",
        flush=True,
    )

    # 7. Gate 0B: All 40 layers at 2-bit
    all_q2 = [True] * cfg.n_layers
    q2_gen_ids = None
    if args.resume and "all_q2" in report.get("arms", {}):
        print("\n=== GATE 0B: [resume] skipping all_q2 (already saved) ===", flush=True)
        q2_summary = report["arms"]["all_q2"]
    else:
        print("\n=== GATE 0B: all_q2 (40 layers 2-bit) reproduction ===", flush=True)
        q2_summary, q2_gen_ids = eval_arm(
            decoder, fast_tok, gate0_tasks, prompt_map, "all_q2", all_q2, max_new_tokens=args.max_new_tokens
        )
        report["arms"]["all_q2"] = q2_summary
        save_json(report_path, report)

    base_think = max(1, base_summary["total_reasoning_tokens"])
    q2_think = q2_summary["total_reasoning_tokens"]
    bloat_ratio = q2_think / base_think
    print(f"\n[GATE 0B RATIO] think {base_think} -> {q2_think} ({bloat_ratio:.2f}x)", flush=True)

    # 8. Matched-prefix teacher-forced diagnostics on BOTH oQ3e prefixes and q2 prefixes
    have_diag = (
        args.resume
        and len(report.get("diagnostics", {}).get("on_base_prefix", {})) == len(gate0_tasks)
        and len(report.get("diagnostics", {}).get("on_q2_prefix", {})) == len(gate0_tasks)
    )
    if have_diag:
        print("\n=== STAGE 4A: [resume] skipping matched-prefix diagnostics (already saved) ===", flush=True)
        diag_on_base = report["diagnostics"]["on_base_prefix"]
        diag_on_q2 = report["diagnostics"]["on_q2_prefix"]
    else:
        print("\n=== STAGE 4A: Matched-prefix diagnostics (KL, </think> log-odds, router overlap, GDN drift) ===", flush=True)
        if base_gen_ids is None:
            _, base_gen_ids = eval_arm(decoder, fast_tok, gate0_tasks, prompt_map, "oQ3e_stock", all_base, max_new_tokens=args.max_new_tokens)
        if q2_gen_ids is None:
            _, q2_gen_ids = eval_arm(decoder, fast_tok, gate0_tasks, prompt_map, "all_q2", all_q2, max_new_tokens=args.max_new_tokens)
        diag_on_base = {}
        diag_on_q2 = {}
        for task in gate0_tasks:
            tid = task["id"]
            pids = prompt_map[tid]
            bg = base_gen_ids[tid][:512]
            qg = q2_gen_ids[tid][:512]
            diag_on_base[tid] = CD.matched_prefix_diagnostics(decoder, pids, bg, ref_mask=all_base, cand_mask=all_q2)
            diag_on_q2[tid] = CD.matched_prefix_diagnostics(decoder, pids, qg, ref_mask=all_base, cand_mask=all_q2)
            db, dq = diag_on_base[tid], diag_on_q2[tid]
            print(
                f"  [diag] {tid:22s} on_base(kl={db['mean_kl']:.3f}, tc_lo0={db['tc_logodds_delta_at_pos0']:+.2f}, "
                f"tc_lo={db['mean_tc_logodds_delta']:+.2f}, agree={db['top1_agree']:.2f}, 1st_diff={db['first_disagree_pos']}) | "
                f"on_q2(kl={dq['mean_kl']:.3f}, tc_lo={dq['mean_tc_logodds_delta']:+.2f})",
                flush=True,
            )
        report["diagnostics"]["on_base_prefix"] = diag_on_base
        report["diagnostics"]["on_q2_prefix"] = diag_on_q2
        save_json(report_path, report)

    # 9. Stage 4B: Static Selective Precision Restoration (restore 8 layers = 20% to oQ3e, vs random controls!)
    print("\n=== STAGE 4B: Static Selective Precision Restoration (20% = 8 layers restored to oQ3e) ===", flush=True)
    cos_gaps = []
    for l in range(cfg.n_layers):
        oc = ref_metrics["oq3e"][str(l)]["cos"]
        qc_val = q2_metrics["candidates"]["q2_g64"]["layers"][str(l)]["qat_cos"]
        cos_gaps.append((qc_val - oc, l))
    cos_gaps.sort()
    worst8_cos = sorted([l for _, l in cos_gaps[:8]])

    mean_ro = np.mean([d["layer_router_overlap"] for d in diag_on_q2.values()], axis=0)
    worst8_router = sorted(np.argsort(mean_ro)[:8].tolist())

    rng0 = random.Random(202601)
    rand8_s0 = sorted(rng0.sample(range(cfg.n_layers), 8))
    rng1 = random.Random(202602)
    rand8_s1 = sorted(rng1.sample(range(cfg.n_layers), 8))

    def mask_restoring(layers_to_restore: Sequence[int]) -> List[bool]:
        s = set(layers_to_restore)
        return [l not in s for l in range(cfg.n_layers)]

    restoration_configs = [
        ("restore_first8", list(range(0, 8))),
        ("restore_mid8", list(range(16, 24))),
        ("restore_last8", list(range(32, 40))),
        ("restore_worst8_cos", worst8_cos),
        ("restore_worst8_router", worst8_router),
        ("restore_random8_s0", rand8_s0),
        ("restore_random8_s1", rand8_s1),
    ]
    report["restoration_layer_sets"] = {name: ls for name, ls in restoration_configs}
    save_json(report_path, report)

    for name, restore_ls in restoration_configs:
        if args.resume and name in report.get("arms", {}):
            print(f"  [resume] skipping {name} (already saved)", flush=True)
            continue
        m = mask_restoring(restore_ls)
        summ, _ = eval_arm(
            decoder, fast_tok, gate0_tasks, prompt_map, name, m, max_new_tokens=args.max_new_tokens
        )
        report["arms"][name] = summ
        save_json(report_path, report)

    # 10. Stage 4C: Counterfactual Precision Pulses (hot-switch vs clean-replay) + Cheap Controls
    print("\n=== STAGE 4C: Counterfactual Precision Pulses & Cheap Inference Controls ===", flush=True)
    pulse_configs = [
        ("pulse_prefill_only", all_q2, {-1}, all_base, False, 0.0),
        ("pulse_hot_first_8", all_q2, set(range(0, 8)), all_base, False, 0.0),
        ("pulse_clean_prefill_plus_8", all_q2, {-1, *range(0, 8)}, all_base, False, 0.0),
        ("q2_tc_bias_p1p5", all_q2, None, None, False, 1.5),
        ("q2_tc_bias_p3p0", all_q2, None, None, False, 3.0),
        ("q2_thinkguard", all_q2, None, None, True, 0.0),
        ("oQ3e_thinkguard", all_base, None, None, True, 0.0),
    ]
    for name, umask, psteps, pmask, uguard, tcb in pulse_configs:
        if args.resume and name in report.get("arms", {}):
            print(f"  [resume] skipping {name} (already saved)", flush=True)
            continue
        summ, _ = eval_arm(
            decoder,
            fast_tok,
            gate0_tasks,
            prompt_map,
            name,
            umask,
            max_new_tokens=args.max_new_tokens,
            pulse_steps=psteps,
            pulse_mask=pmask,
            use_guard=uguard,
            think_close_bias=tcb,
        )
        report["arms"][name] = summ
        save_json(report_path, report)

    # Summary leaderboard
    print("\n================ GATE 0 & MECHANISM SCREEN SUMMARY ================", flush=True)
    print(f"{'Arm':26s} {'Pass':>6s} {'Think':>7s} {'Ratio':>7s} {'TotalGen':>9s} {'Wall(s)':>8s}", flush=True)
    for arm_name, s in report["arms"].items():
        r = s["total_reasoning_tokens"] / max(1, base_think)
        print(
            f"{arm_name:26s} {s['passed']:2d}/{s['n_tasks']:<3d} {s['total_reasoning_tokens']:7d} "
            f"{r:6.2f}x {s['total_gen_tokens']:9d} {s['total_wall_s']:8.1f}",
            flush=True,
        )

    report["status"] = "done"
    save_json(report_path, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
