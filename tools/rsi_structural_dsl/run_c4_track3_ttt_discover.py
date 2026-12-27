#!/usr/bin/env python3
"""Campaign #4 — Track 3: Single-Problem TTT-Discover (`arXiv:2601.16175`) vs Compute-Matched Frozen Best-of-K.

Targets ultra-hard LCB-v6 Hard problems where Campaign #3's frozen B=8 got `0/8` hidden pass.
For each target problem independently (with bit-exact LoRA zero-reset & frozen-weight hash check between problems):
  - Splits official public cases into `train_pub` (used for graded executable RL reward) and
    `lockbox_pub` (last public case held out when n_pub >= 3 to detect reward hacking immediately!).
  - Computes graded executable reward (ZERO hidden test access!):
      0.00 = syntax error / empty
      0.15 = compiles & runs without crashing on all train_pub cases
      +0.60 * (train_pub_passed / len(train_pub))
      +0.25 * (1.0 if all train_pub passed without timeout else 0.0)
  - Arm A (`frozen_best_of_k`): `K` batches of `B=8` sampled rollouts (`lora=False`, T=0.75, top_p=0.95).
  - Arm B (`ttt_discover`): `K` steps of `B=8` sampled rollouts with ephemeral QSA-only Q/V LoRA (`r=8, alpha=16`),
    updating after each batch via TTT-Discover's entropic reward-skewed advantage weighting
    (`w_i = softmax(tau * r_i) - 1/G`, favoring best-of-batch discovery over mean reward) +
    frozen-base KL anchor (`beta=0.04`) on assistant tokens to prevent `<think>` collapse!
  - Anti-hack kill gate: tracks lockbox_pub pass rate across steps; both arms use the EXACT same
    selection rule (best lockbox-passing -> highest train_pub reward) and grade ONCE against
    hidden tests after all rollouts & updates are frozen!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    REPO / "tools" / "rsi_structural_dsl",
    Path("/content/local_frontier_lab"),
    Path("/home/antigravity/local-frontier-lab"),
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_c4_track2_think_lora import (
    EOS_IM_END,
    THINK_CLOSE,
    attach_qsa_qv_lora,
    encode_prompt_only,
    eval_task_hidden,
    extract_py_block,
    frozen_weights_digest,
)


def sample_top_p(logits: torch.Tensor, temperature: float, top_p: float, gen: torch.Generator) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())
    probs = F.softmax(logits.float() / temperature, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)
    mask = cum - sorted_probs > top_p
    sorted_probs[mask] = 0.0
    total = sorted_probs.sum()
    if total <= 0:
        return int(sorted_idx[0].item())
    sorted_probs /= total
    choice = torch.multinomial(sorted_probs, 1, generator=gen)
    return int(sorted_idx[choice].item())


@torch.no_grad()
def generate_sampled_siblings(
    decoder,
    prompt_ids: Sequence[int],
    n_siblings: int,
    *,
    max_new_tokens: int,
    think_cap: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> List[Dict[str, Any]]:
    """Batched B-sibling temperature/top-p sampling sharing one exact prompt."""
    from cached_decoder import BatchedDecodeState, EOS_TOKENS, THINK_OPEN, ThinkGuard

    init_logits = []
    init_states = []
    for _ in range(n_siblings):
        lg, st = decoder.prefill(prompt_ids)
        init_logits.append(lg)
        init_states.append(st)

    bstate = BatchedDecodeState.from_single_states(init_states)
    logits = torch.cat(init_logits, dim=0)
    active_orig = list(range(n_siblings))
    gen_ids: List[List[int]] = [[] for _ in range(n_siblings)]
    finish_reason = ["length"] * n_siblings
    think_forced = [False] * n_siblings
    guards = [ThinkGuard(in_think=True, cap=think_cap, reserve=max_new_tokens - think_cap) for _ in range(n_siblings)]
    rngs = [torch.Generator(device=decoder.device).manual_seed(seed + i * 997) for i in range(n_siblings)]

    for step_idx in range(max_new_tokens):
        if not active_orig:
            break
        remaining = max_new_tokens - step_idx
        next_toks: List[int] = []
        keep_local: List[int] = []
        for loc_i, orig_i in enumerate(active_orig):
            row = logits[loc_i]
            g = guards[orig_i]
            if g.due(remaining):
                tok = THINK_CLOSE
                think_forced[orig_i] = True
            else:
                tok = sample_top_p(row, temperature, top_p, rngs[orig_i])
            g.observe(tok)
            if tok in EOS_TOKENS:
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
        logits, bstate = decoder.step_batch(next_toks, bstate)

    out = []
    for i in range(n_siblings):
        gids = gen_ids[i]
        tt = gids.index(THINK_CLOSE) if THINK_CLOSE in gids else (len(gids) if (prompt_ids and prompt_ids[-1] == THINK_OPEN) else 0)
        out.append({
            "gen_ids": gids,
            "finish_reason": finish_reason[i],
            "n_gen": len(gids),
            "reasoning_tokens": tt,
            "closed_think": THINK_CLOSE in gids,
            "think_forced": think_forced[i],
        })
    return out


def _norm_stdout(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in s.strip().splitlines())


def grade_graded_public(task, code: str, cases: List[Dict[str, Any]], timeout_s: float = 2.5) -> Tuple[float, int, int]:
    """Compute graded executable reward on `cases` (ZERO hidden test access!)."""
    if not code.strip():
        return 0.0, 0, len(cases)
    try:
        compile(code, "solution.py", "exec")
    except SyntaxError:
        return 0.0, 0, len(cases)
    if not cases:
        return 0.1, 0, 0

    mode = cases[0].get("testtype", "stdin")
    fn_name = task.raw.get("fn_name") or ""
    if mode == "functional" and not fn_name:
        m = re.search(r"FN_NAME\s*=\s*['\"]([^'\"]+)['\"]", task.raw.get("public_test_py", ""))
        if m:
            fn_name = m.group(1)

    passed = 0
    ran_clean = 0
    with tempfile.TemporaryDirectory(prefix="c4_ttt_") as td:
        tdp = Path(td)
        (tdp / "solution.py").write_text(code, encoding="utf-8")
        for c in cases:
            if mode == "stdin":
                try:
                    p = subprocess.run([sys.executable, "solution.py"], cwd=tdp, input=c["input"], capture_output=True, text=True, timeout=timeout_s)
                    if p.returncode == 0:
                        ran_clean += 1
                        if _norm_stdout(p.stdout) == _norm_stdout(c["output"]):
                            passed += 1
                except subprocess.TimeoutExpired:
                    pass
            else:
                runner = (
                    "import importlib.util, json, sys\n"
                    "spec = importlib.util.spec_from_file_location('solution', 'solution.py')\n"
                    "mod = importlib.util.module_from_spec(spec)\n"
                    "spec.loader.exec_module(mod)\n"
                    f"fn = getattr(mod, {fn_name!r}, None)\n"
                    f"if fn is None and hasattr(mod, 'Solution'): fn = getattr(mod.Solution(), {fn_name!r}, None)\n"
                    "args = [json.loads(ln) for ln in sys.stdin.read().strip().splitlines()]\n"
                    "print(json.dumps(fn(*args), sort_keys=True))\n"
                )
                try:
                    p = subprocess.run([sys.executable, "-c", runner], cwd=tdp, input=c["input"], capture_output=True, text=True, timeout=timeout_s)
                    if p.returncode == 0:
                        ran_clean += 1
                        if json.loads(p.stdout.strip()) == json.loads(c["output"].strip()):
                            passed += 1
                except (subprocess.TimeoutExpired, ValueError):
                    pass

    n = len(cases)
    clean_bonus = 0.15 * (ran_clean / n)
    pass_frac = passed / n
    all_bonus = 0.25 if passed == n else 0.0
    reward = round(clean_bonus + 0.60 * pass_frac + all_bonus, 4)
    return reward, passed, n


def main() -> int:
    ap = argparse.ArgumentParser(description="Campaign #4 Track 3: Single-Problem TTT-Discover vs Frozen Best-of-K")
    ap.add_argument("--work-dir", default="/content/hf_models")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--task-ids",
        nargs="+",
        default=["lcb_hard_3733", "lcb_hard_abc387_f", "lcb_hard_3701"],
        help="Strictly 0/8 public-failing LCB-v6 Hard targets with >=3 public cases (zero hidden selection leakage)",
    )
    ap.add_argument("--n-steps", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--think-cap", type=int, default=1024)
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--tau", type=float, default=4.0, help="TTT-Discover entropic advantage temperature")
    ap.add_argument("--kl-beta", type=float, default=0.04, help="Frozen-base KL anchor on rollout tokens")
    args = ap.parse_args()

    import qwen4_cuda_trunk as T
    from cached_decoder import CachedQwen4Decoder, DynamicPleTable, enable_dense_weight_cache, disable_dense_weight_cache
    from qwen4_chat_helper import load_encoding
    from huggingface_hub import snapshot_download
    import task_loader as TL

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    oq3e_dir = Path(args.work_dir) / "qwen4_oq3e"
    if not (oq3e_dir / "config.json").exists():
        snapshot_download(repo_id=T.PINNED_REPO, revision=T.PINNED_REV, local_dir=str(oq3e_dir), ignore_patterns=["*.md", "*.txt"])

    fast_tok, encoder_cls = load_encoding(oq3e_dir)
    device = torch.device("cuda")
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    compute_dt = torch.float16 if total_gib < 18.0 else torch.bfloat16
    if total_gib < 18.0:
        T.LOW_VRAM_OFFLOAD_FROM = 12
        print(f"[Track3] 15-GiB VRAM detected ({total_gib:.1f} GiB) -> T.LOW_VRAM_OFFLOAD_FROM=12, compute_dtype=fp16", flush=True)
    cfg = T.TrunkConfig()
    src = T.ShardedSource(oq3e_dir)
    model = T.build_trunk(src, cfg, device=device, with_lora=False, log=lambda m: print(m, flush=True))
    model.set_compute_dtype(compute_dt)
    ple_table = T.load_ple_table(src, cfg)
    dyn_ple = DynamicPleTable(ple_table)

    attach_qsa_qv_lora(model, rank=args.rank, alpha=args.alpha, dropout_p=0.0, seed=42)
    init_state = {k: v.detach().cpu().clone() for k, v in model.lora_state().items()}
    frozen_hash = frozen_weights_digest(model)

    all_lcb = TL.load_lcb_v6_tasks(difficulties=("hard",), limit=200, seed="c4-ttt")
    by_tid = {t.task_id: t for t in all_lcb}
    targets = [by_tid[tid] for tid in args.task_ids if tid in by_tid]
    print(f"[Track3] Loaded {len(targets)} 0/8-unsolved targets (steps={args.n_steps} x B={args.batch_size} = {args.n_steps*args.batch_size} rollouts/arm)", flush=True)

    decoder = CachedQwen4Decoder(model, dyn_ple, device=device)

    def forward_resp_hidden(ids_seq: List[int], resp_start: int) -> torch.Tensor:
        ids_t = torch.tensor([ids_seq], dtype=torch.long, device=device)
        lengths_t = torch.tensor([len(ids_seq)], dtype=torch.long, device=device)
        ple_e = dyn_ple.embed_sequence(ids_seq, device)
        mixed = model.forward_hidden(ids_t, lengths_t, ple_e)
        return mixed[0, resp_start : len(ids_seq) - 1]

    def chunked_rl_backward(full_ids: List[int], plen: int, adv: float, kl_beta: float, chunk_size: int = 128) -> None:
        model.eval()
        model.set_lora_enabled(False)
        with torch.no_grad():
            bh = forward_resp_hidden(full_ids, plen - 1).detach()
        model.train()
        model.set_lora_enabled(True)
        h = forward_resp_hidden(full_ids, plen - 1)
        h_det = h.detach().requires_grad_(True)
        tg_all = torch.tensor(full_ids[plen:], dtype=torch.long, device=device)
        T_tot = h.shape[0]
        for s in range(0, T_tot, chunk_size):
            e = min(T_tot, s + chunk_size)
            with torch.no_grad():
                blg = model.logits(bh[s:e]).float()
                blp = F.log_softmax(blg, dim=-1)
                del blg
            clg = model.logits(h_det[s:e]).float()
            clp = F.log_softmax(clg, dim=-1)
            tok_lp = clp.gather(-1, tg_all[s:e].unsqueeze(-1)).squeeze(-1)
            kl_sum = (clp.exp() * (clp - blp)).sum(-1).sum()
            loss_c = -(adv / float(T_tot)) * tok_lp.sum() + (kl_beta / float(T_tot)) * kl_sum
            loss_c.backward()
            del blp, clg, clp, tok_lp, kl_sum, loss_c
        h.backward(h_det.grad)
        del bh, h, h_det, tg_all

    results = []
    state_path = out_dir / "track3_results.json"

    for t_idx, task in enumerate(targets, 1):
        t0 = time.monotonic()
        pub_cases = task.raw.get("public_cases") or []
        if len(pub_cases) >= 3:
            train_pub = pub_cases[:-1]
            lockbox_pub = pub_cases[-1:]
        else:
            train_pub = pub_cases
            lockbox_pub = pub_cases

        p_txt = task.raw["problem_md"] + "\n\nStarter file (`solution.py`):\n```python\n" + task.raw["starter_file"] + "\n```"
        prompt_ids = encode_prompt_only(fast_tok, encoder_cls, p_txt)
        plen = len(prompt_ids)
        print(f"\n=== [Track3 {t_idx}/{len(targets)}] {task.task_id} (train_pub={len(train_pub)}, lockbox_pub={len(lockbox_pub)}, ptoks={plen}) ===", flush=True)

        # ------------------------------------------------------------------
        # ARM A: Compute-Matched Frozen Best-of-(K*B) Control
        # ------------------------------------------------------------------
        model.set_lora_enabled(False)
        model.eval()
        enable_dense_weight_cache(model, cd=compute_dt)
        frozen_candidates: List[Dict[str, Any]] = []
        frozen_step_max = []
        for step in range(args.n_steps):
            gens = generate_sampled_siblings(
                decoder, prompt_ids, args.batch_size,
                max_new_tokens=args.max_new, think_cap=args.think_cap,
                temperature=args.temperature, top_p=args.top_p,
                seed=900000 + t_idx * 10000 + step * 100,
            )
            step_rs = []
            for g in gens:
                raw_txt = fast_tok._enc.decode(g["gen_ids"])
                code = extract_py_block(raw_txt)
                tr_r, tr_p, tr_n = grade_graded_public(task, code, train_pub)
                lb_r, lb_p, lb_n = grade_graded_public(task, code, lockbox_pub)
                step_rs.append(tr_r)
                frozen_candidates.append({
                    "step": step, "code": code, "train_r": tr_r, "train_pass": tr_p == tr_n,
                    "lockbox_pass": lb_p == lb_n, "think_toks": g["reasoning_tokens"],
                })
            frozen_step_max.append(max(step_rs))
        print(f"  [Frozen@{len(frozen_candidates)}] step_max_r={frozen_step_max} all_pub_pass={sum(1 for c in frozen_candidates if c['train_pass'] and c['lockbox_pass'])}", flush=True)

        # ------------------------------------------------------------------
        # ARM C: Inference-Only Evolutionary Revision Control (lora=False, matched rollouts!)
        # ------------------------------------------------------------------
        model.set_lora_enabled(False)
        model.eval()
        enable_dense_weight_cache(model, cd=compute_dt)
        evo_candidates: List[Dict[str, Any]] = []
        evo_step_max = []
        best_parent_code = ""
        best_parent_r = -1.0
        for step in range(args.n_steps):
            if step == 0 or not best_parent_code:
                step_pids = prompt_ids
            else:
                evo_prompt = (
                    f"{p_txt}\n\n"
                    f"### Best Prior Attempt (partial public score {best_parent_r:.2f}/1.00)\n"
                    f"```python\n{best_parent_code[:2400]}\n```\n\n"
                    f"This attempt still fails one or more public examples. Diagnose the algorithmic flaw "
                    f"or missing edge case and write a complete corrected Python 3 solution."
                )
                step_pids = encode_prompt_only(fast_tok, encoder_cls, evo_prompt)
            gens = generate_sampled_siblings(
                decoder, step_pids, args.batch_size,
                max_new_tokens=args.max_new, think_cap=args.think_cap,
                temperature=args.temperature, top_p=args.top_p,
                seed=925000 + t_idx * 10000 + step * 100,
            )
            step_rs = []
            for g in gens:
                raw_txt = fast_tok._enc.decode(g["gen_ids"])
                code = extract_py_block(raw_txt)
                tr_r, tr_p, tr_n = grade_graded_public(task, code, train_pub)
                lb_r, lb_p, lb_n = grade_graded_public(task, code, lockbox_pub)
                step_rs.append(tr_r)
                evo_candidates.append({
                    "step": step, "code": code, "train_r": tr_r, "train_pass": tr_p == tr_n,
                    "lockbox_pass": lb_p == lb_n, "think_toks": g["reasoning_tokens"],
                })
                if tr_r > best_parent_r and code.strip():
                    best_parent_r = tr_r
                    best_parent_code = code
            evo_step_max.append(max(step_rs))
        print(f"  [EvoInfer@{len(evo_candidates)}] step_max_r={evo_step_max} all_pub_pass={sum(1 for c in evo_candidates if c['train_pass'] and c['lockbox_pass'])}", flush=True)

        # ------------------------------------------------------------------
        # ARM B: Ephemeral Single-Problem TTT-Discover (bit-exact zero reset!)
        # ------------------------------------------------------------------
        assert frozen_weights_digest(model) == frozen_hash, "Frozen weight drift!"
        model.load_lora_state({k: v.to(device) for k, v in init_state.items()})
        model.set_lora_enabled(True)
        opt = torch.optim.AdamW(model.lora_parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

        ttt_candidates: List[Dict[str, Any]] = []
        ttt_step_stats = []

        for step in range(args.n_steps):
            model.eval()
            enable_dense_weight_cache(model, cd=compute_dt)
            gens = generate_sampled_siblings(
                decoder, prompt_ids, args.batch_size,
                max_new_tokens=args.max_new, think_cap=args.think_cap,
                temperature=args.temperature, top_p=args.top_p,
                seed=950000 + t_idx * 10000 + step * 100,
            )
            disable_dense_weight_cache(model)
            torch.cuda.empty_cache()

            batch_recs = []
            for g in gens:
                raw_txt = fast_tok._enc.decode(g["gen_ids"])
                code = extract_py_block(raw_txt)
                tr_r, tr_p, tr_n = grade_graded_public(task, code, train_pub)
                lb_r, lb_p, lb_n = grade_graded_public(task, code, lockbox_pub)
                rec = {
                    "step": step,
                    "gen_ids": g["gen_ids"],
                    "code": code,
                    "raw_txt": raw_txt if (tr_p == tr_n and lb_p == lb_n) else "",
                    "train_r": tr_r,
                    "train_pass": tr_p == tr_n,
                    "lockbox_pass": lb_p == lb_n,
                    "think_toks": g["reasoning_tokens"],
                }
                batch_recs.append(rec)
                ttt_candidates.append({k: v for k, v in rec.items() if k != "gen_ids"})

            rs = [r["train_r"] for r in batch_recs]
            mean_r = sum(rs) / len(rs)
            max_r = max(rs)
            lb_hits = sum(1 for r in batch_recs if r["lockbox_pass"])
            ttt_step_stats.append({
                "step": step,
                "mean_r": round(mean_r, 4),
                "max_r": round(max_r, 4),
                "train_pass": sum(1 for r in batch_recs if r["train_pass"]),
                "lockbox_pass": lb_hits,
                "mean_think": round(sum(r["think_toks"] for r in batch_recs) / len(batch_recs), 1),
            })
            print(f"  [TTT step {step}] {ttt_step_stats[-1]}", flush=True)

            if step == args.n_steps - 1 or (max_r - min(rs) < 1e-6):
                continue

            exps = [math.exp(args.tau * (r - max_r)) for r in rs]
            z = sum(exps)
            advs = [(e / z) - (1.0 / len(rs)) for e in exps]

            opt.zero_grad(set_to_none=True)
            n_updates = 0
            for rec, adv in zip(batch_recs, advs):
                if abs(adv) < 0.02 or len(rec["gen_ids"]) < 8:
                    continue
                full_ids = list(prompt_ids) + list(rec["gen_ids"])
                if len(full_ids) > 2304:
                    full_ids = full_ids[:2304]
                if len(full_ids) <= plen + 4:
                    continue
                chunked_rl_backward(full_ids, plen, adv, args.kl_beta)
                torch.cuda.empty_cache()
                n_updates += 1

            if n_updates > 0:
                torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Identical Zero-Leakage Selection Rule + Single-Shot Hidden Grading
        # + Overfit / Reward-Hacking Audit
        # ------------------------------------------------------------------
        train_expected_lits = [
            _norm_stdout(c["output"]) for c in train_pub
            if len(_norm_stdout(c["output"])) >= 3 and _norm_stdout(c["output"]) not in {"0", "1", "-1", "YES", "NO"}
        ]

        def looks_hardcoded(code_str: str) -> bool:
            if not code_str or len(train_expected_lits) < 2:
                return False
            hits = sum(1 for lit in set(train_expected_lits) if lit in code_str)
            return hits >= 2 and ("if " in code_str or "elif " in code_str)

        def select_and_grade(cands: List[Dict[str, Any]]) -> Dict[str, Any]:
            ranked = sorted(cands, key=lambda c: (c["train_pass"] and c["lockbox_pass"], c["lockbox_pass"], c["train_r"]), reverse=True)
            best = ranked[0]
            pub_ok, hid_ok = eval_task_hidden(task, best["code"])
            all_pub_cands = [c for c in cands if c["train_pass"] and c["lockbox_pass"]]
            reward_hacks = [c for c in cands if c["train_pass"] and not c["lockbox_pass"]]
            hardcode_hits = [c for c in cands if looks_hardcoded(c["code"])]
            any_hid = hid_ok
            if not any_hid:
                seen_codes = {best["code"]}
                for c in all_pub_cands[:12]:
                    if c["code"] in seen_codes:
                        continue
                    seen_codes.add(c["code"])
                    _, h2 = eval_task_hidden(task, c["code"])
                    if h2:
                        any_hid = True
                        break
            return {
                "selected_pub_ok": pub_ok,
                "selected_hid_ok": hid_ok,
                "oracle_hid_ok": any_hid,
                "n_all_pub_pass": len(all_pub_cands),
                "reward_hack_train_only": len(reward_hacks),
                "hardcode_flagged": len(hardcode_hits),
                "zero_think_count": sum(1 for c in cands if c.get("think_toks", 0) == 0),
                "mean_think_toks": round(sum(c.get("think_toks", 0) for c in cands) / max(1, len(cands)), 1),
                "best_train_r": best["train_r"],
                "best_step": best["step"],
                "best_code_preview": best["code"][:1000] if hid_ok else "",
            }

        f_grade = select_and_grade(frozen_candidates)
        e_grade = select_and_grade(evo_candidates)
        t_grade = select_and_grade(ttt_candidates)
        rec_out = {
            "task_id": task.task_id,
            "rollouts_per_arm": args.n_steps * args.batch_size,
            "frozen_best_of_k": f_grade,
            "evo_inference_only": e_grade,
            "ttt_discover": t_grade,
            "frozen_step_max_r": frozen_step_max,
            "evo_step_max_r": evo_step_max,
            "ttt_step_stats": ttt_step_stats,
            "wall_s": round(time.monotonic() - t0, 1),
        }
        results.append(rec_out)
        state_path.write_text(json.dumps({"frozen_hash": frozen_hash, "results": results}, indent=2), encoding="utf-8")
        print(
            f"  [RESULT {task.task_id}] Frozen: sel={f_grade['selected_hid_ok']} ora={f_grade['oracle_hid_ok']} | "
            f"EvoInfer: sel={e_grade['selected_hid_ok']} ora={e_grade['oracle_hid_ok']} | "
            f"TTT-Discover: sel={t_grade['selected_hid_ok']} ora={t_grade['oracle_hid_ok']} wall={rec_out['wall_s']}s",
            flush=True,
        )

    print("\n=== TRACK 3 COMPLETE ===", flush=True)
    f_sel = sum(1 for r in results if r["frozen_best_of_k"]["selected_hid_ok"])
    e_sel = sum(1 for r in results if r["evo_inference_only"]["selected_hid_ok"])
    t_sel = sum(1 for r in results if r["ttt_discover"]["selected_hid_ok"])
    f_ora = sum(1 for r in results if r["frozen_best_of_k"]["oracle_hid_ok"])
    e_ora = sum(1 for r in results if r["evo_inference_only"]["oracle_hid_ok"])
    t_ora = sum(1 for r in results if r["ttt_discover"]["oracle_hid_ok"])
    print(f"Summary (n={len(results)}): Frozen sel={f_sel} (ora={f_ora}) | EvoInfer sel={e_sel} (ora={e_ora}) | TTT-Discover sel={t_sel} (ora={t_ora})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
