#!/usr/bin/env python3
"""Campaign #4 — Track 2: Thinking-Anchored Jupiter + Think-Span-KL QSA-Only LoRA on Colab A100 80GB.

Directly fixes Campaign #3 Bet 2/4's code-only <think>-collapse failure mode:
  1. Full `<think> ... </think> + code` encoding (NEVER emits `</think>` at token 0!).
  2. Jupiter pattern-preservation cap (`arXiv:2612.35406`): computes frozen-base NLL on `<think>`
     and `code` spans separately; filters out unnatural high-perplexity thinking traces while
     prioritizing hard positives (higher base code NLL).
  3. Think-Span-Only KL Anchor (`beta=0.05` on `<think>` tokens of train traces + symmetric KL on
     variable-budget frozen-base `<think>` replay anchors; ZERO KL on code tokens!).
  4. Strict 3-arm paired evaluation on UNTOUCHED holdouts (`bet4_eval_12` + `sealed_40` Hard),
     selected strictly on disjoint `dev_lockbox_16`:
       - Arm 0: Frozen base Qwen4-35B-A3B (`lora=False`)
       - Arm 1: Thinking-Anchored QSA-only Q/V LoRA (`r=8, alpha=16`, 30 GDN + 256 MoE 100% frozen)
       - Arm 2: Shuffled-Think Negative Control (same problem->code pairs & think-KL replay,
                cyclically permuted `<think>` traces across problems!)
  5. Evaluates at variable thinking caps (`1024` and `2048`) to check scaling preservation (`2611.26172`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path("/content/repo")
if not REPO.exists():
    REPO = Path("/home/antigravity/qwen4-m3pro-turbo")
for p in (
    Path(__file__).resolve().parent,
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

THINK_CLOSE = 248069
EOS_IM_END = 248046


def frozen_weights_digest(model) -> str:
    h = hashlib.sha256()
    for idx in (0, 3, 19, 39):
        blk = model.layers[idx]
        if blk.kind == "qsa":
            w = blk.attn.q_proj.pw.w
        else:
            w = blk.attn.in_proj_qkv.pw.w
        h.update(w.detach().cpu().numpy().tobytes()[:4096])
    return h.hexdigest()[:16]


def attach_qsa_qv_lora(model, rank: int = 8, alpha: float = 16.0, dropout_p: float = 0.0, seed: int = 42) -> int:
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


def encode_prompt_only(fast_tok, encoder_cls, prompt: str) -> List[int]:
    enc = encoder_cls(fast_tok)
    p_segs = enc.encode([{"role": "user", "content": prompt}], add_generation_prompt=True, reasoning_effort="high")
    p_ids: List[int] = []
    for seg in p_segs:
        if seg.text:
            p_ids.extend(fast_tok.tokenize_segment(seg.text, allow_special=seg.allow_special))
    return p_ids


def encode_thinking_chat_pair(
    fast_tok,
    encoder_cls,
    prompt: str,
    thinking: str,
    code: str,
    max_seq_len: int = 3584,
) -> Tuple[List[int], int, int]:
    """Encode full (prompt, <think>...</think> + ```python code ```).

    Returns (full_ids, prompt_len, think_end_idx) where:
      - full_ids[prompt_len : think_end_idx] is the `<think>` + `</think>` token span
      - full_ids[think_end_idx : ] is the code + `<|im_end|>` token span
    """
    p_ids = encode_prompt_only(fast_tok, encoder_cls, prompt)
    think_body = fast_tok.tokenize_segment(thinking.strip() + "\n", allow_special=False)
    code_body = fast_tok.tokenize_segment("\n```python\n" + code.strip() + "\n```\n", allow_special=False) + [EOS_IM_END]

    # Budget allocation: preserve prompt & code completely; if total exceeds max_seq_len, trim thinking middle cleanly
    budget_for_think = max_seq_len - len(p_ids) - len(code_body) - 1
    if budget_for_think < 64:
        # Trim prompt tail slightly if prompt itself is unusually long
        keep_p = max(256, max_seq_len - len(code_body) - 256)
        p_ids = p_ids[: keep_p - 4] + p_ids[-4:]
        budget_for_think = max(64, max_seq_len - len(p_ids) - len(code_body) - 1)
    if len(think_body) > budget_for_think:
        head = budget_for_think // 2
        tail = budget_for_think - head
        think_body = think_body[:head] + think_body[-tail:]

    think_span = think_body + [THINK_CLOSE]
    full_ids = p_ids + think_span + code_body
    plen = len(p_ids)
    think_end = plen + len(think_span)
    return full_ids, plen, think_end


def extract_py_block(raw: str) -> str:
    if "</think>" in raw:
        raw = raw.split("</think>")[-1]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, re.S | re.I)
    if blocks:
        return blocks[-1].strip() + "\n"
    return raw.strip() + "\n"


def eval_task_hidden(task, code: str) -> Tuple[bool, bool]:
    if not code.strip():
        return False, False
    try:
        compile(code, "solution.py", "exec")
    except SyntaxError:
        return False, False
    with tempfile.TemporaryDirectory(prefix=f"c4t2_{task.task_id}_") as td:
        ws = Path(td) / "ws"
        task.materialize(ws)
        (ws / "solution.py").write_text(code, encoding="utf-8")
        pub_ok, hid_ok, _ = task.check_hidden(ws)
        return bool(pub_ok), bool(hid_ok)


def lora_effective_rank(model) -> Tuple[float, float]:
    ranks = []
    for _, _, ad in model.lora_index.values():
        d = (ad.B.detach().float() @ ad.A.detach().float())
        sv = torch.linalg.svdvals(d)
        sv = sv[sv > 1e-8]
        if sv.numel() == 0:
            ranks.append(0.0)
        else:
            p = sv / sv.sum()
            ranks.append(float(torch.exp(-(p * p.log()).sum()).item()))
    return (round(sum(ranks) / max(1, len(ranks)), 2), round(min(ranks) if ranks else 0.0, 2))


def main() -> int:
    ap = argparse.ArgumentParser(description="Campaign #4 Track 2: Thinking-Anchored Jupiter + Think-Span-KL QSA LoRA")
    ap.add_argument("--work-dir", default="/content/hf_models")
    ap.add_argument("--dataset", required=True, help="Harvested c4_think_dataset.json")
    ap.add_argument("--c4-manifest", required=True, help="Zero-overlap c4_splits_manifest.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--think-kl-beta", type=float, default=0.05)
    ap.add_argument("--replay-kl-beta", type=float, default=0.5)
    ap.add_argument("--jupiter-max-think-nll", type=float, default=2.2, help="Jupiter frozen-base think-span NLL style cap")
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--ckpt-steps", type=int, nargs="+", default=[16, 32, 40])
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=2304)
    ap.add_argument("--eval-lockbox-limit", type=int, default=16)
    ap.add_argument("--eval-sealed-limit", type=int, default=20)
    ap.add_argument("--sealed-think-cap", type=int, default=2048)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--skip-train", action="store_true", help="Load already-saved *.lora.pt checkpoints from --out-dir and run eval only")
    ap.add_argument("--fixed-step", type=int, default=0, help="If >0, skip lockbox selection and evaluate this exact checkpoint step across all 4 arms")
    ap.add_argument("--skip-cap2048", action="store_true", help="Skip secondary cap=2048 pass on bet4_eval_12")
    args = ap.parse_args()

    import qwen4_cuda_trunk as T
    from cached_decoder import CachedQwen4Decoder, DynamicPleTable, ThinkGuard, enable_dense_weight_cache
    from qwen4_chat_helper import load_encoding
    from huggingface_hub import snapshot_download
    import task_loader as TL

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    oq3e_dir = Path(args.work_dir) / "qwen4_oq3e"
    if not (oq3e_dir / "config.json").exists():
        print(f"[Track2] Downloading {T.PINNED_REPO}@{T.PINNED_REV[:12]} -> {oq3e_dir}", flush=True)
        snapshot_download(repo_id=T.PINNED_REPO, revision=T.PINNED_REV, local_dir=str(oq3e_dir), ignore_patterns=["*.md", "*.txt"])

    fast_tok, encoder_cls = load_encoding(oq3e_dir)
    device = torch.device("cuda")
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    if total_gib < 18.0:
        T.LOW_VRAM_OFFLOAD_FROM = 12
        print(f"[Track2] 15-GiB VRAM detected ({total_gib:.1f} GiB) -> T.LOW_VRAM_OFFLOAD_FROM=12, compute_dtype=fp16", flush=True)
    cfg = T.TrunkConfig()
    src = T.ShardedSource(oq3e_dir)
    model = T.build_trunk(src, cfg, device=device, with_lora=False, log=lambda m: print(m, flush=True))
    if total_gib < 18.0:
        model.set_compute_dtype(torch.float16)
    ple_table = T.load_ple_table(src, cfg)
    dyn_ple = DynamicPleTable(ple_table)

    n_ad = attach_qsa_qv_lora(model, rank=args.rank, alpha=args.alpha, dropout_p=0.0, seed=42)
    init_state = {k: v.detach().cpu().clone() for k, v in model.lora_state().items()}
    frozen_hash_pre = frozen_weights_digest(model)
    print(f"[Track2] Attached QSA Q/V LoRA: {n_ad} adapters, {model.trainable_param_count():,} params, frozen_hash={frozen_hash_pre}", flush=True)

    def forward_resp_hidden(ids_seq: List[int], resp_start: int) -> torch.Tensor:
        ids_t = torch.tensor([ids_seq], dtype=torch.long, device=device)
        lengths_t = torch.tensor([len(ids_seq)], dtype=torch.long, device=device)
        ple_e = dyn_ple.embed_sequence(ids_seq, device)
        mixed = model.forward_hidden(ids_t, lengths_t, ple_e)
        return mixed[0, resp_start : len(ids_seq) - 1]

    def chunked_span_metrics(
        ids_seq: List[int],
        plen: int,
        n_think: int,
        *,
        base_hidden_cpu: Optional[torch.Tensor] = None,
        chunk_size: int = 128,
    ) -> Tuple[float, float, float]:
        """Compute (think_nll, code_nll, think_fwd_kl) in 128-token chunks (<=150MB VRAM)."""
        with torch.no_grad():
            h = forward_resp_hidden(ids_seq, plen - 1)
            tg_all = torch.tensor(ids_seq[plen:], dtype=torch.long, device=device)
            bh = base_hidden_cpu.to(device=device) if base_hidden_cpu is not None else None
            T_tot = h.shape[0]
            th_sum, th_cnt, cd_sum, cd_cnt, kl_sum = 0.0, 0, 0.0, 0, 0.0
            for s in range(0, T_tot, chunk_size):
                e = min(T_tot, s + chunk_size)
                lg = model.logits(h[s:e]).float()
                tg = tg_all[s:e]
                per_tok = F.cross_entropy(lg, tg, reduction="none")
                # Split chunk across think [0..n_think) and code [n_think..T_tot)
                th_e = max(0, min(e, n_think) - s)
                if th_e > 0:
                    th_sum += float(per_tok[:th_e].sum().item())
                    th_cnt += th_e
                    if bh is not None:
                        blg = model.logits(bh[s : s + th_e]).float()
                        blp = F.log_softmax(blg, dim=-1)
                        clp = F.log_softmax(lg[:th_e], dim=-1)
                        kl_sum += float((blp.exp() * (blp - clp)).sum(-1).sum().item())
                        del blg, blp, clp
                if th_e < (e - s):
                    cd_sum += float(per_tok[th_e:].sum().item())
                    cd_cnt += (e - s) - th_e
                del lg, per_tok
            del h, tg_all, bh
        return (
            th_sum / max(1, th_cnt),
            cd_sum / max(1, cd_cnt),
            kl_sum / max(1, th_cnt),
        )

    def chunked_backward_step(
        it: Dict[str, Any],
        *,
        think_kl_beta: float,
        replay_kl_beta: float,
        grad_accum: int,
        chunk_size: int = 128,
    ) -> None:
        """Memory-safe chunked lm_head backward: computes exact dL/dh per 128-token chunk, then 1 trunk backward!"""
        ids_seq = it["ids"]
        plen = it["plen"]
        n_th = it["n_think"]
        n_cd = it["n_code"]
        is_rep = it["is_replay"]

        h = forward_resp_hidden(ids_seq, plen - 1)
        h_det = h.detach().requires_grad_(True)
        tg_all = torch.tensor(ids_seq[plen:], dtype=torch.long, device=device)
        bh_think = it["base_think_h_cpu"].to(device=device) if (is_rep or think_kl_beta > 0.0) else None
        T_tot = h.shape[0]

        for s in range(0, T_tot, chunk_size):
            e = min(T_tot, s + chunk_size)
            th_e = max(0, min(e, n_th) - s)
            if is_rep and th_e == 0:
                continue
            h_chunk = h_det[s:e]
            lg = model.logits(h_chunk).float()
            loss_chunk = torch.tensor(0.0, device=device, dtype=torch.float32)

            if is_rep:
                with torch.no_grad():
                    blg = model.logits(bh_think[s : s + th_e]).float()
                    blp = F.log_softmax(blg, dim=-1)
                    del blg
                clp = F.log_softmax(lg[:th_e], dim=-1)
                kl_sum = (blp.exp() * (blp - clp)).sum(-1).sum()
                loss_chunk = loss_chunk + (replay_kl_beta / float(n_th)) * kl_sum
                del blp, clp
            else:
                tg = tg_all[s:e]
                if th_e > 0:
                    ce_th = F.cross_entropy(lg[:th_e], tg[:th_e], reduction="sum")
                    loss_chunk = loss_chunk + (0.5 / float(n_th)) * ce_th
                    if think_kl_beta > 0.0 and bh_think is not None:
                        with torch.no_grad():
                            blg = model.logits(bh_think[s : s + th_e]).float()
                            blp = F.log_softmax(blg, dim=-1)
                            del blg
                        clp = F.log_softmax(lg[:th_e], dim=-1)
                        kl_sum = (blp.exp() * (blp - clp)).sum(-1).sum()
                        loss_chunk = loss_chunk + (think_kl_beta / float(n_th)) * kl_sum
                        del blp, clp
                if th_e < (e - s):
                    ce_cd = F.cross_entropy(lg[th_e:], tg[th_e:], reduction="sum")
                    loss_chunk = loss_chunk + (0.5 / float(n_cd)) * ce_cd

            (loss_chunk / float(grad_accum)).backward()
            del lg, loss_chunk

        h.backward(h_det.grad)
        del h, h_det, tg_all, bh_think

    # Zero-B Identity Gate
    with torch.no_grad():
        probe_ids = encode_prompt_only(fast_tok, encoder_cls, "Return 42.")[:32]
        model.set_lora_enabled(False)
        lg0 = model.logits(forward_resp_hidden(probe_ids, 0)).float()
        model.set_lora_enabled(True)
        lg1 = model.logits(forward_resp_hidden(probe_ids, 0)).float()
        max_diff = float((lg0 - lg1).abs().max().item())
        assert max_diff == 0.0, f"Zero-B identity gate failed: {max_diff}"
        print(f"[Track2] Zero-B Identity Gate PASS (max_logit_diff={max_diff})", flush=True)

    # Load datasets & enforce zero overlap with holdouts
    manifest = json.loads(Path(args.c4_manifest).read_text(encoding="utf-8"))
    ds = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    raw_train: List[Dict[str, Any]] = ds["train_traces"]
    raw_replays: List[Dict[str, Any]] = ds["replay_anchors"]
    sealed_qids = set(manifest["sealed_40_qids"])
    b4_eval_tids = set(manifest["bet4_eval_12_tids"])
    lockbox_qids = [r["question_id"] for r in manifest["dev_lockbox_16"]]

    for rec in raw_train + raw_replays:
        assert rec["question_id"] not in sealed_qids, f"LEAK sealed_40 in train: {rec['id']}"
        assert rec["id"] not in b4_eval_tids, f"LEAK bet4_eval_12 in train: {rec['id']}"
        assert rec["question_id"] not in set(lockbox_qids), f"LEAK dev_lockbox in train: {rec['id']}"

    # Precompute frozen-base hidden states on <think> span (tiny ~4MB/item) & Jupiter NLLs in ONE forward pass!
    def prepare_items(
        traces: List[Dict[str, Any]],
        replays: List[Dict[str, Any]],
        apply_jupiter_filter: bool = True,
        precomputed_replays: Optional[List[Dict[str, Any]]] = None,
    ):
        encoded = []
        model.eval()
        model.set_lora_enabled(False)
        pairs_to_run: List[Tuple[bool, List[Dict[str, Any]]]] = [(False, traces)]
        if precomputed_replays is None:
            pairs_to_run.append((True, replays))
        with torch.no_grad():
            for is_rep, lst in pairs_to_run:
                for ex in lst:
                    if len(ex.get("thinking", "").strip()) < 40 or not ex.get("code", "").strip():
                        continue
                    ids, plen, tend = encode_thinking_chat_pair(
                        fast_tok, encoder_cls, ex["prompt"], ex["thinking"], ex["code"], max_seq_len=args.max_seq_len
                    )
                    n_think = tend - plen
                    n_code = len(ids) - tend
                    if n_think < 8 or n_code < 8:
                        continue
                    h = forward_resp_hidden(ids, plen - 1)
                    base_think_h_cpu = h[:n_think].detach().to(torch.bfloat16).cpu()
                    tg_all = torch.tensor(ids[plen:], dtype=torch.long, device=device)
                    T_tot = h.shape[0]
                    th_sum, th_cnt, cd_sum, cd_cnt = 0.0, 0, 0.0, 0
                    for s in range(0, T_tot, 128):
                        e = min(T_tot, s + 128)
                        lg = model.logits(h[s:e]).float()
                        per_tok = F.cross_entropy(lg, tg_all[s:e], reduction="none")
                        th_e = max(0, min(e, n_think) - s)
                        if th_e > 0:
                            th_sum += float(per_tok[:th_e].sum().item())
                            th_cnt += th_e
                        if th_e < (e - s):
                            cd_sum += float(per_tok[th_e:].sum().item())
                            cd_cnt += (e - s) - th_e
                        del lg, per_tok
                    del h, tg_all
                    torch.cuda.empty_cache()
                    encoded.append({
                        "id": ex["id"],
                        "is_replay": is_rep,
                        "ids": ids,
                        "plen": plen,
                        "n_think": n_think,
                        "n_code": n_code,
                        "base_think_nll": round(th_sum / max(1, th_cnt), 4),
                        "base_code_nll": round(cd_sum / max(1, cd_cnt), 4),
                        "base_think_h_cpu": base_think_h_cpu,
                    })
        train_items = [x for x in encoded if not x["is_replay"]]
        rep_items = list(precomputed_replays) if precomputed_replays is not None else [x for x in encoded if x["is_replay"]]
        if apply_jupiter_filter and len(train_items) > 8:
            kept = [x for x in train_items if x["base_think_nll"] <= args.jupiter_max_think_nll]
            if len(kept) >= 8:
                dropped = len(train_items) - len(kept)
                print(f"[Track2 Jupiter Filter] Kept {len(kept)}/{len(train_items)} traces (dropped {dropped} with base_think_nll > {args.jupiter_max_think_nll})", flush=True)
                train_items = kept
        train_items.sort(key=lambda x: -x["base_code_nll"])
        print(
            f"[Track2 Pool] train={len(train_items)} (mean_think_nll={sum(x['base_think_nll'] for x in train_items)/max(1,len(train_items)):.3f}, "
            f"mean_code_nll={sum(x['base_code_nll'] for x in train_items)/max(1,len(train_items)):.3f}), replays={len(rep_items)}",
            flush=True,
        )
        return train_items + rep_items

    def train_arm(
        items: List[Dict[str, Any]],
        tag: str,
        *,
        think_kl_beta: float,
        replay_kl_beta: float,
    ) -> Tuple[Dict[int, Dict[str, torch.Tensor]], List[Dict[str, Any]]]:
        model.load_lora_state(init_state)
        model.set_lora_enabled(True)
        opt = torch.optim.AdamW(model.lora_parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        total_steps = args.max_steps
        warmup = max(2, int(0.06 * total_steps))

        def lr_mult(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = (step - warmup) / max(1, total_steps - warmup)
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        rng = random.Random(42)
        saved: Dict[int, Dict[str, torch.Tensor]] = {}
        metrics: List[Dict[str, Any]] = []
        opt_step = 0
        t0 = time.monotonic()

        active_items = items if replay_kl_beta > 0.0 else [x for x in items if not x["is_replay"]]

        while opt_step < total_steps:
            model.train()
            order = list(range(len(active_items)))
            rng.shuffle(order)
            opt.zero_grad(set_to_none=True)
            accum = 0
            for idx in order:
                if opt_step >= total_steps:
                    break
                it = active_items[idx]
                chunked_backward_step(
                    it,
                    think_kl_beta=think_kl_beta,
                    replay_kl_beta=replay_kl_beta,
                    grad_accum=args.grad_accum,
                )
                accum += 1
                if accum >= args.grad_accum:
                    for pg in opt.param_groups:
                        pg["lr"] = args.lr * lr_mult(opt_step)
                    torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    accum = 0
                    opt_step += 1
                    torch.cuda.empty_cache()

                    if opt_step in args.ckpt_steps:
                        model.eval()
                        tr_th_nll, tr_cd_nll, rep_kls = [], [], []
                        for e_it in items:
                            tn, cn, kl = chunked_span_metrics(
                                e_it["ids"], e_it["plen"], e_it["n_think"],
                                base_hidden_cpu=e_it["base_think_h_cpu"] if e_it["is_replay"] else None,
                            )
                            if e_it["is_replay"]:
                                rep_kls.append(kl)
                            else:
                                tr_th_nll.append(tn)
                                tr_cd_nll.append(cn)
                        er_mean, er_min = lora_effective_rank(model)
                        ba_norms = [
                            float((ad.scale * (ad.B.detach().float() @ ad.A.detach().float())).norm().item())
                            for _, _, ad in model.lora_index.values()
                        ]
                        rec = {
                            "tag": tag,
                            "step": opt_step,
                            "train_think_nll": round(sum(tr_th_nll) / max(1, len(tr_th_nll)), 4),
                            "train_code_nll": round(sum(tr_cd_nll) / max(1, len(tr_cd_nll)), 4),
                            "replay_think_kl": round(sum(rep_kls) / max(1, len(rep_kls)), 5),
                            "erank_mean": er_mean,
                            "erank_min": er_min,
                            "mean_ba_norm": round(sum(ba_norms) / max(1, len(ba_norms)), 4),
                            "wall_s": round(time.monotonic() - t0, 1),
                        }
                        metrics.append(rec)
                        saved[opt_step] = {k: v.detach().cpu().clone() for k, v in model.lora_state().items()}
                        torch.save(saved[opt_step], out_dir / f"{tag}_s{opt_step}.lora.pt")
                        print(f"  [Train {tag} s={opt_step}] {rec}", flush=True)
        return saved, metrics

    if args.skip_train:
        print("[Track2] --skip-train enabled: loading saved LoRA checkpoints from", out_dir, flush=True)
        genuine_ckpts = {st: torch.load(out_dir / f"think_lora_s{st}.lora.pt", map_location="cpu") for st in args.ckpt_steps}
        unanchored_ckpts = {st: torch.load(out_dir / f"unanchored_sft_s{st}.lora.pt", map_location="cpu") for st in args.ckpt_steps}
        negctrl_ckpts = {st: torch.load(out_dir / f"shuffled_think_negctrl_s{st}.lora.pt", map_location="cpu") for st in args.ckpt_steps}
        genuine_metrics, unanchored_metrics, negctrl_metrics = [], [], []
    else:
        genuine_items = prepare_items(raw_train, raw_replays, apply_jupiter_filter=True)
        cached_replays = [x for x in genuine_items if x["is_replay"]]

        # Shuffled-Think Negative Control: keep problem->code glued, cyclically permute <think> traces!
        shuffled_train = []
        if len(raw_train) >= 2:
            for i, ex in enumerate(raw_train):
                other = raw_train[(i + 1) % len(raw_train)]
                shuffled_train.append({**ex, "thinking": other["thinking"]})
        negctrl_items = prepare_items(shuffled_train, raw_replays, apply_jupiter_filter=False, precomputed_replays=cached_replays)

        genuine_ckpts, genuine_metrics = train_arm(genuine_items, "think_lora", think_kl_beta=args.think_kl_beta, replay_kl_beta=args.replay_kl_beta)
        unanchored_ckpts, unanchored_metrics = train_arm(genuine_items, "unanchored_sft", think_kl_beta=0.0, replay_kl_beta=0.0)
        negctrl_ckpts, negctrl_metrics = train_arm(negctrl_items, "shuffled_think_negctrl", think_kl_beta=args.think_kl_beta, replay_kl_beta=args.replay_kl_beta)
        del genuine_items, negctrl_items

    # Verify frozen weights untouched
    frozen_hash_post = frozen_weights_digest(model)
    assert frozen_hash_post == frozen_hash_pre, f"FROZEN WEIGHT DRIFT: {frozen_hash_pre} -> {frozen_hash_post}"

    torch.cuda.empty_cache()

    # Load evaluation suites from task_loader
    all_lcb = TL.load_lcb_v6_tasks(difficulties=("hard", "medium"), limit=500, seed="c4-eval")
    by_qid = {str(t.raw.get("question_id") or t.task_id.replace("lcb_hard_", "").replace("lcb_medium_", "")): t for t in all_lcb}
    by_tid = {t.task_id: t for t in all_lcb}

    lockbox_tasks = [by_qid[q] for q in lockbox_qids[: args.eval_lockbox_limit] if q in by_qid]
    b4_tasks = [by_tid[tid] for tid in manifest["bet4_eval_12_tids"] if tid in by_tid]
    sealed_tasks = [by_qid[q] for q in manifest["sealed_40_qids"][: args.eval_sealed_limit] if q in by_qid]

    eval_dt = torch.float16 if total_gib < 18.0 else torch.bfloat16
    model.set_compute_dtype(eval_dt)
    enable_dense_weight_cache(model, cd=eval_dt)
    decoder = CachedQwen4Decoder(model, dyn_ple, device=device)

    def eval_suite(tasks_list, lora_state: Optional[Dict[str, torch.Tensor]], arm_name: str, think_cap: int, max_new: int) -> Dict[str, Any]:
        if lora_state is None:
            model.set_lora_enabled(False)
        else:
            model.load_lora_state({k: v.to(device) for k, v in lora_state.items()})
            model.set_lora_enabled(True)
        model.eval()
        per_task = []
        bs = args.eval_batch_size
        t0 = time.monotonic()
        for start in range(0, len(tasks_list), bs):
            chunk = tasks_list[start : start + bs]
            pids = []
            guards = []
            for tk in chunk:
                p_txt = tk.raw["problem_md"] + "\n\nStarter file (`solution.py`):\n```python\n" + tk.raw["starter_file"] + "\n```"
                ids = encode_prompt_only(fast_tok, encoder_cls, p_txt)
                pids.append(ids)
                guards.append(ThinkGuard(in_think=True, cap=think_cap, reserve=max_new - think_cap))
            gens = decoder.generate_greedy_batch(pids, max_new_tokens=max_new, guards=guards)
            for tk, g in zip(chunk, gens):
                txt = fast_tok._enc.decode(g["gen_ids"])
                code = extract_py_block(txt)
                pub_ok, hid_ok = eval_task_hidden(tk, code)
                per_task.append({
                    "id": tk.task_id,
                    "pub_ok": pub_ok,
                    "hid_ok": hid_ok,
                    "think_toks": g["reasoning_tokens"],
                    "n_gen": g["n_gen"],
                    "finish": g["finish_reason"],
                })
        n_hid = sum(1 for r in per_task if r["hid_ok"])
        n_pub = sum(1 for r in per_task if r["pub_ok"])
        n_zero_th = sum(1 for r in per_task if r["think_toks"] == 0)
        mean_th = round(sum(r["think_toks"] for r in per_task) / max(1, len(per_task)), 1)
        res = {
            "arm": arm_name,
            "think_cap": think_cap,
            "n": len(per_task),
            "hid_pass": n_hid,
            "pub_pass": n_pub,
            "zero_think_count": n_zero_th,
            "mean_think_toks": mean_th,
            "wall_s": round(time.monotonic() - t0, 1),
            "per_task": per_task,
        }
        print(
            f"  [Eval {arm_name} cap={think_cap}] hid={n_hid}/{len(per_task)} pub={n_pub}/{len(per_task)} "
            f"mean_think={mean_th} zero_think={n_zero_th} wall={res['wall_s']}s",
            flush=True,
        )
        return res

    # 1. Select best checkpoint STRICTLY on disjoint dev_lockbox (or use preregistered --fixed-step)
    lockbox_results: Dict[str, Any] = {}
    if args.fixed_step > 0:
        best_step = args.fixed_step
        print(f"\n=== STEP 1: USING PREREGISTERED FIXED STEP={best_step} (skipping lockbox search) ===", flush=True)
    else:
        print(f"\n=== STEP 1: DEV LOCKBOX CHECKPOINT SELECTION (n={len(lockbox_tasks)}, cap=1024) ===", flush=True)
        lockbox_results["base"] = eval_suite(lockbox_tasks, None, "lockbox_base", think_cap=1024, max_new=1536)
        best_step = args.ckpt_steps[0]
        best_score = (-1, -1)
        for st in args.ckpt_steps:
            r = eval_suite(lockbox_tasks, genuine_ckpts[st], f"lockbox_think_lora_s{st}", think_cap=1024, max_new=1536)
            lockbox_results[f"think_lora_s{st}"] = r
            sc = (r["hid_pass"], -r["zero_think_count"])
            if sc > best_score:
                best_score = sc
                best_step = st
        print(f"[Track2] Selected best checkpoint strictly on dev_lockbox: step={best_step}", flush=True)

    # 2. Single-shot UNTOUCHED Holdout Evaluation:
    print("\n=== STEP 2: UNTOUCHED BET-4 EVAL_12 (cap=1024) ===", flush=True)
    b4_results = {
        "base_cap1024": eval_suite(b4_tasks, None, "b4_base", 1024, 1536),
        "think_lora_cap1024": eval_suite(b4_tasks, genuine_ckpts[best_step], f"b4_think_lora_s{best_step}", 1024, 1536),
        "unanchored_sft_cap1024": eval_suite(b4_tasks, unanchored_ckpts[best_step], f"b4_unanchored_s{best_step}", 1024, 1536),
        "negctrl_cap1024": eval_suite(b4_tasks, negctrl_ckpts[best_step], f"b4_negctrl_s{best_step}", 1024, 1536),
    }
    if not args.skip_cap2048:
        b4_results["base_cap2048"] = eval_suite(b4_tasks, None, "b4_base", 2048, 2816)
        b4_results["think_lora_cap2048"] = eval_suite(b4_tasks, genuine_ckpts[best_step], f"b4_think_lora_s{best_step}", 2048, 2816)

    def write_summary(sealed_res: Dict[str, Any]) -> Dict[str, Any]:
        s = {
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "frozen_hash": frozen_hash_pre,
            "selected_step": best_step,
            "config": {
                "rank": args.rank,
                "alpha": args.alpha,
                "lr": args.lr,
                "think_kl_beta": args.think_kl_beta,
                "replay_kl_beta": args.replay_kl_beta,
                "jupiter_max_think_nll": args.jupiter_max_think_nll,
                "max_seq_len": args.max_seq_len,
            },
            "genuine_train_metrics": genuine_metrics,
            "unanchored_train_metrics": unanchored_metrics,
            "negctrl_train_metrics": negctrl_metrics,
            "dev_lockbox_16": {k: {kk: vv for kk, vv in v.items() if kk != "per_task"} for k, v in lockbox_results.items()},
            "bet4_eval_12": {k: {kk: vv for kk, vv in v.items() if kk != "per_task"} for k, v in b4_results.items()},
            "sealed_hard": {k: {kk: vv for kk, vv in v.items() if kk != "per_task"} for k, v in sealed_res.items()},
            "detailed": {
                "dev_lockbox_16": lockbox_results,
                "bet4_eval_12": b4_results,
                "sealed_hard": sealed_res,
            },
        }
        (out_dir / "track2_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        return s

    write_summary({})

    s_cap = args.sealed_think_cap
    s_max = s_cap + 640
    print(f"\n=== STEP 3: UNTOUCHED SEALED_{len(sealed_tasks)} HARD (cap={s_cap}) ===", flush=True)
    sealed_results = {
        f"base_cap{s_cap}": eval_suite(sealed_tasks, None, "sealed_base", s_cap, s_max),
        f"think_lora_cap{s_cap}": eval_suite(sealed_tasks, genuine_ckpts[best_step], f"sealed_think_lora_s{best_step}", s_cap, s_max),
        f"unanchored_sft_cap{s_cap}": eval_suite(sealed_tasks, unanchored_ckpts[best_step], f"sealed_unanchored_s{best_step}", s_cap, s_max),
        f"negctrl_cap{s_cap}": eval_suite(sealed_tasks, negctrl_ckpts[best_step], f"sealed_negctrl_s{best_step}", s_cap, s_max),
    }

    summary = write_summary(sealed_results)
    print("\n=== TRACK 2 COMPLETE ===", flush=True)
    print(json.dumps({k: summary[k] for k in ("selected_step", "dev_lockbox_16", "bet4_eval_12", "sealed_hard")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
