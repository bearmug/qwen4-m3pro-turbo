#!/usr/bin/env python3
"""Experiment 2 core: Batch-Aware MoE Expert Sharing (OEA / XShare / BASE / SERE) for Qwen4-35B-A3B.

All approximate policies preserve K=8 active experts per token (never dropping K),
reducing the unique batch expert union U_l = |union_{i=1..B} E_{l,i}| to cut
HBM/unified-memory weight-load bandwidth on Apple Silicon & CUDA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class BatchRouteResult:
    expert_ids: torch.Tensor      # [B, K] int64
    expert_weights: torch.Tensor  # [B, K] float32 (renormalized)
    unique_experts: int           # U_l
    sharing_ratio: float          # (B * K) / U_l


def _renorm_weights(probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    w = probs.gather(-1, ids)
    return w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def compute_union_stats(
    expert_ids: torch.Tensor,
    *,
    baseline_unique: Optional[int] = None,
    moe_decode_time_frac: float = 0.62,
) -> Dict[str, float]:
    """Compute U_l, sharing ratio R_l, unique-byte reduction, and Amdahl predicted speedup."""
    B, K = expert_ids.shape
    U = int(torch.unique(expert_ids).numel())
    R = (B * K) / max(U, 1)
    out = {"B": B, "K": K, "unique_experts": U, "sharing_ratio": round(R, 4)}
    if baseline_unique is not None and baseline_unique > 0:
        red = 1.0 - (U / baseline_unique)
        # Amdahl speedup assuming MoE expert weight reads take `moe_decode_time_frac` of decode time
        speedup = 1.0 / ((1.0 - moe_decode_time_frac) + moe_decode_time_frac * (U / baseline_unique))
        out["unique_reduction_pct"] = round(100.0 * red, 2)
        out["predicted_decode_speedup"] = round(speedup, 4)
    return out


def route_exact_topk(router_logits: torch.Tensor, k: int = 8) -> BatchRouteResult:
    """Arm A: Standard exact Top-K routing."""
    probs = F.softmax(router_logits.float(), dim=-1)
    w, ids = torch.topk(probs, k, dim=-1)
    w = w / w.sum(dim=-1, keepdim=True)
    U = int(torch.unique(ids).numel())
    return BatchRouteResult(ids, w, U, (router_logits.shape[0] * k) / max(U, 1))


def route_oea_xshare(
    router_logits: torch.Tensor,
    *,
    k: int = 8,
    target_union_frac: float = 0.80,
    k_core: int = 4,
    cand_pool: int = 24,
) -> BatchRouteResult:
    """Arm C (OEA 2511.02237 + XShare 2602.07265):
    Preserve each token's top `k_core` experts unconditionally; iteratively prune
    least-important tail-only experts from the batch union down to
    `ceil(U_exact * target_union_frac)` and reassign displaced tail slots to the
    highest-scoring expert ALREADY in the surviving batch union (keeping K=8/token).
    """
    probs = F.softmax(router_logits.float(), dim=-1)
    B, E = probs.shape
    _, top_pool = torch.topk(probs, min(cand_pool, E), dim=-1)
    exact_ids = top_pool[:, :k].clone()
    U_exact = int(torch.unique(exact_ids).numel())
    target_u = max(k, int(round(U_exact * target_union_frac)))

    if U_exact <= target_u or B <= 1:
        w = _renorm_weights(probs, exact_ids)
        return BatchRouteResult(exact_ids, w, U_exact, (B * k) / max(U_exact, 1))

    # Core experts (top `k_core` per token) are pinned so primary semantics never drop.
    core_set = set(int(x) for x in torch.unique(exact_ids[:, :k_core]).tolist())
    active_set = set(int(x) for x in torch.unique(exact_ids).tolist())

    # Score each non-core active expert by total router probability mass across the batch.
    while len(active_set) > target_u:
        removable = [e for e in active_set if e not in core_set]
        if not removable:
            break
        # Pick removable expert with minimum total router mass across tokens currently selecting it.
        best_drop = min(
            removable,
            key=lambda e: float((probs[:, e] * (exact_ids == e).any(dim=-1)).sum().item()),
        )
        active_set.remove(best_drop)
        # Reassign any token that had `best_drop` in its active set to its highest-prob remaining active expert.
        active_list = sorted(active_set)
        active_t = torch.tensor(active_list, dtype=torch.long, device=probs.device)
        for b in range(B):
            row = exact_ids[b]
            mask_drop = (row == best_drop)
            if mask_drop.any():
                present = set(int(x) for x in row.tolist())
                cand_e = [e for e in active_list if e not in present]
                if not cand_e:
                    continue
                cand_t = torch.tensor(cand_e, dtype=torch.long, device=probs.device)
                best_rep = int(cand_t[probs[b, cand_t].argmax()].item())
                pos = int(torch.nonzero(mask_drop, as_tuple=False)[0].item())
                exact_ids[b, pos] = best_rep

    U = int(torch.unique(exact_ids).numel())
    w = _renorm_weights(probs, exact_ids)
    return BatchRouteResult(exact_ids, w, U, (B * k) / max(U, 1))


def route_base_removal_error(
    router_logits: torch.Tensor,
    expert_out_norms: torch.Tensor,
    *,
    k: int = 8,
    target_union_frac: float = 0.80,
    k_core: int = 3,
) -> BatchRouteResult:
    """Arm D (BASE 2609.36222): rank batch experts by predicted output removal error
    `sum_b w_{b,e} * ||y_{b,e}||_2` instead of raw router mass, addressing flat router entropy.
    `expert_out_norms`: [B, E] (or [E] calibrated average expert output norm).
    """
    probs = F.softmax(router_logits.float(), dim=-1)
    B, E = probs.shape
    norms = expert_out_norms.float()
    if norms.ndim == 1:
        norms = norms.unsqueeze(0).expand(B, E)
    impact = probs * norms  # predicted L2 removal error contribution per (token, expert)

    _, exact_ids = torch.topk(probs, k, dim=-1)
    U_exact = int(torch.unique(exact_ids).numel())
    target_u = max(k, int(round(U_exact * target_union_frac)))
    if U_exact <= target_u or B <= 1:
        w = _renorm_weights(probs, exact_ids)
        return BatchRouteResult(exact_ids, w, U_exact, (B * k) / max(U_exact, 1))

    # Pin each token's top `k_core` by removal impact.
    _, core_idx = torch.topk(impact.gather(-1, exact_ids), min(k_core, k), dim=-1)
    core_experts = exact_ids.gather(-1, core_idx)
    core_set = set(int(x) for x in torch.unique(core_experts).tolist())
    active_set = set(int(x) for x in torch.unique(exact_ids).tolist())

    while len(active_set) > target_u:
        removable = [e for e in active_set if e not in core_set]
        if not removable:
            break
        best_drop = min(
            removable,
            key=lambda e: float((impact[:, e] * (exact_ids == e).any(dim=-1)).sum().item()),
        )
        active_set.remove(best_drop)
        active_list = sorted(active_set)
        for b in range(B):
            row = exact_ids[b]
            mask_drop = (row == best_drop)
            if mask_drop.any():
                present = set(int(x) for x in row.tolist())
                cand_e = [e for e in active_list if e not in present]
                if not cand_e:
                    continue
                cand_t = torch.tensor(cand_e, dtype=torch.long, device=probs.device)
                best_rep = int(cand_t[impact[b, cand_t].argmax()].item())
                pos = int(torch.nonzero(mask_drop, as_tuple=False)[0].item())
                exact_ids[b, pos] = best_rep

    U = int(torch.unique(exact_ids).numel())
    w = _renorm_weights(probs, exact_ids)
    return BatchRouteResult(exact_ids, w, U, (B * k) / max(U, 1))


def route_sere_similarity(
    router_logits: torch.Tensor,
    expert_sim: torch.Tensor,
    *,
    k: int = 8,
    target_union_frac: float = 0.80,
    k_core: int = 4,
) -> BatchRouteResult:
    """Arm E (SERE 2602.07616): replace least-shared non-core experts with the most
    cosine-similar expert already loaded in the batch union (`expert_sim`: [E, E] cosine matrix).
    """
    probs = F.softmax(router_logits.float(), dim=-1)
    B, E = probs.shape
    _, exact_ids = torch.topk(probs, k, dim=-1)
    U_exact = int(torch.unique(exact_ids).numel())
    target_u = max(k, int(round(U_exact * target_union_frac)))
    if U_exact <= target_u or B <= 1:
        w = _renorm_weights(probs, exact_ids)
        return BatchRouteResult(exact_ids, w, U_exact, (B * k) / max(U_exact, 1))

    core_set = set(int(x) for x in torch.unique(exact_ids[:, :k_core]).tolist())
    active_set = set(int(x) for x in torch.unique(exact_ids).tolist())

    while len(active_set) > target_u:
        removable = [e for e in active_set if e not in core_set]
        if not removable:
            break
        # Drop the removable expert that has the HIGHEST similarity to some other active expert (lowest substitution loss!)
        def best_substitute_loss(e: int) -> float:
            others = [o for o in active_set if o != e]
            max_sim = float(expert_sim[e, others].max().item())
            mass = float((probs[:, e] * (exact_ids == e).any(dim=-1)).sum().item())
            return mass * (1.0 - max_sim)

        best_drop = min(removable, key=best_substitute_loss)
        active_set.remove(best_drop)
        active_list = sorted(active_set)
        for b in range(B):
            row = exact_ids[b]
            mask_drop = (row == best_drop)
            if mask_drop.any():
                present = set(int(x) for x in row.tolist())
                cand_e = [e for e in active_list if e not in present]
                if not cand_e:
                    continue
                cand_t = torch.tensor(cand_e, dtype=torch.long, device=probs.device)
                best_rep = int(cand_t[expert_sim[best_drop, cand_t].argmax()].item())
                pos = int(torch.nonzero(mask_drop, as_tuple=False)[0].item())
                exact_ids[b, pos] = best_rep

    U = int(torch.unique(exact_ids).numel())
    w = _renorm_weights(probs, exact_ids)
    return BatchRouteResult(exact_ids, w, U, (B * k) / max(U, 1))
