#!/usr/bin/env python3
"""Deterministic compiler, validator, uniform sampler, and stochastic mutator for
Astra's preregistered Structural Triton Evolution DSL (Qwen4 3-bit packed MoE).

Grammar (frozen after 100-program pilot gate >=60% valid):
  Program := Node (max depth 2)
  Node    := {"type": "leaf", "cfg": LeafCfg}
           | {"type": "branch", "feature": Feature, "threshold": int, "low": Node, "high": Node}

  Feature := "N" | "M" | "K" | "M_x_N"
  LeafCfg := {
      "work_decomp":  "direct" | "expert_sorted" | "expert_grouped",
      "tile_m":       2 | 4,                           # used when work_decomp == "expert_grouped"
      "packed_decode": "byte" | "uint32_aligned",
      "reduction":    "serial" | "split_k_2" | "split_k_4",
      "unroll_groups": 1 | 2,
      "num_stages":   1 | 2 | 3,
      "evict_w":      "none" | "evict_first" | "evict_last",
      "schedule":     "grid_2d_nm" | "grid_2d_mn" | "flat_1d" | "swizzle_4",
  }

Launch configs (4 legal profiles tested per structural program by inner autotuner):
  [(16, 2), (32, 4), (64, 2), (64, 4)] -> (BLOCK_N, num_warps)
"""
from __future__ import annotations

import copy
import json
import random
import re
from typing import Any, Dict, List, Tuple

FEATURES = ("N", "M", "K", "M_x_N")
THRESHOLDS_BY_FEATURE = {
    "N": (512, 768, 1024, 1536),
    "M": (12, 20, 40, 56),
    "K": (768, 1024, 1536),
    "M_x_N": (12000, 24000, 48000, 96000),
}
WORK_DECOMPS = ("direct", "expert_sorted", "expert_grouped")
TILE_MS = (2, 4)
PACKED_DECODES = ("byte", "uint32_aligned")
REDUCTIONS = ("serial", "split_k_2", "split_k_4")
UNROLL_GROUPS = (1, 2)
NUM_STAGES = (1, 2, 3)
EVICT_WS = ("none", "evict_first", "evict_last")
SCHEDULES = ("grid_2d_nm", "grid_2d_mn", "flat_1d", "swizzle_4")

INNER_LAUNCH_CONFIGS: List[Tuple[int, int]] = [
    (16, 2),
    (32, 4),
    (64, 2),
    (64, 4),
]

BASELINE_PROGRAM: Dict[str, Any] = {
    "type": "leaf",
    "cfg": {
        "work_decomp": "direct",
        "tile_m": 2,
        "packed_decode": "byte",
        "reduction": "serial",
        "unroll_groups": 1,
        "num_stages": 2,
        "evict_w": "none",
        "schedule": "grid_2d_nm",
    },
}


def validate_program(prog: Any, max_depth: int = 2) -> Tuple[bool, str]:
    """Strict grammar validator — NEVER silently fixes invalid proposals."""
    if not isinstance(prog, dict):
        return False, "program must be a JSON object"
    return _validate_node(prog, depth=0, max_depth=max_depth)


def _validate_node(node: Any, depth: int, max_depth: int) -> Tuple[bool, str]:
    if not isinstance(node, dict):
        return False, f"node at depth {depth} must be dict"
    ntype = node.get("type")
    if ntype == "leaf":
        cfg = node.get("cfg")
        if not isinstance(cfg, dict):
            return False, "leaf missing cfg dict"
        checks = [
            ("work_decomp", WORK_DECOMPS),
            ("packed_decode", PACKED_DECODES),
            ("reduction", REDUCTIONS),
            ("unroll_groups", UNROLL_GROUPS),
            ("num_stages", NUM_STAGES),
            ("evict_w", EVICT_WS),
            ("schedule", SCHEDULES),
        ]
        for key, allowed in checks:
            if key not in cfg or cfg[key] not in allowed:
                return False, f"invalid {key}={cfg.get(key)!r}; allowed={allowed}"
        tm = cfg.get("tile_m", 2)
        if tm not in TILE_MS:
            return False, f"invalid tile_m={tm!r}; allowed={TILE_MS}"
        return True, "ok"
    elif ntype == "branch":
        if depth >= max_depth:
            return False, f"branch exceeds max_depth={max_depth}"
        feat = node.get("feature")
        if feat not in FEATURES:
            return False, f"invalid feature={feat!r}; allowed={FEATURES}"
        thr = node.get("threshold")
        if not isinstance(thr, (int, float)) or isinstance(thr, bool) or thr <= 0:
            return False, f"invalid threshold={thr!r}"
        for child_k in ("low", "high"):
            ok, err = _validate_node(node.get(child_k), depth + 1, max_depth)
            if not ok:
                return False, f"{child_k}: {err}"
        return True, "ok"
    return False, f"invalid node type={ntype!r}"


def canonical_key(prog: Dict[str, Any]) -> str:
    """Deterministic hashable key for deduplicating identical structural programs."""
    return json.dumps(prog, sort_keys=True, separators=(",", ":"))


def sample_random_leaf(rng: random.Random) -> Dict[str, Any]:
    return {
        "type": "leaf",
        "cfg": {
            "work_decomp": rng.choice(WORK_DECOMPS),
            "tile_m": rng.choice(TILE_MS),
            "packed_decode": rng.choice(PACKED_DECODES),
            "reduction": rng.choice(REDUCTIONS),
            "unroll_groups": rng.choice(UNROLL_GROUPS),
            "num_stages": rng.choice(NUM_STAGES),
            "evict_w": rng.choice(EVICT_WS),
            "schedule": rng.choice(SCHEDULES),
        },
    }


def sample_uniform_program(rng: random.Random, max_depth: int = 2) -> Dict[str, Any]:
    """Uniform legal structural program sampler (Arm U + 100-program pilot gate)."""
    depth = rng.choice([0, 1, 2]) if max_depth >= 2 else rng.choice([0, max_depth])
    return _sample_node(rng, target_depth=depth)


def _sample_node(rng: random.Random, target_depth: int) -> Dict[str, Any]:
    if target_depth <= 0:
        return sample_random_leaf(rng)
    feat = rng.choice(FEATURES)
    thr = rng.choice(THRESHOLDS_BY_FEATURE[feat])
    # Allow asymmetric subtrees cleanly
    d_lo = rng.choice(range(0, target_depth))
    d_hi = rng.choice(range(0, target_depth))
    return {
        "type": "branch",
        "feature": feat,
        "threshold": thr,
        "low": _sample_node(rng, d_lo),
        "high": _sample_node(rng, d_hi),
    }


def _collect_paths(node: Dict[str, Any], path: Tuple[str, ...] = ()) -> List[Tuple[Tuple[str, ...], Dict[str, Any]]]:
    out = [(path, node)]
    if node["type"] == "branch":
        out.extend(_collect_paths(node["low"], path + ("low",)))
        out.extend(_collect_paths(node["high"], path + ("high",)))
    return out


def _set_at_path(root: Dict[str, Any], path: Tuple[str, ...], new_node: Dict[str, Any]) -> Dict[str, Any]:
    if not path:
        return new_node
    cur = root
    for step in path[:-1]:
        cur = cur[step]
    cur[path[-1]] = new_node
    return root


def mutate_program_uniform(prog: Dict[str, Any], rng: random.Random, max_depth: int = 2) -> Dict[str, Any]:
    """Uniform legal mutation operator on incumbent program (Arm E stochastic evolution baseline)."""
    cand = copy.deepcopy(prog)
    paths = _collect_paths(cand)
    leaves = [(p, n) for p, n in paths if n["type"] == "leaf"]
    branches = [(p, n) for p, n in paths if n["type"] == "branch"]

    ops = ["mutate_leaf_1", "mutate_leaf_2"]
    if any(len(p) < max_depth for p, _ in leaves):
        ops.append("split_leaf")
    if branches:
        ops.extend(["mutate_branch_cond", "collapse_branch"])

    op = rng.choice(ops)
    if op in ("mutate_leaf_1", "mutate_leaf_2"):
        p, leaf = rng.choice(leaves)
        n_edits = 1 if op == "mutate_leaf_1" else 2
        keys = [
            ("work_decomp", WORK_DECOMPS),
            ("tile_m", TILE_MS),
            ("packed_decode", PACKED_DECODES),
            ("reduction", REDUCTIONS),
            ("unroll_groups", UNROLL_GROUPS),
            ("num_stages", NUM_STAGES),
            ("evict_w", EVICT_WS),
            ("schedule", SCHEDULES),
        ]
        for key, allowed in rng.sample(keys, k=n_edits):
            others = [v for v in allowed if v != leaf["cfg"].get(key)]
            if others:
                leaf["cfg"][key] = rng.choice(others)
        return cand
    elif op == "split_leaf":
        splittable = [(p, n) for p, n in leaves if len(p) < max_depth]
        p, leaf = rng.choice(splittable)
        feat = rng.choice(FEATURES)
        thr = rng.choice(THRESHOLDS_BY_FEATURE[feat])
        mut_other = mutate_program_uniform(copy.deepcopy(leaf), rng, max_depth=0)
        new_br = {
            "type": "branch",
            "feature": feat,
            "threshold": thr,
            "low": copy.deepcopy(leaf),
            "high": mut_other,
        }
        if rng.random() < 0.5:
            new_br["low"], new_br["high"] = new_br["high"], new_br["low"]
        return _set_at_path(cand, p, new_br)
    elif op == "mutate_branch_cond":
        p, br = rng.choice(branches)
        if rng.random() < 0.5:
            feat = rng.choice(FEATURES)
            br["feature"] = feat
            br["threshold"] = rng.choice(THRESHOLDS_BY_FEATURE[feat])
        else:
            br["threshold"] = rng.choice(THRESHOLDS_BY_FEATURE[br["feature"]])
        return cand
    else:  # collapse_branch
        p, br = rng.choice(branches)
        kept = copy.deepcopy(br["low"] if rng.random() < 0.5 else br["high"])
        return _set_at_path(cand, p, kept)


def extract_json_program(raw: str) -> Tuple[Dict[str, Any] | None, str]:
    """Extract a single JSON object from Qwen4 output without silently repairing schema bugs."""
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.S)
    candidates = blocks if blocks else []
    if not candidates:
        # Try outermost balanced braces
        i = raw.find("{")
        j = raw.rfind("}")
        if i != -1 and j > i:
            candidates = [raw[i : j + 1]]
    for txt in candidates:
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict):
                # Allow wrapper {"program": {...}} only if explicit
                if "program" in obj and isinstance(obj["program"], dict) and "type" not in obj:
                    obj = obj["program"]
                return obj, "ok"
        except Exception as e:
            last_err = str(e)
    return None, f"json_parse_fail: {locals().get('last_err', 'no JSON object found')}"


# ==============================================================================
# DETERMINISTIC TRITON CODE GENERATOR (correctness-preserving across all combos)
# ==============================================================================
_TRITON_KERNEL_LIBRARY = r'''
import torch
import triton
import triton.language as tl


@triton.jit
def _decode_group_byte(
    W_u8_ptr, e_id, offs_n, mask_n, g, s_we, s_wn, s_wk, EVICT: tl.constexpr
):
    offs_c = tl.arange(0, 8)
    base_w = e_id * s_we + offs_n[:, None] * s_wn + g * 24 * s_wk
    if EVICT == 1:
        b0 = tl.load(W_u8_ptr + base_w + (offs_c[None, :] * 3 + 0) * s_wk, mask=mask_n[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
        b1 = tl.load(W_u8_ptr + base_w + (offs_c[None, :] * 3 + 1) * s_wk, mask=mask_n[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
        b2 = tl.load(W_u8_ptr + base_w + (offs_c[None, :] * 3 + 2) * s_wk, mask=mask_n[:, None], other=0, eviction_policy="evict_first").to(tl.uint32)
    elif EVICT == 2:
        b0 = tl.load(W_u8_ptr + base_w + (offs_c[None, :] * 3 + 0) * s_wk, mask=mask_n[:, None], other=0, eviction_policy="evict_last").to(tl.uint32)
        b1 = tl.load(W_u8_ptr + base_w + (offs_c[None, :] * 3 + 1) * s_wk, mask=mask_n[:, None], other=0, eviction_policy="evict_last").to(tl.uint32)
        b2 = tl.load(W_u8_ptr + base_w + (offs_c[None, :] * 3 + 2) * s_wk, mask=mask_n[:, None], other=0, eviction_policy="evict_last").to(tl.uint32)
    else:
        b0 = tl.load(W_u8_ptr + base_w + (offs_c[None, :] * 3 + 0) * s_wk, mask=mask_n[:, None], other=0).to(tl.uint32)
        b1 = tl.load(W_u8_ptr + base_w + (offs_c[None, :] * 3 + 1) * s_wk, mask=mask_n[:, None], other=0).to(tl.uint32)
        b2 = tl.load(W_u8_ptr + base_w + (offs_c[None, :] * 3 + 2) * s_wk, mask=mask_n[:, None], other=0).to(tl.uint32)
    return b0 | (b1 << 8) | (b2 << 16)


@triton.jit
def _dot_group_u32_single(
    W_u32_ptr, e_id, offs_n, mask_n, g, s_we4, s_wn4,
    X_ptr, x_row, s_xm, s_xk, EVICT: tl.constexpr
):
    # 6 coalesced aligned uint32 loads per 24-byte (64-weight) group!
    base_u = e_id * s_we4 + offs_n * s_wn4 + g * 6
    if EVICT == 1:
        u0 = tl.load(W_u32_ptr + base_u + 0, mask=mask_n, other=0, eviction_policy="evict_first").to(tl.uint32)
        u1 = tl.load(W_u32_ptr + base_u + 1, mask=mask_n, other=0, eviction_policy="evict_first").to(tl.uint32)
        u2 = tl.load(W_u32_ptr + base_u + 2, mask=mask_n, other=0, eviction_policy="evict_first").to(tl.uint32)
        u3 = tl.load(W_u32_ptr + base_u + 3, mask=mask_n, other=0, eviction_policy="evict_first").to(tl.uint32)
        u4 = tl.load(W_u32_ptr + base_u + 4, mask=mask_n, other=0, eviction_policy="evict_first").to(tl.uint32)
        u5 = tl.load(W_u32_ptr + base_u + 5, mask=mask_n, other=0, eviction_policy="evict_first").to(tl.uint32)
    elif EVICT == 2:
        u0 = tl.load(W_u32_ptr + base_u + 0, mask=mask_n, other=0, eviction_policy="evict_last").to(tl.uint32)
        u1 = tl.load(W_u32_ptr + base_u + 1, mask=mask_n, other=0, eviction_policy="evict_last").to(tl.uint32)
        u2 = tl.load(W_u32_ptr + base_u + 2, mask=mask_n, other=0, eviction_policy="evict_last").to(tl.uint32)
        u3 = tl.load(W_u32_ptr + base_u + 3, mask=mask_n, other=0, eviction_policy="evict_last").to(tl.uint32)
        u4 = tl.load(W_u32_ptr + base_u + 4, mask=mask_n, other=0, eviction_policy="evict_last").to(tl.uint32)
        u5 = tl.load(W_u32_ptr + base_u + 5, mask=mask_n, other=0, eviction_policy="evict_last").to(tl.uint32)
    else:
        u0 = tl.load(W_u32_ptr + base_u + 0, mask=mask_n, other=0).to(tl.uint32)
        u1 = tl.load(W_u32_ptr + base_u + 1, mask=mask_n, other=0).to(tl.uint32)
        u2 = tl.load(W_u32_ptr + base_u + 2, mask=mask_n, other=0).to(tl.uint32)
        u3 = tl.load(W_u32_ptr + base_u + 3, mask=mask_n, other=0).to(tl.uint32)
        u4 = tl.load(W_u32_ptr + base_u + 4, mask=mask_n, other=0).to(tl.uint32)
        u5 = tl.load(W_u32_ptr + base_u + 5, mask=mask_n, other=0).to(tl.uint32)

    v0 = u0 & 0xFFFFFF
    v1 = ((u0 >> 24) & 0xFF) | ((u1 & 0xFFFF) << 8)
    v2 = ((u1 >> 16) & 0xFFFF) | ((u2 & 0xFF) << 16)
    v3 = (u2 >> 8) & 0xFFFFFF
    v4 = u3 & 0xFFFFFF
    v5 = ((u3 >> 24) & 0xFF) | ((u4 & 0xFFFF) << 8)
    v6 = ((u4 >> 16) & 0xFFFF) | ((u5 & 0xFF) << 16)
    v7 = (u5 >> 8) & 0xFFFFFF

    offs_8 = tl.arange(0, 8)
    sh = (offs_8 * 3).to(tl.uint32)
    bx = x_row * s_xm + g * 64
    x0 = tl.load(X_ptr + bx + (0 + offs_8) * s_xk).to(tl.float32)
    x1 = tl.load(X_ptr + bx + (8 + offs_8) * s_xk).to(tl.float32)
    x2 = tl.load(X_ptr + bx + (16 + offs_8) * s_xk).to(tl.float32)
    x3 = tl.load(X_ptr + bx + (24 + offs_8) * s_xk).to(tl.float32)
    x4 = tl.load(X_ptr + bx + (32 + offs_8) * s_xk).to(tl.float32)
    x5 = tl.load(X_ptr + bx + (40 + offs_8) * s_xk).to(tl.float32)
    x6 = tl.load(X_ptr + bx + (48 + offs_8) * s_xk).to(tl.float32)
    x7 = tl.load(X_ptr + bx + (56 + offs_8) * s_xk).to(tl.float32)

    dot = (
        tl.sum(((v0[:, None] >> sh[None, :]) & 7).to(tl.float32) * x0[None, :], axis=1)
        + tl.sum(((v1[:, None] >> sh[None, :]) & 7).to(tl.float32) * x1[None, :], axis=1)
        + tl.sum(((v2[:, None] >> sh[None, :]) & 7).to(tl.float32) * x2[None, :], axis=1)
        + tl.sum(((v3[:, None] >> sh[None, :]) & 7).to(tl.float32) * x3[None, :], axis=1)
        + tl.sum(((v4[:, None] >> sh[None, :]) & 7).to(tl.float32) * x4[None, :], axis=1)
        + tl.sum(((v5[:, None] >> sh[None, :]) & 7).to(tl.float32) * x5[None, :], axis=1)
        + tl.sum(((v6[:, None] >> sh[None, :]) & 7).to(tl.float32) * x6[None, :], axis=1)
        + tl.sum(((v7[:, None] >> sh[None, :]) & 7).to(tl.float32) * x7[None, :], axis=1)
    )
    sx = tl.sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, axis=0)
    return dot, sx


@triton.jit
def _dot_group_byte_single(
    W_u8_ptr, e_id, offs_n, mask_n, g, s_we, s_wn, s_wk,
    X_ptr, x_row, s_xm, s_xk, EVICT: tl.constexpr
):
    v24 = _decode_group_byte(W_u8_ptr, e_id, offs_n, mask_n, g, s_we, s_wn, s_wk, EVICT)
    offs_c = tl.arange(0, 8)
    bx = x_row * s_xm + g * 64
    x0 = tl.load(X_ptr + bx + (offs_c * 8 + 0) * s_xk).to(tl.float32)
    x1 = tl.load(X_ptr + bx + (offs_c * 8 + 1) * s_xk).to(tl.float32)
    x2 = tl.load(X_ptr + bx + (offs_c * 8 + 2) * s_xk).to(tl.float32)
    x3 = tl.load(X_ptr + bx + (offs_c * 8 + 3) * s_xk).to(tl.float32)
    x4 = tl.load(X_ptr + bx + (offs_c * 8 + 4) * s_xk).to(tl.float32)
    x5 = tl.load(X_ptr + bx + (offs_c * 8 + 5) * s_xk).to(tl.float32)
    x6 = tl.load(X_ptr + bx + (offs_c * 8 + 6) * s_xk).to(tl.float32)
    x7 = tl.load(X_ptr + bx + (offs_c * 8 + 7) * s_xk).to(tl.float32)
    dot = tl.sum(
        ((v24 >> 0) & 7).to(tl.float32) * x0[None, :]
        + ((v24 >> 3) & 7).to(tl.float32) * x1[None, :]
        + ((v24 >> 6) & 7).to(tl.float32) * x2[None, :]
        + ((v24 >> 9) & 7).to(tl.float32) * x3[None, :]
        + ((v24 >> 12) & 7).to(tl.float32) * x4[None, :]
        + ((v24 >> 15) & 7).to(tl.float32) * x5[None, :]
        + ((v24 >> 18) & 7).to(tl.float32) * x6[None, :]
        + ((v24 >> 21) & 7).to(tl.float32) * x7[None, :],
        axis=1,
    )
    sx = tl.sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, axis=0)
    return dot, sx


@triton.jit
def _dsl_direct_kernel(
    W_u8_ptr, W_u32_ptr, S_ptr, B_ptr, X_ptr, E_ptr, Order_ptr, Y_ptr,
    M, N, K,
    s_we, s_wn, s_wk, s_we4, s_wn4,
    s_se, s_sn, s_sk,
    s_xm, s_xk,
    s_ym, s_yn,
    BLOCK_N: tl.constexpr,
    USE_U32: tl.constexpr,
    SPLIT_K: tl.constexpr,
    UNROLL: tl.constexpr,
    EVICT: tl.constexpr,
    SCHED: tl.constexpr,      # 0=2d_nm, 1=2d_mn, 2=flat_1d, 3=swizzle_4
    USE_ORDER: tl.constexpr,
):
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if SCHED == 0:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_k = tl.program_id(2)
    elif SCHED == 1:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
    elif SCHED == 2:
        pid = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    else:
        # swizzle_4 across M
        pid = tl.program_id(0)
        pid_k = tl.program_id(1)
        GROUP_M: tl.constexpr = 4
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_m = group_id * GROUP_M
        group_size_m = tl.minimum(M - first_m, GROUP_M)
        rem = pid % num_pid_in_group
        pid_m = first_m + (rem % group_size_m)
        pid_n = rem // group_size_m

    slot = tl.load(Order_ptr + pid_m).to(tl.int64) if USE_ORDER else pid_m.to(tl.int64)
    e_id = tl.load(E_ptr + slot).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    n_groups = K // 64
    kps = (n_groups + SPLIT_K - 1) // SPLIT_K
    g_start = pid_k * kps
    g_end = tl.minimum(g_start + kps, n_groups)

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    if UNROLL == 2:
        g = g_start
        while g + 1 < g_end:
            sb0 = e_id * s_se + offs_n * s_sn + g * s_sk
            s0 = tl.load(S_ptr + sb0, mask=mask_n, other=0.0).to(tl.float32)
            b0 = tl.load(B_ptr + sb0, mask=mask_n, other=0.0).to(tl.float32)
            if USE_U32:
                d0, sx0 = _dot_group_u32_single(W_u32_ptr, e_id, offs_n, mask_n, g, s_we4, s_wn4, X_ptr, slot, s_xm, s_xk, EVICT)
            else:
                d0, sx0 = _dot_group_byte_single(W_u8_ptr, e_id, offs_n, mask_n, g, s_we, s_wn, s_wk, X_ptr, slot, s_xm, s_xk, EVICT)
            acc += s0 * d0 + b0 * sx0

            g1 = g + 1
            sb1 = e_id * s_se + offs_n * s_sn + g1 * s_sk
            s1 = tl.load(S_ptr + sb1, mask=mask_n, other=0.0).to(tl.float32)
            b1 = tl.load(B_ptr + sb1, mask=mask_n, other=0.0).to(tl.float32)
            if USE_U32:
                d1, sx1 = _dot_group_u32_single(W_u32_ptr, e_id, offs_n, mask_n, g1, s_we4, s_wn4, X_ptr, slot, s_xm, s_xk, EVICT)
            else:
                d1, sx1 = _dot_group_byte_single(W_u8_ptr, e_id, offs_n, mask_n, g1, s_we, s_wn, s_wk, X_ptr, slot, s_xm, s_xk, EVICT)
            acc += s1 * d1 + b1 * sx1
            g += 2
        if g < g_end:
            sb = e_id * s_se + offs_n * s_sn + g * s_sk
            s = tl.load(S_ptr + sb, mask=mask_n, other=0.0).to(tl.float32)
            b = tl.load(B_ptr + sb, mask=mask_n, other=0.0).to(tl.float32)
            if USE_U32:
                d, sx = _dot_group_u32_single(W_u32_ptr, e_id, offs_n, mask_n, g, s_we4, s_wn4, X_ptr, slot, s_xm, s_xk, EVICT)
            else:
                d, sx = _dot_group_byte_single(W_u8_ptr, e_id, offs_n, mask_n, g, s_we, s_wn, s_wk, X_ptr, slot, s_xm, s_xk, EVICT)
            acc += s * d + b * sx
    else:
        for g in range(g_start, g_end):
            sb = e_id * s_se + offs_n * s_sn + g * s_sk
            s = tl.load(S_ptr + sb, mask=mask_n, other=0.0).to(tl.float32)
            b = tl.load(B_ptr + sb, mask=mask_n, other=0.0).to(tl.float32)
            if USE_U32:
                d, sx = _dot_group_u32_single(W_u32_ptr, e_id, offs_n, mask_n, g, s_we4, s_wn4, X_ptr, slot, s_xm, s_xk, EVICT)
            else:
                d, sx = _dot_group_byte_single(W_u8_ptr, e_id, offs_n, mask_n, g, s_we, s_wn, s_wk, X_ptr, slot, s_xm, s_xk, EVICT)
            acc += s * d + b * sx

    y_off = slot * s_ym + offs_n * s_yn
    if SPLIT_K == 1:
        tl.store(Y_ptr + y_off, acc, mask=mask_n)
    else:
        tl.atomic_add(Y_ptr + y_off, acc, mask=mask_n)


@triton.jit
def _dsl_grouped_kernel(
    W_u8_ptr, W_u32_ptr, S_ptr, B_ptr, X_ptr,
    Tile_E_ptr, Tile_Slots_ptr, Tile_Mask_ptr, Y_ptr,
    N_TILES, N, K,
    s_we, s_wn, s_wk, s_we4, s_wn4,
    s_se, s_sn, s_sk,
    s_xm, s_xk,
    s_ym, s_yn,
    BLOCK_N: tl.constexpr,
    TILE_M: tl.constexpr,
    USE_U32: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVICT: tl.constexpr,
    SCHED: tl.constexpr,
):
    """True expert-grouped multi-token kernel: loads each expert's 3-bit weights ONCE for up to TILE_M tokens!"""
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if SCHED == 0:
        pid_n = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_k = tl.program_id(2)
    elif SCHED == 1:
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
    else:
        pid = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_t = pid // num_pid_n
        pid_n = pid % num_pid_n

    e_id = tl.load(Tile_E_ptr + pid_t).to(tl.int64)
    offs_m = tl.arange(0, TILE_M)
    slots = tl.load(Tile_Slots_ptr + pid_t * TILE_M + offs_m).to(tl.int64)   # [TILE_M]
    m_valid = tl.load(Tile_Mask_ptr + pid_t * TILE_M + offs_m) > 0          # [TILE_M]

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    n_groups = K // 64
    kps = (n_groups + SPLIT_K - 1) // SPLIT_K
    g_start = pid_k * kps
    g_end = tl.minimum(g_start + kps, n_groups)

    acc = tl.zeros((TILE_M, BLOCK_N), dtype=tl.float32)
    offs_c = tl.arange(0, 8)
    offs_8 = tl.arange(0, 8)
    sh = (offs_8 * 3).to(tl.uint32)

    for g in range(g_start, g_end):
        sb = e_id * s_se + offs_n * s_sn + g * s_sk
        s = tl.load(S_ptr + sb, mask=mask_n, other=0.0).to(tl.float32)  # [BLOCK_N]
        b = tl.load(B_ptr + sb, mask=mask_n, other=0.0).to(tl.float32)  # [BLOCK_N]

        if USE_U32:
            base_u = e_id * s_we4 + offs_n * s_wn4 + g * 6
            u0 = tl.load(W_u32_ptr + base_u + 0, mask=mask_n, other=0).to(tl.uint32)
            u1 = tl.load(W_u32_ptr + base_u + 1, mask=mask_n, other=0).to(tl.uint32)
            u2 = tl.load(W_u32_ptr + base_u + 2, mask=mask_n, other=0).to(tl.uint32)
            u3 = tl.load(W_u32_ptr + base_u + 3, mask=mask_n, other=0).to(tl.uint32)
            u4 = tl.load(W_u32_ptr + base_u + 4, mask=mask_n, other=0).to(tl.uint32)
            u5 = tl.load(W_u32_ptr + base_u + 5, mask=mask_n, other=0).to(tl.uint32)
            v0 = u0 & 0xFFFFFF
            v1 = ((u0 >> 24) & 0xFF) | ((u1 & 0xFFFF) << 8)
            v2 = ((u1 >> 16) & 0xFFFF) | ((u2 & 0xFF) << 16)
            v3 = (u2 >> 8) & 0xFFFFFF
            v4 = u3 & 0xFFFFFF
            v5 = ((u3 >> 24) & 0xFF) | ((u4 & 0xFFFF) << 8)
            v6 = ((u4 >> 16) & 0xFFFF) | ((u5 & 0xFF) << 16)
            v7 = (u5 >> 8) & 0xFFFFFF

            # Load X for all TILE_M tokens: [TILE_M, 8] per chunk -> compute dot [TILE_M, BLOCK_N]
            bx = slots[:, None] * s_xm + g * 64
            x0 = tl.load(X_ptr + bx + (0 + offs_8[None, :]) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x1 = tl.load(X_ptr + bx + (8 + offs_8[None, :]) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x2 = tl.load(X_ptr + bx + (16 + offs_8[None, :]) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x3 = tl.load(X_ptr + bx + (24 + offs_8[None, :]) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x4 = tl.load(X_ptr + bx + (32 + offs_8[None, :]) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x5 = tl.load(X_ptr + bx + (40 + offs_8[None, :]) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x6 = tl.load(X_ptr + bx + (48 + offs_8[None, :]) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x7 = tl.load(X_ptr + bx + (56 + offs_8[None, :]) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)

            c0 = ((v0[:, None] >> sh[None, :]) & 7).to(tl.float32)  # [BN, 8]
            c1 = ((v1[:, None] >> sh[None, :]) & 7).to(tl.float32)
            c2 = ((v2[:, None] >> sh[None, :]) & 7).to(tl.float32)
            c3 = ((v3[:, None] >> sh[None, :]) & 7).to(tl.float32)
            c4 = ((v4[:, None] >> sh[None, :]) & 7).to(tl.float32)
            c5 = ((v5[:, None] >> sh[None, :]) & 7).to(tl.float32)
            c6 = ((v6[:, None] >> sh[None, :]) & 7).to(tl.float32)
            c7 = ((v7[:, None] >> sh[None, :]) & 7).to(tl.float32)

            dot = (
                tl.sum(x0[:, None, :] * c0[None, :, :], axis=2)
                + tl.sum(x1[:, None, :] * c1[None, :, :], axis=2)
                + tl.sum(x2[:, None, :] * c2[None, :, :], axis=2)
                + tl.sum(x3[:, None, :] * c3[None, :, :], axis=2)
                + tl.sum(x4[:, None, :] * c4[None, :, :], axis=2)
                + tl.sum(x5[:, None, :] * c5[None, :, :], axis=2)
                + tl.sum(x6[:, None, :] * c6[None, :, :], axis=2)
                + tl.sum(x7[:, None, :] * c7[None, :, :], axis=2)
            )
            sx = tl.sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, axis=1)  # [TILE_M]
        else:
            v24 = _decode_group_byte(W_u8_ptr, e_id, offs_n, mask_n, g, s_we, s_wn, s_wk, EVICT)  # [BN, 8]
            bx = slots[:, None] * s_xm + g * 64
            x0 = tl.load(X_ptr + bx + (offs_c[None, :] * 8 + 0) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x1 = tl.load(X_ptr + bx + (offs_c[None, :] * 8 + 1) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x2 = tl.load(X_ptr + bx + (offs_c[None, :] * 8 + 2) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x3 = tl.load(X_ptr + bx + (offs_c[None, :] * 8 + 3) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x4 = tl.load(X_ptr + bx + (offs_c[None, :] * 8 + 4) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x5 = tl.load(X_ptr + bx + (offs_c[None, :] * 8 + 5) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x6 = tl.load(X_ptr + bx + (offs_c[None, :] * 8 + 6) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)
            x7 = tl.load(X_ptr + bx + (offs_c[None, :] * 8 + 7) * s_xk, mask=m_valid[:, None], other=0.0).to(tl.float32)

            dot = tl.sum(
                x0[:, None, :] * (((v24 >> 0) & 7).to(tl.float32))[None, :, :]
                + x1[:, None, :] * (((v24 >> 3) & 7).to(tl.float32))[None, :, :]
                + x2[:, None, :] * (((v24 >> 6) & 7).to(tl.float32))[None, :, :]
                + x3[:, None, :] * (((v24 >> 9) & 7).to(tl.float32))[None, :, :]
                + x4[:, None, :] * (((v24 >> 12) & 7).to(tl.float32))[None, :, :]
                + x5[:, None, :] * (((v24 >> 15) & 7).to(tl.float32))[None, :, :]
                + x6[:, None, :] * (((v24 >> 18) & 7).to(tl.float32))[None, :, :]
                + x7[:, None, :] * (((v24 >> 21) & 7).to(tl.float32))[None, :, :],
                axis=2,
            )
            sx = tl.sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7, axis=1)

        acc += dot * s[None, :] + sx[:, None] * b[None, :]

    y_off = slots[:, None] * s_ym + offs_n[None, :] * s_yn
    out_mask = m_valid[:, None] & mask_n[None, :]
    if SPLIT_K == 1:
        tl.store(Y_ptr + y_off, acc, mask=out_mask)
    else:
        tl.atomic_add(Y_ptr + y_off, acc, mask=out_mask)


def _pack_expert_tiles(e_i32: torch.Tensor, tile_m: int):
    """Fast GPU-assisted expert grouping into fixed TILE_M micro-tiles (measured end-to-end!)."""
    order = torch.argsort(e_i32)
    e_sorted = e_i32[order]
    # Small M (<=64): fast vectorized boundary detection
    dev = e_i32.device
    e_list = e_sorted.tolist()
    o_list = order.tolist()
    tile_e = []
    tile_slots = []
    tile_mask = []
    i = 0
    n = len(e_list)
    while i < n:
        cur_e = e_list[i]
        j = i + 1
        while j < n and e_list[j] == cur_e and (j - i) < tile_m:
            j += 1
        tile_e.append(cur_e)
        row_s = o_list[i:j] + [0] * (tile_m - (j - i))
        row_m = [1] * (j - i) + [0] * (tile_m - (j - i))
        tile_slots.extend(row_s)
        tile_mask.extend(row_m)
        i = j
    return (
        torch.tensor(tile_e, dtype=torch.int32, device=dev),
        torch.tensor(tile_slots, dtype=torch.int32, device=dev),
        torch.tensor(tile_mask, dtype=torch.int8, device=dev),
    )


def _eval_dispatch_tree(node, M, N, K):
    while node["type"] == "branch":
        feat = node["feature"]
        val = M if feat == "M" else (N if feat == "N" else (K if feat == "K" else M * N))
        node = node["low"] if val < node["threshold"] else node["high"]
    return node["cfg"]


def _run_compiled_program(prog, w_u8, scales, biases, x, expert_ids, block_n, num_warps):
    M, K = x.shape
    N = scales.shape[1]
    cfg = _eval_dispatch_tree(prog, M, N, K)

    x_act = x.to(scales.dtype).contiguous()
    e_i32 = expert_ids.to(torch.int32).contiguous()
    w_u32 = w_u8.view(torch.int32)

    use_u32 = 1 if cfg["packed_decode"] == "uint32_aligned" else 0
    split_k = 1 if cfg["reduction"] == "serial" else (2 if cfg["reduction"] == "split_k_2" else 4)
    if (K // 64) < split_k:
        split_k = 1
    unroll = int(cfg["unroll_groups"])
    num_stages = int(cfg["num_stages"])
    evict = 0 if cfg["evict_w"] == "none" else (1 if cfg["evict_w"] == "evict_first" else 2)
    sched_map = {"grid_2d_nm": 0, "grid_2d_mn": 1, "flat_1d": 2, "swizzle_4": 3}
    sched = sched_map[cfg["schedule"]]

    if split_k > 1:
        y = torch.zeros((M, N), dtype=torch.float32, device=x.device)
    else:
        y = torch.empty((M, N), dtype=torch.float32, device=x.device)

    wd = cfg["work_decomp"]
    num_pid_n = triton.cdiv(N, block_n)

    if wd == "expert_grouped":
        tile_m = int(cfg.get("tile_m", 2))
        tile_e, tile_slots, tile_mask = _pack_expert_tiles(e_i32, tile_m)
        n_tiles = tile_e.shape[0]
        g_sched = sched if sched <= 2 else 2
        if g_sched == 0:
            grid = (num_pid_n, n_tiles, split_k)
        elif g_sched == 1:
            grid = (n_tiles, num_pid_n, split_k)
        else:
            grid = (n_tiles * num_pid_n, split_k)
        _dsl_grouped_kernel[grid](
            w_u8, w_u32, scales, biases, x_act,
            tile_e, tile_slots, tile_mask, y,
            n_tiles, N, K,
            w_u8.stride(0), w_u8.stride(1), w_u8.stride(2),
            w_u32.stride(0), w_u32.stride(1),
            scales.stride(0), scales.stride(1), scales.stride(2),
            x_act.stride(0), x_act.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_N=block_n,
            TILE_M=tile_m,
            USE_U32=use_u32,
            SPLIT_K=split_k,
            EVICT=evict,
            SCHED=g_sched,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return y

    use_order = 1 if wd == "expert_sorted" else 0
    order = torch.argsort(e_i32).to(torch.int32) if use_order else e_i32
    if sched == 0:
        grid = (num_pid_n, M, split_k)
    elif sched == 1:
        grid = (M, num_pid_n, split_k)
    else:
        grid = (M * num_pid_n, split_k)
    _dsl_direct_kernel[grid](
        w_u8, w_u32, scales, biases, x_act, e_i32, order, y,
        M, N, K,
        w_u8.stride(0), w_u8.stride(1), w_u8.stride(2),
        w_u32.stride(0), w_u32.stride(1),
        scales.stride(0), scales.stride(1), scales.stride(2),
        x_act.stride(0), x_act.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_N=block_n,
        USE_U32=use_u32,
        SPLIT_K=split_k,
        UNROLL=unroll,
        EVICT=evict,
        SCHED=sched,
        USE_ORDER=use_order,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return y
'''


def compile_program_to_python(prog: Dict[str, Any], block_n: int, num_warps: int) -> str:
    """Compile a validated JSON structural program + launch config into a standalone Python module."""
    ok, err = validate_program(prog)
    if not ok:
        raise ValueError(f"Invalid program: {err}")
    prog_json = json.dumps(prog, sort_keys=True)
    return (
        _TRITON_KERNEL_LIBRARY.lstrip()
        + f"\n\n_COMPILED_PROGRAM = {prog_json!r}\n"
        + "import json as _json\n"
        + "_PROG_OBJ = _json.loads(_COMPILED_PROGRAM)\n\n"
        + f"def triton_packed_moe_3bit(w_u8, scales, biases, x, expert_ids):\n"
        + f"    return _run_compiled_program(_PROG_OBJ, w_u8, scales, biases, x, expert_ids, {int(block_n)}, {int(num_warps)})\n"
    )
