#!/usr/bin/env python3
"""Experiment 1 core: Exact FrontierReplay vs Suffix/Tail-Replay vs Early-Anchor GDN state reconstruction.

Pure PyTorch clean-room primitives matching `tools/pareto_2bit_mech/cached_decoder.py`
(`_gdn_prefill` / `_gdn_step`) to machine precision.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class GdnReplayTrace:
    """Logged per-layer GDN recurrent inputs from a reference prefill pass.

    Shapes:
      k: [B, H_v, T, d_k] fp32 (post-conv, L2-normalized, repeat-interleaved)
      v: [B, H_v, T, d_v] fp32 (post-conv)
      beta: [B, H_v, T] fp32 (sigmoid(b))
      glog: [B, H_v, T] fp32 (-exp(a_log) * softplus(a + dt_bias), <= 0)
      conv_qkv: [B, conv_dim, T] fp32 (raw pre-conv qkv for exact conv_buf slicing)
    """
    k: torch.Tensor
    v: torch.Tensor
    beta: torch.Tensor
    glog: torch.Tensor
    conv_qkv: torch.Tensor

    def to(self, device) -> "GdnReplayTrace":
        return GdnReplayTrace(
            k=self.k.to(device),
            v=self.v.to(device),
            beta=self.beta.to(device),
            glog=self.glog.to(device),
            conv_qkv=self.conv_qkv.to(device),
        )


@torch.no_grad()
def extract_gdn_trace(attn, x: torch.Tensor, cd: torch.dtype, cfg, eps: float = 1e-6) -> GdnReplayTrace:
    """Extract exact GDN recurrent inputs for all T tokens from prefill input x [B, T, H]."""
    B, T_len, _ = x.shape
    qkv = attn.in_proj_qkv(x, cd)
    a = attn.in_proj_a(x, torch.float32)
    b = attn.in_proj_b(x, torch.float32)
    qkv_t = qkv.transpose(1, 2).to(torch.float32)
    xc = F.pad(qkv_t, (cfg.conv_k - 1, 0))
    conv = F.silu(F.conv1d(xc, attn.conv_w[:, None, :].to(torch.float32), groups=cfg.conv_dim)).transpose(1, 2)

    nq = cfg.gdn_hk * cfg.gdn_dk
    k = conv[..., nq : 2 * nq].reshape(B, T_len, cfg.gdn_hk, cfg.gdn_dk)
    v = conv[..., 2 * nq :].reshape(B, T_len, cfg.gdn_hv, cfg.gdn_dv)
    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + eps)
    rep = cfg.gdn_hv // cfg.gdn_hk
    k = k.repeat_interleave(rep, dim=2)
    glog = -torch.exp(attn.a_log.to(torch.float32)) * F.softplus(a + attn.dt_bias.to(torch.float32))
    beta = torch.sigmoid(b)
    return GdnReplayTrace(
        k=k.transpose(1, 2).contiguous(),
        v=v.transpose(1, 2).contiguous(),
        beta=beta.transpose(1, 2).contiguous(),
        glog=glog.transpose(1, 2).contiguous(),
        conv_qkv=qkv_t.contiguous(),
    )


def slice_conv_buf(conv_qkv: torch.Tensor, end_pos: int, conv_k: int) -> torch.Tensor:
    """Exact pre-conv buffer [B, conv_dim, conv_k - 1] immediately after token `end_pos - 1`."""
    need = conv_k - 1
    if end_pos <= 0:
        return conv_qkv.new_zeros(conv_qkv.shape[0], conv_qkv.shape[1], need)
    start = max(0, end_pos - need)
    sl = conv_qkv[:, :, start:end_pos]
    if sl.shape[-1] < need:
        sl = F.pad(sl, (need - sl.shape[-1], 0))
    return sl.contiguous()


@torch.no_grad()
def replay_gdn_state_chunked(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    glog: torch.Tensor,
    *,
    start_pos: int = 0,
    end_pos: Optional[int] = None,
    S_init: Optional[torch.Tensor] = None,
    chunk: int = 64,
) -> torch.Tensor:
    """Exact chunked state-only GDN recurrence from `start_pos` to `end_pos` (FrontierReplay core).

    Computes S(end_pos) from S(start_pos) using ONLY recurrent state ops (zero QSA,
    zero MoE, zero linear projections). Bit-consistent with `_gdn_prefill` in `cached_decoder.py`.
    """
    B, H_v, T_all, d_k = k.shape
    d_v = v.shape[-1]
    end = T_all if end_pos is None else min(T_all, int(end_pos))
    start = max(0, int(start_pos))
    S = k.new_zeros(B, H_v, d_k, d_v, dtype=torch.float32) if S_init is None else S_init.to(torch.float32).clone()
    T_len = end - start
    if T_len <= 0:
        return S

    k_sl = k[:, :, start:end].to(torch.float32)
    v_sl = v[:, :, start:end].to(torch.float32)
    b_sl = beta[:, :, start:end].to(torch.float32)
    g_sl = glog[:, :, start:end].to(torch.float32)

    dev = k_sl.device
    pad = (-T_len) % chunk
    if pad:
        k_sl = F.pad(k_sl, (0, 0, 0, pad))
        v_sl = F.pad(v_sl, (0, 0, 0, pad))
        b_sl = F.pad(b_sl, (0, pad))
        g_sl = F.pad(g_sl, (0, pad))

    N = (T_len + pad) // chunk
    k_c = k_sl.reshape(B, H_v, N, chunk, d_k)
    v_c = v_sl.reshape(B, H_v, N, chunk, d_v)
    b_c = b_sl.reshape(B, H_v, N, chunk)
    gc = g_sl.reshape(B, H_v, N, chunk).cumsum(-1)

    tril = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=dev))
    strict = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=dev), diagonal=-1)
    decay = (gc[..., :, None] - gc[..., None, :]).masked_fill(~tril, float("-inf")).exp()
    kb = k_c * b_c[..., None]
    vb = v_c * b_c[..., None]
    L = ((kb @ k_c.transpose(-1, -2)) * decay).masked_fill(~strict, 0.0)
    eye = torch.eye(chunk, dtype=torch.float32, device=dev)
    Tm = torch.linalg.solve_triangular(eye + L, eye.expand_as(L), upper=False)
    value = Tm @ vb
    kcd = Tm @ (kb * gc.exp()[..., None])

    for i in range(N):
        v_new = value[:, :, i] - kcd[:, :, i] @ S
        gl = gc[:, :, i, -1]
        S = S * gl.exp()[..., None, None] + (
            k_c[:, :, i] * (gl[..., None] - gc[:, :, i]).exp()[..., None]
        ).transpose(-1, -2) @ v_new
    return S


@torch.no_grad()
def replay_gdn_suffix(
    trace: GdnReplayTrace,
    *,
    end_pos: int,
    window_w: int,
    chunk: int = 64,
) -> torch.Tensor:
    """Tail-Replay / SuffixReplay: rebuild S(end_pos) from S=0 over last `window_w` tokens."""
    start = max(0, end_pos - int(window_w))
    return replay_gdn_state_chunked(
        trace.k, trace.v, trace.beta, trace.glog,
        start_pos=start, end_pos=end_pos, S_init=None, chunk=chunk,
    )


@torch.no_grad()
def replay_gdn_early_anchor_plus_suffix(
    trace: GdnReplayTrace,
    *,
    end_pos: int,
    early_len: int = 64,
    window_w: int = 512,
    chunk: int = 64,
) -> torch.Tensor:
    """Dec-22 synthesis arm: preserve early anchor S(0..early_len), decay across skipped gap, then replay suffix."""
    suffix_start = max(0, end_pos - int(window_w))
    if suffix_start <= early_len:
        return replay_gdn_state_chunked(
            trace.k, trace.v, trace.beta, trace.glog,
            start_pos=0, end_pos=end_pos, S_init=None, chunk=chunk,
        )
    S_early = replay_gdn_state_chunked(
        trace.k, trace.v, trace.beta, trace.glog,
        start_pos=0, end_pos=early_len, S_init=None, chunk=chunk,
    )
    # Apply exact cumulative exponential decay across the skipped gap [early_len : suffix_start].
    gap_glog = trace.glog[:, :, early_len:suffix_start].to(torch.float32).sum(dim=-1)
    S_decayed = S_early * torch.exp(gap_glog)[..., None, None]
    return replay_gdn_state_chunked(
        trace.k, trace.v, trace.beta, trace.glog,
        start_pos=suffix_start, end_pos=end_pos, S_init=S_decayed, chunk=chunk,
    )


def compare_gdn_states(S_ref: torch.Tensor, S_cand: torch.Tensor) -> Dict[str, float]:
    """Return relative Frobenius error, cosine similarity, and max abs diff."""
    a = S_ref.to(torch.float32).reshape(-1)
    b = S_cand.to(torch.float32).reshape(-1)
    diff = a - b
    ref_norm = float(a.norm().item())
    cand_norm = float(b.norm().item())
    rel_err = float(diff.norm().item() / max(ref_norm, 1e-12))
    cos = float(torch.dot(a, b).item() / max(ref_norm * cand_norm, 1e-12))
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    return {"rel_frob_err": rel_err, "cosine": cos, "max_abs": max_abs}


def simulate_session_prefill_savings(
    turn_prefix_lens: Sequence[Tuple[int, int, bool]],
    *,
    checkpoint_stride: int = 1024,
    full_prefill_tok_per_s: float = 540.0,
    state_replay_speedup: float = 6.0,
) -> Dict[str, float]:
    """Simulate aggregate prefill wall-time for multi-turn coding sessions.

    Each item in `turn_prefix_lens` is `(total_prompt_len, shared_prefix_len, is_exact_saved_endpoint)`.
    Compares:
      - `endpoint_only`: v4.1.0 RadixPrefixCache (hits only when `is_exact_saved_endpoint=True`)
      - `frontier_exact`: coarse checkpoints every `checkpoint_stride` + exact state-only replay
    """
    t_no_cache = 0.0
    t_endpoint_only = 0.0
    t_frontier_exact = 0.0
    for total_len, shared_len, is_endpoint in turn_prefix_lens:
        t_no_cache += total_len / full_prefill_tok_per_s
        if is_endpoint and shared_len > 0:
            t_endpoint_only += max(0, total_len - shared_len) / full_prefill_tok_per_s
        else:
            t_endpoint_only += total_len / full_prefill_tok_per_s

        if shared_len > 0:
            ckpt = (shared_len // checkpoint_stride) * checkpoint_stride
            replay_toks = shared_len - ckpt
            new_toks = max(0, total_len - shared_len)
            t_frontier_exact += (replay_toks / (full_prefill_tok_per_s * state_replay_speedup)) + (
                new_toks / full_prefill_tok_per_s
            )
        else:
            t_frontier_exact += total_len / full_prefill_tok_per_s

    return {
        "no_cache_s": round(t_no_cache, 3),
        "endpoint_only_s": round(t_endpoint_only, 3),
        "frontier_exact_s": round(t_frontier_exact, 3),
        "savings_vs_endpoint_pct": round(100.0 * (1.0 - t_frontier_exact / max(t_endpoint_only, 1e-9)), 2),
        "speedup_vs_endpoint": round(t_endpoint_only / max(t_frontier_exact, 1e-9), 3),
    }
