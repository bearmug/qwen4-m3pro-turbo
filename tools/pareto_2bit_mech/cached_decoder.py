#!/usr/bin/env python3
"""Exact incremental KV+GDN+PLE cached decoder and dual-precision (oQ3e / q2_g64) diagnostic harness
built directly on tools/counterfactual_lora/qwen4_cuda_trunk.py.

Design goals:
  * Zero representation drift vs. qwen4_engine Metal shaders (reuses Qwen4CudaTrunk's PackedWeight,
    HyperConn, PleBlock, QsaAttn, GdnAttn, MoeBlock).
  * Simultaneous residency of oQ3e (~15 GiB) + q2_g64 routed experts (~9 GiB) on one A100-40GB/80GB,
    enabling 0 ms per-layer static precision restoration and per-token precision pulses (hot-switch
    and clean-replay).
  * Exact teacher-forced matched-prefix diagnostics: forward KL, </think> and EOS log-odds delta,
    per-layer MoE router top-8 overlap, and per-layer GDN recurrent-state relative L2 drift.
  * Exact Python port of tools/dump_moe_calib.mm (Q4MC v1) and src/think_guard.h.
"""
from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _p in (REPO_ROOT / "tools" / "counterfactual_lora", REPO_ROOT / "tools" / "pareto_2bit"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import qwen4_cuda_trunk as T  # noqa: E402
import quant_2bit_core as qc  # noqa: E402

EOS_ENDOFTEXT = 248044
IM_START = 248045
EOS_IM_END = 248046
THINK_OPEN = 248068
THINK_CLOSE = 248069
EOS_TOKENS = (EOS_ENDOFTEXT, EOS_IM_END)


# ==================================================================================================
# Exact port of src/think_guard.h
# ==================================================================================================
class ThinkGuard:
    """Bit-exact Python port of qwen4::ThinkBudget (src/think_guard.h)."""

    LOOP_N = 12
    DEFAULT_WINDOW = 512
    MAX_WINDOW = 65536

    @staticmethod
    def effective_reserve(max_new_tokens: int, raw_reserve: int) -> int:
        if raw_reserve <= 0 or max_new_tokens <= 1:
            return 0
        return min(raw_reserve, max(1, max_new_tokens // 4))

    def __init__(
        self,
        in_think: bool,
        cap: int = 0,
        reserve: int = 0,
        loop_min_tokens: int = 0,
        loop_repeat_12: int = 0,
        loop_window: int = DEFAULT_WINDOW,
        loop_min_span: int = 1,
        open_id: int = THINK_OPEN,
        close_id: int = THINK_CLOSE,
    ):
        self.open_id = open_id
        self.close_id = close_id
        self.in_think = in_think
        self.cap = cap
        self.reserve = reserve
        self.loop_min_tokens = loop_min_tokens
        self.loop_repeat_12 = loop_repeat_12
        self.loop_window = min(max(0, loop_window), self.MAX_WINDOW)
        self.loop_min_span = max(1, loop_min_span)
        self.think_tokens_emitted = 0
        self.consec_repeat_hits = 0
        self.legacy_loop_triggered = False
        self.tail: List[int] = []
        self.ring: List[int] = []
        self.g12_counts: Dict[int, int] = {}

    def loop_enabled(self) -> bool:
        return self.loop_min_tokens > 0 and self.loop_repeat_12 > 1

    @staticmethod
    def _hash_12gram(toks: Sequence[int]) -> int:
        h = 14695981039346656037
        for tok in toks:
            h ^= (tok & 0xFFFFFFFF)
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        return h

    def _reset_loop(self) -> None:
        self.consec_repeat_hits = 0
        self.legacy_loop_triggered = False
        self.tail.clear()
        self.ring.clear()
        self.g12_counts.clear()

    def observe(self, tok: int) -> None:
        if tok == self.open_id:
            self.in_think = True
            self.think_tokens_emitted = 0
            self._reset_loop()
        elif tok == self.close_id:
            self.in_think = False
            self.consec_repeat_hits = 0
            self.legacy_loop_triggered = False
        elif self.in_think:
            self.think_tokens_emitted += 1
            if self.loop_enabled():
                self.tail.append(tok)
                if len(self.tail) > self.LOOP_N:
                    self.tail.pop(0)
                if len(self.tail) == self.LOOP_N:
                    h = self._hash_12gram(self.tail)
                    if self.loop_window > 0:
                        if len(self.ring) == self.loop_window:
                            old_h = self.ring.pop(0)
                            cnt = self.g12_counts.get(old_h, 0)
                            if cnt <= 1:
                                self.g12_counts.pop(old_h, None)
                            else:
                                self.g12_counts[old_h] = cnt - 1
                        self.ring.append(h)
                    c = self.g12_counts.get(h, 0) + 1
                    self.g12_counts[h] = c
                    if c >= self.loop_repeat_12:
                        self.consec_repeat_hits += 1
                        if self.loop_window == 0 and self.consec_repeat_hits >= self.loop_min_span:
                            self.legacy_loop_triggered = True
                    else:
                        self.consec_repeat_hits = 0

    def due(self, remaining: int) -> bool:
        if not self.in_think:
            return False
        if (self.cap and self.think_tokens_emitted >= self.cap) or (
            self.reserve and remaining <= self.reserve
        ):
            return True
        if self.loop_enabled() and self.think_tokens_emitted >= self.loop_min_tokens:
            if self.loop_window == 0:
                return self.legacy_loop_triggered
            return self.consec_repeat_hits >= self.loop_min_span
        return False


# ==================================================================================================
# Dynamic PLE n-gram lookup for autoregressive decoding
# ==================================================================================================
class DynamicPleTable:
    """On-demand PLE row gatherer compatible with both prefill and 1-token incremental decode."""

    def __init__(self, ple_table: T.PleTable):
        self.ple = ple_table
        self.cfg = ple_table.cfg
        self._cache_w: Dict[int, np.ndarray] = {}
        self._cache_s: Dict[int, np.ndarray] = {}
        self._cache_b: Dict[int, np.ndarray] = {}

    def _fetch_rows(self, gids: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = gids.reshape(-1)
        missing = [int(g) for g in np.unique(flat) if int(g) not in self._cache_w]
        if missing:
            m_arr = np.asarray(missing, dtype=np.int64)
            wd, sd, bd = self.ple.rows_fn(m_arr)
            for i, g in enumerate(missing):
                self._cache_w[g] = wd[i]
                self._cache_s[g] = sd[i]
                self._cache_b[g] = bd[i]
        w = np.stack([self._cache_w[int(g)] for g in flat], axis=0)
        s = np.stack([self._cache_s[int(g)] for g in flat], axis=0)
        b = np.stack([self._cache_b[int(g)] for g in flat], axis=0)
        wt = torch.from_numpy(np.ascontiguousarray(w).view(np.int32).copy())
        st = torch.from_numpy(np.ascontiguousarray(s).view(np.int16).copy()).view(torch.bfloat16)
        bt = torch.from_numpy(np.ascontiguousarray(b).view(np.int16).copy()).view(torch.bfloat16)
        return wt, st, bt

    def embed_sequence(self, seq: Sequence[int], device, hist: Tuple[int, int] = None) -> torch.Tensor:
        """Single sequence [T] -> [1, T, hid] fp32 on device."""
        c = self.cfg
        gid = T.ple_ngram_ids(
            np.asarray(seq, dtype=np.int64),
            self.ple.mult,
            self.ple.offsets,
            self.ple.sizes,
            c.ple_heads_per_ngram,
            c.eos,
            hist=hist,
        )  # [T, heads]
        wt, st, bt = self._fetch_rows(gid)
        wt, st, bt = wt.to(device), st.to(device), bt.to(device)
        vals = (
            T.dequant_packed(wt, st, bt, 4, c.ple_head_dim // st.shape[-1], c.ple_head_dim, torch.float32)
            * self.ple.weight_scale
        )
        return vals.view(1, len(seq), c.ple_heads * c.ple_head_dim)

    def embed_step(self, tok_ids: Sequence[int], hists: Sequence[Tuple[int, int]], device) -> torch.Tensor:
        """Batch of B single tokens with per-lane 2-token EOS-segmented history -> [B, 1, hid] fp32."""
        c = self.cfg
        B = len(tok_ids)
        gids = np.empty((B, c.ple_heads), dtype=np.int64)
        for i in range(B):
            gids[i] = T.ple_ngram_ids(
                np.array([tok_ids[i]], dtype=np.int64),
                self.ple.mult,
                self.ple.offsets,
                self.ple.sizes,
                c.ple_heads_per_ngram,
                c.eos,
                hist=hists[i],
            )[0]
        wt, st, bt = self._fetch_rows(gids)
        wt, st, bt = wt.to(device), st.to(device), bt.to(device)
        vals = (
            T.dequant_packed(wt, st, bt, 4, c.ple_head_dim // st.shape[-1], c.ple_head_dim, torch.float32)
            * self.ple.weight_scale
        )
        return vals.view(B, 1, c.ple_heads * c.ple_head_dim)

    @staticmethod
    def advance_hist(hist: Tuple[int, int], tok: int, eos: int) -> Tuple[int, int]:
        """Advance EOS-segmented 2-token history (h[-2], h[-1]) by one token."""
        if tok == eos:
            return (eos, eos)
        return (hist[1], tok)

    @staticmethod
    def hist_after_sequence(seq: Sequence[int], eos: int) -> Tuple[int, int]:
        h = (eos, eos)
        for tok in seq:
            h = DynamicPleTable.advance_hist(h, int(tok), eos)
        return h


# ==================================================================================================
# Dual-precision MoE routed-expert overlay
# ==================================================================================================
@dataclass
class AltRoutedLayer:
    eg: T.PackedWeight
    eu: T.PackedWeight
    ed: T.PackedWeight


def load_alt_2bit_layer(layer_st_path: Path, cfg: T.TrunkConfig, device) -> AltRoutedLayer:
    """Load one layer_{l:02d}.safetensors written by colab_pareto_2bit_qat.py into PackedWeight."""
    sf = T.StFile(layer_st_path)
    names = set(sf.names())

    def _find_prefix(proj: str) -> str:
        for n in names:
            if n.endswith(f".{proj}_proj.weight") or n == f"{proj}_proj.weight":
                return n[: -len(".weight")]
        raise KeyError(f"missing {proj}_proj.weight in {layer_st_path}; sample={sorted(names)[:6]}")

    def _load_pw(proj: str, K: int) -> T.PackedWeight:
        pre = _find_prefix(proj)
        w = T._to_torch(*sf.np(pre + ".weight")[::2])
        s = T._to_torch(*sf.np(pre + ".scales")[::2])
        b = T._to_torch(*sf.np(pre + ".biases")[::2])
        pw = T.PackedWeight(w, s, b, K).to(device)
        if torch.device(device).type == "cpu" and torch.cuda.is_available():
            pw.w, pw.s, pw.b = pw.w.pin_memory(), pw.s.pin_memory(), pw.b.pin_memory()
        return pw

    return AltRoutedLayer(
        eg=_load_pw("gate", cfg.hid),
        eu=_load_pw("up", cfg.hid),
        ed=_load_pw("down", cfg.moe_inter),
    )


def attach_alt_routed_dir(model: T.Qwen4CudaTrunk, q2_dir: Path, device=None) -> int:
    """Attach all available layer_{l:02d}.safetensors onto model.layers[l].moe.alt_routed."""
    loaded = 0
    for l, blk in enumerate(model.layers):
        p = q2_dir / f"layer_{l:02d}.safetensors"
        if not p.is_file():
            continue
        dev = device if device is not None else blk.moe.eg.w.device
        blk.moe.alt_routed = load_alt_2bit_layer(p, model.cfg, dev)
        loaded += 1
    return loaded


def set_alt_mask(model: T.Qwen4CudaTrunk, mask: Optional[Sequence[bool]]) -> None:
    """Swap active (eg, eu, ed) pointers on each MoeBlock according to mask[l] (True = alt/2-bit)."""
    for l, blk in enumerate(model.layers):
        moe = blk.moe
        if not hasattr(moe, "_base_routed"):
            moe._base_routed = (moe.eg, moe.eu, moe.ed)
        use_alt = bool(mask[l]) if mask is not None else False
        if use_alt:
            alt = getattr(moe, "alt_routed", None)
            if alt is None:
                raise RuntimeError(f"Layer {l} requested alt_routed=True but no alt weights attached")
            moe.eg, moe.eu, moe.ed = alt.eg, alt.eu, alt.ed
        else:
            moe.eg, moe.eu, moe.ed = moe._base_routed


# ==================================================================================================
# Dense PackedLinear BF16/FP32 weight cache (eliminates ~480 repeated bit-unpacks per decode step)
# ==================================================================================================
def _cached_packed_linear_forward(self: T.PackedLinear, x: torch.Tensor, cd: torch.dtype = torch.bfloat16) -> torch.Tensor:
    cache: Optional[Dict[torch.dtype, torch.Tensor]] = getattr(self, "_dense_cache", None)
    if cache is not None and cd in cache:
        W = cache[cd]
    else:
        W = self.pw.dequant(cd)
    y = F.linear(x.to(cd), W).to(torch.float32)
    if self.lora is not None and self.lora_enabled:
        y = y + self.lora(x)
    return y


def enable_dense_weight_cache(model: T.Qwen4CudaTrunk, cd: torch.dtype = torch.bfloat16) -> int:
    """Pre-dequantize all dense PackedLinear projections (excluding lm_head) once into GPU memory."""
    import types

    cached_bytes = 0
    f32_names = (".down", ".up", ".inject", ".a", ".b", ".sgate")
    for mod in model.modules():
        if isinstance(mod, T.PackedLinear) and mod is not model.lm_head:
            dt = torch.float32 if any(mod.name.endswith(s) for s in f32_names) else cd
            W = mod.pw.dequant(dt).contiguous()
            mod._dense_cache = {dt: W}
            mod.forward = types.MethodType(_cached_packed_linear_forward, mod)
            cached_bytes += W.numel() * W.element_size()
    return cached_bytes


def disable_dense_weight_cache(model: T.Qwen4CudaTrunk) -> None:
    """Release cached dense weights (e.g., before offloading trunk to CPU for QAT)."""
    for mod in model.modules():
        if isinstance(mod, T.PackedLinear) and hasattr(mod, "_dense_cache"):
            delattr(mod, "_dense_cache")
            if "forward" in mod.__dict__:
                del mod.__dict__["forward"]


# ==================================================================================================
# Incremental Decode State & Cached Decoder (single-lane + true batched B-lane with lane compaction)
# ==================================================================================================
@dataclass
class GdnLayerState:
    conv_buf: torch.Tensor  # [B, conv_dim, conv_k - 1] fp32 (oldest..newest)
    S: torch.Tensor         # [B, gdn_hv, gdn_dk, gdn_dv] fp32

    def clone(self) -> "GdnLayerState":
        return GdnLayerState(conv_buf=self.conv_buf.clone(), S=self.S.clone())

    def select(self, keep: Sequence[int]) -> "GdnLayerState":
        idx = torch.tensor(list(keep), dtype=torch.long, device=self.S.device)
        return GdnLayerState(
            conv_buf=self.conv_buf.index_select(0, idx).contiguous(),
            S=self.S.index_select(0, idx).contiguous(),
        )


@dataclass
class QsaLayerState:
    k_cache: torch.Tensor                   # [B, T, qsa_hk, qsa_d] compute_dtype
    v_cache: torch.Tensor                   # [B, T, qsa_hk, qsa_d] compute_dtype
    idx_raw_tail: Optional[torch.Tensor]    # [B, rem, QSA_IDX_D] fp32
    idx_bk: Optional[torch.Tensor]          # [B, nb, QSA_IDX_D] fp32

    def clone(self) -> "QsaLayerState":
        return QsaLayerState(
            k_cache=self.k_cache.clone(),
            v_cache=self.v_cache.clone(),
            idx_raw_tail=None if self.idx_raw_tail is None else self.idx_raw_tail.clone(),
            idx_bk=None if self.idx_bk is None else self.idx_bk.clone(),
        )


@dataclass
class BatchedQsaLayerState:
    """Per-lane QSA caches so different-length prompts batch with zero padding overhead."""
    lanes: List[QsaLayerState]

    def select(self, keep: Sequence[int]) -> "BatchedQsaLayerState":
        return BatchedQsaLayerState(lanes=[self.lanes[i] for i in keep])


@dataclass
class DecodeState:
    pos: int
    ple_hist: List[Tuple[int, int]]
    ple_conv_buf: torch.Tensor  # [B, hyper, ple_dilation * (conv_k - 1)] fp32
    layer_states: List[object]  # GdnLayerState or QsaLayerState per layer

    def clone(self) -> "DecodeState":
        return DecodeState(
            pos=self.pos,
            ple_hist=list(self.ple_hist),
            ple_conv_buf=self.ple_conv_buf.clone(),
            layer_states=[s.clone() for s in self.layer_states],
        )


@dataclass
class BatchedDecodeState:
    positions: List[int]
    ple_hist: List[Tuple[int, int]]
    ple_conv_buf: torch.Tensor  # [B, hyper, pad] fp32
    layer_states: List[object]  # GdnLayerState (batched) or BatchedQsaLayerState (per-lane)

    @staticmethod
    def from_single_states(states: Sequence[DecodeState]) -> "BatchedDecodeState":
        n_layers = len(states[0].layer_states)
        merged: List[object] = []
        for l in range(n_layers):
            s0 = states[0].layer_states[l]
            if isinstance(s0, GdnLayerState):
                merged.append(
                    GdnLayerState(
                        conv_buf=torch.cat([s.layer_states[l].conv_buf for s in states], dim=0),
                        S=torch.cat([s.layer_states[l].S for s in states], dim=0),
                    )
                )
            else:
                merged.append(BatchedQsaLayerState(lanes=[s.layer_states[l] for s in states]))
        return BatchedDecodeState(
            positions=[s.pos for s in states],
            ple_hist=[s.ple_hist[0] for s in states],
            ple_conv_buf=torch.cat([s.ple_conv_buf for s in states], dim=0),
            layer_states=merged,
        )

    def select(self, keep: Sequence[int]) -> "BatchedDecodeState":
        idx = torch.tensor(list(keep), dtype=torch.long, device=self.ple_conv_buf.device)
        return BatchedDecodeState(
            positions=[self.positions[i] for i in keep],
            ple_hist=[self.ple_hist[i] for i in keep],
            ple_conv_buf=self.ple_conv_buf.index_select(0, idx).contiguous(),
            layer_states=[ls.select(keep) for ls in self.layer_states],
        )


class CachedQwen4Decoder:
    """Exact incremental prefill + single/batched step decoder wrapping Qwen4CudaTrunk."""

    def __init__(self, model: T.Qwen4CudaTrunk, dyn_ple: DynamicPleTable, device=None):
        self.model = model
        self.cfg = model.cfg
        self.dyn_ple = dyn_ple
        self.device = torch.device(device) if device is not None else model.embed.w.device
        self._head_w: Optional[torch.Tensor] = None

    def head_weight(self) -> torch.Tensor:
        if self._head_w is None:
            self._head_w = self.model.head_weight()
        return self._head_w

    @torch.no_grad()
    def _ple_prefill(self, h4: torch.Tensor, ple_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        ple = self.model.ple
        B, T_len = h4.shape[:2]
        keys = ple.key(ple_emb, ple.cd).view(B, T_len, c.hc, c.hid)
        vals = ple.value(ple_emb, ple.cd)
        kn = T.rms1p(keys, ple.nk)
        qn = T.rms1p(h4, ple.nq)
        g = (kn * qn).sum(-1) / math.sqrt(c.hid)
        g_signed = torch.sign(g) * torch.sqrt(torch.clamp(g.abs(), min=1e-6))
        gv = torch.sigmoid(g_signed)[..., None] * vals[:, :, None, :]
        normed = (gv * torch.rsqrt(gv.pow(2).mean(-1, keepdim=True) + T.EPS) * (1.0 + ple.nc)).reshape(B, T_len, c.hyper)
        d = c.ple_dilation
        pad = d * (c.conv_k - 1)
        xp = F.pad(normed.transpose(1, 2), (pad, 0))
        acc = sum(
            ple.conv_w[:, tap][None, :, None] * xp[:, :, tap * d : tap * d + T_len]
            for tap in range(c.conv_k)
        ).transpose(1, 2)
        po = gv.reshape(B, T_len, c.hyper) + F.silu(acc)
        out = (h4.reshape(B, T_len, c.hyper) + po).view(B, T_len, c.hc, c.hid)
        conv_buf = xp[:, :, -pad:].contiguous()
        return out, conv_buf

    @torch.no_grad()
    def _ple_step(self, h4: torch.Tensor, ple_emb: torch.Tensor, conv_buf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        ple = self.model.ple
        B = h4.shape[0]
        keys = ple.key(ple_emb, ple.cd).view(B, 1, c.hc, c.hid)
        vals = ple.value(ple_emb, ple.cd)
        kn = T.rms1p(keys, ple.nk)
        qn = T.rms1p(h4, ple.nq)
        g = (kn * qn).sum(-1) / math.sqrt(c.hid)
        g_signed = torch.sign(g) * torch.sqrt(torch.clamp(g.abs(), min=1e-6))
        gv = torch.sigmoid(g_signed)[..., None] * vals[:, :, None, :]
        normed = (gv * torch.rsqrt(gv.pow(2).mean(-1, keepdim=True) + T.EPS) * (1.0 + ple.nc)).reshape(B, c.hyper)
        d = c.ple_dilation
        pad = d * (c.conv_k - 1)
        win = torch.cat([conv_buf, normed.unsqueeze(-1)], dim=-1)
        acc = sum(ple.conv_w[:, tap][None, :] * win[:, :, tap * d] for tap in range(c.conv_k))
        po = gv.reshape(B, c.hyper) + F.silu(acc)
        out = (h4.reshape(B, c.hyper) + po).view(B, 1, c.hc, c.hid)
        new_buf = win[:, :, 1:].contiguous()
        return out, new_buf

    @torch.no_grad()
    def _gdn_prefill(self, attn: T.GdnAttn, x: torch.Tensor, cd) -> Tuple[torch.Tensor, GdnLayerState]:
        c = self.cfg
        B, T_len, _ = x.shape
        qkv = attn.in_proj_qkv(x, cd)
        z = attn.in_proj_z(x, cd)
        a, b = attn.in_proj_a(x, torch.float32), attn.in_proj_b(x, torch.float32)
        xc = F.pad(qkv.transpose(1, 2), (c.conv_k - 1, 0))
        conv = F.silu(F.conv1d(xc, attn.conv_w[:, None, :], groups=c.conv_dim)).transpose(1, 2)
        conv_buf = xc[:, :, -(c.conv_k - 1) :].contiguous()

        nq = c.gdn_hk * c.gdn_dk
        q = conv[..., :nq].reshape(B, T_len, c.gdn_hk, c.gdn_dk)
        k = conv[..., nq : 2 * nq].reshape(B, T_len, c.gdn_hk, c.gdn_dk)
        v = conv[..., 2 * nq :].reshape(B, T_len, c.gdn_hv, c.gdn_dv)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + T.EPS) * (1.0 / math.sqrt(c.gdn_dk))
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + T.EPS)
        rep = c.gdn_hv // c.gdn_hk
        q, k = q.repeat_interleave(rep, dim=2), k.repeat_interleave(rep, dim=2)
        glog = -torch.exp(attn.a_log) * F.softplus(a + attn.dt_bias)
        beta = torch.sigmoid(b)

        q_t, k_t, v_t = (t.transpose(1, 2).to(torch.float32) for t in (q, k, v))
        g_t, b_t = glog.transpose(1, 2).to(torch.float32), beta.transpose(1, 2).to(torch.float32)
        chunk = c.chunk
        pad = (-T_len) % chunk
        if pad:
            q_t, k_t, v_t = F.pad(q_t, (0, 0, 0, pad)), F.pad(k_t, (0, 0, 0, pad)), F.pad(v_t, (0, 0, 0, pad))
            g_t, b_t = F.pad(g_t, (0, pad)), F.pad(b_t, (0, pad))
        N = (T_len + pad) // chunk
        q_t, k_t, v_t = (t.reshape(B, c.gdn_hv, N, chunk, t.shape[-1]) for t in (q_t, k_t, v_t))
        b_t = b_t.reshape(B, c.gdn_hv, N, chunk)
        gc = g_t.reshape(B, c.gdn_hv, N, chunk).cumsum(-1)
        dev = q_t.device
        tril = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=dev))
        strict = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=dev), diagonal=-1)
        decay = (gc[..., :, None] - gc[..., None, :]).masked_fill(~tril, float("-inf")).exp()
        kb, vb = k_t * b_t[..., None], v_t * b_t[..., None]
        L = ((kb @ k_t.transpose(-1, -2)) * decay).masked_fill(~strict, 0.0)
        eye = torch.eye(chunk, dtype=torch.float32, device=dev)
        Tm = torch.linalg.solve_triangular(eye + L, eye.expand_as(L), upper=False)
        value = Tm @ vb
        kcd = Tm @ (kb * gc.exp()[..., None])
        attn_in = (q_t @ k_t.transpose(-1, -2)) * decay
        S = q_t.new_zeros(B, c.gdn_hv, c.gdn_dk, c.gdn_dv)
        outs = []
        for i in range(N):
            v_new = value[:, :, i] - kcd[:, :, i] @ S
            o = (q_t[:, :, i] * gc[:, :, i, :, None].exp()) @ S + attn_in[:, :, i] @ v_new
            gl = gc[:, :, i, -1]
            S = S * gl.exp()[..., None, None] + (
                k_t[:, :, i] * (gl[..., None] - gc[:, :, i]).exp()[..., None]
            ).transpose(-1, -2) @ v_new
            outs.append(o)
        y = torch.stack(outs, 2).reshape(B, c.gdn_hv, N * chunk, c.gdn_dv)[:, :, :T_len].transpose(1, 2)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + T.EPS) * attn.norm_w * torch.sigmoid(
            z.view(B, T_len, c.gdn_hv, c.gdn_dv)
        )
        return attn.out_proj(y.reshape(B, T_len, c.vdim), cd), GdnLayerState(conv_buf=conv_buf, S=S)

    @torch.no_grad()
    def _gdn_step(self, attn: T.GdnAttn, x: torch.Tensor, cd, st: GdnLayerState) -> Tuple[torch.Tensor, GdnLayerState]:
        c = self.cfg
        B = x.shape[0]
        qkv = attn.in_proj_qkv(x, cd).squeeze(1)
        z = attn.in_proj_z(x, cd).squeeze(1)
        a = attn.in_proj_a(x, torch.float32).squeeze(1)
        b = attn.in_proj_b(x, torch.float32).squeeze(1)
        win = torch.cat([st.conv_buf, qkv.unsqueeze(-1)], dim=-1)
        conv = F.silu((win * attn.conv_w[None, :, :]).sum(-1))
        new_buf = win[:, :, 1:].contiguous()

        nq = c.gdn_hk * c.gdn_dk
        q = conv[:, :nq].reshape(B, c.gdn_hk, c.gdn_dk)
        k = conv[:, nq : 2 * nq].reshape(B, c.gdn_hk, c.gdn_dk)
        v = conv[:, 2 * nq :].reshape(B, c.gdn_hv, c.gdn_dv)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + T.EPS) * (1.0 / math.sqrt(c.gdn_dk))
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + T.EPS)
        rep = c.gdn_hv // c.gdn_hk
        q, k = q.repeat_interleave(rep, dim=1), k.repeat_interleave(rep, dim=1)
        glog = -torch.exp(attn.a_log) * F.softplus(a + attn.dt_bias)
        beta = torch.sigmoid(b)

        S = st.S * torch.exp(glog)[..., None, None]
        kv_mem = torch.einsum("bhkv,bhk->bhv", S, k)
        delta = (v - kv_mem) * beta[..., None]
        S = S + torch.einsum("bhk,bhv->bhkv", k, delta)
        y = torch.einsum("bhkv,bhk->bhv", S, q)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + T.EPS) * attn.norm_w * torch.sigmoid(
            z.view(B, c.gdn_hv, c.gdn_dv)
        )
        out = attn.out_proj(y.reshape(B, 1, c.vdim), cd)
        return out, GdnLayerState(conv_buf=new_buf, S=S)

    @torch.no_grad()
    def _qsa_prefill(self, attn: T.QsaAttn, x: torch.Tensor, cd) -> Tuple[torch.Tensor, QsaLayerState]:
        c = self.cfg
        B, T_len, _ = x.shape
        qg = attn.q_proj(x, cd).view(B, T_len, c.qsa_hq, 2 * c.qsa_d)
        Q, gate = qg[..., : c.qsa_d], qg[..., c.qsa_d :]
        k = attn.k_proj(x, cd).view(B, T_len, c.qsa_hk, c.qsa_d)
        v = attn.v_proj(x, cd).view(B, T_len, c.qsa_hk, c.qsa_d)
        pos = torch.arange(T_len, device=x.device)
        Q = T.apply_rope(T.rms1p(Q, attn.qn), pos, attn.inv_freq).to(cd)
        k = T.ste_half(T.apply_rope(T.rms1p(k, attn.kn), pos, attn.inv_freq)).to(cd)
        v = T.ste_half(v).to(cd)

        idx_raw_tail, idx_bk = None, None
        if attn.indexer is not None:
            weight = attn.indexer.packed.dequant(torch.float32) if attn.indexer.packed is not None else attn.indexer.weight.float()
            qk = F.linear(x.float(), weight).view(B, T_len, 5, T.QSA_IDX_D)
            nb = T_len // T.QSA_BLOCK
            rem = T_len % T.QSA_BLOCK
            if nb > 0:
                raw = qk[:, : nb * T.QSA_BLOCK, 4].half().float().reshape(B, nb, T.QSA_BLOCK, T.QSA_IDX_D)
                pooled = (raw[:, :, 0] + raw[:, :, 1] + raw[:, :, 2] + raw[:, :, 3]) * 0.25
                bk = T.apply_rope(
                    T.rms1p(pooled, attn.indexer.kn).unsqueeze(2),
                    pos[: nb * T.QSA_BLOCK : T.QSA_BLOCK],
                    attn.indexer.inv_freq,
                )
                idx_bk = bk.squeeze(2).half().float()
            else:
                idx_bk = x.new_zeros(B, 0, T.QSA_IDX_D, dtype=torch.float32)
            idx_raw_tail = qk[:, nb * T.QSA_BLOCK :, 4].half().float() if rem else x.new_zeros(B, 0, T.QSA_IDX_D, dtype=torch.float32)

        if attn.indexer is not None and T_len // T.QSA_BLOCK > max(T.QSA_TOPK, c.qsa_top_k):
            o = attn._sparse(x, Q, k, v, pos)
        else:
            o = attn._dense(Q, k, v)
        o = o.to(torch.float32) * torch.sigmoid(gate)
        return attn.o_proj(o.reshape(B, T_len, c.qsa_hq * c.qsa_d), cd), QsaLayerState(
            k_cache=k, v_cache=v, idx_raw_tail=idx_raw_tail, idx_bk=idx_bk
        )

    @torch.no_grad()
    def _qsa_step(self, attn: T.QsaAttn, x: torch.Tensor, cd, pos_i: int, st: QsaLayerState) -> Tuple[torch.Tensor, QsaLayerState]:
        c = self.cfg
        B = x.shape[0]
        qg = attn.q_proj(x, cd).view(B, 1, c.qsa_hq, 2 * c.qsa_d)
        Q, gate = qg[..., : c.qsa_d], qg[..., c.qsa_d :]
        k = attn.k_proj(x, cd).view(B, 1, c.qsa_hk, c.qsa_d)
        v = attn.v_proj(x, cd).view(B, 1, c.qsa_hk, c.qsa_d)
        pos_t = torch.tensor([pos_i], device=x.device)
        Q = T.apply_rope(T.rms1p(Q, attn.qn), pos_t, attn.inv_freq).to(cd)
        k = T.ste_half(T.apply_rope(T.rms1p(k, attn.kn), pos_t, attn.inv_freq)).to(cd)
        v = T.ste_half(v).to(cd)
        o, nst = self._qsa_attend_one(attn, x, Q, k, v, pos_i, st)
        o = o.to(torch.float32) * torch.sigmoid(gate)
        return attn.o_proj(o.reshape(B, 1, c.qsa_hq * c.qsa_d), cd), nst

    @torch.no_grad()
    def _qsa_attend_one(
        self,
        attn: T.QsaAttn,
        x_lane: torch.Tensor,
        Q_lane: torch.Tensor,
        k_lane: torch.Tensor,
        v_lane: torch.Tensor,
        pos_i: int,
        st: QsaLayerState,
        idx_qk_lane: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, QsaLayerState]:
        """Single-lane [1, 1, ...] KV append + SDPA (exact dense/sparse match)."""
        c = self.cfg
        pos_t = torch.tensor([pos_i], device=x_lane.device)
        k_all = torch.cat([st.k_cache, k_lane], dim=1)
        v_all = torch.cat([st.v_cache, v_lane], dim=1)
        T_len = k_all.shape[1]

        idx_raw_tail, idx_bk = st.idx_raw_tail, st.idx_bk
        if attn.indexer is not None:
            if idx_qk_lane is None:
                weight = attn.indexer.packed.dequant(torch.float32) if attn.indexer.packed is not None else attn.indexer.weight.float()
                idx_qk_lane = F.linear(x_lane.float(), weight).view(1, 1, 5, T.QSA_IDX_D)
            raw_cur = idx_qk_lane[:, :, 4].half().float()
            idx_raw_tail = torch.cat([idx_raw_tail, raw_cur], dim=1)
            if idx_raw_tail.shape[1] == T.QSA_BLOCK:
                pooled = (
                    idx_raw_tail[:, 0] + idx_raw_tail[:, 1] + idx_raw_tail[:, 2] + idx_raw_tail[:, 3]
                ) * 0.25
                blk_pos = torch.tensor([pos_i - (T.QSA_BLOCK - 1)], device=x_lane.device)
                bk_new = T.apply_rope(
                    T.rms1p(pooled.unsqueeze(1), attn.indexer.kn).unsqueeze(2), blk_pos, attn.indexer.inv_freq
                ).squeeze(2).half().float()
                idx_bk = torch.cat([idx_bk, bk_new], dim=1)
                idx_raw_tail = x_lane.new_zeros(1, 0, T.QSA_IDX_D, dtype=torch.float32)

            if T_len // T.QSA_BLOCK > max(T.QSA_TOPK, c.qsa_top_k):
                iq = T.apply_rope(T.rms1p(idx_qk_lane[:, :, :4], attn.indexer.qn), pos_t, attn.indexer.inv_freq)
                scores = attn.indexer.scores(iq, idx_bk, pos_t)
                blocks = attn.indexer.select(scores, c.qsa_top_k)
                o = attn._attend_selected(Q_lane, k_all, v_all, blocks, pos_t)
            else:
                g = c.qsa_hq // c.qsa_hk
                kk = k_all.repeat_interleave(g, dim=2).transpose(1, 2)
                vv = v_all.repeat_interleave(g, dim=2).transpose(1, 2)
                o = F.scaled_dot_product_attention(
                    Q_lane.transpose(1, 2), kk, vv, is_causal=False, scale=1.0 / math.sqrt(c.qsa_d)
                ).transpose(1, 2)
        else:
            g = c.qsa_hq // c.qsa_hk
            kk = k_all.repeat_interleave(g, dim=2).transpose(1, 2)
            vv = v_all.repeat_interleave(g, dim=2).transpose(1, 2)
            o = F.scaled_dot_product_attention(
                Q_lane.transpose(1, 2), kk, vv, is_causal=False, scale=1.0 / math.sqrt(c.qsa_d)
            ).transpose(1, 2)

        return o, QsaLayerState(k_cache=k_all, v_cache=v_all, idx_raw_tail=idx_raw_tail, idx_bk=idx_bk)

    @torch.no_grad()
    def _qsa_step_batch(
        self, attn: T.QsaAttn, x: torch.Tensor, cd, positions: Sequence[int], bst: BatchedQsaLayerState
    ) -> Tuple[torch.Tensor, BatchedQsaLayerState]:
        """Batched Q/K/V/O projections across all B lanes + exact per-lane SDPA."""
        c = self.cfg
        B = x.shape[0]
        qg = attn.q_proj(x, cd).view(B, 1, c.qsa_hq, 2 * c.qsa_d)
        Q_all, gate = qg[..., : c.qsa_d], qg[..., c.qsa_d :]
        k_all = attn.k_proj(x, cd).view(B, 1, c.qsa_hk, c.qsa_d)
        v_all = T.ste_half(attn.v_proj(x, cd).view(B, 1, c.qsa_hk, c.qsa_d)).to(cd)
        Q_n = T.rms1p(Q_all, attn.qn)
        k_n = T.rms1p(k_all, attn.kn)

        idx_qk_all = None
        if attn.indexer is not None:
            weight = attn.indexer.packed.dequant(torch.float32) if attn.indexer.packed is not None else attn.indexer.weight.float()
            idx_qk_all = F.linear(x.float(), weight).view(B, 1, 5, T.QSA_IDX_D)

        outs = []
        new_lanes = []
        for b in range(B):
            pos_t = torch.tensor([positions[b]], device=x.device)
            Qb = T.apply_rope(Q_n[b : b + 1], pos_t, attn.inv_freq).to(cd)
            kb = T.ste_half(T.apply_rope(k_n[b : b + 1], pos_t, attn.inv_freq)).to(cd)
            vb = v_all[b : b + 1]
            iqk_b = None if idx_qk_all is None else idx_qk_all[b : b + 1]
            ob, nst = self._qsa_attend_one(attn, x[b : b + 1], Qb, kb, vb, positions[b], bst.lanes[b], idx_qk_lane=iqk_b)
            outs.append(ob)
            new_lanes.append(nst)
        o = torch.cat(outs, dim=0).to(torch.float32) * torch.sigmoid(gate)
        return attn.o_proj(o.reshape(B, 1, c.qsa_hq * c.qsa_d), cd), BatchedQsaLayerState(lanes=new_lanes)

    @torch.no_grad()
    def prefill(
        self,
        ids: Sequence[int],
        use_alt_mask: Optional[Sequence[bool]] = None,
    ) -> Tuple[torch.Tensor, DecodeState]:
        """Prefill a single prompt [T] -> (last_token_logits [1, V], DecodeState)."""
        set_alt_mask(self.model, use_alt_mask)
        c = self.cfg
        ids_t = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        T_len = ids_t.shape[1]
        ple_emb = self.dyn_ple.embed_sequence(ids, self.device)
        valid = torch.ones((1, T_len), dtype=torch.bool, device=self.device)
        h = self.model.embed.dequant_rows(ids_t, torch.float32)
        h4 = h[:, :, None, :].expand(1, T_len, c.hc, c.hid).contiguous()
        ple_conv_buf = None
        layer_states: List[object] = []
        for blk in self.model.layers:
            if blk.idx == c.ple_layer:
                h4, ple_conv_buf = self._ple_prefill(h4, ple_emb)
            mixed, inj = blk.attn_hc(h4)
            if blk.kind == "qsa":
                a_out, st = self._qsa_prefill(blk.attn, mixed, blk.cd)
            else:
                a_out, st = self._gdn_prefill(blk.attn, mixed, blk.cd)
            layer_states.append(st)
            h4 = h4 + a_out[:, :, None, :] * inj[..., None]
            mixed, inj = blk.mlp_hc(h4)
            h4 = h4 + blk.moe(mixed, valid, blk.cd)[:, :, None, :] * inj[..., None]
        mixed, _ = self.model.mixer(h4[:, -1:, :, :])
        logits = self.model.logits(mixed[:, 0, :], self.head_weight())
        ple_hist = [DynamicPleTable.hist_after_sequence(ids, c.eos)]
        return logits, DecodeState(
            pos=T_len, ple_hist=ple_hist, ple_conv_buf=ple_conv_buf, layer_states=layer_states
        )

    @torch.no_grad()
    def _moe_step(self, moe: T.MoeBlock, x: torch.Tensor, cd) -> torch.Tensor:
        """Fast T=1 MoE forward: uses fused Triton packed-GEMV on CUDA (10-20x faster, zero
        intermediate BF16 weight allocation), falling back to exact PyTorch active-expert bmm."""
        c = self.cfg
        B, T_len, H = x.shape
        xv = x.reshape(B * T_len, H)
        probs = torch.softmax(F.linear(xv, moe.gate_w), dim=-1)
        tw, ti = torch.topk(probs, c.topk, dim=-1)
        norm_k = getattr(c, "topk_norm_k", 0)
        if norm_k > 0 and norm_k < c.topk:
            denom = tw[:, :norm_k].sum(-1, keepdim=True).clamp_min(1e-8)
            tw_norm = tw / denom
        else:
            tw_norm = tw / tw.sum(-1, keepdim=True).clamp_min(1e-8)
        stats = getattr(self, "_router_stats", None)
        if stats is not None:
            t8 = tw[:, : min(8, c.topk)].sum(-1)
            tk = tw.sum(-1)
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
            stats["top8_mass_sum"] += float(t8.sum().item())
            stats["topk_mass_sum"] += float(tk.sum().item())
            stats["mass_ratio_sum"] += float((tk / t8.clamp_min(1e-8)).sum().item())
            stats["entropy_sum"] += float(ent.sum().item())
            stats["n_toks"] += int(t8.numel())
        tw = tw_norm
        n_tok = B * T_len

        try:
            import triton_moe as TM
            use_tm = (
                getattr(self, "use_triton_moe", True)
                and TM.can_use_triton_moe(moe.eg, xv)
                and TM.can_use_triton_moe(moe.eu, xv)
                and TM.can_use_triton_moe(moe.ed, xv)
            )
        except Exception:
            use_tm = False

        if use_tm:
            tok_idx = torch.arange(n_tok, device=x.device).repeat_interleave(c.topk)
            e_flat = ti.reshape(-1)
            x_slots = xv[tok_idx]  # [M, H]
            g_out = F.silu(TM.triton_packed_moe_gemv(moe.eg, x_slots, e_flat))
            u_out = TM.triton_packed_moe_gemv(moe.eu, x_slots, e_flat)
            y_e = TM.triton_packed_moe_gemv(moe.ed, g_out * u_out, e_flat)  # [M, H]
            routed = (y_e.view(n_tok, c.topk, H) * tw[:, :, None]).sum(1)
        else:
            uniq_e, inv = torch.unique(ti, return_inverse=True)  # [U], [B*T, topk]
            Wg = moe.eg.dequant(cd, uniq_e)  # [U, inter, H]
            Wu = moe.eu.dequant(cd, uniq_e)  # [U, inter, H]
            Wd = moe.ed.dequant(cd, uniq_e)  # [U, H, inter]
            xc = xv.to(cd)
            if n_tok == 1:
                x_e = xc[0]
                g_out = F.silu(torch.matmul(Wg, x_e))
                u_out = torch.matmul(Wu, x_e)
                y_e = torch.bmm(Wd, (g_out * u_out).unsqueeze(-1)).squeeze(-1).to(torch.float32)
                routed = (y_e[inv[0]] * tw[0, :, None]).sum(0, keepdim=True)
            else:
                inv_flat = inv.reshape(-1)
                tok_idx = torch.arange(n_tok, device=x.device).repeat_interleave(c.topk)
                x_e = xc[tok_idx].unsqueeze(-1)
                g_out = F.silu(torch.bmm(Wg[inv_flat], x_e))
                u_out = torch.bmm(Wu[inv_flat], x_e)
                y_e = torch.bmm(Wd[inv_flat], g_out * u_out).squeeze(-1).to(torch.float32)
                routed = (y_e.view(n_tok, c.topk, H) * tw[:, :, None]).sum(1)
            del Wg, Wu, Wd

        sact = F.silu(moe.sg(xv, cd)) * moe.su(xv, cd)
        out = routed + torch.sigmoid(moe.sgate(xv, torch.float32)) * moe.sd(sact, cd)
        return out.view(B, T_len, H)

    @torch.no_grad()
    def step(
        self,
        tok_id: int,
        state: DecodeState,
        use_alt_mask: Optional[Sequence[bool]] = None,
    ) -> Tuple[torch.Tensor, DecodeState]:
        """Advance single-lane state by 1 token (non-mutating on state tensors)."""
        set_alt_mask(self.model, use_alt_mask)
        c = self.cfg
        ids_t = torch.tensor([[tok_id]], dtype=torch.long, device=self.device)
        ple_emb = self.dyn_ple.embed_step([tok_id], state.ple_hist, self.device)
        h = self.model.embed.dequant_rows(ids_t, torch.float32)
        h4 = h[:, :, None, :].expand(1, 1, c.hc, c.hid).contiguous()
        new_ple_buf = state.ple_conv_buf
        new_layer_states: List[object] = []
        for l, blk in enumerate(self.model.layers):
            if blk.idx == c.ple_layer:
                h4, new_ple_buf = self._ple_step(h4, ple_emb, state.ple_conv_buf)
            mixed, inj = blk.attn_hc(h4)
            if blk.kind == "qsa":
                a_out, nst = self._qsa_step(blk.attn, mixed, blk.cd, state.pos, state.layer_states[l])
            else:
                a_out, nst = self._gdn_step(blk.attn, mixed, blk.cd, state.layer_states[l])
            new_layer_states.append(nst)
            h4 = h4 + a_out[:, :, None, :] * inj[..., None]
            mixed, inj = blk.mlp_hc(h4)
            h4 = h4 + self._moe_step(blk.moe, mixed, blk.cd)[:, :, None, :] * inj[..., None]
        mixed, _ = self.model.mixer(h4)
        logits = self.model.logits(mixed[:, 0, :], self.head_weight())
        new_hist = [DynamicPleTable.advance_hist(state.ple_hist[0], tok_id, c.eos)]
        return logits, DecodeState(
            pos=state.pos + 1,
            ple_hist=new_hist,
            ple_conv_buf=new_ple_buf,
            layer_states=new_layer_states,
        )

    @torch.no_grad()
    def step_batch(
        self,
        tok_ids: Sequence[int],
        bstate: BatchedDecodeState,
        use_alt_mask: Optional[Sequence[bool]] = None,
    ) -> Tuple[torch.Tensor, BatchedDecodeState]:
        """Advance B active lanes simultaneously by 1 token -> (logits [B, V], new_bstate)."""
        set_alt_mask(self.model, use_alt_mask)
        c = self.cfg
        B = len(tok_ids)
        ids_t = torch.tensor([[int(t)] for t in tok_ids], dtype=torch.long, device=self.device)
        ple_emb = self.dyn_ple.embed_step(tok_ids, bstate.ple_hist, self.device)
        h = self.model.embed.dequant_rows(ids_t, torch.float32)
        h4 = h[:, :, None, :].expand(B, 1, c.hc, c.hid).contiguous()
        new_ple_buf = bstate.ple_conv_buf
        new_layer_states: List[object] = []
        for l, blk in enumerate(self.model.layers):
            if blk.idx == c.ple_layer:
                h4, new_ple_buf = self._ple_step(h4, ple_emb, bstate.ple_conv_buf)
            mixed, inj = blk.attn_hc(h4)
            if blk.kind == "qsa":
                a_out, nst = self._qsa_step_batch(blk.attn, mixed, blk.cd, bstate.positions, bstate.layer_states[l])
            else:
                a_out, nst = self._gdn_step(blk.attn, mixed, blk.cd, bstate.layer_states[l])
            new_layer_states.append(nst)
            h4 = h4 + a_out[:, :, None, :] * inj[..., None]
            mixed, inj = blk.mlp_hc(h4)
            h4 = h4 + self._moe_step(blk.moe, mixed, blk.cd)[:, :, None, :] * inj[..., None]
        mixed, _ = self.model.mixer(h4)
        logits = self.model.logits(mixed[:, 0, :], self.head_weight())
        new_hist = [DynamicPleTable.advance_hist(bstate.ple_hist[b], int(tok_ids[b]), c.eos) for b in range(B)]
        return logits, BatchedDecodeState(
            positions=[p + 1 for p in bstate.positions],
            ple_hist=new_hist,
            ple_conv_buf=new_ple_buf,
            layer_states=new_layer_states,
        )

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 2048,
        use_alt_mask: Optional[Sequence[bool]] = None,
        pulse_steps: Optional[Set[int]] = None,
        pulse_mask: Optional[Sequence[bool]] = None,
        guard: Optional[ThinkGuard] = None,
        record_trace: bool = False,
        think_close_bias: float = 0.0,
    ) -> dict:
        """Greedy decode (single lane) with optional precision pulses, ThinkGuard, and </think> bias."""
        prefill_mask = pulse_mask if (pulse_steps and -1 in pulse_steps) else use_alt_mask
        logits, state = self.prefill(prompt_ids, use_alt_mask=prefill_mask)
        gen_ids: List[int] = []
        trace: List[dict] = []
        finish_reason = "length"
        think_forced = False

        for step_idx in range(max_new_tokens):
            row = logits[0]
            if think_close_bias != 0.0 and (guard is None or guard.in_think):
                row = row.clone()
                row[THINK_CLOSE] = row[THINK_CLOSE] + think_close_bias

            if record_trace:
                log_p = F.log_softmax(row, dim=-1)
                top2_v, top2_i = torch.topk(row, 2)
                tc_lp = float(log_p[THINK_CLOSE]) if THINK_CLOSE < row.shape[-1] else float("-inf")
                eos_lp = max(
                    float(log_p[t]) for t in EOS_TOKENS if t < row.shape[-1]
                ) if any(t < row.shape[-1] for t in EOS_TOKENS) else float("-inf")
                trace.append(
                    {
                        "step": step_idx,
                        "top1": int(top2_i[0]),
                        "margin": float(top2_v[0] - top2_v[1]),
                        "tc_logp": tc_lp,
                        "eos_logp": eos_lp,
                    }
                )

            remaining = max_new_tokens - step_idx
            if guard is not None and guard.due(remaining):
                tok = THINK_CLOSE
                think_forced = True
            else:
                tok = int(torch.argmax(row).item())

            if guard is not None:
                guard.observe(tok)

            if tok in EOS_TOKENS:
                finish_reason = "stop"
                break
            gen_ids.append(tok)
            if step_idx + 1 >= max_new_tokens:
                break
            step_mask = pulse_mask if (pulse_steps and step_idx in pulse_steps) else use_alt_mask
            logits, state = self.step(tok, state, use_alt_mask=step_mask)

        think_tokens = gen_ids.index(THINK_CLOSE) if THINK_CLOSE in gen_ids else (
            len(gen_ids) if (prompt_ids and prompt_ids[-1] == THINK_OPEN) else 0
        )
        return {
            "gen_ids": gen_ids,
            "finish_reason": finish_reason,
            "n_gen": len(gen_ids),
            "reasoning_tokens": think_tokens,
            "closed_think": THINK_CLOSE in gen_ids,
            "think_forced": think_forced,
            "trace": trace if record_trace else None,
        }

    @torch.no_grad()
    def generate_greedy_batch(
        self,
        prompts: Sequence[Sequence[int]],
        max_new_tokens: int = 2048,
        use_alt_mask: Optional[Sequence[bool]] = None,
        pulse_steps: Optional[Set[int]] = None,
        pulse_mask: Optional[Sequence[bool]] = None,
        guards: Optional[Sequence[Optional[ThinkGuard]]] = None,
        think_close_bias: float = 0.0,
    ) -> List[dict]:
        """True batched B-lane greedy decode with active-lane compaction (5-7x faster than B=1)."""
        N = len(prompts)
        if N == 0:
            return []
        prefill_mask = pulse_mask if (pulse_steps and -1 in pulse_steps) else use_alt_mask
        init_logits: List[torch.Tensor] = []
        init_states: List[DecodeState] = []
        for pids in prompts:
            lg, st = self.prefill(pids, use_alt_mask=prefill_mask)
            init_logits.append(lg)
            init_states.append(st)

        bstate = BatchedDecodeState.from_single_states(init_states)
        logits = torch.cat(init_logits, dim=0)  # [N, V]
        active_orig = list(range(N))
        gen_ids: List[List[int]] = [[] for _ in range(N)]
        finish_reason: List[str] = ["length"] * N
        think_forced: List[bool] = [False] * N
        in_think: List[bool] = [bool(len(p) > 0 and p[-1] == THINK_OPEN) for p in prompts]
        g_list = list(guards) if guards is not None else [None] * N

        for step_idx in range(max_new_tokens):
            if not active_orig:
                break
            remaining = max_new_tokens - step_idx
            next_toks: List[int] = []
            keep_local: List[int] = []

            for loc_i, orig_i in enumerate(active_orig):
                row = logits[loc_i]
                g = g_list[orig_i]
                if think_close_bias != 0.0 and in_think[orig_i]:
                    row = row.clone()
                    row[THINK_CLOSE] = row[THINK_CLOSE] + think_close_bias

                if g is not None and g.due(remaining):
                    tok = THINK_CLOSE
                    think_forced[orig_i] = True
                else:
                    tok = int(torch.argmax(row).item())

                if g is not None:
                    g.observe(tok)
                if tok == THINK_OPEN:
                    in_think[orig_i] = True
                elif tok == THINK_CLOSE:
                    in_think[orig_i] = False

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
            step_mask = pulse_mask if (pulse_steps and step_idx in pulse_steps) else use_alt_mask
            logits, bstate = self.step_batch(next_toks, bstate, use_alt_mask=step_mask)

        results: List[dict] = []
        for i in range(N):
            gids = gen_ids[i]
            tt = gids.index(THINK_CLOSE) if THINK_CLOSE in gids else (
                len(gids) if (prompts[i] and prompts[i][-1] == THINK_OPEN) else 0
            )
            results.append(
                {
                    "gen_ids": gids,
                    "finish_reason": finish_reason[i],
                    "n_gen": len(gids),
                    "reasoning_tokens": tt,
                    "closed_think": THINK_CLOSE in gids,
                    "think_forced": think_forced[i],
                    "trace": None,
                }
            )
        return results

    def enable_router_stats(self, enabled: bool = True) -> None:
        if enabled:
            self._router_stats = {
                "top8_mass_sum": 0.0,
                "topk_mass_sum": 0.0,
                "mass_ratio_sum": 0.0,
                "entropy_sum": 0.0,
                "n_toks": 0,
            }
        else:
            self._router_stats = None

    def get_router_stats(self) -> Dict[str, float]:
        s = getattr(self, "_router_stats", None)
        if not s or s["n_toks"] == 0:
            return {"n_toks": 0, "mean_top8_mass": 0.0, "mean_topk_mass": 0.0, "mean_mass_ratio": 0.0, "mean_entropy": 0.0}
        n = float(s["n_toks"])
        return {
            "n_toks": int(s["n_toks"]),
            "mean_top8_mass": round(s["top8_mass_sum"] / n, 5),
            "mean_topk_mass": round(s["topk_mass_sum"] / n, 5),
            "mean_mass_ratio": round(s["mass_ratio_sum"] / n, 5),
            "mean_entropy": round(s["entropy_sum"] / n, 5),
        }

    @torch.no_grad()
    def generate_sample_batch(
        self,
        prompts: Sequence[Sequence[int]],
        max_new_tokens: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        seeds: Optional[Sequence[int]] = None,
        guards: Optional[Sequence[Optional[ThinkGuard]]] = None,
    ) -> List[dict]:
        """Batched B-lane sampling with deterministic per-lane seeds and active-lane compaction.
        Shares identical prompt prefill across lanes that have identical token lists."""
        N = len(prompts)
        if N == 0:
            return []
        prefill_cache: Dict[Tuple[int, ...], Tuple[torch.Tensor, DecodeState]] = {}
        init_logits: List[torch.Tensor] = []
        init_states: List[DecodeState] = []
        for pids in prompts:
            key = tuple(pids)
            if key in prefill_cache:
                lg0, st0 = prefill_cache[key]
                init_logits.append(lg0.clone())
                init_states.append(st0.clone())
            else:
                lg, st = self.prefill(pids)
                prefill_cache[key] = (lg, st)
                init_logits.append(lg)
                init_states.append(st)

        bstate = BatchedDecodeState.from_single_states(init_states)
        logits = torch.cat(init_logits, dim=0)
        active_orig = list(range(N))
        gen_ids: List[List[int]] = [[] for _ in range(N)]
        finish_reason: List[str] = ["length"] * N
        think_forced: List[bool] = [False] * N
        g_list = list(guards) if guards is not None else [None] * N
        gens: List[torch.Generator] = []
        for i in range(N):
            g_rng = torch.Generator(device="cpu")
            g_rng.manual_seed(int(seeds[i]) if seeds is not None else (1000 + i))
            gens.append(g_rng)

        for step_idx in range(max_new_tokens):
            if not active_orig:
                break
            remaining = max_new_tokens - step_idx
            next_toks: List[int] = []
            keep_local: List[int] = []

            for loc_i, orig_i in enumerate(active_orig):
                g = g_list[orig_i]
                if g is not None and g.due(remaining):
                    tok = THINK_CLOSE
                    think_forced[orig_i] = True
                elif temperature <= 1e-6:
                    tok = int(torch.argmax(logits[loc_i]).item())
                else:
                    row = (logits[loc_i].float() / float(temperature))
                    if top_k > 0 and top_k < row.numel():
                        vals, idxs = torch.topk(row, top_k)
                    else:
                        vals, idxs = torch.sort(row, descending=True)
                    probs = torch.softmax(vals, dim=-1)
                    if 0.0 < top_p < 1.0:
                        csum = torch.cumsum(probs, dim=-1)
                        keep = csum <= top_p
                        keep[0] = True
                        probs = probs * keep.to(probs.dtype)
                        probs = probs / probs.sum().clamp_min(1e-12)
                    choice = int(torch.multinomial(probs.cpu(), 1, generator=gens[orig_i]).item())
                    tok = int(idxs[choice].item())

                if g is not None:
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
            logits, bstate = self.step_batch(next_toks, bstate)

        results: List[dict] = []
        for i in range(N):
            gids = gen_ids[i]
            tt = gids.index(THINK_CLOSE) if THINK_CLOSE in gids else (
                len(gids) if (prompts[i] and prompts[i][-1] == THINK_OPEN) else 0
            )
            results.append(
                {
                    "gen_ids": gids,
                    "finish_reason": finish_reason[i],
                    "n_gen": len(gids),
                    "reasoning_tokens": tt,
                    "closed_think": THINK_CLOSE in gids,
                    "think_forced": think_forced[i],
                    "trace": None,
                }
            )
        return results


# ==================================================================================================
# Matched-prefix diagnostics (Gate 0 & Mechanism Screen)
# ==================================================================================================
@torch.no_grad()
def _collect_prefix_pass(
    decoder: CachedQwen4Decoder,
    seq_ids: Sequence[int],
    use_alt_mask: Optional[Sequence[bool]],
    gdn_checkpoint_positions: Optional[Sequence[int]] = None,
) -> dict:
    """Single teacher-forced forward pass returning logits [T, V], per-layer router topk/margin, and GDN states."""
    model = decoder.model
    cfg = model.cfg
    set_alt_mask(model, use_alt_mask)
    ids_t = torch.tensor([list(seq_ids)], dtype=torch.long, device=decoder.device)
    T_len = ids_t.shape[1]
    ple_emb = decoder.dyn_ple.embed_sequence(seq_ids, decoder.device)
    valid = torch.ones((1, T_len), dtype=torch.bool, device=decoder.device)

    h = model.embed.dequant_rows(ids_t, torch.float32)
    h4 = h[:, :, None, :].expand(1, T_len, cfg.hc, cfg.hid).contiguous()
    router_ids: List[torch.Tensor] = []
    router_margins: List[torch.Tensor] = []
    gdn_final_states: Dict[int, torch.Tensor] = {}

    for l, blk in enumerate(model.layers):
        if blk.idx == cfg.ple_layer:
            h4, _ = decoder._ple_prefill(h4, ple_emb)
        mixed, inj = blk.attn_hc(h4)
        if blk.kind == "qsa":
            a_out, _ = decoder._qsa_prefill(blk.attn, mixed, blk.cd)
        else:
            a_out, gdn_st = decoder._gdn_prefill(blk.attn, mixed, blk.cd)
            gdn_final_states[l] = gdn_st.S[0].detach().cpu()
        h4 = h4 + a_out[:, :, None, :] * inj[..., None]
        mixed, inj = blk.mlp_hc(h4)
        # Capture router top-k and margin between rank-k and rank-(k+1)
        x_flat = mixed.reshape(T_len, cfg.hid)
        probs = torch.softmax(F.linear(x_flat, blk.moe.gate_w), dim=-1)
        top_vals, top_idx = torch.topk(probs, min(cfg.topk + 1, cfg.n_experts), dim=-1)
        router_ids.append(top_idx[:, : cfg.topk].cpu())
        margin = (top_vals[:, cfg.topk - 1] - top_vals[:, cfg.topk]) if top_vals.shape[-1] > cfg.topk else top_vals[:, -1]
        router_margins.append(margin.cpu())
        h4 = h4 + blk.moe(mixed, valid, blk.cd)[:, :, None, :] * inj[..., None]

    mixed, _ = model.mixer(h4)
    logits = model.logits(mixed[0], decoder.head_weight())  # [T, V]
    return {
        "logits": logits,
        "router_ids": router_ids,
        "router_margins": router_margins,
        "gdn_final_states": gdn_final_states,
    }


@torch.no_grad()
def matched_prefix_diagnostics(
    decoder: CachedQwen4Decoder,
    prompt_ids: Sequence[int],
    gen_ids: Sequence[int],
    ref_mask: Optional[Sequence[bool]] = None,
    cand_mask: Optional[Sequence[bool]] = None,
) -> dict:
    """Compare candidate vs. reference on an identical teacher-forced prefix (prompt + gen)."""
    seq = list(prompt_ids) + list(gen_ids)
    p_len = len(prompt_ids)
    ref = _collect_prefix_pass(decoder, seq, ref_mask)
    cand = _collect_prefix_pass(decoder, seq, cand_mask)

    # Evaluate predictions at positions predicting gen_ids: indices [p_len - 1 .. p_len + len(gen_ids) - 2]
    start = max(0, p_len - 1)
    end = len(seq) - 1 if gen_ids else len(seq)
    r_logp = F.log_softmax(ref["logits"][start:end], dim=-1)
    c_logp = F.log_softmax(cand["logits"][start:end], dim=-1)
    r_p = r_logp.exp()
    kl = (r_p * (r_logp - c_logp)).sum(-1).cpu().numpy()  # [L_eval]

    r_top1 = ref["logits"][start:end].argmax(-1)
    c_top1 = cand["logits"][start:end].argmax(-1)
    agree = (r_top1 == c_top1).float().cpu().numpy()

    def _log_odds(lp: torch.Tensor, tok_id: int) -> np.ndarray:
        if tok_id >= lp.shape[-1]:
            return np.zeros(lp.shape[0], dtype=np.float32)
        p = lp[:, tok_id].exp().clamp(1e-12, 1.0 - 1e-7)
        return (torch.log(p) - torch.log1p(-p)).cpu().numpy()

    tc_lo_ref = _log_odds(r_logp, THINK_CLOSE)
    tc_lo_cand = _log_odds(c_logp, THINK_CLOSE)
    eos_lo_ref = _log_odds(r_logp, EOS_IM_END)
    eos_lo_cand = _log_odds(c_logp, EOS_IM_END)

    # Per-layer MoE router top-k Jaccard overlap & margin shift over generated span
    layer_router_overlap: List[float] = []
    layer_router_margin_delta: List[float] = []
    for l in range(len(ref["router_ids"])):
        ri = ref["router_ids"][l][start:end].numpy()
        ci = cand["router_ids"][l][start:end].numpy()
        overlaps = [len(set(r.tolist()) & set(c.tolist())) / max(1, len(r)) for r, c in zip(ri, ci)]
        layer_router_overlap.append(float(np.mean(overlaps)) if overlaps else 1.0)
        dm = (cand["router_margins"][l][start:end] - ref["router_margins"][l][start:end]).mean().item()
        layer_router_margin_delta.append(float(dm))

    # Per-layer GDN recurrent state relative L2 drift at end of prefix
    gdn_rel_drift: Dict[int, float] = {}
    for l, sr in ref["gdn_final_states"].items():
        sc = cand["gdn_final_states"][l]
        denom = float(sr.norm().item()) + 1e-12
        gdn_rel_drift[l] = float((sc - sr).norm().item() / denom)

    first_disagree = int(np.argmax(agree == 0)) if np.any(agree == 0) else -1
    return {
        "n_eval_pos": int(len(kl)),
        "mean_kl": float(np.mean(kl)) if len(kl) else 0.0,
        "p95_kl": float(np.percentile(kl, 95)) if len(kl) else 0.0,
        "top1_agree": float(np.mean(agree)) if len(agree) else 1.0,
        "first_disagree_pos": first_disagree,
        "mean_tc_logodds_delta": float(np.mean(tc_lo_cand - tc_lo_ref)) if len(kl) else 0.0,
        "tc_logodds_delta_at_pos0": float(tc_lo_cand[0] - tc_lo_ref[0]) if len(kl) else 0.0,
        "mean_eos_logodds_delta": float(np.mean(eos_lo_cand - eos_lo_ref)) if len(kl) else 0.0,
        "layer_router_overlap": layer_router_overlap,
        "layer_router_margin_delta": layer_router_margin_delta,
        "gdn_rel_drift": gdn_rel_drift,
    }


# ==================================================================================================
# Q4MC v1 calibration dumper (Python mirror of tools/dump_moe_calib.mm)
# ==================================================================================================
@torch.no_grad()
def dump_q4mc_from_trunk(
    decoder: CachedQwen4Decoder,
    prompts: Sequence[Sequence[int]],
    out_path: Path,
    max_tokens: int = 3072,
    stride: int = 1,
    max_seq: int = 2048,
) -> dict:
    """Record per-layer post-HC-norm switch_mlp inputs + top-k router ids/weights into Q4MC v1."""
    model = decoder.model
    cfg = model.cfg
    set_alt_mask(model, None)  # always base oQ3e

    clamped = [list(p)[: max_seq - 4] for p in prompts if len(p) > 0]
    rec = [(len(p) + stride - 1) // stride for p in clamped]
    total_rec = sum(rec)
    quotas = [
        r if total_rec <= max_tokens else min(r, max(1, (max_tokens * r) // total_rec))
        for r in rec
    ]
    assigned = sum(quotas)
    for i in range(len(quotas) - 1, -1, -1):
        while quotas[i] > 0 and assigned > max_tokens:
            quotas[i] -= 1
            assigned -= 1
    for i in range(len(quotas)):
        if assigned >= max_tokens:
            break
        add = min(rec[i] - quotas[i], max_tokens - assigned)
        quotas[i] += add
        assigned += add

    X_layers = [[] for _ in range(cfg.n_layers)]
    I_layers = [[] for _ in range(cfg.n_layers)]
    W_layers = [[] for _ in range(cfg.n_layers)]

    for p, q in zip(clamped, quotas):
        if q == 0:
            continue
        n_run = min(len(p), (q - 1) * stride + 1)
        seq = p[:n_run]
        take = torch.arange(0, n_run, stride, device=decoder.device)
        ids_t = torch.tensor([seq], dtype=torch.long, device=decoder.device)
        ple_emb = decoder.dyn_ple.embed_sequence(seq, decoder.device)
        valid = torch.ones((1, n_run), dtype=torch.bool, device=decoder.device)
        h = model.embed.dequant_rows(ids_t, torch.float32)
        h4 = h[:, :, None, :].expand(1, n_run, cfg.hc, cfg.hid).contiguous()
        for l, blk in enumerate(model.layers):
            if blk.idx == cfg.ple_layer:
                h4, _ = decoder._ple_prefill(h4, ple_emb)
            mixed, inj = blk.attn_hc(h4)
            if blk.kind == "qsa":
                a_out, _ = decoder._qsa_prefill(blk.attn, mixed, blk.cd)
            else:
                a_out, _ = decoder._gdn_prefill(blk.attn, mixed, blk.cd)
            h4 = h4 + a_out[:, :, None, :] * inj[..., None]
            mixed, inj = blk.mlp_hc(h4)
            xs = mixed[0, take]  # [n_take, hid]
            probs = torch.softmax(F.linear(xs, blk.moe.gate_w), dim=-1)
            tw, ti = torch.topk(probs, cfg.topk, dim=-1)
            tw = tw / tw.sum(-1, keepdim=True)
            X_layers[l].append(xs.to(torch.float16).cpu().numpy())
            I_layers[l].append(ti.to(torch.uint8).cpu().numpy())
            W_layers[l].append(tw.to(torch.float16).cpu().numpy())
            h4 = h4 + blk.moe(mixed, valid, blk.cd)[:, :, None, :] * inj[..., None]

    packed = [
        (np.concatenate(X_layers[l], axis=0), np.concatenate(I_layers[l], axis=0), np.concatenate(W_layers[l], axis=0))
        for l in range(cfg.n_layers)
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qc.write_q4mc(out_path, packed)
    return {"n_layers": cfg.n_layers, "n_tokens": int(packed[0][0].shape[0]), "path": str(out_path)}
