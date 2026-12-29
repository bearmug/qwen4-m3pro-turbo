#!/usr/bin/env python3
"""Memory-safe EXACT-oQ3e PyTorch (CUDA/CPU) trunk for Qwen4-35B-A3B with Option-B LoRA (Experiment #3).

VRAM design (no 65 GiB BF16 backbone):
  * every frozen quantised tensor of the 40 layers (+embed / lm_head / PLE projections) lives on the device in its NATIVE
    MLX-affine packing: packed U32 words (held as int32) + BF16 scales/biases  (~14-16 GiB for the whole oQ3e backbone);
  * ONE layer's weights are dequantised into transient compute-dtype (BF16) tensors inside that layer's non-reentrant
    `torch.utils.checkpoint` region (MoE experts in blocks of 64) and freed right after => exact oQ3e mathematics at
    ~22-28 GiB peak (A100-40GB and A100-80GB both fit);
  * the 20.48B-parameter PLE table stays on host (mmap); only the n-gram rows the dataset needs are gathered once.

Math is transcribed from src/engine.mm, shaders/{hc_norm,gdn,qsa,moe,ple}.metal, src/ple_prefetch.mm:224-303 and the already
verified tools/mtp_distill/qwen4_mtp_torch.py (HC / QSA / MoE).  GDN uses a differentiable chunked (WY) gated delta rule that
is unit-tested against the engine's sequential recurrence (shaders/gdn.metal:126-195).
"""
from __future__ import annotations

import json
import math
import mmap
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

EPS = 1e-6
PINNED_REPO = "mlx-community/Qwen4-35B-A3B-oQ3e-mtp"
PINNED_REV = "95e250a45e26d247056b33964ccea908bc3ac1cf"
LORA_PREFIX = "language_model.model.layers."
LM = "language_model.model."
QSA_BLOCK, QSA_TOPK, QSA_IDX_D = 4, 512, 128
QSA_QUERY_CHUNK = 16


# ==============================================================================================================
# config
# ==============================================================================================================
@dataclass
class TrunkConfig:
    hid: int = 2048
    hc: int = 4
    hc_lowrank: int = 256
    vocab: int = 248320
    layer_types: Tuple[str, ...] = tuple(("gdn", "gdn", "gdn", "qsa") * 10)
    n_experts: int = 256
    topk: int = 8
    topk_norm_k: int = 0  # <=0: standard renorm over topk; >0 (e.g. 8 with topk=16): Eq. 4 alpha sum(top_k_norm) denom
    moe_inter: int = 512
    qsa_hq: int = 16
    qsa_hk: int = 2
    qsa_d: int = 256
    rope_dim: int = 64
    rope_base: float = 1e7
    gdn_hk: int = 16
    gdn_hv: int = 32
    gdn_dk: int = 128
    gdn_dv: int = 128
    conv_k: int = 4
    ple_layer: int = 1
    ple_heads: int = 16
    ple_heads_per_ngram: int = 8
    ple_head_dim: int = 128
    ple_dilation: int = 3
    eos: int = 248044
    lora_rank: int = 16
    lora_scale: float = 1.0
    lora_init_std: float = 0.01
    chunk: int = 64
    expert_block: int = 64
    qsa_top_k: int = QSA_TOPK

    @property
    def n_layers(self) -> int:
        return len(self.layer_types)

    @property
    def hyper(self) -> int:
        return self.hc * self.hid

    @property
    def conv_dim(self) -> int:
        return 2 * self.gdn_hk * self.gdn_dk + self.gdn_hv * self.gdn_dv

    @property
    def vdim(self) -> int:
        return self.gdn_hv * self.gdn_dv

    @staticmethod
    def tiny(n_layers_types=("gdn", "qsa"), hid=64) -> "TrunkConfig":
        return TrunkConfig(hid=hid, hc_lowrank=32, vocab=96, layer_types=tuple(n_layers_types), n_experts=8, topk=2, moe_inter=32, qsa_hq=4, qsa_hk=2,
                           qsa_d=16, rope_dim=8, gdn_hk=2, gdn_hv=4, gdn_dk=8, gdn_dv=8, ple_heads=4, ple_heads_per_ngram=2,
                           ple_head_dim=hid // 4, eos=95, chunk=4, expert_block=4)


# ==============================================================================================================
# safetensors (raw bytes; no external dependency)
# ==============================================================================================================
_ST_NP = {"U32": np.uint32, "I32": np.int32, "BF16": np.uint16, "F32": np.float32, "F16": np.float16, "I64": np.int64, "U8": np.uint8}


class StFile:
    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.base = 8 + n
        self.mm = np.memmap(self.path, mode="r", dtype=np.uint8)

    def names(self):
        return [k for k in self.header if k != "__metadata__"]

    def np(self, name) -> Tuple[str, Tuple[int, ...], np.ndarray]:
        info = self.header[name]
        s, e = info["data_offsets"]
        arr = np.frombuffer(self.mm[self.base + s: self.base + e], dtype=_ST_NP[info["dtype"]]).reshape(info["shape"])
        return info["dtype"], tuple(info["shape"]), arr


def st_write(path, tensors: Dict[str, Tuple[str, Tuple[int, ...], np.ndarray]], metadata: Optional[dict] = None) -> None:
    header: dict = {}
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    off, blobs = 0, []
    for name in sorted(tensors):
        dt, shape, arr = tensors[name]
        data = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)


def _to_torch(dt: str, arr: np.ndarray) -> torch.Tensor:
    if dt == "BF16":
        return torch.from_numpy(np.ascontiguousarray(arr).view(np.int16).copy()).view(torch.bfloat16)
    if dt == "U32":
        return torch.from_numpy(np.ascontiguousarray(arr).view(np.int32).copy())
    return torch.from_numpy(np.ascontiguousarray(arr).copy())


class TensorSource:
    """name -> torch tensor (cpu). U32 -> int32 (bit pattern), BF16 -> bfloat16, I64 -> int64."""

    def has(self, name: str) -> bool:
        raise NotImplementedError

    def get(self, name: str) -> torch.Tensor:
        raise NotImplementedError


class DictSource(TensorSource):
    def __init__(self, tensors: Dict[str, torch.Tensor]):
        self.t = tensors

    def has(self, name):
        return name in self.t

    def get(self, name):
        return self.t[name]


class ShardedSource(TensorSource):
    """HF model dir with model.safetensors.index.json (all shards must be present locally)."""

    def __init__(self, model_dir):
        self.dir = Path(model_dir)
        self.weight_map: Dict[str, str] = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._files: Dict[str, StFile] = {}

    def file(self, name: str) -> StFile:
        fn = self.weight_map[name]
        if fn not in self._files:
            self._files[fn] = StFile(self.dir / fn)
        return self._files[fn]

    def has(self, name):
        return name in self.weight_map

    def get(self, name):
        dt, _, arr = self.file(name).np(name)
        return _to_torch(dt, arr)

    def np(self, name):
        return self.file(name).np(name)


# ==============================================================================================================
# native-packed MLX-affine tensors: unpack + dequantise (exact, byte-level, LSB-first bitstream)
# ==============================================================================================================
def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def unpack_codes(w_i32: torch.Tensor, bits: int, K: int) -> torch.Tensor:
    """int32 words [..., K*bits/32] (little-endian bytes, LSB-first stream) -> uint8 codes [..., K]."""
    if bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError(f"unsupported bits {bits}")
    assert (K * bits) % 32 == 0 and w_i32.shape[-1] * 32 == K * bits, (tuple(w_i32.shape), bits, K)
    lead = tuple(w_i32.shape[:-1])
    b = w_i32.contiguous().view(torch.uint8)  # [..., K*bits/8]
    if bits == 8:
        return b
    g = 8 // _gcd(8, bits)  # values per byte-group
    nb = g * bits // 8
    bg = b.reshape(*lead, K // g, nb)
    mask = (1 << bits) - 1
    cols = []
    for j in range(g):
        bi, off = divmod(j * bits, 8)
        v = bg[..., bi] >> off
        if off + bits > 8:
            v = v | (bg[..., bi + 1] << (8 - off))
        cols.append(v & mask)
    return torch.stack(cols, dim=-1).reshape(*lead, K)


_COMPILED_DEQUANT = None


def _dequant_packed_eager(w_i32, scales, biases, bits: int, gs: int, K: int, dtype=torch.bfloat16) -> torch.Tensor:
    """w = q*scale + bias per group of `gs` along K (fp32 math, then cast). Returns [..., K]."""
    codes = unpack_codes(w_i32, bits, K)
    lead = tuple(codes.shape[:-1])
    t = codes.to(torch.float32).view(*lead, K // gs, gs)
    t = t * scales.to(torch.float32)[..., None] + biases.to(torch.float32)[..., None]
    return t.view(*lead, K).to(dtype)


def dequant_packed(w_i32, scales, biases, bits: int, gs: int, K: int, dtype=torch.bfloat16) -> torch.Tensor:
    global _COMPILED_DEQUANT
    if w_i32.is_cuda and hasattr(torch, "compile"):
        if _COMPILED_DEQUANT is None:
            _COMPILED_DEQUANT = torch.compile(_dequant_packed_eager, dynamic=True)
        return _COMPILED_DEQUANT(w_i32, scales, biases, bits, gs, K, dtype)
    return _dequant_packed_eager(w_i32, scales, biases, bits, gs, K, dtype)


class PackedWeight(nn.Module):
    """Frozen quantised weight [..., N, K] kept packed on device."""

    def __init__(self, w: torch.Tensor, s: torch.Tensor, b: torch.Tensor, K: int):
        super().__init__()
        assert w.dtype == torch.int32 and s.dtype == torch.bfloat16 and b.dtype == torch.bfloat16
        self.K = K
        self.bits = w.shape[-1] * 32 // K
        self.gs = K // s.shape[-1]
        assert self.bits * K == w.shape[-1] * 32 and self.gs * s.shape[-1] == K, (tuple(w.shape), tuple(s.shape), K)
        self.N = w.shape[-2]
        self.register_buffer("w", w, persistent=False)
        self.register_buffer("s", s, persistent=False)
        self.register_buffer("b", b, persistent=False)

    def dequant(self, dtype=torch.bfloat16, idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        if idx is None:
            w, s, b = self.w, self.s, self.b
        elif self.w.device != idx.device:
            idx_c = idx.to(self.w.device)
            w = self.w.index_select(0, idx_c).to(idx.device, non_blocking=True)
            s = self.s.index_select(0, idx_c).to(idx.device, non_blocking=True)
            b = self.b.index_select(0, idx_c).to(idx.device, non_blocking=True)
        else:
            w, s, b = self.w.index_select(0, idx), self.s.index_select(0, idx), self.b.index_select(0, idx)
        return dequant_packed(w, s, b, self.bits, self.gs, self.K, dtype)

    def dequant_rows(self, rows: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
        """gather rows of a 2-D table (embedding) then dequantise: rows [...] -> [..., K]."""
        flat = rows.reshape(-1)
        out = dequant_packed(self.w[flat], self.s[flat], self.b[flat], self.bits, self.gs, self.K, dtype)
        return out.view(*rows.shape, self.K)

    @staticmethod
    def load(src: TensorSource, prefix: str, K: int) -> "PackedWeight":
        return PackedWeight(src.get(prefix + ".weight"), src.get(prefix + ".scales"), src.get(prefix + ".biases"), K)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.w, self.s, self.b))


class LoraAdapter(nn.Module):
    """Option-B adapter: y += scale * (x A^T) B^T ;  A ~ N(0, std^2), B = 0, FP32 params."""

    def __init__(self, K: int, N: int, r: int = 16, scale: float = 1.0, std: float = 0.01, gen: Optional[torch.Generator] = None):
        super().__init__()
        self.K, self.N, self.r, self.scale = K, N, r, float(scale)
        self.A = nn.Parameter(torch.randn(r, K, generator=gen, dtype=torch.float32) * std)
        self.B = nn.Parameter(torch.zeros(N, r, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x.to(torch.float32) @ self.A.t()) @ self.B.t()) * self.scale


class PackedLinear(nn.Module):
    def __init__(self, pw: PackedWeight, name: str):
        super().__init__()
        self.pw, self.name = pw, name
        self.K, self.N = pw.K, pw.N
        self.lora: Optional[LoraAdapter] = None
        self.lora_enabled = True

    def forward(self, x: torch.Tensor, cd: torch.dtype = torch.bfloat16) -> torch.Tensor:
        W = self.pw.dequant(cd)
        y = F.linear(x.to(cd), W).to(torch.float32)
        if self.lora is not None and self.lora_enabled:
            y = y + self.lora(x)
        return y


# ==============================================================================================================
# math blocks
# ==============================================================================================================
def rms1p(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w)


def rope_inv_freq(rot_dim: int, base: float, device) -> torch.Tensor:
    j = torch.arange(rot_dim // 2, dtype=torch.float64)
    return (1.0 / (base ** (2.0 * j / rot_dim))).to(torch.float32).to(device)


def apply_rope(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """x [B,T,H,D]; partial RoPE on the first 2*len(inv_freq) dims, rotate-half pairing d <-> d+half."""
    half = inv_freq.shape[0]
    ang = pos.to(torch.float32)[:, None] * inv_freq[None, :]  # [T, half]
    c, s = torch.cos(ang)[None, :, None, :], torch.sin(ang)[None, :, None, :]
    x1, x2 = x[..., :half], x[..., half: 2 * half]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., 2 * half:]], dim=-1)


def ste_half(x: torch.Tensor) -> torch.Tensor:
    return x + (x.half().float() - x).detach()  # FP16 KV cache rounding, straight-through


def gated_delta_recurrent(q, k, v, glog, beta, state=None):
    """Sequential reference == shaders/gdn.metal gdn_recurrent_step. q,k [B,T,H,Dk] (already L2-normed/scaled), v [B,T,H,Dv],
    glog = log(decay) [B,T,H], beta [B,T,H]. Returns y [B,T,H,Dv]."""
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    S = q.new_zeros(B, H, Dk, Dv) if state is None else state
    ys = []
    for t in range(T):
        S = S * torch.exp(glog[:, t])[..., None, None]
        kv_mem = torch.einsum("bhkv,bhk->bhv", S, k[:, t])
        delta = (v[:, t] - kv_mem) * beta[:, t][..., None]
        S = S + torch.einsum("bhk,bhv->bhkv", k[:, t], delta)
        ys.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t]))
    return torch.stack(ys, 1)


def gated_delta_chunked(q, k, v, glog, beta, chunk: int = 64):
    """Differentiable chunkwise (WY) gated delta rule, mathematically identical to `gated_delta_recurrent` (fp32)."""
    B, T, H, Dk = q.shape
    Dv = v.shape[-1]
    q, k, v = (x.transpose(1, 2).to(torch.float32) for x in (q, k, v))  # [B,H,T,D]
    glog, beta = glog.transpose(1, 2).to(torch.float32), beta.transpose(1, 2).to(torch.float32)  # [B,H,T]
    pad = (-T) % chunk
    if pad:  # padded steps have beta=0, glog=0 => state untouched; their outputs are discarded
        q, k, v = F.pad(q, (0, 0, 0, pad)), F.pad(k, (0, 0, 0, pad)), F.pad(v, (0, 0, 0, pad))
        glog, beta = F.pad(glog, (0, pad)), F.pad(beta, (0, pad))
    N = (T + pad) // chunk
    q, k, v = (x.reshape(B, H, N, chunk, x.shape[-1]) for x in (q, k, v))
    beta = beta.reshape(B, H, N, chunk)
    gc = glog.reshape(B, H, N, chunk).cumsum(-1)
    dev = q.device
    tril = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=dev))
    strict = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=dev), diagonal=-1)
    decay = (gc[..., :, None] - gc[..., None, :]).masked_fill(~tril, float("-inf")).exp()  # exp(g_i - g_j), i >= j
    kb, vb = k * beta[..., None], v * beta[..., None]
    L = ((kb @ k.transpose(-1, -2)) * decay).masked_fill(~strict, 0.0)
    eye = torch.eye(chunk, dtype=torch.float32, device=dev)
    Tm = torch.linalg.solve_triangular(eye + L, eye.expand_as(L), upper=False)  # (I + L)^-1
    value = Tm @ vb
    kcd = Tm @ (kb * gc.exp()[..., None])
    attn_in = (q @ k.transpose(-1, -2)) * decay
    S = q.new_zeros(B, H, Dk, Dv)
    outs = []
    for i in range(N):
        v_new = value[:, :, i] - kcd[:, :, i] @ S
        o = (q[:, :, i] * gc[:, :, i, :, None].exp()) @ S + attn_in[:, :, i] @ v_new
        gl = gc[:, :, i, -1]
        S = S * gl.exp()[..., None, None] + (k[:, :, i] * (gl[..., None] - gc[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        outs.append(o)
    out = torch.stack(outs, 2).reshape(B, H, N * chunk, Dv)[:, :, :T]
    return out.transpose(1, 2)


class HyperConn(nn.Module):
    """4-stream hyper-connection front (shaders/hc_norm.metal; tools/mtp_distill/qwen4_mtp_torch.py:hc_front)."""

    def __init__(self, cfg: TrunkConfig, norm_w: torch.Tensor, down: PackedLinear, up: PackedLinear, inject: Optional[PackedLinear]):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("norm_w", norm_w.to(torch.float32).view(cfg.hc, cfg.hid), persistent=False)
        self.down, self.up, self.inject = down, up, inject

    def forward(self, x4: torch.Tensor):
        c = self.cfg
        normed = rms1p(x4, self.norm_w)
        nf = normed.reshape(*x4.shape[:-2], c.hyper)
        f32 = torch.float32
        act = F.silu(self.down(nf, f32) * 0.25)
        up = self.up(act, f32).view(*x4.shape[:-2], c.hc, c.hid)
        mixed = 0.25 * (torch.sigmoid(up) * normed).sum(-2)
        inj = 2.0 * torch.sigmoid(self.inject(nf, f32) * 0.25) if self.inject is not None else None
        return mixed, inj


class QsaIndexer(nn.Module):
    """Frozen Lightning Indexer (shaders/qsa.metal:108–398)."""

    def __init__(self, weight: PackedWeight | torch.Tensor, qn: torch.Tensor, kn: torch.Tensor):
        super().__init__()
        self.packed = weight if isinstance(weight, PackedWeight) else None
        self.register_buffer("weight", None if self.packed is not None else weight.detach(), persistent=False)
        self.register_buffer("qn", qn.detach().float().view(QSA_IDX_D), persistent=False)
        self.register_buffer("kn", kn.detach().float().view(QSA_IDX_D), persistent=False)
        self.register_buffer("inv_freq", rope_inv_freq(64, 1e7, "cpu"), persistent=False)

    @torch.no_grad()
    def forward(self, x, pos):
        B, T, _ = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            weight = self.packed.dequant(torch.float32) if self.packed is not None else self.weight.float()
            qk = F.linear(x.float(), weight).view(B, T, 5, QSA_IDX_D)
        iq = apply_rope(rms1p(qk[:, :, :4], self.qn), pos, self.inv_freq)
        nb = T // QSA_BLOCK
        # Metal stores both raw indexer K and the rotated pooled keys in FP16.
        raw = qk[:, :nb * QSA_BLOCK, 4].half().float().reshape(B, nb, QSA_BLOCK, QSA_IDX_D)
        pooled = (raw[:, :, 0] + raw[:, :, 1] + raw[:, :, 2] + raw[:, :, 3]) * 0.25
        bk = apply_rope(rms1p(pooled, self.kn).unsqueeze(2), pos[:nb * QSA_BLOCK:QSA_BLOCK], self.inv_freq)
        return iq, bk.squeeze(2).half().float()

    @staticmethod
    @torch.no_grad()
    def scores(iq, bk, pos):
        # [B, query chunk, 4, blocks]; ReLU before summing the index heads.
        with torch.autocast(device_type=iq.device.type, enabled=False):
            dots = iq.flatten(1, 2) @ bk.transpose(1, 2)
        scores = dots.unflatten(1, (iq.shape[1], 4)).relu().sum(2) * (1.0 / math.sqrt(QSA_IDX_D))
        blocks = torch.arange(bk.shape[1], device=pos.device)
        return scores.masked_fill(blocks >= ((pos + 1) // QSA_BLOCK)[:, None], -torch.inf)

    @staticmethod
    @torch.no_grad()
    def select(scores, top_k):
        # Called only for rows with > top_k complete blocks. Stable sorting fills
        # threshold ties by ascending block index, then emit in Metal's order:
        # above-threshold by index, followed by threshold ties by index.
        chosen = scores.argsort(dim=-1, descending=True, stable=True)[..., :top_k]
        vals = scores.gather(-1, chosen)
        nb = scores.shape[-1]
        return (chosen + (vals == vals[..., -1:]) * nb).sort(dim=-1).values % nb


class QsaAttn(nn.Module):
    def __init__(self, cfg, q: PackedLinear, k: PackedLinear, v: PackedLinear, o: PackedLinear, qn: torch.Tensor, kn: torch.Tensor,
                 indexer: Optional[QsaIndexer] = None):
        super().__init__()
        self.cfg = cfg
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = q, k, v, o
        self.register_buffer("qn", qn.to(torch.float32), persistent=False)
        self.register_buffer("kn", kn.to(torch.float32), persistent=False)
        self.register_buffer("inv_freq", rope_inv_freq(cfg.rope_dim, cfg.rope_base, "cpu"), persistent=False)
        self.indexer = indexer
        if cfg.qsa_top_k < 1:
            raise ValueError("qsa_top_k must be positive")

    def _dense(self, q, k, v):
        g = self.cfg.qsa_hq // self.cfg.qsa_hk
        kk = k.repeat_interleave(g, dim=2).transpose(1, 2)
        vv = v.repeat_interleave(g, dim=2).transpose(1, 2)
        return F.scaled_dot_product_attention(q.transpose(1, 2), kk, vv, is_causal=True,
                                              scale=1.0 / math.sqrt(self.cfg.qsa_d)).transpose(1, 2)

    def _attend_selected(self, q, k, v, blocks, pos):
        B, C, H, D = q.shape
        hk = k.shape[2]
        offsets = torch.arange(QSA_BLOCK, device=q.device)
        ids = (blocks[..., None] * QSA_BLOCK + offsets).flatten(-2)
        # On the fourth token of a block the tail is empty: the just-completed
        # block is eligible for selection, not forced into the attention set.
        tail_base = ((pos + 1) // QSA_BLOCK) * QSA_BLOCK
        tail = tail_base[:, None] + offsets[:QSA_BLOCK - 1]
        valid = tail <= pos[:, None]
        ids = torch.cat((ids, tail.masked_fill(~valid, 0).expand(B, -1, -1)), dim=-1)
        mask = F.pad(valid, (ids.shape[-1] - valid.shape[-1], 0), value=True)
        mask = mask.expand(B, -1, -1).reshape(B * C, 1, 1, -1)
        batch = torch.arange(B, device=q.device)[:, None, None]
        # Each token is one SDPA batch item. The G queries for a KV head are
        # SDPA's query-length axis, so gathered K/V need not be repeated for GQA.
        kk = k[batch, ids].flatten(0, 1).transpose(1, 2)
        vv = v[batch, ids].flatten(0, 1).transpose(1, 2)
        return F.scaled_dot_product_attention(q.reshape(B * C, hk, H // hk, D), kk, vv, attn_mask=mask,
                                              scale=1.0 / math.sqrt(D)).reshape(B, C, H, D)

    def _sparse(self, x, q, k, v, pos):
        top_k = self.cfg.qsa_top_k
        iq, bk = self.indexer(x, pos)
        # Rows with <= top_k complete blocks attend to the entire causal
        # prefix. Handle them in a single fused causal SDPA where available.
        prefix = (top_k + 1) * QSA_BLOCK - 1
        outs = [self._dense(q[:, :prefix], k[:, :prefix], v[:, :prefix])]
        for start in range(prefix, q.shape[1], QSA_QUERY_CHUNK):
            end = min(start + QSA_QUERY_CHUNK, q.shape[1])
            rows = pos[start:end]
            scores = self.indexer.scores(iq[:, start:end], bk[:, :end // QSA_BLOCK], rows)
            blocks = self.indexer.select(scores, top_k)
            args = (q[:, start:end], k, v, blocks, rows)
            # Even within an outer layer checkpoint, do not retain all the
            # gathered K/V or softmax activations for backward across chunks.
            if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
                out = checkpoint(self._attend_selected, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                out = self._attend_selected(*args)
            outs.append(out)
        return torch.cat(outs, dim=1)

    def forward(self, x: torch.Tensor, cd, use_sparse: bool = True) -> torch.Tensor:
        c = self.cfg
        B, T, _ = x.shape
        qg = self.q_proj(x, cd).view(B, T, c.qsa_hq, 2 * c.qsa_d)
        Q, gate = qg[..., : c.qsa_d], qg[..., c.qsa_d:]
        k = self.k_proj(x, cd).view(B, T, c.qsa_hk, c.qsa_d)
        v = self.v_proj(x, cd).view(B, T, c.qsa_hk, c.qsa_d)
        pos = torch.arange(T, device=x.device)
        Q = apply_rope(rms1p(Q, self.qn), pos, self.inv_freq)
        k = apply_rope(rms1p(k, self.kn), pos, self.inv_freq)
        k, v = ste_half(k).to(cd), ste_half(v).to(cd)
        Q = Q.to(cd)
        if use_sparse and self.indexer is not None and T // QSA_BLOCK > max(QSA_TOPK, c.qsa_top_k):
            o = self._sparse(x, Q, k, v, pos)
        else:
            o = self._dense(Q, k, v)
        o = o.to(torch.float32) * torch.sigmoid(gate)
        return self.o_proj(o.reshape(B, T, c.qsa_hq * c.qsa_d), cd)


class GdnAttn(nn.Module):
    def __init__(self, cfg, qkv: PackedLinear, z: PackedLinear, a: PackedLinear, b: PackedLinear, out: PackedLinear, conv_w, a_log, dt_bias, norm_w):
        super().__init__()
        self.cfg = cfg
        self.in_proj_qkv, self.in_proj_z, self.in_proj_a, self.in_proj_b, self.out_proj = qkv, z, a, b, out
        self.register_buffer("conv_w", conv_w.to(torch.float32).view(cfg.conv_dim, cfg.conv_k), persistent=False)
        self.register_buffer("a_log", a_log.to(torch.float32), persistent=False)
        self.register_buffer("dt_bias", dt_bias.to(torch.float32), persistent=False)
        self.register_buffer("norm_w", norm_w.to(torch.float32), persistent=False)
        self.use_recurrent = False  # tests / reference only

    def forward(self, x: torch.Tensor, cd) -> torch.Tensor:
        c = self.cfg
        B, T, _ = x.shape
        qkv = self.in_proj_qkv(x, cd)  # [B,T,conv_dim]
        z = self.in_proj_z(x, cd)
        f32 = torch.float32
        a, b = self.in_proj_a(x, f32), self.in_proj_b(x, f32)
        # causal depthwise conv1d (taps oldest..newest) + SiLU  (gdn_conv1d_silu_update, zero initial state)
        xc = F.pad(qkv.transpose(1, 2), (c.conv_k - 1, 0))
        conv = F.silu(F.conv1d(xc, self.conv_w[:, None, :], groups=c.conv_dim)).transpose(1, 2)
        nq = c.gdn_hk * c.gdn_dk
        q = conv[..., :nq].reshape(B, T, c.gdn_hk, c.gdn_dk)
        k = conv[..., nq: 2 * nq].reshape(B, T, c.gdn_hk, c.gdn_dk)
        v = conv[..., 2 * nq:].reshape(B, T, c.gdn_hv, c.gdn_dv)
        q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + EPS) * (1.0 / math.sqrt(c.gdn_dk))
        k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + EPS)
        rep = c.gdn_hv // c.gdn_hk  # value head hv uses key head hv >> 1
        q, k = q.repeat_interleave(rep, dim=2), k.repeat_interleave(rep, dim=2)
        glog = -torch.exp(self.a_log) * F.softplus(a + self.dt_bias)  # log of g = exp(-A * softplus(a + dt_bias))
        beta = torch.sigmoid(b)
        y = gated_delta_recurrent(q, k, v, glog, beta) if self.use_recurrent else gated_delta_chunked(q, k, v, glog, beta, c.chunk)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + EPS) * self.norm_w * torch.sigmoid(z.view(B, T, c.gdn_hv, c.gdn_dv))
        return self.out_proj(y.reshape(B, T, c.vdim), cd)


class MoeBlock(nn.Module):
    def __init__(self, cfg, gate_w, eg: PackedWeight, eu: PackedWeight, ed: PackedWeight, sg: PackedLinear, su: PackedLinear, sd: PackedLinear,
                 sgate: PackedLinear):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("gate_w", gate_w.to(torch.float32), persistent=False)
        self.eg, self.eu, self.ed = eg, eu, ed
        self.sg, self.su, self.sd, self.sgate = sg, su, sd, sgate

    def routed(self, x: torch.Tensor, cd) -> torch.Tensor:
        """x [n,H] fp32 -> [n,H]; grouped bmm over active experts (blocks of experts sorted by load, per-block padded capacity)."""
        c = self.cfg
        n, H = x.shape
        probs = torch.softmax(F.linear(x, self.gate_w), dim=-1)
        tw, ti = torch.topk(probs, c.topk, dim=-1)
        norm_k = getattr(c, "topk_norm_k", 0)
        if norm_k > 0 and norm_k < c.topk:
            tw = tw / tw[:, :norm_k].sum(-1, keepdim=True).clamp_min(1e-8)
        else:
            tw = tw / tw.sum(-1, keepdim=True).clamp_min(1e-8)
        e_flat = ti.reshape(-1)
        order = torch.argsort(e_flat, stable=True)
        e_sorted = e_flat[order]
        tok = order // c.topk
        w_sorted = tw.reshape(-1)[order]
        counts = torch.bincount(e_flat, minlength=c.n_experts)
        eperm = torch.argsort(counts, descending=True, stable=True)  # experts by load
        slot_of = torch.empty_like(eperm)
        slot_of[eperm] = torch.arange(c.n_experts, device=x.device)
        slot = slot_of[e_sorted]
        starts = torch.cumsum(counts, 0) - counts
        rank = torch.arange(e_sorted.numel(), device=x.device) - starts[e_sorted]
        counts_perm = counts[eperm].tolist()
        contrib = x.new_zeros(n * c.topk, H)
        xc = x.to(cd)
        for b0 in range(0, c.n_experts, c.expert_block):
            nb = min(c.expert_block, c.n_experts - b0)
            cap = max(counts_perm[b0: b0 + nb])
            if cap == 0:
                break  # sorted by load: all remaining experts are idle
            sel = ((slot >= b0) & (slot < b0 + nb)).nonzero(as_tuple=True)[0]
            loc, rk = slot[sel] - b0, rank[sel]
            xin = xc.new_zeros(nb, cap, H)
            xin[loc, rk] = xc[tok[sel]]
            ids = eperm[b0: b0 + nb]
            Wg = self.eg.dequant(cd, ids)
            h = F.silu(torch.bmm(xin, Wg.transpose(1, 2)))
            del Wg
            Wu = self.eu.dequant(cd, ids)
            h = h * torch.bmm(xin, Wu.transpose(1, 2))
            del Wu
            Wd = self.ed.dequant(cd, ids)
            y = torch.bmm(h, Wd.transpose(1, 2)).to(torch.float32)
            del Wd
            contrib[order[sel]] = y[loc, rk] * w_sorted[sel][:, None]
        return contrib.view(n, c.topk, H).sum(1)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, cd) -> torch.Tensor:
        B, T, H = x.shape
        flat = x.reshape(B * T, H)
        vi = valid.reshape(-1).nonzero(as_tuple=True)[0]
        xv = flat[vi]
        out_v = self.routed(xv, cd)
        sact = F.silu(self.sg(xv, cd)) * self.su(xv, cd)
        out_v = out_v + torch.sigmoid(self.sgate(xv, torch.float32)) * self.sd(sact, cd)
        out = flat.new_zeros(B * T, H)
        out[vi] = out_v
        return out.view(B, T, H)


class Block(nn.Module):
    def __init__(self, idx: int, kind: str, attn_hc, mlp_hc, attn, moe):
        super().__init__()
        self.idx, self.kind = idx, kind
        self.attn_hc, self.mlp_hc, self.attn, self.moe = attn_hc, mlp_hc, attn, moe
        self.cd = torch.bfloat16

    def forward(self, h4: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        mixed, inj = self.attn_hc(h4)
        h4 = h4 + self.attn(mixed, self.cd)[:, :, None, :] * inj[..., None]
        mixed, inj = self.mlp_hc(h4)
        return h4 + self.moe(mixed, valid, self.cd)[:, :, None, :] * inj[..., None]


class PleBlock(nn.Module):
    """Per-layer embedding gate + gated dilated conv (shaders/ple.metal ple_norm_gate + ple_dilated_conv_add), applied once after layer 0."""

    def __init__(self, cfg, key: PackedLinear, value: PackedLinear, nk, nq, nc, conv_w):
        super().__init__()
        self.cfg = cfg
        self.key, self.value = key, value
        for nm, t in (("nk", nk), ("nq", nq), ("nc", nc)):
            self.register_buffer(nm, t.to(torch.float32).view(cfg.hc, cfg.hid), persistent=False)
        self.register_buffer("conv_w", conv_w.to(torch.float32).view(cfg.hyper, cfg.conv_k), persistent=False)
        self.cd = torch.bfloat16

    def forward(self, h4: torch.Tensor, ple_emb: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        B, T = h4.shape[:2]
        keys = self.key(ple_emb, self.cd).view(B, T, c.hc, c.hid)
        vals = self.value(ple_emb, self.cd)  # [B,T,H]
        kn = rms1p(keys, self.nk)
        qn = rms1p(h4, self.nq)
        g = (kn * qn).sum(-1) / math.sqrt(c.hid)  # [B,T,hc]
        g_signed = torch.sign(g) * torch.sqrt(torch.clamp(g.abs(), min=1e-6))
        gv = torch.sigmoid(g_signed)[..., None] * vals[:, :, None, :]  # [B,T,hc,H]
        normed = (gv * torch.rsqrt(gv.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + self.nc)).reshape(B, T, c.hyper)
        d = c.ple_dilation
        pad = d * (c.conv_k - 1)
        xp = F.pad(normed.transpose(1, 2), (pad, 0))  # [B, hyper, T + pad]; zero initial conv state
        acc = sum(self.conv_w[:, tap][None, :, None] * xp[:, :, tap * d: tap * d + T] for tap in range(c.conv_k)).transpose(1, 2)
        po = gv.reshape(B, T, c.hyper) + F.silu(acc)
        return (h4.reshape(B, T, c.hyper) + po).view(B, T, c.hc, c.hid)


# ==============================================================================================================
# PLE n-gram table (src/ple_prefetch.mm:224-303): hash + 4-bit g32 row dequant, host side
# ==============================================================================================================
def ple_ngram_ids(tokens: np.ndarray, mult: np.ndarray, offsets: np.ndarray, sizes: np.ndarray, heads_per_ngram: int, eos: int,
                  hist=None) -> np.ndarray:
    """tokens [T] -> global row ids [T, heads] (int64). Exact port: EOS-segmented history, int64 wraparound multiply, floor-mod."""
    hist = (eos, eos) if hist is None else hist
    seq = np.concatenate([np.array(hist, dtype=np.int64), np.asarray(tokens, dtype=np.int64)])
    L = seq.shape[0]
    idx = np.arange(L, dtype=np.int64)
    last_eos = np.maximum.accumulate(np.where(seq == eos, idx, -1))
    seg_start = np.concatenate([[0], last_eos[:-1] + 1])
    pos_in_seg = idx - seg_start

    def shifted(sh):
        out = np.full(L, eos, dtype=np.int64)
        ok = (pos_in_seg >= sh) & (idx - sh >= 0)
        out[ok] = seq[idx[ok] - sh]
        return out

    with np.errstate(over="ignore"):
        m0 = shifted(0) * np.int64(mult[0])
        m1 = shifted(1) * np.int64(mult[1])
        m2 = shifted(2) * np.int64(mult[2])
    bi = m0 ^ m1
    tri = bi ^ m2
    heads = len(offsets)
    out = np.empty((L - 2, heads), dtype=np.int64)
    for h in range(heads):
        mixed = bi if h < heads_per_ngram else tri
        out[:, h] = np.mod(mixed[2:], np.int64(sizes[h])) + np.int64(offsets[h])
    return out


class PleTable:
    """Holds ONLY the packed rows needed by a known token corpus (gathered once from the mmap'd 128-shard table)."""

    def __init__(self, cfg: TrunkConfig, mult, offsets, sizes, weight_scale: float,
                 rows_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]):
        self.cfg, self.mult, self.offsets, self.sizes = cfg, np.asarray(mult), np.asarray(offsets), np.asarray(sizes)
        self.weight_scale = float(weight_scale)
        self.rows_fn = rows_fn
        self.uniq: Optional[np.ndarray] = None
        self.w = self.s = self.b = None  # torch cpu tensors once built

    def ids_for(self, tokens) -> np.ndarray:
        return ple_ngram_ids(np.asarray(tokens), self.mult, self.offsets, self.sizes, self.cfg.ple_heads_per_ngram, self.cfg.eos)

    def build_cache(self, sequences: Sequence[Sequence[int]], log=None) -> None:
        all_ids = np.unique(np.concatenate([self.ids_for(s).reshape(-1) for s in sequences]))
        if log:
            log(f"[ple] {len(all_ids)} unique n-gram rows for {len(sequences)} sequences")
        w, s, b = self.rows_fn(all_ids)
        self.uniq = all_ids
        self.w = torch.from_numpy(np.ascontiguousarray(w).view(np.int32).copy())
        self.s = torch.from_numpy(np.ascontiguousarray(s).view(np.int16).copy()).view(torch.bfloat16)
        self.b = torch.from_numpy(np.ascontiguousarray(b).view(np.int16).copy()).view(torch.bfloat16)

    def embed(self, seqs: Sequence[Sequence[int]], T: int, device) -> torch.Tensor:
        """-> [B,T,hid] fp32 (zero-padded) PLE input rows (weight_scale applied)."""
        c = self.cfg
        out = torch.zeros(len(seqs), T, c.hid, dtype=torch.float32, device=device)
        for i, s in enumerate(seqs):
            gid = self.ids_for(s)  # [t, heads]
            pos = np.searchsorted(self.uniq, gid.reshape(-1))
            assert np.all(self.uniq[pos] == gid.reshape(-1)), "PLE row missing from cache (build_cache on the full corpus first)"
            pos_t = torch.from_numpy(pos)
            words = self.w[pos_t].to(device)  # [t*heads, words]
            sc, bi = self.s[pos_t].to(device), self.b[pos_t].to(device)
            vals = dequant_packed(words, sc, bi, 4, c.ple_head_dim // sc.shape[-1], c.ple_head_dim, torch.float32) * self.weight_scale
            out[i, : len(s)] = vals.view(len(s), c.ple_heads * c.ple_head_dim)
        return out


def sharded_ple_rows(src: ShardedSource, prefix: str, n_shards: int = 128):
    """rows_fn over the real shards: gid -> (words uint32 [n,16], scales bf16bits [n,4], biases bf16bits [n,4])."""
    shapes, arrs = [], []
    for s in range(n_shards):
        base = f"{prefix}ngram_embedding.shards.{s}"
        shapes.append(src.file(base + ".weight").header[base + ".weight"]["shape"][0])
    offs = np.concatenate([[0], np.cumsum(shapes)])

    def rows_fn(gids: np.ndarray):
        n = len(gids)
        wd, sd, bd = np.empty((n, 16), np.uint32), np.empty((n, 4), np.uint16), np.empty((n, 4), np.uint16)
        shard = np.searchsorted(offs, gids, side="right") - 1
        for s in np.unique(shard):
            m = np.nonzero(shard == s)[0]
            local = gids[m] - offs[s]
            base = f"{prefix}ngram_embedding.shards.{int(s)}"
            wd[m] = src.np(base + ".weight")[2][local]
            sd[m] = src.np(base + ".scales")[2][local]
            bd[m] = src.np(base + ".biases")[2][local]
        return wd, sd, bd

    return rows_fn


# ==============================================================================================================
# the model
# ==============================================================================================================
class Qwen4CudaTrunk(nn.Module):
    def __init__(self, cfg: TrunkConfig, embed: PackedWeight, layers: List[Block], ple: PleBlock, mixer: HyperConn, lm_head: PackedLinear):
        super().__init__()
        self.cfg = cfg
        self.embed = embed
        self.layers = nn.ModuleList(layers)
        self.ple = ple
        self.mixer = mixer
        self.lm_head = lm_head
        self.grad_checkpoint = True
        self.compute_dtype = torch.bfloat16
        self.lora_index: Dict[str, Tuple[int, str, LoraAdapter]] = {}

    # ---- LoRA -----------------------------------------------------------------------------------------------
    def attach_lora(self, seed: int = 0) -> int:
        """Option-B adapters: QSA {q,k,v,o}_proj + GDN {in_proj_qkv,out_proj}; in_proj_z is deliberately excluded (composes with #4)."""
        c = self.cfg
        gen = torch.Generator().manual_seed(seed)
        self.lora_index = {}
        for blk in self.layers:
            if blk.kind == "qsa":
                targets = [("self_attn", "q_proj", blk.attn.q_proj), ("self_attn", "k_proj", blk.attn.k_proj),
                           ("self_attn", "v_proj", blk.attn.v_proj), ("self_attn", "o_proj", blk.attn.o_proj)]
            else:
                targets = [("linear_attn", "in_proj_qkv", blk.attn.in_proj_qkv), ("linear_attn", "out_proj", blk.attn.out_proj)]
            for grp, proj, lin in targets:
                dev = lin.pw.w.device
                lin.lora = LoraAdapter(lin.K, lin.N, c.lora_rank, c.lora_scale, c.lora_init_std, gen).to(dev)
                self.lora_index[f"{LORA_PREFIX}{blk.idx}.{grp}.{proj}"] = (blk.idx, proj, lin.lora)
        return len(self.lora_index)

    def lora_parameters(self) -> List[nn.Parameter]:
        return [p for _, _, a in self.lora_index.values() for p in (a.A, a.B)]

    def lora_state(self) -> Dict[str, torch.Tensor]:
        return {f"{k}.{n}": getattr(a, n).detach().cpu().clone() for k, (_, _, a) in self.lora_index.items() for n in ("A", "B")}

    def load_lora_state(self, st: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for k, (_, _, a) in self.lora_index.items():
                a.A.copy_(st[f"{k}.A"])
                a.B.copy_(st[f"{k}.B"])

    def set_lora_enabled(self, on: bool) -> None:
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, PackedLinear):
                    m.lora_enabled = on

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.lora_parameters())

    def set_compute_dtype(self, dt: torch.dtype) -> None:
        self.compute_dtype = dt
        self.ple.cd = dt
        for blk in self.layers:
            blk.cd = dt

    def frozen_bytes(self) -> int:
        tot = 0
        for m in self.modules():
            if isinstance(m, PackedWeight):
                tot += m.nbytes()
        return tot

    # ---- forward --------------------------------------------------------------------------------------------
    def forward_hidden(self, ids: torch.Tensor, lengths: torch.Tensor, ple_emb: torch.Tensor, collect: Optional[list] = None) -> torch.Tensor:
        """ids [B,T] (right padded), lengths [B], ple_emb [B,T,hid] -> final mixed hidden [B,T,hid] fp32 (pre lm_head).
        `collect` (parity/debug): appended with the last real row of the 4-stream hidden after every block ([B, hyper])."""
        c = self.cfg
        B, T = ids.shape
        valid = torch.arange(T, device=ids.device)[None, :] < lengths[:, None]
        h = self.embed.dequant_rows(ids, torch.float32)
        h4 = h[:, :, None, :].expand(B, T, c.hc, c.hid).contiguous()
        use_ckpt = self.grad_checkpoint and torch.is_grad_enabled()
        for blk in self.layers:
            if blk.idx == c.ple_layer:
                h4 = checkpoint(self.ple, h4, ple_emb, use_reentrant=False) if use_ckpt else self.ple(h4, ple_emb)
            h4 = checkpoint(blk, h4, valid, use_reentrant=False) if use_ckpt else blk(h4, valid)
            if collect is not None:
                collect.append(h4[torch.arange(B, device=ids.device), lengths - 1].detach().reshape(B, -1))
        mixed, _ = self.mixer(h4)
        return mixed

    def head_weight(self, block: int = 32768) -> torch.Tensor:
        """Dequantised lm_head [V, hid] in compute dtype (built in row blocks to bound the transient fp32 temporaries)."""
        pw = self.lm_head.pw
        out = torch.empty(pw.N, pw.K, dtype=self.compute_dtype, device=pw.w.device)
        for a in range(0, pw.N, block):
            z = min(pw.N, a + block)
            out[a:z] = dequant_packed(pw.w[a:z], pw.s[a:z], pw.b[a:z], pw.bits, pw.gs, pw.K, self.compute_dtype)
        return out

    def logits(self, rows: torch.Tensor, W: Optional[torch.Tensor] = None) -> torch.Tensor:
        W = self.head_weight() if W is None else W
        return (rows.to(W.dtype) @ W.t()).to(torch.float32)


# ==============================================================================================================
# builder from a tensor source (real shards or synthetic dict)
# ==============================================================================================================
def _bf(src, name):
    return src.get(name).to(torch.float32)


def _plin(src, prefix, K, name) -> PackedLinear:
    return PackedLinear(PackedWeight.load(src, prefix, K), name)


def _load_qsa_indexer(src: TensorSource, prefix: str, hid: int) -> Optional[QsaIndexer]:
    proj = prefix + ".index_qk_proj"
    wn, qn, kn = proj + ".weight", prefix + ".q_layernorm.weight", prefix + ".k_layernorm.weight"
    if not all(src.has(n) for n in (wn, qn, kn)):
        return None
    weight = src.get(wn)
    if weight.dtype == torch.int32:
        weight = PackedWeight(weight, src.get(proj + ".scales"), src.get(proj + ".biases"), hid)
        valid = weight.w.ndim == 2 and weight.N == 5 * QSA_IDX_D
    else:
        valid = weight.dtype == torch.bfloat16 and weight.shape == (5 * QSA_IDX_D, hid)
    if not valid:
        raise ValueError(f"{wn}: expected packed or BF16 projection of shape ({5 * QSA_IDX_D}, {hid})")
    return QsaIndexer(weight, src.get(qn), src.get(kn))


def _hc(src, cfg, prefix, inject: bool, name) -> HyperConn:
    down = _plin(src, prefix + ".input_mix_weight_down", cfg.hyper, name + ".down")
    up = _plin(src, prefix + ".input_mix_weight_up", cfg.hc_lowrank, name + ".up")
    inj = _plin(src, prefix + ".block_inject_weight", cfg.hyper, name + ".inject") if inject else None
    return HyperConn(cfg, _bf(src, prefix + ".hc_norm.weight"), down, up, inj)


# L4 (22 GiB) policy: layers < 22 keep routed-expert packed tensors on GPU (~12 GiB), layers >= 22 stay pinned on CPU.
LOW_VRAM_OFFLOAD_FROM = 34


def build_trunk(src: TensorSource, cfg: TrunkConfig, device="cpu", with_lora: bool = True, lora_seed: int = 0, log=None) -> Qwen4CudaTrunk:
    dev = torch.device(device)
    low_vram = (dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory < 32 * 2**30)
    layers: List[Block] = []
    for l, kind in enumerate(cfg.layer_types):
        pre = f"{LM}layers.{l}"
        attn_hc = _hc(src, cfg, pre + ".attn_hyper_connection", True, f"l{l}.attn_hc")
        mlp_hc = _hc(src, cfg, pre + ".mlp_hyper_connection", True, f"l{l}.mlp_hc")
        if kind == "qsa":
            a = pre + ".self_attn"
            attn = QsaAttn(cfg, _plin(src, a + ".q_proj", cfg.hid, f"l{l}.q"), _plin(src, a + ".k_proj", cfg.hid, f"l{l}.k"),
                           _plin(src, a + ".v_proj", cfg.hid, f"l{l}.v"), _plin(src, a + ".o_proj", cfg.qsa_hq * cfg.qsa_d, f"l{l}.o"),
                           _bf(src, a + ".q_norm.weight"), _bf(src, a + ".k_norm.weight"),
                           indexer=_load_qsa_indexer(src, a + ".indexer", cfg.hid))
        else:
            a = pre + ".linear_attn"
            attn = GdnAttn(cfg, _plin(src, a + ".in_proj_qkv", cfg.hid, f"l{l}.qkv"), _plin(src, a + ".in_proj_z", cfg.hid, f"l{l}.z"),
                           _plin(src, a + ".in_proj_a", cfg.hid, f"l{l}.a"), _plin(src, a + ".in_proj_b", cfg.hid, f"l{l}.b"),
                           _plin(src, a + ".out_proj", cfg.vdim, f"l{l}.out"), _bf(src, a + ".conv1d.weight"), _bf(src, a + ".A_log"),
                           _bf(src, a + ".dt_bias"), _bf(src, a + ".norm.weight"))
        m = pre + ".mlp"
        inter_k = cfg.hid
        moe = MoeBlock(cfg, _bf(src, m + ".gate.weight"), PackedWeight.load(src, m + ".switch_mlp.gate_proj", inter_k),
                       PackedWeight.load(src, m + ".switch_mlp.up_proj", inter_k),
                       PackedWeight.load(src, m + ".switch_mlp.down_proj", cfg.moe_inter),
                       _plin(src, m + ".shared_expert.gate_proj", cfg.hid, f"l{l}.sg"), _plin(src, m + ".shared_expert.up_proj", cfg.hid, f"l{l}.su"),
                       _plin(src, m + ".shared_expert.down_proj", cfg.moe_inter, f"l{l}.sd"),
                       _plin(src, m + ".shared_expert_gate", cfg.hid, f"l{l}.sgate"))
        blk = Block(l, kind, attn_hc, mlp_hc, attn, moe).to(dev)
        if low_vram and l >= LOW_VRAM_OFFLOAD_FROM:
            # Keep routed MoE packed tensors on CPU for upper layers so total GPU VRAM fits comfortably in 22 GiB L4.
            for pw in (blk.moe.eg, blk.moe.eu, blk.moe.ed):
                pw.to("cpu")
                if torch.cuda.is_available():
                    pw.w = pw.w.pin_memory()
                    pw.s = pw.s.pin_memory()
                    pw.b = pw.b.pin_memory()
        layers.append(blk)
        if log and (l % 10 == 9 or l == len(cfg.layer_types) - 1):
            log(f"[load] layer {l} done")
    pp = f"{LM}layers.{cfg.ple_layer}.ple."
    ple = PleBlock(cfg, _plin(src, pp + "key_proj", cfg.hid, "ple.key"), _plin(src, pp + "value_proj", cfg.hid, "ple.value"),
                   _bf(src, pp + "norm_key.weight"), _bf(src, pp + "norm_query.weight"), _bf(src, pp + "norm_conv.weight"),
                   _bf(src, pp + "conv1d.weight")).to(dev)
    mixer = _hc(src, cfg, f"{LM}hyper_connection_mixer", False, "mixer").to(dev)
    embed = PackedWeight.load(src, f"{LM}embed_tokens", cfg.hid).to(dev)
    lm_head = _plin(src, "language_model.lm_head", cfg.hid, "lm_head").to(dev)
    model = Qwen4CudaTrunk(cfg, embed, layers, ple, mixer, lm_head)
    for p in model.parameters():
        p.requires_grad_(False)
    if with_lora:
        model.attach_lora(lora_seed)
        for p in model.lora_parameters():
            p.requires_grad_(True)
    return model


def load_ple_table(src: ShardedSource, cfg: TrunkConfig) -> PleTable:
    pre = f"{LM}layers.{cfg.ple_layer}.ple.ple_embedding."
    mult = src.get(pre + "layer_multipliers").numpy()
    offsets = src.get(pre + "ngram_heads_offsets").numpy()
    sizes = src.get(pre + "ngram_heads_vocab_sizes").numpy()
    ws = float(src.get(pre + "ngram_embedding.weight_scale").to(torch.float32).reshape(-1)[0])
    return PleTable(cfg, mult, offsets, sizes, ws, sharded_ple_rows(src, pre))


# ==============================================================================================================
# engine LoRA export + validation (src/engine.mm:812-892)
# ==============================================================================================================
def export_engine_lora(model: Qwen4CudaTrunk, path) -> int:
    """Write the unmerged FP16 adapter the Metal engine loads: <prefix>.lora_a F16 [r,K], .lora_b F16 [N,r], lora_meta.scale F32 [1]."""
    tensors: Dict[str, Tuple[str, Tuple[int, ...], np.ndarray]] = {}
    scale = None
    for key, (_, _, ad) in sorted(model.lora_index.items()):
        a = ad.A.detach().to(torch.float32).cpu().numpy().astype(np.float16)
        b = ad.B.detach().to(torch.float32).cpu().numpy().astype(np.float16)
        tensors[key + ".lora_a"] = ("F16", a.shape, a)
        tensors[key + ".lora_b"] = ("F16", b.shape, b)
        if scale is None:
            scale = ad.scale
        elif abs(scale - ad.scale) > 0:
            raise ValueError("engine supports one global lora scale")
    tensors["lora_meta.scale"] = ("F32", (1,), np.array([1.0 if scale is None else scale], dtype=np.float32))
    st_write(path, tensors, metadata={"format": "pt", "producer": "counterfactual_lora"})
    return len(tensors)


def validate_engine_lora(path, cfg: TrunkConfig) -> dict:
    """Re-implementation of Qwen4Engine::Impl::load_lora's checks. Raises ValueError on any contract violation."""
    f = StFile(path)
    names = set(f.names())
    dims = {"q_proj": (cfg.hid, cfg.qsa_hq * cfg.qsa_d * 2), "k_proj": (cfg.hid, cfg.qsa_hk * cfg.qsa_d), "v_proj": (cfg.hid, cfg.qsa_hk * cfg.qsa_d),
            "o_proj": (cfg.qsa_hq * cfg.qsa_d, cfg.hid), "in_proj_qkv": (cfg.hid, cfg.conv_dim), "in_proj_z": (cfg.hid, cfg.vdim),
            "out_proj": (cfg.vdim, cfg.hid)}
    if "lora_meta.scale" in names:
        h = f.header["lora_meta.scale"]
        if h["dtype"] != "F32" or h["data_offsets"][1] - h["data_offsets"][0] != 4:
            raise ValueError("lora_meta.scale must be F32 [1]")
        if not math.isfinite(float(f.np("lora_meta.scale")[2][0])):
            raise ValueError("lora_meta.scale must be finite")
    bound, used = 0, {"lora_meta.scale"} & names
    for l, kind in enumerate(cfg.layer_types):
        grp = "self_attn" if kind == "qsa" else "linear_attn"
        projs = ["q_proj", "k_proj", "v_proj", "o_proj"] if kind == "qsa" else ["in_proj_qkv", "in_proj_z", "out_proj"]
        for p in projs:
            pre = f"{LORA_PREFIX}{l}.{grp}.{p}"
            ta, tb = pre + ".lora_a", pre + ".lora_b"
            if (ta in names) != (tb in names):
                raise ValueError(f"{pre}: lora_a/lora_b must both be present")
            if ta not in names:
                continue
            K, N = dims[p]
            ha, hb = f.header[ta], f.header[tb]
            if ha["dtype"] != "F16" or hb["dtype"] != "F16":
                raise ValueError(f"{pre}: lora_a/lora_b must be F16")
            if len(ha["shape"]) != 2 or len(hb["shape"]) != 2:
                raise ValueError(f"{pre}: rank-2 required")
            r = ha["shape"][0]
            if not 1 <= r <= 64 or ha["shape"][1] != K or hb["shape"] != [N, r] or K % 4:
                raise ValueError(f"{pre}: bad shape a={ha['shape']} b={hb['shape']} expected [r,{K}] / [{N},r]")
            if ha["data_offsets"][1] - ha["data_offsets"][0] != r * K * 2 or hb["data_offsets"][1] - hb["data_offsets"][0] != N * r * 2:
                raise ValueError(f"{pre}: byte size mismatch")
            bound += 1
            used |= {ta, tb}
    stray = names - used
    if stray:
        raise ValueError(f"unrecognised tensors in adapter: {sorted(stray)[:5]}")
    if bound == 0:
        raise ValueError("no recognised adapters")
    return {"modules": bound, "tensors": len(names)}


def expected_lora_trainable_params(cfg: TrunkConfig) -> int:
    n = 0
    for kind in cfg.layer_types:
        dims = ([(cfg.hid, cfg.qsa_hq * cfg.qsa_d * 2), (cfg.hid, cfg.qsa_hk * cfg.qsa_d), (cfg.hid, cfg.qsa_hk * cfg.qsa_d),
                 (cfg.qsa_hq * cfg.qsa_d, cfg.hid)] if kind == "qsa" else [(cfg.hid, cfg.conv_dim), (cfg.vdim, cfg.hid)])
        n += sum(cfg.lora_rank * (K + N) for K, N in dims)
    return n
