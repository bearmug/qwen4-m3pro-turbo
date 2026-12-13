#!/usr/bin/env python3
"""Exact PyTorch replica of qwen4-m3pro-turbo's single-layer MtpHead (src/mtp.mm) + MLX affine codec + binary readers.

Every math detail below is transcribed from the engine sources (not from the HF reference):

  src/mtp.mm  encode_step():
     emb      = embed_tokens[tok]                                   (q8/g64 dequant, [R,2048])
     e_norm   = mtp_rmsnorm_1p(emb,  pre_fc_norm_embedding)         (ple.metal: x*rsqrt(mean(x^2)+1e-6)*(1+w), D=2048)
     h_norm   = mtp_rmsnorm_1p(h_in, pre_fc_norm_hidden)            (UNGROUPED: one norm over the whole 8192 row!)
     proj_hid = fc_hidden(h_norm.view(R*4, 2048))                   (per-stream rows)
     hyper    = fc_embedding(e_norm)[:,None,:] + proj_hid.view(R,4,2048)   (mtp_fuse_add)
     attn: mixed,inj = HC(hyper) ; branch = QSA(mixed) ; hyper_b = hyper + branch*inj           (hc_apply_write)
     mlp : mixed,inj = HC(hyper_b); branch = MoE(mixed) ; h_out   = hyper_b + branch*inj
     logits = mixer-HC(h_out) @ draft_lm_head^T      (mixer: no inject, no write; lm_head = q6->q4/g64 requantized shortlist)
  shaders/hc_norm.metal: normed = per-stream RMSNorm(1+w, eps 1e-6, group 2048); act = silu(0.25*(normed@down^T));
     inj = 2*sigmoid(0.25*(normed@inject^T)); mixed = 0.25*sum_s sigmoid((act@up^T)_s)*normed_s
  shaders/qsa.metal: q_proj -> [16,512] = Q|gate ; RMSNorm(1+w) on Q,K (256, eps 1e-6) ; partial RoPE on first 64 dims
     (rotate-half d<->d+32, inv_freq[j]=1e7^(-2j/64)) ; K/V cached in FP16 ; scale 1/16 ; GQA hk=hq>>3 ; out*sigmoid(gate)
  shaders/moe.metal: softmax over ALL 256 router logits, top-8, renormalise by the sum of the 8 ; routed experts
     silu(gate x)*up -> down (q4/g64) ; shared expert silu(g)*u -> down (q8/g128) scaled by sigmoid(x . shared_expert_gate)
  mtp_verify.metal sample_top32_gpu: temp, top_k (lane<top_k), top_p rule (drop lane>0 with prev_cum >= top_p).
"""

from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HID = 2048
HYPER = 8192
QSA_HQ = 16
QSA_D = 256
EPS = 1e-6
REMAP_CUT = 98304
SPECIAL_BASE = 248044
VOCAB = 248320
DRAFT_N = REMAP_CUT + (VOCAB - SPECIAL_BASE)  # 98,580

# --------------------------------------------------------------------------------------------------------------
# safetensors (read-only, bf16-safe: raw bytes only)
# --------------------------------------------------------------------------------------------------------------
_ST_DT = {"U32": np.uint32, "BF16": np.uint16, "F32": np.float32, "F16": np.float16, "I32": np.int32, "U8": np.uint8}


class StFile:
    def __init__(self, path: Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.base = 8 + n
        self.mm = np.memmap(self.path, mode="r", dtype=np.uint8)

    def names(self) -> List[str]:
        return [k for k in self.header if k != "__metadata__"]

    def get(self, name: str) -> Tuple[str, Tuple[int, ...], np.ndarray]:
        info = self.header[name]
        s, e = info["data_offsets"]
        raw = self.mm[self.base + s : self.base + e]
        arr = np.frombuffer(raw, dtype=_ST_DT[info["dtype"]]).reshape(info["shape"])
        return info["dtype"], tuple(info["shape"]), arr


class StModel:
    """Sharded model directory (model.safetensors.index.json) opened read-only."""

    def __init__(self, model_dir: Path):
        self.dir = Path(model_dir)
        idx = json.loads((self.dir / "model.safetensors.index.json").read_text())
        self.weight_map: Dict[str, str] = idx["weight_map"]
        self._files: Dict[str, StFile] = {}

    def get(self, name: str):
        fn = self.weight_map[name]
        if fn not in self._files:
            self._files[fn] = StFile(self.dir / fn)
        return self._files[fn].get(name)


def st_write(path: Path, tensors: Dict[str, Tuple[str, Tuple[int, ...], np.ndarray]], metadata: Optional[dict] = None):
    """Write safetensors from {name: (dtype_str, shape, ndarray-with-matching-itemsize)}; deterministic name order."""
    header: dict = {}
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    off = 0
    blobs = []
    for name in sorted(tensors):
        dt, shape, arr = tensors[name]
        data = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


# --------------------------------------------------------------------------------------------------------------
# bf16 + MLX affine codec (bit-packing is one LSB-first little-endian bitstream per row; valid for 3/4/5/6/8 bits)
# --------------------------------------------------------------------------------------------------------------
def bf16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bits(f: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even (matches float_to_bf16_rn in qmm_common.h)."""
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    return ((u + np.uint32(0x7FFF) + lsb) >> 16).astype(np.uint16)


def bf16_round_t(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def unpack_bits_np(w_u32: np.ndarray, bits: int, K: int) -> np.ndarray:
    """uint32 [N, K*bits/32] -> integer codes [N, K] (uint8)."""
    N = w_u32.shape[0]
    b = np.ascontiguousarray(w_u32).view(np.uint8).reshape(N, -1)
    if bits == 8:
        return b[:, :K]
    if bits == 4:
        out = np.empty((N, K), np.uint8)
        out[:, 0::2] = b & 0xF
        out[:, 1::2] = b >> 4
        return out
    stream = np.unpackbits(b, axis=1, bitorder="little")[:, : K * bits].reshape(N, K, bits)
    return (stream.astype(np.uint16) << np.arange(bits, dtype=np.uint16)).sum(-1).astype(np.uint8)


def pack_bits_np(q: np.ndarray, bits: int) -> np.ndarray:
    """Integer codes [N, K] -> uint32 [N, K*bits/32] (LSB-first)."""
    N, K = q.shape
    assert (K * bits) % 32 == 0
    q = q.astype(np.uint8)
    if bits == 8:
        b = q
    elif bits == 4:
        b = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    else:
        stream = ((q[:, :, None] >> np.arange(bits, dtype=np.uint8)) & 1).astype(np.uint8).reshape(N, K * bits)
        b = np.packbits(stream, axis=1, bitorder="little")
    return np.ascontiguousarray(b).view(np.uint32).reshape(N, K * bits // 32)


def _as_f32_t(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(torch.float32)
    x = np.asarray(x)
    if x.dtype == np.uint16:  # raw bf16 bits
        x = bf16_bits_to_f32(x)
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


def dequantize_mlx_affine(w_q, scales, biases, bits: int, group_size: int, K: Optional[int] = None, device=None) -> torch.Tensor:
    """w = q * scale + bias per group. w_q: uint32 [N, K*bits/32] (numpy); scales/biases: [N, K/gs] (bf16 tensor/uint16 bits/float)."""
    w_q = np.asarray(w_q)
    N = w_q.shape[0]
    if K is None:
        K = w_q.shape[1] * 32 // bits
    q = torch.from_numpy(unpack_bits_np(w_q, bits, K).copy())
    s, b = _as_f32_t(scales), _as_f32_t(biases)
    if device is not None:
        q, s, b = q.to(device), s.to(device), b.to(device)
    g = q.to(torch.float32).view(N, K // group_size, group_size)
    return (g * s[:, :, None] + b[:, :, None]).view(N, K)


def quantize_torch(w: torch.Tensor, bits: int, group_size: int, round_scales: bool = True):
    """Returns (codes [N,K] float, scales [N,K/gs] f32, biases f32). b=min, s=(max-min)/(2^bits-1) (s=1 if flat),
    scale/bias rounded to bf16 FIRST and codes computed against the rounded values (this is what the GEMV dequantizes with)."""
    w = w.to(torch.float32)
    N, K = w.shape
    g = w.view(N, K // group_size, group_size)
    levels = float((1 << bits) - 1)
    mn, mxv = g.amin(-1), g.amax(-1)
    s = (mxv - mn) / levels
    s = torch.where(mxv == mn, torch.ones_like(s), s)
    b = mn
    if round_scales:
        s, b = bf16_round_t(s), bf16_round_t(b)
        s = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.round((g - b[:, :, None]) / s[:, :, None]).clamp(0, levels)
    return q.view(N, K), s, b


def quantize_mlx_affine(w, bits: int, group_size: int, round_scales: bool = True):
    """-> (w_q uint32 numpy [N, K*bits/32], scales bf16 tensor [N,K/gs], biases bf16 tensor)."""
    w = torch.as_tensor(w, dtype=torch.float32)
    q, s, b = quantize_torch(w, bits, group_size, round_scales)
    wq = pack_bits_np(q.to(torch.uint8).cpu().numpy(), bits)
    return wq, s.to(torch.bfloat16).cpu(), b.to(torch.bfloat16).cpu()


def fake_quant(w: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    """Straight-through quantize->dequantize with min-max affine codec."""
    q, s, b = quantize_torch(w.detach(), bits, group_size)
    N, K = w.shape
    dq = (q.view(N, K // group_size, group_size) * s[:, :, None] + b[:, :, None]).view(N, K)
    return w + (dq - w).detach()


def quantize_with_sb(w: torch.Tensor, s: torch.Tensor, b: torch.Tensor, bits: int, group_size: int):
    """Quantize w [N, K] against explicit per-group scales s, biases b [N, K/gs] (rounded to BF16 first).
    Preserves exact original oq3e/clipped affine grids (including negative scales & qmax < levels) with 0 error at Step 0."""
    N, K = w.shape
    levels = float((1 << bits) - 1)
    s_q = bf16_round_t(s.to(torch.float32))
    s_q = torch.where(s_q.abs() < 1e-7, torch.where(s >= 0, torch.full_like(s_q, 1e-7), torch.full_like(s_q, -1e-7)), s_q)
    b_q = bf16_round_t(b.to(torch.float32))
    g = w.to(torch.float32).view(N, K // group_size, group_size)
    q = torch.round((g - b_q[:, :, None]) / s_q[:, :, None]).clamp(0.0, levels)
    return q.view(N, K), s_q, b_q


def fake_quant_sb(w: torch.Tensor, s: torch.Tensor, b: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    """LSQ+ style STE quantize->dequantize using learnable (w, s, b) initialized from exact original scales/biases."""
    N, K = w.shape
    levels = float((1 << bits) - 1)
    s_q = bf16_round_t(s.detach().to(torch.float32))
    s_q = torch.where(s_q.abs() < 1e-7, torch.where(s.detach() >= 0, torch.full_like(s_q, 1e-7), torch.full_like(s_q, -1e-7)), s_q)
    b_q = bf16_round_t(b.detach().to(torch.float32))
    s_ste = s + (s_q - s).detach()
    b_ste = b + (b_q - b).detach()
    g = w.view(N, K // group_size, group_size)
    q_c = ((g - b_q[:, :, None]) / s_q[:, :, None]).clamp(0.0, levels)
    q_int = torch.round(q_c)
    q_ste = q_int + (q_c - q_c.detach())
    return (q_ste * s_ste[:, :, None] + b_ste[:, :, None]).view(N, K)


def requant_lm_q6_to_q4_np(w_u32, scales_bits, biases_bits, rows: np.ndarray, K: int = HID):
    """Bit-exact numpy replica of requant_lm_q6_to_q4 (mtp_verify.metal) for the given source rows.
    Returns dst_w uint32 [n, K/8], dst_s/dst_b uint16 bf16 bits [n, K/64]."""
    s = bf16_bits_to_f32(scales_bits[rows])
    b = bf16_bits_to_f32(biases_bits[rows])
    q = unpack_bits_np(w_u32[rows], 6, K)
    n = len(rows)
    v = (q.astype(np.float32).reshape(n, K // 64, 64) * s[:, :, None] + b[:, :, None]).astype(np.float32)
    wmin, wmax = v.min(-1), v.max(-1)
    scale = ((wmax - wmin) / np.float32(15.0)).astype(np.float32)
    sc_bf, bi_bf = f32_to_bf16_bits(scale), f32_to_bf16_bits(wmin)
    q_sc, q_mn = bf16_bits_to_f32(sc_bf), bf16_bits_to_f32(bi_bf)
    with np.errstate(divide="ignore"):
        inv = np.where(q_sc > 0, np.float32(1.0) / q_sc, np.float32(0.0)).astype(np.float32)
    qi = np.clip(np.rint((v - q_mn[:, :, None]) * inv[:, :, None]), 0, 15).astype(np.uint8).reshape(n, K)
    return pack_bits_np(qi, 4), sc_bf, bi_bf


def draft_row_to_vocab(rows):
    rows = np.asarray(rows)
    return np.where(rows >= REMAP_CUT, rows - REMAP_CUT + SPECIAL_BASE, rows)


def vocab_to_draft_row(ids):
    ids = np.asarray(ids)
    out = np.where(ids < REMAP_CUT, ids, np.where(ids >= SPECIAL_BASE, ids - SPECIAL_BASE + REMAP_CUT, -1))
    return np.where((ids >= 0) & (ids < VOCAB), out, -1)


# --------------------------------------------------------------------------------------------------------------
# Pack (extracted tensors) and tensor spec table
# --------------------------------------------------------------------------------------------------------------
L0 = "mtp.layers.0."


def _hc_specs(prefix: str, inject: bool):
    sp = {
        prefix + ".hc_norm.weight": ("bf", HYPER),
        prefix + ".input_mix_weight_down": ("q", HYPER, 256),
        prefix + ".input_mix_weight_up": ("q", 256, HYPER),
    }
    if inject:
        sp[prefix + ".block_inject_weight"] = ("q", HYPER, 4)
    return sp


def trainable_specs() -> Dict[str, tuple]:
    """name -> ('bf', n) for bf16 vectors / matrices or ('q', K, N) for quantized projections (the ~25 MB dense set)."""
    sp: Dict[str, tuple] = {
        "mtp.pre_fc_norm_embedding.weight": ("bf", HID),
        "mtp.pre_fc_norm_hidden.weight": ("bf", HYPER),
        "mtp.fc_embedding": ("q", HID, HID),
        "mtp.fc_hidden": ("q", HID, HID),
        L0 + "self_attn.q_proj": ("q", HID, QSA_HQ * QSA_D * 2),
        L0 + "self_attn.k_proj": ("q", HID, 2 * QSA_D),
        L0 + "self_attn.v_proj": ("q", HID, 2 * QSA_D),
        L0 + "self_attn.o_proj": ("q", QSA_HQ * QSA_D, HID),
        L0 + "self_attn.q_norm.weight": ("bf", QSA_D),
        L0 + "self_attn.k_norm.weight": ("bf", QSA_D),
        L0 + "mlp.gate.weight": ("bf", None),  # [E, 2048]
        L0 + "mlp.shared_expert.gate_proj": ("q", HID, 512),
        L0 + "mlp.shared_expert.up_proj": ("q", HID, 512),
        L0 + "mlp.shared_expert.down_proj": ("q", 512, HID),
        L0 + "mlp.shared_expert_gate": ("q", HID, 1),
    }
    sp.update(_hc_specs(L0 + "attn_hyper_connection", True))
    sp.update(_hc_specs(L0 + "mlp_hyper_connection", True))
    sp.update(_hc_specs("mtp.hyper_connection_mixer", False))
    return sp


FROZEN_EXPERT_TENSORS = [L0 + f"mlp.switch_mlp.{p}_proj.{t}" for p in ("gate", "up", "down") for t in ("weight", "scales", "biases")]
INDEXER_TENSORS = [  # unused while sparse==0 (<= 2048 MTP tokens); frozen + carried through
    L0 + "self_attn.indexer.index_qk_proj.weight",
    L0 + "self_attn.indexer.index_qk_proj.scales",
    L0 + "self_attn.indexer.index_qk_proj.biases",
    L0 + "self_attn.indexer.q_layernorm.weight",
    L0 + "self_attn.indexer.k_layernorm.weight",
]


class Pack:
    """dict-like holder of raw tensors: name -> (dtype_str, shape, ndarray)."""

    def __init__(self, tensors: Dict[str, Tuple[str, Tuple[int, ...], np.ndarray]], meta: Optional[dict] = None):
        self.t = tensors
        self.meta = meta or {}

    @staticmethod
    def load(path: Path) -> "Pack":
        f = StFile(path)
        t = {n: f.get(n) for n in f.names()}
        return Pack(t, f.header.get("__metadata__", {}))

    def save(self, path: Path):
        st_write(path, self.t, self.meta)

    def arr(self, name):
        return self.t[name][2]

    def qinfo(self, name: str, K: int):
        w, s = self.arr(name + ".weight"), self.arr(name + ".scales")
        bits = w.shape[-1] * 32 // K
        gs = K // s.shape[-1]
        return bits, gs


# --------------------------------------------------------------------------------------------------------------
# Sampling target (mirror of sample_top32_gpu on the trunk's exact top-32)
# --------------------------------------------------------------------------------------------------------------
def sparse_target(logits32: np.ndarray, temperature: float = 1.0, top_k: int = 20, top_p: float = 0.95, min_p: float = 0.0) -> np.ndarray:
    """logits32 [..., 32] sorted descending -> probabilities [..., 32] (zeros outside the sampling support)."""
    lg = np.asarray(logits32, dtype=np.float64)
    lane = np.arange(lg.shape[-1])
    valid = (lane < top_k) & np.isfinite(lg)
    mv = np.where(valid, lg, -np.inf).max(-1, keepdims=True)
    w = np.where(valid, np.exp((lg - mv) / temperature), 0.0)
    prob = w / np.maximum(w.sum(-1, keepdims=True), 1e-300)
    if min_p > 0:
        mp = prob.max(-1, keepdims=True)
        prob = np.where((lane > 0) & (prob < min_p * mp), 0.0, prob)
        prob = prob / prob.sum(-1, keepdims=True)
    cum = np.cumsum(prob, -1)
    prev = cum - prob
    if 0.0 < top_p < 1.0:
        prob = np.where((lane > 0) & (prev >= top_p), 0.0, prob)
    return (prob / np.maximum(prob.sum(-1, keepdims=True), 1e-300)).astype(np.float32)


# --------------------------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------------------------
def rms1p(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w)


def rope_inv_freq() -> torch.Tensor:
    j = np.arange(32, dtype=np.float64)
    return torch.tensor(1.0 / (1e7 ** (2.0 * j / 64.0)), dtype=torch.float32)


def apply_rope(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """x [R,H,256]; partial RoPE on first 64 dims, rotate-half pairing d <-> d+32."""
    ang = pos.to(torch.float32)[:, None] * inv_freq[None, :]
    c, s = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
    x1, x2 = x[..., :32], x[..., 32:64]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., 64:]], dim=-1)


def ste_half(x: torch.Tensor) -> torch.Tensor:
    return x + (x.half().float() - x).detach()


class MtpHeadTorch(nn.Module):
    def __init__(self, pack: Pack, device="cpu", qat: bool = True, expert_dtype=torch.bfloat16, with_lm: bool = True):
        super().__init__()
        self.device = torch.device(device)
        self.qat = qat
        self.specs = trainable_specs()
        self.meta: Dict[str, tuple] = {}  # name -> (bits, gs, K, N) for quantized params
        self.names: List[str] = []
        self.qindex: Dict[str, int] = {}
        plist, slist, blist = [], [], []
        for name, sp in self.specs.items():
            if sp[0] == "q":
                K, N = sp[1], sp[2]
                bits, gs = pack.qinfo(name, K)
                s_arr = pack.arr(name + ".scales")
                b_arr = pack.arr(name + ".biases")
                w = dequantize_mlx_affine(pack.arr(name + ".weight"), s_arr, b_arr, bits, gs, K)
                assert tuple(w.shape) == (N, K), (name, w.shape, (N, K))
                self.meta[name] = (bits, gs, K, N)
                self.qindex[name] = len(slist)
                slist.append(nn.Parameter(_as_f32_t(s_arr).to(self.device)))
                blist.append(nn.Parameter(_as_f32_t(b_arr).to(self.device)))
            else:
                w = bf16_bits_to_f32(pack.arr(name))
                w = torch.from_numpy(np.ascontiguousarray(w))
            self.names.append(name)
            plist.append(nn.Parameter(w.to(torch.float32).to(self.device)))
        self.plist = nn.ParameterList(plist)
        self.slist = nn.ParameterList(slist)
        self.blist = nn.ParameterList(blist)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.n_experts = self.plist[self.index[L0 + "mlp.gate.weight"]].shape[0]
        self.topk = min(8, self.n_experts)
        # frozen experts (dequantized once, bf16)
        self.exp = {}
        for p in ("gate", "up", "down"):
            base = L0 + f"mlp.switch_mlp.{p}_proj"
            wq, sc, bi = pack.arr(base + ".weight"), pack.arr(base + ".scales"), pack.arr(base + ".biases")
            E, N, words = wq.shape
            K = 2048 if p != "down" else 512
            bits, gs = words * 32 // K, K // sc.shape[-1]
            chunks = []
            for e0 in range(0, E, 32):
                d = dequantize_mlx_affine(wq[e0 : e0 + 32].reshape(-1, words), sc[e0 : e0 + 32].reshape(-1, sc.shape[-1]),
                                          bi[e0 : e0 + 32].reshape(-1, bi.shape[-1]), bits, gs, K, device=self.device)
                chunks.append(d.view(-1, N, K).to(expert_dtype))
            self.exp[p] = torch.cat(chunks, 0)
        self.exp_dtype = expert_dtype
        self.inv_freq = rope_inv_freq().to(self.device)
        # frozen indexer (sparse top-512 QSA, >2048 MTP tokens); optional in synthetic packs
        self.idx_qk_w = self.idx_q_ln = self.idx_k_ln = None
        iq_n = L0 + "self_attn.indexer."
        if all(n in pack.t for n in INDEXER_TENSORS):
            ibits, igs = pack.qinfo(iq_n + "index_qk_proj", HID)
            self.idx_qk_w = dequantize_mlx_affine(pack.arr(iq_n + "index_qk_proj.weight"), pack.arr(iq_n + "index_qk_proj.scales"),
                                                  pack.arr(iq_n + "index_qk_proj.biases"), ibits, igs, HID, device=self.device).float().to(self.device)
            self.idx_q_ln = torch.from_numpy(np.ascontiguousarray(bf16_bits_to_f32(pack.arr(iq_n + "q_layernorm.weight")))).to(self.device)
            self.idx_k_ln = torch.from_numpy(np.ascontiguousarray(bf16_bits_to_f32(pack.arr(iq_n + "k_layernorm.weight")))).to(self.device)
        self.emb = self.lm = None
        if "embed.weight" in pack.t:
            self.emb = self._dequant_big(pack, "embed", 2048, expert_dtype)
        if with_lm and "draft_lm.weight" in pack.t:
            self.lm = self._dequant_big(pack, "draft_lm", 2048, expert_dtype)
        for p_ in self.parameters():
            p_.requires_grad_(True)
        self._cache: Dict[str, torch.Tensor] = {}

    def _dequant_big(self, pack: Pack, base: str, K: int, dtype=torch.bfloat16) -> torch.Tensor:
        wq, sc, bi = pack.arr(base + ".weight"), pack.arr(base + ".scales"), pack.arr(base + ".biases")
        bits, gs = wq.shape[-1] * 32 // K, K // sc.shape[-1]
        out = []
        for r0 in range(0, wq.shape[0], 16384):
            out.append(dequantize_mlx_affine(wq[r0 : r0 + 16384], sc[r0 : r0 + 16384], bi[r0 : r0 + 16384], bits, gs, K, device=self.device).to(dtype))
        return torch.cat(out, 0)

    # ---- effective weights (QAT with the exact deployed codec) ----
    def clear_cache(self):
        self._cache = {}
        self._sp = None

    @torch.no_grad()
    def load_override(self, path_or_tensors):
        """Warm-start from an exported mtp_override.safetensors (inverse of export_override)."""
        if isinstance(path_or_tensors, (str, Path)):
            f = StFile(Path(path_or_tensors))
            get = lambda n: f.get(n)
        else:
            get = lambda n: path_or_tensors[n]
        for name in self.names:
            i = self.index[name]
            if name in self.meta:
                bits, gs, K, N = self.meta[name]
                _, _, wq = get(name + ".weight")
                _, _, sc = get(name + ".scales")
                _, _, bi = get(name + ".biases")
                w = dequantize_mlx_affine(wq, sc, bi, bits, gs, K)
                qi = self.qindex[name]
                self.plist[i].copy_(w.to(self.plist[i].device))
                self.slist[qi].copy_(_as_f32_t(sc).to(self.device))
                self.blist[qi].copy_(_as_f32_t(bi).to(self.device))
            else:
                self.plist[i].copy_(torch.from_numpy(np.ascontiguousarray(bf16_bits_to_f32(get(name)[2]))).to(self.device))
        self.clear_cache()

    def eff(self, name: str) -> torch.Tensor:
        c = self._cache.get(name)
        if c is not None:
            return c
        w = self.plist[self.index[name]]
        if self.qat and name in self.meta:
            bits, gs, _, _ = self.meta[name]
            qi = self.qindex[name]
            w = fake_quant_sb(w, self.slist[qi], self.blist[qi], bits, gs)
        self._cache[name] = w
        return w

    # ---- blocks ----
    def hc_front(self, x4: torch.Tensor, prefix: str, inject: bool):
        R = x4.shape[0]
        wn = self.eff(prefix + ".hc_norm.weight").view(4, HID)
        normed = x4 * torch.rsqrt(x4.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + wn)
        nf = normed.reshape(R, HYPER)
        act = F.silu(F.linear(nf, self.eff(prefix + ".input_mix_weight_down")) * 0.25)
        up = F.linear(act, self.eff(prefix + ".input_mix_weight_up")).view(R, 4, HID)
        mixed = 0.25 * (torch.sigmoid(up) * normed).sum(1)
        inj = 2.0 * torch.sigmoid(F.linear(nf, self.eff(prefix + ".block_inject_weight")) * 0.25) if inject else None
        return mixed, inj

    # ---- exact sparse top-512 block QSA (mirrors shaders/qsa.metal indexer + sparse sdpa) ----
    def _rope_rows(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """x [N,128], pos [N]: partial RoPE on first 64 dims (== qsa_rope_dim)."""
        ang = pos.to(torch.float32)[:, None] * self.inv_freq[None, :]
        c, s = torch.cos(ang), torch.sin(ang)
        return torch.cat([x[:, :32] * c - x[:, 32:64] * s, x[:, 32:64] * c + x[:, :32] * s, x[:, 64:]], dim=-1)

    def _pool_blocks(self, ik: torch.Tensor, pos_first: torch.Tensor) -> torch.Tensor:
        """ik [4*nb,128] raw indexer keys -> block keys [nb,128] (== qsa_indexer_pool_blocks). pos_first [nb] = pos of 4b."""
        nb = ik.shape[0] // 4
        m = ik[: nb * 4].reshape(nb, 4, 128)
        mean = 0.25 * (m[:, 0] + m[:, 1] + m[:, 2] + m[:, 3])
        return self._rope_rows(rms1p(mean, self.idx_k_ln), pos_first)

    def qsa(self, mixed, pos, base_idx, K_real=None, V_real=None, chain=(), force_sparse=False, idx_k_real=None, chain_ik=None):
        """Gated GQA. Lr <= 2048 (<= 512 blocks): exact dense causal path (== sparse==0 QSA). Lr > 2048 or force_sparse:
        exact top-512 block QSA (indexer prep / 4-token pooling / block scores / top-k / remainder tail).
        Returns (branch, k_half, v_half). For k>=2 the k=1 indexer keys + pooled block keys are reused from the cache
        populated by the k=1 call (or pass idx_k_real / chain_ik explicitly)."""
        R = mixed.shape[0]
        a = L0 + "self_attn."
        qg = F.linear(mixed, self.eff(a + "q_proj")).view(R, QSA_HQ, 512)
        Q, gate = qg[..., :QSA_D], qg[..., QSA_D:]
        k = F.linear(mixed, self.eff(a + "k_proj")).view(R, 2, QSA_D)
        v = F.linear(mixed, self.eff(a + "v_proj")).view(R, 2, QSA_D)
        Q = apply_rope(rms1p(Q, self.eff(a + "q_norm.weight")), pos, self.inv_freq)
        k = apply_rope(rms1p(k, self.eff(a + "k_norm.weight")), pos, self.inv_freq)
        k, v = ste_half(k), ste_half(v)  # FP16 KV cache
        first = K_real is None
        if first:
            K_real, V_real = k, v
        else:  # speculative row: its own K/V joins the chain (visible to itself)
            chain = tuple(chain) + ((k, v),)
        Lr = K_real.shape[0]
        if force_sparse or Lr > 2048:
            return self._qsa_sparse(mixed, Q, gate, k, v, pos, base_idx, K_real, V_real, chain, first, idx_k_real, chain_ik), k, v
        q5 = Q.view(R, 2, 8, QSA_D)  # hq = hk*8 + h
        sr = torch.einsum("rghd,lgd->rghl", q5, K_real) * 0.0625
        allowed = torch.arange(Lr, device=mixed.device)[None, :] <= base_idx[:, None]  # [R,Lr]
        sr = sr.masked_fill(~allowed[:, None, None, :], float("-inf"))
        scores, vals = [sr], []
        for (ck, cv) in chain:
            scores.append(torch.einsum("rghd,rgd->rgh", q5, ck)[..., None] * 0.0625)
        att = torch.softmax(torch.cat(scores, -1), -1)
        out = torch.einsum("rghl,lgd->rghd", att[..., :Lr], V_real)
        for i, (ck, cv) in enumerate(chain):
            out = out + att[..., Lr + i : Lr + i + 1] * cv[:, :, None, :]
        out = out.reshape(R, QSA_HQ, QSA_D) * torch.sigmoid(gate)
        return F.linear(out.reshape(R, QSA_HQ * QSA_D), self.eff(a + "o_proj")), k, v

    def _qsa_sparse(self, mixed, Q, gate, k, v, pos, base_idx, K_real, V_real, chain, first, idx_k_real, chain_ik, row_chunk=32):
        if self.idx_qk_w is None:
            raise RuntimeError("sparse QSA needs indexer weights (mtp.layers.0.self_attn.indexer.*) in the pack")
        R, Lr, nc = Q.shape[0], K_real.shape[0], len(chain)
        dev = mixed.device
        a = L0 + "self_attn."
        idx = F.linear(mixed, self.idx_qk_w).view(R, 5, 128)
        ik = idx[:, 4]
        iq = self._rope_rows(rms1p(idx[:, :4].reshape(R * 4, 128), self.idx_q_ln), pos.repeat_interleave(4)).view(R, 4, 128)
        sp = getattr(self, "_sp", None)
        if first:  # k=1: this call's rows ARE the real cache
            off = pos[0] - base_idx[0]
            bkeys = self._pool_blocks(ik, off + 4 * torch.arange(Lr // 4, device=dev))
            self._sp = {"ik": ik, "bkeys": bkeys, "chain_ik": [], "off": off}
            ik_real, cik = ik, []
        else:
            if idx_k_real is not None:
                off = pos[0] - base_idx[0]
                ik_real = idx_k_real
                bkeys = self._pool_blocks(ik_real, off + 4 * torch.arange(Lr // 4, device=dev))
                cik = list(chain_ik) if chain_ik is not None else []
            else:
                if sp is None:
                    raise RuntimeError("sparse QSA at k>=2 needs the k=1 indexer cache (run k=1 first) or idx_k_real=")
                ik_real, bkeys, off = sp["ik"], sp["bkeys"], sp["off"]
                cik = [c[:R] for c in (chain_ik if chain_ik is not None else sp["chain_ik"])]
            assert len(cik) == nc - 1, (len(cik), nc)
            cik = cik + [ik]
            if idx_k_real is None and chain_ik is None:
                sp["chain_ik"] = cik
        nb_real = bkeys.shape[0]
        ar_b = torch.arange(nb_real, device=dev)
        outs = []
        for r0 in range(0, R, row_chunk):
            sl = slice(r0, min(R, r0 + row_chunk))
            n = sl.stop - sl.start
            base = base_idx[sl]
            n_tot = base + 1 + nc  # virtual sequence length per row (nc == 0 at k=1)
            cc = n_tot // 4
            nreal = (base + 1) // 4
            iqc = iq[sl]
            # real-block scores [n, nb_real]
            sc_r = torch.relu(torch.einsum("rhd,bd->rhb", iqc, bkeys)).sum(1) * 0.08838834764831845
            ids_r = ar_b[None, :].expand(n, -1)
            ok_r = ids_r < nreal[:, None]
            # up to 2 per-row boundary blocks that touch chain tokens
            nce = nc if not first else 0
            ex_ids = nreal[:, None] + torch.arange(2, device=dev)[None, :]  # [n,2]
            ok_e = (ex_ids < cc[:, None]) & (ex_ids >= nreal[:, None])
            if nce == 0:
                ok_e = torch.zeros_like(ok_e)
            j = ex_ids[:, :, None] * 4 + torch.arange(4, device=dev)[None, None, :]  # [n,2,4]
            isr = j <= base[:, None, None]
            tok = ik_real[j.clamp(0, Lr - 1)]
            if nce > 0:
                cs = torch.stack([c[sl] for c in cik], 1)  # [n,nc,128]
                ci = (j - base[:, None, None] - 1).clamp(0, nce - 1)
                tch = torch.gather(cs, 1, ci.reshape(n, -1)[:, :, None].expand(-1, -1, 128)).view(n, 2, 4, 128)
                tok = torch.where(isr[..., None], tok, tch)
            mean = 0.25 * (tok[:, :, 0] + tok[:, :, 1] + tok[:, :, 2] + tok[:, :, 3])
            roff = (pos[sl] - base - nce)
            ek = self._rope_rows(rms1p(mean.reshape(n * 2, 128), self.idx_k_ln), (roff[:, None] + 4 * ex_ids).reshape(-1)).view(n, 2, 128)
            sc_e = torch.relu(torch.einsum("rhd,red->rhe", iqc, ek)).sum(1) * 0.08838834764831845
            scores = torch.cat([sc_r.masked_fill(~ok_r, float("-inf")), sc_e.masked_fill(~ok_e, float("-inf"))], 1)
            ids = torch.cat([ids_r, ex_ids], 1)
            kk = min(512, scores.shape[1])
            top_v, top_i = torch.topk(scores, kk, dim=1)
            sel = torch.gather(ids, 1, top_i)  # [n,kk]
            selok = torch.isfinite(top_v)
            J = (sel[:, :, None] * 4 + torch.arange(4, device=dev)[None, None, :]).reshape(n, kk * 4)
            M = selok[:, :, None].expand(-1, -1, 4).reshape(n, kk * 4)
            tj = cc[:, None] * 4 + torch.arange(3, device=dev)[None, :]  # remainder tail of the row's own incomplete block
            J = torch.cat([J, tj], 1)
            M = torch.cat([M, tj < n_tot[:, None]], 1)
            isr = J <= base[:, None]
            Kg = K_real[J.clamp(0, Lr - 1)]  # [n,M,2,D]
            Vg = V_real[J.clamp(0, Lr - 1)]
            if nce > 0:
                ck_s = torch.stack([c[0][sl] for c in chain], 1)  # [n,nc,2,D]
                cv_s = torch.stack([c[1][sl] for c in chain], 1)
                ci = (J - base[:, None] - 1).clamp(0, nce - 1)
                gi = ci[:, :, None, None].expand(-1, -1, 2, QSA_D)
                Kg = torch.where(isr[:, :, None, None], Kg, torch.gather(ck_s, 1, gi))
                Vg = torch.where(isr[:, :, None, None], Vg, torch.gather(cv_s, 1, gi))
            q5 = Q[sl].view(n, 2, 8, QSA_D)
            s = torch.einsum("rghd,rmgd->rghm", q5, Kg) * 0.0625
            s = s.masked_fill(~M[:, None, None, :], float("-inf"))
            att = torch.softmax(s, -1)
            outs.append(torch.einsum("rghm,rmgd->rghd", att, Vg))
        out = torch.cat(outs, 0).reshape(R, QSA_HQ, QSA_D) * torch.sigmoid(gate)
        return F.linear(out.reshape(R, QSA_HQ * QSA_D), self.eff(a + "o_proj"))

    def moe(self, x: torch.Tensor) -> torch.Tensor:
        m = L0 + "mlp."
        probs = torch.softmax(F.linear(x, self.eff(m + "gate.weight")), -1)
        tw, ti = torch.topk(probs, self.topk, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        dt = self.exp["gate"].dtype
        for e in torch.unique(ti).tolist():
            sel = ti == e
            rows = sel.any(-1).nonzero(as_tuple=True)[0]
            wgt = (tw * sel).sum(-1)[rows]
            xe = x[rows].to(dt)
            h = F.silu(xe @ self.exp["gate"][e].T) * (xe @ self.exp["up"][e].T)
            y = (h @ self.exp["down"][e].T).float()
            out = out.index_add(0, rows, y * wgt[:, None])
        sact = F.silu(F.linear(x, self.eff(m + "shared_expert.gate_proj"))) * F.linear(x, self.eff(m + "shared_expert.up_proj"))
        sd = F.linear(sact, self.eff(m + "shared_expert.down_proj"))
        return out + torch.sigmoid(F.linear(x, self.eff(m + "shared_expert_gate"))) * sd

    def embed(self, tok_ids: torch.Tensor) -> torch.Tensor:
        return self.emb[tok_ids.clamp(0, self.emb.shape[0] - 1)].float()

    def step_rows(self, h_in, toks, pos, base_idx, K_real=None, V_real=None, chain=()):
        """One encode_step over R rows. h_in [R,8192] fp32, toks [R] vocab ids, pos [R] RoPE positions.
        Returns (h_out [R,4,2048], k_half, v_half)."""
        R = h_in.shape[0]
        h_in = h_in.reshape(R, HYPER)
        en = rms1p(self.embed(toks), self.eff("mtp.pre_fc_norm_embedding.weight"))
        hn = rms1p(h_in, self.eff("mtp.pre_fc_norm_hidden.weight"))  # ungrouped, D = 8192
        pe = F.linear(en, self.eff("mtp.fc_embedding"))
        ph = F.linear(hn.reshape(R * 4, HID), self.eff("mtp.fc_hidden")).view(R, 4, HID)
        hyper = pe[:, None, :] + ph
        mixed, inj = self.hc_front(hyper, L0 + "attn_hyper_connection", True)
        branch, k, v = self.qsa(mixed, pos, base_idx, K_real, V_real, chain)
        hyper_b = hyper + branch[:, None, :] * inj[:, :, None]
        mixed2, inj2 = self.hc_front(hyper_b, L0 + "mlp_hyper_connection", True)
        branch2 = self.moe(mixed2)
        return hyper_b + branch2[:, None, :] * inj2[:, :, None], k, v

    def final_mixed(self, h_out4: torch.Tensor) -> torch.Tensor:
        mixed, _ = self.hc_front(h_out4, "mtp.hyper_connection_mixer", False)
        return mixed

    def logits(self, h_out4: torch.Tensor) -> torch.Tensor:
        fm = self.final_mixed(h_out4)
        return (fm.to(self.lm.dtype) @ self.lm.T).float()

    # ---- export ----
    @torch.no_grad()
    def export_override(self) -> Dict[str, Tuple[str, Tuple[int, ...], np.ndarray]]:
        """Re-quantize the trained dense tensors to the ORIGINAL bits/group_size/dtypes (U32 + BF16 scales/biases)."""
        out = {}
        for name in self.names:
            w = self.plist[self.index[name]].detach().float().cpu()
            if name in self.meta:
                bits, gs, K, N = self.meta[name]
                qi = self.qindex[name]
                s_p = self.slist[qi].detach().float().cpu()
                b_p = self.blist[qi].detach().float().cpu()
                q, s_q, b_q = quantize_with_sb(w, s_p, b_p, bits, gs)
                wq = pack_bits_np(q.to(torch.uint8).numpy(), bits)
                out[name + ".weight"] = ("U32", tuple(wq.shape), wq)
                sb = s_q.numpy()
                out[name + ".scales"] = ("BF16", tuple(sb.shape), f32_to_bf16_bits(sb))
                bb = b_q.numpy()
                out[name + ".biases"] = ("BF16", tuple(bb.shape), f32_to_bf16_bits(bb))
            else:
                a = f32_to_bf16_bits(w.numpy())
                out[name] = ("BF16", tuple(a.shape), a)
        return out


# --------------------------------------------------------------------------------------------------------------
# Binary readers (match tools/dump_mtp_traces.mm)
# --------------------------------------------------------------------------------------------------------------
TRACE_REC = np.dtype([("pos", "<u4"), ("tok_in", "<i4"), ("next_tok", "<i4"), ("h", "<u2", (HYPER,)), ("ids", "<i4", (32,)), ("lg", "<u2", (32,))])
GOLD_REC = np.dtype([("pos", "<u4"), ("tok_in", "<i4"), ("h_in", "<u2", (HYPER,)), ("h_out", "<u2", (HYPER,)), ("ids", "<i4", (32,)), ("lg", "<u2", (32,))])


@dataclass
class TraceSeq:
    start_pos: int
    prompt_ids: np.ndarray
    rec: np.ndarray  # TRACE_REC[seq_len]


CTX_REC_Q8 = np.dtype([("pos", "<u4"), ("tok_in", "<i4"), ("next_tok", "<i4"), ("h_scales", "<u2", (4,)), ("h_q8", "<i1", (HYPER,))])
DEC_REC_Q8 = np.dtype([("pos", "<u4"), ("tok_in", "<i4"), ("next_tok", "<i4"), ("h_scales", "<u2", (4,)), ("h_q8", "<i1", (HYPER,)), ("ids", "<i4", (32,)), ("lg", "<u2", (32,))])


def dequant_h_q8(scales_u16: np.ndarray, h_q8: np.ndarray) -> np.ndarray:
    """int8 [R,8192] + fp16 scale bits [R,4] -> float32 [R,8192] (per-stream scale)."""
    sc = np.ascontiguousarray(scales_u16).view(np.float16).astype(np.float32)  # [R, 4]
    return (h_q8.reshape(-1, 4, HID).astype(np.float32) * sc[:, :, None]).reshape(-1, HYPER)


@dataclass
class CompactTraceSeq:
    """Q4M2 sequence: shared prefix rows (CTX_REC_Q8, shared by reference), own tail (CTX_REC_Q8), decode rows (DEC_REC_Q8)."""
    start_pos: int
    prefix: Optional[np.ndarray]
    tail: np.ndarray
    decode: np.ndarray

    @property
    def prefix_len(self) -> int:
        return 0 if self.prefix is None else len(self.prefix)

    @property
    def total_len(self) -> int:
        return self.prefix_len + len(self.tail) + len(self.decode)

    def __len__(self) -> int:
        return self.total_len

    @property
    def decode_offset(self) -> int:
        return self.prefix_len + len(self.tail)


def read_traces(path):
    """Auto-detects Q4MT (v1 fp16 -> List[TraceSeq]) and Q4M2 (compact shared-prefix int8 -> List[CompactTraceSeq])."""
    buf = memoryview(Path(path).read_bytes())
    magic = bytes(buf[:4])
    if magic not in (b"Q4MT", b"Q4M2"):
        raise ValueError("bad traces magic")
    ver, n = struct.unpack_from("<II", buf, 4)
    if ver != 1:
        raise ValueError(f"unsupported traces version {ver}")
    if magic == b"Q4M2":
        n_seqs = struct.unpack_from("<I", buf, 12)[0]
        off = 16
        prefixes = []
        for _ in range(n):
            (plen,) = struct.unpack_from("<I", buf, off)
            off += 4
            prefixes.append(np.frombuffer(buf, dtype=CTX_REC_Q8, count=plen, offset=off).copy())
            off += CTX_REC_Q8.itemsize * plen
        out = []
        for _ in range(n_seqs):
            pidx, tail_len, dec_len, start_pos = struct.unpack_from("<iIII", buf, off)
            off += 16
            tail = np.frombuffer(buf, dtype=CTX_REC_Q8, count=tail_len, offset=off).copy()
            off += CTX_REC_Q8.itemsize * tail_len
            dec = np.frombuffer(buf, dtype=DEC_REC_Q8, count=dec_len, offset=off).copy()
            off += DEC_REC_Q8.itemsize * dec_len
            out.append(CompactTraceSeq(start_pos, prefixes[pidx] if pidx >= 0 else None, tail, dec))
        return out
    off, seqs = 12, []
    for _ in range(n):
        seq_len, start_pos, prompt_len = struct.unpack_from("<III", buf, off)
        off += 12
        pids = np.frombuffer(buf, dtype="<i4", count=prompt_len, offset=off).copy()
        off += 4 * prompt_len
        rec = np.frombuffer(buf, dtype=TRACE_REC, count=seq_len, offset=off).copy()
        off += TRACE_REC.itemsize * seq_len
        seqs.append(TraceSeq(start_pos, pids, rec))
    return seqs


def read_golden(path) -> np.ndarray:
    buf = memoryview(Path(path).read_bytes())
    if bytes(buf[:4]) != b"Q4MG":
        raise ValueError("bad golden magic")
    ver, n = struct.unpack_from("<II", buf, 4)
    if ver != 1:
        raise ValueError(f"unsupported golden version {ver}")
    return np.frombuffer(buf, dtype=GOLD_REC, count=n, offset=12).copy()


def act_to_f32(u16: np.ndarray, fmt: str = "bf16") -> np.ndarray:
    return bf16_bits_to_f32(u16) if fmt == "bf16" else u16.view(np.float16).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


# --------------------------------------------------------------------------------------------------------------
# Step-0 golden parity gate
# --------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def golden_parity(model: MtpHeadTorch, golden: np.ndarray, fmt: str = "bf16", threshold: float = 0.99, verbose: bool = True) -> dict:
    """Run the golden steps as contiguous causal runs (pos[i+1]==pos[i]+1, MTP KV carried across rows) and compare
    h_out [R,8192] and the top-32 draft logits (gathered at the golden ids) by cosine."""
    model.clear_cache()
    dev = model.device
    n = len(golden)
    pos = golden["pos"].astype(np.int64)
    runs, s = [], 0
    for i in range(1, n + 1):
        if i == n or pos[i] != pos[i - 1] + 1:
            runs.append((s, i))
            s = i
    cos_h, cos_l, top1 = [], [], []
    for (a, b) in runs:
        g = golden[a:b]
        h_in = torch.from_numpy(act_to_f32(g["h_in"], fmt)).to(dev)
        toks = torch.from_numpy(g["tok_in"].astype(np.int64)).to(dev)
        p = torch.from_numpy(pos[a:b]).to(dev)
        h_out, _, _ = model.step_rows(h_in, toks, p, torch.arange(b - a, device=dev))
        lg = model.logits(h_out).cpu().numpy()
        ho = h_out.reshape(b - a, HYPER).cpu().numpy()
        for i in range(b - a):
            cos_h.append(cosine(ho[i], act_to_f32(g["h_out"][i], fmt)))
            rows = vocab_to_draft_row(g["ids"][i])
            ok = rows >= 0
            gl = act_to_f32(g["lg"][i], fmt)
            cos_l.append(cosine(lg[i][rows[ok]], gl[ok]))
            top1.append(float(int(draft_row_to_vocab(np.argmax(lg[i]))) == int(g["ids"][i][0])))
    res = {
        "steps": n,
        "runs": len(runs),
        "h_out_cos_min": float(np.min(cos_h)),
        "h_out_cos_mean": float(np.mean(cos_h)),
        "top32_logits_cos_min": float(np.min(cos_l)),
        "top32_logits_cos_mean": float(np.mean(cos_l)),
        "top1_match": float(np.mean(top1)),
        "threshold": threshold,
    }
    res["pass"] = bool(res["h_out_cos_min"] >= threshold and res["top32_logits_cos_min"] >= threshold)
    if verbose:
        print("[parity] " + json.dumps(res))
    return res
