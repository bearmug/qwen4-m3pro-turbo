#!/usr/bin/env python3
"""Pure PyTorch/NumPy core for the PARETO-2BIT-APPLE experiment (CPU / MPS / CUDA).

* MLX affine bit packing (LSB-first bitstream per row, uint32 words) for 2/3/4 bits, byte-compatible with
  tools/mtp_distill/qwen4_mtp_torch.py (pack_bits_np / unpack_bits_np).
* Zero-error 2-bit -> 3-bit g=64 container repacker (codes {0..3} embed in a 3-bit grid with identical (scale, bias)).
* Q4MC calibration pack reader (written by dump_moe_calib).
* Stage 1: activation-weighted alternating WLS init + blocked-Cholesky GPTQ (batched over experts).
* Stage 2: joint SwiGLU-block scale-preserving LSQ+ STE QAT with best-val-checkpoint restore.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SPLIT_SEED = 20261211
Q4MC_HDR = struct.Struct("<4sIIIII")  # magic, version, n_layers, n_tokens, hidden, top_k

# ----------------------------------------------------------------------------------------------------------------
# safetensors (raw bytes only; bf16 kept as uint16 bits)
# ----------------------------------------------------------------------------------------------------------------
_ST_DT = {
    "U32": np.uint32, "BF16": np.uint16, "F32": np.float32, "F16": np.float16, "I32": np.int32,
    "U8": np.uint8, "I8": np.int8, "I16": np.int16, "U16": np.uint16, "I64": np.int64, "F64": np.float64,
    "BOOL": np.bool_,
}


class StFile:
    def __init__(self, path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.base = 8 + n
        self.mm = np.memmap(self.path, mode="r", dtype=np.uint8)

    def names(self) -> List[str]:
        return [k for k in self.header if k != "__metadata__"]

    @property
    def metadata(self) -> dict:
        return dict(self.header.get("__metadata__", {}))

    def get(self, name: str):
        info = self.header[name]
        s, e = info["data_offsets"]
        raw = self.mm[self.base + s: self.base + e]
        arr = np.frombuffer(raw, dtype=_ST_DT[info["dtype"]]).reshape(info["shape"])
        return info["dtype"], tuple(info["shape"]), arr


def st_write(path, tensors: Dict[str, Tuple[str, Tuple[int, ...], np.ndarray]], metadata: Optional[dict] = None):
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


# ----------------------------------------------------------------------------------------------------------------
# bf16
# ----------------------------------------------------------------------------------------------------------------
def f32_to_bf16_u16(f: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bf16 bits (uint16)."""
    f = np.ascontiguousarray(f, dtype=np.float32)
    u = f.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    return ((u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def bf16_round_t(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def bf16_t_to_u16(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def u16_to_bf16_t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.uint16).view(np.int16).copy()).view(torch.bfloat16)


def to_bf16_t(x) -> torch.Tensor:
    """torch tensor / uint16 bf16 bits / float ndarray -> torch.bfloat16 tensor."""
    if isinstance(x, torch.Tensor):
        return x.to(torch.bfloat16)
    x = np.asarray(x)
    if x.dtype == np.uint16:
        return u16_to_bf16_t(x)
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(torch.bfloat16)


# ----------------------------------------------------------------------------------------------------------------
# MLX affine packing: one LSB-first bitstream per row, little-endian uint32 words.
# 32 codes always occupy exactly `bits` words (2-bit: 16 codes/word, 3-bit: 32 codes/3 words, 4-bit: 8 codes/word)
# ----------------------------------------------------------------------------------------------------------------
def pack_mlx_u32(q, bits: int) -> np.ndarray:
    """codes [..., K] (values < 2**bits) -> numpy uint32 [..., K*bits/32]."""
    if bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError(f"unsupported bits {bits}")
    q = torch.as_tensor(q).to("cpu")
    lead, K = tuple(q.shape[:-1]), q.shape[-1]
    if K % 32:
        raise ValueError(f"K={K} must be a multiple of 32")
    q = q.reshape(-1, K // 32, 32).to(torch.int64)
    if int(q.max()) >> bits or int(q.min()) < 0:
        raise ValueError(f"code outside [0, {2 ** bits - 1}]")
    acc = [torch.zeros(q.shape[:2], dtype=torch.int64) for _ in range(bits)]
    mask32 = 0xFFFFFFFF
    for j in range(32):
        pos = bits * j
        wi, off = pos // 32, pos % 32
        v = q[..., j] << off
        acc[wi] |= v & mask32
        if off + bits > 32:
            acc[wi + 1] |= v >> 32
    w = torch.stack(acc, dim=-1).reshape(-1, (K // 32) * bits)
    out = w.numpy().astype(np.uint32)
    return out.reshape(*lead, (K // 32) * bits)


def _words_i64(w_u32) -> torch.Tensor:
    if isinstance(w_u32, torch.Tensor):
        if w_u32.dtype == torch.int64:
            return w_u32 & 0xFFFFFFFF
        return w_u32.to(torch.int64) & 0xFFFFFFFF
    a = np.ascontiguousarray(w_u32, dtype=np.uint32)
    return torch.from_numpy(a.view(np.int32).copy()).to(torch.int64) & 0xFFFFFFFF


def unpack_mlx_u32(w_u32, K: int, bits: int, device=None) -> torch.Tensor:
    """uint32 words [..., K*bits/32] -> uint8 codes [..., K] (torch)."""
    w = _words_i64(w_u32)
    lead = tuple(w.shape[:-1])
    if device is not None:
        w = w.to(device)
    nb = K // 32
    if w.shape[-1] != nb * bits:
        raise ValueError(f"word count {w.shape[-1]} != K*bits/32 = {nb * bits}")
    w = w.reshape(-1, nb, bits)
    mask = (1 << bits) - 1
    cols = []
    for j in range(32):
        pos = bits * j
        wi, off = pos // 32, pos % 32
        v = w[..., wi] >> off
        if off + bits > 32:
            v = v | (w[..., wi + 1] << (32 - off))
        cols.append(v & mask)
    q = torch.stack(cols, dim=-1).reshape(*lead, K)
    return q.to(torch.uint8)


def dequantize_mlx_affine_t(w_u32, scales_bf16, biases_bf16, K: int, bits: int, gs: int, device=None) -> torch.Tensor:
    """w = q*scale + bias per group -> float32 [..., K]."""
    q = unpack_mlx_u32(w_u32, K, bits, device=device)
    s = to_bf16_t(scales_bf16).to(torch.float32).to(q.device)
    b = to_bf16_t(biases_bf16).to(torch.float32).to(q.device)
    lead = tuple(q.shape[:-1])
    g = q.to(torch.float32).reshape(*lead, K // gs, gs)
    return (g * s[..., None] + b[..., None]).reshape(*lead, K)


def repack_2bit_to_3bit_g64(q2, scales_bf16, biases_bf16, gs: int):
    """Embed 2-bit codes {0..3} (group size 64 or 128) in the existing 3-bit g=64 container with identical (s, b).

    Returns (w_u32 numpy [..., K*3/32], scales_bf16 [..., K/64], biases_bf16 [..., K/64]). Dequantization is bit-exact.
    """
    if gs not in (64, 128):
        raise ValueError("gs must be 64 or 128")
    q = torch.as_tensor(q2)
    K = q.shape[-1]
    s = to_bf16_t(scales_bf16)
    b = to_bf16_t(biases_bf16)
    if K % gs or s.shape[-1] != K // gs or b.shape[-1] != K // gs:
        raise ValueError(f"scale/bias groups {tuple(s.shape)} do not match K={K}, gs={gs}")
    if int(q.max()) > 3 or int(q.min()) < 0:
        raise ValueError("2-bit codes must be in {0,1,2,3}")
    if gs == 128:
        s = s.repeat_interleave(2, dim=-1)
        b = b.repeat_interleave(2, dim=-1)
    return pack_mlx_u32(q, 3), s.contiguous(), b.contiguous()


# ----------------------------------------------------------------------------------------------------------------
# Q4MC calibration pack
# ----------------------------------------------------------------------------------------------------------------
def write_q4mc(path, layers: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]):
    """layers: list of (x_in f16 [n,hidden], topk_ids u8 [n,k], topk_w f16 [n,k])."""
    n_layers = len(layers)
    n, hidden = layers[0][0].shape
    k = layers[0][1].shape[1]
    with open(path, "wb") as f:
        f.write(Q4MC_HDR.pack(b"Q4MC", 1, n_layers, n, hidden, k))
        for x, ids, w in layers:
            f.write(np.ascontiguousarray(x, dtype=np.float16).tobytes())
            f.write(np.ascontiguousarray(ids, dtype=np.uint8).tobytes())
            f.write(np.ascontiguousarray(w, dtype=np.float16).tobytes())


def read_q4mc_header(path) -> dict:
    with open(path, "rb") as f:
        raw = f.read(Q4MC_HDR.size)
    magic, ver, n_layers, n_tokens, hidden, top_k = Q4MC_HDR.unpack(raw)
    if magic != b"Q4MC" or ver != 1:
        raise ValueError(f"not a Q4MC v1 file: magic={magic!r} version={ver}")
    return {"n_layers": n_layers, "n_tokens": n_tokens, "hidden": hidden, "top_k": top_k}


def read_q4mc_layer(path, layer_idx: int):
    """-> (x_in f16 [n,hidden], topk_ids u8 [n,k], topk_w f16 [n,k]) reading only that layer's bytes."""
    h = read_q4mc_header(path)
    n, hid, k = h["n_tokens"], h["hidden"], h["top_k"]
    if not 0 <= layer_idx < h["n_layers"]:
        raise IndexError(f"layer {layer_idx} outside 0..{h['n_layers'] - 1}")
    nx, ni, nw = n * hid * 2, n * k, n * k * 2
    off = Q4MC_HDR.size + layer_idx * (nx + ni + nw)
    with open(path, "rb") as f:
        f.seek(off)
        x = np.frombuffer(f.read(nx), dtype=np.float16).reshape(n, hid).copy()
        ids = np.frombuffer(f.read(ni), dtype=np.uint8).reshape(n, k).copy()
        w = np.frombuffer(f.read(nw), dtype=np.float16).reshape(n, k).copy()
    return x, ids, w


def read_q4mc(path):
    h = read_q4mc_header(path)
    return h, [read_q4mc_layer(path, l) for l in range(h["n_layers"])]


def split_tokens(n: int, val_frac: float = 0.1, seed: int = SPLIT_SEED):
    """Deterministic 90/10 token split -> (train_idx, val_idx) as sorted CPU long tensors."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    n_val = max(1, int(round(n * val_frac)))
    return perm[n_val:].sort().values, perm[:n_val].sort().values


# ----------------------------------------------------------------------------------------------------------------
# Quantizer primitives
# ----------------------------------------------------------------------------------------------------------------
def _bf16_sb(s: torch.Tensor, b: torch.Tensor):
    """Round (s, b) to BF16 values (kept float32), |s| >= 1e-7 sign-preserving."""
    s_q = bf16_round_t(s.to(torch.float32))
    sgn = torch.where(s >= 0, 1.0, -1.0).to(s_q.dtype)
    s_q = torch.where(s_q.abs() < 1e-7, sgn * 1e-7, s_q)
    return s_q, bf16_round_t(b.to(torch.float32))


def quantize_minmax_2bit(W: torch.Tensor, gs: int):
    """Naive min-max baseline for [..., O, I] -> (q uint8, s, b) with BF16-exact (s, b)."""
    W = W.to(torch.float32)
    I = W.shape[-1]
    g = W.reshape(*W.shape[:-1], I // gs, gs)
    mn, mx = g.amin(-1), g.amax(-1)
    s = (mx - mn) / 3.0
    s = torch.where(s <= 1e-8, torch.ones_like(s), s)
    s, b = _bf16_sb(s, mn)
    q = torch.round((g - b[..., None]) / s[..., None]).clamp(0, 3)
    return q.reshape(W.shape).to(torch.uint8), s, b


def dequant_codes(q: torch.Tensor, s: torch.Tensor, b: torch.Tensor, gs: int) -> torch.Tensor:
    I = q.shape[-1]
    g = q.to(torch.float32).reshape(*q.shape[:-1], I // gs, gs)
    return (g * s[..., None] + b[..., None]).reshape(q.shape)


def _wls_solve(w, q, d):
    """Per group solve min sum d (s q + b - w)^2. w,q: [..., gs]; d broadcastable. Returns s, b, ok."""
    d = d.expand_as(w)
    sdq2 = (d * q * q).sum(-1)
    sdq = (d * q).sum(-1)
    sd = d.sum(-1)
    sdqw = (d * q * w).sum(-1)
    sdw = (d * w).sum(-1)
    det = sdq2 * sd - sdq * sdq
    ok = det > 1e-7 * (sdq2 * sd).abs() + 1e-30
    det_safe = torch.where(ok, det, torch.ones_like(det))
    s = (sdqw * sd - sdq * sdw) / det_safe
    b = (sdq2 * sdw - sdq * sdqw) / det_safe
    ok = ok & (s.abs() > 1e-9)
    return s, b, ok


def wls_init_sb(W: torch.Tensor, diagH: torch.Tensor, gs: int, iters: int = 5):
    """Activation-weighted alternating least squares init of per-group (s, b) for 2-bit codes.

    W [E,O,I] fp32, diagH [E,I]. Returns BF16-exact float32 (s, b) of shape [E,O,I/gs].
    """
    E, O, I = W.shape
    ng = I // gs
    g = W.reshape(E, O, ng, gs)
    d = diagH.reshape(E, 1, ng, gs).clamp_min(0)
    d = d + 1e-6 * d.mean(dim=(-1, -2), keepdim=True).clamp_min(1e-12)
    mn, mx = g.amin(-1), g.amax(-1)
    s = (mx - mn) / 3.0
    s = torch.where(s <= 1e-8, torch.ones_like(s), s)
    b = mn
    for _ in range(iters):
        q = torch.round((g - b[..., None]) / s[..., None]).clamp(0, 3)
        s_n, b_n, ok = _wls_solve(g, q, d)
        s = torch.where(ok, s_n, s)
        b = torch.where(ok, b_n, b)
    return _bf16_sb(s, b)


def _proxy_err(W: torch.Tensor, Wq: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Per-expert tr((W-Wq) H (W-Wq)^T). [E]."""
    D = W - Wq
    return ((D @ H) * D).sum(dim=(-1, -2))


def _chol_inv_upper(H: torch.Tensor, damp: float) -> torch.Tensor:
    E, I, _ = H.shape
    idx = torch.arange(I, device=H.device)
    mean_d = torch.diagonal(H, dim1=-2, dim2=-1).mean(-1)
    cur = damp
    for _ in range(8):
        Hd = H.clone()
        Hd[:, idx, idx] += (cur * mean_d.clamp_min(1e-12))[:, None]
        L, info = torch.linalg.cholesky_ex(Hd)
        if int(info.max()) == 0:
            Hinv = torch.cholesky_inverse(L)
            return torch.linalg.cholesky(Hinv, upper=True)
        cur *= 10.0
    raise RuntimeError("Cholesky failed even with heavy damping")


@torch.no_grad()
def _gptq_chunk(W: torch.Tensor, H: torch.Tensor, gs: int, damp: float, wls_iters: int):
    E, O, I = W.shape
    H = H.clone()
    idx = torch.arange(I, device=W.device)
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dead = diag <= 0
    H[:, idx, idx] = torch.where(dead, torch.ones_like(diag), diag)
    W = W.masked_fill(dead[:, None, :], 0.0)
    Wo = W.clone()
    Ho = H.clone()
    diagH = torch.diagonal(H, dim1=-2, dim2=-1).clone()
    s, b = wls_init_sb(W, diagH, gs, wls_iters)  # [E,O,ng]
    U = _chol_inv_upper(H, damp)
    Wm = W.clone()
    Q = torch.zeros_like(Wm)
    codes = torch.zeros(E, O, I, dtype=torch.uint8, device=W.device)
    for i1 in range(0, I, gs):
        i2 = i1 + gs
        gi = i1 // gs
        sg, bg = s[:, :, gi], b[:, :, gi]
        W1 = Wm[:, :, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        U1 = U[:, i1:i2, i1:i2]
        for j in range(gs):
            w = W1[:, :, j]
            dj = U1[:, j, j]
            q = torch.round((w - bg) / sg).clamp(0, 3)
            qd = q * sg + bg
            err = (w - qd) / dj[:, None]
            W1[:, :, j:] -= err[:, :, None] * U1[:, j, j:][:, None, :]
            Err1[:, :, j] = err
            codes[:, :, i1 + j] = q.to(torch.uint8)
            Q[:, :, i1 + j] = qd
        if i2 < I:
            Wm[:, :, i2:] -= Err1 @ U[:, i1:i2, i2:]
    # polish (s, b) at fixed codes: exact weighted LS against the ORIGINAL weights; accepted per expert if H-proxy improves
    ng = I // gs
    d = diagH.reshape(E, 1, ng, gs)
    s2, b2, ok = _wls_solve(Wo.reshape(E, O, ng, gs), codes.to(torch.float32).reshape(E, O, ng, gs), d)
    s2 = torch.where(ok, s2, s)
    b2 = torch.where(ok, b2, b)
    s2, b2 = _bf16_sb(s2, b2)
    Q2 = dequant_codes(codes, s2, b2, gs)
    Hd = Ho.clone()
    Hd[:, idx, idx] += damp * diagH.mean(-1)[:, None]
    e_old = _proxy_err(Wo, Q, Hd)
    e_new = _proxy_err(Wo, Q2, Hd)
    take = e_new < e_old
    s = torch.where(take[:, None, None], s2, s)
    b = torch.where(take[:, None, None], b2, b)
    return codes, s, b


def quantize_linear_gptq_2bit(W: torch.Tensor, H: torch.Tensor, group_size: int, counts: Optional[torch.Tensor] = None,
                              damp: float = 0.01, wls_iters: int = 5, expert_chunk: int = 32, min_tokens: int = 4,
                              device=None):
    """W [E,O,I], H [E,I,I] (per-expert input Hessians, E[x x^T]) -> (q uint8 [E,O,I], s, b [E,O,I/gs] BF16-exact fp32).

    Experts with counts < min_tokens fall back to the token-weighted layer-mean Hessian.
    """
    E, O, I = W.shape
    if I % group_size or group_size not in (64, 128):
        raise ValueError("group_size must be 64/128 and divide in_dim")
    dev = torch.device(device) if device is not None else (H.device if H.device.type != "cpu" else W.device)
    Hmean = None
    if counts is not None:
        counts = counts.to(H.device)
        good = counts >= min_tokens
        if bool((~good).any()):
            use = good if bool(good.any()) else counts > 0
            tot = counts[use].sum().clamp_min(1).to(torch.float32)
            Hmean = torch.zeros(I, I, dtype=torch.float32, device=H.device)
            for e in torch.nonzero(use).flatten().tolist():
                Hmean += H[e].to(torch.float32) * (counts[e].to(torch.float32) / tot)
    qs, ss, bs = [], [], []
    for e0 in range(0, E, expert_chunk):
        e1 = min(E, e0 + expert_chunk)
        Wc = W[e0:e1].to(dev, torch.float32)
        Hc = H[e0:e1].to(dev, torch.float32)
        if Hmean is not None:
            bad = (counts[e0:e1] < min_tokens).to(dev)
            if bool(bad.any()):
                Hc = torch.where(bad[:, None, None], Hmean.to(dev)[None], Hc)
        q, s, b = _gptq_chunk(Wc, Hc, group_size, damp, wls_iters)
        qs.append(q.cpu()), ss.append(s.cpu()), bs.append(b.cpu())
        del Wc, Hc, q, s, b
    return torch.cat(qs), torch.cat(ss), torch.cat(bs)


# ----------------------------------------------------------------------------------------------------------------
# Routed SwiGLU data / teacher / evaluation
# ----------------------------------------------------------------------------------------------------------------
def swiglu_batched(X, Wg, Wu, Wd):
    g = torch.bmm(X, Wg.transpose(1, 2))
    u = torch.bmm(X, Wu.transpose(1, 2))
    return torch.bmm(F.silu(g) * u, Wd.transpose(1, 2))


class RoutedData:
    """(token, expert) pairs of a token subset, grouped into padded expert chunks."""

    def __init__(self, x, ids, tw, tok_idx, E: int, chunk: int, device):
        tok_idx = torch.as_tensor(tok_idx, dtype=torch.long)
        x = torch.as_tensor(x)[tok_idx].to(torch.float32)
        ids = torch.as_tensor(ids)[tok_idx].to(torch.long)
        tw = torch.as_tensor(tw)[tok_idx].to(torch.float32)
        n, k = ids.shape
        self.n, self.E, self.device = n, E, device
        self.x = x.to(device)
        tok = torch.arange(n).repeat_interleave(k)
        e = ids.reshape(-1)
        w = tw.reshape(-1)
        order = torch.argsort(e, stable=True)
        tok, e, w = tok[order], e[order], w[order]
        counts = torch.bincount(e, minlength=E)
        starts = torch.cumsum(counts, 0) - counts
        self.counts = counts
        self.chunks: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
        for e0 in range(0, E, chunk):
            e1 = min(E, e0 + chunk)
            M = max(int(counts[e0:e1].max()), 1)
            tokp = torch.full((e1 - e0, M), -1, dtype=torch.long)
            wp = torch.zeros(e1 - e0, M)
            for i, ee in enumerate(range(e0, e1)):
                c, st = int(counts[ee]), int(starts[ee])
                if c:
                    tokp[i, :c] = tok[st: st + c]
                    wp[i, :c] = w[st: st + c]
            self.chunks.append((e0, e1, tokp.to(device), wp.to(device)))
        self.teacher_pairs: List[torch.Tensor] = []
        self.teacher_tok: Optional[torch.Tensor] = None
        self.denom = 1.0

    def gather_x(self, tokp):
        return self.x[tokp.clamp_min(0)]

    @torch.no_grad()
    def compute_teacher(self, Wg, Wu, Wd, hessians: bool = False):
        """Teacher per-pair outputs. Wg/Wu [E,I,H], Wd [E,H,I] (any dtype/device). Optionally layer Hessians."""
        H_in = H_dn = None
        dev = self.device
        Hdim, Idim = Wg.shape[-1], Wg.shape[1]
        if hessians:
            H_in = torch.zeros(self.E, Hdim, Hdim, device="cpu")
            H_dn = torch.zeros(self.E, Idim, Idim, device="cpu")
        self.teacher_pairs = []
        out_tok = torch.zeros(self.n, Wd.shape[1], device=dev)
        denom = 0.0
        for (e0, e1, tokp, wp) in self.chunks:
            g_, u_, d_ = (Wg[e0:e1].to(dev, torch.float32), Wu[e0:e1].to(dev, torch.float32), Wd[e0:e1].to(dev, torch.float32))
            X = self.gather_x(tokp)
            if hessians:
                m = (tokp >= 0).to(torch.float32)[..., None]
                n_e = m.sum(1).clamp_min(1.0)[..., None]
                Xm = X * m
                H_in[e0:e1] = (torch.bmm(Xm.transpose(1, 2), Xm) / n_e).cpu()
                A = F.silu(torch.bmm(X, g_.transpose(1, 2))) * torch.bmm(X, u_.transpose(1, 2)) * m
                H_dn[e0:e1] = (torch.bmm(A.transpose(1, 2), A) / n_e).cpu()
            Y = swiglu_batched(X, g_, u_, d_)
            self.teacher_pairs.append(Y)
            denom += float((wp * Y.pow(2).sum(-1)).sum())
            out_tok.index_add_(0, tokp.clamp_min(0).reshape(-1), (Y * wp[..., None]).reshape(-1, Y.shape[-1]))
        self.teacher_tok = out_tok
        self.denom = max(denom, 1e-12)
        if hessians:
            return {"in": H_in, "down": H_dn, "counts": self.counts.cpu()}
        return None

    @torch.no_grad()
    def evaluate(self, dq_fn: Callable[[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> dict:
        """dq_fn(e0, e1) -> (Wg, Wu, Wd) fp32 on device. Returns token-level rel-L2 / cosine vs teacher."""
        out = torch.zeros_like(self.teacher_tok)
        for (e0, e1, tokp, wp) in self.chunks:
            g_, u_, d_ = dq_fn(e0, e1)
            Y = swiglu_batched(self.gather_x(tokp), g_, u_, d_)
            out.index_add_(0, tokp.clamp_min(0).reshape(-1), (Y * wp[..., None]).reshape(-1, Y.shape[-1]))
        t = self.teacher_tok.double().flatten()
        o = out.double().flatten()
        rel = float((o - t).norm() / t.norm().clamp_min(1e-30))
        cos = float((o @ t) / (o.norm() * t.norm()).clamp_min(1e-30))
        mse = float((o - t).pow(2).mean())
        return {"rel": rel, "cos": cos, "mse": mse}


def fake_quant_sb_b(w: torch.Tensor, s: torch.Tensor, b: torch.Tensor, bits: int, gs: int) -> torch.Tensor:
    """Batched [..., O, K] scale-preserving LSQ+ STE quantize->dequantize (mirrors qwen4_mtp_torch.fake_quant_sb).

    Forward value is exactly q_int * bf16(s) + bf16(b); gradients flow to w (via clamp-STE), s, b (identity STE).
    """
    K = w.shape[-1]
    levels = float((1 << bits) - 1)
    s_q, b_q = _bf16_sb(s.detach(), b.detach())
    s_ste = s_q + (s - s.detach())
    b_ste = b_q + (b - b.detach())
    g = w.reshape(*w.shape[:-1], K // gs, gs)
    q_c = ((g - b_q[..., None]) / s_q[..., None]).clamp(0.0, levels)
    q_int = torch.round(q_c)
    q_ste = q_int + (q_c - q_c.detach())
    return (q_ste * s_ste[..., None] + b_ste[..., None]).reshape(w.shape)


@torch.no_grad()
def export_codes(w: torch.Tensor, s: torch.Tensor, b: torch.Tensor, gs: int, bits: int = 2):
    """Final (w, s, b) -> (q uint8, s_bf16_t, b_bf16_t) matching fake_quant_sb_b's forward exactly."""
    K = w.shape[-1]
    s_q, b_q = _bf16_sb(s, b)
    g = w.reshape(*w.shape[:-1], K // gs, gs)
    q = torch.round(((g - b_q[..., None]) / s_q[..., None]).clamp(0.0, float((1 << bits) - 1)))
    return q.reshape(w.shape).to(torch.uint8), s_q.to(torch.bfloat16), b_q.to(torch.bfloat16)


PROJS = ("gate", "up", "down")


def stage1_layer(teacher, hess: dict, gs: int, **kw) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """teacher = (Wg [E,I,H], Wu [E,I,H], Wd [E,H,I]) -> {'gate'|'up'|'down': (q, s, b)} via GPTQ+WLS."""
    Wg, Wu, Wd = teacher
    c = hess["counts"]
    return {
        "gate": quantize_linear_gptq_2bit(Wg, hess["in"], gs, counts=c, **kw),
        "up": quantize_linear_gptq_2bit(Wu, hess["in"], gs, counts=c, **kw),
        "down": quantize_linear_gptq_2bit(Wd, hess["down"], gs, counts=c, **kw),
    }


def dq_from_init(init: dict, gs: int, device=None) -> Callable[[int, int], Tuple[torch.Tensor, ...]]:
    def fn(e0, e1):
        out = []
        for p in PROJS:
            q, s, b = init[p][0][e0:e1], init[p][1][e0:e1], init[p][2][e0:e1]
            if device is not None:
                q, s, b = q.to(device), s.to(device), b.to(device)
            out.append(dequant_codes(q, s, b, gs))
        return tuple(out)
    return fn


def qat_swiglu_layer_2bit(init: dict, train: RoutedData, val: RoutedData, gs: int, steps: int = 150,
                          lr_w: float = 1e-4, lr_sb: float = 2.5e-5, eval_every: int = 25, log: Optional[Callable] = None):
    """Joint SwiGLU-block LSQ+ STE QAT over all experts of one layer (chunked over experts for low peak VRAM).

    Because the training loss decomposes independently across expert chunks, optimizing one expert chunk at a time
    is mathematically identical while keeping GPU VRAM under ~2.5 GiB even on 22 GiB L4 GPUs.
    """
    dev = train.device
    m0 = val.evaluate(dq_from_init(init, gs, device=dev))
    packed_chunks = {p: [] for p in PROJS}
    s_chunks = {p: [] for p in PROJS}
    b_chunks = {p: [] for p in PROJS}
    q_chunks = {p: [] for p in PROJS}
    diffs: List[float] = []
    chunk_best_steps: List[int] = []

    for ci, (e0, e1, tokp, wp) in enumerate(train.chunks):
        _, _, v_tokp, v_wp = val.chunks[ci]
        X_tr = train.gather_x(tokp)
        T_tr = train.teacher_pairs[ci]
        X_va = val.gather_x(v_tokp)
        T_va = val.teacher_pairs[ci]

        Pc = {}
        for p in PROJS:
            q0 = init[p][0][e0:e1].to(dev)
            s0 = init[p][1][e0:e1].to(dev)
            b0 = init[p][2][e0:e1].to(dev)
            w0 = dequant_codes(q0, s0, b0, gs).clone().requires_grad_(True)
            Pc[p] = (w0, s0.clone().requires_grad_(True), b0.clone().requires_grad_(True))
        ws = [Pc[p][0] for p in PROJS]
        sbs = [t for p in PROJS for t in (Pc[p][1], Pc[p][2])]
        opt = torch.optim.AdamW([{"params": ws, "lr": lr_w, "base": lr_w}, {"params": sbs, "lr": lr_sb, "base": lr_sb}],
                                betas=(0.9, 0.999), weight_decay=0.0)

        def fq_c(params):
            return tuple(fake_quant_sb_b(params[p][0], params[p][1], params[p][2], 2, gs) for p in PROJS)

        @torch.no_grad()
        def chunk_val_loss(params) -> float:
            Yv = swiglu_batched(X_va, *fq_c(params))
            return float((((Yv - T_va) ** 2).sum(-1) * v_wp).sum())

        snap_c = lambda params: {p: tuple(t.detach().clone() for t in params[p]) for p in PROJS}
        best_c, best_step_c, best_vl = snap_c(Pc), 0, chunk_val_loss(Pc)
        for step in range(1, steps + 1):
            frac = 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
            for gp in opt.param_groups:
                gp["lr"] = gp["base"] * frac
            opt.zero_grad(set_to_none=True)
            Y = swiglu_batched(X_tr, *fq_c(Pc))
            loss = (((Y - T_tr) ** 2).sum(-1) * wp).sum() / train.denom
            loss.backward()
            opt.step()
            if step % eval_every == 0 or step == steps:
                vl = chunk_val_loss(Pc)
                if vl < best_vl:
                    best_c, best_step_c, best_vl = snap_c(Pc), step, vl
        chunk_best_steps.append(best_step_c)

        with torch.no_grad():
            for p in PROJS:
                w, s, b = best_c[p]
                q, s_bf, b_bf = export_codes(w, s, b, gs)
                packed = pack_mlx_u32(q.cpu(), 2)
                K = w.shape[-1]
                dq_pack = dequantize_mlx_affine_t(packed, s_bf.cpu(), b_bf.cpu(), K, 2, gs)
                dq_fake = fake_quant_sb_b(w, s, b, 2, gs).cpu()
                diffs.append(float((dq_pack - dq_fake).abs().max()))
                packed_chunks[p].append(packed)
                s_chunks[p].append(s_bf.cpu())
                b_chunks[p].append(b_bf.cpu())
                q_chunks[p].append(q.cpu())
        del Pc, best_c, opt, ws, sbs
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    tensors = {p: (np.concatenate(packed_chunks[p], axis=0), torch.cat(s_chunks[p], dim=0), torch.cat(b_chunks[p], dim=0))
               for p in PROJS}
    codes = {p: torch.cat(q_chunks[p], dim=0) for p in PROJS}

    def dq_final(e0, e1):
        out = []
        for p in PROJS:
            w_p, s_p, b_p = tensors[p]
            K = codes[p].shape[-1]
            out.append(dequantize_mlx_affine_t(w_p[e0:e1], s_p[e0:e1], b_p[e0:e1], K, 2, gs, device=dev))
        return tuple(out)

    best_m = val.evaluate(dq_final)
    # Safeguard: if token-level cancellation made combined chunks slightly worse than Stage 1, fall back to Stage 1
    if best_m["rel"] > m0["rel"]:
        with torch.no_grad():
            for p in PROJS:
                q0, s0, b0 = init[p]
                s_bf, b_bf = s0.to(torch.bfloat16).cpu(), b0.to(torch.bfloat16).cpu()
                tensors[p] = (pack_mlx_u32(q0.cpu(), 2), s_bf, b_bf)
                codes[p] = q0.cpu()
        best_m = m0
        chunk_best_steps = [0]
    best_step = int(round(sum(chunk_best_steps) / max(len(chunk_best_steps), 1)))
    if log:
        log(f"    qat done avg_best_step={best_step} val_rel={best_m['rel']:.4f} val_cos={best_m['cos']:.4f}")
    metrics = {
        "step0_rel": m0["rel"], "step0_cos": m0["cos"], "best_step": best_step,
        "best_rel": best_m["rel"], "best_cos": best_m["cos"], "export_max_abs_diff": max(diffs) if diffs else 0.0,
        "history": [{"step": 0, **m0}, {"step": best_step, **best_m}],
    }
    return {"tensors": tensors, "q": codes, "metrics": metrics}


def layer_tensors_for_file(tensors: dict, gs: int) -> Dict[str, Tuple[str, Tuple[int, ...], np.ndarray]]:
    """{proj: (w_u32, s_bf16_t, b_bf16_t)} -> safetensors dict (names relative to the layer's switch_mlp)."""
    out = {}
    for p, (w, s, b) in tensors.items():
        out[f"{p}_proj.weight"] = ("U32", tuple(w.shape), w)
        su, bu = bf16_t_to_u16(s), bf16_t_to_u16(b)
        out[f"{p}_proj.scales"] = ("BF16", tuple(su.shape), su)
        out[f"{p}_proj.biases"] = ("BF16", tuple(bu.shape), bu)
    return out
