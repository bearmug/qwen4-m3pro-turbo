#!/usr/bin/env python3
"""Exact PyTorch implementation of DFlash2DraftModel + Q4DT trace reader for on-policy distillation."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


MASK_TOKEN_ID = 248077
VOCAB_SIZE = 248320
HIDDEN_SIZE = 2048
INTER_SIZE = 6144
NUM_LAYERS = 5
Q_HEADS = 16
KV_HEADS = 2
HEAD_DIM = 128
SLIDING_WINDOW = 2048
BLOCK_SIZE = 8
CONV_GROUPS = 128
CONV_GROUP_SIZE = 16
SELECTOR_RANK = 256
SELECTOR_TOP_K = 16
ROPE_THETA = 10_000_000.0
RMS_EPS = 1e-6


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def unpack_mlx_codes(w_u32: torch.Tensor, bits: int, K: int) -> torch.Tensor:
    """Unpack uint32/int32 MLX-affine LSB-first bitstream [..., K*bits/32] -> uint8 [..., K]."""
    assert (K * bits) % 32 == 0 and w_u32.shape[-1] * 32 == K * bits
    lead = tuple(w_u32.shape[:-1])
    b = w_u32.contiguous().view(torch.uint8)
    if bits == 8:
        return b
    g = 8 // _gcd(8, bits)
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


@torch.no_grad()
def dequant_mlx_affine(
    w_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int,
    gs: int = 64,
    K: int = HIDDEN_SIZE,
    *,
    dtype: torch.dtype,
    chunk_rows: int = 16384,
) -> torch.Tensor:
    """Dequantize [N, K*bits/32] packed weight into [N, K] the requested compute dtype in bounded-memory chunks."""
    N = w_u32.shape[0]
    out = torch.empty((N, K), dtype=dtype, device=w_u32.device)
    for start in range(0, N, chunk_rows):
        end = min(N, start + chunk_rows)
        codes = unpack_mlx_codes(w_u32[start:end], bits, K)
        t = codes.to(torch.float32).view(end - start, K // gs, gs)
        s = scales[start:end].to(torch.float32).unsqueeze(-1)
        b = biases[start:end].to(torch.float32).unsqueeze(-1)
        out[start:end] = (t * s + b).view(end - start, K).to(dtype)
    return out


def load_embed_lm_pack(
    pack_path: str, device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load and dequantize frozen trunk embed_tokens [V, 2048] and full lm_head [V, 2048]."""
    with safe_open(pack_path, framework="pt", device=str(device)) as f:
        ew = f.get_tensor("embed.weight")
        es = f.get_tensor("embed.scales")
        eb = f.get_tensor("embed.biases")
        lw = f.get_tensor("lm_head.weight")
        ls = f.get_tensor("lm_head.scales")
        lb = f.get_tensor("lm_head.biases")
    embed_bits = ew.shape[-1] * 32 // HIDDEN_SIZE
    lm_bits = lw.shape[-1] * 32 // HIDDEN_SIZE
    embed = dequant_mlx_affine(ew, es, eb, bits=embed_bits, gs=64, K=HIDDEN_SIZE, dtype=dtype)
    lm_head = dequant_mlx_affine(lw, ls, lb, bits=lm_bits, gs=64, K=HIDDEN_SIZE, dtype=dtype)
    del ew, es, eb, lw, ls, lb
    return embed, lm_head


@dataclass
class TraceSeq:
    seq_id: str
    split_val: int
    prompt_len: int
    gen_len: int
    tokens: np.ndarray            # int32 [L]
    hid_scales_f16: np.ndarray    # float16 [L-1, 5]
    hid_q8: np.ndarray            # int8 [L-1, 5, 2048]
    top16_ids: np.ndarray         # int32 [gen_len, 16]
    top16_logits_f16: np.ndarray  # float16 [gen_len, 16]

    def dequant_ctx_hid(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return [L-1, 10240] dequantized context hidden states."""
        q = torch.from_numpy(self.hid_q8).to(device=device, dtype=torch.float32)
        s = torch.from_numpy(self.hid_scales_f16).to(device=device, dtype=torch.float32).unsqueeze(-1)
        h = (q * s).reshape(self.hid_q8.shape[0], 5 * HIDDEN_SIZE)
        return h.to(dtype)


def load_q4dt(path: str, limit: int = 0) -> List[TraceSeq]:
    """Load Q4DT v1 binary trace file written by dump_dflash_train."""
    seqs: List[TraceSeq] = []
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"Q4DT":
            raise ValueError(f"bad Q4DT magic: {magic!r}")
        ver, nseq = struct.unpack("<II", f.read(8))
        if ver != 1:
            raise ValueError(f"unsupported Q4DT version: {ver}")
        if limit > 0:
            nseq = min(nseq, limit)
        for _ in range(nseq):
            (id_len,) = struct.unpack("<I", f.read(4))
            seq_id = f.read(id_len).decode("utf-8")
            split_val, prompt_len, gen_len = struct.unpack("<III", f.read(12))
            L = prompt_len + gen_len
            n_hid = L - 1
            tokens = np.frombuffer(f.read(L * 4), dtype=np.int32).copy()
            hid_scales = np.frombuffer(f.read(n_hid * 5 * 2), dtype=np.float16).reshape(n_hid, 5).copy()
            hid_q8 = np.frombuffer(f.read(n_hid * 5 * HIDDEN_SIZE), dtype=np.int8).reshape(n_hid, 5, HIDDEN_SIZE).copy()
            top16_ids = np.frombuffer(f.read(gen_len * 16 * 4), dtype=np.int32).reshape(gen_len, 16).copy()
            top16_logits = np.frombuffer(f.read(gen_len * 16 * 2), dtype=np.float16).reshape(gen_len, 16).copy()
            seqs.append(
                TraceSeq(
                    seq_id=seq_id,
                    split_val=split_val,
                    prompt_len=prompt_len,
                    gen_len=gen_len,
                    tokens=tokens,
                    hid_scales_f16=hid_scales,
                    hid_q8=hid_q8,
                    top16_ids=top16_ids,
                    top16_logits_f16=top16_logits,
                )
            )
    return seqs


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    """Standard non-Gemma RMSNorm in FP32 matching df_rmsnorm_bf16."""
    with torch.amp.autocast(x.device.type, enabled=False):
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * inv * weight.float()).to(x.dtype)


def apply_neox_rope(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply NeoX half-split RoPE matching df_neox_rope_128.
    x: [..., D=128], pos: broadcastable to x[..., 0] (float/long), inv_freq: [64].
    """
    ang = pos.float().unsqueeze(-1) * inv_freq.float()
    c = torch.cos(ang)
    s = torch.sin(ang)
    xf = x.float()
    a = xf[..., :64]
    b = xf[..., 64:]
    y0 = a * c - b * s
    y1 = b * c + a * s
    return torch.cat([y0, y1], dim=-1).to(x.dtype)


class DFlashConv(nn.Module):
    def __init__(self, hidden: int = HIDDEN_SIZE, groups: int = CONV_GROUPS):
        super().__init__()
        self.hidden = hidden
        self.groups = groups
        self.group_size = hidden // groups
        self.base_kernel = nn.Parameter(torch.empty(2, 2, hidden))
        self.kernel_projection = nn.Linear(hidden, 4 * groups, bias=False)

    def project_dyn(self, nrm_h: torch.Tensor) -> torch.Tensor:
        # [B, M, 512] -> [B, M, 2, 2, 128]
        return self.kernel_projection(nrm_h).view(*nrm_h.shape[:-1], 2, 2, self.groups)

    def apply_stage(
        self,
        x: torch.Tensor,
        dyn: torch.Tensor,
        stage: int,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: [B, M, H], dyn: [B, M, 2, 2, 128]
        d0 = dyn[..., stage, 0, :].repeat_interleave(self.group_size, dim=-1)
        d1 = dyn[..., stage, 1, :].repeat_interleave(self.group_size, dim=-1)
        k0 = self.base_kernel[stage, 0] + d0
        k1 = self.base_kernel[stage, 1] + d1
        # FP32 accumulate like df_conv
        xf = x.float()
        out = xf * k0.float()
        x_prev = F.pad(xf[:, :-1, :], (0, 0, 1, 0))
        out = out + x_prev * k1.float()
        if residual is not None:
            out = out + residual.float()
        return out.to(x.dtype)


class DFlashLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.Module()
        self.input_layernorm.weight = nn.Parameter(torch.empty(HIDDEN_SIZE))
        self.post_attention_layernorm = nn.Module()
        self.post_attention_layernorm.weight = nn.Parameter(torch.empty(HIDDEN_SIZE))

        self.attention_conv = DFlashConv()
        self.mlp_conv = DFlashConv()

        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(HIDDEN_SIZE, Q_HEADS * HEAD_DIM, bias=False)
        self.self_attn.k_proj = nn.Linear(HIDDEN_SIZE, KV_HEADS * HEAD_DIM, bias=False)
        self.self_attn.v_proj = nn.Linear(HIDDEN_SIZE, KV_HEADS * HEAD_DIM, bias=False)
        self.self_attn.o_proj = nn.Linear(Q_HEADS * HEAD_DIM, HIDDEN_SIZE, bias=False)
        self.self_attn.q_norm = nn.Module()
        self.self_attn.q_norm.weight = nn.Parameter(torch.empty(HEAD_DIM))
        self.self_attn.k_norm = nn.Module()
        self.self_attn.k_norm.weight = nn.Parameter(torch.empty(HEAD_DIM))

        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(HIDDEN_SIZE, INTER_SIZE, bias=False)
        self.mlp.up_proj = nn.Linear(HIDDEN_SIZE, INTER_SIZE, bias=False)
        self.mlp.down_proj = nn.Linear(INTER_SIZE, HIDDEN_SIZE, bias=False)

    def project_context_kv(
        self, ctx_hid: torch.Tensor, inv_freq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """ctx_hid: [T, 2048] -> K_ctx [2, T, 128], V_ctx [2, T, 128]."""
        T = ctx_hid.shape[0]
        k = self.self_attn.k_proj(ctx_hid).view(T, KV_HEADS, HEAD_DIM)
        v = self.self_attn.v_proj(ctx_hid).view(T, KV_HEADS, HEAD_DIM)
        k = rms_norm(k, self.self_attn.k_norm.weight)
        pos = torch.arange(T, device=ctx_hid.device, dtype=torch.float32).unsqueeze(1)  # [T, 1]
        k = apply_neox_rope(k, pos, inv_freq)
        return k.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous()

    def forward(
        self,
        h: torch.Tensor,           # [B, M, 2048]
        anchor_pos: torch.Tensor,  # [B] int64
        k_ctx: torch.Tensor,       # [2, T_ctx, 128]
        v_ctx: torch.Tensor,       # [2, T_ctx, 128]
        inv_freq: torch.Tensor,    # [64]
        ctx_mask: torch.Tensor,    # [B, 1, M, T_ctx] bool (True = allowed)
        blk_mask: torch.Tensor,    # [1, 1, M, M] bool (lower triangular, True = allowed)
    ) -> torch.Tensor:
        B, M, _ = h.shape

        # Attention block
        nrm1 = rms_norm(h, self.input_layernorm.weight)
        dyn_a = self.attention_conv.project_dyn(nrm1)
        x_a = self.attention_conv.apply_stage(nrm1, dyn_a, stage=0, residual=None)

        q = self.self_attn.q_proj(x_a).view(B, M, Q_HEADS, HEAD_DIM)
        kb = self.self_attn.k_proj(x_a).view(B, M, KV_HEADS, HEAD_DIM)
        vb = self.self_attn.v_proj(x_a).view(B, M, KV_HEADS, HEAD_DIM)

        q = rms_norm(q, self.self_attn.q_norm.weight)
        kb = rms_norm(kb, self.self_attn.k_norm.weight)

        # RoPE positions [B, M, 1]
        pos = (anchor_pos.unsqueeze(1) + torch.arange(M, device=h.device).unsqueeze(0)).unsqueeze(-1)
        q = apply_neox_rope(q, pos, inv_freq)   # [B, M, 16, 128]
        kb = apply_neox_rope(kb, pos, inv_freq) # [B, M, 2, 128]

        # Reshape for GQA: 8 Q heads per KV head
        q = q.permute(0, 2, 1, 3)    # [B, 16, M, 128]
        kb = kb.permute(0, 2, 1, 3).repeat_interleave(Q_HEADS // KV_HEADS, dim=1)  # [B, 16, M, 128]
        vb = vb.permute(0, 2, 1, 3).repeat_interleave(Q_HEADS // KV_HEADS, dim=1)  # [B, 16, M, 128]

        kc = k_ctx.repeat_interleave(Q_HEADS // KV_HEADS, dim=0)  # [16, T_ctx, 128]
        vc = v_ctx.repeat_interleave(Q_HEADS // KV_HEADS, dim=0)  # [16, T_ctx, 128]

        o = attention_fp32(q, kc, vc, kb, vb, ctx_mask, blk_mask)
        o = o.to(h.dtype).permute(0, 2, 1, 3).reshape(B, M, Q_HEADS * HEAD_DIM)

        o = self.self_attn.o_proj(o)
        h2 = self.attention_conv.apply_stage(o, dyn_a, stage=1, residual=h)

        # MLP block
        nrm2 = rms_norm(h2, self.post_attention_layernorm.weight)
        dyn_m = self.mlp_conv.project_dyn(nrm2)
        x_m = self.mlp_conv.apply_stage(nrm2, dyn_m, stage=0, residual=None)
        gate = self.mlp.gate_proj(x_m)
        up = self.mlp.up_proj(x_m)
        act = (F.silu(gate.float()) * up.float()).to(h.dtype)
        dn = self.mlp.down_proj(act)
        h3 = self.mlp_conv.apply_stage(dn, dyn_m, stage=1, residual=h2)
        return h3


def attention_fp32(q, kc, vc, kb, vb, ctx_mask, blk_mask):
    # Casting operands alone does not stop autocast from downcasting einsum.
    with torch.amp.autocast(q.device.type, enabled=False):
        scale = 1.0 / math.sqrt(q.shape[-1])
        sc_ctx = (torch.einsum("bhmd,htd->bhmt", q.float(), kc.float()) * scale).masked_fill(~ctx_mask, -torch.inf)
        sc_blk = (torch.einsum("bhmd,bhnd->bhmn", q.float(), kb.float()) * scale).masked_fill(~blk_mask, -torch.inf)
        probs = F.softmax(torch.cat([sc_ctx, sc_blk], dim=-1), dim=-1)
        p_ctx, p_blk = probs.split((kc.shape[1], kb.shape[2]), dim=-1)
        return (torch.einsum("bhmt,htd->bhmd", p_ctx, vc.float())
                + torch.einsum("bhmn,bhnd->bhmd", p_blk, vb.float()))


def fake_quant_q8_row_ste(w: torch.Tensor) -> torch.Tensor:
    """Codebook Q8: BF16 source, FP16 scale rounded before computing codes."""
    with torch.no_grad():
        src = w.to(torch.bfloat16).float()
        sc = (src.abs().amax(dim=-1, keepdim=True) / 127.0).half().float()
        inv = torch.where(sc > 0.0, sc.reciprocal(), 0.0)
        wq = torch.round(src * inv).clamp(-127.0, 127.0) * sc
    if not torch.is_grad_enabled() or not w.requires_grad:
        return wq
    wf = w.float()
    return wq + (wf - wf.detach())


class CandidateSelector(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, hidden: int = HIDDEN_SIZE, rank: int = SELECTOR_RANK):
        super().__init__()
        self.hidden_projection = nn.Linear(hidden, rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.empty(vocab_size, rank))
        self.successor_codebook = nn.Parameter(torch.empty(vocab_size, rank))
        self.qat_codebooks = False

    def project_hidden(self, final_h: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(final_h.device.type, enabled=False):
            return F.linear(final_h.float(), self.hidden_projection.weight.float())

    def edge_scores(
        self, prev_toks: torch.Tensor, sel_h: torch.Tensor, cand_ids: torch.Tensor
    ) -> torch.Tensor:
        """Compute bilinear edge score dot(pred[prev] * sel_h, succ[cand]).
        prev_toks: [...], sel_h: [..., 256], cand_ids: [..., K] -> returns [..., K] float32.
        """
        pred = self.predecessor_codebook[prev_toks]
        succ = self.successor_codebook[cand_ids]
        if self.qat_codebooks:
            pred = fake_quant_q8_row_ste(pred)
            succ = fake_quant_q8_row_ste(succ)
        with torch.amp.autocast(sel_h.device.type, enabled=False):
            q = pred.float() * sel_h.float()
            return torch.einsum("...r,...kr->...k", q, succ.float())


class DFlash2DraftModel(nn.Module):
    def __init__(self, num_layers: int = NUM_LAYERS):
        super().__init__()
        self.num_layers = int(num_layers)
        self.expanded_layer_indices: set[int] = set()
        self.fc = nn.Linear(5 * HIDDEN_SIZE, HIDDEN_SIZE, bias=False)
        self.hidden_norm = nn.Module()
        self.hidden_norm.weight = nn.Parameter(torch.empty(HIDDEN_SIZE))
        self.layers = nn.ModuleList([DFlashLayer() for _ in range(self.num_layers)])
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.empty(HIDDEN_SIZE))
        self.candidate_selector = CandidateSelector()

        inv_freq = torch.tensor(
            [1.0 / (ROPE_THETA ** (2.0 * j / HEAD_DIM)) for j in range(HEAD_DIM // 2)],
            dtype=torch.float32,
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def load_from_safetensors(self, path: str, device: torch.device, dtype: Optional[torch.dtype] = None) -> None:
        # Default to the module's parameter dtype on copy; do not round FP32
        # master weights through the compute dtype (FP16 on T4).
        with safe_open(path, framework="pt", device=str(device)) as f:
            sd = {k: f.get_tensor(k) for k in f.keys()}
            if dtype is not None:
                sd = {k: v.to(dtype) for k, v in sd.items()}
        src_layer_ids = sorted({int(k.split(".")[1]) for k in sd.keys() if k.startswith("layers.")})
        src_n = len(src_layer_ids)
        if src_n == self.num_layers:
            missing, unexpected = self.load_state_dict(sd, strict=True)
            assert not missing and not unexpected, (missing, unexpected)
            return
        if src_n < self.num_layers and src_n > 0:
            # Identity-residual depth expansion (exact function-preserving init at step 0):
            # interleave extra identity layers (zeroed o_proj & down_proj) so output == src_n model.
            extra = self.num_layers - src_n
            # Spread extra layers across interior positions (after src layers 1..src_n-1).
            insert_after = set()
            for e in range(extra):
                pos = min(src_n - 1, max(0, int(round((e + 1) * src_n / (extra + 1))) - 1))
                while pos in insert_after and pos < src_n - 1:
                    pos += 1
                insert_after.add(pos)
            # Build mapping: list of (src_idx, is_identity_clone)
            plan: List[Tuple[int, bool]] = []
            added = 0
            for s_idx in range(src_n):
                plan.append((s_idx, False))
                if s_idx in insert_after and added < extra:
                    plan.append((s_idx, True))
                    added += 1
            while len(plan) < self.num_layers:
                plan.append((src_n - 1, True))

            new_sd = {k: v for k, v in sd.items() if not k.startswith("layers.")}
            self.expanded_layer_indices = {dst_idx for dst_idx, (_, is_id) in enumerate(plan) if is_id}
            for dst_idx, (src_idx, is_id) in enumerate(plan):
                src_pref = f"layers.{src_idx}."
                dst_pref = f"layers.{dst_idx}."
                for k, v in sd.items():
                    if k.startswith(src_pref):
                        sub = k[len(src_pref):]
                        t = v.clone()
                        if is_id and sub in ("self_attn.o_proj.weight", "mlp.down_proj.weight"):
                            t.zero_()
                        new_sd[dst_pref + sub] = t
            missing, unexpected = self.load_state_dict(new_sd, strict=True)
            assert not missing and not unexpected, (missing, unexpected)
            return
        raise ValueError(f"Cannot load {src_n}-layer checkpoint into {self.num_layers}-layer DFlash2DraftModel")

    def export_state_dict_bf16(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous() for k, v in self.state_dict().items()}

    def build_context_kv(self, ctx_h_cat: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """ctx_h_cat: [T_ctx, 10240] -> list of 5 (K_ctx [2, T, 128], V_ctx [2, T, 128])."""
        ctx_hid = rms_norm(self.fc(ctx_h_cat), self.hidden_norm.weight)
        return [layer.project_context_kv(ctx_hid, self.inv_freq) for layer in self.layers]

    def forward_blocks(
        self,
        anchor_toks: torch.Tensor,  # [B] int64
        anchor_pos: torch.Tensor,   # [B] int64
        ctx_kv: List[Tuple[torch.Tensor, torch.Tensor]],
        embed_weight: torch.Tensor, # [V, 2048] frozen
        block_size: int = BLOCK_SIZE,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run 5 DFlash2 layers on B blocks in parallel.
        Returns:
          final_h: [B, block_size-1, 2048] (rows 1..block_size-1 after final norm)
          sel_h:   [B, block_size-1, 256]
        """
        B = anchor_toks.shape[0]
        M = block_size
        device = anchor_toks.device
        T_ctx = ctx_kv[0][0].shape[1]

        tok_blk = torch.full((B, M), MASK_TOKEN_ID, dtype=torch.long, device=device)
        tok_blk[:, 0] = anchor_toks
        h = F.embedding(tok_blk, embed_weight)  # [B, M, 2048]

        # Exact sliding-window context mask: key t is visible to row m at pos=p+m iff
        # t < p and t >= max(0, p + m - (SLIDING_WINDOW - 1)).
        t_idx = torch.arange(T_ctx, device=device).view(1, 1, 1, T_ctx)
        p_col = anchor_pos.view(B, 1, 1, 1)
        m_col = torch.arange(M, device=device).view(1, 1, M, 1)
        row_start = (p_col + m_col - (SLIDING_WINDOW - 1)).clamp(min=0)
        ctx_mask = (t_idx < p_col) & (t_idx >= row_start)  # [B, 1, M, T_ctx]

        blk_mask = torch.tril(torch.ones((M, M), dtype=torch.bool, device=device)).view(1, 1, M, M)

        for layer, (kc, vc) in zip(self.layers, ctx_kv):
            h = layer(h, anchor_pos, kc, vc, self.inv_freq, ctx_mask, blk_mask)

        final_h = rms_norm(h[:, 1:, :], self.norm.weight)  # [B, M-1, 2048]
        sel_h = self.candidate_selector.project_hidden(final_h)  # [B, M-1, 256]
        return final_h, sel_h

    @torch.no_grad()
    def greedy_draft_with_selector(
        self,
        anchor_toks: torch.Tensor,  # [B]
        logits: torch.Tensor,       # [B, K, V]
        sel_h: torch.Tensor,        # [B, K, 256]
        top_k: int = SELECTOR_TOP_K,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (raw_argmax [B, K], selector_path [B, K]) matching df_selector_path."""
        top_vals, top_ids = torch.topk(logits.float(), k=top_k, dim=-1)  # [B, K, top_k]
        raw_argmax = top_ids[:, :, 0]
        B, K, _ = top_ids.shape
        out = torch.empty((B, K), dtype=torch.long, device=logits.device)
        prev = anchor_toks.long()
        for step in range(K):
            edges = self.candidate_selector.edge_scores(prev, sel_h[:, step, :], top_ids[:, step, :])
            scores = top_vals[:, step, :] + edges
            best = scores.argmax(dim=-1)
            chosen = top_ids[:, step, :].gather(1, best.unsqueeze(1)).squeeze(1)
            out[:, step] = chosen
            prev = chosen
        return raw_argmax, out


@torch.no_grad()
def evaluate_dflash_on_traces(
    model: DFlash2DraftModel,
    seqs: List[TraceSeq],
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    device: torch.device,
    stride: int = 4,
    batch_anchors: int = 64,
    block_size: int = BLOCK_SIZE,
    max_batches_per_seq: Optional[int] = None,
) -> Dict[str, object]:
    """Evaluate exact expected accepted tokens R (both raw argmax and selector) + survival curve."""
    model.eval()
    K = block_size - 1
    tot_anchors = 0
    sum_r_raw = 0.0
    sum_r_sel = 0.0
    surv_raw = np.zeros(K, dtype=np.int64)
    surv_sel = np.zeros(K, dtype=np.int64)
    marg_raw = np.zeros(K, dtype=np.int64)
    marg_sel = np.zeros(K, dtype=np.int64)

    for seq in seqs:
        L = seq.prompt_len + seq.gen_len
        if seq.gen_len <= K:
            continue
        ctx_h = seq.dequant_ctx_hid(device=device, dtype=embed_weight.dtype)
        ctx_kv = model.build_context_kv(ctx_h)
        # Valid anchor positions p: prompt_len .. L - 1 - K (full K=7 future tokens available)
        stop = L - K
        if max_batches_per_seq is not None:
            # Include the longest available anchor in a smoke-test batch.
            start_pos = max(seq.prompt_len, stop - max_batches_per_seq * batch_anchors * stride)
        else:
            start_pos = seq.prompt_len
        anchors = list(range(start_pos, stop, stride))
        if not anchors:
            continue
        toks_t = torch.from_numpy(seq.tokens).to(device=device, dtype=torch.long)

        for start in range(0, len(anchors), batch_anchors):
            batch = anchors[start : start + batch_anchors]
            if max_batches_per_seq is not None:
                # Fill the batch even if the longest context has few targets.
                batch += [batch[-1]] * (batch_anchors - len(batch))
            ap = torch.tensor(batch, dtype=torch.long, device=device)
            at = toks_t[ap]
            final_h, sel_h = model.forward_blocks(at, ap, ctx_kv, embed_weight, block_size=block_size)
            logits = F.linear(final_h, lm_head_weight)  # [B, K, V]
            raw_pred, sel_pred = model.greedy_draft_with_selector(at, logits, sel_h)

            # Ground truth tokens[p+1 .. p+K]
            offs = torch.arange(1, K + 1, device=device).unsqueeze(0)
            gt = toks_t[ap.unsqueeze(1) + offs]  # [B, K]

            m_raw = (raw_pred == gt)  # [B, K]
            m_sel = (sel_pred == gt)  # [B, K]
            c_raw = torch.cumprod(m_raw.long(), dim=1)
            c_sel = torch.cumprod(m_sel.long(), dim=1)

            B = ap.shape[0]
            tot_anchors += B
            sum_r_raw += float(B + c_raw.sum().item())
            sum_r_sel += float(B + c_sel.sum().item())
            surv_raw += c_raw.sum(dim=0).cpu().numpy()
            surv_sel += c_sel.sum(dim=0).cpu().numpy()
            marg_raw += m_raw.long().sum(dim=0).cpu().numpy()
            marg_sel += m_sel.long().sum(dim=0).cpu().numpy()

    denom = max(1, tot_anchors)
    return {
        "n_anchors": tot_anchors,
        "R_raw": sum_r_raw / denom,
        "R_sel": sum_r_sel / denom,
        "surv_raw": (surv_raw / denom).tolist(),
        "surv_sel": (surv_sel / denom).tolist(),
        "marg_raw": (marg_raw / denom).tolist(),
        "marg_sel": (marg_sel / denom).tolist(),
    }
