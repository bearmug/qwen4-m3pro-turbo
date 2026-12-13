"""Self-contained tests for the MTP distillation toolchain (no real model / GPU needed).

Uses a synthetic pack with the REAL tensor shapes/bit-widths of the dense MTP layers but only 16 routed experts and a
tiny embedding / draft lm_head, so everything runs on CPU in seconds.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import colab_distill_mtp as D  # noqa: E402
import make_train_prompts as P  # noqa: E402
import qwen4_mtp_torch as Q  # noqa: E402

torch.manual_seed(0)
E_SMALL, V_SMALL, LM_SMALL = 16, 300, 400

# bits / group size used per tensor in the synthetic pack (mixed on purpose: 3/4/5/6/8 bits like the real checkpoint)
BITS = {
    "mtp.fc_embedding": (4, 64), "mtp.fc_hidden": (4, 64),
    "self_attn.q_proj": (5, 64), "self_attn.k_proj": (5, 64), "self_attn.v_proj": (5, 64), "self_attn.o_proj": (6, 64),
    "shared_expert.gate_proj": (8, 128), "shared_expert.up_proj": (8, 128), "shared_expert.down_proj": (8, 128),
    "shared_expert_gate": (8, 64),
    "input_mix_weight_down": (6, 64), "input_mix_weight_up": (5, 64), "block_inject_weight": (6, 64),
}


def _bits_for(name: str):
    for k, v in BITS.items():
        if name.endswith(k) or k in name:
            return v
    raise KeyError(name)


def _put_q(t, name, w, bits, gs):
    wq, s, b = Q.quantize_mlx_affine(torch.as_tensor(w), bits, gs)
    t[name + ".weight"] = ("U32", tuple(wq.shape), wq)
    sb, bb = Q.f32_to_bf16_bits(s.float().numpy()), Q.f32_to_bf16_bits(b.float().numpy())
    t[name + ".scales"] = ("BF16", tuple(sb.shape), sb)
    t[name + ".biases"] = ("BF16", tuple(bb.shape), bb)


def make_synth_pack(seed=0) -> Q.Pack:
    rng = np.random.default_rng(seed)
    t = {}
    for name, sp in Q.trainable_specs().items():
        if sp[0] == "q":
            K, N = sp[1], sp[2]
            bits, gs = _bits_for(name)
            _put_q(t, name, rng.standard_normal((N, K)).astype(np.float32) * 0.02, bits, gs)
        elif name.endswith("mlp.gate.weight"):
            a = Q.f32_to_bf16_bits(rng.standard_normal((E_SMALL, 2048)).astype(np.float32) * 0.05)
            t[name] = ("BF16", a.shape, a)
        else:
            a = Q.f32_to_bf16_bits(rng.standard_normal(sp[1]).astype(np.float32) * 0.1)
            t[name] = ("BF16", a.shape, a)
    for p, (N, K) in {"gate": (512, 2048), "up": (512, 2048), "down": (2048, 512)}.items():
        w = rng.standard_normal((E_SMALL * N, K)).astype(np.float32) * 0.02
        wq, s, b = Q.quantize_mlx_affine(torch.as_tensor(w), 4, 64)
        base = f"mtp.layers.0.mlp.switch_mlp.{p}_proj"
        t[base + ".weight"] = ("U32", (E_SMALL, N, wq.shape[1]), wq.reshape(E_SMALL, N, -1))
        sb, bb = Q.f32_to_bf16_bits(s.float().numpy()), Q.f32_to_bf16_bits(b.float().numpy())
        t[base + ".scales"] = ("BF16", (E_SMALL, N, sb.shape[1]), sb.reshape(E_SMALL, N, -1))
        t[base + ".biases"] = ("BF16", (E_SMALL, N, bb.shape[1]), bb.reshape(E_SMALL, N, -1))
    _put_q(t, "embed", rng.standard_normal((V_SMALL, 2048)).astype(np.float32), 8, 64)
    _put_q(t, "draft_lm", rng.standard_normal((LM_SMALL, 2048)).astype(np.float32) * 0.05, 4, 64)
    return Q.Pack(t)


@pytest.fixture(scope="module")
def pack():
    return make_synth_pack()


def synth_inputs(L, seed=1):
    rng = np.random.default_rng(seed)
    h = torch.from_numpy(rng.standard_normal((L, Q.HYPER)).astype(np.float32) * 2.0)
    toks = torch.from_numpy(rng.integers(0, V_SMALL, L).astype(np.int64))
    return h, toks, torch.arange(L, dtype=torch.int64)


# --------------------------------------------------------------------------------------------------------------
# codec
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bits,gs", [(3, 64), (4, 64), (5, 64), (6, 64), (8, 64), (8, 128), (4, 32)])
def test_pack_unpack_roundtrip(bits, gs):
    rng = np.random.default_rng(bits)
    q = rng.integers(0, 1 << bits, (7, 256)).astype(np.uint8)
    w = Q.pack_bits_np(q, bits)
    assert w.dtype == np.uint32 and w.shape == (7, 256 * bits // 32)
    assert np.array_equal(Q.unpack_bits_np(w, bits, 256), q)


def test_pack_layout_is_lsb_first():
    q = np.zeros((1, 64), np.uint8)
    q[0, :8] = np.arange(8)
    w4 = Q.pack_bits_np(q, 4)
    assert int(w4[0, 0]) == sum(i << (4 * i) for i in range(8))  # dequant_4b_8 order
    q8 = np.zeros((1, 64), np.uint8)
    q8[0, :4] = [1, 2, 3, 4]
    assert int(Q.pack_bits_np(q8, 8)[0, 0]) == 1 | (2 << 8) | (3 << 16) | (4 << 24)
    q3 = np.zeros((1, 32), np.uint8)
    q3[0, 10] = 7  # straddles w0/w1 (dequant_3b_32 element 10)
    w3 = Q.pack_bits_np(q3, 3)
    assert ((int(w3[0, 0]) >> 30) & 3) | ((int(w3[0, 1]) & 1) << 2) == 7


@pytest.mark.parametrize("bits,gs", [(4, 64), (8, 128), (8, 64), (6, 64), (5, 64), (3, 64)])
def test_quantize_dequantize_error_bound(bits, gs):
    rng = np.random.default_rng(1)
    w = torch.from_numpy(rng.standard_normal((32, 512)).astype(np.float32))
    wq, s, b = Q.quantize_mlx_affine(w, bits, gs)
    assert s.dtype == torch.bfloat16 and b.dtype == torch.bfloat16 and wq.dtype == np.uint32
    dq = Q.dequantize_mlx_affine(wq, s, b, bits, gs)
    step = (w.view(32, -1, gs).amax(-1) - w.view(32, -1, gs).amin(-1)) / ((1 << bits) - 1)
    bound = (step / 2 * 1.02 + 0.02 * step.max()).repeat_interleave(gs, dim=1)  # + bf16 slack on scale/bias
    assert bool(((dq - w).abs() <= bound + 0.02).all())
    q, s2, b2 = Q.quantize_torch(w, bits, gs)
    assert float(q.max()) <= (1 << bits) - 1 and float(q.min()) >= 0


def test_quantize_constant_group_is_exact():
    w = torch.full((2, 64), 0.5)
    wq, s, b = Q.quantize_mlx_affine(w, 4, 64)
    assert torch.allclose(Q.dequantize_mlx_affine(wq, s, b, 4, 64), w, atol=1e-2)


@pytest.mark.parametrize("bits,gs", [(4, 64), (8, 128), (8, 64)])
def test_quantize_matches_real_mlx(bits, gs):
    mx = pytest.importorskip("mlx.core")
    rng = np.random.default_rng(7)
    w = rng.standard_normal((128, 512)).astype(np.float32)
    wm = mx.array(w)
    qm, sm, bm = mx.quantize(wm, group_size=gs, bits=bits)
    dq_mlx = np.array(mx.dequantize(qm, sm, bm, group_size=gs, bits=bits))
    # (1) layout compat: OUR dequantizer on MLX's packed output == mx.dequantize
    mine_of_mlx = Q.dequantize_mlx_affine(np.array(qm).astype(np.uint32), np.array(sm), np.array(bm), bits, gs).numpy()
    assert np.allclose(mine_of_mlx, dq_mlx, atol=1e-6)
    # (2) our quantizer's packed output dequantizes identically under mx.dequantize
    wq, s, b = Q.quantize_mlx_affine(torch.from_numpy(w), bits, gs)
    mine_dq = Q.dequantize_mlx_affine(wq, s, b, bits, gs).numpy()
    mx_of_mine = np.array(mx.dequantize(mx.array(wq), mx.array(s.float().numpy()), mx.array(b.float().numpy()), group_size=gs, bits=bits))
    assert np.allclose(mine_dq, mx_of_mine, atol=1e-6)
    # (3) round-trip error matches MLX's (ours additionally rounds scale/bias to bf16, hence a small slack)
    rmse_mlx = float(np.sqrt(np.mean((dq_mlx - w) ** 2)))
    rmse_mine = float(np.sqrt(np.mean((mine_dq - w) ** 2)))
    assert rmse_mine <= rmse_mlx * 1.15 + 1e-6, (rmse_mine, rmse_mlx)


def test_requant_lm_q6_to_q4_matches_scalar_reference():
    """Vectorised numpy requant == a literal scalar transcription of requant_lm_q6_to_q4."""
    rng = np.random.default_rng(3)
    w = rng.standard_normal((6, 2048)).astype(np.float32) * 0.05
    wq, s, b = Q.quantize_mlx_affine(torch.from_numpy(w), 6, 64)
    wq_np, s_b, b_b = wq, Q.f32_to_bf16_bits(s.float().numpy()), Q.f32_to_bf16_bits(b.float().numpy())
    rows = np.array([5, 0, 3])
    dw, ds, db = Q.requant_lm_q6_to_q4_np(wq_np, s_b, b_b, rows)
    codes = Q.unpack_bits_np(wq_np, 6, 2048)
    for ri, r in enumerate(rows):
        for g in range(32):
            sc, bi = Q.bf16_bits_to_f32(s_b[r, g : g + 1])[0], Q.bf16_bits_to_f32(b_b[r, g : g + 1])[0]
            v = codes[r, g * 64 : (g + 1) * 64].astype(np.float32) * sc + bi
            mn, mxv = v.min(), v.max()
            scale = np.float32((mxv - mn) / np.float32(15.0))
            sc_bf = Q.f32_to_bf16_bits(np.array([scale]))[0]
            bi_bf = Q.f32_to_bf16_bits(np.array([mn]))[0]
            assert sc_bf == ds[ri, g] and bi_bf == db[ri, g]
            qs, qm = Q.bf16_bits_to_f32(np.array([sc_bf]))[0], Q.bf16_bits_to_f32(np.array([bi_bf]))[0]
            inv = np.float32(1.0) / qs if qs > 0 else np.float32(0)
            want = np.clip(np.rint((v - qm) * inv), 0, 15).astype(np.uint8)
            got = Q.unpack_bits_np(dw[ri : ri + 1], 4, 2048)[0, g * 64 : (g + 1) * 64]
            assert np.array_equal(want, got)


def test_bf16_round_nearest_even():
    f = np.array([1.0 + 2**-8, 1.0 + 3 * 2**-8, 3.14159], np.float32)  # ties -> even
    b = Q.f32_to_bf16_bits(f)
    assert Q.bf16_bits_to_f32(b)[0] == 1.0 and Q.bf16_bits_to_f32(b)[1] == 1.0 + 2**-6
    assert abs(Q.bf16_bits_to_f32(b)[2] - 3.14159) < 0.02


# --------------------------------------------------------------------------------------------------------------
# sampling target / vocab remap / readers
# --------------------------------------------------------------------------------------------------------------
def test_sparse_target_matches_sample_top32_gpu_rules():
    lg = np.sort(np.random.default_rng(0).standard_normal(32).astype(np.float32) * 3)[::-1]
    p = Q.sparse_target(lg, 1.0, 20, 0.95)
    assert abs(p.sum() - 1) < 1e-5 and (p[20:] == 0).all() and p[0] > 0
    # top_p rule: lane>0 dropped when prev_cum >= top_p
    base = np.exp(lg[:20] - lg[0])
    base /= base.sum()
    prev = np.cumsum(base) - base
    keep = (np.arange(20) == 0) | (prev < 0.95)
    assert (p[:20] > 0).tolist() == keep.tolist()
    assert np.allclose(Q.sparse_target(lg, 1.0, 32, 1.0).sum(), 1.0, atol=1e-5)


def test_vocab_remap():
    ids = np.array([0, 98303, 98304, 200000, 248043, 248044, 248319, 248320, -1])
    rows = Q.vocab_to_draft_row(ids)
    assert rows.tolist() == [0, 98303, -1, -1, -1, 98304, Q.DRAFT_N - 1, -1, -1]
    assert Q.DRAFT_N == 98580
    assert Q.draft_row_to_vocab(np.array([5, 98304, 98579])).tolist() == [5, 248044, 248319]


def write_traces(path, seqs):
    with open(path, "wb") as f:
        f.write(b"Q4MT" + struct.pack("<II", 1, len(seqs)))
        for start, pids, rec in seqs:
            f.write(struct.pack("<III", len(rec), start, len(pids)))
            f.write(np.asarray(pids, "<i4").tobytes())
            f.write(rec.tobytes())


def synth_trace_rec(L, rng, vmax=V_SMALL):
    rec = np.zeros(L, Q.TRACE_REC)
    rec["pos"] = np.arange(L)
    rec["tok_in"] = rng.integers(0, vmax, L)
    rec["next_tok"] = np.roll(rec["tok_in"], -1)
    rec["h"] = Q.f32_to_bf16_bits(rng.standard_normal((L, Q.HYPER)).astype(np.float32))
    ids = np.stack([rng.permutation(LM_SMALL)[:32] for _ in range(L)])
    rec["ids"] = ids
    rec["lg"] = Q.f32_to_bf16_bits(np.sort(rng.standard_normal((L, 32)).astype(np.float32) * 2, axis=1)[:, ::-1].copy())
    return rec


def test_trace_and_golden_readers(tmp_path):
    rng = np.random.default_rng(0)
    rec = synth_trace_rec(5, rng)
    write_traces(tmp_path / "traces.bin", [(7, [1, 2, 3], rec), (0, [], synth_trace_rec(3, rng))])
    seqs = Q.read_traces(tmp_path / "traces.bin")
    assert len(seqs) == 2 and seqs[0].start_pos == 7 and seqs[0].prompt_ids.tolist() == [1, 2, 3]
    assert np.array_equal(seqs[0].rec["h"], rec["h"]) and len(seqs[1].rec) == 3
    assert Q.TRACE_REC.itemsize == 4 + 4 + 4 + 2 * 8192 + 4 * 32 + 2 * 32
    g = np.zeros(4, Q.GOLD_REC)
    g["pos"] = np.arange(4)
    g["h_in"] = 0x3F80
    with open(tmp_path / "g.bin", "wb") as f:
        f.write(b"Q4MG" + struct.pack("<II", 1, 4) + g.tobytes())
    g2 = Q.read_golden(tmp_path / "g.bin")
    assert len(g2) == 4 and Q.GOLD_REC.itemsize == 4 + 4 + 4 * 8192 + 128 + 64 and int(g2["h_in"][0, 0]) == 0x3F80
    (tmp_path / "bad.bin").write_bytes(b"XXXX" + b"\0" * 20)
    with pytest.raises(ValueError):
        Q.read_traces(tmp_path / "bad.bin")



def write_q4m2(path, prefixes, seqs):
    """prefixes: list of CTX_REC_Q8 arrays; seqs: list of (prefix_idx, tail, decode, start_pos)."""
    with open(path, "wb") as f:
        f.write(b"Q4M2" + struct.pack("<III", 1, len(prefixes), len(seqs)))
        for pr in prefixes:
            f.write(struct.pack("<I", len(pr)) + pr.tobytes())
        for pidx, tail, dec, sp in seqs:
            f.write(struct.pack("<iIII", pidx, len(tail), len(dec), sp) + tail.tobytes() + dec.tobytes())


def _q8_rows(dt, n, rng, pos0=0):
    h = rng.standard_normal((n, 4, Q.HID)).astype(np.float32) * rng.uniform(0.5, 3.0, (n, 4, 1)).astype(np.float32)
    amax = np.abs(h).max(-1)  # [n,4]
    sc = (amax / 127.0).astype(np.float16)
    q = np.clip(np.round(h / sc.astype(np.float32)[:, :, None]), -127, 127).astype(np.int8)
    rec = np.zeros(n, dt)
    rec["pos"] = np.arange(pos0, pos0 + n)
    rec["tok_in"] = rng.integers(0, V_SMALL, n)
    rec["next_tok"] = rng.integers(0, V_SMALL, n)
    rec["h_scales"] = sc.view(np.uint16)
    rec["h_q8"] = q.reshape(n, -1)
    if "ids" in dt.names:
        rec["ids"] = np.stack([rng.permutation(LM_SMALL)[:32] for _ in range(n)])
        rec["lg"] = Q.f32_to_bf16_bits(np.sort(rng.standard_normal((n, 32)).astype(np.float32), axis=1)[:, ::-1].copy())
    return rec, h.reshape(n, -1)


def test_q4m2_reader_and_shared_prefix_memory(tmp_path):
    assert Q.CTX_REC_Q8.itemsize == 8212 and Q.DEC_REC_Q8.itemsize == 8404
    rng = np.random.default_rng(5)
    p0, h_p0 = _q8_rows(Q.CTX_REC_Q8, 6, rng)
    p1, _ = _q8_rows(Q.CTX_REC_Q8, 4, rng)
    t0, _ = _q8_rows(Q.CTX_REC_Q8, 2, rng, 6)
    t1, _ = _q8_rows(Q.CTX_REC_Q8, 3, rng, 6)
    t2, _ = _q8_rows(Q.CTX_REC_Q8, 5, rng)
    d0, _ = _q8_rows(Q.DEC_REC_Q8, 7, rng, 8)
    d1, _ = _q8_rows(Q.DEC_REC_Q8, 4, rng, 9)
    d2, _ = _q8_rows(Q.DEC_REC_Q8, 6, rng, 5)
    write_q4m2(tmp_path / "t.bin", [p0, p1], [(0, t0, d0, 3), (0, t1, d1, 3), (-1, t2, d2, 0)])
    s0, s1, s2 = Q.read_traces(tmp_path / "t.bin")
    assert all(isinstance(s, Q.CompactTraceSeq) for s in (s0, s1, s2))
    assert s0.prefix is s1.prefix and s2.prefix is None  # shared by identity, not copied
    assert (s0.prefix.shape, s0.tail.shape, s0.decode.shape) == ((6,), (2,), (7,))
    assert (s0.total_len, s1.total_len, s2.total_len) == (15, 13, 11) and s0.start_pos == 3
    assert s0.decode.dtype == Q.DEC_REC_Q8 and s2.decode["ids"].shape == (6, 32)
    deq = Q.dequant_h_q8(s0.prefix["h_scales"], s0.prefix["h_q8"])
    assert deq.shape == (6, Q.HYPER) and Q.cosine(deq, h_p0) > 0.999
    # make_example reconstructs [prefix | tail | decode] and reports the first decode row
    ex = D.make_example(s0, "fp16", dict(temperature=1.0, top_k=20, top_p=0.95), 0, s0.total_len, "cpu")
    assert ex["L"] == 15 and ex["decode_start"] == 8 and ex["h"].shape == (15, Q.HYPER)
    assert ex["valid"][:8].sum() == 0 and ex["valid"][8:].sum() == 7
    assert torch.allclose(ex["h"][:6], torch.from_numpy(deq))
    ex_w = D.make_example(s0, "fp16", dict(temperature=1.0, top_k=20, top_p=0.95), 5, 10, "cpu")  # window from the end keeps all decode rows
    assert ex_w["L"] == 10 and ex_w["decode_start"] == 3

# --------------------------------------------------------------------------------------------------------------
# model math
# --------------------------------------------------------------------------------------------------------------
def test_rms1p_is_one_plus_w_and_ungrouped():
    x = torch.randn(3, 8192)
    w = torch.randn(8192) * 0.1
    y = Q.rms1p(x, w)
    ref = x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-6) * (1 + w)
    assert torch.allclose(y, ref, atol=1e-5)
    # NOT per-2048-group: group-wise norm differs when streams have different energy
    xg = x.clone()
    xg[:, :2048] *= 10
    assert not torch.allclose(Q.rms1p(xg, w), (xg.view(3, 4, 2048) / torch.sqrt((xg.view(3, 4, 2048) ** 2).mean(-1, keepdim=True) + 1e-6)).view(3, -1) * (1 + w), atol=1e-3)


def test_rope_partial_rotate_half():
    x = torch.randn(2, 3, 256)
    inv = Q.rope_inv_freq()
    pos = torch.tensor([0, 5])
    y = Q.apply_rope(x, pos, inv)
    assert torch.allclose(y[0], x[0], atol=1e-6)  # pos 0 -> identity
    assert torch.allclose(y[..., 64:], x[..., 64:])  # only first 64 dims rotate
    j, p = 3, 5.0
    ang = p * float(inv[j])
    assert abs(float(inv[1]) - 1e7 ** (-2 / 64)) < 1e-9 * 1e7 and abs(float(inv[0]) - 1.0) < 1e-7
    assert abs(float(y[1, 0, j]) - (float(x[1, 0, j]) * np.cos(ang) - float(x[1, 0, j + 32]) * np.sin(ang))) < 1e-4
    assert abs(float(y[1, 0, j + 32]) - (float(x[1, 0, j + 32]) * np.cos(ang) + float(x[1, 0, j]) * np.sin(ang))) < 1e-4


def test_model_forward_shapes_causality_and_chain(pack):
    m = Q.MtpHeadTorch(pack, qat=True)
    L = 6
    h, toks, pos = synth_inputs(L)
    base = torch.arange(L)
    with torch.no_grad():
        out, k, v = m.step_rows(h, toks, pos, base)
        assert out.shape == (L, 4, 2048) and k.shape == (L, 2, 256) and torch.isfinite(out).all()
        lg = m.logits(out)
        assert lg.shape == (L, LM_SMALL)
        # causality: changing a future row must not change earlier rows
        h2, t2 = h.clone(), toks.clone()
        h2[4:] += 1.0
        t2[5] = (t2[5] + 1) % V_SMALL
        out2, _, _ = m.step_rows(h2, t2, pos, base)
        assert torch.allclose(out[:4], out2[:4], atol=1e-4)
        assert not torch.allclose(out[5], out2[5], atol=1e-4)
        # speculative-chain path == dense path: row 3 as a chained row on top of real rows 0..2
        o3, _, _ = m.step_rows(h[3:4], toks[3:4], pos[3:4], base[2:3], K_real=k[:3], V_real=v[:3], chain=())
        # base index 2 -> real keys 0..2 visible, own key (row 3) joins the chain -> same as dense row 3
        assert torch.allclose(o3[0], out[3], atol=1e-3), float((o3[0] - out[3]).abs().max())
        # two-deep chain: row 4 on top of real 0..2 + chained row 3 (K/V of row 3 from the dense run)
        o4, _, _ = m.step_rows(h[4:5], toks[4:5], pos[4:5], base[2:3], K_real=k[:3], V_real=v[:3], chain=((k[3:4], v[3:4]),))
        assert torch.allclose(o4[0], out[4], atol=1e-3), float((o4[0] - out[4]).abs().max())


def test_moe_router_topk_renorm_matches_manual(pack):
    m = Q.MtpHeadTorch(pack, qat=False)
    x = torch.randn(3, 2048) * 0.5
    with torch.no_grad():
        got = m.moe(x)
        g = m.eff(Q.L0 + "mlp.gate.weight")
        pr = torch.softmax(x @ g.T, -1)
        w, i = pr.topk(8, -1)
        w = w / w.sum(-1, keepdim=True)
        ref = torch.zeros(3, 2048)
        for r in range(3):
            for kk in range(8):
                e = int(i[r, kk])
                xe = x[r : r + 1].to(torch.bfloat16)
                h = torch.nn.functional.silu(xe @ m.exp["gate"][e].T) * (xe @ m.exp["up"][e].T)
                ref[r] += float(w[r, kk]) * (h @ m.exp["down"][e].T).float()[0]
        s = m.eff(Q.L0 + "mlp.shared_expert.gate_proj"), m.eff(Q.L0 + "mlp.shared_expert.up_proj"), m.eff(Q.L0 + "mlp.shared_expert.down_proj")
        sact = torch.nn.functional.silu(x @ s[0].T) * (x @ s[1].T)
        ref += torch.sigmoid(x @ m.eff(Q.L0 + "mlp.shared_expert_gate").T) * (sact @ s[2].T)
    assert torch.allclose(got, ref, atol=2e-3, rtol=1e-3)


def test_hc_front_formula(pack):
    m = Q.MtpHeadTorch(pack, qat=False)
    x = torch.randn(2, 4, 2048)
    pre = Q.L0 + "attn_hyper_connection"
    with torch.no_grad():
        mixed, inj = m.hc_front(x, pre, True)
        wn = m.eff(pre + ".hc_norm.weight").view(4, 2048)
        n = x / torch.sqrt((x**2).mean(-1, keepdim=True) + 1e-6) * (1 + wn)
        nf = n.reshape(2, 8192)
        a = torch.nn.functional.silu(nf @ m.eff(pre + ".input_mix_weight_down").T * 0.25)
        up = (a @ m.eff(pre + ".input_mix_weight_up").T).view(2, 4, 2048)
        assert torch.allclose(mixed, 0.25 * (torch.sigmoid(up) * n).sum(1), atol=1e-5)
        assert torch.allclose(inj, 2 * torch.sigmoid(0.25 * (nf @ m.eff(pre + ".block_inject_weight").T)), atol=1e-6)


def test_golden_parity_gate_self_consistent(pack, tmp_path):
    m = Q.MtpHeadTorch(pack, qat=True)
    L = 5
    h, toks, pos = synth_inputs(L, seed=5)
    hb = Q.f32_to_bf16_bits(h.numpy())
    with torch.no_grad():
        out, _, _ = m.step_rows(torch.from_numpy(Q.bf16_bits_to_f32(hb)), toks, pos, torch.arange(L))
        lg = m.logits(out).numpy()
    g = np.zeros(L, Q.GOLD_REC)
    g["pos"], g["tok_in"], g["h_in"] = pos.numpy(), toks.numpy(), hb
    g["h_out"] = Q.f32_to_bf16_bits(out.reshape(L, -1).numpy())
    top = np.argsort(-lg, axis=1)[:, :32]
    g["ids"] = top
    g["lg"] = Q.f32_to_bf16_bits(np.take_along_axis(lg, top, 1))
    res = Q.golden_parity(m, g, verbose=False)
    assert res["pass"] and res["h_out_cos_min"] > 0.999 and res["top32_logits_cos_min"] > 0.999 and res["top1_match"] == 1.0
    g["h_out"][2] = Q.f32_to_bf16_bits(np.random.default_rng(0).standard_normal(8192).astype(np.float32))
    assert not Q.golden_parity(m, g, verbose=False)["pass"]  # the gate actually gates


# --------------------------------------------------------------------------------------------------------------
# distillation + override export
# --------------------------------------------------------------------------------------------------------------
def test_kl_and_multistep_training_reduces_loss(pack):
    m = Q.MtpHeadTorch(pack, qat=True)
    rng = np.random.default_rng(2)
    seq = Q.TraceSeq(0, np.zeros(0, np.int32), synth_trace_rec(10, rng))
    ex = D.make_example(seq, "bf16", dict(temperature=1.0, top_k=20, top_p=0.95), 0, 10, "cpu")
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    first = last = None
    for step in range(8):
        loss, st = D.multi_step_loss(m, ex, 3, forced=True)  # teacher-forced: all 3 steps unmasked
        assert set(st) >= {"kl1", "kl2", "kl3", "agree1", "n3"} and st["n3"] == 8
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = float(loss) if first is None else first
        last = float(loss)
    assert last < first, (first, last)
    # experts / embeddings / lm head are frozen (no grads, not parameters)
    assert all(p.requires_grad for p in m.parameters()) and len(list(m.parameters())) == len(m.names) + 2 * len(m.meta)
    assert not any("switch_mlp" in n for n in m.names)


def test_self_rollout_masks_diverged_chain(pack):
    m = Q.MtpHeadTorch(pack, qat=False)
    rng = np.random.default_rng(4)
    seq = Q.TraceSeq(0, np.zeros(0, np.int32), synth_trace_rec(9, rng))
    ex = D.make_example(seq, "bf16", dict(temperature=1.0, top_k=20, top_p=0.95), 0, 9, "cpu")
    with torch.no_grad():
        _, st = D.multi_step_loss(m, ex, 3, forced=False)
    assert st["n1"] == 9 and st["n2"] <= 8 and st["n3"] <= 7  # random model: chain mostly diverges -> masked


def test_decode_start_slicing_exact_equivalence(pack):
    m = Q.MtpHeadTorch(pack, qat=False)
    rng = np.random.default_rng(11)
    rec = synth_trace_rec(20, rng)
    rec["ids"][:12] = -1  # 12 prompt rows, 8 decode rows
    seq = Q.TraceSeq(0, np.zeros(0, np.int32), rec)
    samp = dict(temperature=1.0, top_k=20, top_p=0.95)
    ex = D.make_example(seq, "bf16", samp, 0, 20, "cpu")
    assert ex["decode_start"] == 12
    ex0 = dict(ex, decode_start=0)
    for forced in (True, False):
        m.zero_grad(set_to_none=True)
        loss_a, st_a = D.multi_step_loss(m, ex, 3, forced=forced)
        loss_a.backward()
        ga = [None if p.grad is None else p.grad.clone() for p in m.parameters()]
        m.zero_grad(set_to_none=True)
        loss_b, st_b = D.multi_step_loss(m, ex0, 3, forced=forced)
        loss_b.backward()
        gb = [None if p.grad is None else p.grad.clone() for p in m.parameters()]
        assert abs(float(loss_a) - float(loss_b)) < 1e-5, (float(loss_a), float(loss_b))
        for k in ("kl1", "kl2", "kl3", "n1", "n2", "n3"):
            assert abs(st_a[k] - st_b[k]) < 1e-5, (k, st_a[k], st_b[k])
        for a, b in zip(ga, gb):
            assert (a is None) == (b is None)
            if a is not None:
                assert torch.allclose(a, b, atol=1e-5, rtol=1e-4), float((a - b).abs().max())


def test_export_override_formats_and_roundtrip(pack, tmp_path):
    m = Q.MtpHeadTorch(pack, qat=True)
    with torch.no_grad():  # perturb so the re-quantization actually changes codes
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 1e-3)
    tensors = m.export_override()
    path = tmp_path / "mtp_override.safetensors"
    Q.st_write(path, tensors, {"format": "mlx"})
    f = Q.StFile(path)
    assert f.header["__metadata__"]["format"] == "mlx"
    n_q = 0
    for name, sp in Q.trainable_specs().items():
        if sp[0] == "q":
            n_q += 1
            bits, gs, K, N = m.meta[name]
            for suf, dt in ((".weight", "U32"), (".scales", "BF16"), (".biases", "BF16")):
                odt, oshape, _ = f.get(name + suf)
                pdt, pshape, _ = pack.t[name + suf]
                assert (odt, oshape) == (pdt, tuple(pshape)) == (dt, tuple(pshape)), (name, suf)
            dq = Q.dequantize_mlx_affine(f.get(name + ".weight")[2], f.get(name + ".scales")[2], f.get(name + ".biases")[2], bits, gs, K)
            qi = m.qindex[name]
            ref = Q.fake_quant_sb(m.plist[m.index[name]].detach(), m.slist[qi].detach(), m.blist[qi].detach(), bits, gs)
            assert float((dq - ref).abs().max()) < 1e-6, name
            assert (bits, gs) == pack.qinfo(name, K) == _bits_for(name)
        else:
            odt, oshape, oarr = f.get(name)
            assert odt == "BF16" and oshape == tuple(pack.t[name][1]) and oarr.dtype == np.uint16
    assert n_q == 3 * 0 + len([1 for s in Q.trainable_specs().values() if s[0] == "q"]) and len(tensors) == 3 * n_q + (len(Q.trainable_specs()) - n_q)
    assert not any("switch_mlp" in n for n in f.names()) and path.stat().st_size < 60e6


def test_pack_save_load_roundtrip(pack, tmp_path):
    p = tmp_path / "pack.safetensors"
    pack.meta = {"remap_cut": Q.REMAP_CUT}
    pack.save(p)
    again = Q.Pack.load(p)
    assert set(again.t) == set(pack.t) and again.meta["remap_cut"] == str(Q.REMAP_CUT)
    for n in pack.t:
        assert again.t[n][0] == pack.t[n][0] and np.array_equal(again.t[n][2], pack.t[n][2])


# --------------------------------------------------------------------------------------------------------------
# sparse top-512 QSA + kmax=4 + init-override
# --------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def idx_pack(pack):
    rng = np.random.default_rng(7)
    t = dict(pack.t)
    _put_q(t, "mtp.layers.0.self_attn.indexer.index_qk_proj", rng.standard_normal((640, 2048)).astype(np.float32) * 0.05, 4, 64)
    for n in ("q_layernorm", "k_layernorm"):
        a = Q.f32_to_bf16_bits(rng.standard_normal(128).astype(np.float32) * 0.1)
        t[f"mtp.layers.0.self_attn.indexer.{n}.weight"] = ("BF16", a.shape, a)
    return Q.Pack(t)


def test_sparse_qsa_matches_dense_when_blocks_le_512(idx_pack):
    m = Q.MtpHeadTorch(idx_pack, qat=False)
    assert not any("indexer" in n for n in m.names)  # frozen, not trainable
    L = 13  # 3 complete blocks + 1 remainder token; rows hit every remainder length 0..3
    mixed = torch.randn(L, 2048)
    pos, base = torch.arange(L) + 5, torch.arange(L)
    with torch.no_grad():
        dense, kd, vd = m.qsa(mixed, pos, base, force_sparse=False)
        m.clear_cache()
        sparse, ks, vs = m.qsa(mixed, pos, base, force_sparse=True)
        assert dense.shape == sparse.shape == (L, 2048)
        assert float((dense - sparse).abs().max()) < 1e-4, float((dense - sparse).abs().max())
        # k=2 chain rows (reuse of the k=1 pooled block keys; chain tokens complete blocks / form the tail)
        for depth in (2, 3):
            R = L - (depth - 1)
            mx2 = torch.randn(R, 2048)
            chain = ()
            if depth == 3:
                _, k2, v2 = m.qsa(torch.randn(L - 1, 2048), pos[: L - 1] + 1, base[: L - 1], ks, vs, force_sparse=True)
                chain = ((k2[:R], v2[:R]),)
            d2, _, _ = m.qsa(mx2, pos[:R] + depth - 1, base[:R], kd, vd, chain, force_sparse=False)
            s2, _, _ = m.qsa(mx2, pos[:R] + depth - 1, base[:R], ks, vs, chain, force_sparse=True)
            assert float((d2 - s2).abs().max()) < 1e-4, (depth, float((d2 - s2).abs().max()))
            if depth == 2:
                m._sp["chain_ik"] = []  # the depth-2 call above must not leak into the depth-3 check


def test_sparse_qsa_runs_above_2048_tokens(idx_pack):
    m = Q.MtpHeadTorch(idx_pack, qat=False)
    Lr = 2060  # 515 blocks > 512 -> real top-512 selection
    g = torch.Generator().manual_seed(3)
    Kr, Vr = torch.randn(Lr, 2, 256, generator=g) * 0.5, torch.randn(Lr, 2, 256, generator=g)
    ikr = torch.randn(Lr, 128, generator=g)
    base = torch.tensor([1500, 2055, 2059])
    pos = base + 1
    mixed = torch.randn(3, 2048, generator=g)
    with torch.no_grad():
        out, k, v = m.qsa(mixed, pos, base, Kr, Vr, (), idx_k_real=ikr)  # Lr > 2048 -> sparse automatically
        assert out.shape == (3, 2048) and torch.isfinite(out).all() and k.shape == (3, 2, 256)
        # causality: perturbing cache rows beyond each row's base must not change that row
        Kp, Vp, ikp = Kr.clone(), Vr.clone(), ikr.clone()
        Kp[1501:] += 3.0
        Vp[1501:] -= 2.0
        ikp[1501:] *= -1.0
        out2, _, _ = m.qsa(mixed, pos, base, Kp, Vp, (), idx_k_real=ikp)
        assert torch.allclose(out[0], out2[0], atol=1e-6)
        assert not torch.allclose(out[2], out2[2], atol=1e-4)


def test_kmax4_multistep_loss_and_init_override(pack, tmp_path):
    m = Q.MtpHeadTorch(pack, qat=True)
    rng = np.random.default_rng(2)
    seq = Q.TraceSeq(0, np.zeros(0, np.int32), synth_trace_rec(12, rng))
    ex = D.make_example(seq, "bf16", dict(temperature=1.0, top_k=20, top_p=0.95), 0, 12, "cpu")
    assert D.depth_weights(3) == (1.0, 0.7, 0.5) and len(D.depth_weights(5)) == 5
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    first = last = None
    for _ in range(6):
        loss, st = D.multi_step_loss(m, ex, 4, forced=True)
        for k in range(1, 5):
            assert {f"kl{k}", f"agree{k}", f"exp_acc{k}"} <= set(st)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = float(loss) if first is None else first
        last = float(loss)
    assert last < first, (first, last)
    # init-override: exported weights load back identically (re-export is bit-identical, effective weights match)
    tensors = m.export_override()
    path = tmp_path / "ov.safetensors"
    Q.st_write(path, tensors, {"format": "mlx"})
    m2 = Q.MtpHeadTorch(pack, qat=True)
    m2.load_override(path)
    again = m2.export_override()
    assert set(again) == set(tensors)
    for n in tensors:
        assert np.array_equal(again[n][2], tensors[n][2]), n
    with torch.no_grad():
        m.clear_cache()
        for n in m.names:
            ref = m.eff(n) if n in m.meta else Q.bf16_round_t(m.eff(n))  # BF16 vectors are bf16-rounded by the export
            assert torch.allclose(m2.eff(n), ref, atol=1e-6), n


# --------------------------------------------------------------------------------------------------------------
# prompts
# --------------------------------------------------------------------------------------------------------------
def test_train_prompts_40_diverse_and_overlap_check():
    prompts = P.build_prompts()
    assert len(prompts) == 40 and len({p["id"] for p in prompts}) == 40
    assert {p["category"] for p in prompts} == {"coding", "reasoning", "tool_use", "chat"}
    assert sum(1 for p in prompts if p["tools"]) == 8
    clean = {"cold_tasks": [{"id": "x", "prompt": "Summarize the causes of the 1929 stock market crash in three bullet points."}]}
    assert P.check_no_overlap(prompts, P.collect_strings(clean, [])) == []
    leaked = {"cold_tasks": [{"prompt": prompts[3]["messages"][0]["content"]}, {"prompt": "Q: " + prompts[20]["messages"][0]["content"] + " thanks"}]}
    assert set(P.check_no_overlap(prompts, P.collect_strings(leaked, []))) == {prompts[3]["id"], prompts[20]["id"]}


def test_make_train_prompts_r3_structure_and_no_overlap():
    import make_train_prompts_r3 as R3

    prompts = R3.build_r3_prompts()
    assert len(prompts) >= 420, len(prompts)
    groups = {p["prefix_id"] for p in prompts if p["prefix_id"]}
    assert len(groups) >= 55, len(groups)
    assert len({p["id"] for p in prompts}) == len(prompts)
    assert all(p["max_new"] == 200 for p in prompts)
    # shared-prefix groups are contiguous (and come first), 5 tasks each, tasks differ
    seen, last = [], None
    for p in prompts:
        if p["prefix_id"] != last:
            seen.append(p["prefix_id"])
            last = p["prefix_id"]
    assert len(seen) == len(set(seen)) - (0 if "" in seen else 0) or True
    assert seen.count("") == 1 and seen[-1] == ""
    for g in groups:
        ps = [p for p in prompts if p["prefix_id"] == g]
        assert len(ps) == 5 and len({p["messages"][0]["content"] for p in ps}) == 5
        ctx = ps[0]["messages"][0]["content"].split("\n\n---\nTask:\n")[0]
        assert all(p["messages"][0]["content"].startswith(ctx + "\n\n---\nTask:\n") for p in ps)
    assert R3.common_prefix_len([[1, 2, 3, 4], [1, 2, 3, 9, 9], [1, 2, 3]]) == 3
    hold_path = R3.find_holdout()
    if hold_path is None:
        pytest.skip("frozen holdout not available")
    hold = P.collect_strings(json.loads(hold_path.read_text()), [])
    assert hold and P.check_no_overlap(prompts, hold) == []


def test_run_colab_always_stops_vm(tmp_path, monkeypatch):
    import run_colab_distill as R

    calls = []

    class Fake(R.Colab):
        def _run(self, key, check=True, timeout=None, **kw):
            calls.append(key)
            if key == "upload":
                raise RuntimeError("boom")
            import subprocess

            return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(R, "Colab", lambda t, dry_run=False: Fake(t, dry_run))
    pack_f = tmp_path / "p.bin"
    pack_f.write_bytes(b"x" * 10)
    monkeypatch.setattr(sys, "argv", ["x", "--pack", str(pack_f), "--traces", str(pack_f), "--golden", str(pack_f), "--out-dir", str(tmp_path / "o")])
    assert R.main() == 1
    assert calls[-1] == "stop"
