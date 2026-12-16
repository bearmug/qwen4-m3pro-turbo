"""CPU sparse QSA parity tests; no checkpoint files or GPU required."""
import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from tools.counterfactual_lora import qwen4_cuda_trunk as trunk


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def make_attn(top_k=512, index_format="bf16"):
    rng = torch.Generator().manual_seed(7)
    cfg = replace(trunk.TrunkConfig.tiny(hid=32), qsa_top_k=top_k)

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    def packed(n, k):
        words = torch.randint(-(1 << 31), 1 << 31, (n, k // 8), generator=rng, dtype=torch.int32)
        scales = (rand(n, 1) * 0.02).bfloat16()
        return trunk.PackedWeight(words, scales, -7.5 * scales, k)

    def linear(n, k, name):
        return trunk.PackedLinear(packed(n, k), name)

    source = {}
    if index_format is not None:
        prefix = "indexer.index_qk_proj."
        source["indexer.q_layernorm.weight"] = (rand(128) * 0.2).bfloat16()
        source["indexer.k_layernorm.weight"] = (rand(128) * 0.2).bfloat16()
        if index_format == "bf16":
            source[prefix + "weight"] = (rand(640, 32) * 0.2).bfloat16()
        else:
            pw = packed(640, 32)
            source.update({prefix + "weight": pw.w, prefix + "scales": pw.s, prefix + "biases": pw.b})
    indexer = trunk._load_qsa_indexer(trunk.DictSource(source), "indexer", cfg.hid)
    attn = trunk.QsaAttn(cfg, linear(128, 32, "q"), linear(32, 32, "k"), linear(32, 32, "v"),
                        linear(32, 64, "o"), rand(16) * 0.1, rand(16) * 0.1, indexer)
    return attn, rand


@pytest.mark.parametrize("length,top_k,index_format", [
    (2048, 512, "bf16"), (2051, 512, "packed"), (2100, 525, "packed"), (2100, 512, None),
])
@torch.no_grad()
def test_dense_fallback_is_exact(length, top_k, index_format):
    attn, rand = make_attn(top_k, index_format)
    x = rand(1, length, 32)
    actual = attn(x, torch.float32)
    dense = attn(x, torch.float32, use_sparse=False)
    assert torch.equal(actual, dense)


@pytest.mark.parametrize("index_format", ["packed", "bf16"])
def test_indexer_matches_explicit_reference(index_format):
    attn, rand = make_attn(index_format=index_format)
    indexer = attn.indexer
    x = rand(2, 15, 32).requires_grad_()
    assert not list(indexer.parameters())
    iq, bk = indexer(x, torch.arange(15))
    assert not iq.requires_grad and not bk.requires_grad

    def norm_rope(row, w, pos):
        scale = 1.0 / math.sqrt(1e-6 + sum(float(z) ** 2 for z in row) / 128)
        normed = row * scale * (1.0 + w)
        result = normed.clone()
        for j in range(32):
            angle = pos / 1e7 ** (2 * j / 64)
            c, s = math.cos(angle), math.sin(angle)
            result[j] = normed[j] * c - normed[j + 32] * s
            result[j + 32] = normed[j + 32] * c + normed[j] * s
        return result

    if index_format == "packed":
        packed = indexer.packed
        codes = torch.tensor([[((int(word) >> shift) & 15) for word in row for shift in range(0, 32, 4)]
                              for row in packed.w])
        weight = codes * packed.s.float() + packed.b.float()
    else:
        weight = indexer.weight.float()
    raw = (x.detach() @ weight.T).reshape(2, 15, 5, 128)
    ref_q = torch.empty_like(iq)
    ref_k = torch.empty_like(bk)
    ref_s = torch.full((2, 15, 3), -torch.inf)
    ref_scores_from_rounded_keys = ref_s.clone()
    for batch in range(2):
        for b in range(3):
            start = b * 4
            mean = sum(row.half().float() for row in raw[batch, start:start + 4, 4]) / 4
            ref_k[batch, b] = norm_rope(mean, indexer.kn, start).half().float()
        for t in range(15):
            for h in range(4):
                ref_q[batch, t, h] = norm_rope(raw[batch, t, h], indexer.qn, t)
            for b in range((t + 1) // 4):
                ref_s[batch, t, b] = sum(max(0.0, float(torch.dot(head, ref_k[batch, b])))
                                         for head in ref_q[batch, t]) / math.sqrt(128)
                ref_scores_from_rounded_keys[batch, t, b] = sum(max(0.0, float(torch.dot(head, bk[batch, b])))
                                                               for head in ref_q[batch, t]) / math.sqrt(128)
    torch.testing.assert_close(iq, ref_q, rtol=2e-6, atol=1e-6)
    # Independent FP32 reductions/trig can straddle the FP16 rounding midpoint.
    ref_half = ref_k.half()
    assert (bk >= torch.nextafter(ref_half, torch.full_like(ref_half, -torch.inf))).all()
    assert (bk <= torch.nextafter(ref_half, torch.full_like(ref_half, torch.inf))).all()
    scores = indexer.scores(iq, bk, torch.arange(15))
    torch.testing.assert_close(scores, ref_s, rtol=0, atol=2e-3)
    torch.testing.assert_close(scores, ref_scores_from_rounded_keys, rtol=2e-6, atol=1e-6)


@torch.no_grad()
def test_sparse_selected_attention_and_causality():
    attn, rand = make_attn()
    # Zero scores force ties. The oldest 512 blocks win, so the newly complete
    # block at t=2051 is not attended, but partial tails at 2052–2054 must be.
    attn.indexer.weight.zero_()
    x = rand(2, 2100, 32)
    out = attn(x, torch.float32)
    cfg = attn.cfg
    pos = torch.arange(x.shape[1])
    q, gate = attn.q_proj(x, torch.float32).reshape(2, -1, 4, 32).split(16, dim=-1)
    k = attn.k_proj(x, torch.float32).reshape(2, -1, 2, 16)
    v = attn.v_proj(x, torch.float32).reshape_as(k)
    q = trunk.apply_rope(trunk.rms1p(q, attn.qn), pos, attn.inv_freq)
    k = trunk.apply_rope(trunk.rms1p(k, attn.kn), pos, attn.inv_freq).half().float()
    v = v.half().float()
    for t in (2051, 2052, 2053, 2054, 2055, 2099):
        ids = list(range(2048)) + list(range(((t + 1) // 4) * 4, t + 1))
        rows = []
        for h in range(cfg.qsa_hq):
            kk, vv = k[:, ids, h // 2], v[:, ids, h // 2]
            probs = ((kk * q[:, t:t + 1, h]).sum(-1) / 4).softmax(-1)
            rows.append((probs.unsqueeze(-1) * vv).sum(1))
        gated = torch.stack(rows, dim=1) * gate[:, t].sigmoid()
        ref = attn.o_proj(gated.flatten(1), torch.float32)
        torch.testing.assert_close(out[:, t], ref, atol=3e-7, rtol=2e-5)
    dense = attn(x, torch.float32, use_sparse=False)
    assert not torch.equal(out[:, 2051:], dense[:, 2051:])

    # With real indexer scores, perturb the token that would complete the tail.
    attn, _ = make_attn()
    t = 2054
    before = attn(x, torch.float32)
    x[:, t + 1] += 20 * rand(2, 32)
    after = attn(x, torch.float32)
    assert (before[:, :t + 1] - after[:, :t + 1]).abs().max().item() == 0.0


def test_topk_uses_scores_and_breaks_threshold_ties_by_index():
    scores = torch.tensor([[0.0, 3.0, 1.0, 2.0, 2.0, 9.0, 2.0, -torch.inf]])
    assert trunk.QsaIndexer.select(scores, 4).tolist() == [[1, 5, 3, 4]]


def test_sparse_lora_backward_with_checkpoint(monkeypatch):
    attn, rand = make_attn(index_format="packed")
    projections = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
    for layer in projections:
        layer.lora = trunk.LoraAdapter(layer.K, layer.N, r=4)
        # B starts at zero in training. Seed it nonzero here to test gradients
        # of both A and B on this first backward pass.
        with torch.no_grad():
            layer.lora.B.copy_(rand(layer.N, 4) * 0.01)

    sdpa = F.scaled_dot_product_attention
    gathered = []

    def bounded_sdpa(q, k, v, **kwargs):
        mask = kwargs.get("attn_mask")
        if mask is None:
            assert q.shape[-2] == k.shape[-2] == 2051
        else:
            assert q.shape[0] <= trunk.QSA_QUERY_CHUNK  # B = 1
            assert k.shape[-2] == v.shape[-2] == 512 * 4 + 3
            assert mask.numel() <= trunk.QSA_QUERY_CHUNK * (512 * 4 + 3)
            gathered.append(q.shape[0])
        return sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", bounded_sdpa)
    x = rand(1, 2560, 32).requires_grad_()
    out = checkpoint(attn, x, torch.float32, use_reentrant=False)
    assert sum(gathered) == 2560 - 2051
    # Only use rows that actually drop complete blocks in the loss.
    (out[:, 2051:] * rand(1, 509, 32)).mean().backward()
    assert len(gathered) > math.ceil((2560 - 2051) / trunk.QSA_QUERY_CHUNK)
    for layer in projections:
        for p in (layer.lora.A, layer.lora.B):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
    assert x.grad is not None and torch.isfinite(x.grad).all()
