#!/usr/bin/env python3
"""CPU-only unit tests for tools/pareto_2bit (run: python -m unittest tools/pareto_2bit/test_pareto_2bit.py -v)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import make_calib_prompts as mcp  # noqa: E402
import materialize_3bit_overlay as mat  # noqa: E402
import quant_2bit_core as qc  # noqa: E402

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


def rand_bf16(g: torch.Generator, shape, scale=1.0) -> torch.Tensor:
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)


class TestPacking(unittest.TestCase):
    def test_roundtrip_bits(self):
        g = torch.Generator().manual_seed(1)
        for bits in (2, 3, 4):
            q = torch.randint(0, 1 << bits, (3, 5, 128), generator=g, dtype=torch.int64).to(torch.uint8)
            w = qc.pack_mlx_u32(q, bits)
            self.assertEqual(w.dtype, np.uint32)
            self.assertEqual(w.shape, (3, 5, 128 * bits // 32))
            back = qc.unpack_mlx_u32(w, 128, bits)
            self.assertTrue(torch.equal(back, q), f"bits={bits}")

    def test_matches_reference_bitstream(self):
        """Independent numpy bitstream (LSB-first per row) must equal our packing byte-for-byte."""
        rng = np.random.default_rng(3)
        for bits in (2, 3, 4):
            q = rng.integers(0, 1 << bits, size=(6, 96), dtype=np.uint8)
            stream = ((q[:, :, None] >> np.arange(bits, dtype=np.uint8)) & 1).astype(np.uint8).reshape(6, 96 * bits)
            ref = np.ascontiguousarray(np.packbits(stream, axis=1, bitorder="little")).view(np.uint32)
            self.assertTrue(np.array_equal(qc.pack_mlx_u32(q, bits), ref), f"bits={bits}")
        sys.path.insert(0, str(REPO / "tools" / "mtp_distill"))
        try:
            import qwen4_mtp_torch as ref_mod  # type: ignore
        except Exception:  # noqa: BLE001
            return
        q = rng.integers(0, 8, size=(4, 64), dtype=np.uint8)
        self.assertTrue(np.array_equal(qc.pack_mlx_u32(q, 3), ref_mod.pack_bits_np(q, 3)))
        a = rng.standard_normal((5, 7)).astype(np.float32)
        self.assertTrue(np.array_equal(qc.f32_to_bf16_u16(a), ref_mod.f32_to_bf16_bits(a)))

    def test_bf16(self):
        a = np.array([1.0, -2.5, 3.14159, 1e-3, 65504.0], dtype=np.float32)
        u = qc.f32_to_bf16_u16(a)
        back = qc.bf16_u16_to_f32(u)
        self.assertTrue(np.array_equal(back, torch.from_numpy(a).to(torch.bfloat16).to(torch.float32).numpy()))
        t = qc.bf16_round_t(torch.from_numpy(a))
        self.assertTrue(torch.equal(t, torch.from_numpy(back)))
        self.assertTrue(torch.equal(qc.u16_to_bf16_t(qc.bf16_t_to_u16(torch.from_numpy(a).to(torch.bfloat16))),
                                    torch.from_numpy(a).to(torch.bfloat16)))


class TestRepack(unittest.TestCase):
    def test_zero_error_both_groups(self):
        g = torch.Generator().manual_seed(7)
        K = 256
        for gs in (64, 128):
            q = torch.randint(0, 4, (3, 8, K), generator=g, dtype=torch.int64).to(torch.uint8)
            s = rand_bf16(g, (3, 8, K // gs), 0.05)  # includes negative scales
            b = rand_bf16(g, (3, 8, K // gs), 0.1)
            self.assertTrue(bool((s < 0).any()))
            w2 = qc.pack_mlx_u32(q, 2)
            ref = qc.dequantize_mlx_affine_t(w2, s, b, K, 2, gs)
            w3, s3, b3 = qc.repack_2bit_to_3bit_g64(q, s, b, gs)
            self.assertEqual(w3.shape, (3, 8, K * 3 // 32))
            self.assertEqual(tuple(s3.shape), (3, 8, K // 64))
            got = qc.dequantize_mlx_affine_t(w3, s3, b3, K, 3, 64)
            self.assertEqual(float((ref - got).abs().max()), 0.0, f"gs={gs}")
            if gs == 64:
                self.assertTrue(torch.equal(s3, s))

    def test_rejects_bad_codes(self):
        q = torch.full((1, 64), 5, dtype=torch.uint8)
        with self.assertRaises(ValueError):
            qc.repack_2bit_to_3bit_g64(q, torch.ones(1, 1, dtype=torch.bfloat16), torch.zeros(1, 1, dtype=torch.bfloat16), 64)


class TestQ4MC(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(5)
        n, hid, k, L = 7, 16, 4, 3
        layers = [(rng.standard_normal((n, hid)).astype(np.float16), rng.integers(0, 256, (n, k)).astype(np.uint8),
                   rng.random((n, k)).astype(np.float16)) for _ in range(L)]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "calib.bin"
            qc.write_q4mc(p, layers)
            h, got = qc.read_q4mc(p)
            self.assertEqual(h, {"n_layers": L, "n_tokens": n, "hidden": hid, "top_k": k})
            for (x, i, w), (gx, gi, gw) in zip(layers, got):
                self.assertTrue(np.array_equal(x, gx) and np.array_equal(i, gi) and np.array_equal(w, gw))
            x, i, w = qc.read_q4mc_layer(p, 1)
            self.assertTrue(np.array_equal(x, layers[1][0]) and np.array_equal(i, layers[1][1]) and np.array_equal(w, layers[1][2]))
            with self.assertRaises(IndexError):
                qc.read_q4mc_layer(p, L)
            bad = Path(td) / "bad.bin"
            bad.write_bytes(b"XXXX" + p.read_bytes()[4:])
            with self.assertRaises(ValueError):
                qc.read_q4mc_header(bad)

    def test_split_deterministic(self):
        a, b = qc.split_tokens(100), qc.split_tokens(100)
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
        self.assertEqual(len(a[1]), 10)
        self.assertEqual(len(set(a[0].tolist()) & set(a[1].tolist())), 0)


class TestQuantizers(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(11)
        self.E, self.H, self.I, self.N = 4, 128, 64, 600
        mix = torch.randn(self.H, self.H, generator=g) @ torch.diag(1.0 / (1.0 + torch.arange(self.H).float()) ** 0.7)
        self.x = torch.randn(self.N, self.H, generator=g) @ mix
        self.ids = torch.stack([torch.randperm(self.E, generator=g)[:2] for _ in range(self.N)])
        self.tw = torch.softmax(torch.randn(self.N, 2, generator=g), -1)
        self.Wg = torch.randn(self.E, self.I, self.H, generator=g) * 0.05
        self.Wu = torch.randn(self.E, self.I, self.H, generator=g) * 0.05
        self.Wd = torch.randn(self.E, self.H, self.I, generator=g) * 0.05

    def test_gptq_beats_minmax_on_activation_mse(self):
        xtr, xva = self.x[:400], self.x[400:]
        H = (xtr.T @ xtr / len(xtr))[None].repeat(self.E, 1, 1)
        W = self.Wg
        q, s, b = qc.quantize_linear_gptq_2bit(W, H, 64, counts=torch.full((self.E,), 400), expert_chunk=2)
        qm, sm, bm = qc.quantize_minmax_2bit(W, 64)
        self.assertTrue(set(q.unique().tolist()) <= {0, 1, 2, 3})
        # BF16-exact scales/biases
        self.assertTrue(torch.equal(s, qc.bf16_round_t(s)) and torch.equal(b, qc.bf16_round_t(b)))
        ref = torch.einsum("nh,eih->eni", xva, W)
        err = lambda qq, ss, bb: float((torch.einsum("nh,eih->eni", xva, qc.dequant_codes(qq, ss, bb, 64)) - ref).pow(2).sum())
        self.assertLess(err(q, s, b), err(qm, sm, bm))

    def test_expert_with_few_tokens_uses_fallback(self):
        xtr = self.x[:400]
        H = (xtr.T @ xtr / 400)[None].repeat(self.E, 1, 1)
        H[1] = 0.0  # a dead expert Hessian
        counts = torch.tensor([400, 0, 400, 400])
        q, s, b = qc.quantize_linear_gptq_2bit(self.Wg, H, 64, counts=counts, expert_chunk=4)
        self.assertTrue(torch.isfinite(s).all() and torch.isfinite(b).all())
        # fallback expert is quantized with the shared Hessian: same result as passing H explicitly
        H2 = H.clone()
        H2[1] = H[0]
        q2, _, _ = qc.quantize_linear_gptq_2bit(self.Wg, H2, 64, counts=torch.full((4,), 400), expert_chunk=4)
        self.assertTrue(torch.equal(q[1], q2[1]))

    def test_qat_improves_heldout_swiglu_with_zero_export_diff(self):
        dev = torch.device("cpu")
        tr, va = qc.split_tokens(self.N)
        train = qc.RoutedData(self.x, self.ids, self.tw, tr, self.E, 2, dev)
        val = qc.RoutedData(self.x, self.ids, self.tw, va, self.E, 2, dev)
        hess = train.compute_teacher(self.Wg, self.Wu, self.Wd, hessians=True)
        val.compute_teacher(self.Wg, self.Wu, self.Wd)
        init = qc.stage1_layer((self.Wg, self.Wu, self.Wd), hess, 64, expert_chunk=2)
        gptq_m = val.evaluate(qc.dq_from_init(init, 64))
        mm = {p: qc.quantize_minmax_2bit(W, 64) for p, W in zip(qc.PROJS, (self.Wg, self.Wu, self.Wd))}
        mm_m = val.evaluate(qc.dq_from_init(mm, 64))
        self.assertLess(gptq_m["rel"], mm_m["rel"])
        res = qc.qat_swiglu_layer_2bit(init, train, val, 64, steps=60, lr_w=5e-4, lr_sb=2e-4, eval_every=10)
        m = res["metrics"]
        self.assertAlmostEqual(m["step0_rel"], gptq_m["rel"], places=9)  # step 0 == Stage-1 exactly
        self.assertLess(m["best_rel"], m["step0_rel"])
        self.assertGreater(m["best_cos"], m["step0_cos"])
        self.assertGreater(m["best_step"], 0)
        self.assertEqual(m["export_max_abs_diff"], 0.0)
        # packed export reproduces the reported best val metric
        K = {"gate": self.H, "up": self.H, "down": self.I}

        def dq(e0, e1):
            return tuple(qc.dequantize_mlx_affine_t(res["tensors"][p][0][e0:e1], res["tensors"][p][1][e0:e1],
                                                    res["tensors"][p][2][e0:e1], K[p], 2, 64) for p in qc.PROJS)

        self.assertAlmostEqual(val.evaluate(dq)["rel"], m["best_rel"], places=7)

    def test_fake_quant_matches_reference_forward(self):
        sys.path.insert(0, str(REPO / "tools" / "mtp_distill"))
        try:
            import qwen4_mtp_torch as ref_mod  # type: ignore
        except Exception:  # noqa: BLE001
            self.skipTest("reference module unavailable")
        g = torch.Generator().manual_seed(2)
        w = torch.randn(8, 128, generator=g) * 0.05
        q, s, b = qc.quantize_minmax_2bit(w, 64)
        a = qc.fake_quant_sb_b(w, s, b, 2, 64)
        r = ref_mod.fake_quant_sb(w, s, b, 2, 64)
        self.assertEqual(float((a - r).abs().max()), 0.0)


class TestCalibOverlap(unittest.TestCase):
    def _ref(self, td, obj, name="ref.json"):
        p = Path(td) / name
        p.write_text(json.dumps(obj))
        return mcp.load_reference(p)

    def test_overlap_cases(self):
        long_text = "Write a function that merges overlapping intervals and returns them sorted by start."
        with tempfile.TemporaryDirectory() as td:
            ref = self._ref(td, {"tasks": [{"id": "code_1k_01", "prompt": long_text, "other": {"messages": [{"content": "x" * 10}]}}]})
            clean = [{"id": "calib_a", "text": "Explain how a B-tree rebalances after deletion in detail please."}]
            mcp.check_no_overlap(clean, [ref])
            with self.assertRaises(AssertionError):
                mcp.check_no_overlap([{"id": "code_1k_01", "text": clean[0]["text"]}], [ref])
            with self.assertRaises(AssertionError):  # whitespace/case-insensitive exact text
                mcp.check_no_overlap([{"id": "c", "text": "  " + long_text.upper().replace(" ", "  ")}], [ref])
            with self.assertRaises(AssertionError):  # contained inside a longer reference string
                mcp.check_no_overlap([{"id": "c2", "text": "merges overlapping intervals and returns them sorted"}], [ref])

    def test_real_corpus_is_clean(self):
        cands = mcp.build_candidates()
        self.assertGreaterEqual(len(cands), mcp.MIN_PROMPTS)
        self.assertEqual(len({i for i, _ in cands}), len(cands))
        self.assertEqual(len({mcp.text_hash(t) for _, t in cands}), len(cands))
        refs = [mcp.load_reference(p) for p in (mcp.DEFAULT_RELEASE, mcp.DEFAULT_HOLDOUT) if Path(p).is_file()]
        self.assertTrue(refs, "no reference eval file found")
        mcp.check_no_overlap([{"id": i, "text": t} for i, t in cands], refs)


class TestMaterialize(unittest.TestCase):
    E, O, K = 2, 4, 128

    def _build(self, td: Path, gs: int):
        g = torch.Generator().manual_seed(21)
        base, q2dir = td / "base", td / "q2"
        base.mkdir(), q2dir.mkdir()
        pre = "language_model.model.layers.{l}.mlp.switch_mlp.{p}_proj.{k}"

        def base_triplet(l):
            t = {}
            for p in qc.PROJS:
                t[pre.format(l=l, p=p, k="weight")] = ("U32", (self.E, self.O, self.K * 3 // 32),
                                                     torch.randint(0, 2 ** 31 - 1, (self.E, self.O, self.K * 3 // 32), generator=g).numpy().astype(np.uint32))
                for k in ("scales", "biases"):
                    u = qc.bf16_t_to_u16(rand_bf16(g, (self.E, self.O, self.K // 64)))
                    t[pre.format(l=l, p=p, k=k)] = ("BF16", u.shape, u)
            return t

        embed = qc.bf16_t_to_u16(rand_bf16(g, (4, 8)))
        sh1 = {"language_model.model.embed_tokens.weight": ("BF16", embed.shape, embed), **base_triplet(0)}
        mtp_w = np.arange(12, dtype=np.uint32).reshape(1, 1, 12)
        sh1["mtp.layers.0.mlp.switch_mlp.gate_proj.weight"] = ("U32", mtp_w.shape, mtp_w)
        sh2 = base_triplet(1)
        norm = qc.bf16_t_to_u16(rand_bf16(g, (8,)))
        sh3 = {"language_model.model.norm.weight": ("BF16", norm.shape, norm)}
        wmap = {}
        for fn, sh in (("model-00001.safetensors", sh1), ("model-00002.safetensors", sh2), ("model-00003.safetensors", sh3)):
            qc.st_write(base / fn, sh, metadata={"format": "mlx"})
            wmap.update({n: fn for n in sh})
        (base / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 1}, "weight_map": wmap}))
        (base / "config.json").write_text('{"quantization": {"bits": 3, "group_size": 64}}')
        (base / "tokenizer.json").write_text("{}")
        q2 = {}
        for l in (0, 1):
            tens = {}
            for p in qc.PROJS:
                q = torch.randint(0, 4, (self.E, self.O, self.K), generator=g, dtype=torch.int64).to(torch.uint8)
                s = rand_bf16(g, (self.E, self.O, self.K // gs), 0.05)
                b = rand_bf16(g, (self.E, self.O, self.K // gs), 0.1)
                tens[p] = (qc.pack_mlx_u32(q, 2), s, b)
            q2[l] = tens
            qc.st_write(q2dir / f"layer_{l:02d}.safetensors", qc.layer_tensors_for_file(tens, gs),
                        metadata={"layer": l, "group_size": gs, "bits": 2})
        return base, q2dir, q2, wmap

    def test_end_to_end(self):
        for gs in (64, 128):
            with tempfile.TemporaryDirectory() as t:
                td = Path(t)
                base, q2dir, q2, wmap = self._build(td, gs)
                before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in base.iterdir()}
                out = td / "out"
                rep = mat.materialize(base, q2dir, gs, out, seed=3)
                self.assertEqual(rep["check"]["max_abs_diff"], 0.0)
                self.assertEqual(rep["n_replaced"], 18)
                # base untouched
                self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in base.iterdir()})
                # untouched files are symlinks into base
                self.assertTrue((out / "model-00003.safetensors").is_symlink())
                self.assertTrue((out / "config.json").is_symlink())
                self.assertFalse((out / "model-00001.safetensors").is_symlink())
                idx = json.loads((out / "model.safetensors.index.json").read_text())
                self.assertEqual(idx["weight_map"], wmap)
                # non-target tensors in a rewritten shard are byte-identical (embed + MTP experts)
                for name in ("language_model.model.embed_tokens.weight", "mtp.layers.0.mlp.switch_mlp.gate_proj.weight"):
                    a = qc.StFile(base / wmap[name]).get(name)
                    b = qc.StFile(out / wmap[name]).get(name)
                    self.assertEqual(a[:2], b[:2])
                    self.assertTrue(np.array_equal(a[2], b[2]))
                self.assertEqual(qc.StFile(out / "model-00001.safetensors").metadata, {"format": "mlx"})
                # every replaced projection dequantizes identically to the 2-bit source inside a 3-bit g64 container
                for l in (0, 1):
                    for p in qc.PROJS:
                        names = {k: f"language_model.model.layers.{l}.mlp.switch_mlp.{p}_proj.{k}" for k in ("weight", "scales", "biases")}
                        got = {k: qc.StFile(out / wmap[n]).get(n) for k, n in names.items()}
                        self.assertEqual(got["weight"][0], "U32")
                        self.assertEqual(got["scales"][0], "BF16")
                        w2, s2, b2 = q2[l][p]
                        ref = qc.dequantize_mlx_affine_t(w2, s2, b2, self.K, 2, gs)
                        dq = qc.dequantize_mlx_affine_t(got["weight"][2], qc.u16_to_bf16_t(got["scales"][2]),
                                                        qc.u16_to_bf16_t(got["biases"][2]), self.K, 3, 64)
                        self.assertEqual(float((ref - dq).abs().max()), 0.0, f"gs={gs} layer={l} {p}")

    def test_missing_layer_file_raises(self):
        with tempfile.TemporaryDirectory() as t:
            td = Path(t)
            base, q2dir, _, _ = self._build(td, 64)
            (q2dir / "layer_01.safetensors").unlink()
            with self.assertRaises(FileNotFoundError):
                mat.materialize(base, q2dir, 64, td / "out")


if __name__ == "__main__":
    unittest.main()
