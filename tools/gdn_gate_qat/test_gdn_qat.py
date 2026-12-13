"""CPU verification oracle. No Metal, network, or Colab invocations."""
from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from safetensors import safe_open

from tools.gdn_gate_qat import GDN_LAYERS, projection_key
from tools.gdn_gate_qat.colab_gdn_gate_qat import TEACHER_URL, Teacher
from tools.gdn_gate_qat.launch_colab_gdn_qat import Budget, parse_usage
from tools.gdn_gate_qat.make_gdn_calib_prompts import audit_prompts, build_prompts
from tools.gdn_gate_qat.quant_gdn_core import (SCALE_FLOOR, dequant_exported, export_override, export_projection,
                                              fake_quant, fit_pair, pack_codes, paired_forward, projection_tensors,
                                              relative_error, rmsnorm_bare, unpack_codes, validate_override)


def independent_words(codes, bits):
    n = codes.shape[0]
    # Bits of each code in low-to-high order, then packed into bytes by NumPy (not our uint32 loop).
    bitplane = ((codes[:, :, None] >> np.arange(bits, dtype=np.uint8)) & 1).reshape(n, -1)
    return np.packbits(bitplane, axis=-1, bitorder="little").view("<u4")


def setUpModule():
    torch.set_num_threads(2)


class PackingTest(unittest.TestCase):
    def test_q5_crossings_and_extrema(self):
        q = np.stack([np.zeros(64), np.full(64, 31), np.arange(64) % 32, np.zeros(64)]).astype(np.uint8)
        q[3, [6, 12, 19, 25]] = [31, 29, 23, 17]
        w = pack_codes(q, 5)
        np.testing.assert_array_equal(w, independent_words(q, 5))
        np.testing.assert_array_equal(w[0], np.zeros(10, dtype=np.uint32))
        np.testing.assert_array_equal(w[1], np.full(10, 0xFFFFFFFF, dtype=np.uint32))
        np.testing.assert_array_equal(unpack_codes(w, 5), q)

    def test_production_shape_bitstreams_and_exact_exported_dequant(self):
        rng = np.random.default_rng(42)
        for (n, k), bits, packed_k in (((4096, 2048), 4, 256), ((4096, 2048), 5, 320),
                                        ((2048, 4096), 4, 512), ((2048, 4096), 5, 640)):
            with self.subTest(n=n, k=k, bits=bits):
                limit = (1 << bits) - 1
                codes = rng.integers(0, limit + 1, (n, k), dtype=np.uint8)
                codes[0, :64] = 0
                codes[1, :64] = limit
                q = torch.from_numpy(codes).reshape(n, k // 64, 64)
                s = torch.from_numpy(rng.choice(np.array([.125, -.125, .09375, -.25], "f4"), (n, k // 64)))
                b = torch.from_numpy(rng.choice(np.array([0, .125, -.125], "f4"), (n, k // 64)))
                s[2, :2] = torch.tensor([1e-10, -1e-10])
                b[2, :2] = 0
                sf = s.abs().clamp_min(SCALE_FLOOR).copysign(s)
                weight = (q.float() * sf[..., None] + b[..., None]).reshape(n, k)
                fake = fake_quant(weight, s, b, bits)
                packed = export_projection(weight, s, b, bits)
                w = packed["weight"].numpy()
                self.assertEqual(w.shape, (n, packed_k))
                self.assertEqual(w.dtype, np.dtype("<u4"))
                for i in range(0, n, 128):
                    np.testing.assert_array_equal(w[i:i + 128], independent_words(codes[i:i + 128], bits))
                np.testing.assert_array_equal(unpack_codes(w, bits), codes)
                self.assertEqual(packed["scales"].shape, (n, k // 64))
                self.assertEqual(packed["scales"].dtype, torch.bfloat16)
                self.assertEqual(packed["biases"].dtype, torch.bfloat16)
                self.assertLess(float(packed["scales"].min()), 0)
                self.assertEqual(packed["scales"][2, 1].float().item(), -SCALE_FLOOR)
                self.assertEqual((dequant_exported(packed, bits) - fake).abs().max().item(), 0.0)


class PairedTest(unittest.TestCase):
    @staticmethod
    def problem(seed):
        torch.manual_seed(seed)
        x = torch.randn(768, 64) * torch.linspace(.2, 2, 64)
        y = torch.randn(768, 1, 128)
        norm = torch.randn(128)
        z = torch.randn(128, 64) * (.05 + (seed % 4) * .1)
        o = torch.randn(64, 128) * (.05 + (seed % 3) * .1)
        return x, y, norm, z, o

    def test_exact_paired_formula(self):
        rng = np.random.default_rng(1)
        x, y, n, z, o = [rng.normal(size=s).astype("f4") for s in [(3, 64), (3, 2, 128), (128,), (256, 64), (64, 256)]]
        ref = []
        for xi, yi in zip(x.astype("f8"), y.astype("f8")):
            r = yi / np.sqrt((yi * yi).mean(axis=-1, keepdims=True) + 1e-6) * n
            f = o @ (r.ravel() / (1 + np.exp(-(z @ xi))))
            ref.append(f)
        tx, ty, tn, tz, to = map(torch.from_numpy, (x, y, n, z, o))
        np.testing.assert_allclose(paired_forward(tx, rmsnorm_bare(ty, tn), tz, to).numpy(), ref, atol=1e-5, rtol=2e-5)

    def check_restored(self, problem, z, o, record):
        x, y, norm, zfp, ofp = problem
        rv = rmsnorm_bare(y[576:], norm)
        target = paired_forward(x[576:], rv, zfp, ofp)
        actual = paired_forward(x[576:], rv, dequant_exported(z.export(), 4), dequant_exported(o.export(), 4))
        error = relative_error(actual, target).item()
        self.assertAlmostEqual(error, record["best"]["paired"], places=7)
        self.assertEqual(record["best"], min(record["history"], key=lambda s: s["paired"]))
        self.assertLess(error, record["rtn"]["paired"])
        return error

    def test_synthetic_joint_qat_and_valid_180_tensor_export(self):
        problem = self.problem(2)
        z, o, rec = fit_pair(*problem, (4, 4), train_rows=576, batch_size=128)
        error = self.check_restored(problem, z, o, rec)
        self.assertGreater(rec["best"]["step"], 0)
        self.assertLess(error, rec["wls_step0"]["paired"])
        print(f"\nsynthetic val paired: RTN={rec['rtn']['paired']:.9f} "
              f"WLS={rec['wls_step0']['paired']:.9f} best(step {rec['best']['step']})={error:.9f}", flush=True)

        # Tile the fitted layer into engine dimensions and all required GDN slots. Real-sized artifact,
        # no mock validator or special test-only shape bypass, without doing 30 large training runs.
        zq, oq = z.export(), o.export()
        tensors = {}
        for l in GDN_LAYERS:
            for name, proj in (("in_proj_z", zq), ("out_proj", oq)):
                prod = {k: (torch.from_numpy(np.tile(t.numpy(), (32, 32))) if k == "weight" else
                            t.repeat(32, 32)) for k, t in proj.items()}
                tensors.update(projection_tensors(l, name, prod))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "gdn_z4_o4_g64.safetensors"
            export_override(p, tensors, "z4_o4")
            self.assertEqual(validate_override(p, "z4_o4"), 180)
            with self.assertRaisesRegex(ValueError, "invalid override layout"):
                validate_override(p, "z4_o5")
            with safe_open(str(p), framework="pt") as sf:
                pz = projection_key(0, "in_proj_z")
                reloaded = {k: sf.get_tensor(f"{pz}.{k}")[:128, :t.shape[1]].contiguous() for k, t in zq.items()}
                self.assertEqual((dequant_exported(reloaded, 4) - z().detach()).abs().max().item(), 0.0)

    def test_can_restore_step_zero_after_training(self):
        problem = self.problem(1)
        z, o, rec = fit_pair(*problem, (4, 4), train_rows=576, batch_size=128)
        self.assertEqual(rec["best"]["step"], 0)
        self.check_restored(problem, z, o, rec)


class CorpusTest(unittest.TestCase):
    def test_128_independent_prompts_and_sealed_overlap_audit(self):
        records = build_prompts()
        self.assertEqual(records, build_prompts())
        self.assertEqual(len(records), 128)
        self.assertEqual(len({p["id"] for p in records}), 128)
        cats = ("code", "reasoning", "tool-calling", "long-context")
        self.assertEqual(Counter((p["category"], p["split"]) for p in records),
                         {(c, s): n for c in cats for s, n in (("train", 24), ("val", 8))})
        self.assertTrue(all("tools" in p for p in records if p["category"] == "tool-calling"))
        names = audit_prompts(records)
        self.assertIn("qwen4_holdout_v1.json", names)
        self.assertIn("phase2_fast_50.json", names)
        self.assertIn("phase2_release_240.json", names)
        print(f"\n128 prompts; zero contamination across {', '.join(names)}", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            bad_holdout = Path(tmp) / "qwen4_holdout_v1.json"
            bad_holdout.write_text(json.dumps({"tasks": [records[0]["messages"]]}))
            with self.assertRaisesRegex(ValueError, "overlaps"):
                audit_prompts(records, bad_holdout)


class RemoteGuardTest(unittest.TestCase):
    def test_teacher_rejects_full_body_and_bad_range_without_reading(self):
        obj = Teacher.__new__(Teacher)
        obj.http = MagicMock()
        response = obj.http.get.return_value.__enter__.return_value
        response.status_code = 200
        response.headers = {}
        shard = "model-00001-of-00002.safetensors"
        with self.assertRaisesRegex(ValueError, "unvalidated HTTP range"):
            obj.read_range(shard, 8, 4)
        response.status_code = 206
        response.headers = {"Content-Range": "bytes 0-3/99"}
        with self.assertRaisesRegex(ValueError, "unvalidated HTTP range"):
            obj.read_range(shard, 8, 4)
        response.iter_content.assert_not_called()
        response.headers = {"Content-Range": "bytes 8-11/99", "Content-Length": "4"}
        response.iter_content.return_value = [b"abcd"]
        self.assertEqual(obj.read_range(shard, 8, 4), (bytearray(b"abcd"), 99))
        self.assertEqual(obj.http.get.call_args.args[0], f"{TEACHER_URL}/{shard}")

    def test_budget_reserve_and_measured_cu_cap(self):
        self.assertEqual(parse_usage("Current balance: 50.20 compute units\nUsage rate: 28.00/hr\nActive assignments: 1"),
                         (50.2, 28.0, 1))
        with patch("tools.gdn_gate_qat.launch_colab_gdn_qat.time.monotonic", return_value=100):
            b = Budget(90, 20)
            self.assertEqual(b.limit, 5500)
            b.rate = 30
            self.assertEqual(b.limit, 2380)
            self.assertEqual(b.remaining(), 2205)
        with patch("tools.gdn_gate_qat.launch_colab_gdn_qat.time.monotonic", return_value=2305):
            with self.assertRaises(TimeoutError):
                b.remaining()


if __name__ == "__main__":
    unittest.main()
