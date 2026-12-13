"""Unit tests for the shorter-thinking LoRA pipeline (no 30 GB model load).

Run: /opt/homebrew/Cellar/omlx/0.8.6rc1/libexec/bin/python -m unittest tools/shorter_think/test_shorter_think.py -v
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_train_tasks as M  # noqa: E402
import collect_compact_traces as C  # noqa: E402

import numpy as np  # noqa: E402

_TASKS = None


def tasks():
    global _TASKS
    if _TASKS is None:
        _TASKS = M.generate()
    return _TASKS


class TestMakeTrainTasks(unittest.TestCase):
    def test_counts_and_determinism(self):
        t = tasks()
        self.assertEqual(len(t), 160)
        for cat, n in M.COUNTS.items():
            self.assertEqual(sum(1 for x in t if x["category"] == cat), n, cat)
        self.assertTrue(all(x["id"].startswith("train_") for x in t))
        self.assertEqual(M.dumps(t), M.dumps(M.generate()))
        self.assertEqual(M.SEED, 20261212)
        self.assertNotEqual(M.SEED, M.B.SEED)

    def test_zero_overlap(self):
        t = tasks()
        M.assert_no_overlap(t)  # holdout + release, ids and prompt hashes
        ref_ids, ref_hashes = M.reference_fingerprints()
        self.assertFalse({x["id"] for x in t} & ref_ids)
        self.assertFalse({M.B.prompt_hash(x["messages"]) for x in t} & ref_hashes)
        self.assertTrue(M.RELEASE_PATH.is_file() and M.HOLDOUT_PATH.is_file())

    def test_longctx_compact(self):
        for x in tasks():
            if x["category"] == "longctx_extract":
                self.assertTrue(M.LONG_MIN_EST <= x["est_tokens"] <= M.LONG_MAX_EST, x["est_tokens"])

    def test_reference_solutions_pass_graders(self):
        self.assertEqual(M.grade_references(tasks()), [])


class TestCollect(unittest.TestCase):
    def test_nudge_strip(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        nudged = C.nudged_messages(msgs)
        self.assertEqual(nudged[0]["content"], C.NUDGE)
        self.assertEqual(C.strip_nudge(nudged), msgs)
        self.assertEqual(C.strip_nudge(msgs), msgs)  # un-nudged untouched
        payload = C.build_payload({"messages": msgs}, "m", C.PASSES[2])
        self.assertEqual(payload["messages"][0]["content"], C.NUDGE)
        self.assertEqual(payload["seed"], 42)
        self.assertNotIn("seed", C.build_payload({"messages": msgs}, "m", C.PASSES[1]))
        p3 = C.build_payload({"messages": msgs}, "m", C.PASSES[3])
        self.assertEqual(p3["messages"], msgs)
        self.assertEqual(p3["max_tokens"], 1536)

    @unittest.skipUnless((C.DEFAULT_MODEL_DIR / "tiktoken.model").is_file(), "tokenizer files not available")
    def test_boundary_alignment(self):
        sys.path.insert(0, str(C.ROOT / "tools"))
        from qwen4_chat_helper import load_encoding
        tok, enc_cls = load_encoding(C.DEFAULT_MODEL_DIR)
        base = [{"role": "user", "content": "What is 2+2? Reply with just the number."}]
        task = {"messages": C.nudged_messages(base)}  # nudged input must be stripped
        p, r, rt, vt = C.render_example(tok, enc_cls, task, "2+2 is 4.", "4", None)
        self.assertEqual(p[-1], 248068)
        self.assertEqual(r[-1], 248046)
        self.assertEqual(rt + vt + 2, len(r))
        # prompt equals the standard un-nudged rendering
        std = enc_cls(tok).render_tokens(base, None, add_generation_prompt=True, reasoning_effort="low")
        self.assertEqual(p, std)
        # tool-call turn
        calls = [{"id": "c0", "type": "function", "function": {"name": "get_time", "arguments": "{\"tz\": \"UTC\"}"}}]
        tools = [{"type": "function", "function": {"name": "get_time", "description": "d",
                                                    "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}}]
        p2, r2, _, _ = C.render_example(tok, enc_cls, {"messages": base, "tools": tools}, "need time", "", calls)
        self.assertEqual(p2[-1], 248068)
        self.assertEqual(r2[-1], 248046)


class TestTrainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global T, mx
        import mlx.core as mx
        import train_mlx_lora as T

    def test_export_contract(self):
        r = 16
        adapters, expect_bytes = {}, 0
        for l in range(T.NUM_LAYERS):
            qsa = l % 4 == 3  # 10 QSA + 30 GDN
            group, targets = ("self_attn", T.QSA_TARGETS) if qsa else ("linear_attn", T.GDN_TARGETS)
            for name, i, o in targets:
                adapters[f"language_model.model.layers.{l}.{group}.{name}"] = SimpleNamespace(
                    lora_a=mx.ones((r, i), dtype=mx.float32), lora_b=mx.ones((o, r), dtype=mx.float32))
                expect_bytes += 2 * r * (i + o)
        self.assertEqual(len(adapters), 100)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "lora.safetensors"
            n = T.export_lora(path, adapters, rank=r, alpha=16.0)
            self.assertEqual(n, 201)
            size = path.stat().st_size
            loaded = mx.load(str(path))
        self.assertEqual(len(loaded), 201)
        self.assertEqual(expect_bytes, 22_609_920)
        self.assertEqual(round(expect_bytes / 1e6, 2), 22.61)
        self.assertTrue(expect_bytes + 4 <= size < expect_bytes + 100_000, size)
        for prefix, m in adapters.items():
            a, b = loaded[f"{prefix}.lora_a"], loaded[f"{prefix}.lora_b"]
            self.assertEqual(a.dtype, mx.float16)
            self.assertEqual(b.dtype, mx.float16)
            self.assertEqual(tuple(a.shape), tuple(m.lora_a.shape))
            self.assertEqual(tuple(b.shape), tuple(m.lora_b.shape))
        s = loaded["lora_meta.scale"]
        self.assertEqual(s.dtype, mx.float32)
        self.assertEqual(tuple(s.shape), (1,))
        self.assertAlmostEqual(s.item(), 1.0)
        qsa = [k for k in loaded if ".self_attn." in k]
        gdn = [k for k in loaded if ".linear_attn." in k]
        self.assertEqual((len(qsa), len(gdn)), (80, 120))

    def test_lora_linear_step0_parity_and_params(self):
        base = T.nn.Linear(32, 48, bias=False)
        lora = T.LoraLinear(base, 32, 48, r=4, scale=1.0)
        x = mx.random.normal((2, 5, 32))
        self.assertTrue(mx.allclose(lora(x), base(x)).item())
        self.assertEqual(sorted(k for k, _ in T.tree_flatten(lora.trainable_parameters())), ["lora_a", "lora_b"])
        self.assertEqual(lora.lora_a.dtype, mx.float32)

    def test_masked_ce(self):
        rs = np.random.RandomState(0)
        logits = rs.randn(1, 6, 9).astype(np.float32)
        targets = rs.randint(0, 9, size=(1, 6))
        prompt_ids, resp_ids = [1, 2, 3], [4, 5, 6, 7]
        _, tg, mask = T.build_example(prompt_ids, resp_ids)
        self.assertEqual(tg, [2, 3, 4, 5, 6, 7])
        self.assertEqual(mask, [0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        got = T.masked_ce(mx.array(logits), mx.array(targets), mx.array([mask])).item()
        lse = np.log(np.exp(logits[0]).sum(-1))
        nll = lse - logits[0][np.arange(6), targets[0]]
        want = nll[2:].mean()
        self.assertAlmostEqual(got, float(want), places=5)
        # prompt positions contribute zero: perturbing them must not change the loss
        pert = logits.copy()
        pert[0, :2] += 100.0 * rs.randn(2, 9)
        got2 = T.masked_ce(mx.array(pert), mx.array(targets), mx.array([mask])).item()
        self.assertAlmostEqual(got, got2, places=4)
        self.assertTrue(math.isfinite(got))

    def test_swap_parse_and_split(self):
        self.assertAlmostEqual(T.parse_swap_used_mib("total = 2048.00M  used = 1024.50M  free = 1023.50M  (encrypted)"), 1024.5)
        self.assertAlmostEqual(T.parse_swap_used_mib("total = 4.00G  used = 2.00G  free = 2.00G"), 2048.0)
        rows = [{"id": f"x{i}", "prompt_ids": [1], "response_ids": [2]} for i in range(20)]
        tr, va = T.split_train_val(rows)
        tr2, va2 = T.split_train_val(list(reversed(rows)))
        self.assertEqual((len(tr), len(va)), (18, 2))
        self.assertEqual([r["id"] for r in va], [r["id"] for r in va2])


if __name__ == "__main__":
    unittest.main()
