#!/usr/bin/env python3
"""CPU unit tests for tools/counterfactual_lora.

Run: python3 -m unittest discover -s tools/counterfactual_lora -p 'test_*.py' -v
(needs torch + numpy + tiktoken; dataset tests need the pinned Qwen4 tokenizer files, auto-fetched into ~/.cache/qwen4_cfl_tokenizer)
"""
from __future__ import annotations

import copy
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for p in (HERE, REPO / "tools" / "pareto_2bit", REPO / "tools" / "mtp_distill", REPO / "evals"):
    sys.path.insert(0, str(p))

import generate_dataset as G  # noqa: E402

try:
    import torch
    import torch.nn.functional as F

    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False

if HAVE_TORCH:
    import colab_train_counterfactual_lora as CT  # noqa: E402
    import launch_colab_counterfactual_lora as LA  # noqa: E402
    import qwen4_cuda_trunk as T  # noqa: E402
    import quant_2bit_core as qc  # noqa: E402
    import qwen4_mtp_torch as MT  # noqa: E402

_REND = None
_REND_ERR = None


def renderer():
    global _REND, _REND_ERR
    if _REND is None and _REND_ERR is None:
        try:
            _REND = G.load_renderer()
        except Exception as e:  # noqa: BLE001
            _REND_ERR = e
    if _REND is None:
        raise unittest.SkipTest(f"Qwen4 tokenizer unavailable: {_REND_ERR}")
    return _REND


_FW = None


def firewall():
    global _FW
    if _FW is None:
        _FW, _ = G.build_firewall(allow_missing_holdout=True)
    return _FW


# ==============================================================================================================
# dataset generator
# ==============================================================================================================
class TestDatasetGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rend = renderer()
        cls.fw = firewall()
        cls.stats = G.Stats()
        seen: set = set()
        cls.train = G.build_pairs("train", 2, cls.rend, cls.fw, 4, cls.stats, seen)
        cls.val = G.build_pairs("val", 2, cls.rend, cls.fw, 4, cls.stats, seen)
        cls.anchors = G.build_anchors("train", {"tool_decision": 8, "json_extract": 6, "structured_reasoning": 6, "code_gen": 6}, cls.rend, cls.fw,
                                      cls.stats, set())

    def test_manifest_integrity_checked_and_tamper_detected(self):
        entries = G.verify_evals_manifest()
        self.assertEqual(set(entries), {"phase2_release_240.json", "phase2_fast_50.json"})
        with tempfile.TemporaryDirectory() as td:
            for f in ("MANIFEST.sha256", "phase2_release_240.json", "phase2_fast_50.json"):
                shutil.copy(G.EVALS / f, Path(td) / f)
            G.verify_evals_manifest(Path(td))
            (Path(td) / "phase2_fast_50.json").write_text("{}")
            with self.assertRaises(G.FirewallError):
                G.verify_evals_manifest(Path(td))

    def test_all_ten_families_pairs_valid(self):
        self.assertEqual({r["family"] for r in self.train}, set(G.FAMILY_ORDER))
        self.assertEqual({r["family"] for r in self.val}, set(G.FAMILY_ORDER))
        self.assertEqual(len(self.train), 20)
        self.assertEqual(len(self.val), 20)
        for r in self.train + self.val:
            a, b = r["members"]
            for m in (a, b):
                ok, out = G.run_deterministic(m["code"])  # re-execute in the isolated interpreter
                self.assertTrue(ok)
                self.assertEqual(out, m["stdout"])
                self.assertTrue(out.strip())
                self.assertLessEqual(m["witness_tokens"], G.MAX_WITNESS_TOKENS)
                self.assertEqual(self.rend.count(m["witness"]), m["witness_tokens"])
                self.assertLessEqual(m["n_transitions"], G.MAX_TRANSITIONS)
                self.assertLessEqual(len(m["prompt_ids"]) + len(m["response_ids"]), G.MAX_SEQ)
                self.assertEqual(m["content"], json.dumps({"stdout": out.rstrip("\n").split("\n")}))
            self.assertNotEqual(a["stdout"], b["stdout"])
            self.assertTrue(a["stdout"].strip() and b["stdout"].strip())
            # exactly one divergent token exists and first_div indexes it
            ra, rb = a["response_ids"], b["response_ids"]
            j = r["first_div"]
            self.assertEqual(ra[:j], rb[:j])
            self.assertNotEqual(ra[j], rb[j])

    def test_chat_encoder_boundaries(self):
        for r in self.train[:6]:
            for m in r["members"]:
                self.assertEqual(m["prompt_ids"][-1], G.THINK_OPEN_ID)  # prompt ends with <think>
                self.assertEqual(m["response_ids"][-1], G.IM_END_ID)  # response ends exactly at <|im_end|>
                self.assertEqual(m["response_ids"][m["think_close"]], self.rend.think_close)
                self.assertEqual(m["response_ids"].count(self.rend.think_close), 1)
                self.assertEqual(m["think_close"], m["witness_tokens"])

    def test_val_lineages_disjoint_from_train(self):
        tl, vl = {r["lineage"] for r in self.train}, {r["lineage"] for r in self.val}
        self.assertFalse(tl & vl)
        self.assertTrue(all(l.endswith("/L4") for l in vl))
        self.assertTrue(all(not l.endswith("/L4") for l in tl))
        h_tr = {G.canonical_ast_hash(m["code"]) for r in self.train for m in r["members"]}
        h_va = {G.canonical_ast_hash(m["code"]) for r in self.val for m in r["members"]}
        self.assertFalse(h_tr & h_va)

    def test_four_anchor_types(self):
        types = {a["anchor_type"] for a in self.anchors}
        self.assertEqual(types, set(G.ANCHOR_TYPES))
        for a in self.anchors:
            self.assertLessEqual(len(a["prompt_ids"]) + len(a["response_ids"]), G.MAX_SEQ)
            self.assertLessEqual(a["think_close"], G.MAX_WITNESS_TOKENS)
            self.assertEqual(a["response_ids"][-1], G.IM_END_ID)
            if a["anchor_type"] == "tool_decision":
                if a["tool_calls"]:
                    name = a["tool_calls"][0]["function"]["name"]
                    args = json.loads(a["tool_calls"][0]["function"]["arguments"])
                    self.assertTrue(G.verify_tool_args(name, args, a["messages"][-1]["content"]))
                else:
                    self.assertTrue(G.verify_no_tool(a["messages"][-1]["content"], a["content"]))
            elif a["anchor_type"] == "code_gen":
                ok, out = G.run_isolated(a["code"] + "\nprint('imported')\n")
                self.assertTrue(ok and out.strip() == "imported")
                self.assertIn(a["code"], a["content"])
            else:
                json.loads(a["content"])  # valid JSON contract

    def test_firewall_zero_collisions_on_generated_sample(self):
        audit = G.audit_records(self.train + self.val + self.anchors, self.fw)
        self.assertEqual(audit["collisions"], 0)
        self.assertGreater(audit["n_records"], 50)
        # the real evals were really indexed
        s = self.fw.summary()
        self.assertGreater(s["n_ast"], 50)
        self.assertGreater(s["n_prompt"], 500)
        self.assertIn("release", s["suites"])
        self.assertIn("fast", s["suites"])

    def test_firewall_detects_planted_contamination(self):
        rel = json.loads((G.EVALS / "phase2_release_240.json").read_text())["tasks"]
        trace = next(t for t in rel if t["category"] == "code_trace")
        prompt = trace["messages"][0]["content"]
        code = G._FENCE.findall(prompt)[0]
        self.assertTrue(self.fw.check_code(code))  # canonical AST hash
        # alpha-renamed + literal-normalised twin must still hit the skeleton hash
        import ast as _ast

        tree = _ast.parse(code)
        ren = {}
        for n in _ast.walk(tree):
            if isinstance(n, _ast.Name) and n.id not in G._BUILTIN_NAMES:
                ren.setdefault(n.id, f"zz{len(ren)}")
                n.id = ren[n.id]
            elif isinstance(n, _ast.arg):
                ren.setdefault(n.arg, f"zz{len(ren)}")
                n.arg = ren[n.arg]
            elif isinstance(n, _ast.FunctionDef):
                ren.setdefault(n.name, f"zz{len(ren)}")
                n.name = ren[n.name]
            elif isinstance(n, (_ast.Nonlocal, _ast.Global)):
                n.names = [ren.setdefault(x, f"zz{len(ren)}") for x in n.names]
            elif isinstance(n, _ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
                n.value = n.value + 7
        twin = _ast.unparse(tree) if hasattr(_ast, "unparse") else None
        if twin is not None:
            self.assertNotEqual(G.canonical_ast_hash(twin), G.canonical_ast_hash(code))
            reasons = self.fw.check_code(twin)
            self.assertTrue(any(r.startswith("skeleton") for r in reasons), reasons)
        # normalised-prompt hash: digits changed + whitespace/case changed
        mutated = " ".join(prompt.upper().split()).replace("1", "2")
        self.assertTrue(self.fw.check_prompt(mutated))
        # a clean fresh prompt must pass
        self.assertEqual(self.fw.check_prompt("Plan a quiet picnic near the lake with exactly four sandwiches."), [])

    def test_prompt_contract_matches_phase2_eval_builder(self):
        import build_phase2_eval as B

        self.assertEqual(G.JSON_RULE, B.JSON_RULE)
        rel = json.loads((G.EVALS / "phase2_release_240.json").read_text())["tasks"]
        for t in [x for x in rel if x["category"] == "code_trace"][:12]:
            code = G._FENCE.findall(t["messages"][0]["content"])[0]
            self.assertEqual(G.trace_prompt(code), t["messages"][0]["content"])
            self.assertEqual(G.stdout_content("\n".join(t["expected"]["stdout"]) + "\n"), json.dumps(t["expected"]))

    def test_over_length_rejected_not_truncated(self):
        st = G.Stats()
        cand = G.make_pair_candidate("alias", 0, "len-test")
        res = G.exec_pair(cand)
        old = G.MAX_SEQ
        try:
            G.MAX_SEQ = 50
            self.assertIsNone(G.finalize_pair(cand, res, self.rend, st))
            self.assertEqual(st["rej_too_long"], 1)
        finally:
            G.MAX_SEQ = old
        self.assertIsNotNone(G.finalize_pair(cand, res, self.rend, G.Stats()))

    def test_witness_cap_rejects(self):
        st = G.Stats()
        cand = G.make_pair_candidate("pop_order", 0, "wit-test")
        res = G.exec_pair(cand)
        old = G.MAX_WITNESS_TOKENS
        try:
            G.MAX_WITNESS_TOKENS = 3
            self.assertIsNone(G.finalize_pair(cand, res, self.rend, st))
            self.assertEqual(st["rej_witness_tokens"], 1)
        finally:
            G.MAX_WITNESS_TOKENS = old

    def test_identical_stdout_rejected(self):
        cand = {"family": "x", "lineage": "x/L0", "seed": "s", "steps": None, "code": ("print(1)\n", "print(1)\n")}
        st = G.Stats()
        self.assertIsNone(G.finalize_pair(cand, [(True, "1\n"), (True, "1\n")], self.rend, st))
        self.assertEqual(st["rej_not_distinct"], 1)
        self.assertIsNone(G.finalize_pair(cand, [(True, ""), (True, "1\n")], self.rend, st))
        self.assertIsNone(G.finalize_pair(cand, [(False, ""), (True, "1\n")], self.rend, st))
        self.assertEqual(st["rej_exec"], 1)

    def test_isolation_and_determinism_gate(self):
        ok, out = G.run_deterministic("print(sum(range(5)))")
        self.assertTrue(ok and out == "10\n")
        self.assertFalse(G.run_isolated("raise ValueError('x')")[0])
        self.assertFalse(G.run_isolated("while True: pass", timeout=0.3)[0])
        self.assertFalse(G.run_isolated("import os; print(os.environ)\nimport sys; sys.stderr.write('e')")[0])
        # nondeterministic program (id/time) is rejected by the double-run gate
        self.assertFalse(G.run_deterministic("import time; print(time.time_ns())")[0])

    def test_generation_is_deterministic(self):
        a = G.make_pair_candidate("closure_bind", 1, "seed-x")
        b = G.make_pair_candidate("closure_bind", 1, "seed-x")
        self.assertEqual(a["code"], b["code"])
        self.assertNotEqual(a["code"][0], a["code"][1])


# ==============================================================================================================
# packed oQ3e dequantisation
# ==============================================================================================================
@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestPackedDequant(unittest.TestCase):
    def _rand(self, lead, N, K, bits, gs, seed):
        g = torch.Generator().manual_seed(seed)
        codes = torch.randint(0, 2 ** bits, (*lead, N, K), generator=g)
        s = (torch.rand(*lead, N, K // gs, generator=g) * 0.2 - 0.05).to(torch.bfloat16)
        b = (torch.randn(*lead, N, K // gs, generator=g) * 0.1).to(torch.bfloat16)
        w = qc.pack_mlx_u32(codes, bits)
        return codes, torch.from_numpy(w.view(np.int32).copy()), s, b

    def test_bitwidths_g64_match_quant_2bit_core(self):
        for bits in (3, 4, 5, 6, 8):
            for K, N in ((128, 7), (256, 3), (192, 5)):
                codes, w, s, b = self._rand((), N, K, bits, 64, bits * 1000 + K)
                ref = qc.dequantize_mlx_affine_t(w, s, b, K, bits, 64)
                mine = T.dequant_packed(w, s, b, bits, 64, K, torch.float32)
                self.assertTrue(torch.equal(T.unpack_codes(w, bits, K).to(torch.int64), codes), f"codes bits={bits}")
                self.assertTrue(torch.equal(ref, mine), f"bits={bits} K={K}")
                self.assertTrue(torch.equal(T.dequant_packed(w, s, b, bits, 64, K, torch.bfloat16), ref.to(torch.bfloat16)))

    def test_expert_stacks_and_row_gather(self):
        for bits in (3, 4):
            codes, w, s, b = self._rand((3,), 5, 128, bits, 64, 7 + bits)
            ref = qc.dequantize_mlx_affine_t(w, s, b, 128, bits, 64)
            self.assertTrue(torch.equal(ref, T.dequant_packed(w, s, b, bits, 64, 128, torch.float32)))
            pw = T.PackedWeight(w, s, b, 128)
            self.assertEqual((pw.bits, pw.gs, pw.N), (bits, 64, 5))
            idx = torch.tensor([2, 0])
            self.assertTrue(torch.equal(pw.dequant(torch.float32, idx), ref[idx]))

    def test_other_group_sizes(self):
        codes, w, s, b = self._rand((), 4, 256, 8, 128, 11)  # q8/g128 (shared expert)
        self.assertTrue(torch.equal(qc.dequantize_mlx_affine_t(w, s, b, 256, 8, 128), T.dequant_packed(w, s, b, 8, 128, 256, torch.float32)))
        codes, w, s, b = self._rand((), 4, 128, 4, 32, 12)  # q4/g32 (PLE rows)
        self.assertTrue(torch.equal(qc.dequantize_mlx_affine_t(w, s, b, 128, 4, 32), T.dequant_packed(w, s, b, 4, 32, 128, torch.float32)))

    def test_matches_mtp_torch_codec_on_real_quantiser_output(self):
        g = torch.Generator().manual_seed(3)
        wf = torch.randn(6, 256, generator=g) * 0.05
        for bits in (3, 5, 6):
            wq, s, b = MT.quantize_mlx_affine(wf, bits, 64)
            ref = MT.dequantize_mlx_affine(wq, s, b, bits, 64, 256)
            mine = T.dequant_packed(torch.from_numpy(wq.view(np.int32).copy()), s, b, bits, 64, 256, torch.float32)
            self.assertTrue(torch.equal(ref, mine))

    def test_real_shapes_k2048_3bit(self):
        codes, w, s, b = self._rand((), 4, 2048, 3, 64, 5)
        self.assertEqual(w.shape[-1], 192)  # matches model.layers.*.switch_mlp.gate_proj.weight [256,512,192]
        self.assertTrue(torch.equal(qc.dequantize_mlx_affine_t(w, s, b, 2048, 3, 64), T.dequant_packed(w, s, b, 3, 64, 2048, torch.float32)))


# ==============================================================================================================
# synthetic checkpoint helpers
# ==============================================================================================================
def make_synthetic(cfg: "T.TrunkConfig", seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    rng = np.random.RandomState(seed)
    t = {}
    BITS = [3, 4, 5, 6, 8]

    def q(prefix, shape, K, scale=0.05):
        w = torch.randn(*shape, generator=g) * scale
        lead, N = shape[:-2], shape[-2]
        ok = [b for b in BITS if (K * b) % 32 == 0]
        bits = ok[rng.randint(0, len(ok))]
        gs = 32 if K >= 32 else K
        wq, s, b = MT.quantize_mlx_affine(w.reshape(-1, K), bits, gs)
        t[prefix + ".weight"] = torch.from_numpy(wq.view(np.int32).copy()).reshape(*lead, N, K * bits // 32)
        t[prefix + ".scales"] = s.reshape(*lead, N, K // gs)
        t[prefix + ".biases"] = b.reshape(*lead, N, K // gs)

    def bf(name, shape, scale=1.0, center=0.0):
        t[name] = (torch.randn(*shape, generator=g) * scale + center).to(torch.bfloat16)

    H, hc, I = cfg.hid, cfg.hc, cfg.moe_inter
    for l, kind in enumerate(cfg.layer_types):
        pre = f"{T.LM}layers.{l}"
        for hcn in ("attn_hyper_connection", "mlp_hyper_connection"):
            p = f"{pre}.{hcn}"
            bf(p + ".hc_norm.weight", (hc * H,), 0.1)
            q(p + ".input_mix_weight_down", (cfg.hc_lowrank, hc * H), hc * H)
            q(p + ".input_mix_weight_up", (hc * H, cfg.hc_lowrank), cfg.hc_lowrank)
            q(p + ".block_inject_weight", (hc, hc * H), hc * H)
        if kind == "qsa":
            a = pre + ".self_attn"
            q(a + ".q_proj", (cfg.qsa_hq * cfg.qsa_d * 2, H), H)
            q(a + ".k_proj", (cfg.qsa_hk * cfg.qsa_d, H), H)
            q(a + ".v_proj", (cfg.qsa_hk * cfg.qsa_d, H), H)
            q(a + ".o_proj", (H, cfg.qsa_hq * cfg.qsa_d), cfg.qsa_hq * cfg.qsa_d)
            bf(a + ".q_norm.weight", (cfg.qsa_d,), 0.1)
            bf(a + ".k_norm.weight", (cfg.qsa_d,), 0.1)
        else:
            a = pre + ".linear_attn"
            q(a + ".in_proj_qkv", (cfg.conv_dim, H), H)
            q(a + ".in_proj_z", (cfg.vdim, H), H)
            q(a + ".in_proj_a", (cfg.gdn_hv, H), H)
            q(a + ".in_proj_b", (cfg.gdn_hv, H), H)
            q(a + ".out_proj", (H, cfg.vdim), cfg.vdim)
            bf(a + ".conv1d.weight", (cfg.conv_dim, 4, 1), 0.5)
            bf(a + ".A_log", (cfg.gdn_hv,), 0.3)
            bf(a + ".dt_bias", (cfg.gdn_hv,), 0.3)
            bf(a + ".norm.weight", (cfg.gdn_dv,), 0.2, 1.0)
        m = pre + ".mlp"
        bf(m + ".gate.weight", (cfg.n_experts, H), 0.5)
        q(m + ".switch_mlp.gate_proj", (cfg.n_experts, I, H), H)
        q(m + ".switch_mlp.up_proj", (cfg.n_experts, I, H), H)
        q(m + ".switch_mlp.down_proj", (cfg.n_experts, H, I), I)
        q(m + ".shared_expert.gate_proj", (I, H), H)
        q(m + ".shared_expert.up_proj", (I, H), H)
        q(m + ".shared_expert.down_proj", (H, I), I)
        q(m + ".shared_expert_gate", (1, H), H)
    pp = f"{T.LM}layers.{cfg.ple_layer}.ple."
    q(pp + "key_proj", (hc * H, H), H)
    q(pp + "value_proj", (H, H), H)
    for nm in ("norm_key", "norm_query", "norm_conv"):
        bf(pp + nm + ".weight", (hc * H,), 0.1)
    bf(pp + "conv1d.weight", (hc * H, 4, 1), 0.4)
    mp = f"{T.LM}hyper_connection_mixer"
    bf(mp + ".hc_norm.weight", (hc * H,), 0.1)
    q(mp + ".input_mix_weight_down", (cfg.hc_lowrank, hc * H), hc * H)
    q(mp + ".input_mix_weight_up", (hc * H, cfg.hc_lowrank), cfg.hc_lowrank)
    q(f"{T.LM}embed_tokens", (cfg.vocab, H), H, 1.0)
    q("language_model.lm_head", (cfg.vocab, H), H, 0.3)
    return T.DictSource(t)


def make_ple(cfg, seed=0, rows=4096):
    rng = np.random.RandomState(seed)
    hd = cfg.ple_head_dim
    words, gsn = hd * 4 // 32, 8
    W = rng.randint(0, 2 ** 32, size=(rows, words), dtype=np.uint64).astype(np.uint32)
    S = (torch.rand(rows, hd // gsn) * 0.1 + 0.01).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    B = (torch.rand(rows, hd // gsn) * 0.1 - 0.05).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    heads = cfg.ple_heads
    sizes = np.array([rows // heads - 3] * heads, dtype=np.int64)
    offsets = np.arange(heads, dtype=np.int64) * (rows // heads)
    mult = np.array([1000003, 998244353, 2 ** 61 - 1], dtype=np.int64)
    return T.PleTable(cfg, mult, offsets, sizes, 0.7, lambda g: (W[g], S[g], B[g])), (W, S, B)


def make_seqs(cfg, rng_seed=0):
    r = np.random.RandomState(rng_seed)
    prompt_a, prompt_b = r.randint(0, cfg.vocab - 2, size=9).tolist(), r.randint(0, cfg.vocab - 2, size=9).tolist()
    common = r.randint(0, cfg.vocab - 2, size=3).tolist()
    resp_a = common + [5, 6, 7, 8, 9, 10]
    resp_b = common + [11, 6, 7, 12, 13, 14]
    mk = lambda pr, rs, other: CT.Seq(pr + rs, len(pr), rs, 4, "pair", "fam", 3, other)  # noqa: E731
    return [mk(prompt_a, resp_a, resp_b), mk(prompt_b, resp_b, resp_a)]


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestTrunkMath(unittest.TestCase):
    def test_gdn_chunked_equals_engine_recurrence(self):
        torch.manual_seed(0)
        B, Tn, H, Dk, Dv = 2, 23, 3, 8, 8
        q = F.normalize(torch.randn(B, Tn, H, Dk), dim=-1) / math.sqrt(Dk)
        k = F.normalize(torch.randn(B, Tn, H, Dk), dim=-1)
        v = torch.randn(B, Tn, H, Dv)
        glog = -torch.rand(B, Tn, H) * 0.7
        beta = torch.sigmoid(torch.randn(B, Tn, H))
        ref = T.gated_delta_recurrent(q, k, v, glog, beta)
        for chunk in (4, 8, 64):
            out = T.gated_delta_chunked(q, k, v, glog, beta, chunk)
            self.assertEqual(out.shape, ref.shape)
            self.assertLess(float((out - ref).abs().max()), 2e-5, f"chunk={chunk}")
        # gradients agree too
        qq = q.clone().requires_grad_(True)
        (T.gated_delta_recurrent(qq, k, v, glog, beta) ** 2).sum().backward()
        q2 = q.clone().requires_grad_(True)
        (T.gated_delta_chunked(q2, k, v, glog, beta, 8) ** 2).sum().backward()
        self.assertLess(float((qq.grad - q2.grad).abs().max()), 5e-4)

    def test_ngram_hash_matches_scalar_cpp_port(self):
        mult = np.array([1000003, -7046029254386353131, 2 ** 62 + 12345], dtype=np.int64)  # forces int64 wraparound
        sizes = np.array([1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049] * 2, dtype=np.int64)
        offs = np.cumsum(np.concatenate([[0], sizes[:-1]]))
        EOS = 99
        toks = [3, 7, EOS, 12, 5, 5, EOS, EOS, 8, 1, 2, 3, EOS, 4]

        def mask64(x):
            x &= (1 << 64) - 1
            return x - (1 << 64) if x >= (1 << 63) else x

        def scalar(tokens, hist=(EOS, EOS)):
            seq = list(hist) + list(tokens)
            L = len(seq)
            seg, last = [0] * L, -1
            for i in range(L):
                seg[i] = last + 1
                if seq[i] == EOS:
                    last = i

            def sh(i, s):
                return seq[i - s] if (i - seg[i] >= s and i - s >= 0) else EOS

            out = []
            for t in range(len(tokens)):
                i = 2 + t
                m0, m1, m2 = (mask64(sh(i, s) * int(mult[s])) for s in range(3))
                bi = m0 ^ m1
                tri = bi ^ m2
                out.append([(((bi if h < 8 else tri) % int(sizes[h])) + int(offs[h])) for h in range(16)])  # python % == mod_pos for b > 0
            return np.array(out, dtype=np.int64)

        got = T.ple_ngram_ids(np.array(toks), mult, offs, sizes, 8, EOS)
        self.assertTrue(np.array_equal(got, scalar(toks)))
        got2 = T.ple_ngram_ids(np.array(toks[:5]), mult, offs, sizes, 8, EOS, hist=(4, 5))
        self.assertTrue(np.array_equal(got2, scalar(toks[:5], (4, 5))))

    def test_ple_row_dequant_matches_engine_formula(self):
        cfg = T.TrunkConfig.tiny()
        table, (W, S, B) = make_ple(cfg)
        toks = [3, 9, 4, 4, 17, 2]
        table.build_cache([toks])
        out = table.embed([toks], 8, "cpu")[0]
        ids = table.ids_for(toks)
        sbits = lambda a: torch.from_numpy(a.view(np.int16).copy()).view(torch.bfloat16).float().numpy()  # noqa: E731
        for t in (0, 5):
            for h in range(cfg.ple_heads):
                gid = ids[t, h]
                ng = cfg.ple_head_dim // 8
                for g in range(ng):
                    sc, bi = sbits(S[gid])[g], sbits(B[gid])[g]
                    for j in range(8):
                        nib = (int(W[gid][(g * 8 + j) // 8]) >> (((g * 8 + j) % 8) * 4)) & 0xF
                        exp = (np.float32(nib) * sc + bi) * np.float32(0.7)
                        self.assertAlmostEqual(float(out[t, h * cfg.ple_head_dim + g * 8 + j]), float(exp), places=5)
        self.assertEqual(float(out[0, :].abs().sum() > 0), 1.0)
        self.assertEqual(float(out[7].abs().sum()), 0.0)  # padding rows stay zero


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestTinyTrunk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg = T.TrunkConfig.tiny(("gdn", "qsa"))  # 1 GDN + 1 QSA
        cls.src = make_synthetic(cls.cfg, seed=1)
        cls.model = T.build_trunk(cls.src, cls.cfg, "cpu", with_lora=True, lora_seed=3)
        cls.model.set_compute_dtype(torch.float32)
        cls.ple, _ = make_ple(cls.cfg, seed=2)
        cls.seqs = make_seqs(cls.cfg)
        cls.ple.build_cache([s.ids for s in cls.seqs])
        cls.W = cls.model.head_weight()

    def setUp(self):
        self.model.load_lora_state(self._init_state())
        for p in self.model.lora_parameters():
            p.grad = None
        self.model.set_lora_enabled(True)
        self.model.grad_checkpoint = True

    @classmethod
    def _init_state(cls):
        if not hasattr(cls, "_st"):
            g = torch.Generator().manual_seed(3)
            cls._st = {k: (torch.randn_like(v, generator=g) * 0.01 if k.endswith(".A") else torch.zeros_like(v)) for k, v in cls.model.lora_state().items()}
        return cls._st

    def _batch(self):
        ids = torch.zeros(2, max(len(s.ids) for s in self.seqs), dtype=torch.long)
        for b, s in enumerate(self.seqs):
            ids[b, : len(s.ids)] = torch.tensor(s.ids)
        lens = torch.tensor([len(s.ids) for s in self.seqs])
        return ids, lens, self.ple.embed([s.ids for s in self.seqs], ids.shape[1], "cpu")

    def test_golden_parity_uses_decode_step0_token_after_prompt(self):
        """step0_* goldens are decode step 0 of generated_ids[0] (prompt as context), i.e. the LAST row of prompt+[gen0]."""
        prompt = self.seqs[0].ids[:9]
        gen0, gen1 = 5, 6
        seq = prompt + [gen0]
        self.ple.build_cache([s.ids for s in self.seqs] + [seq])
        with torch.no_grad():
            col: list = []
            h = self.model.forward_hidden(torch.tensor(seq)[None], torch.tensor([len(seq)]), self.ple.embed([seq], len(seq), "cpu"), collect=col)
            lg = self.model.logits(h[0, -1:], self.W)[0].numpy()
            col_pre: list = []
            self.model.forward_hidden(torch.tensor(prompt)[None], torch.tensor([9]), self.ple.embed([prompt], 9, "cpu"), collect=col_pre)
            lg_pre = self.model.logits(self.model.forward_hidden(torch.tensor(prompt)[None], torch.tensor([9]), self.ple.embed([prompt], 9, "cpu"))[0, -1:], self.W)[0].numpy()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            np.save(d / "prompt_ids.npy", np.array(prompt, dtype=np.int32))
            np.save(d / "generated_ids.npy", np.array([int(lg_pre.argmax()), int(lg.argmax())], dtype=np.int32))
            np.save(d / "prefill_last_logits.npy", lg_pre)
            np.save(d / "step0_final_mixed.npy", h[0, -1].numpy())
            for l, c in enumerate(col):
                np.save(d / f"step0_layer_out_{l:02d}.npy", c[0].numpy())
            self.assertEqual(CT.golden_sequence(d), [int(x) for x in prompt] + [int(lg_pre.argmax())])
            # generated_ids[0] differs from the arbitrary gen0 above, so rebuild the golden for the sequence the harness will use
            seq2 = CT.golden_sequence(d)
            self.ple.build_cache([s.ids for s in self.seqs] + [seq2])
            with torch.no_grad():
                col2: list = []
                h2 = self.model.forward_hidden(torch.tensor(seq2)[None], torch.tensor([len(seq2)]), self.ple.embed([seq2], len(seq2), "cpu"), collect=col2)
                lg2 = self.model.logits(h2[0, -1:], self.W)[0].numpy()
            np.save(d / "generated_ids.npy", np.array([int(lg_pre.argmax()), int(lg2.argmax())], dtype=np.int32))
            np.save(d / "step0_final_mixed.npy", h2[0, -1].numpy())
            for l, c in enumerate(col2):
                np.save(d / f"step0_layer_out_{l:02d}.npy", c[0].numpy())
            r = CT.golden_parity(self.model, self.ple, self.W, torch.device("cpu"), d)
            self.assertGreater(r["layer_cos_min"], 0.99999)
            self.assertGreater(r["final_mixed_cos"], 0.99999)
            self.assertGreater(r["logit_cosine"], 0.99999)  # step0_logits.npy absent -> rebuilt from final_mixed
            self.assertTrue(r["top1_match"])
            self.assertGreater(r["prefill_logit_cosine"], 0.99999)
            # the old harness (last PROMPT token vs step0 tensors) would not match
            self.assertLess(CT.cos(col_pre[0][0].numpy(), np.load(d / "step0_layer_out_00.npy")), 0.999)

    def test_low_vram_offload_cutoff(self):
        self.assertEqual(T.LOW_VRAM_OFFLOAD_FROM, 34)

    def test_lora_layout_100_modules_11304960_params_at_real_scale(self):
        cfg = T.TrunkConfig()
        self.assertEqual(cfg.n_layers, 40)
        self.assertEqual([i for i, k in enumerate(cfg.layer_types) if k == "qsa"], list(range(3, 40, 4)))
        self.assertEqual(T.expected_lora_trainable_params(cfg), 11_304_960)
        n_mod = sum(4 if k == "qsa" else 2 for k in cfg.layer_types)
        self.assertEqual(n_mod, 100)
        # tiny model: 1 GDN (qkv, out) + 1 QSA (q,k,v,o); in_proj_z is NOT adapted
        self.assertEqual(len(self.model.lora_index), 6)
        self.assertFalse(any("in_proj_z" in k for k in self.model.lora_index))
        self.assertEqual(self.model.trainable_param_count(), T.expected_lora_trainable_params(self.cfg))
        for _, (_, _, ad) in self.model.lora_index.items():
            self.assertEqual((ad.r, ad.scale), (16, 1.0))
            self.assertTrue(bool((ad.B == 0).all()))
            self.assertLess(abs(float(ad.A.std()) - 0.01), 0.004)
            self.assertEqual(ad.A.dtype, torch.float32)

    def test_forward_finite_and_zero_b_is_exact_identity(self):
        ids, lens, pe = self._batch()
        with torch.no_grad():
            h = self.model.forward_hidden(ids, lens, pe)
            self.model.set_lora_enabled(False)
            h0 = self.model.forward_hidden(ids, lens, pe)
            self.model.set_lora_enabled(True)
        self.assertTrue(bool(torch.isfinite(h).all()))
        self.assertTrue(torch.equal(h, h0), "zero-B LoRA must give exactly the base logits")
        lg, lg0 = self.model.logits(h[0, :9], self.W), self.model.logits(h0[0, :9], self.W)
        self.assertTrue(torch.equal(lg, lg0))
        self.assertEqual(lg.shape, (9, self.cfg.vocab))

    def test_chunked_and_recurrent_gdn_agree_end_to_end(self):
        ids, lens, pe = self._batch()
        with torch.no_grad():
            h = self.model.forward_hidden(ids, lens, pe)
            for blk in self.model.layers:
                if blk.kind == "gdn":
                    blk.attn.use_recurrent = True
            hr = self.model.forward_hidden(ids, lens, pe)
            for blk in self.model.layers:
                if blk.kind == "gdn":
                    blk.attn.use_recurrent = False
        self.assertLess(float((h - hr).abs().max()), 1e-4)

    def test_padding_does_not_change_real_rows(self):
        ids, lens, pe = self._batch()
        with torch.no_grad():
            h = self.model.forward_hidden(ids, lens, pe)
            s1 = self.seqs[1]
            n = len(s1.ids)
            h1 = self.model.forward_hidden(torch.tensor([s1.ids]), torch.tensor([n]), self.ple.embed([s1.ids], n, "cpu"))
        # seq 1 has the same length as seq 0 here; truncate-compare on a genuinely shorter run
        short = s1.ids[:11]
        with torch.no_grad():
            a = self.model.forward_hidden(torch.tensor([short]), torch.tensor([11]), self.ple.embed([short], 11, "cpu"))
            pad = torch.zeros(1, 16, dtype=torch.long)
            pad[0, :11] = torch.tensor(short)
            b = self.model.forward_hidden(pad, torch.tensor([11]), self.ple.embed([short], 16, "cpu"))
        self.assertLess(float((a[0] - b[0, :11]).abs().max()), 1e-4)
        self.assertLess(float((h[1] - h1[0]).abs().max()), 1e-4)

    def test_moe_grouped_gemm_matches_naive_per_token_reference(self):
        moe = self.model.layers[0].moe
        torch.manual_seed(1)
        x = torch.randn(23, self.cfg.hid)
        out = moe.routed(x, torch.float32)
        probs = torch.softmax(x @ moe.gate_w.t(), -1)
        tw, ti = probs.topk(self.cfg.topk, -1)
        tw = tw / tw.sum(-1, keepdim=True)
        Wg, Wu, Wd = (m.dequant(torch.float32) for m in (moe.eg, moe.eu, moe.ed))
        ref = torch.zeros_like(x)
        for n in range(x.shape[0]):
            for j in range(self.cfg.topk):
                e = int(ti[n, j])
                h = F.silu(Wg[e] @ x[n]) * (Wu[e] @ x[n])
                ref[n] += tw[n, j] * (Wd[e] @ h)
        self.assertLess(float((out - ref).abs().max()), 1e-4)
        for bs in (1, 3, 8):  # block size must not change the result
            moe.cfg = copy.copy(moe.cfg)
            moe.cfg.expert_block = bs
            self.assertLess(float((moe.routed(x, torch.float32) - ref).abs().max()), 1e-4)

    def _ce_loss(self):
        r = CT.run_batch(self.model, self.seqs, self.ple, self.W, torch.device("cpu"))
        return sum(CT.seq_loss(d) for d in r["seq"]) / 2, r

    def test_gradients_on_all_lora_modules_finite_and_nonzero(self):
        loss, _ = self._ce_loss()
        loss.backward()
        for k, (_, _, ad) in self.model.lora_index.items():
            self.assertTrue(bool(torch.isfinite(ad.B.grad).all()), k)
            self.assertGreater(float(ad.B.grad.abs().max()), 0.0, f"B grad zero for {k}")
            self.assertEqual(float(ad.A.grad.abs().max()), 0.0)  # B == 0 => dL/dA == 0 exactly
        with torch.no_grad():  # one B step makes A informative
            for _, _, ad in self.model.lora_index.values():
                ad.B.add_(ad.B.grad, alpha=-0.05)
        for p in self.model.lora_parameters():
            p.grad = None
        loss2, _ = self._ce_loss()
        loss2.backward()
        for k, (_, _, ad) in self.model.lora_index.items():
            for nm, t in (("A", ad.A), ("B", ad.B)):
                self.assertTrue(bool(torch.isfinite(t.grad).all()), f"{k}.{nm}")
                self.assertGreater(float(t.grad.abs().max()), 0.0, f"{k}.{nm} grad is zero")

    def test_checkpointed_grads_equal_plain_grads(self):
        with torch.no_grad():
            g = torch.Generator().manual_seed(9)
            for _, _, ad in self.model.lora_index.values():
                ad.B.copy_(torch.randn(ad.B.shape, generator=g) * 0.02)
        grads = []
        for ck in (True, False):
            self.model.grad_checkpoint = ck
            for p in self.model.lora_parameters():
                p.grad = None
            loss, _ = self._ce_loss()
            loss.backward()
            grads.append([p.grad.clone() for p in self.model.lora_parameters()])
        for a, b in zip(*grads):
            self.assertLess(float((a - b).abs().max()), 1e-5 + 1e-4 * float(b.abs().max()))

    def test_flip_loss_formula_and_decreases_with_gradient_step(self):
        _, r = self._ce_loss()
        # formula check against raw logits at the divergence position (no extra forward needed)
        s0, s1 = self.seqs
        ids, lens, pe = self._batch()
        with torch.no_grad():
            h = self.model.forward_hidden(ids, lens, pe)
        for b, (s, d) in enumerate(zip(self.seqs, r["seq"])):
            lg = self.model.logits(h[b, s.P - 1 + s.div][None], self.W)[0]
            lc, lo = lg[s.resp[s.div]], lg[s.partner_resp[s.div]]
            self.assertAlmostEqual(float(d["flip"].detach()), float(F.softplus(1.0 - lc + lo)), places=4)
        self.assertNotEqual(s0.resp[s0.div], s1.resp[s1.div])
        opt = torch.optim.Adam(self.model.lora_parameters(), lr=3e-2)
        first = None
        for step in range(12):
            opt.zero_grad()
            rr = CT.run_batch(self.model, self.seqs, self.ple, self.W, torch.device("cpu"))
            flip = sum(d["flip"] for d in rr["seq"]) / 2
            if first is None:
                first = float(flip)
            flip.backward()
            opt.step()
        rr = CT.run_batch(self.model, self.seqs, self.ple, self.W, torch.device("cpu"))
        final = float(sum(d["flip"] for d in rr["seq"]) / 2)
        self.assertLess(final, first - 1e-3, f"flip loss did not decrease ({first} -> {final})")

    def test_loss_weights_and_components(self):
        self.assertEqual((CT.W_WITNESS, CT.W_FLIP), (0.25, 0.10))
        _, r = self._ce_loss()
        d = r["seq"][0]
        self.assertAlmostEqual(float(CT.seq_loss(d)), float(d["ce_ans"] + 0.25 * d["ce_wit"] + 0.10 * d["flip"]), places=6)
        anchor = dict(d, kind="anchor")
        self.assertAlmostEqual(float(CT.seq_loss(anchor)), float(d["ce_all"]), places=6)

    def test_export_engine_lora_exact_tensor_contract_tiny(self):
        with torch.no_grad():
            for _, _, ad in self.model.lora_index.values():
                ad.B.normal_(0, 0.02)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lora.safetensors"
            n = T.export_engine_lora(self.model, p)
            self.assertEqual(n, 2 * 6 + 1)
            info = T.validate_engine_lora(p, self.cfg)
            self.assertEqual(info, {"modules": 6, "tensors": 13})
            f = T.StFile(p)
            for key, (_, _, ad) in self.model.lora_index.items():
                da, a = f.np(key + ".lora_a")[0], f.np(key + ".lora_a")[2]
                db, b = f.np(key + ".lora_b")[0], f.np(key + ".lora_b")[2]
                self.assertEqual((da, db), ("F16", "F16"))
                self.assertEqual(a.shape, (16, ad.K))
                self.assertEqual(b.shape, (ad.N, 16))
                self.assertTrue(np.array_equal(a, ad.A.detach().numpy().astype(np.float16)))
            self.assertEqual(f.np("lora_meta.scale")[0:2], ("F32", (1,)))
            self.assertEqual(float(f.np("lora_meta.scale")[2][0]), 1.0)

    def test_validator_rejects_contract_violations(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.safetensors"
            key = f"{T.LORA_PREFIX}1.self_attn.q_proj"
            a = np.zeros((16, self.cfg.hid), np.float16)
            b = np.zeros((self.cfg.qsa_hq * self.cfg.qsa_d * 2, 16), np.float16)
            T.st_write(p, {key + ".lora_a": ("F16", a.shape, a), key + ".lora_b": ("F16", b.shape, b),
                           "lora_meta.scale": ("F32", (1,), np.array([1.0], np.float32))})
            T.validate_engine_lora(p, self.cfg)
            T.st_write(p, {key + ".lora_a": ("F16", a.shape, a), "lora_meta.scale": ("F32", (1,), np.array([1.0], np.float32))})
            with self.assertRaises(ValueError):
                T.validate_engine_lora(p, self.cfg)
            a32 = a.astype(np.float32)
            T.st_write(p, {key + ".lora_a": ("F32", a32.shape, a32), key + ".lora_b": ("F16", b.shape, b)})
            with self.assertRaises(ValueError):
                T.validate_engine_lora(p, self.cfg)
            bb = np.zeros((7, 16), np.float16)
            T.st_write(p, {key + ".lora_a": ("F16", a.shape, a), key + ".lora_b": ("F16", bb.shape, bb)})
            with self.assertRaises(ValueError):
                T.validate_engine_lora(p, self.cfg)


# ==============================================================================================================
# real-scale export contract (201 tensors) without building the 35B trunk
# ==============================================================================================================
@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestRealScaleExport(unittest.TestCase):
    def test_201_tensor_export_names_dtypes_shapes(self):
        cfg = T.TrunkConfig()

        class Stub:
            pass

        stub = Stub()
        stub.lora_index = {}
        gen = torch.Generator().manual_seed(0)
        for l, kind in enumerate(cfg.layer_types):
            if kind == "qsa":
                specs = [("self_attn", "q_proj", 2048, 8192), ("self_attn", "k_proj", 2048, 512), ("self_attn", "v_proj", 2048, 512),
                         ("self_attn", "o_proj", 4096, 2048)]
            else:
                specs = [("linear_attn", "in_proj_qkv", 2048, 8192), ("linear_attn", "out_proj", 4096, 2048)]
            for grp, proj, K, N in specs:
                ad = T.LoraAdapter(K, N, 16, 1.0, 0.01, gen)
                with torch.no_grad():
                    ad.B.normal_(0, 0.01)
                stub.lora_index[f"language_model.model.layers.{l}.{grp}.{proj}"] = (l, proj, ad)
        self.assertEqual(sum(a.A.numel() + a.B.numel() for _, _, a in stub.lora_index.values()), 11_304_960)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lora_r16.safetensors"
            n = T.export_engine_lora(stub, p)
            self.assertEqual(n, 201)
            f = T.StFile(p)
            names = set(f.names())
            expect = {"lora_meta.scale"}
            for l in range(40):  # src/engine.mm:878-892 binding table (is_qsa == (l+1)%4==0), in_proj_z excluded
                if (l + 1) % 4 == 0:
                    for pr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        expect |= {f"language_model.model.layers.{l}.self_attn.{pr}.lora_a", f"language_model.model.layers.{l}.self_attn.{pr}.lora_b"}
                else:
                    for pr in ("in_proj_qkv", "out_proj"):
                        expect |= {f"language_model.model.layers.{l}.linear_attn.{pr}.lora_a", f"language_model.model.layers.{l}.linear_attn.{pr}.lora_b"}
            self.assertEqual(names, expect)
            self.assertEqual(len(names), 201)
            for nm in names:
                dt, shape, _ = f.np(nm)
                if nm == "lora_meta.scale":
                    self.assertEqual((dt, shape), ("F32", (1,)))
                    self.assertEqual(float(f.np(nm)[2][0]), 1.0)
                else:
                    self.assertEqual(dt, "F16")
                    self.assertEqual(shape[0] == 16 or shape[1] == 16, True)
            self.assertEqual(f.np("language_model.model.layers.3.self_attn.q_proj.lora_a")[1], (16, 2048))
            self.assertEqual(f.np("language_model.model.layers.3.self_attn.q_proj.lora_b")[1], (8192, 16))
            self.assertEqual(f.np("language_model.model.layers.0.linear_attn.out_proj.lora_a")[1], (16, 4096))
            self.assertEqual(f.np("language_model.model.layers.0.linear_attn.in_proj_qkv.lora_b")[1], (8192, 16))
            self.assertEqual(T.validate_engine_lora(p, cfg), {"modules": 100, "tensors": 201})
        eng = (REPO / "src" / "engine.mm").read_text()  # the contract really is in the engine source
        for tok in ('"lora_meta.scale"', '".lora_a"', '".lora_b"', 'in_proj_qkv', 'must be F16', 'rank r must be in 1..64'):
            self.assertIn(tok, eng)
        self.assertNotIn("in_proj_z", "".join(names))


# ==============================================================================================================
# trainer + launcher plumbing
# ==============================================================================================================
@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestTrainerAndLauncher(unittest.TestCase):
    def test_lr_schedule(self):
        lr, lo, wu, tot = 7.5e-5, 7.5e-6, 25, 500
        self.assertAlmostEqual(CT.lr_at(0, tot, lr, lo, wu), lr / 25)
        self.assertAlmostEqual(CT.lr_at(24, tot, lr, lo, wu), lr)
        self.assertAlmostEqual(CT.lr_at(25, tot, lr, lo, wu), lr, places=9)
        self.assertGreater(CT.lr_at(100, tot, lr, lo, wu), CT.lr_at(400, tot, lr, lo, wu))
        self.assertAlmostEqual(CT.lr_at(499, tot, lr, lo, wu), lo, delta=2e-8)

    def test_update_composition_8_pairs_4_anchors_5_microbatches_of_4(self):
        sched = CT.update_schedule(4000, 2000, 500, 8, 4, 1)
        self.assertEqual(len(sched), 500)
        self.assertTrue(all(len(p) == 8 and len(a) == 4 for p, a in sched))
        self.assertEqual(len({i for p, _ in sched for i in p}), 4000)  # every pair exactly once in 1 epoch
        self.assertEqual(len({i for _, a in sched for i in a}), 2000)
        cfg = T.TrunkConfig.tiny()
        pair_seqs = [make_seqs(cfg, i) for i in range(8)]
        anchors = [CT.Seq([1, 2, 3, 4, 5], 3, [4, 5], 1, "anchor") for _ in range(4)]
        mbs = CT.microbatches(pair_seqs, anchors, 4)
        self.assertEqual([len(m) for m in mbs], [4, 4, 4, 4, 4])  # 16 pair seqs + 4 anchors = 20 examples
        for m in mbs[:4]:
            self.assertTrue(all(s.kind == "pair" for s in m))
            self.assertEqual(m[0].partner_resp, m[1].resp)  # whole pairs stay together (flip needs both members)
        self.assertTrue(all(s.kind == "anchor" for s in mbs[4]))

    def test_launcher_hard_caps_and_a100_only(self):
        self.assertEqual(LA.effective_wall_min(180, 40, 12.0), 180)
        self.assertAlmostEqual(LA.effective_wall_min(180, 40, 20.0), 60 * 39 / 20.0)
        with self.assertRaises(ValueError):
            LA.effective_wall_min(181, 40, 12)
        with self.assertRaises(ValueError):
            LA.effective_wall_min(180, 41, 12)
        with self.assertRaises(ValueError):
            LA.allocate_session("x", ["T4"])
        self.assertIn("A100", LA.GPU_CHECK)
        src = (HERE / "launch_colab_counterfactual_lora.py").read_text()
        self.assertIn('subprocess.run(["colab", "stop"', src)
        self.assertIn('subprocess.run(["colab", "usage"]', src)
        self.assertIn("finally:", src)
        self.assertEqual(LA.CHUNK_BYTES, 40 * 1024 * 1024)

    def test_preflight_gate_constants_in_trainer(self):
        args = CT.build_parser().parse_args(["--dataset-dir", "x"])
        self.assertEqual((args.updates, args.val_every, args.micro, args.pairs_per_update, args.anchors_per_update), (500, 50, 4, 8, 4))
        self.assertEqual((args.lr, args.lr_min, args.warmup, args.wd, args.clip), (7.5e-5, 7.5e-6, 25, 0.02, 1.0))
        self.assertEqual(args.max_vram_gib, 72.0)
        self.assertEqual(args.min_logit_cos, 0.99)
        self.assertEqual(args.max_s_per_update, 16.0)

    def test_evaluate_metrics_on_tiny_model(self):
        cfg = T.TrunkConfig.tiny(("gdn", "qsa"))
        model = T.build_trunk(make_synthetic(cfg, 1), cfg, "cpu")
        model.set_compute_dtype(torch.float32)
        ple, _ = make_ple(cfg, 2)
        recs = []
        for i in range(2):
            s = make_seqs(cfg, i)
            recs.append({"kind": "pair", "family": f"f{i}", "first_div": 3,
                         "members": [{"prompt_ids": x.ids[: x.P], "response_ids": x.resp, "think_close": 4} for x in s]})
        arecs = [{"kind": "anchor", "anchor_type": "json_extract", "prompt_ids": [1, 2, 3, 4, 5], "response_ids": [6, 7, 8, 9], "think_close": 1}]
        ple.build_cache([x.ids for r in recs for x in CT.pair_to_seqs(r)] + [CT.anchor_to_seq(arecs[0]).ids])
        v = CT.evaluate(model, ple, model.head_weight(), torch.device("cpu"), recs, arecs)
        self.assertEqual(v["n_pairs"], 2)
        self.assertTrue(0.0 <= v["pair_both_correct"] <= 1.0)
        self.assertTrue(math.isfinite(v["anchor_ce"]) and v["anchor_ce"] > 0)
        self.assertEqual(set(v["family_both_correct"]), {"f0", "f1"})


if __name__ == "__main__":
    unittest.main()
