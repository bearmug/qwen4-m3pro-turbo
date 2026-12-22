#!/usr/bin/env python3
"""CPU-only unit tests for tools/pareto_2bit_mech/cached_decoder.py."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for p in (HERE, REPO / "tools" / "counterfactual_lora", REPO / "tools" / "pareto_2bit"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import cached_decoder as CD  # noqa: E402
import qwen4_cuda_trunk as T  # noqa: E402
import quant_2bit_core as qc  # noqa: E402


def _make_packed(shape_nk, bits=3, gs=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(*shape_nk, generator=g, dtype=torch.float32) * 0.05
    K = shape_nk[-1]
    lead = shape_nk[:-1]
    grp = W.reshape(*lead, K // gs, gs)
    mn, mx = grp.amin(-1), grp.amax(-1)
    qmax = (1 << bits) - 1
    s = ((mx - mn) / qmax).clamp_min(1e-4).to(torch.bfloat16)
    b = mn.to(torch.bfloat16)
    q = torch.round((grp - b.float()[..., None]) / s.float()[..., None]).clamp(0, qmax).reshape(*shape_nk)
    w_u32 = qc.pack_mlx_u32(q, bits)
    w_i32 = torch.from_numpy(np.ascontiguousarray(w_u32).view(np.int32).copy())
    return T.PackedWeight(w_i32, s, b, K)


def _build_tiny_model(seed=42):
    cfg = T.TrunkConfig.tiny(n_layers_types=("gdn", "gdn", "gdn", "qsa"), hid=128)
    g = torch.Generator().manual_seed(seed)
    s_idx = [seed]

    def nxt():
        s_idx[0] += 1
        return s_idx[0]

    def plin(N, K, name):
        return T.PackedLinear(_make_packed((N, K), bits=4, gs=32, seed=nxt()), name)

    def hc(inject, name):
        return T.HyperConn(
            cfg,
            torch.randn(cfg.hc, cfg.hid, generator=g) * 0.05,
            plin(cfg.hc_lowrank, cfg.hyper, name + ".d"),
            plin(cfg.hyper, cfg.hc_lowrank, name + ".u"),
            plin(cfg.hc, cfg.hyper, name + ".i") if inject else None,
        )

    layers = []
    for l, kind in enumerate(cfg.layer_types):
        if kind == "qsa":
            attn = T.QsaAttn(
                cfg,
                plin(cfg.qsa_hq * 2 * cfg.qsa_d, cfg.hid, f"l{l}.q"),
                plin(cfg.qsa_hk * cfg.qsa_d, cfg.hid, f"l{l}.k"),
                plin(cfg.qsa_hk * cfg.qsa_d, cfg.hid, f"l{l}.v"),
                plin(cfg.hid, cfg.qsa_hq * cfg.qsa_d, f"l{l}.o"),
                torch.randn(cfg.qsa_d, generator=g) * 0.05,
                torch.randn(cfg.qsa_d, generator=g) * 0.05,
                indexer=None,
            )
        else:
            attn = T.GdnAttn(
                cfg,
                plin(cfg.conv_dim, cfg.hid, f"l{l}.qkv"),
                plin(cfg.vdim, cfg.hid, f"l{l}.z"),
                plin(cfg.gdn_hv, cfg.hid, f"l{l}.a"),
                plin(cfg.gdn_hv, cfg.hid, f"l{l}.b"),
                plin(cfg.hid, cfg.vdim, f"l{l}.out"),
                torch.randn(cfg.conv_dim, cfg.conv_k, generator=g) * 0.05,
                torch.randn(cfg.gdn_hv, generator=g) * 0.1 - 1.0,
                torch.randn(cfg.gdn_hv, generator=g) * 0.1,
                torch.ones(cfg.gdn_dv),
            )
        moe = T.MoeBlock(
            cfg,
            torch.randn(cfg.n_experts, cfg.hid, generator=g) * 0.1,
            _make_packed((cfg.n_experts, cfg.moe_inter, cfg.hid), bits=3, gs=32, seed=nxt()),
            _make_packed((cfg.n_experts, cfg.moe_inter, cfg.hid), bits=3, gs=32, seed=nxt()),
            _make_packed((cfg.n_experts, cfg.hid, cfg.moe_inter), bits=3, gs=32, seed=nxt()),
            plin(cfg.moe_inter, cfg.hid, f"l{l}.sg"),
            plin(cfg.moe_inter, cfg.hid, f"l{l}.su"),
            plin(cfg.hid, cfg.moe_inter, f"l{l}.sd"),
            plin(1, cfg.hid, f"l{l}.sgate"),
        )
        blk = T.Block(l, kind, hc(True, f"l{l}.ahc"), hc(True, f"l{l}.mhc"), attn, moe)
        blk.cd = torch.float32
        layers.append(blk)

    ple = T.PleBlock(
        cfg,
        plin(cfg.hyper, cfg.hid, "ple.k"),
        plin(cfg.hid, cfg.hid, "ple.v"),
        torch.randn(cfg.hc, cfg.hid, generator=g) * 0.05,
        torch.randn(cfg.hc, cfg.hid, generator=g) * 0.05,
        torch.randn(cfg.hc, cfg.hid, generator=g) * 0.05,
        torch.randn(cfg.hyper, cfg.conv_k, generator=g) * 0.05,
    )
    ple.cd = torch.float32
    mixer = hc(False, "mixer")
    embed = _make_packed((cfg.vocab, cfg.hid), bits=4, gs=32, seed=nxt())
    lm_head = plin(cfg.vocab, cfg.hid, "lm_head")
    model = T.Qwen4CudaTrunk(cfg, embed, layers, ple, mixer, lm_head)
    model.set_compute_dtype(torch.float32)

    # Synthetic 4-bit PLE table
    n_rows = 256
    pw_ple = _make_packed((n_rows, cfg.ple_head_dim), bits=4, gs=32, seed=nxt())
    w_np = pw_ple.w.numpy().view(np.uint32)
    s_np = pw_ple.s.view(torch.int16).numpy().view(np.uint16)
    b_np = pw_ple.b.view(torch.int16).numpy().view(np.uint16)
    mult = np.array([1000003, 1000033, 1000037], dtype=np.int64)
    sizes = np.full(cfg.ple_heads, 64, dtype=np.int64)
    offsets = np.arange(cfg.ple_heads, dtype=np.int64) * 64

    def rows_fn(gids):
        return w_np[gids], s_np[gids], b_np[gids]

    ple_table = T.PleTable(cfg, mult, offsets, sizes, 0.5, rows_fn)
    return model, ple_table


class TestCachedDecoder(unittest.TestCase):
    def test_prefill_and_step_match_full_forward(self):
        model, ple_table = _build_tiny_model(seed=11)
        seq = [3, 17, 42, 95, 8, 19, 27, 51, 63, 12, 4, 29, 71]  # includes EOS=95 mid-seq!
        ple_table.build_cache([seq])
        ids_t = torch.tensor([seq], dtype=torch.long)
        ple_emb = ple_table.embed([seq], len(seq), "cpu")
        with torch.no_grad():
            full_hidden = model.forward_hidden(ids_t, torch.tensor([len(seq)]), ple_emb)
            full_logits = model.logits(full_hidden[0])  # [T, V]

        dyn_ple = CD.DynamicPleTable(ple_table)
        dec = CD.CachedQwen4Decoder(model, dyn_ple, device="cpu")
        split = 7
        logits, st = dec.prefill(seq[:split])
        diff0 = (logits[0] - full_logits[split - 1]).abs().max().item()
        self.assertLess(diff0, 1e-4, f"prefill logit mismatch: {diff0}")

        for pos in range(split, len(seq)):
            logits, st = dec.step(seq[pos], st)
            diff = (logits[0] - full_logits[pos]).abs().max().item()
            self.assertLess(diff, 1e-4, f"step {pos} logit mismatch: {diff}")

    def test_dual_precision_mask_and_pulse(self):
        model, ple_table = _build_tiny_model(seed=23)
        cfg = model.cfg
        # Attach distinct 2-bit routed experts on every layer
        for l, blk in enumerate(model.layers):
            blk.moe.alt_routed = CD.AltRoutedLayer(
                eg=_make_packed((cfg.n_experts, cfg.moe_inter, cfg.hid), bits=2, gs=32, seed=500 + l * 3),
                eu=_make_packed((cfg.n_experts, cfg.moe_inter, cfg.hid), bits=2, gs=32, seed=501 + l * 3),
                ed=_make_packed((cfg.n_experts, cfg.hid, cfg.moe_inter), bits=2, gs=32, seed=502 + l * 3),
            )
        dyn_ple = CD.DynamicPleTable(ple_table)
        dec = CD.CachedQwen4Decoder(model, dyn_ple, device="cpu")
        prompt = [5, 11, 22, 33, 44]
        all_base = [False] * cfg.n_layers
        all_alt = [True] * cfg.n_layers
        half_alt = [True, True, False, False]

        r_base = dec.generate_greedy(prompt, max_new_tokens=6, use_alt_mask=all_base, record_trace=True)
        r_alt = dec.generate_greedy(prompt, max_new_tokens=6, use_alt_mask=all_alt, record_trace=True)
        r_half = dec.generate_greedy(prompt, max_new_tokens=6, use_alt_mask=half_alt)
        r_pulse = dec.generate_greedy(prompt, max_new_tokens=6, use_alt_mask=all_alt, pulse_steps={0, 1}, pulse_mask=all_base)

        self.assertEqual(len(r_base["trace"]), len(r_base["gen_ids"]))
        # Verify matched_prefix_diagnostics works cleanly
        diag = CD.matched_prefix_diagnostics(dec, prompt, r_alt["gen_ids"][:4], ref_mask=all_base, cand_mask=all_alt)
        self.assertGreaterEqual(diag["mean_kl"], 0.0)
        self.assertEqual(len(diag["layer_router_overlap"]), cfg.n_layers)
        self.assertEqual(len(diag["gdn_rel_drift"]), 3)  # 3 GDN layers

        # Verify state clone isolates branches cleanly
        l0, s0 = dec.prefill(prompt, use_alt_mask=all_alt)
        s_clone = s0.clone()
        l_a, _ = dec.step(10, s0, use_alt_mask=all_alt)
        l_b, _ = dec.step(10, s_clone, use_alt_mask=all_base)
        self.assertGreater((l_a - l_b).abs().max().item(), 1e-6)
        self.assertIsNotNone(r_half)
        self.assertIsNotNone(r_pulse)

    def test_q4mc_dumper_and_think_guard(self):
        model, ple_table = _build_tiny_model(seed=37)
        dyn_ple = CD.DynamicPleTable(ple_table)
        dec = CD.CachedQwen4Decoder(model, dyn_ple, device="cpu")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "calib.bin"
            info = CD.dump_q4mc_from_trunk(dec, [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10]], out, max_tokens=8, stride=1)
            hdr, layers = qc.read_q4mc(out)
            self.assertEqual(hdr["n_layers"], 4)
            self.assertEqual(hdr["n_tokens"], 8)
            self.assertEqual(info["n_tokens"], 8)
            self.assertEqual(layers[0][0].shape, (8, 128))

        # ThinkGuard rolling 12-gram trigger
        tg = CD.ThinkGuard(in_think=True, reserve=4, loop_min_tokens=20, loop_repeat_12=2, loop_window=64, loop_min_span=2)
        pat = list(range(100, 115))
        triggered = False
        for tok in pat + pat:
            tg.observe(tok)
            if tg.due(remaining=100):
                triggered = True
                break
        self.assertTrue(triggered)

    def test_batched_decode_and_dense_cache_parity(self):
        model, ple_table = _build_tiny_model(seed=51)
        dyn_ple = CD.DynamicPleTable(ple_table)
        dec = CD.CachedQwen4Decoder(model, dyn_ple, device="cpu")
        prompts = [[3, 17, 42], [9, 95, 12, 24, 31], [7, 8, 19, 21]]
        single = [dec.generate_greedy(p, max_new_tokens=7) for p in prompts]

        n_bytes = CD.enable_dense_weight_cache(model, cd=torch.float32)
        self.assertGreater(n_bytes, 0)
        batched = dec.generate_greedy_batch(prompts, max_new_tokens=7)
        for i, (s, b) in enumerate(zip(single, batched)):
            self.assertEqual(s["gen_ids"], b["gen_ids"], f"lane {i} mismatch: {s['gen_ids']} vs {b['gen_ids']}")
        CD.disable_dense_weight_cache(model)

    def test_tool_call_xml_parser_and_fresh_screen_stats(self):
        import json
        import colab_gate0_and_mech as G0
        import colab_fresh_screen as FS

        sample = (
            "<tool_call>\n<function=send_email>\n<parameter=to>\n[\"a@b.com\"]\n</parameter>\n"
            "<parameter=urgent>\nTrue\n</parameter>\n<parameter=code>\n00123\n</parameter>\n</function>\n</tool_call>"
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "send_email",
                    "parameters": {
                        "properties": {
                            "to": {"type": "array"},
                            "urgent": {"type": "boolean"},
                            "code": {"type": "string"},
                        }
                    },
                },
            }
        ]
        calls, cleaned = G0.parse_qwen4_tool_calls(sample, tools)
        self.assertEqual(len(calls), 1)
        self.assertEqual(cleaned, "")
        self.assertEqual(calls[0]["function"]["name"], "send_email")
        args = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(args, {"to": ["a@b.com"], "urgent": True, "code": "00123"})

        self.assertAlmostEqual(FS.exact_mcnemar_p(0, 0), 1.0)
        self.assertAlmostEqual(FS.exact_mcnemar_p(6, 0), 0.03125)
        self.assertEqual(FS.effective_routed_bpw(0), 2.5)
        self.assertEqual(FS.effective_routed_bpw(8), 2.7)
        self.assertEqual(FS.effective_routed_bpw(40), 3.5)


if __name__ == "__main__":
    unittest.main()
