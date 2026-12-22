#!/usr/bin/env python3
"""CPU unit tests for Experiment 1 (GDN FrontierReplay, SuffixReplay, Early-Anchor, session simulator)."""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gdn_replay_core import (
    GdnReplayTrace,
    compare_gdn_states,
    replay_gdn_early_anchor_plus_suffix,
    replay_gdn_state_chunked,
    replay_gdn_suffix,
    simulate_session_prefill_savings,
    slice_conv_buf,
)


def _step_by_step_reference(k, v, beta, glog):
    B, H, T, DK = k.shape
    DV = v.shape[-1]
    S = torch.zeros((B, H, DK, DV), dtype=torch.float32)
    for t in range(T):
        S = S * torch.exp(glog[:, :, t])[..., None, None]
        kv_mem = torch.einsum("bhkv,bhk->bhv", S, k[:, :, t])
        delta = (v[:, :, t] - kv_mem) * beta[:, :, t, None]
        S = S + torch.einsum("bhk,bhv->bhkv", k[:, :, t], delta)
    return S


class TestGdnReplayCore(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.B, self.H, self.T, self.DK, self.DV = 1, 4, 150, 16, 16
        k = F.normalize(torch.randn(self.B, self.H, self.T, self.DK), dim=-1)
        v = torch.randn(self.B, self.H, self.T, self.DV) * 0.3
        beta = torch.sigmoid(torch.randn(self.B, self.H, self.T))
        glog = -F.softplus(torch.randn(self.B, self.H, self.T)) * 0.05
        conv_qkv = torch.randn(self.B, 32, self.T)
        self.trace = GdnReplayTrace(k=k, v=v, beta=beta, glog=glog, conv_qkv=conv_qkv)

    def test_chunked_matches_step_by_step_and_frontier_exact_split(self):
        S_ref = _step_by_step_reference(self.trace.k, self.trace.v, self.trace.beta, self.trace.glog)
        S_chunk = replay_gdn_state_chunked(self.trace.k, self.trace.v, self.trace.beta, self.trace.glog, chunk=32)
        m1 = compare_gdn_states(S_ref, S_chunk)
        self.assertLess(m1["rel_frob_err"], 1e-5)

        # FrontierReplay split at arbitrary non-chunk-aligned boundary 73 -> 150
        S_ckpt = replay_gdn_state_chunked(self.trace.k, self.trace.v, self.trace.beta, self.trace.glog, start_pos=0, end_pos=73, chunk=32)
        S_res = replay_gdn_state_chunked(self.trace.k, self.trace.v, self.trace.beta, self.trace.glog, start_pos=73, end_pos=150, S_init=S_ckpt, chunk=32)
        m2 = compare_gdn_states(S_ref, S_res)
        self.assertLess(m2["rel_frob_err"], 1e-5)
        self.assertGreater(m2["cosine"], 0.999999)

    def test_suffix_and_early_anchor_behave_monotonically(self):
        S_ref = replay_gdn_state_chunked(self.trace.k, self.trace.v, self.trace.beta, self.trace.glog, chunk=32)
        S_w32 = replay_gdn_suffix(self.trace, end_pos=self.T, window_w=32, chunk=32)
        S_w100 = replay_gdn_suffix(self.trace, end_pos=self.T, window_w=100, chunk=32)
        S_anc = replay_gdn_early_anchor_plus_suffix(self.trace, end_pos=self.T, early_len=24, window_w=64, chunk=32)
        e32 = compare_gdn_states(S_ref, S_w32)["rel_frob_err"]
        e100 = compare_gdn_states(S_ref, S_w100)["rel_frob_err"]
        self.assertLess(e100, e32)
        self.assertEqual(S_anc.shape, S_ref.shape)

    def test_slice_conv_buf_and_session_simulator(self):
        buf = slice_conv_buf(self.trace.conv_qkv, end_pos=2, conv_k=4)
        self.assertEqual(tuple(buf.shape), (1, 32, 3))
        self.assertTrue(torch.all(buf[:, :, 0] == 0.0))

        sim = simulate_session_prefill_savings([
            (8192, 0, False),
            (9216, 7800, False),   # mid-prefix hit (misses endpoint-only!)
            (10240, 8900, False),  # mid-prefix hit
        ])
        self.assertGreater(sim["savings_vs_endpoint_pct"], 40.0)


if __name__ == "__main__":
    unittest.main()
