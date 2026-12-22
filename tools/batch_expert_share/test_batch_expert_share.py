#!/usr/bin/env python3
"""CPU unit tests for Experiment 2 (OEA / XShare / BASE / SERE batch-aware MoE expert sharing)."""

import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from expert_share_core import (
    compute_union_stats,
    route_base_removal_error,
    route_exact_topk,
    route_oea_xshare,
    route_sere_similarity,
)


class TestBatchExpertShare(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.B, self.E, self.K = 8, 256, 8
        self.logits = torch.randn(self.B, self.E)
        self.norms = torch.rand(self.E) * 2.0 + 0.5
        emb = F.normalize(torch.randn(self.E, 32), dim=-1)
        self.sim = emb @ emb.T

    def _assert_valid_route(self, res):
        self.assertEqual(tuple(res.expert_ids.shape), (self.B, self.K))
        self.assertEqual(tuple(res.expert_weights.shape), (self.B, self.K))
        for b in range(self.B):
            self.assertEqual(len(set(res.expert_ids[b].tolist())), self.K)
            self.assertAlmostEqual(float(res.expert_weights[b].sum().item()), 1.0, places=4)

    def test_exact_xshare_base_sere_reduce_union_keeping_k8(self):
        r_ex = route_exact_topk(self.logits, k=self.K)
        self._assert_valid_route(r_ex)

        r_xs = route_oea_xshare(self.logits, k=self.K, target_union_frac=0.75, k_core=4)
        self._assert_valid_route(r_xs)
        self.assertLess(r_xs.unique_experts, r_ex.unique_experts)

        r_ba = route_base_removal_error(self.logits, self.norms, k=self.K, target_union_frac=0.75, k_core=3)
        self._assert_valid_route(r_ba)
        self.assertLess(r_ba.unique_experts, r_ex.unique_experts)

        r_se = route_sere_similarity(self.logits, self.sim, k=self.K, target_union_frac=0.75, k_core=4)
        self._assert_valid_route(r_se)
        self.assertLess(r_se.unique_experts, r_ex.unique_experts)

        st = compute_union_stats(r_xs.expert_ids, baseline_unique=r_ex.unique_experts)
        self.assertGreater(st["unique_reduction_pct"], 15.0)
        self.assertGreater(st["predicted_decode_speedup"], 1.10)


if __name__ == "__main__":
    unittest.main()
