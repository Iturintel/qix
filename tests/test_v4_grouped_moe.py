"""Grouped MXFP4 GEMM and stacked expert storage.

WHY, measured. After the per-call MXFP4 kernel, the MoE was 145.3 ms of a 270 ms
decode step, and inside it the expert GEMMs were 108.1 ms across 774 calls --
140 us each, against the kernel's own 130 us floor. The GEMMs were not slow;
there were 774 of them, each computing [1, 4096] @ [2048, 4096].

Fewer launches needed a LAYOUT change. 256 separate per-expert buffers cannot be
addressed by one kernel; stacked as [E, N, K//2] a program picks its expert by
index. W1 and W3 share a buffer as [E, 2I, K//2] since they take the same input
and have the same shape.

    43 layers x 6 experts x 3 weights = 774 launches
    43 layers x 2 grouped calls       =  86 launches

Measured: MoE 145.3 -> 26.0 ms, step 270 -> 143 ms.

THE HALVES ARE NOT INTERCHANGEABLE. Gate is rows [0, I) and up is [I, 2I).
V4's SwiGLU clamp is ASYMMETRIC -- up bounded both sides, gate only from above --
so swapping them silently exchanges the clamped and unclamped operands.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels.v4_grouped_moe import (  # noqa: E402
    grouped_mxfp4_gemm,
    grouped_mxfp4_gemm_torch,
)
from tnd.models.deepseek_v4_moe import V4Expert  # noqa: E402
from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts  # noqa: E402

E, D, I = 4, 64, 64


class GroupedGemmTest(unittest.TestCase):

    def test_matches_the_reference(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(2, 64, generator=g)
        w = torch.randint(0, 256, (4, 32, 32), dtype=torch.uint8, generator=g)
        s = torch.randint(120, 132, (4, 32, 2), dtype=torch.uint8, generator=g)
        ids = torch.tensor([[0, 3], [1, 2]])
        self.assertTrue(torch.allclose(grouped_mxfp4_gemm(x, w, s, ids, 32),
                                       grouped_mxfp4_gemm_torch(x, w, s, ids, 32),
                                       atol=1e-4))

    def test_each_slot_uses_its_own_expert(self):
        """Two slots pointing at different experts must give different rows."""
        x = torch.ones(1, 64)
        w = torch.zeros(2, 8, 32, dtype=torch.uint8)
        w[0] = 0x22          # expert 0: all code 2 = 1.0
        w[1] = 0x44          # expert 1: all code 4 = 2.0
        s = torch.full((2, 8, 2), 127, dtype=torch.uint8)
        out = grouped_mxfp4_gemm(x, w, s, torch.tensor([[0, 1]]), 32)
        self.assertAlmostEqual(2.0, float(out[0, 1, 0] / out[0, 0, 0]), places=3)

    def test_an_unstacked_weight_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            grouped_mxfp4_gemm(torch.randn(1, 64),
                               torch.zeros(8, 32, dtype=torch.uint8),
                               torch.zeros(8, 2, dtype=torch.uint8),
                               torch.tensor([[0]]), 32)
        self.assertIn("STACKED", str(cm.exception))

    def test_k_is_checked_against_the_half_width(self):
        with self.assertRaises(ValueError) as cm:
            grouped_mxfp4_gemm(torch.randn(1, 64),
                               torch.zeros(2, 8, 16, dtype=torch.uint8),
                               torch.zeros(2, 8, 1, dtype=torch.uint8),
                               torch.tensor([[0]]), 32)
        self.assertIn("HALF width", str(cm.exception))


class StackedExpertsTest(unittest.TestCase):

    def _filled(self):
        torch.manual_seed(0)
        se = V4StackedExperts(E, D, I, swiglu_limit=10.0, dtype=torch.bfloat16)
        per = [V4Expert(D, I, 10.0, torch.bfloat16, packed=True) for _ in range(E)]
        for e in range(E):
            for which, mod in (("w1", per[e].w1), ("w3", per[e].w3),
                               ("w2", per[e].w2)):
                with torch.no_grad():
                    mod.packed.random_(0, 256)
                    mod.scale.fill_(127)
                se.assign(e, which, mod.packed, mod.scale)
        return se, per

    def test_it_matches_the_per_expert_path_exactly(self):
        """THE EQUIVALENCE. Stacking changes layout, not arithmetic."""
        se, per = self._filled()
        x = torch.randn(2, D, dtype=torch.bfloat16)
        ids = torch.tensor([[0, 3], [1, 2]])
        w = torch.tensor([[0.6, 0.4], [0.7, 0.3]])
        got = se(x, ids, w)
        want = torch.zeros(2, D)
        for t in range(2):
            for s in range(2):
                want[t] += w[t, s] * per[int(ids[t, s])](x[t:t + 1], None)[0].float()
        self.assertTrue(torch.allclose(got, want, atol=1e-2),
                        f"max diff {(got-want).abs().max():.4f}")

    def test_w1_and_w3_occupy_distinct_halves(self):
        se = V4StackedExperts(E, D, I)
        self.assertEqual(("w13", 0, I), se.rows_for("w1"))
        self.assertEqual(("w13", I, 2 * I), se.rows_for("w3"))
        self.assertEqual(("w2", 0, D), se.rows_for("w2"))

    def test_an_unknown_weight_name_is_refused(self):
        with self.assertRaises(KeyError):
            V4StackedExperts(E, D, I).rows_for("w4")

    def test_a_wrong_shaped_assignment_is_refused(self):
        se = V4StackedExperts(E, D, I)
        with self.assertRaises(ValueError) as cm:
            se.assign(0, "w1", torch.zeros(I + 1, D // 2, dtype=torch.uint8),
                      torch.zeros(I + 1, D // 32, dtype=torch.uint8))
        self.assertIn("vs slot", str(cm.exception))

    def test_dims_must_suit_the_mx_block(self):
        with self.assertRaises(ValueError):
            V4StackedExperts(E, 48, I)          # 48 % 32 != 0

    def test_memory_is_the_same_as_per_expert(self):
        """Stacking is a layout change, not a memory change."""
        se = V4StackedExperts(E, D, I)
        stacked = sum(b.numel() for b in se.buffers())
        per = E * sum(b.numel() for b in
                      V4Expert(D, I, 0.0, torch.bfloat16, packed=True).buffers())
        self.assertEqual(per, stacked)


if __name__ == "__main__":
    unittest.main(verbosity=2)
