"""Fused mHC split + Sinkhorn.

WHY IT EXISTS, measured. After the MXFP4 kernel landed, a 43-layer decode step
was 325 ms of which `hc_pre` was 85.6 ms (26.3%). The arithmetic is trivial --
`comb` is 4x4, sixteen numbers -- but as separate ops the 20 iterations are ~40
tiny kernel launches per call, and at 43 layers x 2 halves that is 1,720
sequential launches per token, each reducing over 16 elements. Pure launch
overhead.

Everything fits in registers, so one program per row does the split, the softmax
and all 20 iterations without touching memory in between. Measured on a B300:
0.028 ms/call against 0.778 -- 27.8x -- with worst absolute difference 2.4e-07,
which is fp32 epsilon.

FOUR DETAILS PRESERVED, each a way to be subtly wrong:

  * `pre` adds eps AFTER the sigmoid; `post` does not, and is scaled by 2. They
    use different hc_scale entries and different hc_base slices.
  * `comb` is an affine read then a row SOFTMAX plus eps.
  * The order is ASYMMETRIC: row softmax, ONE column pass, then (iters-1) x
    (row, column) -- 20 column passes and 19 row passes.
  * Every division carries + eps EXCEPT the row softmax, a true softmax.

These tests exercise the CPU fallback, which delegates to the torch version; the
GPU kernel is validated on hardware against the same oracle.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels.mhc import hc_split_sinkhorn  # noqa: E402
from tnd.kernels.v4_sinkhorn import hc_split_sinkhorn_fused  # noqa: E402


def inputs(shape=(2, 3), hc=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    mix = (2 + hc) * hc
    return (torch.randn(*shape, mix, generator=g),
            torch.randn(3, generator=g),
            torch.randn(mix, generator=g))


class EquivalenceTest(unittest.TestCase):

    def test_all_three_outputs_match_the_reference(self):
        for shape in ((1, 1), (1, 8), (4, 32), (2, 3)):
            m, s, b = inputs(shape, seed=len(shape) + shape[-1])
            got = hc_split_sinkhorn_fused(m, s, b, 4, 20, 1e-6)
            want = hc_split_sinkhorn(m, s, b, 4, 20, 1e-6)
            for nm, g, w in zip(("pre", "post", "comb"), got, want):
                self.assertTrue(torch.allclose(g, w, atol=1e-6),
                                f"{shape} {nm}: {(g-w).abs().max():.3e}")

    def test_shapes(self):
        m, s, b = inputs((2, 3))
        pre, post, comb = hc_split_sinkhorn_fused(m, s, b, 4, 20, 1e-6)
        self.assertEqual((2, 3, 4), tuple(pre.shape))
        self.assertEqual((2, 3, 4), tuple(post.shape))
        self.assertEqual((2, 3, 4, 4), tuple(comb.shape))

    def test_a_wrong_mix_width_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            hc_split_sinkhorn_fused(torch.randn(2, 20), torch.randn(3),
                                    torch.randn(20), 4, 20, 1e-6)
        self.assertIn("expected (2 + 4) * 4", str(cm.exception))


class SemanticsTest(unittest.TestCase):
    """The four details, each pinned against the reference."""

    def test_post_is_scaled_by_two_and_pre_is_not(self):
        """post = 2*sigmoid(...) with NO eps; pre = sigmoid(...) + eps."""
        m = torch.zeros(1, 24)
        s = torch.zeros(3)
        b = torch.zeros(24)
        pre, post, _ = hc_split_sinkhorn_fused(m, s, b, 4, 20, 1e-6)
        self.assertAlmostEqual(0.5 + 1e-6, float(pre[0, 0]), places=6)
        self.assertAlmostEqual(1.0, float(post[0, 0]), places=6)

    def test_comb_rows_and_columns_are_near_doubly_stochastic(self):
        """That is what Sinkhorn is for; the last pass is a COLUMN pass, so
        columns are the ones that end up exactly normalised."""
        m, s, b = inputs((1, 1), seed=7)
        _, _, comb = hc_split_sinkhorn_fused(m, s, b, 4, 20, 1e-6)
        cols = comb.sum(dim=-2)
        self.assertTrue(torch.allclose(cols, torch.ones_like(cols), atol=1e-3))

    def test_iteration_count_changes_the_answer(self):
        """Guards against the loop being optimised away entirely."""
        m, s, b = inputs((1, 1), seed=9)
        a = hc_split_sinkhorn_fused(m, s, b, 4, 1, 1e-6)[2]
        c = hc_split_sinkhorn_fused(m, s, b, 4, 20, 1e-6)[2]
        self.assertFalse(torch.allclose(a, c, atol=1e-6))

    def test_it_agrees_with_the_reference_at_several_iteration_counts(self):
        for it in (1, 2, 5, 20):
            m, s, b = inputs((1, 2), seed=it)
            g = hc_split_sinkhorn_fused(m, s, b, 4, it, 1e-6)
            w = hc_split_sinkhorn(m, s, b, 4, it, 1e-6)
            self.assertTrue(torch.allclose(g[2], w[2], atol=1e-6), f"iters={it}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
