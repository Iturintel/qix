"""mHC — Manifold-Constrained Hyper-Connections, against the reference.

Every expected value comes from `inference/model.py` (`Block.hc_pre`/`hc_post`,
`ParallelHead.hc_head`) and `inference/kernel.py` (`hc_split_sinkhorn_kernel`)
shipped with `deepseek-ai/DeepSeek-V4-Flash`. The reference kernel is TileLang,
so it is transcribed here as an explicit per-token loop -- deliberately the
slowest possible form, so that it is obviously a transcription and not a second
copy of the vectorised implementation being tested.

FOUR DETAILS THAT ARE NOT GUESSABLE FROM THE SHAPES, each with its own test:

  1. `pre` adds eps AFTER the sigmoid; `post` does not, and carries a factor 2.
     They read different `hc_scale` entries (0 and 1) and different `hc_base`
     slices.
  2. The Sinkhorn sequence is NOT `iters` symmetric passes. It is one row
     softmax, then ONE column pass, then (iters-1) x (row, column) -- so
     `iters` column passes and `iters-1` row passes, starting and ending on a
     column.
  3. `hc_post` contracts comb's FIRST index: einsum("...jk,...jd->...kd"). The
     other direction type-checks, runs, and mixes the copies the wrong way.
  4. The normalisation in `hc_pre` divides the PROJECTION by the input's RMS
     (`F.linear(x, hc_fn) * rsqrt`), which is not RMSNorm applied to x first.

CPU-only, fp32.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_BUILD = os.environ.get("TND_BUILD_DIR", os.path.join(_REPO, "build"))
if os.path.isdir(_BUILD):
    sys.path.insert(0, _BUILD)
sys.path.insert(0, os.path.join(_REPO, "python"))

import torch                       # noqa: E402
import torch.nn.functional as F    # noqa: E402

HC, D, ITERS, EPS, NEPS = 4, 16, 20, 1e-6, 1e-6
MIX = (2 + HC) * HC
TOL = 1e-5          # fp32; the reference loops where we vectorise


def ref_sinkhorn(mixes, scale, base, hc=HC, iters=ITERS, eps=EPS):
    """Per-token transcription of hc_split_sinkhorn_kernel."""
    n = mixes.shape[0]
    pre = torch.empty(n, hc)
    post = torch.empty(n, hc)
    comb = torch.empty(n, hc, hc)
    for i in range(n):
        ms = mixes[i]
        for j in range(hc):
            pre[i, j] = torch.sigmoid(ms[j] * scale[0] + base[j]) + eps
        for j in range(hc):
            post[i, j] = 2 * torch.sigmoid(ms[j + hc] * scale[1] + base[j + hc])
        c = torch.empty(hc, hc)
        for j in range(hc):
            for k in range(hc):
                c[j, k] = ms[j * hc + k + hc * 2] * scale[2] + base[j * hc + k + hc * 2]
        c = c.softmax(-1) + eps
        c = c / (c.sum(-2, keepdim=True) + eps)
        for _ in range(iters - 1):
            c = c / (c.sum(-1, keepdim=True) + eps)
            c = c / (c.sum(-2, keepdim=True) + eps)
        comb[i] = c
    return pre, post, comb


class SinkhornTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.mixes = torch.randn(6, MIX)
        self.scale = torch.randn(3)
        self.base = torch.randn(MIX)

    def _ours(self, iters=ITERS):
        from tnd.kernels.mhc import hc_split_sinkhorn
        return hc_split_sinkhorn(self.mixes, self.scale, self.base, HC, iters, EPS)

    def test_matches_the_reference(self):
        p1, q1, c1 = self._ours()
        p2, q2, c2 = ref_sinkhorn(self.mixes, self.scale, self.base)
        self.assertLess((p1 - p2).abs().max().item(), TOL)
        self.assertLess((q1 - q2).abs().max().item(), TOL)
        self.assertLess((c1 - c2).abs().max().item(), TOL)

    def test_post_carries_the_factor_two_and_no_eps(self):
        """Detail 1. `post = 2*sigmoid(...)`, no eps -- so it can reach 2.0 and
        its minimum is 0, unlike `pre` whose minimum is eps."""
        big = self.mixes.clone()
        big[:, HC:2 * HC] = 1e4          # saturate the post sigmoid
        from tnd.kernels.mhc import hc_split_sinkhorn
        scale = torch.ones(3)
        _, post, _ = hc_split_sinkhorn(big, scale, torch.zeros(MIX), HC, 2, EPS)
        self.assertTrue(torch.allclose(post, torch.full_like(post, 2.0), atol=1e-4))

    def test_pre_adds_eps_after_the_sigmoid(self):
        """Detail 1, other half. Saturate pre NEGATIVE: sigmoid -> 0, so the
        result is exactly eps. Without the eps it would be 0."""
        small = self.mixes.clone()
        small[:, :HC] = -1e4
        from tnd.kernels.mhc import hc_split_sinkhorn
        pre, _, _ = hc_split_sinkhorn(small, torch.ones(3), torch.zeros(MIX), HC, 2, EPS)
        self.assertTrue(torch.allclose(pre, torch.full_like(pre, EPS), atol=1e-9))

    def test_the_asymmetric_pass_count_is_immaterial(self):
        """Detail 2, CORRECTED.

        I first asserted the opposite -- that `iters` symmetric passes would
        give a different comb, so the asymmetry had to be implemented exactly.
        Measurement says no: the row softmax already leaves rows summing to 1,
        so the row pass the reference skips is a no-op, and Sinkhorn converges
        well before 20 iterations. The two agree to fp32 epsilon.

        The transcription still follows the reference, because matching it costs
        nothing. But this test records the TRUE relationship, so nobody defends
        the exact pass order as load-bearing when it is not.
        """
        _, _, ours = self._ours(iters=ITERS)
        n, hc = self.mixes.shape[0], HC
        c = (self.mixes[:, 2 * hc:] * self.scale[2] + self.base[2 * hc:]).reshape(n, hc, hc)
        c = c.softmax(-1) + EPS
        for _ in range(ITERS):                      # symmetric: iters x (row, col)
            c = c / (c.sum(-1, keepdim=True) + EPS)
            c = c / (c.sum(-2, keepdim=True) + EPS)
        self.assertLess((ours - c).abs().max().item(), 1e-6,
                        "Sinkhorn converges; these should agree at 20 iterations")

    def test_the_skipped_row_pass_sits_where_it_is_a_no_op(self):
        """WHY the asymmetry is immaterial -- stated precisely, at the second
        attempt.

        My first explanation was that "the skipped row pass is a no-op", and my
        first test checked rows after one full iteration. Both were wrong: our
        sequence ENDS on a column pass, which breaks row normalisation (row
        deviation 0.497 at iters=1).

        The true reason is narrower. The pass the reference omits is the one
        IMMEDIATELY AFTER the row softmax -- and there, and only there, a row
        normalise divides by ~1. Downstream row passes matter and are kept.
        """
        hc = HC
        raw = (self.mixes[:, 2 * hc:] * self.scale[2] + self.base[2 * hc:]) \
            .reshape(self.mixes.shape[0], hc, hc)
        after_softmax = raw.softmax(-1) + EPS
        # Rows sum to 1 + hc*eps, so a row normalise here is a division by ~1.
        self.assertLess((after_softmax.sum(-1) - 1.0).abs().max().item(), 1e-4)
        row_normed = after_softmax / (after_softmax.sum(-1, keepdim=True) + EPS)
        self.assertLess((row_normed - after_softmax).abs().max().item(), 1e-5,
                        "a row pass right after the softmax changes nothing -- "
                        "which is exactly the pass the reference skips")

    def test_comb_is_doubly_near_stochastic(self):
        """A property check, not a transcription: after Sinkhorn both margins
        should be close to 1. Catches a comb that is normalised on one axis
        only."""
        _, _, comb = self._ours()
        self.assertLess((comb.sum(-1) - 1.0).abs().max().item(), 0.05)
        self.assertLess((comb.sum(-2) - 1.0).abs().max().item(), 0.05)

    def test_bad_shapes_refuse(self):
        from tnd.kernels.mhc import hc_split_sinkhorn
        with self.assertRaises(ValueError):
            hc_split_sinkhorn(torch.randn(2, MIX + 1), self.scale, self.base, HC)
        with self.assertRaises(ValueError):
            hc_split_sinkhorn(self.mixes, torch.randn(2), self.base, HC)
        with self.assertRaises(ValueError):
            hc_split_sinkhorn(self.mixes, self.scale, torch.randn(MIX - 1), HC)


class PreAndPostTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(1)
        self.hc_fn = torch.randn(MIX, HC * D)
        self.hc_base = torch.randn(MIX)
        self.hc_scale = torch.randn(3)
        self.stream = torch.randn(5, HC, D)

    def _ref_pre(self, x):
        shape, dtype = x.size(), x.dtype
        xf = x.flatten(1).float()
        rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + NEPS)
        mixes = F.linear(xf, self.hc_fn) * rsqrt
        pre, post, comb = ref_sinkhorn(mixes, self.hc_scale, self.hc_base)
        y = torch.sum(pre.unsqueeze(-1) * xf.view(shape), dim=1)
        return y.to(dtype), post, comb

    def test_hc_pre_matches_the_reference(self):
        from tnd.kernels.mhc import hc_pre
        y1, _, _ = hc_pre(self.stream, self.hc_fn, self.hc_scale, self.hc_base,
                          HC, ITERS, NEPS, EPS)
        y2, _, _ = self._ref_pre(self.stream)
        self.assertLess((y1 - y2).abs().max().item(), TOL)
        self.assertEqual((5, D), tuple(y1.shape))

    def test_hc_post_matches_the_reference(self):
        from tnd.kernels.mhc import hc_post
        _, post, comb = self._ref_pre(self.stream)
        out = torch.randn(5, D)
        ref = (post.unsqueeze(-1) * out.unsqueeze(-2)
               + torch.sum(comb.unsqueeze(-1) * self.stream.unsqueeze(-2), dim=1))
        got = hc_post(out, self.stream, post, comb)
        self.assertLess((got - ref).abs().max().item(), TOL)
        self.assertEqual((5, HC, D), tuple(got.shape))

    def test_the_contraction_direction_matters(self):
        """Detail 3. Contracting comb's SECOND index runs and is wrong."""
        from tnd.kernels.mhc import hc_post
        _, post, comb = self._ref_pre(self.stream)
        out = torch.randn(5, D)
        right = hc_post(out, self.stream, post, comb)
        wrong = (post.unsqueeze(-1) * out.unsqueeze(-2)
                 + torch.einsum("...jk,...kd->...jd", comb, self.stream))
        self.assertGreater((right - wrong).abs().max().item(), 1e-3)

    def test_scaling_the_projection_equals_scaling_the_input(self):
        """Detail 4, CORRECTED.

        I first asserted that `F.linear(x, fn) * rsqrt` differs from projecting
        `x * rsqrt`. It does not: F.linear is linear and rsqrt is one scalar per
        row, so the two are algebraically identical. Pinned as an EQUALITY so
        the docstring cannot drift back to claiming a distinction.

        The form only matters against a WEIGHTED RMSNorm (`x * rsqrt * w`),
        which is a different function -- and the reference applies no weight
        here; attn_norm/ffn_norm come after this reduction.
        """
        from tnd.kernels.mhc import hc_pre, hc_split_sinkhorn
        y_ours, _, _ = hc_pre(self.stream, self.hc_fn, self.hc_scale,
                              self.hc_base, HC, ITERS, NEPS, EPS)
        xf = self.stream.flatten(1).float()
        rs = torch.rsqrt(xf.square().mean(-1, keepdim=True) + NEPS)
        mixes_scaled_input = F.linear(xf * rs, self.hc_fn)
        pre_w, _, _ = hc_split_sinkhorn(mixes_scaled_input, self.hc_scale,
                                        self.hc_base, HC, ITERS, EPS)
        y_same = torch.sum(pre_w.unsqueeze(-1) * xf.view(self.stream.shape), dim=1)
        self.assertLess((y_ours - y_same).abs().max().item(), 1e-5)

    def test_a_weighted_rmsnorm_would_differ(self):
        """The distinction that IS real, so the correction does not overshoot
        into 'the placement never matters'."""
        from tnd.kernels.mhc import hc_pre, hc_split_sinkhorn
        y_ours, _, _ = hc_pre(self.stream, self.hc_fn, self.hc_scale,
                              self.hc_base, HC, ITERS, NEPS, EPS)
        xf = self.stream.flatten(1).float()
        rs = torch.rsqrt(xf.square().mean(-1, keepdim=True) + NEPS)
        w = torch.randn(HC * D).abs() + 0.5          # a learned RMSNorm weight
        pre_w, _, _ = hc_split_sinkhorn(F.linear(xf * rs * w, self.hc_fn),
                                        self.hc_scale, self.hc_base, HC, ITERS, EPS)
        y_weighted = torch.sum(pre_w.unsqueeze(-1) * xf.view(self.stream.shape), dim=1)
        self.assertGreater((y_ours - y_weighted).abs().max().item(), 1e-4)

    def test_leading_dims_are_free(self):
        """TND passes flat [T, hc, d]; the reference is [B, S, hc, d]."""
        from tnd.kernels.mhc import hc_pre, hc_post
        s = torch.randn(2, 3, HC, D)
        y, post, comb = hc_pre(s, self.hc_fn, self.hc_scale, self.hc_base,
                               HC, ITERS, NEPS, EPS)
        self.assertEqual((2, 3, D), tuple(y.shape))
        self.assertEqual((2, 3, HC, HC), tuple(comb.shape))
        self.assertEqual((2, 3, HC, D), tuple(hc_post(y, s, post, comb).shape))


class HeadAndExpandTest(unittest.TestCase):

    def test_head_reduce_matches_the_reference(self):
        """ParallelHead.hc_head: same normalisation, NO Sinkhorn, hc_fn is
        [hc, hc*d] so mixes IS pre."""
        from tnd.kernels.mhc import hc_reduce_head
        torch.manual_seed(2)
        fn = torch.randn(HC, HC * D)
        base = torch.randn(HC)
        scale = torch.randn(1)
        stream = torch.randn(4, HC, D)
        shape = stream.shape
        x = stream.flatten(1).float()
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + NEPS)
        mixes = F.linear(x, fn) * rsqrt
        pre = torch.sigmoid(mixes * scale + base) + EPS
        ref = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=1)
        got = hc_reduce_head(stream, fn, scale, base, NEPS, EPS)
        self.assertLess((got - ref).abs().max().item(), TOL)
        self.assertEqual((4, D), tuple(got.shape))

    def test_expand_makes_real_copies(self):
        """A view/expand would alias, and the first hc_post writes each copy
        differently."""
        from tnd.kernels.mhc import hc_expand
        h = torch.randn(5, D)
        s = hc_expand(h, HC)
        self.assertEqual((5, HC, D), tuple(s.shape))
        s[:, 0, :] += 1.0
        self.assertFalse(torch.allclose(s[:, 0, :], s[:, 1, :]),
                         "copies must be independent, not aliased")

    def test_expand_then_head_reduce_round_trips_shapes(self):
        from tnd.kernels.mhc import hc_expand, hc_reduce_head
        h = torch.randn(3, D)
        s = hc_expand(h, HC)
        out = hc_reduce_head(s, torch.randn(HC, HC * D), torch.randn(1),
                             torch.randn(HC), NEPS, EPS)
        self.assertEqual(tuple(h.shape), tuple(out.shape))


if __name__ == "__main__":
    unittest.main()
