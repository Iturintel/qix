"""2f: the V4 decoder block -- mHC wiring.

V4's residual is not one tensor. The stream is [b, s, hc_mult, d], and each
sublayer collapses it to one copy, runs, then re-expands to hc copies as a
learned mix of its own output and a Sinkhorn-normalised mix of the old copies.
So there is no residual ADD anywhere in the block, and entering with [b, s, d]
means the wiring was skipped entirely.

Four ways to wire it wrongly, all of which run:

  1. Normalise before reducing. attn_norm/ffn_norm are WEIGHTED RMSNorms and come
     AFTER hc_pre; hc_pre does its own unweighted normalisation. Applying a
     weighted norm to the hc*d stream is a different function and a different
     parameter shape.
  2. Share one hc parameter set between the attention and FFN halves. Halves the
     parameter count and ties two mixings that the checkpoint keeps separate.
  3. Replace hc_post with `residual + x`. Shapes do not even agree, but summing
     over the hc axis first would make them agree and silently discard the
     learned mixing.
  4. Get mix_hc wrong. It is (2+hc)*hc = pre(hc) + post(hc) + comb(hc*hc), 24 at
     hc_mult=4. Any other width mis-slices all three.

The oracle is Block.forward transcribed from the reference.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tnd.kernels.mhc import hc_expand, hc_split_sinkhorn  # noqa: E402
from tnd.models.deepseek_v4_block import V4Block, mix_hc_width  # noqa: E402

D, HC = 32, 4


class Identity(nn.Module):
    def forward(self, x, **kw):
        return x


class Scale(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x, **kw):
        return x * self.k


def make_block(seed=0, hc=HC, attn=None, ffn=None):
    torch.manual_seed(seed)
    b = V4Block(0, D, attn or Identity(), ffn or Identity(), hc_mult=hc)
    with torch.no_grad():
        for p in (b.hc_attn_fn, b.hc_ffn_fn, b.hc_attn_base, b.hc_ffn_base):
            p.normal_(0, 0.5)
        b.attn_norm_weight.normal_(1.0, 0.1)
        b.ffn_norm_weight.normal_(1.0, 0.1)
    return b


def ref_block_forward(blk, stream):
    """Transcribed from the reference Block.forward + hc_pre + hc_post."""
    def ref_pre(x, fn, scale, base):
        shape = x.shape
        xf = x.flatten(2).float()
        rs = torch.rsqrt(xf.square().mean(-1, keepdim=True) + blk.norm_eps)
        mixes = F.linear(xf, fn) * rs
        pre, post, comb = hc_split_sinkhorn(mixes, scale, base, blk.hc_mult,
                                            blk.hc_sinkhorn_iters, blk.hc_eps)
        y = torch.sum(pre.unsqueeze(-1) * xf.view(shape), dim=2)
        return y.to(x.dtype), post, comb

    def ref_post(x, residual, post, comb):
        y = (post.unsqueeze(-1) * x.unsqueeze(-2)
             + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2))
        return y.type_as(x)

    def rms(x, w):
        h = x.float()
        h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + blk.norm_eps)
        return (h * w).to(x.dtype)

    residual = stream
    x, post, comb = ref_pre(stream, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base)
    x = rms(x, blk.attn_norm_weight)
    x = blk.attn(x)
    stream = ref_post(x, residual, post, comb)

    residual = stream
    x, post, comb = ref_pre(stream, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base)
    x = rms(x, blk.ffn_norm_weight)
    x = blk.ffn(x)
    return ref_post(x, residual, post, comb)


class WidthTest(unittest.TestCase):

    def test_mix_hc_is_pre_plus_post_plus_comb(self):
        for hc in (1, 2, 4, 8):
            self.assertEqual(hc + hc + hc * hc, mix_hc_width(hc))
        self.assertEqual(24, mix_hc_width(4))

    def test_the_parameters_have_the_widths_the_split_expects(self):
        b = make_block()
        mix = mix_hc_width(HC)
        self.assertEqual((mix, HC * D), tuple(b.hc_attn_fn.shape))
        self.assertEqual((mix,), tuple(b.hc_attn_base.shape))
        self.assertEqual((3,), tuple(b.hc_attn_scale.shape))

    def test_the_two_halves_have_separate_parameters(self):
        b = make_block()
        self.assertIsNot(b.hc_attn_fn, b.hc_ffn_fn)
        self.assertFalse(torch.equal(b.hc_attn_fn, b.hc_ffn_fn),
                         "attention and FFN mixings must not be tied")

    def test_the_weighted_norms_are_over_d_not_hc_times_d(self):
        """They come AFTER the hc_pre reduction, so their width is d."""
        b = make_block()
        self.assertEqual((D,), tuple(b.attn_norm_weight.shape))
        self.assertEqual((D,), tuple(b.ffn_norm_weight.shape))


class StreamShapeTest(unittest.TestCase):

    def test_stream_in_stream_out(self):
        b = make_block()
        s = hc_expand(torch.randn(2, 5, D), HC)
        out = b(s)
        self.assertEqual((2, 5, HC, D), tuple(out.shape))
        self.assertTrue(torch.isfinite(out).all())

    def test_a_plain_residual_is_refused(self):
        b = make_block()
        with self.assertRaises(ValueError) as cm:
            b(torch.randn(2, 5, D))
        self.assertIn("hc_mult parallel", str(cm.exception))

    def test_the_wrong_hc_depth_is_refused(self):
        b = make_block()
        with self.assertRaises(ValueError):
            b(torch.randn(2, 5, HC + 1, D))


class ReferenceParityTest(unittest.TestCase):

    def test_matches_the_reference_block_forward(self):
        for seed in (1, 2, 3):
            b = make_block(seed)
            s = hc_expand(torch.randn(2, 6, D, generator=torch.Generator().manual_seed(seed)), HC)
            got, want = b(s), ref_block_forward(b, s)
            self.assertTrue(torch.allclose(got, want, atol=1e-5),
                            f"seed={seed}: max diff {(got-want).abs().max().item():.3e}")

    def test_it_matches_with_a_non_trivial_sublayer_too(self):
        """An identity sublayer could hide an ordering error."""
        b = make_block(4, attn=Scale(0.3), ffn=Scale(-1.7))
        s = hc_expand(torch.randn(1, 4, D, generator=torch.Generator().manual_seed(9)), HC)
        self.assertTrue(torch.allclose(b(s), ref_block_forward(b, s), atol=1e-5))


class NotAPlainResidualTest(unittest.TestCase):

    def test_the_copies_diverge(self):
        """They enter identical (hc_expand duplicates) and must not stay so --
        hc_post writes each copy differently. If they stayed equal, the mixing
        is doing nothing and a plain residual would be indistinguishable."""
        b = make_block(5)
        s = hc_expand(torch.randn(1, 4, D, generator=torch.Generator().manual_seed(5)), HC)
        for i in range(1, HC):
            self.assertTrue(torch.allclose(s[:, :, 0], s[:, :, i]),
                            "hc_expand must start from identical copies")
        out = b(s)
        spread = max((out[:, :, 0] - out[:, :, i]).abs().max().item()
                     for i in range(1, HC))
        self.assertGreater(spread, 1e-4, "the hc copies never diverged")

    def test_the_output_is_not_the_input_plus_the_sublayer_output(self):
        """With identity sublayers, a plain residual would give 2*stream."""
        b = make_block(6)
        s = hc_expand(torch.randn(1, 3, D, generator=torch.Generator().manual_seed(6)), HC)
        out = b(s)
        self.assertFalse(torch.allclose(out, s * 2, atol=1e-2))
        self.assertFalse(torch.allclose(out, s, atol=1e-3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
