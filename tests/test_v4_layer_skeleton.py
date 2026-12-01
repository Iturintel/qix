"""DeepSeek-V4 mHC layer skeleton (W2) — GPU-free verification.

Verifies that ``v4_layer_forward`` and ``DeepseekV4DecoderLayer`` reproduce
``Block.forward`` (``inference/model.py:688-700``) exactly, using the landed
ops from ``tnd.kernels.mhc`` (hc_pre, hc_post, hc_reduce_head, hc_expand).

The reference's real ``Attention`` and ``MoE`` require a GPU, so both are
stubbed to FIXED tensors — the test is not comparing against the reference's
*output* (that needs the GPU), it is comparing the fast path against a slow,
explicit per-token transcription of the same math with the same stubs.  If the
wiring is right, the two agree to fp32 tolerance.

Three checks:
  (a) ``v4_layer_forward`` output == slow transcription of model.py:688-700
      with attn_fn / ffn_fn stubbed to fixed tensors.
  (b) Stream shape ``[b, s, hc, d]`` invariant survives the layer.
  (c) ``hc_expand`` → layer(s) → ``hc_reduce_head`` round-trips at tiny shapes.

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

from tnd.kernels.mhc import (      # noqa: E402
    hc_pre,
    hc_post,
    hc_reduce_head,
    hc_expand,
)
from tnd.models.deepseek_v4 import (  # noqa: E402
    v4_layer_forward,
    DeepseekV4DecoderLayer,
)

# Tiny shapes — keep the test fast on CPU.
B, S, HC, D = 2, 3, 4, 16
ITERS, EPS, NEPS = 20, 1e-6, 1e-6
MIX = (2 + HC) * HC
TOL = 1e-5          # fp32; the reference loops where we vectorise


# ---------------------------------------------------------------------------
# Slow per-token transcription of hc_split_sinkhorn (for the reference layer).
# ---------------------------------------------------------------------------
def _ref_sinkhorn(mixes, scale, base, hc=HC, iters=ITERS, eps=EPS):
    """Per-token transcription of ``hc_split_sinkhorn_kernel``.

    Identical to the one in ``test_mhc.py`` — the deliberately slowest form so
    it is obviously a transcription and not a second copy of the vectorised
    code under test.
    """
    *lead, _ = mixes.shape
    n = int(torch.tensor(lead).prod())
    m_flat = mixes.reshape(n, -1)
    pre = torch.empty(n, hc)
    post = torch.empty(n, hc)
    comb = torch.empty(n, hc, hc)
    for i in range(n):
        ms = m_flat[i]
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
    out_shape = (*lead, hc)
    return pre.reshape(out_shape), post.reshape(out_shape), comb.reshape(*lead, hc, hc)


def _ref_rmsnorm(x, weight, eps=NEPS):
    """Slow RMSNorm matching ``inference/model.py:191-196``."""
    dtype = x.dtype
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return (weight * xf).to(dtype)


def _ref_hc_pre(stream, hc_fn, hc_scale, hc_base):
    """Slow hc_pre matching ``model.py:673-681``."""
    shape, dtype = stream.shape, stream.dtype
    x = stream.flatten(-2).float()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + NEPS)
    mixes = F.linear(x, hc_fn) * rsqrt
    pre, post, comb = _ref_sinkhorn(mixes, hc_scale, hc_base)
    y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=-2)
    return y.to(dtype), post, comb


def _ref_hc_post(x, residual, post, comb):
    """Slow hc_post matching ``model.py:683-686``.

    The reference uses ``dim=2`` (absolute), which for the broadcast
    ``[b,s,hc,hc,d]`` product contracts the FIRST hc index (j):
    ``sum_j comb[...,j,k] * residual[...,j,:] -> [...,k,:]``.
    Using ``dim=-2`` would contract the SECOND index (k) and mix the
    copies the wrong way round — a plausible typo that produces a
    plausible-but-wrong transcription.
    """
    y = post.unsqueeze(-1) * x.unsqueeze(-2) + \
        torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
    return y.type_as(x)


def ref_v4_layer(
    stream,
    start_pos,
    input_ids,
    *,
    hc_attn_fn, hc_attn_base, hc_attn_scale,
    hc_ffn_fn, hc_ffn_base, hc_ffn_scale,
    attn_fn, ffn_fn,
    attn_norm_w, ffn_norm_w,
    norm_eps=NEPS, hc_mult=HC, sinkhorn_iters=ITERS, hc_eps=EPS,
):
    """Slow per-token transcription of ``Block.forward`` (model.py:688-700).

    ``attn_fn`` / ``ffn_fn`` are the SAME fixed-tensor stubs used by the fast
    path, so any discrepancy is a wiring bug, not a stub difference.
    """
    # attention half (model.py:689-693)
    residual = stream
    x, post, comb = _ref_hc_pre(stream, hc_attn_fn, hc_attn_scale, hc_attn_base)
    x = _ref_rmsnorm(x, attn_norm_w, norm_eps)
    x = attn_fn(x, start_pos)
    x = _ref_hc_post(x, residual, post, comb)

    # FFN half (model.py:695-699)
    residual = x
    x, post, comb = _ref_hc_pre(x, hc_ffn_fn, hc_ffn_scale, hc_ffn_base)
    x = _ref_rmsnorm(x, ffn_norm_w, norm_eps)
    x = ffn_fn(x, input_ids)
    x = _ref_hc_post(x, residual, post, comb)
    return x


# ---------------------------------------------------------------------------
# Fixed-tensor stubs for attn_fn / ffn_fn.
#
# The reference calls attn(x, start_pos) and ffn(x, input_ids).  We stub them
# as callables that return a tensor of the right shape ([..., d]) derived from
# their input.  The real ``Attention`` / ``MoE`` ARE functions of ``x``; a
# stub that returns ``torch.full_like(x, c)`` would discard its input and make
# the norm-weight wiring check (test_norm_weight_is_actually_applied)
# untestable — changing the weight would produce zero change in output because
# the normalised ``x`` is thrown away.  The stub multiplies ``x`` by a fixed
# scalar instead, so it depends on ``x`` while remaining cheap and GPU-free.
# ---------------------------------------------------------------------------
class _FixedStub:
    """Callable returning ``x * value``, ignoring the non-tensor argument.

    ``attn_fn`` / ``ffn_fn`` are called AFTER hc_pre has reduced the stream
    from ``[..., hc, d]`` to ``[..., d]``, so the input ``x`` is already
    ``[..., d]``.  The stub scales ``x`` by a constant — that keeps it a
    function of ``x`` (so the RMSNorm weight upstream is observable) while
    remaining independent of the real attention/FFN kernels.
    """

    def __init__(self, value: float = 0.5):
        self._value = value

    def __call__(self, x, _arg=None):
        return x * self._value


class TestV4LayerForward(unittest.TestCase):
    """(a) v4_layer_forward output == slow transcription."""

    def setUp(self):
        torch.manual_seed(42)
        self.hc_attn_fn = torch.randn(MIX, HC * D)
        self.hc_attn_base = torch.randn(MIX)
        self.hc_attn_scale = torch.randn(3)
        self.hc_ffn_fn = torch.randn(MIX, HC * D)
        self.hc_ffn_base = torch.randn(MIX)
        self.hc_ffn_scale = torch.randn(3)
        self.attn_norm_w = torch.ones(D)
        self.ffn_norm_w = torch.ones(D)
        self.stream = torch.randn(B, S, HC, D)
        self.input_ids = torch.zeros(B, S, dtype=torch.long)
        self.attn_stub = _FixedStub(0.5)
        self.ffn_stub = _FixedStub(-0.3)

    def test_fast_path_matches_slow_transcription(self):
        """The core contract: v4_layer_forward == ref_v4_layer with same stubs."""
        got = v4_layer_forward(
            self.stream, 0, self.input_ids,
            hc_attn_fn=self.hc_attn_fn,
            hc_attn_base=self.hc_attn_base,
            hc_attn_scale=self.hc_attn_scale,
            hc_ffn_fn=self.hc_ffn_fn,
            hc_ffn_base=self.hc_ffn_base,
            hc_ffn_scale=self.hc_ffn_scale,
            attn_fn=self.attn_stub,
            ffn_fn=self.ffn_stub,
            attn_norm_w=self.attn_norm_w,
            ffn_norm_w=self.ffn_norm_w,
            norm_eps=NEPS, hc_mult=HC, sinkhorn_iters=ITERS, hc_eps=EPS,
        )
        ref = ref_v4_layer(
            self.stream, 0, self.input_ids,
            hc_attn_fn=self.hc_attn_fn,
            hc_attn_base=self.hc_attn_base,
            hc_attn_scale=self.hc_attn_scale,
            hc_ffn_fn=self.hc_ffn_fn,
            hc_ffn_base=self.hc_ffn_base,
            hc_ffn_scale=self.hc_ffn_scale,
            attn_fn=self.attn_stub,
            ffn_fn=self.ffn_stub,
            attn_norm_w=self.attn_norm_w,
            ffn_norm_w=self.ffn_norm_w,
        )
        self.assertLess((got - ref).abs().max().item(), TOL)

    def test_output_shape_is_stream_shape(self):
        """(b) Stream shape [b, s, hc, d] invariant survives the layer."""
        got = v4_layer_forward(
            self.stream, 0, self.input_ids,
            hc_attn_fn=self.hc_attn_fn,
            hc_attn_base=self.hc_attn_base,
            hc_attn_scale=self.hc_attn_scale,
            hc_ffn_fn=self.hc_ffn_fn,
            hc_ffn_base=self.hc_ffn_base,
            hc_ffn_scale=self.hc_ffn_scale,
            attn_fn=self.attn_stub,
            ffn_fn=self.ffn_stub,
            attn_norm_w=self.attn_norm_w,
            ffn_norm_w=self.ffn_norm_w,
            norm_eps=NEPS, hc_mult=HC, sinkhorn_iters=ITERS, hc_eps=EPS,
        )
        self.assertEqual(tuple(got.shape), (B, S, HC, D))

    def test_shape_invariant_flat_leading_dims(self):
        """(b) Also works with flat [T, hc, d] leading dims (no batch/seq)."""
        stream = torch.randn(7, HC, D)
        got = v4_layer_forward(
            stream, 0, None,
            hc_attn_fn=self.hc_attn_fn,
            hc_attn_base=self.hc_attn_base,
            hc_attn_scale=self.hc_attn_scale,
            hc_ffn_fn=self.hc_ffn_fn,
            hc_ffn_base=self.hc_ffn_base,
            hc_ffn_scale=self.hc_ffn_scale,
            attn_fn=self.attn_stub,
            ffn_fn=self.ffn_stub,
            attn_norm_w=self.attn_norm_w,
            ffn_norm_w=self.ffn_norm_w,
            norm_eps=NEPS, hc_mult=HC, sinkhorn_iters=ITERS, hc_eps=EPS,
        )
        self.assertEqual(tuple(got.shape), (7, HC, D))

    def test_norm_weight_is_actually_applied(self):
        """The norm weight must be applied, not ignored — a wiring check."""
        # Use a non-trivial weight and verify the output differs from weight=1.
        w = torch.randn(D)
        got_weighted = v4_layer_forward(
            self.stream, 0, self.input_ids,
            hc_attn_fn=self.hc_attn_fn,
            hc_attn_base=self.hc_attn_base,
            hc_attn_scale=self.hc_attn_scale,
            hc_ffn_fn=self.hc_ffn_fn,
            hc_ffn_base=self.hc_ffn_base,
            hc_ffn_scale=self.hc_ffn_scale,
            attn_fn=self.attn_stub,
            ffn_fn=self.ffn_stub,
            attn_norm_w=w,
            ffn_norm_w=w,
            norm_eps=NEPS, hc_mult=HC, sinkhorn_iters=ITERS, hc_eps=EPS,
        )
        got_ones = v4_layer_forward(
            self.stream, 0, self.input_ids,
            hc_attn_fn=self.hc_attn_fn,
            hc_attn_base=self.hc_attn_base,
            hc_attn_scale=self.hc_attn_scale,
            hc_ffn_fn=self.hc_ffn_fn,
            hc_ffn_base=self.hc_ffn_base,
            hc_ffn_scale=self.hc_ffn_scale,
            attn_fn=self.attn_stub,
            ffn_fn=self.ffn_stub,
            attn_norm_w=torch.ones(D),
            ffn_norm_w=torch.ones(D),
            norm_eps=NEPS, hc_mult=HC, sinkhorn_iters=ITERS, hc_eps=EPS,
        )
        self.assertGreater((got_weighted - got_ones).abs().max().item(), 1e-3)


class TestDeepseekV4DecoderLayer(unittest.TestCase):
    """The nn.Module wrapper around v4_layer_forward."""

    def setUp(self):
        torch.manual_seed(99)
        self.layer = DeepseekV4DecoderLayer(
            dim=D, hc_mult=HC, norm_eps=NEPS,
            sinkhorn_iters=ITERS, hc_eps=EPS,
        )
        # Initialise the HC parameters (they start as empty tensors).
        with torch.no_grad():
            self.layer.hc_attn_fn.normal_()
            self.layer.hc_ffn_fn.normal_()
            self.layer.hc_attn_base.normal_()
            self.layer.hc_ffn_base.normal_()
            self.layer.hc_attn_scale.normal_()
            self.layer.hc_ffn_scale.normal_()
            self.layer.attn_norm.weight.normal_()
            self.layer.ffn_norm.weight.normal_()
        self.stream = torch.randn(B, S, HC, D)
        self.input_ids = torch.zeros(B, S, dtype=torch.long)

    def test_forward_matches_functional_form(self):
        """Module.forward == v4_layer_forward with the same parameters."""
        stub = _FixedStub(0.1)
        self.layer.attn = stub
        self.layer.mlp = stub
        got = self.layer(self.stream, 0, self.input_ids)
        ref = v4_layer_forward(
            self.stream, 0, self.input_ids,
            hc_attn_fn=self.layer.hc_attn_fn,
            hc_attn_base=self.layer.hc_attn_base,
            hc_attn_scale=self.layer.hc_attn_scale,
            hc_ffn_fn=self.layer.hc_ffn_fn,
            hc_ffn_base=self.layer.hc_ffn_base,
            hc_ffn_scale=self.layer.hc_ffn_scale,
            attn_fn=stub,
            ffn_fn=stub,
            attn_norm_w=self.layer.attn_norm.weight,
            ffn_norm_w=self.layer.ffn_norm.weight,
            norm_eps=NEPS, hc_mult=HC, sinkhorn_iters=ITERS, hc_eps=EPS,
        )
        self.assertLess((got - ref).abs().max().item(), TOL)

    def test_shape_invariant(self):
        """(b) [b, s, hc, d] survives the module forward."""
        self.layer.attn = _FixedStub(0.0)
        self.layer.mlp = _FixedStub(0.0)
        got = self.layer(self.stream, 0, self.input_ids)
        self.assertEqual(tuple(got.shape), (B, S, HC, D))

    def test_raises_without_attn_mlp_assigned(self):
        """Calling forward before attn/mlp are wired must raise, not silently
        proceed with None."""
        with self.assertRaises(RuntimeError):
            self.layer(self.stream, 0, self.input_ids)

    def test_parameter_shapes_match_reference(self):
        """Parameter shapes match Block.__init__ (model.py:663-671)."""
        mix_hc = (2 + HC) * HC
        hc_dim = HC * D
        self.assertEqual(tuple(self.layer.hc_attn_fn.shape), (mix_hc, hc_dim))
        self.assertEqual(tuple(self.layer.hc_ffn_fn.shape), (mix_hc, hc_dim))
        self.assertEqual(tuple(self.layer.hc_attn_base.shape), (mix_hc,))
        self.assertEqual(tuple(self.layer.hc_ffn_base.shape), (mix_hc,))
        self.assertEqual(tuple(self.layer.hc_attn_scale.shape), (3,))
        self.assertEqual(tuple(self.layer.hc_ffn_scale.shape), (3,))
        self.assertEqual(tuple(self.layer.attn_norm.weight.shape), (D,))
        self.assertEqual(tuple(self.layer.ffn_norm.weight.shape), (D,))


class TestExpandReduceRoundTrip(unittest.TestCase):
    """(c) hc_expand → layer(s) → hc_reduce_head round-trips at tiny shapes."""

    def test_expand_layer_reduce_pipeline_runs(self):
        """The full pipeline: embed → expand → decoder layer → reduce → [b,s,d].

        This is the shape-level contract from Transformer.forward
        (model.py:802-809).  The output must be [b, s, d] — one copy, ready
        for the LM head.
        """
        torch.manual_seed(7)
        layer = DeepseekV4DecoderLayer(
            dim=D, hc_mult=HC, norm_eps=NEPS,
            sinkhorn_iters=ITERS, hc_eps=EPS,
        )
        with torch.no_grad():
            layer.hc_attn_fn.normal_()
            layer.hc_ffn_fn.normal_()
            layer.hc_attn_base.normal_()
            layer.hc_ffn_base.normal_()
            layer.hc_attn_scale.normal_()
            layer.hc_ffn_scale.normal_()
        layer.attn = _FixedStub(0.2)
        layer.mlp = _FixedStub(0.2)

        h = torch.randn(B, S, D)                     # [b, s, d] — post-embed
        stream = hc_expand(h, HC)                     # [b, s, hc, d]
        self.assertEqual(tuple(stream.shape), (B, S, HC, D))

        input_ids = torch.zeros(B, S, dtype=torch.long)
        out = layer(stream, 0, input_ids)             # [b, s, hc, d]
        self.assertEqual(tuple(out.shape), (B, S, HC, D))

        # hc_reduce_head needs [hc, hc*d] fn, [1] scale, [hc] base.
        head_fn = torch.randn(HC, HC * D)
        head_scale = torch.randn(1)
        head_base = torch.randn(HC)
        reduced = hc_reduce_head(out, head_fn, head_scale, head_base, NEPS, EPS)
        self.assertEqual(tuple(reduced.shape), (B, S, D))

    def test_two_layers_then_reduce(self):
        """Two stacked layers still preserve [b, s, hc, d] before the head."""
        torch.manual_seed(11)
        layers = []
        for _ in range(2):
            lyr = DeepseekV4DecoderLayer(
                dim=D, hc_mult=HC, norm_eps=NEPS,
                sinkhorn_iters=ITERS, hc_eps=EPS,
            )
            with torch.no_grad():
                lyr.hc_attn_fn.normal_()
                lyr.hc_ffn_fn.normal_()
                lyr.hc_attn_base.normal_()
                lyr.hc_ffn_base.normal_()
                lyr.hc_attn_scale.normal_()
                lyr.hc_ffn_scale.normal_()
            lyr.attn = _FixedStub(0.0)
            lyr.mlp = _FixedStub(0.0)
            layers.append(lyr)

        h = torch.randn(B, S, D)
        stream = hc_expand(h, HC)
        input_ids = torch.zeros(B, S, dtype=torch.long)
        for lyr in layers:
            stream = lyr(stream, 0, input_ids)
        self.assertEqual(tuple(stream.shape), (B, S, HC, D))

        head_fn = torch.randn(HC, HC * D)
        head_scale = torch.randn(1)
        head_base = torch.randn(HC)
        reduced = hc_reduce_head(stream, head_fn, head_scale, head_base, NEPS, EPS)
        self.assertEqual(tuple(reduced.shape), (B, S, D))

    def test_expand_is_real_copies(self):
        """hc_expand must produce independent copies, not an aliased view."""
        h = torch.randn(B, S, D)
        stream = hc_expand(h, HC)
        # Mutating one copy must not affect the others.
        stream[..., 0, :] = 0.0
        self.assertFalse(torch.allclose(stream[..., 0, :], stream[..., 1, :]))


if __name__ == "__main__":
    unittest.main()
