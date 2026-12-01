"""2f core: gathered sparse attention with an attention sink.

Four properties decide whether this is right, and none of them is checkable by
eyeballing a shape:

  1. **The sink enters the denominator only.** `sum_exp += exp(sink - max)`, with
     nothing added to the numerator. The consequence is testable exactly: as the
     sink goes to -inf it must recover plain softmax attention, and as it goes to
     +inf the output must go to zero. Adding the sink to the numerator as well --
     the obvious misreading -- passes both shape checks and fails both limits,
     because it injects a phantom value vector.

  2. **`-1` attends nothing.** It must not read slot 0. Slot 0 holds a real
     token, usually belonging to another sequence, so this is a
     cross-contamination bug that produces fluent wrong output rather than an
     error. Tested by making slot 0 distinctive and checking it never appears.

  3. **MQA: one latent, many heads.** `kv` has no head dimension. Every head
     reads the same vector and only the queries differ.

  4. **Online softmax equals direct softmax.** The real kernel accumulates in
     64-wide blocks with a running max. A blocked oracle is implemented here and
     compared against the direct computation, because that equivalence is exactly
     what the TileLang port has to preserve and it is the easiest thing to break
     when tiling.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels.v4_sparse_attn import gather_kv, sparse_attn  # noqa: E402


def _inputs(b=2, m=3, h=4, d=64, n=16, k=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(b, m, h, d, generator=g),
            torch.randn(b, n, d, generator=g),
            torch.randn(h, generator=g),
            torch.randint(0, n, (b, m, k), generator=g))


def plain_softmax_attn(q, kv, idxs, scale=None):
    """No sink: the limit the implementation must approach as sink -> -inf."""
    b, m, h, d = q.shape
    k = idxs.shape[-1]
    scale = d ** -0.5 if scale is None else scale
    gath = kv.gather(1, idxs.clamp(min=0).reshape(b, -1, 1).expand(b, m * k, d))
    gath = gath.reshape(b, m, k, d)
    lg = torch.einsum("bmhd,bmkd->bmhk", q, gath) * scale
    lg = lg.masked_fill(~(idxs >= 0).unsqueeze(2), float("-inf"))
    return torch.einsum("bmhk,bmkd->bmhd", lg.softmax(-1), gath)


def blocked_online_attn(q, kv, sink, idxs, block=64, scale=None):
    """The kernel's algorithm: blocked accumulation with a running max.

    Transcribed from sparse_attn_kernel's loop structure so that "tiling did not
    change the answer" is an assertion rather than a hope.
    """
    b, m, h, d = q.shape
    k = idxs.shape[-1]
    scale = d ** -0.5 if scale is None else scale
    out = torch.zeros(b, m, h, d)
    for bi in range(b):
        for mi in range(m):
            acc_o = torch.zeros(h, d)
            sum_exp = torch.zeros(h)
            smax = torch.full((h,), float("-inf"))
            for t0 in range(0, k, block):
                ids = idxs[bi, mi, t0:t0 + block]
                valid = ids >= 0
                kvb = torch.where(valid.unsqueeze(-1),
                                  kv[bi, ids.clamp(min=0)], torch.zeros(d))
                s = (q[bi, mi] @ kvb.T) * scale
                s = s.masked_fill(~valid.unsqueeze(0), float("-inf"))
                prev = smax.clone()
                smax = torch.maximum(smax, s.amax(dim=-1))
                finite = torch.isfinite(smax)
                scl = torch.where(finite, (prev - smax).exp(), torch.zeros(h))
                scl = torch.nan_to_num(scl, nan=0.0)
                p = torch.where(finite.unsqueeze(-1),
                                (s - smax.unsqueeze(-1)).exp(), torch.zeros_like(s))
                p = torch.nan_to_num(p, nan=0.0)
                sum_exp = sum_exp * scl + p.sum(-1)
                acc_o = acc_o * scl.unsqueeze(-1) + p @ kvb
            smax = torch.where(torch.isfinite(smax), smax, torch.zeros_like(smax))
            sum_exp = sum_exp + (sink - smax).exp()
            out[bi, mi] = acc_o / sum_exp.unsqueeze(-1)
    return out


class SinkSemanticsTest(unittest.TestCase):

    def test_sink_to_minus_infinity_recovers_plain_softmax(self):
        """If the sink also fed the numerator, this limit would not hold."""
        q, kv, _, idx = _inputs(seed=1)
        got = sparse_attn(q, kv, torch.full((q.shape[2],), -1e4), idx)
        self.assertTrue(torch.allclose(got, plain_softmax_attn(q, kv, idx), atol=1e-5))

    def test_sink_to_plus_infinity_drives_the_output_to_zero(self):
        """The head declines to attend; its output shrinks rather than being
        forced to average whatever happens to be in range."""
        q, kv, _, idx = _inputs(seed=2)
        got = sparse_attn(q, kv, torch.full((q.shape[2],), 60.0), idx)
        self.assertLess(got.abs().max().item(), 1e-3)

    def test_the_sink_is_per_head(self):
        q, kv, _, idx = _inputs(h=3, seed=3)
        sink = torch.tensor([-1e4, 60.0, 0.0])
        got = sparse_attn(q, kv, sink, idx)
        self.assertGreater(got[..., 0, :].abs().max().item(), 1e-3, "head 0 attends")
        self.assertLess(got[..., 1, :].abs().max().item(), 1e-3, "head 1 declines")

    def test_a_bigger_sink_never_increases_the_output_magnitude(self):
        q, kv, _, idx = _inputs(seed=4)
        h = q.shape[2]
        prev = None
        for s in (-20.0, -5.0, 0.0, 5.0, 20.0):
            mag = sparse_attn(q, kv, torch.full((h,), s), idx).abs().sum().item()
            if prev is not None:
                self.assertLessEqual(mag, prev + 1e-4, f"sink={s} increased output")
            prev = mag


class SentinelTest(unittest.TestCase):

    def test_minus_one_never_reads_slot_zero(self):
        """Slot 0 holds a real token. Reading it for a -1 is cross-sequence
        contamination that raises nothing."""
        b, m, h, d, n = 1, 1, 2, 8, 4
        kv = torch.zeros(b, n, d)
        kv[0, 0] = 1000.0                    # slot 0 is unmistakable
        q = torch.ones(b, m, h, d)
        idx = torch.full((b, m, 3), -1)
        out = sparse_attn(q, kv, torch.zeros(h), idx)
        self.assertTrue(torch.all(out == 0),
                        f"a fully -1 query produced {out.abs().max().item()}")

    def test_minus_one_entries_contribute_nothing(self):
        """Padding an index list with -1 must not change the result."""
        q, kv, sink, idx = _inputs(k=4, seed=5)
        pad = torch.cat([idx, torch.full_like(idx[..., :3], -1)], dim=-1)
        self.assertTrue(torch.allclose(sparse_attn(q, kv, sink, idx),
                                       sparse_attn(q, kv, sink, pad), atol=1e-6))

    def test_gather_zeroes_and_flags_invalid_slots(self):
        kv = torch.arange(12, dtype=torch.float32).reshape(1, 4, 3)
        idx = torch.tensor([[[0, -1, 2]]])
        g, valid = gather_kv(kv, idx)
        self.assertTrue(torch.equal(valid, torch.tensor([[[True, False, True]]])))
        self.assertTrue(torch.all(g[0, 0, 1] == 0))
        self.assertTrue(torch.equal(g[0, 0, 0], kv[0, 0]))
        self.assertTrue(torch.equal(g[0, 0, 2], kv[0, 2]))


class MqaTest(unittest.TestCase):

    def test_kv_has_no_head_dimension(self):
        q, kv, sink, idx = _inputs(seed=6)
        with self.assertRaises(ValueError) as cm:
            sparse_attn(q, kv.unsqueeze(2), sink, idx)
        self.assertIn("MQA", str(cm.exception))

    def test_every_head_reads_the_same_latent(self):
        """Identical queries across heads (with identical sinks) must give
        identical outputs -- proof the KV is shared, not per-head."""
        b, m, h, d, n, k = 1, 2, 3, 16, 8, 4
        g = torch.Generator().manual_seed(7)
        q1 = torch.randn(b, m, 1, d, generator=g)
        q = q1.expand(b, m, h, d).contiguous()
        kv = torch.randn(b, n, d, generator=g)
        idx = torch.randint(0, n, (b, m, k), generator=g)
        out = sparse_attn(q, kv, torch.zeros(h), idx)
        for i in range(1, h):
            self.assertTrue(torch.allclose(out[:, :, 0], out[:, :, i], atol=1e-6))

    def test_shape_and_sink_validation(self):
        q, kv, sink, idx = _inputs(seed=8)
        with self.assertRaises(ValueError):
            sparse_attn(q[:, :, 0], kv, sink, idx)               # q not 4-D
        with self.assertRaises(ValueError):
            sparse_attn(q, kv[..., :8], sink, idx)               # head_dim
        with self.assertRaises(ValueError) as cm:
            sparse_attn(q, kv, sink[:2], idx)                    # sink width
        self.assertIn("one logit per head", str(cm.exception))
        with self.assertRaises(ValueError):
            gather_kv(kv, idx[:1])                               # batch mismatch


class OnlineSoftmaxTest(unittest.TestCase):
    """Tiling must not change the answer -- what the TileLang port must keep."""

    def test_blocked_accumulation_matches_the_direct_computation(self):
        for seed, k, block in ((10, 6, 64), (11, 130, 64), (12, 64, 64), (13, 65, 32)):
            q, kv, sink, idx = _inputs(b=1, m=2, h=3, d=32, n=40, k=k, seed=seed)
            got = sparse_attn(q, kv, sink, idx)
            want = blocked_online_attn(q, kv, sink, idx, block=block)
            self.assertTrue(torch.allclose(got, want, atol=1e-5),
                            f"seed={seed} k={k} block={block}: max diff "
                            f"{(got-want).abs().max().item():.3e}")

    def test_it_survives_index_lists_with_many_sentinels(self):
        q, kv, sink, idx = _inputs(b=1, m=2, h=2, d=32, n=20, k=100, seed=14)
        idx[..., 30:] = -1
        got = sparse_attn(q, kv, sink, idx)
        want = blocked_online_attn(q, kv, sink, idx)
        self.assertTrue(torch.isfinite(got).all())
        self.assertTrue(torch.allclose(got, want, atol=1e-5))


class MiscTest(unittest.TestCase):

    def test_dtype_is_preserved(self):
        for dt in (torch.float32, torch.bfloat16):
            q, kv, sink, idx = _inputs(seed=15)
            self.assertEqual(dt, sparse_attn(q.to(dt), kv.to(dt), sink, idx).dtype)

    def test_default_scale_is_inverse_sqrt_head_dim(self):
        q, kv, sink, idx = _inputs(d=64, seed=16)
        self.assertTrue(torch.allclose(sparse_attn(q, kv, sink, idx),
                                       sparse_attn(q, kv, sink, idx, 64 ** -0.5),
                                       atol=1e-7))

    def test_duplicate_indices_are_permitted_and_counted_twice(self):
        """The index list is not required to be unique; the aligner may repeat a
        block. Two copies must weigh twice, matching gather semantics."""
        b, m, h, d, n = 1, 1, 1, 4, 3
        kv = torch.zeros(b, n, d); kv[0, 1] = 1.0
        q = torch.zeros(b, m, h, d)
        sink = torch.full((h,), -1e4)
        one = sparse_attn(q, kv, sink, torch.tensor([[[1, 2]]]))
        two = sparse_attn(q, kv, sink, torch.tensor([[[1, 1]]]))
        self.assertAlmostEqual(0.5, one[0, 0, 0, 0].item(), places=5)
        self.assertAlmostEqual(1.0, two[0, 0, 0, 0].item(), places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
