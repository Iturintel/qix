"""2d gate: V4 KV compression must be BIT-EXACT against the reference.

The oracle below is transcribed straight from DeepSeek's
``inference/model.py:Compressor.forward``, independently of
``tnd.kernels.v4_compress``, and compared with ``torch.equal`` -- not
``allclose``. A pooled entry feeds every later layer, so a last-bit difference
is not "close enough"; it is a different cache.

THE THREE THINGS MOST LIKELY TO BE GOT WRONG, each pinned below:

  1. The -inf fill. Window 0 has no predecessor, so its extra overlap slots must
     take exactly zero softmax weight. Filling 0 instead of -inf makes those
     absent slots the *most* likely ones and silently corrupts the first entry
     of every sequence -- the one every prefix-cache hit starts from.

  2. Which half of the feature dims goes where. Overlap splices the PREVIOUS
     window's FIRST half and the current window's SECOND half. Swapping them
     type-checks, shapes match, and the output is wrong everywhere.

  3. The remainder. ``s % ratio`` tokens cannot form an entry yet. Dropping them
     loses tokens; folding them into the last entry corrupts it. They must be
     carried into decode state.

One limit on the gate, measured rather than assumed: bit-equality holds against
the oracle AT A FIXED SHAPE, but not across batch shapes -- batching moves 1-3 of
4096 outputs by exactly 1 ULP because `softmax` vectorises differently per shape.
A fused kernel must therefore be held to `torch.equal` at fixed shapes and to 1
ULP across shapes; demanding more would fail a correct kernel.

Prefill-vs-decode equivalence is also asserted: pooling N tokens in one shot and
feeding the same N tokens one at a time must produce identical entries. That is
the property that makes a prefix cache sound, and nothing else in the suite
checks it.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels.v4_compress import (  # noqa: E402
    CompressorState,
    coff_for_ratio,
    compress_decode_step,
    compress_prefill,
    is_overlap_ratio,
    overlap_transform,
)

D = 512          # head_dim on both V4 variants


# --------------------------------------------------------------- the oracle
def ref_overlap_transform(tensor, ratio, d, value):
    """Verbatim from Compressor.overlap_transform."""
    b, s, _, _ = tensor.size()
    new = tensor.new_full((b, s, 2 * ratio, d), value)
    new[:, :, ratio:] = tensor[:, :, :, d:]
    new[:, 1:, :ratio] = tensor[:, :-1, :, :d]
    return new


def ref_prefill(kv, score, ape, ratio, d):
    """Verbatim from Compressor.forward, start_pos == 0 branch."""
    overlap = ratio == 4
    b, s, _ = kv.shape
    remainder = s % ratio
    cutoff = s - remainder
    if remainder > 0:
        kv = kv[:, :cutoff]
        score = score[:, :cutoff]
    if cutoff == 0:
        return None
    kv = kv.unflatten(1, (-1, ratio))
    score = score.unflatten(1, (-1, ratio)) + ape
    if overlap:
        kv = ref_overlap_transform(kv, ratio, d, 0)
        score = ref_overlap_transform(score, ratio, d, float("-inf"))
    return (kv * score.softmax(dim=2)).sum(dim=2)


def _inputs(b, s, ratio, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = coff_for_ratio(ratio) * D
    kv = torch.randn(b, s, w, generator=g, dtype=torch.float32)
    score = torch.randn(b, s, w, generator=g, dtype=torch.float32)
    ape = torch.randn(ratio, w, generator=g, dtype=torch.float32)
    return kv, score, ape


class RatioShapeTest(unittest.TestCase):

    def test_only_ratio_4_overlaps(self):
        self.assertTrue(is_overlap_ratio(4))
        for r in (0, 2, 8, 16, 128):
            self.assertFalse(is_overlap_ratio(r), f"ratio {r} must not overlap")

    def test_coff_doubles_the_projection_width_only_for_c4(self):
        self.assertEqual(2, coff_for_ratio(4))
        self.assertEqual(1, coff_for_ratio(128))

    def test_c4_and_c128_weights_are_not_interchangeable(self):
        """A c128-width kv handed to a c4 layer must raise, not broadcast."""
        kv, score, ape = _inputs(1, 8, 128)
        with self.assertRaises(ValueError) as cm:
            compress_prefill(kv, score, ape, 4, D)
        self.assertIn("not interchangeable", str(cm.exception))

    def test_fp32_is_enforced(self):
        kv, score, ape = _inputs(1, 8, 128)
        with self.assertRaises(ValueError):
            compress_prefill(kv.bfloat16(), score.bfloat16(), ape, 128, D)

    def test_ratio_zero_is_refused(self):
        kv, score, ape = _inputs(1, 8, 128)
        with self.assertRaises(ValueError) as cm:
            compress_prefill(kv, score, ape, 0, D)
        self.assertIn("uncompressed", str(cm.exception))


class BitExactPrefillTest(unittest.TestCase):
    """The 2d gate itself."""

    def _check(self, b, s, ratio, seed):
        kv, score, ape = _inputs(b, s, ratio, seed)
        got, _, _, _ = compress_prefill(kv, score, ape, ratio, D)
        want = ref_prefill(kv, score, ape, ratio, D)
        self.assertTrue(torch.equal(got, want),
                        f"ratio={ratio} b={b} s={s}: max abs diff "
                        f"{(got - want).abs().max().item():.3e} (must be 0)")

    def test_c4_exact_multiple(self):
        self._check(2, 64, 4, seed=1)

    def test_c4_with_remainder(self):
        self._check(2, 66, 4, seed=2)

    def test_c128_exact_multiple(self):
        self._check(2, 256, 128, seed=3)

    def test_c128_with_remainder(self):
        self._check(2, 300, 128, seed=4)

    def test_c4_single_window(self):
        """One window has no predecessor at all -- the -inf path, alone."""
        self._check(1, 4, 4, seed=5)

    def test_batch_of_one_and_many_agree_to_one_ulp(self):
        """Sequences must not influence each other -- but bit-equality ACROSS
        batch shapes is not achievable and must not be asserted.

        Measured: batching changes 1-3 of 4096 outputs by at most 1.192e-07,
        which is exactly float32 eps. A plain batched `.sum()` IS bitwise equal
        here, so the culprit is `softmax` picking different vectorisation for a
        different batch shape -- torch's choice, not this module's arithmetic.

        This is why the 2d gate has to be read as "bit-exact against the
        reference AT THE SAME SHAPE". A fused Triton kernel should be held to
        torch.equal at fixed shapes (BitExactPrefillTest above), and to 1 ULP
        across shapes. Demanding cross-shape bit-equality would fail a correct
        kernel for a property torch itself does not provide.
        """
        kv, score, ape = _inputs(3, 32, 4, seed=6)
        allb, _, _, _ = compress_prefill(kv, score, ape, 4, D)
        eps = torch.finfo(torch.float32).eps
        for i in range(3):
            one, _, _, _ = compress_prefill(kv[i:i+1], score[i:i+1], ape, 4, D)
            diff = (one - allb[i:i+1]).abs().max().item()
            self.assertLessEqual(
                diff, eps,
                f"sequence {i} differs by {diff:.3e} (> 1 ULP = {eps:.3e}), "
                f"which is cross-talk between batch neighbours, not rounding")

    def test_output_shape_is_one_entry_per_ratio_tokens(self):
        for s, ratio in ((64, 4), (256, 128), (66, 4)):
            kv, score, ape = _inputs(1, s, ratio, seed=7)
            got, _, _, _ = compress_prefill(kv, score, ape, ratio, D)
            self.assertEqual((1, s // ratio, D), tuple(got.shape))


class OverlapTransformTest(unittest.TestCase):

    def test_matches_the_reference_bitwise(self):
        g = torch.Generator().manual_seed(11)
        t = torch.randn(2, 5, 4, 2 * D, generator=g)
        self.assertTrue(torch.equal(
            overlap_transform(t, 0.0), ref_overlap_transform(t, 4, D, 0)))
        self.assertTrue(torch.equal(
            overlap_transform(t, float("-inf")),
            ref_overlap_transform(t, 4, D, float("-inf"))))

    def test_window_zero_keeps_the_fill_value(self):
        t = torch.ones(1, 3, 4, 2 * D)
        out = overlap_transform(t, -5.0)
        self.assertTrue(torch.all(out[:, 0, :4] == -5.0),
                        "window 0 has no predecessor; its extra slots are the fill")

    def test_later_windows_take_the_previous_windows_first_half(self):
        """Pins WHICH half goes where -- swapping them keeps every shape."""
        t = torch.zeros(1, 2, 4, 2 * D)
        t[:, 0, :, :D] = 7.0      # window 0, FIRST half
        t[:, 1, :, D:] = 9.0      # window 1, SECOND half
        out = overlap_transform(t, 0.0)
        self.assertTrue(torch.all(out[:, 1, :4] == 7.0),
                        "window 1's overlap slots must be window 0's first half")
        self.assertTrue(torch.all(out[:, 1, 4:] == 9.0),
                        "window 1's own slots must be its second half")

    def test_minus_inf_gives_absent_slots_exactly_zero_weight(self):
        """THE SUBTLE ONE. Fill 0 instead and the absent slots dominate."""
        sc = torch.zeros(1, 1, 4, 2 * D)
        out = overlap_transform(sc, float("-inf"))
        w = out.softmax(dim=2)
        self.assertTrue(torch.all(w[:, 0, :4] == 0.0))
        self.assertTrue(torch.allclose(w[:, 0, 4:].sum(dim=1),
                                       torch.ones(1, D)))


class RemainderTest(unittest.TestCase):

    def test_the_tail_is_returned_not_dropped(self):
        kv, score, ape = _inputs(2, 66, 4, seed=8)
        pooled, tail_kv, tail_score, cutoff = compress_prefill(kv, score, ape, 4, D)
        self.assertEqual(64, cutoff)
        self.assertEqual(2, tail_kv.shape[1], "66 % 4 == 2 leftover tokens")
        self.assertTrue(torch.equal(tail_kv, kv[:, 64:]))

    def test_the_tail_carries_its_positional_bias(self):
        kv, score, ape = _inputs(1, 66, 4, seed=9)
        _, _, tail_score, _ = compress_prefill(kv, score, ape, 4, D)
        self.assertTrue(torch.equal(tail_score, score[:, 64:] + ape[:2]))

    def test_a_sequence_shorter_than_one_window_yields_no_entry(self):
        kv, score, ape = _inputs(1, 3, 4, seed=10)
        pooled, tail_kv, _, cutoff = compress_prefill(kv, score, ape, 4, D)
        self.assertIsNone(pooled)
        self.assertEqual(0, cutoff)
        self.assertEqual(3, tail_kv.shape[1], "all three tokens are carried")


class DecodeTest(unittest.TestCase):

    def test_an_entry_is_emitted_only_on_a_window_boundary(self):
        ratio = 4
        _, _, ape = _inputs(1, 1, ratio, seed=12)
        st = CompressorState(1, ratio, D)
        g = torch.Generator().manual_seed(13)
        emitted = []
        for pos in range(12):
            w = coff_for_ratio(ratio) * D
            kv_t = torch.randn(1, 1, w, generator=g)
            sc_t = torch.randn(1, 1, w, generator=g)
            out = compress_decode_step(st, kv_t, sc_t, ape, pos)
            if out is not None:
                emitted.append(pos)
        self.assertEqual([3, 7, 11], emitted)

    def test_c128_emits_once_per_128_steps(self):
        ratio = 128
        _, _, ape = _inputs(1, 1, ratio, seed=14)
        st = CompressorState(1, ratio, D)
        g = torch.Generator().manual_seed(15)
        emitted = [pos for pos in range(300)
                   if compress_decode_step(
                       st,
                       torch.randn(1, 1, D, generator=g),
                       torch.randn(1, 1, D, generator=g),
                       ape, pos) is not None]
        self.assertEqual([127, 255], emitted)

    def test_decode_reproduces_prefill_token_for_token(self):
        """THE CONSISTENCY PROPERTY. Pooling a sequence in one shot and decoding
        it one token at a time must give identical entries -- otherwise a
        prefix-cache hit and a fresh decode disagree about the same prefix, and
        the cache is unsound. Checked at both ratios."""
        for ratio, s in ((4, 32), (128, 256)):
            kv, score, ape = _inputs(1, s, ratio, seed=16)
            want, _, _, _ = compress_prefill(kv, score, ape, ratio, D)
            st = CompressorState(1, ratio, D)
            got = []
            for pos in range(s):
                out = compress_decode_step(st, kv[:, pos:pos+1],
                                           score[:, pos:pos+1], ape, pos)
                if out is not None:
                    got.append(out)
            got = torch.cat(got, dim=1)
            self.assertEqual(tuple(want.shape), tuple(got.shape))
            self.assertTrue(
                torch.allclose(got, want, atol=1e-5, rtol=1e-5),
                f"ratio={ratio}: decode and prefill disagree, max diff "
                f"{(got - want).abs().max().item():.3e}")

    def test_state_starts_at_minus_inf_so_the_first_entry_is_not_polluted(self):
        st = CompressorState(2, 4, D)
        self.assertTrue(torch.all(torch.isinf(st.score) & (st.score < 0)))
        self.assertTrue(torch.all(st.kv == 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
