"""Hadamard rotation and sliding-window addressing for the V4 indexer path.

ROTATION. The indexer quantises q and its compressed cache to FP4 (~3 mantissa
bits). A vector with its energy in a few channels loses almost everything else,
so an orthonormal Hadamard rotation spreads the energy first. The reference is
exactly `hadamard_transform(x, scale=d**-0.5)`, which makes the matrix
orthonormal -- so "apply twice == identity" is a free and total correctness
check, and it is asserted here alongside equality with an explicitly built
Sylvester matrix.

The power-of-two requirement is not pedantry: the butterfly halves its stride
each pass, so a width of 96 would transform 64 lanes and leave 32 untouched, then
return normally.

WINDOW ADDRESSING. The 128-deep uncompressed pool is a ring, so which slot holds
which token depends on whether the ring has wrapped. Three regimes, and
collapsing them makes the recent-token branch attend its own future or a stale
slot -- silently, since every index is in range.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tnd.dsa_index import window_slot_idxs  # noqa: E402
from tnd.kernels.v4_rotate import (  # noqa: E402
    hadamard_transform,
    is_power_of_two,
    rotate_activation,
)


def sylvester(n: int) -> torch.Tensor:
    m = torch.ones(1, 1)
    while m.shape[0] < n:
        m = torch.cat([torch.cat([m, m], 1), torch.cat([m, -m], 1)], 0)
    return m


def ref_window(window_size, bsz, seqlen, start_pos):
    """Verbatim from the reference's get_window_topk_idxs."""
    if start_pos >= window_size - 1:
        start_pos %= window_size
        matrix = torch.cat([torch.arange(start_pos + 1, window_size),
                            torch.arange(0, start_pos + 1)], dim=0)
    elif start_pos > 0:
        matrix = F.pad(torch.arange(start_pos + 1),
                       (0, window_size - start_pos - 1), value=-1)
    else:
        base = torch.arange(seqlen).unsqueeze(1)
        matrix = ((base - window_size + 1).clamp(0)
                  + torch.arange(min(seqlen, window_size)))
        matrix = torch.where(matrix > base, -1, matrix)
    return matrix


class HadamardTest(unittest.TestCase):

    def test_matches_an_explicit_sylvester_matrix(self):
        for n in (2, 4, 8, 16, 128):
            x = torch.randn(3, n, generator=torch.Generator().manual_seed(n))
            got = hadamard_transform(x, scale=1.0)
            self.assertTrue(torch.allclose(got, x @ sylvester(n).T, atol=1e-4),
                            f"n={n}")

    def test_orthonormal_so_applying_twice_is_the_identity(self):
        """The total check: an orthonormal involution cannot be subtly wrong."""
        x = torch.randn(2, 5, 128, generator=torch.Generator().manual_seed(1))
        self.assertTrue(torch.allclose(rotate_activation(rotate_activation(x)),
                                       x, atol=1e-5))

    def test_norms_are_preserved(self):
        x = torch.randn(4, 128, generator=torch.Generator().manual_seed(2))
        self.assertTrue(torch.allclose(rotate_activation(x).norm(dim=-1),
                                       x.norm(dim=-1), atol=1e-4))

    def test_it_actually_spreads_energy(self):
        """The reason the rotation exists: a spiky vector must come out flat,
        or FP4 quantisation of it is pointless."""
        x = torch.zeros(1, 128)
        x[0, 0] = 1.0
        out = rotate_activation(x).abs()
        self.assertTrue(torch.allclose(out, out[0, 0].expand_as(out), atol=1e-6),
                        "a one-hot input must rotate to a uniform-magnitude vector")

    def test_non_power_of_two_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            hadamard_transform(torch.randn(2, 96))
        self.assertIn("power-of-two", str(cm.exception))
        self.assertIn("128", str(cm.exception))

    def test_power_of_two_predicate(self):
        for n in (1, 2, 4, 128, 1024):
            self.assertTrue(is_power_of_two(n))
        for n in (0, 3, 96, 100, -4):
            self.assertFalse(is_power_of_two(n))

    def test_dtype_is_preserved(self):
        for dt in (torch.float32, torch.bfloat16, torch.float16):
            self.assertEqual(dt, rotate_activation(torch.randn(2, 128).to(dt)).dtype)

    def test_shape_is_preserved(self):
        x = torch.randn(2, 3, 4, 128)
        self.assertEqual(tuple(x.shape), tuple(rotate_activation(x).shape))

    def test_bf16_input_is_not_accumulated_in_bf16(self):
        """7 butterfly passes in bf16 (8 mantissa bits) drift badly. Compare the
        bf16 path against the fp32 path on the same values."""
        x = torch.randn(4, 128, generator=torch.Generator().manual_seed(3))
        a = rotate_activation(x.bfloat16()).float()
        b = rotate_activation(x)
        self.assertLess((a - b).abs().max().item(), 0.05,
                        "bf16 result drifted from fp32 -- accumulation dtype wrong")


class WindowSlotTest(unittest.TestCase):

    W = 128

    def test_prefill_matches_the_reference(self):
        for seqlen in (1, 5, 64, 300):
            got = window_slot_idxs(self.W, seqlen, 0)
            self.assertTrue(torch.equal(got, ref_window(self.W, 1, seqlen, 0)),
                            f"seqlen={seqlen}")

    def test_decode_before_the_ring_fills_matches_the_reference(self):
        for sp in (1, 5, 100, 126):
            got = window_slot_idxs(self.W, 1, sp)
            self.assertTrue(torch.equal(got, ref_window(self.W, 1, 1, sp)),
                            f"start_pos={sp}")

    def test_decode_after_the_ring_wraps_matches_the_reference(self):
        for sp in (127, 128, 200, 1000):
            got = window_slot_idxs(self.W, 1, sp)
            self.assertTrue(torch.equal(got, ref_window(self.W, 1, 1, sp)),
                            f"start_pos={sp}")

    def test_prefill_never_points_at_the_future(self):
        """A query may not read a slot holding a later token."""
        seqlen = 40
        m = window_slot_idxs(self.W, seqlen, 0)
        for s in range(seqlen):
            live = m[s][m[s] >= 0]
            self.assertTrue(bool((live <= s).all()),
                            f"query {s} reads a future token: {live.max().item()}")

    def test_unfilled_slots_are_minus_one_not_zero(self):
        m = window_slot_idxs(8, 1, 3)
        self.assertEqual(4, int((m >= 0).sum()), "positions 0..3 are live")
        self.assertTrue(bool((m[4:] == -1).all()),
                        "unfilled ring slots must be -1, not slot 0")

    def test_a_wrapped_ring_has_every_slot_live(self):
        m = window_slot_idxs(8, 1, 100)
        self.assertEqual(8, int((m >= 0).sum()))
        self.assertEqual(sorted(m.tolist()), list(range(8)),
                         "a wrapped ring is a permutation of all slots")

    def test_the_wrapped_order_puts_the_oldest_first(self):
        m = window_slot_idxs(8, 1, 8)      # sp % 8 == 0 -> oldest is slot 1
        self.assertEqual(1, int(m[0]))
        self.assertEqual(0, int(m[-1]), "the newest slot comes last")

    def test_zero_window_is_refused(self):
        with self.assertRaises(ValueError):
            window_slot_idxs(0, 1, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
