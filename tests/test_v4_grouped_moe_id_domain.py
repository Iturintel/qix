"""What the grouped MoE kernel does with an expert id it cannot use, and how
wide its addresses have to be.

TWO INDEPENDENT DEFECTS, both invisible to a kernel-vs-oracle test.

1. THE ID DOMAIN. The per-expert reference selects experts by comparison:

       for i in range(n_routed_experts):
           idx, top = torch.where(indices == i)

   An id of 300, or -1, matches no iteration and is DROPPED -- the token gets
   fewer experts and the output stays well-formed. The grouped kernel selects
   by address, so the same id reads `w_ptr + 300 * stride_we`, past the end of
   a 2 GiB buffer, and returns those bytes as weights. Same routing, same
   checkpoint: one path silently lenient, the other silently corrupt. Hash
   routing (layers 0-2 of V4-Flash) takes its ids from a checkpoint LOOKUP
   TABLE rather than a topk, so a mis-loaded `tid2eid` is exactly how ids go
   out of range.

   Note `packed[-1]` is the LAST expert in Python, not an error, so an oracle
   without this rule disagrees with the kernel AND the reference.

2. THE ADDRESS WIDTH. The offsets are int32 unless promoted:

       model    w13_packed             last byte offset    int32 max
       Flash    [256, 4096, 2048]      2,147,483,647       2,147,483,647
       Pro      [384, 6144, 3584]      8,455,716,863       2,147,483,647

   Flash fits with ZERO bytes to spare. Pro overflows by 6.3 billion, which
   wraps to some other expert's weights with no error anywhere. Correctness
   tests ran at E=4 and E=8 -- 1.6% and 3.1% of the range -- so no oracle
   comparison could reach either edge.

The kernel needs a GPU, so the id-domain rule is checked here against the
oracle both paths are held to, plus the source of the kernel itself.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_REPO, "python"))

import torch                                                          # noqa: E402

from tnd.kernels.v4_grouped_moe import (grouped_mxfp4_gemm,           # noqa: E402
                                        grouped_mxfp4_gemm_torch)
from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts   # noqa: E402

E, N, K, BLOCK = 4, 32, 64, 32
_KERNEL_SRC = os.path.join(_REPO, "python", "tnd", "kernels", "v4_grouped_moe.py")


def _weights():
    torch.manual_seed(0)
    packed = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8)
    scale = torch.randint(120, 134, (E, N, K // BLOCK), dtype=torch.uint8)
    return packed, scale


class OutOfRangeIdContributesZeroTest(unittest.TestCase):

    def setUp(self):
        self.packed, self.scale = _weights()
        self.x = torch.randn(2, K)

    def _run(self, ids):
        return grouped_mxfp4_gemm_torch(self.x, self.packed, self.scale,
                                        torch.tensor(ids), BLOCK)

    def test_an_id_at_or_past_the_expert_count_is_zero(self):
        out = self._run([[0, E], [0, E + 100]])
        self.assertTrue(bool((out[0, 1] == 0).all()), "id == E must be zero")
        self.assertTrue(bool((out[1, 1] == 0).all()), "id > E must be zero")

    def test_a_negative_id_is_zero_and_not_the_last_expert(self):
        """`packed[-1]` is expert E-1 in Python. Reading it would be a plausible
        result computed from the wrong weights -- the worst kind."""
        out = self._run([[0, -1], [0, E - 1]])
        self.assertTrue(bool((out[0, 1] == 0).all()), "id -1 must be zero")
        self.assertFalse(bool((out[1, 1] == 0).all()),
                         "id E-1 is a REAL expert and must not be zeroed")
        self.assertFalse(torch.allclose(out[0, 1], out[1, 1]),
                         "-1 must not alias the last expert")

    def test_valid_ids_are_untouched_by_the_new_rule(self):
        """The control: zeroing must not leak into the ids that are fine."""
        ids = torch.tensor([[0, 1], [2, 3]])
        before = grouped_mxfp4_gemm_torch(self.x, self.packed, self.scale, ids, BLOCK)
        for t in range(2):
            for s in range(2):
                w_e = int(ids[t, s])
                from tnd.models.deepseek_v4_quant import dequant_mxfp4
                w = dequant_mxfp4(self.packed[w_e], self.scale[w_e], BLOCK,
                                  self.x.dtype)
                torch.testing.assert_close(before[t, s], self.x[t] @ w.T)

    def test_the_public_entry_point_agrees_on_cpu(self):
        """`grouped_mxfp4_gemm` routes to the oracle without CUDA; the rule must
        hold at the boundary callers actually use."""
        ids = torch.tensor([[0, E + 7]])
        out = grouped_mxfp4_gemm(self.x[:1], self.packed, self.scale, ids, BLOCK)
        self.assertTrue(bool((out[0, 1] == 0).all()))


class KernelSourceTest(unittest.TestCase):
    """The kernel cannot run here, so pin the two properties in its source."""

    def setUp(self):
        with open(_KERNEL_SRC) as f:
            self.src = f.read()
        self.body = "\n".join(l for l in self.src.splitlines()
                              if not l.lstrip().startswith("#"))

    def test_the_expert_index_is_promoted_to_int64(self):
        self.assertIn("tl.int64", self.body,
                      "expert offsets must be 64-bit; V4-Pro overflows int32")

    def test_the_kernel_masks_the_id_instead_of_dereferencing_it(self):
        self.assertIn("valid", self.body)
        self.assertIn("(e >= 0) & (e < E)", self.body)

    def test_E_is_passed_to_the_kernel(self):
        """Without the expert count the kernel cannot know what is in range."""
        self.assertIn("T, S, N, K, E,", self.body)

    def test_an_invalid_slot_stores_zero_rather_than_leaving_the_accumulator(self):
        self.assertIn("tl.where(valid, acc, 0.0)", self.body)


class AddressWidthArithmeticTest(unittest.TestCase):
    """The numbers, so a future width change is a failing test not a surprise."""

    @staticmethod
    def _last_offset(experts, n, k):
        n_bytes = k // 2
        return (experts - 1) * n * n_bytes + (n - 1) * n_bytes + (n_bytes - 1)

    def test_flash_sits_exactly_on_the_int32_boundary(self):
        off = self._last_offset(256, 2 * 2048, 4096)
        self.assertEqual(2 ** 31 - 1, off,
                         "V4-Flash's w13 is 2.000 GiB exactly -- zero headroom")

    def test_pro_overflows_int32(self):
        off = self._last_offset(384, 2 * 3072, 7168)
        self.assertGreater(off, 2 ** 31 - 1,
                           "V4-Pro needs 64-bit offsets; int32 wraps to another "
                           "expert's weights with no error raised")
        self.assertEqual(8_455_716_863, off)


class OptInBoundsCheckTest(unittest.TestCase):

    @staticmethod
    def _layer():
        # dim and inter must each be a multiple of the MX block.
        return V4StackedExperts(E, K, K, dtype=torch.float32)

    def setUp(self):
        self._old = os.environ.get("TND_V4_CHECK_IDS")

    def tearDown(self):
        os.environ.pop("TND_V4_CHECK_IDS", None)
        if self._old is not None:
            os.environ["TND_V4_CHECK_IDS"] = self._old

    def test_the_check_is_off_by_default(self):
        """`.min()`/`.max()` are GPU->CPU syncs and there are 86 grouped calls
        per decode step, so this must not be on in the hot path."""
        os.environ.pop("TND_V4_CHECK_IDS", None)
        layer = self._layer()
        x = torch.randn(2, K)
        ids = torch.tensor([[0, E + 5], [1, 2]])
        w = torch.ones(2, 2)
        layer(x, ids, w)          # must not raise

    def test_the_check_names_the_span_and_the_expert_count(self):
        os.environ["TND_V4_CHECK_IDS"] = "1"
        layer = self._layer()
        with self.assertRaises(ValueError) as cm:
            layer(torch.randn(2, K), torch.tensor([[0, E + 5], [1, 2]]),
                  torch.ones(2, 2))
        msg = str(cm.exception)
        self.assertIn(str(E + 5), msg)
        self.assertIn(str(E), msg)

    def test_the_check_passes_valid_ids(self):
        os.environ["TND_V4_CHECK_IDS"] = "1"
        layer = self._layer()
        layer(torch.randn(2, K), torch.tensor([[0, E - 1], [1, 2]]),
              torch.ones(2, 2))   # must not raise


if __name__ == "__main__":
    unittest.main(verbosity=2)
