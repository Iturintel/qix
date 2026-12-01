"""Fused sparse attention — correct, and MEASURED SLOWER at batch-1 decode.

This kernel is kept but gated OFF. Recording the negative result matters more
than the code: it marks a boundary for where fusion helps in this model.

MEASURED on a B300 at the decode shape (m=1, h=64, d=512, k=136):

    fused   1.433 ms/call
    torch   0.456 ms/call      -> a 3.1x REGRESSION

Correctness was never the problem: worst relative error 7.03e-03 across four
shapes, and an all-`-1` query returns exactly 0.

WHY IT LOSES, and why this was foreseeable. At m=1 the grid is
(1, ceil(64/16)) = FOUR programs, on a 148-SM B300. That is 2.7% of the device
for a computation of 4.5M MACs. torch issues full-device cuBLAS kernels for the
two einsums; a hand-written tile schedule serialises the same work onto four
blocks.

THE FUSION ARGUMENT THAT WON FOR THE MoE DOES NOT TRANSFER. There, 774 launches
became 86 and the GPU was idle waiting on the CPU. Here the torch path is already
~8 launches -- there is no launch overhead to recover, only parallelism to lose.
"Fused is faster" is not a property of fusion; it is a property of what was
limiting.

The balance should invert with batch size and with a longer index list, where
there are enough programs to fill the device. TND_V4_FUSED_ATTN=1 enables it for
that measurement.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels.v4_sparse_attn import sparse_attn as torch_sa  # noqa: E402
from tnd.kernels.v4_sparse_attn_fused import sparse_attn_fused  # noqa: E402
from tnd.models import deepseek_v4_attention as AM  # noqa: E402


class CorrectnessTest(unittest.TestCase):
    """The CPU fallback delegates to torch; the GPU kernel is validated on
    hardware against the same oracle (worst 7.03e-03 over four shapes)."""

    def test_it_matches_the_torch_path(self):
        g = torch.Generator().manual_seed(0)
        q = torch.randn(1, 1, 8, 32, generator=g)
        kv = torch.randn(1, 20, 32, generator=g)
        s = torch.randn(8, generator=g)
        idx = torch.randint(-1, 20, (1, 1, 12), generator=g)
        self.assertTrue(torch.allclose(sparse_attn_fused(q, kv, s, idx),
                                       torch_sa(q, kv, s, idx)))

    def test_a_fully_masked_query_returns_zero(self):
        q = torch.randn(1, 1, 4, 16)
        kv = torch.randn(1, 8, 16)
        out = sparse_attn_fused(q, kv, torch.zeros(4), torch.full((1, 1, 5), -1))
        self.assertTrue(torch.all(out == 0))


class GatedOffTest(unittest.TestCase):
    """It must stay off unless explicitly asked for."""

    def test_the_default_path_is_torch(self):
        old = os.environ.pop("TND_V4_FUSED_ATTN", None)
        try:
            q = torch.randn(1, 1, 4, 16)
            kv = torch.randn(1, 8, 16)
            s = torch.zeros(4)
            idx = torch.randint(0, 8, (1, 1, 4))
            self.assertTrue(torch.equal(AM.sparse_attn(q, kv, s, idx),
                                        torch_sa(q, kv, s, idx)))
        finally:
            if old is not None:
                os.environ["TND_V4_FUSED_ATTN"] = old

    def test_the_reason_is_recorded_in_the_source(self):
        """A future reader must find the measurement, not just the flag."""
        import inspect
        src = inspect.getsource(AM.sparse_attn)
        self.assertIn("1.433", src)
        self.assertIn("0.456", src)
        self.assertIn("occupancy", src)

    def test_batch_gt_one_falls_back(self):
        """Folding batch into M assumes a shared KV; with per-sequence caches
        that would attend the wrong one."""
        q = torch.randn(2, 1, 4, 16)
        kv = torch.randn(2, 8, 16)
        s = torch.zeros(4)
        idx = torch.randint(0, 8, (2, 1, 4))
        self.assertTrue(torch.allclose(sparse_attn_fused(q, kv, s, idx),
                                       torch_sa(q, kv, s, idx)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
