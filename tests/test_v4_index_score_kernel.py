"""`index_score_fused` equals the torch indexer score and picks the same top-k.

GPU only (Triton); skipped elsewhere. Shapes are the chunk path's: rows up to
2,048, 64 heads, d 128, entries up to 15,000 (a 60k-token prompt at ratio 4).
"""
from __future__ import annotations

import os
import sys
import time
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.dsa_index import select_blocks_decode, select_blocks_shared_keys  # noqa: E402

CUDA = torch.cuda.is_available()


def _ref_score(q, keys, hw):
    B, H = q.shape[0], q.shape[1]
    per_head = torch.matmul(q.float().reshape(B * H, -1), keys.float().t()).view(B, H, -1)
    return (per_head.relu() * hw.float().view(B, H, 1)).sum(dim=1)


@unittest.skipUnless(CUDA, "needs a GPU (Triton)")
class FusedIndexScore(unittest.TestCase):
    def _case(self, B, Kc, H=64, D=128, seed=0):
        from tnd.kernels.v4_index_score import index_score_fused
        torch.manual_seed(seed)
        dev = "cuda"
        q = (torch.randn(B, H, D, device=dev) * 0.5).to(torch.bfloat16)
        keys = (torch.randn(Kc, D, device=dev) * 0.5).to(torch.bfloat16)
        hw = torch.rand(B, H, device=dev) - 0.3                 # some negative weights
        ref = _ref_score(q, keys, hw)
        got = index_score_fused(q, keys, hw)
        torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-3 * ref.abs().max().item())
        # the selected sets: same arithmetic through the same top-k
        valid = torch.ones(B, Kc, device=dev, dtype=torch.bool)
        valid[:, Kc - 7:] = False
        a = select_blocks_decode(ref, valid, 512)
        b = select_blocks_decode(got, valid, 512)
        same = (a == b).float().mean().item()
        self.assertGreater(same, 0.995, f"top-k sets differ in {100 * (1 - same):.2f}% of slots")

    def test_small(self):
        self._case(8, 300)

    def test_ragged(self):
        self._case(37, 1001)

    def test_chunk_at_16k(self):
        self._case(2048, 4000)

    def test_chunk_at_60k(self):
        self._case(2048, 15000)

    def test_matches_select_blocks_shared_keys(self):
        from tnd.kernels.v4_index_score import index_score_fused
        torch.manual_seed(3)
        B, H, D, Kc = 256, 64, 128, 3000
        q = (torch.randn(B, 1, H, D, device="cuda") * 0.5).to(torch.bfloat16)
        keys = (torch.randn(Kc, D, device="cuda") * 0.5).to(torch.bfloat16)
        hw = torch.rand(B, 1, H, device="cuda")
        valid = torch.arange(Kc, device="cuda")[None, :] < torch.randint(100, Kc, (B, 1), device="cuda")
        ref = select_blocks_shared_keys(q, keys, hw, valid, 512)
        os.environ["TND_V4_INDEX_KERNEL"] = "1"
        try:
            got = select_blocks_shared_keys(q, keys, hw, valid, 512)
        finally:
            os.environ.pop("TND_V4_INDEX_KERNEL", None)
        same = (ref == got).float().mean().item()
        self.assertGreater(same, 0.995)

    def test_timing_for_the_record(self):
        from tnd.kernels.v4_index_score import index_score_fused
        B, H, D, Kc = 2048, 64, 128, 15000
        q = torch.randn(B, H, D, device="cuda").to(torch.bfloat16)
        keys = torch.randn(Kc, D, device="cuda").to(torch.bfloat16)
        hw = torch.rand(B, H, device="cuda")
        for fn, name in ((lambda: _ref_score(q, keys, hw), "torch fp32 chain"),
                         (lambda: index_score_fused(q, keys, hw), "fused kernel")):
            fn(); torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            print(f"[index_score] B={B} Kc={Kc}: {name} {(time.perf_counter() - t0) / 3 * 1e3:.1f} ms")


if __name__ == "__main__":
    unittest.main()
