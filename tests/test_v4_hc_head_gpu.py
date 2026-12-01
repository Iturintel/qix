"""`tnd.kernels.v4_mhc_fused.hc_head_norm` (the V4 head's hc reduction + final RMSNorm in
one launch) against the torch chain in `V4LayerStack._head`, on a GPU: the same values to
fp32 summation order before the final bf16 cast, at V4-Flash's shape (hc 4, d 4096) and a
small one, 1-128 rows."""
from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))


def _ok() -> bool:
    if not torch.cuda.is_available():
        return False
    from tnd.kernels.v4_mhc_fused import HAVE_TRITON
    return HAVE_TRITON


def _ref(stream, fn, scale, base, norm_eps, hc_eps, w):
    from tnd.kernels.mhc import hc_reduce_head
    h = hc_reduce_head(stream, fn, scale, base, norm_eps, hc_eps).float()
    h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + norm_eps)
    return h * w


@unittest.skipUnless(_ok(), "needs CUDA + Triton")
class HcHeadNormTest(unittest.TestCase):
    def test_matches_the_torch_chain(self):
        from tnd.kernels.v4_mhc_fused import hc_head_norm, hc_head_norm_ok
        g = torch.Generator(device="cuda").manual_seed(0)
        for hc, D in ((4, 4096), (4, 256)):
            fn = torch.randn(hc, hc * D, device="cuda", generator=g) * 0.01
            scale = torch.tensor([0.7], device="cuda")
            base = torch.randn(hc, device="cuda", generator=g)
            w = torch.rand(D, device="cuda", generator=g) + 0.5
            for rows in (1, 16, 128):
                with self.subTest(hc=hc, D=D, rows=rows):
                    st = (torch.randn(rows, 1, hc, D, device="cuda", generator=g) * 2).to(torch.bfloat16)
                    self.assertTrue(hc_head_norm_ok(st, fn))
                    out = hc_head_norm(st, fn, scale, base, 1e-6, 1e-6, w, torch.float32)
                    ref = _ref(st, fn, scale, base, 1e-6, 1e-6, w)
                    self.assertEqual(tuple(out.shape), (rows, 1, D))
                    # the bf16 round of the reduced stream sits between: one bf16 ulp of h
                    err = ((out - ref).abs() / ref.abs().amax(-1, keepdim=True)).max().item()
                    self.assertLess(err, 1e-2)
                    agree = (out.to(torch.bfloat16) == ref.to(torch.bfloat16)).float().mean().item()
                    self.assertGreater(agree, 0.99)


if __name__ == "__main__":
    unittest.main()
