"""GPU parity for the CUDA RMSNorm (csrc/norm/rmsnorm.cu), run on a node.

Compares ``tnd_paged::rmsnorm`` and ``fused_add_rmsnorm`` with an fp32 reference
that rounds once, on the store (the kernels' arithmetic). Skips when there is no
CUDA device or the loaded build has no norm op. It is NOT in tests/CORE_TESTS.txt
because a core test must not skip.

Run:  python -m pytest tests/test_rmsnorm_cuda_gpu.py
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.kernels import rmsnorm as rn  # noqa: E402

_TOL = {
    torch.float32: dict(rtol=1e-5, atol=1e-5),
    torch.float16: dict(rtol=2e-3, atol=2e-3),
    torch.bfloat16: dict(rtol=1.6e-2, atol=1.6e-2),
}
# [rows..., hidden]: a head row, a 7B hidden, a capped-block hidden, tokens x heads, 3-D.
_SHAPES = [(1, 128), (7, 4096), (33, 5120), (64 * 8, 128), (2, 5, 2048), (3, 1)]


def _reference(x, w, eps, out_dtype):
    xf = x.float()
    y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * w.float()
    return y.to(out_dtype)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class RmsnormCudaParityTest(unittest.TestCase):
    def setUp(self):
        if not rn.cuda_rmsnorm_present():
            self.skipTest("this build has no tnd_paged::rmsnorm")

    def test_rmsnorm_matches_the_fp32_reference(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        for dtype in _TOL:
            for shape in _SHAPES:
                with self.subTest(dtype=str(dtype), shape=shape):
                    x = torch.randn(*shape, device="cuda", generator=g).to(dtype)
                    w = (torch.rand(shape[-1], device="cuda", generator=g) + 0.5).to(dtype)
                    got = rn.rmsnorm(x, w, 1e-6)
                    self.assertEqual(got.dtype, dtype)
                    torch.testing.assert_close(got, _reference(x, w, 1e-6, dtype), **_TOL[dtype])

    def test_the_output_takes_the_weights_dtype(self):
        x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
        w = torch.rand(256, device="cuda", dtype=torch.float32) + 0.5
        got = rn.rmsnorm(x, w, 1e-6)
        self.assertEqual(got.dtype, torch.float32)
        torch.testing.assert_close(got, _reference(x, w, 1e-6, torch.float32), **_TOL[torch.bfloat16])

    def test_add_rmsnorm_returns_the_sum_and_the_norm_of_the_sum(self):
        g = torch.Generator(device="cuda").manual_seed(1)
        for dtype in _TOL:
            for shape in _SHAPES:
                with self.subTest(dtype=str(dtype), shape=shape):
                    x = torch.randn(*shape, device="cuda", generator=g).to(dtype)
                    r = torch.randn(*shape, device="cuda", generator=g).to(dtype)
                    w = (torch.rand(shape[-1], device="cuda", generator=g) + 0.5).to(dtype)
                    out, new_r = rn.add_rmsnorm(x, r, w, 1e-6)
                    s = x.float() + r.float()
                    torch.testing.assert_close(new_r, s.to(dtype), **_TOL[dtype])
                    torch.testing.assert_close(out, _reference(s, w, 1e-6, dtype), **_TOL[dtype])

    def test_a_non_contiguous_input_and_an_empty_batch(self):
        x = torch.randn(256, 8, device="cuda", dtype=torch.float16).t()[:, :]  # [8, 256], strided
        w = torch.ones(256, device="cuda", dtype=torch.float16)
        torch.testing.assert_close(rn.rmsnorm(x, w, 1e-6), _reference(x, w, 1e-6, torch.float16),
                                   **_TOL[torch.float16])
        empty = torch.empty(0, 256, device="cuda", dtype=torch.float16)
        self.assertEqual(rn.rmsnorm(empty, w, 1e-6).shape, empty.shape)


if __name__ == "__main__":
    unittest.main()
