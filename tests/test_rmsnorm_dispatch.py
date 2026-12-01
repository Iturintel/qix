"""CPU tests for the RMSNorm dispatch in ``tnd/kernels/rmsnorm.py``.

The CUDA kernels need a GPU. These tests cover what does not: which path a call
takes, what each path returns, and what happens when the build has no op. A fake
tensor class reports ``is_cuda = True`` so the routing code runs on a CPU runner.
The kernel's numbers are checked against ``rmsnorm_torch`` on a GPU node by
``tests/test_rmsnorm_cuda_gpu.py``.
"""
from __future__ import annotations

import logging
import os
import sys
import unittest

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.kernels import rmsnorm as rn  # noqa: E402


class _FakeCuda(torch.Tensor):
    """A CPU tensor that says it lives on a CUDA device."""

    @property
    def is_cuda(self):
        return True


def _cuda(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCuda)


class _FakeOps:
    """Stands in for ``tnd._cuda_ops``. Computes with the torch oracle, records calls."""

    def __init__(self, present: bool = True):
        self.present = present
        self.calls: list[tuple] = []

    def available(self, op: str) -> bool:
        return self.present

    def rmsnorm(self, x, weight, eps):
        self.calls.append(("rmsnorm", x.is_contiguous(), weight.is_contiguous(), type(eps)))
        return rn.rmsnorm_torch(x.as_subclass(torch.Tensor), weight.as_subclass(torch.Tensor), eps)

    def fused_add_rmsnorm(self, x, residual, weight, eps):
        self.calls.append(("fused_add_rmsnorm", x.is_contiguous(), residual.is_contiguous(), type(eps)))
        s = x.as_subclass(torch.Tensor) + residual.as_subclass(torch.Tensor)
        return rn.rmsnorm_torch(s, weight.as_subclass(torch.Tensor), eps).to(x.dtype), s


class RmsnormDispatchTest(unittest.TestCase):
    def setUp(self):
        self._saved_ops = rn._cuda_ops
        self._saved_present = rn._OP_PRESENT
        rn._OP_PRESENT = None
        self.ops = _FakeOps()
        rn._cuda_ops = self.ops

    def tearDown(self):
        rn._cuda_ops = self._saved_ops
        rn._OP_PRESENT = self._saved_present

    def test_cpu_tensors_use_the_torch_path_and_keep_the_residual_contract(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(3, 8, generator=g)
        r = torch.randn(3, 8, generator=g)
        w = torch.rand(8, generator=g) + 0.5
        want = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w

        torch.testing.assert_close(rn.rmsnorm(x, w, 1e-6), want)
        out, new_r = rn.add_rmsnorm(x, r, w, 1e-6)
        torch.testing.assert_close(new_r, x + r)
        torch.testing.assert_close(out, rn.rmsnorm_torch(x + r, w, 1e-6))
        self.assertEqual(self.ops.calls, [], "a CPU tensor must never reach the CUDA op")

    def test_cuda_tensors_reach_the_op_with_contiguous_inputs(self):
        base = torch.randn(4, 16)
        x = _cuda(base.t().contiguous().t())  # shape [4, 16], not contiguous
        self.assertFalse(x.is_contiguous())
        r = _cuda(torch.randn(4, 16))
        w = _cuda(torch.ones(16))

        rn.rmsnorm(x, w, 1e-6)
        rn.add_rmsnorm(x, r, w, 1e-6)

        self.assertEqual(
            self.ops.calls,
            [("rmsnorm", True, True, float), ("fused_add_rmsnorm", True, True, float)],
        )

    def test_a_build_without_the_op_falls_back_and_warns_once(self):
        self.ops.present = False
        x = _cuda(torch.randn(2, 8))
        w = _cuda(torch.ones(8))
        with self.assertLogs(rn.logger, level=logging.WARNING) as logs:
            first = rn.rmsnorm(x, w, 1e-6)
            second = rn.rmsnorm(x, w, 1e-6)
        self.assertEqual(len(logs.records), 1, "the missing op must warn once, not per call")
        torch.testing.assert_close(first, second)
        self.assertEqual(self.ops.calls, [])

    def test_inputs_the_op_cannot_take_skip_it(self):
        w = _cuda(torch.ones(8))
        cases = {
            "empty batch": _cuda(torch.empty(0, 8)),
            "float64": _cuda(torch.randn(2, 8, dtype=torch.float64)),
        }
        for name, x in cases.items():
            with self.subTest(name):
                out = rn.rmsnorm(x, w, 1e-6)
                self.assertEqual(out.shape, x.shape)
        self.assertEqual(self.ops.calls, [])


if __name__ == "__main__":
    unittest.main()
