"""The Qwen3.5/3.6 norms on their fused paths match the eager path (`tnd.models.qwen3_x_moe`).

* `ZeroCenteredRMSNorm` routed to the RMSNorm ops with the float32 weight ``1 + w``
  (`_norm_op_applies` forced on; on CPU the ops fall back to `rmsnorm_torch`, the oracle the CUDA
  kernel's own parity test pins).
* `GatedRMSNorm` with a ``kernel``: the vendored Triton `rmsnorm_gated` under
  ``TRITON_INTERPRET=1`` when Triton imports, else a float32 reference of that kernel's formula.

Tolerance: bf16, ``atol = rtol = 2e-2`` (the fused paths round once where the eager path rounds
twice). Runs on CPU.
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("TRITON_INTERPRET", "1")
torch = pytest.importorskip("torch")

from tnd.models import qwen3_x_moe as q  # noqa: E402  (TRITON_INTERPRET must be set first)

TOL = dict(atol=2e-2, rtol=2e-2)


def test_zero_centred_norm_on_the_op_path_matches_eager(monkeypatch):
    gen = torch.Generator().manual_seed(0)
    norm = q.ZeroCenteredRMSNorm(64, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(64, generator=gen) * 0.1)
    x = torch.randn(9, 64, generator=gen).to(torch.bfloat16)
    res = torch.randn(9, 64, generator=gen).to(torch.bfloat16)

    eager = norm(x)
    eager_out, eager_res = norm(x, res)
    monkeypatch.setattr(q, "_norm_op_applies", lambda x, residual: True)
    fused = norm(x)
    fused_out, fused_res = norm(x, res)

    assert fused.dtype == x.dtype and fused_out.dtype == x.dtype
    torch.testing.assert_close(fused, eager, **TOL)
    torch.testing.assert_close(fused_out, eager_out, **TOL)
    torch.testing.assert_close(fused_res, eager_res, atol=0, rtol=0)

    # An in-place weight change remakes the cached ``1 + w``.
    with torch.no_grad():
        norm.weight.add_(0.5)
    monkeypatch.setattr(q, "_norm_op_applies", lambda x, residual: False)
    eager2 = norm(x)
    monkeypatch.setattr(q, "_norm_op_applies", lambda x, residual: True)
    torch.testing.assert_close(norm(x), eager2, **TOL)


def _gated_kernel():
    try:
        import triton  # noqa: F401
        from tnd.kernels.gdn import rmsnorm_gated
        return rmsnorm_gated
    except ImportError:
        def ref(x, weight, z, eps=1e-6, norm_before_gate=True):
            assert norm_before_gate
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
            return (y * torch.nn.functional.silu(z.float())).to(x.dtype)
        return ref


def test_gated_norm_with_kernel_matches_eager():
    gen = torch.Generator().manual_seed(1)
    norm = q.GatedRMSNorm(32, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(32, generator=gen) * 0.1 + 1.0)
    x = torch.randn(12, 32, generator=gen).to(torch.bfloat16)
    z = torch.randn(12, 32, generator=gen).to(torch.bfloat16)

    eager = norm(x, z)
    fused = norm(x, z, kernel=_gated_kernel())
    assert fused.dtype == x.dtype and fused.shape == x.shape
    torch.testing.assert_close(fused, eager, **TOL)
