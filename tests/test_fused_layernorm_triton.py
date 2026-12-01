"""Bit-exact correctness test for the Frame B Phase 2 fused add+LayerNorm.

Verifies the Triton kernel matches:
    out = nn.LayerNorm(weight, bias, eps)(x + residual)
within fp16/fp32 tolerance.

Gated on CUDA + Triton — skipped on CPU runs.

Runs under both stdlib ``unittest`` and ``pytest``:

    python -m unittest tests.test_fused_layernorm_triton -v
    pytest tests/test_fused_layernorm_triton.py -v
"""
from __future__ import annotations

import unittest

import torch


def _torch_ref(x, residual, weight, bias, eps):
    """Eager reference: torch.nn.LayerNorm of (x + residual)."""
    s = (x + residual).to(torch.float32)
    mean = s.mean(dim=-1, keepdim=True)
    var = ((s - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (s - mean) / torch.sqrt(var + eps)
    return (y * weight.to(torch.float32) + bias.to(torch.float32)).to(weight.dtype)


@unittest.skipUnless(torch.cuda.is_available(),
                     "CUDA required for Triton kernel")
class TestFusedLayerNormTriton(unittest.TestCase):

    def test_fused_add_layernorm_matches_torch(self):
        """Parametric: 4 n_rows × 3 n_cols × 2 dtypes = 24 cases via subTest.

        Original pytest layout used @parametrize over n_rows ∈ [1, 8, 128,
        1024], n_cols ∈ [384, 768, 1024], dtype ∈ [fp16, fp32]. Subtests
        keep each case independently reported on failure.
        """
        from tnd.kernels.triton_kernels import fused_add_layernorm

        n_rows_set = [1, 8, 128, 1024]
        n_cols_set = [384, 768, 1024]  # MiniLM, BGE-base, BGE-large
        dtype_set = [torch.float16, torch.float32]

        for n_rows in n_rows_set:
            for n_cols in n_cols_set:
                for dtype in dtype_set:
                    with self.subTest(n_rows=n_rows, n_cols=n_cols, dtype=dtype):
                        torch.manual_seed(0)
                        x = torch.randn(n_rows, n_cols, dtype=dtype,
                                        device="cuda") * 0.1
                        residual = torch.randn(n_rows, n_cols, dtype=dtype,
                                               device="cuda") * 0.1
                        weight = torch.randn(n_cols, dtype=dtype, device="cuda")
                        bias = torch.randn(n_cols, dtype=dtype,
                                           device="cuda") * 0.01
                        eps = 1e-12

                        ref = _torch_ref(x, residual, weight, bias, eps)
                        out = fused_add_layernorm(x, residual, weight, bias, eps)

                        self.assertEqual(out.shape, ref.shape)
                        atol = 5e-3 if dtype == torch.float16 else 1e-5
                        rtol = 5e-3 if dtype == torch.float16 else 1e-5
                        max_diff = (out - ref).abs().max().item()
                        torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)
                        self.assertLess(
                            max_diff,
                            5e-2 if dtype == torch.float16 else 1e-3,
                            f"max_diff={max_diff} (dtype={dtype}, "
                            f"shape=[{n_rows}, {n_cols}])",
                        )

    def test_fused_add_layernorm_3d_input(self):
        """Common BERT shape: [batch, seq_len, hidden] also works (flattened)."""
        from tnd.kernels.triton_kernels import fused_add_layernorm

        torch.manual_seed(1)
        bs, sl, hidden = 4, 64, 768
        x = torch.randn(bs, sl, hidden, dtype=torch.float16,
                        device="cuda") * 0.1
        residual = torch.randn(bs, sl, hidden, dtype=torch.float16,
                               device="cuda") * 0.1
        weight = torch.randn(hidden, dtype=torch.float16, device="cuda")
        bias = torch.randn(hidden, dtype=torch.float16, device="cuda") * 0.01

        ref = _torch_ref(x, residual, weight, bias, 1e-12)
        out = fused_add_layernorm(x, residual, weight, bias, 1e-12)

        self.assertEqual(out.shape, (bs, sl, hidden))
        torch.testing.assert_close(out, ref, atol=5e-3, rtol=5e-3)


if __name__ == "__main__":
    unittest.main()
