"""Fused Qwen3 split + q/k RMSNorm + RoPE kernel against the eager path it replaces.

`fused_qkv_norm_rope_split` (`python/tnd/kernels/triton_kernels.py`) does in one launch what
`LlamaAttention._project_qkv` does eagerly for a q/k-norm model: split the fused QKV row,
RMS-normalise every q and k head over head_dim with its learned weight, apply NeoX RoPE to q
and k, and copy v contiguous.

Runs on CPU tensors under the Triton interpreter (``TRITON_INTERPRET=1``, the
`/kernel-preflight` container), or on a CUDA device when one is present.

Tolerance. fp32: 1e-5 (only the sum-of-squares order and the sqrt differ). bf16: 2e-2, the
same bound `tests/test_fused_rope.py` uses for bf16 RoPE; the eager torch norm rounds twice
(normalised value, then times weight) where the kernel and the CUDA norm op round once, so a
value can move by one bf16 step. v must be bit-equal: it is a copy.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

INTERP = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if torch.cuda.is_available() and not INTERP else "cpu"
pytestmark = pytest.mark.skipif(
    DEVICE == "cpu" and not INTERP,
    reason="needs a CUDA device, or TRITON_INTERPRET=1 to run the kernel on CPU tensors",
)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)])
def test_fused_qkv_norm_rope_matches_eager(dtype, tol):
    from tnd.kernels.rmsnorm import rmsnorm_torch
    from tnd.kernels.triton_kernels import fused_qkv_norm_rope_split
    from tnd.rotary_embedding import RotaryEmbedding

    # Qwen3-30B-A3B geometry per layer: 32 q heads, 4 kv heads, head_dim 128. Five tokens at
    # scattered positions; the qkv row is a slice of a wider buffer, so its token stride is not
    # its width (the kernel must read the stride, as it does for a GEMM output with padding).
    hq, hk, d, t, eps = 32, 4, 128, 5, 1e-6
    gen = torch.Generator().manual_seed(0)
    width = (hq + 2 * hk) * d
    qkv = (torch.randn(t, width + 64, generator=gen) * 3.0).to(dtype)[:, :width].to(DEVICE)
    qw = (torch.rand(d, generator=gen) + 0.5).to(dtype).to(DEVICE)
    kw = (torch.rand(d, generator=gen) + 0.5).to(dtype).to(DEVICE)
    positions = torch.tensor([0, 1, 37, 1000, 4095], dtype=torch.long, device=DEVICE)
    rope = RotaryEmbedding(d, max_position=4096, base=1_000_000.0).to(DEVICE)

    # The eager path of LlamaAttention._project_qkv for a q/k-norm model.
    q, k, v = qkv.split([hq * d, hk * d, hk * d], dim=-1)
    q = rmsnorm_torch(q.reshape(-1, d), qw, eps).view(t, hq, d)
    k = rmsnorm_torch(k.reshape(-1, d), kw, eps).view(t, hk, d)
    want_q, want_k = rope(q, k, positions)
    want_v = v.reshape(t, hk, d)

    got_q, got_k, got_v = fused_qkv_norm_rope_split(
        qkv, hq, hk, d, qw, kw, eps, rope.cos_cached, rope.sin_cached, positions)

    for got in (got_q, got_k, got_v):
        assert got.dtype == dtype and got.is_contiguous()
    torch.testing.assert_close(got_q, want_q, atol=tol, rtol=tol)
    torch.testing.assert_close(got_k, want_k, atol=tol, rtol=tol)
    assert torch.equal(got_v, want_v)
