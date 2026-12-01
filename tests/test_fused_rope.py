"""Parity + contract tests for the fused RoPE Triton kernel.

The fused kernel must be numerically indistinguishable from the eager
``_apply_rotary`` path it replaces, INCLUDING on the strided views produced by
the fused-QKV projection (that is the real calling convention in
``LlamaAttention.forward``), and across the RoPE scaling variants (the kernel
reads whatever cos/sin cache the variant built, so it must be cache-agnostic).

GPU + Triton required; skipped otherwise.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

if not torch.cuda.is_available():
    pytest.skip("fused RoPE requires CUDA", allow_module_level=True)

from tnd.kernels.triton_kernels import fused_rope  # noqa: E402
from tnd.rotary_embedding import RotaryEmbedding, get_rope  # noqa: E402


def _eager(rope, q, k, positions):
    """The exact pre-fusion path."""
    cos = rope.cos_cached[positions].unsqueeze(1)
    sin = rope.sin_cached[positions].unsqueeze(1)
    return (
        RotaryEmbedding._apply_rotary(q, cos, sin),
        RotaryEmbedding._apply_rotary(k, cos, sin),
    )


def _tol(dtype):
    # Same fp32 math, different accumulation order + one fewer HBM round trip.
    return 3e-3 if dtype is torch.float16 else 2e-2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("num_tokens", [1, 7, 128, 1024])
@pytest.mark.parametrize("head_dim,hq,hk", [(128, 28, 4), (64, 8, 8), (128, 32, 32)])
def test_fused_matches_eager_contiguous(dtype, num_tokens, head_dim, hq, hk):
    torch.manual_seed(0)
    dev = "cuda"
    rope = RotaryEmbedding(head_dim, max_position=4096, base=10000.0).to(dev)

    q = torch.randn(num_tokens, hq, head_dim, dtype=dtype, device=dev)
    k = torch.randn(num_tokens, hk, head_dim, dtype=dtype, device=dev)
    positions = torch.randint(0, 4096, (num_tokens,), device=dev)

    qe, ke = _eager(rope, q, k, positions)
    qf, kf = fused_rope(q, k, rope.cos_cached, rope.sin_cached, positions)

    tol = _tol(dtype)
    assert qf.shape == qe.shape and kf.shape == ke.shape
    assert qf.dtype == dtype and kf.dtype == dtype
    assert qf.is_contiguous() and kf.is_contiguous(), "contract: fresh contiguous"
    torch.testing.assert_close(qf, qe, atol=tol, rtol=tol)
    torch.testing.assert_close(kf, ke, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_matches_eager_on_fused_qkv_view(dtype):
    """The real path: q/k are strided slices of one fused QKV GEMM output."""
    torch.manual_seed(1)
    dev = "cuda"
    head_dim, hq, hk, T = 128, 28, 4, 96
    q_size, kv_size = hq * head_dim, hk * head_dim

    rope = RotaryEmbedding(head_dim, max_position=4096, base=10000.0).to(dev)
    qkv = torch.randn(T, q_size + 2 * kv_size, dtype=dtype, device=dev)
    q, k, _v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = q.view(T, hq, head_dim)
    k = k.view(T, hk, head_dim)
    assert q.stride(0) != hq * head_dim, "test must exercise a STRIDED view"

    positions = torch.randint(0, 4096, (T,), device=dev)
    qe, ke = _eager(rope, q, k, positions)
    qf, kf = fused_rope(q, k, rope.cos_cached, rope.sin_cached, positions)

    tol = _tol(dtype)
    torch.testing.assert_close(qf, qe, atol=tol, rtol=tol)
    torch.testing.assert_close(kf, ke, atol=tol, rtol=tol)


def test_fused_does_not_mutate_inputs():
    dev = "cuda"
    torch.manual_seed(2)
    rope = RotaryEmbedding(128, max_position=2048, base=10000.0).to(dev)
    q = torch.randn(16, 8, 128, dtype=torch.float16, device=dev)
    k = torch.randn(16, 2, 128, dtype=torch.float16, device=dev)
    positions = torch.arange(16, device=dev)
    q0, k0 = q.clone(), k.clone()
    fused_rope(q, k, rope.cos_cached, rope.sin_cached, positions)
    torch.testing.assert_close(q, q0, atol=0, rtol=0)
    torch.testing.assert_close(k, k0, atol=0, rtol=0)


@pytest.mark.parametrize("scaling", [
    None,
    {"rope_type": "linear", "factor": 4.0},
    {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
     "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
    {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 4096},
])
def test_scaling_variants_agree(scaling):
    """The kernel is cache-agnostic: every variant must match its own eager path."""
    dev = "cuda"
    torch.manual_seed(3)
    rope = get_rope(128, 8192, 10000.0, scaling).to(dev)
    T = 64
    max_pos = rope.cos_cached.shape[0]
    q = torch.randn(T, 8, 128, dtype=torch.float16, device=dev)
    k = torch.randn(T, 2, 128, dtype=torch.float16, device=dev)
    positions = torch.randint(0, max_pos, (T,), device=dev)

    qe, ke = _eager(rope, q, k, positions)
    qf, kf = fused_rope(q, k, rope.cos_cached, rope.sin_cached, positions)
    torch.testing.assert_close(qf, qe, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(kf, ke, atol=3e-3, rtol=3e-3)


def test_module_forward_uses_fused_and_matches():
    """End-to-end through RotaryEmbedding.forward (the wired path)."""
    dev = "cuda"
    torch.manual_seed(4)
    rope = RotaryEmbedding(128, max_position=4096, base=10000.0).to(dev)
    q = torch.randn(32, 28, 128, dtype=torch.float16, device=dev)
    k = torch.randn(32, 4, 128, dtype=torch.float16, device=dev)
    positions = torch.randint(0, 4096, (32,), device=dev)

    qe, ke = _eager(rope, q, k, positions)
    qf, kf = rope(q, k, positions)
    torch.testing.assert_close(qf, qe, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(kf, ke, atol=3e-3, rtol=3e-3)


def test_odd_layout_falls_back_not_crashes():
    """A non-head-contiguous q must not crash the model; forward falls back."""
    dev = "cuda"
    rope = RotaryEmbedding(128, max_position=2048, base=10000.0).to(dev)
    T = 8
    # Transposed layout -> head stride != head_dim.
    q = torch.randn(4, T, 128, dtype=torch.float16, device=dev).transpose(0, 1)
    k = torch.randn(2, T, 128, dtype=torch.float16, device=dev).transpose(0, 1)
    positions = torch.arange(T, device=dev)
    with pytest.raises(ValueError):
        fused_rope(q, k, rope.cos_cached, rope.sin_cached, positions)
    # The module-level path must still produce a correct answer.
    import tnd.rotary_embedding as re_mod
    re_mod._FUSED_ROPE = None          # reset the latch for this test
    qf, kf = rope(q, k, positions)
    qe, ke = _eager(rope, q, k, positions)
    torch.testing.assert_close(qf, qe, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(kf, ke, atol=3e-3, rtol=3e-3)
    re_mod._FUSED_ROPE = None


# ----------------------------------------------------------------------
# v2: fused QKV-split + RoPE + v-contiguous (the whole post-projection chain)
# ----------------------------------------------------------------------

from tnd.kernels.triton_kernels import fused_qkv_rope_split  # noqa: E402


def _eager_chain(rope, qkv, hq, hk, d):
    """Exactly what LlamaAttention.forward did before the fusion."""
    T = qkv.shape[0]
    q_size, kv_size = hq * d, hk * d
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = q.view(T, hq, d)
    k = k.view(T, hk, d)
    v = v.reshape(T, hk, d).contiguous()
    return q, k, v


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("T", [1, 5, 128, 1024])
@pytest.mark.parametrize("hq,hk,d", [(28, 4, 128), (32, 32, 128), (8, 2, 64)])
def test_fused_qkv_chain_matches_eager(dtype, T, hq, hk, d):
    torch.manual_seed(0)
    dev = "cuda"
    rope = RotaryEmbedding(d, max_position=4096, base=10000.0).to(dev)
    qkv = torch.randn(T, (hq + 2 * hk) * d, dtype=dtype, device=dev)
    positions = torch.randint(0, 4096, (T,), device=dev)

    qe, ke, ve = _eager_chain(rope, qkv, hq, hk, d)
    qe, ke = _eager(rope, qe, ke, positions)
    qf, kf, vf = fused_qkv_rope_split(qkv, hq, hk, d,
                                      rope.cos_cached, rope.sin_cached, positions)

    tol = _tol(dtype)
    for name, f, e in (("q", qf, qe), ("k", kf, ke), ("v", vf, ve)):
        assert f.shape == e.shape, f"{name}: {f.shape} != {e.shape}"
        assert f.is_contiguous(), f"{name} must be contiguous"
        assert f.dtype == dtype
        torch.testing.assert_close(f, e, atol=tol, rtol=tol)


def test_fused_qkv_chain_v_is_exact():
    """v takes no arithmetic — it must be BIT-exact, not merely close."""
    dev = "cuda"
    torch.manual_seed(7)
    hq, hk, d, T = 28, 4, 128, 64
    rope = RotaryEmbedding(d, 4096, 10000.0).to(dev)
    qkv = torch.randn(T, (hq + 2 * hk) * d, dtype=torch.float16, device=dev)
    positions = torch.randint(0, 4096, (T,), device=dev)
    _, _, ve = _eager_chain(rope, qkv, hq, hk, d)
    _, _, vf = fused_qkv_rope_split(qkv, hq, hk, d,
                                    rope.cos_cached, rope.sin_cached, positions)
    torch.testing.assert_close(vf, ve, atol=0, rtol=0)


def test_fused_qkv_chain_does_not_mutate_qkv():
    dev = "cuda"
    torch.manual_seed(8)
    hq, hk, d, T = 8, 2, 64, 32
    rope = RotaryEmbedding(d, 2048, 10000.0).to(dev)
    qkv = torch.randn(T, (hq + 2 * hk) * d, dtype=torch.float16, device=dev)
    orig = qkv.clone()
    fused_qkv_rope_split(qkv, hq, hk, d, rope.cos_cached, rope.sin_cached,
                         torch.arange(T, device=dev))
    torch.testing.assert_close(qkv, orig, atol=0, rtol=0)


@pytest.mark.parametrize("scaling", [
    {"rope_type": "linear", "factor": 4.0},
    {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 4096},
])
def test_fused_qkv_chain_scaling_variants(scaling):
    dev = "cuda"
    torch.manual_seed(9)
    hq, hk, d, T = 28, 4, 128, 48
    rope = get_rope(d, 8192, 10000.0, scaling).to(dev)
    max_pos = rope.cos_cached.shape[0]
    qkv = torch.randn(T, (hq + 2 * hk) * d, dtype=torch.float16, device=dev)
    positions = torch.randint(0, max_pos, (T,), device=dev)
    qe, ke, ve = _eager_chain(rope, qkv, hq, hk, d)
    qe, ke = _eager(rope, qe, ke, positions)
    qf, kf, vf = fused_qkv_rope_split(qkv, hq, hk, d,
                                      rope.cos_cached, rope.sin_cached, positions)
    torch.testing.assert_close(qf, qe, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(kf, ke, atol=3e-3, rtol=3e-3)
    torch.testing.assert_close(vf, ve, atol=0, rtol=0)
