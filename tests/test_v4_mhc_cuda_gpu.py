"""The CUDA mHC step (`tnd_paged::v4_mhc_step`) against the tiled Triton pair it replaces.

Same rounding points and fp32 expressions, so the new stream is bit-equal; `out` / `post` /
`comb` differ only by the order of the long fp32 sums. Both are held to an fp64 reference
built from that (shared) bf16 stream: the CUDA step may be at most as far from it as the
tiled pair, plus 1e-6. Measured on a B300: its mix logits are 1.2e-6 from fp64 against the
tiled pair's 2.2e-4 (the pair's bf16 dot accumulates inside the MMA over a whole split)."""


def _fp64_split(stream, fn, scale, base, iters=20, norm_eps=1e-6, eps=1e-6):
    """`hc_split_sinkhorn` of the exact logits of ``stream`` in fp64: (pre, post, comb)."""
    B = stream.shape[0]
    v = stream.reshape(B, -1).double()
    rs = torch.rsqrt(v.square().mean(-1, keepdim=True) + norm_eps)
    m = (v @ fn.double().t()) * rs
    sc, bs = scale.double(), base.double()
    pre = torch.sigmoid(m[:, :4] * sc[0] + bs[:4]) + eps
    post = 2 * torch.sigmoid(m[:, 4:8] * sc[1] + bs[4:8])
    c = (m[:, 8:] * sc[2] + bs[8:]).reshape(B, 4, 4).softmax(-1) + eps
    c = c / (c.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        c = c / (c.sum(-1, keepdim=True) + eps)
        c = c / (c.sum(-2, keepdim=True) + eps)
    return pre, post, c
import pytest
import torch

from tnd.kernels import v4_mhc_fused as M

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or M.cuda_step_op() is None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="needs a GPU and a libtnd_paged_cuda.so with v4_mhc_step")


@pytest.mark.parametrize("B", [1, 17, 64, 300, 2048])
@pytest.mark.parametrize("first_layer", [False, True])
def test_cuda_step_matches_tiled_pair(B, first_layer):
    torch.manual_seed(B)
    dev, HC, D = "cuda", 4, 4096
    fn = (torch.randn(24, HC * D, device=dev) * 0.02).to(torch.bfloat16)
    scale = torch.rand(3, device=dev) + 0.5
    base = torch.randn(24, device=dev) * 0.1
    nw = (torch.rand(D, device=dev) + 0.5).to(torch.bfloat16)
    stream = (torch.randn(B, HC, D, device=dev) * 0.5).to(torch.bfloat16)
    x = None if first_layer else (torch.randn(B, D, device=dev) * 0.5).to(torch.bfloat16)
    post = None if first_layer else torch.rand(B, HC, device=dev) * 2
    comb = None if first_layer else torch.softmax(torch.randn(B, HC, HC, device=dev), -1)
    ref = M.hc_step(x, stream, post, comb, fn, scale, base, HC, 20, 1e-6, 1e-6, nw, tiled=True)
    got = M._hc_step_cuda(x, stream, post, comb, fn, scale, base, 20, 1e-6, 1e-6, nw)
    assert torch.equal(got[0], ref[0])
    assert (got[1] == ref[1]).float().mean().item() > 0.99
    assert (got[1].float() - ref[1].float()).abs().max().item() <= 2 * ref[1].float().abs().max().item() / 128
    _, ex_post, ex_comb = _fp64_split(ref[0], fn, scale, base)
    for i, ex in ((2, ex_post), (3, ex_comb)):
        tiled_err = (ref[i].double() - ex).abs().max().item()
        assert (got[i].double() - ex).abs().max().item() <= tiled_err + 1e-6, (i, tiled_err)


def test_switch_routes_large_batches():
    """`hc_step` with no forced kernel takes the CUDA step from `_CUDA_FROM` rows up."""
    dev, HC, D = "cuda", 4, 4096
    fn = (torch.randn(24, HC * D, device=dev) * 0.02).to(torch.bfloat16)
    scale, base = torch.ones(3, device=dev), torch.zeros(24, device=dev)
    nw = torch.ones(D, device=dev, dtype=torch.bfloat16)
    stream = torch.randn(512, HC, D, device=dev).to(torch.bfloat16)
    saved = dict(M._CUDA_FROM)
    try:
        M._CUDA_FROM[D] = 256
        a = M.hc_step(None, stream, None, None, fn, scale, base, HC, 20, 1e-6, 1e-6, nw)
        b = M._hc_step_cuda(None, stream, None, None, fn, scale, base, 20, 1e-6, 1e-6, nw)
        assert torch.equal(a[1], b[1])
    finally:
        M._CUDA_FROM.clear()
        M._CUDA_FROM.update(saved)
