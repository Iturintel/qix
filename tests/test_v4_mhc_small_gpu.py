"""The small-row mHC pair (`tnd_paged::v4_mhc_step_small`) on a GPU against the tiled pair, an fp64
reference and DeepGEMM's `mega_mhc`.

The new stream is bit-equal to the tiled pair (the same fmaf order). post / comb are as close to the
fp64 reference as the tiled pair's, plus 1e-6 (only the mix logits' sum order differs). The output
row equals the tiled pair's in at least 99 % of values and stays within bf16 rounding of `mega_mhc`'s.
PDL on and off give the same bits."""
import pytest
import torch

from tnd.kernels import v4_mhc_fused as M

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or M.small_step_op() is None
    or torch.cuda.get_device_capability()[0] < 8,
    reason="needs a GPU and a libtnd_paged_cuda.so with v4_mhc_step_small")


def _fp64_split(stream, fn, scale, base, iters=20, norm_eps=1e-6, eps=1e-6):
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


def _inputs(B, first_layer, D=4096):
    torch.manual_seed(B + 7 * first_layer)
    dev, HC = "cuda", 4
    fn = (torch.randn(24, HC * D, device=dev) * 0.02).to(torch.bfloat16)
    scale = torch.rand(3, device=dev) + 0.5
    base = torch.randn(24, device=dev) * 0.1
    nw = (torch.rand(D, device=dev) + 0.5).to(torch.bfloat16)
    stream = (torch.randn(B, HC, D, device=dev) * 0.5).to(torch.bfloat16)
    x = None if first_layer else (torch.randn(B, D, device=dev) * 0.5).to(torch.bfloat16)
    post = None if first_layer else torch.rand(B, HC, device=dev) * 2
    comb = None if first_layer else torch.softmax(torch.randn(B, HC, HC, device=dev), -1)
    return x, stream, post, comb, fn, scale, base, nw


@pytest.mark.parametrize("B", [1, 4, 8, 16, 33, 64])
@pytest.mark.parametrize("first_layer", [False, True])
def test_small_pair_matches_tiled_pair_and_reference(B, first_layer):
    x, stream, post, comb, fn, scale, base, nw = _inputs(B, first_layer)
    ref = M.hc_step(x, stream, post, comb, fn, scale, base, 4, 20, 1e-6, 1e-6, nw, tiled=True)
    got = M._hc_step_small(x, stream, post, comb, fn, scale, base, 20, 1e-6, 1e-6, nw)
    torch.cuda.synchronize()
    assert torch.equal(got[0].reshape(ref[0].shape), ref[0])
    assert (got[1] == ref[1]).float().mean().item() > 0.99
    assert (got[1].float() - ref[1].float()).abs().max().item() <= 2 * ref[1].float().abs().max().item() / 128
    _, ex_post, ex_comb = _fp64_split(ref[0], fn, scale, base)
    for i, ex in ((2, ex_post), (3, ex_comb)):
        tiled_err = (ref[i].double().reshape(ex.shape) - ex).abs().max().item()
        assert (got[i].double().reshape(ex.shape) - ex).abs().max().item() <= tiled_err + 1e-6, (i, tiled_err)


@pytest.mark.parametrize("B", [4, 8, 32])
def test_small_pair_within_mega_mhc_rounding_and_pdl_is_bit_neutral(B):
    x, stream, post, comb, fn, scale, base, nw = _inputs(B, False)
    got = M._hc_step_small(x, stream, post, comb, fn, scale, base, 20, 1e-6, 1e-6, nw)
    real = M._pdl
    try:
        M._pdl = lambda dev: not real(dev)
        other = M._hc_step_small(x, stream, post, comb, fn, scale, base, 20, 1e-6, 1e-6, nw)
    finally:
        M._pdl = real
    for a, b in zip(got, other):
        assert torch.equal(a, b)
    if M.dg_mhc_module() is None:
        pytest.skip("no DeepGEMM mega_mhc here")
    # `_f32` keeps an fp32 copy of hc_fn per data pointer (a model parameter never moves); a test
    # tensor can reuse a freed one's pointer, and mega_mhc would read the old weights
    M._F32.clear()
    dg = M._hc_step_dg(x, stream, post, comb, fn, scale, base, 20, 1e-6, 1e-6, nw, sms=None)
    torch.cuda.synchronize()
    d0 = (got[0].float() - dg[0].reshape(got[0].shape).float()).abs().max().item()
    assert d0 <= 2 * dg[0].float().abs().max().item() / 128   # the new stream: bf16 rounding
    assert (got[1].float() - dg[1].float()).abs().max().item() <= 2 * dg[1].float().abs().max().item() / 128
    assert (got[2] - dg[2].reshape(got[2].shape)).abs().max().item() < 1e-4
    assert (got[3] - dg[3].reshape(got[3].shape)).abs().max().item() < 1e-4
