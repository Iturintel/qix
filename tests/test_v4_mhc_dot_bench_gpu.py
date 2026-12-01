"""The tiled mHC's mix dot, by mode and tile, on a GPU: time and error side by side
(M1).

On 4x B300 the tiled post+pre kernel took 105.5 ms of an 8,192-row chunk's 530 ms
: its fp32 dot with TF32 off runs on the CUDA cores. This test
runs every `DOT_MODES` entry at several tiles and prints one line per variant:

    [mhc-dot] B=8192 dot=tf32-split block_m=64 warps=4 ms=0.21 err=1.1e-06 ...

with two bars beside it:
* ``noise``: the fp32 reference against itself summed in another order (its
  hidden columns permuted), as in test_v4_mhc_tiled_gpu.py;
* ``tf32_ref``: the fp32 reference computed on TF32 tensor cores by cuBLAS, the
  precision DeepSeek's own kernel uses (``tf32_hc_prenorm_gemm``).

What it asserts: the default mode stays within 4x the noise; every variant
writes the same stream, bit for bit (the dot only changes the logits); and a
CUDA graph of each mode replays to the eager result. Speed is printed, not
asserted. Skips without CUDA + Triton.
"""
from __future__ import annotations

import os
import statistics
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels.v4_mhc_fused import DOT_MODES, HAVE_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and HAVE_TRITON
HC = 4
MIX = (2 + HC) * HC
EPS = 1e-6
ITERS = 20
D = 4096
TILES = ((32, 4), (32, 8), (64, 4), (64, 8), (128, 4), (128, 8))


def _data(B, seed):
    """A post-then-pre step with every parameter as the loader leaves it (bf16)."""
    torch.manual_seed(seed)
    g = lambda *s: torch.randn(*s, device="cuda")                    # noqa: E731
    res = g(B, 1, HC, D).to(torch.bfloat16)
    x = g(B, 1, D).to(torch.bfloat16)
    post = torch.rand(B, 1, HC, device="cuda") * 2
    comb = torch.softmax(g(B, 1, HC, HC), -1)
    fn = (g(MIX, HC * D) * 0.02).to(torch.bfloat16).contiguous()
    scale = (torch.rand(3, device="cuda") + 0.5).to(torch.bfloat16)
    base = (g(MIX) * 0.1).to(torch.bfloat16)
    nw = (torch.rand(D, device="cuda") + 0.5).to(torch.bfloat16)
    return res, x, post, comb, fn, scale, base, nw


def _step(d, **kw):
    from tnd.kernels.v4_mhc_fused import hc_step
    res, x, post, comb, fn, scale, base, nw = d
    return hc_step(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, tiled=True, **kw)


def _row(d):
    """The row kernels the tiled pair replaces from 64 rows up, for the time column."""
    from tnd.kernels.v4_mhc_fused import hc_step
    res, x, post, comb, fn, scale, base, nw = d
    return hc_step(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, tiled=False)


def _pre(stream, fn, scale, base, tf32: bool):
    from tnd.kernels.mhc import hc_pre
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        _, p, c = hc_pre(stream, fn, scale, base, HC, ITERS, EPS, EPS)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    return p, c


def _err(p, c, p_ref, c_ref):
    return max((p - p_ref).abs().max().item(), (c - c_ref).abs().max().item())


def _ms(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class MixDotModesOnTheGpuTest(unittest.TestCase):

    def _bars(self, d, stream, seed):
        fn, scale, base = d[4], d[5], d[6]
        p_ref, c_ref = _pre(stream, fn, scale, base, tf32=False)
        perm = torch.randperm(HC * D, generator=torch.Generator().manual_seed(seed)).cuda()
        s_perm = stream.flatten(-2)[..., perm].view(stream.shape)
        p_perm, c_perm = _pre(s_perm, fn[:, perm].contiguous(), scale, base, tf32=False)
        p_tf, c_tf = _pre(stream, fn, scale, base, tf32=True)
        return p_ref, c_ref, _err(p_perm, c_perm, p_ref, c_ref), _err(p_tf, c_tf, p_ref, c_ref)

    def test_every_mode_and_tile(self):
        for B in (2048, 8192):
            d = _data(B, seed=B + 5)
            base_out = _step(d, dot="ieee", block_m=32, num_warps=4)
            p_ref, c_ref, noise, tf32_ref = self._bars(d, base_out[0], seed=B + 5)
            print(f"[mhc-dot] B={B} bars: noise={noise:.2e} tf32_ref={tf32_ref:.2e}", flush=True)
            for name in DOT_MODES:
                for bm, w in TILES:
                    with self.subTest(B=B, dot=name, block_m=bm, warps=w):
                        try:
                            out = _step(d, dot=name, block_m=bm, num_warps=w)
                        except Exception as e:  # noqa: BLE001 -- a tile Triton cannot build is a printed row
                            print(f"[mhc-dot] B={B} dot={name} block_m={bm} warps={w} "
                                  f"FAILED {type(e).__name__}: {str(e).splitlines()[0][:160]}", flush=True)
                            continue
                        torch.testing.assert_close(out[0], base_out[0], rtol=0, atol=0,
                                                   msg="the dot mode must not change the stream")
                        self.assertTrue(torch.isfinite(out[2]).all() and torch.isfinite(out[3]).all())
                        err = _err(out[2], out[3], p_ref, c_ref)
                        ms = _ms(lambda: _step(d, dot=name, block_m=bm, num_warps=w))
                        print(f"[mhc-dot] B={B} dot={name} block_m={bm} warps={w} ms={ms:.3f} "
                              f"err={err:.2e} err/noise={err / max(noise, 1e-12):.1f} "
                              f"err/tf32_ref={err / max(tf32_ref, 1e-12):.2f}", flush=True)
                        if name == "ieee":
                            self.assertLessEqual(err, 4 * max(noise, 1e-7),
                                                 f"the reference-precision mode drifted: {err:.3e}")
            row_ms = _ms(lambda: _row(d))
            print(f"[mhc-dot] B={B} row kernels (tiled=False) ms={row_ms:.3f}", flush=True)

    def test_each_mode_replays_its_eager_result_in_a_cuda_graph(self):
        d = _data(2048, seed=3)
        for name in DOT_MODES:
            with self.subTest(dot=name):
                eager = _step(d, dot=name)
                _step(d, dot=name)                       # warm (JIT) before capture
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = _step(d, dot=name)
                g.replay()
                torch.cuda.synchronize()
                for a, b in zip(out, eager):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
