"""The tiled mHC Triton pair on a GPU.

Three ways at each row count: `hc_step(tiled=True)` (the tiled pair),
`hc_step(tiled=False)` (the row kernels it replaces from 64 rows up) and the
torch path (`hc_post` -> `hc_pre` -> weighted RMSNorm). Then the CPU twin
`hc_step_tiled_torch` against the kernel, and CUDA-graph capture/replay against
eager. D = 4096, V4-Flash's hidden size. Skips without CUDA + Triton.
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels.v4_mhc_fused import HAVE_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and HAVE_TRITON
HC = 4
MIX = (2 + HC) * HC
EPS = 1e-6
ITERS = 20
D = 4096
ROWS = (1, 63, 64, 2048, 2049)


def _data(B, seed, fn_dtype):
    torch.manual_seed(seed)
    g = lambda *s: torch.randn(*s, device="cuda")                    # noqa: E731
    res = g(B, 1, HC, D).to(torch.bfloat16)
    x = g(B, 1, D).to(torch.bfloat16)
    post = torch.rand(B, 1, HC, device="cuda") * 2
    comb = torch.softmax(g(B, 1, HC, HC), -1)
    fn = (g(MIX, HC * D) * 0.02).to(fn_dtype).contiguous()
    scale = torch.rand(3, device="cuda") + 0.5
    base = g(MIX) * 0.1
    nw = torch.rand(D, device="cuda") + 0.5
    if fn_dtype == torch.bfloat16:
        # every real parameter as the loader leaves it
        scale, base, nw = (t.to(torch.bfloat16) for t in (scale, base, nw))
    return res, x, post, comb, fn, scale, base, nw


def _ref(res, x, post, comb, fn, scale, base, nw):
    from tnd.kernels.mhc import hc_post, hc_pre
    stream = hc_post(x, res, post, comb) if x is not None else res
    if fn is None:
        return stream, None, None, None
    y, p2, c2 = hc_pre(stream, fn, scale, base, HC, ITERS, EPS, EPS)
    h = y.float()
    h = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + EPS)
    return stream, (h * nw).to(y.dtype), p2, c2


def _step(d, tiled):
    from tnd.kernels.v4_mhc_fused import hc_step
    res, x, post, comb, fn, scale, base, nw = d
    return hc_step(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, tiled=tiled)


def _ulp_frac(a, b):
    a, b = a.float(), b.float()
    ulp = torch.maximum(b.abs(), torch.full_like(b, 1e-3)) * 2 ** -7
    return ((a - b).abs() > ulp).float().mean().item()


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class TiledKernelThreeWayTest(unittest.TestCase):
    def _check_bf16(self, a, b, name, max_frac=2e-3):
        # the bar HcStepTest (test_v4_decode_fused.py) holds the row kernels to
        self.assertEqual(a.shape, b.shape, name)
        bad = _ulp_frac(a, b)
        self.assertLess(bad, max_frac, f"{name}: {bad:.2%} of values off by > 1 bf16 ulp")

    def _three_way(self, B, fn_dtype, seed):
        d = _data(B, seed, fn_dtype)
        t = _step(d, tiled=True)
        r = _step(d, tiled=False)
        ref = _ref(*d)
        tag = f"B={B} fn={fn_dtype}"
        # stream: the tiled kernel runs the row kernel's expression, so the two
        # agree to one bf16 ulp everywhere (only FMA contraction may differ)
        self._check_bf16(t[0], r[0], f"stream tiled vs row {tag}", max_frac=1e-4)
        self._check_bf16(t[0], ref[0], f"stream tiled vs torch {tag}")
        self._check_bf16(t[1], r[1], f"x_normed tiled vs row {tag}")
        self._check_bf16(t[1], ref[1], f"x_normed tiled vs torch {tag}")
        # post / comb from the SAME stream: hc_pre on the tiled kernel's stream
        _, _, p_same, c_same = _ref(t[0], None, None, None, *d[4:])
        torch.testing.assert_close(t[2], p_same, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(t[3], c_same, rtol=1e-4, atol=1e-5)
        _, _, p_row, c_row = _ref(r[0], None, None, None, *d[4:])
        torch.testing.assert_close(r[2], p_row, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(r[3], c_row, rtol=1e-4, atol=1e-5)

    def test_post_then_pre_bf16_parameters(self):
        for B in ROWS:
            with self.subTest(B=B):
                self._three_way(B, torch.bfloat16, seed=B)

    def test_post_then_pre_fp32_hc_fn(self):
        for B in ROWS:
            with self.subTest(B=B):
                self._three_way(B, torch.float32, seed=B + 7)

    def test_pre_only_first_layer(self):
        from tnd.kernels.v4_mhc_fused import hc_step
        for B in (64, 2049):
            with self.subTest(B=B):
                res, x, post, comb, fn, scale, base, nw = _data(B, 3, torch.bfloat16)
                t = hc_step(None, res, None, None, fn, scale, base, HC, ITERS, EPS, EPS, nw, tiled=True)
                r = hc_step(None, res, None, None, fn, scale, base, HC, ITERS, EPS, EPS, nw, tiled=False)
                ref = _ref(res, None, None, None, fn, scale, base, nw)
                self.assertTrue(torch.equal(t[0], res))
                self._check_bf16(t[1], r[1], "x_normed tiled vs row")
                self._check_bf16(t[1], ref[1], "x_normed tiled vs torch")
                torch.testing.assert_close(t[2], ref[2], rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(t[3], ref[3], rtol=1e-4, atol=1e-5)

    def test_post_only_last_half(self):
        from tnd.kernels.v4_mhc_fused import hc_step
        for B in (64, 2049):
            with self.subTest(B=B):
                res, x, post, comb, *_ = _data(B, 4, torch.bfloat16)
                t = hc_step(x, res, post, comb, None, None, None, HC, 0, EPS, EPS, None, tiled=True)
                r = hc_step(x, res, post, comb, None, None, None, HC, 0, EPS, EPS, None, tiled=False)
                self.assertIsNone(t[1])
                self._check_bf16(t[0], r[0], "stream tiled vs row", max_frac=1e-4)
                self._check_bf16(t[0], _ref(res, x, post, comb, None, None, None, None)[0],
                                 "stream tiled vs torch")

    def test_cpu_twin_is_the_algorithm_the_kernel_runs(self):
        from tnd.kernels.v4_mhc_fused import hc_step_tiled_torch
        for B in (63, 2049):
            with self.subTest(B=B):
                d = _data(B, 5, torch.bfloat16)
                res, x, post, comb, fn, scale, base, nw = d
                t = _step(d, tiled=True)
                w = hc_step_tiled_torch(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw)
                self._check_bf16(t[0], w[0], "stream kernel vs twin", max_frac=1e-4)
                self._check_bf16(t[1], w[1], "x_normed kernel vs twin")
                # The twin's post / comb against the reference on the TWIN'S own
                # stream. It was compared with the reference on the kernel's
                # stream, which may differ from the twin's by one bf16 step
                # (`max_frac` above); that alone moved post by 3.2e-5, the same
                # value before and after the kernel's fp32-dot fix (runs
                # 38442742886 and 38450690642).
                _, _, p_same, c_same = _ref(w[0], None, None, None, fn, scale, base, nw)
                torch.testing.assert_close(w[2], p_same, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(w[3], c_same, rtol=1e-4, atol=1e-5)


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class TiledErrorAgainstReferenceNoiseTest(unittest.TestCase):
    """Is the tiled kernel's `post`/`comb` error larger than the torch reference's own?

    Run 38433132396 (1xB300): `test_post_then_pre_bf16_parameters` and
    `test_cpu_twin_is_the_algorithm_the_kernel_runs` failed on `post` alone,
    max |diff| 2.7e-4 and 3.2e-5 against rtol 1e-4 / atol 1e-5, on 21 of 8,192
    and 3 of 252 values. The reference is fp32 itself (`hc_pre` sums 16,384
    products per logit with F.linear), so a fixed tolerance cannot say which
    side rounds worse. This test measures the reference's noise: the same
    `hc_pre` on the stream with its hidden columns permuted, and `hc_fn`'s
    columns permuted the same way. That is the same function, summed in another
    order. The kernel's error must stay within 4x that noise. The numbers are
    printed, so a failure says by how much."""

    def _noise_and_error(self, B, seed):
        from tnd.kernels.mhc import hc_pre
        d = _data(B, seed, torch.bfloat16)
        res, x, post, comb, fn, scale, base, nw = d
        t = _step(d, tiled=True)
        r = _step(d, tiled=False)
        stream = t[0]
        _, p_ref, c_ref = hc_pre(stream, fn, scale, base, HC, ITERS, EPS, EPS)
        perm = torch.randperm(HC * D, generator=torch.Generator().manual_seed(seed)).cuda()
        s_perm = stream.flatten(-2)[..., perm].view(stream.shape)
        _, p_perm, c_perm = hc_pre(s_perm, fn[:, perm].contiguous(), scale, base, HC, ITERS, EPS, EPS)
        noise = max((p_ref - p_perm).abs().max().item(), (c_ref - c_perm).abs().max().item())
        tiled = max((t[2] - p_ref).abs().max().item(), (t[3] - c_ref).abs().max().item())
        row = max((r[2] - p_ref).abs().max().item(), (r[3] - c_ref).abs().max().item())
        print(f"[mhc-noise] B={B} reference-vs-reordered={noise:.3e} tiled-vs-reference={tiled:.3e} "
              f"row-vs-reference={row:.3e}", flush=True)
        return noise, tiled

    def test_tiled_error_is_within_the_reference_noise(self):
        for B in (63, 2048, 2049):
            with self.subTest(B=B):
                noise, tiled = self._noise_and_error(B, seed=B + 11)
                self.assertLessEqual(tiled, 4 * max(noise, 1e-7),
                                     f"B={B}: tiled error {tiled:.3e} > 4 x reference noise {noise:.3e}")


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class TiledKernelGraphTest(unittest.TestCase):
    """The tiled pair inside a CUDA graph: replay equals eager bit for bit (no
    atomics, fixed summation order), on the captured inputs and on new inputs
    copied into the same buffers."""

    def test_capture_replay_equals_eager(self):
        for B in (64, 2048, 2049):
            with self.subTest(B=B):
                d = _data(B, 6, torch.bfloat16)
                static = [t.clone() for t in d]
                eager = [t.clone() for t in _step(static, tiled=True)]
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        _step(static, tiled=True)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = _step(static, tiled=True)
                g.replay()
                torch.cuda.synchronize()
                for name, a, b in zip(("stream", "x_normed", "post", "comb"), out, eager):
                    self.assertTrue(torch.equal(a, b), f"{name}: replay differs from eager")
                # new values in the captured buffers
                fresh = _data(B, 7, torch.bfloat16)
                for dst, src in zip(static, fresh):
                    dst.copy_(src)
                g.replay()
                torch.cuda.synchronize()
                eager2 = _step(fresh, tiled=True)
                for name, a, b in zip(("stream", "x_normed", "post", "comb"), out, eager2):
                    self.assertTrue(torch.equal(a, b), f"{name}: replay on new inputs differs from eager")

    def test_flag_dispatch_under_capture(self):
        """`TND_V4_MHC_TILED=1` at capture time: 64 rows capture the tiled pair,
        63 the row kernels. Each replay equals its forced-path eager run bit for bit.
        That tells the paths apart only because their fp32 `post`/`comb` differ in
        the low bits (16,384-term sums in a different order); the test checks that first."""
        from tnd.kernels.v4_mhc_fused import hc_step
        for B, tiled in ((63, False), (64, True)):
            with self.subTest(B=B):
                d = [t.clone() for t in _data(B, 8, torch.bfloat16)]
                res, x, post, comb, fn, scale, base, nw = d
                want = [t.clone() for t in _step(d, tiled=tiled)]
                other = _step(d, tiled=not tiled)
                self.assertFalse(torch.equal(want[2], other[2]) and torch.equal(want[3], other[3]),
                                 "the two paths give identical post and comb here; "
                                 "this test cannot tell them apart")
                with unittest.mock.patch.dict(os.environ, {"TND_V4_MHC_TILED": "1"}):
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        hc_step(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw)
                    torch.cuda.current_stream().wait_stream(s)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        out = hc_step(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw)
                g.replay()
                torch.cuda.synchronize()
                for name, a, b in zip(("stream", "x_normed", "post", "comb"), out, want):
                    self.assertTrue(torch.equal(a, b), f"B={B} {name}: dispatch took the other path")


if __name__ == "__main__":
    unittest.main()
