"""V4's fused mHC Triton pair serving DeepSeek-V4.1 on a GPU
fused-kernels, row 1). Skips without CUDA + Triton.

At V4.1's hidden size 5,120 (10 splits of 512; the row reduce kernel walks the row
in 5 steps of 1,024) and in V4.1's order (`pre_in`): `hc_step_chained(tiled=True)`,
`hc_step_chained(tiled=False)`, the CPU twin `hc_step_chained_torch` and the torch
chain V4.1 ran before row 1, at V4's bars (`test_v4_mhc_tiled_gpu.py`). Then
CUDA-graph capture / replay against eager, and the twin as the algorithm the
kernel runs. The mix weights are fp32, as V4.1's loader leaves them, so the tiled
dot runs tf32-split by default (`resolve_dot`); `ieee` is checked too.

Two bars for the coefficients (post / comb / pre, against the chain's `hc_mixes` on
the kernel's own stream). TIGHT (rtol 1e-4, atol 1e-5): the row kernels and the
tiled pair with the ieee dot, whose products are fp32; measured 2026-10-26 on
1x B200 at 4 / 64 / 2,048 rows: max rel 1.3e-5. TF32 (rtol 1e-2, atol 2e-3): the
tiled pair with the default dot, which rounds the fp32 weights to TF32 inside the
MMA; measured max rel 5.4e-3 on comb, 4.3e-3 on pre, abs 1.1e-3 on post. V4's own
shipped precision (weights cast to bf16 at load) is 2.0e-2 rel on comb against the
same fp32 chain. The normed row does not depend on this call's dot in V4.1's order
(it collapses with `pre_in`), so it holds the one-ulp bar under either.
"""
from __future__ import annotations

import os
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import torch  # noqa: E402

from tnd.kernels.v4_mhc_fused import HAVE_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and HAVE_TRITON
HC = 4
MIX = (2 + HC) * HC
EPS = 1e-6
ITERS = 20
D = 5120
ROWS = (1, 4, 63, 64, 2048, 2049)


def _data(B, seed):
    torch.manual_seed(seed)
    g = lambda *s: torch.randn(*s, device="cuda")                    # noqa: E731
    res = g(B, 1, HC, D).to(torch.bfloat16)
    x = g(B, 1, D).to(torch.bfloat16)
    post = torch.rand(B, 1, HC, device="cuda") * 2
    comb = torch.softmax(g(B, 1, HC, HC), -1)
    fn = (g(MIX, HC * D) * 0.02).contiguous()                        # fp32: V4.1's loader
    scale = torch.rand(3, device="cuda") + 0.5
    base = g(MIX) * 0.1
    nw = torch.rand(D, device="cuda") + 0.5
    pre_in = torch.sigmoid(g(B, 1, HC)) + EPS
    return res, x, post, comb, fn, scale, base, nw, pre_in


def _chain(res, x, post, comb, fn, scale, base, nw, pre_in):
    from test_deepseek_v41_mhc_fused import _chain as chain
    return chain(res, x, post, comb, fn, scale, base, nw, pre_in)


def _step(d, tiled, dot=None):
    from tnd.kernels.v4_mhc_fused import hc_step_chained
    res, x, post, comb, fn, scale, base, nw, pre_in = d
    return hc_step_chained(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, pre_in,
                           tiled=tiled, dot=dot)


def _twin(d):
    from tnd.kernels.v4_mhc_fused import hc_step_chained_torch
    res, x, post, comb, fn, scale, base, nw, pre_in = d
    return hc_step_chained_torch(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, pre_in)


def _ulp_frac(a, b):
    a, b = a.float(), b.float()
    ulp = torch.maximum(b.abs(), torch.full_like(b, 1e-3)) * 2 ** -7
    return ((a - b).abs() > ulp).float().mean().item()


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class ChainedKernelThreeWayTest(unittest.TestCase):
    def _check_bf16(self, a, b, name, max_frac=2e-3):
        self.assertEqual(a.shape, b.shape, name)
        bad = _ulp_frac(a, b)
        self.assertLess(bad, max_frac, f"{name}: {bad:.2%} of values off by > 1 bf16 ulp")

    TIGHT = dict(rtol=1e-4, atol=1e-5)      # fp32 products: row kernels, ieee
    TF32 = dict(rtol=1e-2, atol=2e-3)       # the tiled default with fp32 weights (docstring)

    def _coeffs(self, got, d, tag, bar=TIGHT):
        # post / comb / pre from the SAME stream: the chain's hc_mixes on the kernel's stream
        _, _, p_same, c_same, pre_same = _chain(got[0], None, None, None, *d[4:])
        for name, a, b in (("post", got[2], p_same), ("comb", got[3], c_same), ("pre", got[4], pre_same)):
            d_abs = (a - b).abs()
            torch.testing.assert_close(a, b, **bar, msg=lambda m, n=name: (
                f"{n} {tag}: max abs {d_abs.max().item():.2e}, max rel "
                f"{(d_abs / b.abs().clamp_min(1e-6)).max().item():.2e}\n{m}"))

    def test_three_ways_at_5120(self):
        for B in ROWS:
            with self.subTest(B=B):
                d = _data(B, seed=B)
                t = _step(d, tiled=True)
                r = _step(d, tiled=False)
                ref = _chain(*d)
                tag = f"B={B}"
                self._check_bf16(t[0], r[0], f"stream tiled vs row {tag}", max_frac=1e-4)
                self._check_bf16(t[0], ref[0], f"stream tiled vs chain {tag}")
                self._check_bf16(r[0], ref[0], f"stream row vs chain {tag}")
                self._check_bf16(t[1], r[1], f"x_normed tiled vs row {tag}")
                self._check_bf16(t[1], ref[1], f"x_normed tiled vs chain {tag}")
                self._check_bf16(r[1], ref[1], f"x_normed row vs chain {tag}")
                self._coeffs(t, d, f"tiled {tag}", bar=self.TF32)
                self._coeffs(r, d, f"row {tag}")

    def test_ieee_dot_meets_the_tight_bar(self):
        # the tiled pair's addressing at 5,120 / 10 splits, with fp32 products
        for B in (4, 130, 2048):
            with self.subTest(B=B):
                d = _data(B, seed=B + 9)
                t = _step(d, tiled=True, dot="ieee")
                ref = _chain(*d)
                self._check_bf16(t[1], ref[1], "x_normed ieee vs chain")
                self._coeffs(t, d, f"ieee B={B}")

    def test_pre_in_is_what_collapses_the_stream(self):
        from tnd.kernels.v4_mhc_fused import hc_step
        d = _data(70, seed=11)
        res, x, post, comb, fn, scale, base, nw, pre_in = d
        for tiled in (True, False):
            with self.subTest(tiled=tiled):
                got = _step(d, tiled=tiled)
                v4 = hc_step(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw, tiled=tiled)
                self.assertTrue(torch.equal(got[0], v4[0]), "the stream does not depend on pre")
                self.assertFalse(torch.equal(got[1], v4[1]), "a different pre must change the row")
                torch.testing.assert_close(got[2], v4[2], rtol=0, atol=0)
                torch.testing.assert_close(got[3], v4[3], rtol=0, atol=0)

    def test_first_layer_and_last_half(self):
        res, x, post, comb, fn, scale, base, nw, pre_in = _data(65, seed=12)
        for tiled in (True, False):
            with self.subTest(tiled=tiled):
                from tnd.kernels.v4_mhc_fused import hc_step_chained
                t = hc_step_chained(None, res, None, None, fn, scale, base, HC, ITERS, EPS, EPS, nw,
                                    pre_in, tiled=tiled)
                self.assertTrue(torch.equal(t[0], res))
                ref = _chain(res, None, None, None, fn, scale, base, nw, pre_in)
                self._check_bf16(t[1], ref[1], "x_normed pre only")
                self._coeffs(t, (res, None, None, None, fn, scale, base, nw, pre_in), "pre only",
                             bar=self.TF32 if tiled else self.TIGHT)
                p = hc_step_chained(x, res, post, comb, None, None, None, HC, 0, EPS, EPS, None,
                                    pre_in, tiled=tiled)
                self.assertEqual(p[1:], (None, None, None, None))
                self._check_bf16(p[0], _chain(res, x, post, comb, None, None, None, None, None)[0],
                                 "stream post only")

    def test_cpu_twin_is_the_algorithm_the_kernel_runs(self):
        # the tiled pair against its CPU twin: the stream at V4's kernel-vs-twin bar
        # (the GPU contracts a*b+c into one FMA, the CPU may not); the normed row at
        # the ulp bar; the coefficients at the ieee dot's tight bar (the twin's dot
        # is fp32) and at the TF32 bar for the default dot
        for B in (64, 2049):
            with self.subTest(B=B):
                d = _data(B, seed=B + 100)
                w = tuple(u.cuda() for u in _twin(tuple(v.cpu() for v in d)))
                # the twin's coefficients against the chain on the TWIN'S stream (V4's
                # test does the same: a one-ulp stream flip between the two sides
                # alone moves post by ~3e-5, past the tight bar)
                self._coeffs(w, d, f"twin B={B}")
                for dot, bar in (("ieee", self.TIGHT), (None, self.TF32)):
                    t = _step(d, tiled=True, dot=dot)
                    self._check_bf16(t[0], w[0], f"stream kernel vs twin dot={dot}", max_frac=1e-4)
                    self._check_bf16(t[1], w[1], f"x_normed kernel vs twin dot={dot}")
                    self._coeffs(t, d, f"kernel dot={dot} B={B}", bar=bar)


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class ChainedKernelGraphTest(unittest.TestCase):
    def test_capture_replay_equals_eager(self):
        # 4 rows: the row kernels (a decode bucket); 64: the tiled pair
        for B, tiled in ((4, False), (64, True)):
            with self.subTest(B=B, tiled=tiled):
                d = _data(B, seed=B + 200)
                static = tuple(u.clone() for u in d)
                _step(static, tiled=tiled)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        _step(static, tiled=tiled)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = _step(static, tiled=tiled)
                g.replay()
                torch.cuda.synchronize()
                want = _step(static, tiled=tiled)
                for a, b, name in zip(out, want, ("stream", "x_normed", "post", "comb", "pre")):
                    self.assertTrue(torch.equal(a, b), f"{name}: replay differs from eager")
                # new inputs through the same static buffers
                d2 = _data(B, seed=B + 300)
                for u, v in zip(static, d2):
                    u.copy_(v)
                g.replay()
                torch.cuda.synchronize()
                want = _step(static, tiled=tiled)
                for a, b, name in zip(out, want, ("stream", "x_normed", "post", "comb", "pre")):
                    self.assertTrue(torch.equal(a, b), f"{name}: replay on new inputs differs")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class TileKnobsOnGpuTest(unittest.TestCase):
    """ C1: every (BLOCK_M, warps, BLOCK_K) of the post+pre
    grid and every (BLOCK_R, BLOCK_DR) of the reduce gives the twin's values at that
    tile (BLOCK_R changes no sum, so the twin takes only block_k / block_dr)."""

    def test_every_tile_matches_its_twin(self):
        from tnd.kernels import v4_mhc_fused as M
        from tnd.kernels.v4_mhc_fused import hc_step_chained, hc_step_chained_torch
        d = _data(2049, 11)
        res, x, post, comb, fn, scale, base, nw, pre_in = d
        for bm, w in M.TILE_GRIDS["post_pre"]:
            for bk in M.BLOCK_K_CHOICES:
                for br, bdr in ((8, 256), (32, 1024)):
                    with self.subTest(bm=bm, w=w, bk=bk, br=br, bdr=bdr):
                        try:
                            # the serving dot (tf32-split for V4.1's fp32 mix weights): the
                            # `ieee` mode is not exact fp32 on a B200 (Triton 3.6: the V4
                            # three-way test's fp32_hc_fn case fails there too), so the bars
                            # are the three-way test's TF32 bars
                            got = hc_step_chained(x, res, post, comb, fn, scale, base, HC, ITERS, EPS, EPS, nw,
                                                  pre_in, tiled=True, block_m=bm, num_warps=w,
                                                  block_k=bk, block_r=br, block_dr=bdr)
                        except Exception as e:  # noqa: BLE001
                            if "OutOfResources" in type(e).__name__ or "out of resource" in str(e):
                                # a tile the card cannot run; calibrate_tile skips it the same way
                                continue
                            raise
                        want = hc_step_chained_torch(x, res, post, comb, fn, scale, base, HC, ITERS, EPS,
                                                     EPS, nw, pre_in, block_m=bm, block_k=bk, block_dr=bdr)
                        # the expanded stream: the kernel's `post * x + comb . res` is
                        # contracted into fused multiply-adds per tile layout, so a tile
                        # other than 32 x 4 differs from the twin by a bf16 rounding on a
                        # few lanes (B200, 2026-11-01: never more than one ulp)
                        self.assertLess(_ulp_frac(got[0], want[0]), 1e-4, "stream")
                        self.assertLess(_ulp_frac(got[1], want[1]), 2e-3, "x_normed")
                        torch.testing.assert_close(got[3], want[3], rtol=1e-2, atol=2e-3)
                        torch.testing.assert_close(got[4], want[4], rtol=1e-2, atol=2e-3)

    def test_calibration_pins_a_tile_of_the_grid(self):
        from tnd.kernels import v4_mhc_fused as M
        d = _data(64, 12)
        res, x, post, comb, fn, scale, base, nw, pre_in = d
        with unittest.mock.patch.dict(M._TILE_CHOICE, {}, clear=True), \
                unittest.mock.patch.dict(M._REDUCE_CHOICE, {}, clear=True):
            tiles = M.calibrate_tile(fn, scale, base, HC, ITERS, EPS, EPS, nw, rows=(512, 2048),
                                     block_ks=M.BLOCK_K_CHOICES)
            best = M._TILE_CHOICE[(D, "post_pre")]
            self.assertIn(best[:2], M.TILE_GRIDS["post_pre"])
            self.assertIn(best[2], M.BLOCK_K_CHOICES)
            self.assertIn(M._REDUCE_CHOICE[D], tiles["reduce"])
            print("[mhc-tile] post_pre choice", best, "ms", [round(v, 3) for v in tiles["post_pre"][best]],
                  "| reduce", M._REDUCE_CHOICE[D], [round(v, 3) for v in tiles["reduce"][M._REDUCE_CHOICE[D]]],
                  flush=True)

