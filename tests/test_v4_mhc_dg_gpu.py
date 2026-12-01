"""The mHC step's DeepGEMM route (`v4_mhc_fused._hc_step_dg`, DeepGEMM `mega_mhc`): parity with the
row kernels, the row-count dispatch `_DG_UPTO`, and the capture fallback on an unprimed stream.
Needs a sm_100-family GPU and DeepGEMM with `mega_mhc`; skipped otherwise."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

import torch  # noqa: E402

from tnd.kernels import v4_mhc_fused as M  # noqa: E402

D, HC, MIX, ITERS, EPS = 4096, 4, 24, 20, 1e-6


def _case(B, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    p = dict(hc_fn=(torch.randn(MIX, HC * D, device="cuda", generator=g) * 1e-2).to(torch.bfloat16),
             hc_scale=torch.randn(3, device="cuda", generator=g) * 0.1,
             hc_base=torch.randn(MIX, device="cuda", generator=g) * 0.1)
    w = (torch.randn(D, device="cuda", generator=g) * 0.1 + 1).to(torch.bfloat16)
    comb = torch.rand(B, HC, HC, device="cuda", generator=g)
    comb = comb / comb.sum(-1, keepdim=True)
    x = torch.randn(B, D, device="cuda", generator=g).to(torch.bfloat16)
    res = torch.randn(B, HC, D, device="cuda", generator=g).to(torch.bfloat16)
    post = torch.rand(B, HC, device="cuda", generator=g) * 2
    return x, res, post, comb, p, w


def _step(B, **kw):
    x, res, post, comb, p, w = _case(B)
    return M.hc_step(x, res, post, comb, p["hc_fn"], p["hc_scale"], p["hc_base"], HC, ITERS, EPS, EPS, w, **kw)


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@unittest.skipUnless(torch.cuda.is_available() and M.dg_mhc_module() is not None,
                     "needs a sm_100-family GPU and DeepGEMM's mega_mhc")
class DgStepTest(unittest.TestCase):
    def tearDown(self):
        M._DG_UPTO.clear()

    def test_parity_with_row_kernels(self):
        for B in (1, 64, 300):
            x, res, post, comb, p, w = _case(B)
            ref = M.hc_step(x, res, post, comb, p["hc_fn"], p["hc_scale"], p["hc_base"], HC, ITERS, EPS, EPS,
                            w, tiled=False)
            got = M._hc_step_dg(x, res, post, comb, p["hc_fn"], p["hc_scale"], p["hc_base"], ITERS, EPS, EPS, w)
            self.assertLess(_rel(got[0], ref[0]), 1e-2)      # the new stream (bf16)
            self.assertLess(_rel(got[1], ref[1]), 1e-2)      # y: both 1.7e-3 from fp64
            self.assertLess(_rel(got[2], ref[2]), 1e-4)      # post
            self.assertLess(_rel(got[3], ref[3]), 1e-4)      # comb

    def test_dispatch_by_rows(self):
        M._DG_UPTO[D] = 128
        x, res, post, comb, p, w = _case(64)
        want = M._hc_step_dg(x, res, post, comb, p["hc_fn"], p["hc_scale"], p["hc_base"], ITERS, EPS, EPS, w)
        got = _step(64)
        self.assertTrue(torch.equal(got[1], want[1]))
        above = _step(256)
        M._DG_UPTO[D] = 0
        self.assertTrue(torch.equal(above[1], _step(256)[1]))   # 256 > 128: not the DeepGEMM route

    def test_capture_on_unprimed_stream_falls_back(self):
        M._DG_UPTO[D] = 128
        x, res, post, comb, p, w = _case(8)
        s = torch.cuda.Stream()
        M._DG_PRIMED.discard(s.cuda_stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out = M.hc_step(x, res, post, comb, p["hc_fn"], p["hc_scale"], p["hc_base"], HC, ITERS, EPS, EPS, w)
        g.replay()
        torch.cuda.synchronize()
        M._DG_UPTO[D] = 0
        ref = M.hc_step(x, res, post, comb, p["hc_fn"], p["hc_scale"], p["hc_base"], HC, ITERS, EPS, EPS, w)
        self.assertTrue(torch.equal(out[1], ref[1]))           # the other route was captured


if __name__ == "__main__":
    unittest.main()
