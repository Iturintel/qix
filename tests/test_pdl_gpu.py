"""Programmatic dependent launch on a GPU (sm_90+): a chain of PDL launches inside a
captured CUDA graph gives the values of plain launches.

1. A chain of 64 dependent Triton launches, each adding one to what the previous wrote,
   captured with ``launch_pdl`` and replayed: the last buffer holds 64 on every row. A
   kernel that read before ``gdc_wait`` would see stale values here now and then.
2. The opted-in decode kernels (`rms_weighted`, `heads_rope`, `act_quant_mxfp8`) with
   ``TND_PDL=1``, eager and replayed from a graph, equal the same calls with it off,
   bit for bit.

Runs on an RTX 50-series card (sm_120) as well as Hopper and Blackwell datacenter
parts (phase P). Skipped below sm_90.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.kernels import pdl  # noqa: E402


def _ok() -> bool:
    if not torch.cuda.is_available():
        return False
    return not pdl.unsupported_reason(torch.cuda.get_device_capability())


if _ok():
    import triton
    import triton.language as tl
    from tnd.kernels.pdl import gdc_wait

    @triton.jit
    def _add_one_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr, PDL: tl.constexpr = False):
        if PDL:
            gdc_wait()
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        tl.store(y_ptr + i, tl.load(x_ptr + i, mask=m) + 1.0, mask=m)


@unittest.skipUnless(_ok(), "needs an sm_90+ GPU and a Triton with launch_pdl")
class PdlGraphTest(unittest.TestCase):
    def setUp(self):
        pdl.reset()

    def tearDown(self):
        pdl.reset()

    def test_dependent_chain_in_a_graph(self):
        n, steps, BLOCK = 1 << 20, 64, 1024
        bufs = [torch.zeros(n, device="cuda") for _ in range(steps + 1)]

        def chain():
            for i in range(steps):
                _add_one_kernel[(triton.cdiv(n, BLOCK),)](bufs[i], bufs[i + 1], n, BLOCK=BLOCK,
                                                         PDL=True, launch_pdl=True)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            chain()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.assertTrue(bool((bufs[-1] == steps).all()))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            chain()
        for rep in range(20):
            bufs[0].fill_(float(rep))
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(bool((bufs[-1] == rep + steps).all()), f"replay {rep}")

    def _decode_ops(self):
        from tnd.kernels.v4_decode_fused import heads_rope, rms_weighted
        from tnd.kernels.v4_fp8_linear import act_quant_mxfp8
        gen = torch.Generator(device="cuda").manual_seed(0)
        B, H, HD, rd = 4, 64, 512, 64
        x = torch.randn(B, 1024, device="cuda", generator=gen).to(torch.bfloat16)
        w = torch.randn(1024, device="cuda", generator=gen).to(torch.bfloat16)
        q = torch.randn(B, H, HD, device="cuda", generator=gen).to(torch.bfloat16)
        freqs = torch.polar(torch.ones(4096, rd // 2, device="cuda"),
                            torch.rand(4096, rd // 2, device="cuda", generator=gen))
        pos = torch.tensor([3, 100, 2000, 4000], device="cuda")

        def run():
            r = rms_weighted(x, w, 1e-6)
            h = heads_rope(q, freqs, pos, rd, 1e-6, norm=True)
            qa, sa = act_quant_mxfp8(r)
            return r, h, qa.view(torch.uint8), sa
        return run

    def test_opted_in_kernels_equal_plain_launches(self):
        with mock.patch.dict(os.environ, {"TND_PDL": "0"}):
            pdl.reset()
            ref = self._decode_ops()()
            torch.cuda.synchronize()
        with mock.patch.dict(os.environ, {"TND_PDL": "1"}):
            pdl.reset()
            self.assertEqual({"PDL": True, "launch_pdl": True}, pdl.kw("cuda"))
            run = self._decode_ops()
            eager = run()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                run()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                graphed = run()
            g.replay()
            torch.cuda.synchronize()
        for a, b, c in zip(ref, eager, graphed):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a, c))


if __name__ == "__main__":
    unittest.main()
