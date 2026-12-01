"""The warp-per-head CUDA kernels (csrc/models/v4_heads_rope.cu) against the Triton kernels they replace.

`v4_heads_norm_rope` must give `_heads_rope_kernel`'s bits and `v4_heads_rope_fp8_dg` the bytes of
`_heads_rope_fp8_dg_kernel` (and of its tiled form) at every row count a decode step, a chunk or a
prompt takes, eager and inside a CUDA graph, with int32 and int64 positions, rows read from and
written into wider buffers, a wide dynamic range and exact zeros (the rotation's two pair forms round
a signed zero differently; §3.1). V4-Flash shapes: 64 heads x 512
RoPE on the last 64. Skips without CUDA, Triton or a build that registers the ops.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels.v4_decode_fused import HAVE_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and HAVE_TRITON
H, HD, RD, EPS = 64, 512, 64, 1e-6
P = 65536
ROWS = (1, 3, 4, 16, 32, 64, 128, 256, 1023, 2048, 8192)
MODES = {"q": (True, False), "o": (False, True), "norm+inverse": (True, True), "rope only": (False, False)}


def _ops():
    from tnd.kernels.v4_decode_fused import heads_cuda_ops
    return heads_cuda_ops() if GPU else None


def _freqs():
    from tnd.models.deepseek_v4_attention import precompute_freqs_cis
    return precompute_freqs_cis(RD, P, 0, 10000.0).cuda()


def _data(B, seed, heads=H, pos_dtype=torch.int64, zeros=False, wide=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(B, heads, HD, device="cuda", generator=g) * 2
    if wide:
        x = x * torch.exp2(torch.randint(-8, 9, x.shape, device="cuda", generator=g).float())
    x = x.to(torch.bfloat16)
    if zeros:
        m = torch.rand(x.shape, device="cuda", generator=g)
        x = torch.where(m < 0.02, torch.zeros_like(x), x)
        x = torch.where((m >= 0.02) & (m < 0.04), -torch.zeros_like(x), x)
    pos = torch.randint(0, P, (B,), device="cuda", generator=g).to(pos_dtype)
    return x, pos


def _bits_equal(test, a, b, tag):
    test.assertEqual(tuple(a.shape), tuple(b.shape), tag)
    va = a.contiguous().view(torch.uint8)
    vb = b.contiguous().view(torch.uint8)
    bad = int((va != vb).sum())
    test.assertEqual(bad, 0, f"{tag}: {bad} bytes differ")


def _cuda_rope(x, freqs, pos, norm, inverse, out=None):
    from tnd.kernels.v4_decode_fused import _real_freqs
    out = torch.empty_like(x) if out is None else out
    _ops()[0](x, out, _real_freqs(freqs), pos, EPS, norm, inverse, False)
    return out


def _triton_rope(x, freqs, pos, norm, inverse, tiled=False, out=None):
    from tnd.kernels.v4_decode_fused import heads_rope
    return heads_rope(x, freqs, pos, RD, EPS, norm=norm, inverse=inverse, tiled=tiled, out=out)


def _cuda_fp8(x, freqs, pos, inverse=True):
    from tnd.kernels.v4_decode_fused import _real_freqs
    B = x.shape[0]
    a_m = -(-B // 4) * 4
    q = torch.empty((B, x.shape[1] * HD), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.full((x.shape[1], a_m), -1, dtype=torch.int32, device=x.device)   # pad words must be written
    _ops()[1](x, q, s, _real_freqs(freqs), pos, inverse, False)
    return q, s


def _triton_fp8(x, freqs, pos, tiled, inverse=True):
    from tnd.kernels.v4_decode_fused import heads_rope_fp8_dg
    q, st = heads_rope_fp8_dg(x, freqs, pos, RD, inverse=inverse, tiled=tiled)
    return q, st.t()                      # [H, B] view of the [H, a_m] store


@unittest.skipUnless(GPU and _ops() is not None, "needs CUDA, Triton and the v4_heads_* ops")
class NormRopeSameBitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freqs = _freqs()

    def _same(self, x, pos, tag):
        for mode, (norm, inv) in MODES.items():
            ref = _triton_rope(x, self.freqs, pos, norm, inv, tiled=False)
            _bits_equal(self, _cuda_rope(x, self.freqs, pos, norm, inv), ref, f"{tag} {mode}")

    def test_every_row_count(self):
        for B in ROWS:
            with self.subTest(B=B):
                x, pos = _data(B, seed=B)
                self._same(x, pos, f"B={B}")

    def test_wide_range_and_exact_zeros(self):
        x, pos = _data(4096, seed=7, wide=True)
        self._same(x, pos, "wide")
        x, pos = _data(4096, seed=8, zeros=True)
        self._same(x, pos, "zeros")
        z = torch.zeros(8, H, HD, device="cuda", dtype=torch.bfloat16)     # a padded graph row
        self._same(z, torch.arange(8, device="cuda"), "all-zero rows")

    def test_int32_and_edge_positions(self):
        x, pos = _data(512, seed=3, pos_dtype=torch.int32)
        self._same(x, pos, "int32")
        for p in (0, P - 1):
            self._same(x, torch.full((512,), p, device="cuda"), f"pos {p}")

    def test_row_strided_views(self):
        # under TP the query is written into the first H heads of a 2H-head buffer and the
        # attention output read from one
        x, pos = _data(256, seed=11)
        wide_in = torch.randn(256, 2 * H, HD, device="cuda").to(torch.bfloat16)
        wide_in[:, :H] = x
        for norm, inv in MODES.values():
            ref = _triton_rope(x, self.freqs, pos, norm, inv, tiled=False)
            out = torch.zeros(256, 2 * H, HD, device="cuda", dtype=torch.bfloat16)
            _cuda_rope(wide_in[:, :H], self.freqs, pos, norm, inv, out=out[:, :H])
            _bits_equal(self, out[:, :H], ref, f"strided norm={norm} inv={inv}")
            self.assertEqual(int(out[:, H:].float().abs().sum()), 0, "wrote past the view")

    def test_heads_rope_routes_to_cuda_and_matches(self):
        from tnd.kernels.v4_decode_fused import heads_rope
        x, pos = _data(128, seed=5)
        got = heads_rope(x, self.freqs, pos, RD, EPS, norm=True)          # tiled=None: the route
        _bits_equal(self, got, _triton_rope(x, self.freqs, pos, True, False, tiled=True), "route vs tiled")

    def test_inside_a_cuda_graph(self):
        x, pos = _data(128, seed=9)
        ref = _triton_rope(x, self.freqs, pos, True, False, tiled=False)
        out = torch.empty_like(x)
        from tnd.kernels.v4_decode_fused import _real_freqs
        fr = _real_freqs(self.freqs)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            _ops()[0](x, out, fr, pos, EPS, True, False, True)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        out.zero_()
        with torch.cuda.graph(g):
            _ops()[0](x, out, fr, pos, EPS, True, False, True)              # pdl on: a programmatic edge
        g.replay()
        torch.cuda.synchronize()
        _bits_equal(self, out, ref, "graph")
        x2, pos2 = _data(128, seed=10)
        x.copy_(x2)
        pos.copy_(pos2)
        g.replay()
        torch.cuda.synchronize()
        _bits_equal(self, out, _triton_rope(x2, self.freqs, pos2, True, False, tiled=False), "graph replay 2")


@unittest.skipUnless(GPU and _ops() is not None, "needs CUDA, Triton and the v4_heads_* ops")
class CalibrationTest(unittest.TestCase):
    def test_calibration_installs_a_table_per_op(self):
        from tnd.kernels import route_table as rt
        from tnd.kernels import v4_decode_fused as f
        try:
            got = f.calibrate_heads(H, HD, RD, "cuda", rows=(4, 128))
            for op in (f.HEADS_OP_NORM, f.HEADS_OP_PLAIN, f.HEADS_OP_FP8):
                self.assertEqual({r for r, _ in rt.table(op)}, {4, 128}, op)
                self.assertEqual(set(got[op][128]), {"cuda", "triton"}, op)
                print(f"\n{op}: {rt.describe(op)}")
        finally:
            rt.clear()


@unittest.skipUnless(GPU and _ops() is not None, "needs CUDA, Triton and the v4_heads_* ops")
class RopeFp8SameBytesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freqs = _freqs()

    def _same(self, x, pos, tag):
        B = x.shape[0]
        q, s = _cuda_fp8(x, self.freqs, pos)
        for tiled in (False, True):
            if tiled and B < 8:
                continue
            rq, rs = _triton_fp8(x, self.freqs, pos, tiled)
            _bits_equal(self, q, rq, f"{tag} q tiled={tiled}")
            _bits_equal(self, s[:, :B], rs[:, :B], f"{tag} scales tiled={tiled}")
        a_m = s.shape[1]
        if a_m > B:
            self.assertEqual(int(s[:, B:].abs().sum()), 0, f"{tag}: pad words not zero")

    def test_every_row_count(self):
        for B in ROWS:
            with self.subTest(B=B):
                x, pos = _data(B, seed=100 + B)
                self._same(x, pos, f"B={B}")

    def test_wide_range_and_zeros(self):
        x, pos = _data(2048, seed=12, wide=True)
        self._same(x, pos, "wide")
        x, pos = _data(2048, seed=13, zeros=True)
        self._same(x, pos, "zeros")

    def test_int32_and_edge_positions(self):
        x, pos = _data(64, seed=14, pos_dtype=torch.int32)
        self._same(x, pos, "int32")
        for p in (0, P - 1):
            self._same(x, torch.full((64,), p, device="cuda"), f"pos {p}")

    def test_route_returns_the_deepgemm_layout(self):
        from tnd.kernels.v4_decode_fused import heads_rope_fp8_dg
        x, pos = _data(6, seed=15)
        q, s = heads_rope_fp8_dg(x, self.freqs, pos, RD, inverse=True)       # the route
        rq, rs = heads_rope_fp8_dg(x, self.freqs, pos, RD, inverse=True, tiled=False)
        _bits_equal(self, q, rq, "route q")
        self.assertEqual(s.shape, rs.shape)
        self.assertEqual(s.stride(), rs.stride())
        _bits_equal(self, s, rs, "route scales")


if __name__ == "__main__":
    unittest.main()
