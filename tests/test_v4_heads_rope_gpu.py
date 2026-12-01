"""`heads_rope` on a GPU: the row-tiled kernel against the per-(row, head) kernel.

V4-Flash shapes: 64 heads x 512 dims, RoPE on the last 64, bf16. The attention
calls it two ways: the q path (per-head RMS, then RoPE) and the o path
(de-rotation, no RMS; the prompt road calls `heads_rope_tail_`, in place). The
tiled kernel must give the same bits as the old one at every row count, eager
and inside a CUDA graph, and without the norm all three equal torch's
`apply_rotary_emb`. A timing line per row count
and mode is printed, not asserted. Skips without CUDA + Triton.
"""
from __future__ import annotations

import os
import statistics
import sys
import unittest
import unittest.mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels.v4_decode_fused import HAVE_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and HAVE_TRITON
H, HD, RD, EPS = 64, 512, 64, 1e-6      # V4-Flash n_heads, head_dim, rope_head_dim, eps
P = 65536                                # rope table rows; positions are drawn below P
ROWS = (1, 63, 64, 1023, 1024, 2048, 8192)
TIMING_ROWS = (1, 64, 128, 256, 512, 1023, 1024, 2048, 8192)
# (norm, inverse): q path, o path, and the two combinations no caller uses
MODES = {"q": (True, False), "o": (False, True), "norm+inverse": (True, True),
         "rope only": (False, False)}
WARMUP, ITERS = 3, 20


def _freqs():
    from tnd.models.deepseek_v4_attention import precompute_freqs_cis
    # the sliding-window layers' table: no YaRN, base 10,000
    return precompute_freqs_cis(RD, P, 0, 10000.0).cuda()


def _data(B, seed, heads=H, pos_dtype=torch.int64):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(B, heads, HD, device="cuda", generator=g) * 2).to(torch.bfloat16)
    pos = torch.randint(0, P, (B,), device="cuda", generator=g).to(pos_dtype)
    return x, pos


def _rope(x, freqs, pos, mode, tiled):
    from tnd.kernels.v4_decode_fused import heads_rope
    norm, inverse = MODES[mode]
    return heads_rope(x, freqs, pos, RD, EPS, norm=norm, inverse=inverse, tiled=tiled)


def _assert_near(test, t, r, tag, x=None):
    """The same bits. Both kernels spell the rotation's fused multiply-adds out
    (`_rope_pairs_ref`); before that, Triton contracted the tiled kernel's
    `re * cos - im * sin` differently and ~1e-5 of the lanes were 2 ulps off.
    ``x`` is unused (kept for the callers)."""
    test.assertEqual(t.shape, r.shape, tag)
    bad = int((t.view(torch.int16) != r.view(torch.int16)).sum())
    test.assertEqual(bad, 0, f"{tag}: {bad} lanes differ in their bits")


def _torch_ref(x, freqs, pos, inverse):
    """`apply_rotary_emb` on the last RD dims, the rest passed through (no norm)."""
    from tnd.models.deepseek_v4_attention import apply_rotary_emb
    tail = apply_rotary_emb(x[..., -RD:].unsqueeze(1), freqs[pos].unsqueeze(1), inverse=inverse)
    return torch.cat([x[..., :-RD], tail.squeeze(1)], -1)


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class SameBitsAsTorchTest(unittest.TestCase):
    """Without the norm, the per-row, tiled and in-place tail kernels give
    `apply_rotary_emb`'s bits (torch's complex multiply)."""

    def test_every_kernel_equals_apply_rotary_emb(self):
        from tnd.kernels.v4_decode_fused import heads_rope, heads_rope_tail_
        freqs = _freqs()
        for B in (1, 64, 2048, 8192):
            x, pos = _data(B, seed=B + 20)
            for inv in (False, True):
                ref = _torch_ref(x, freqs, pos, inv)
                for tiled in (False, True):
                    _assert_near(self, heads_rope(x, freqs, pos, RD, EPS, inverse=inv, tiled=tiled),
                                 ref, f"B={B} inv={inv} tiled={tiled}")
                y = x.clone()
                self.assertIs(heads_rope_tail_(y, freqs, pos, RD, inverse=inv), y)
                # the passed-through lanes keep their bits (-0 stays -0)
                _assert_near(self, y, torch.cat([x[..., :-RD], ref[..., -RD:]], -1),
                             f"B={B} inv={inv} tail_")
                self.assertTrue(torch.equal(y, ref), f"B={B} inv={inv} tail_ values")

    def test_tail_on_a_row_strided_view_and_odd_heads(self):
        from tnd.kernels.v4_decode_fused import heads_rope_tail_
        freqs = _freqs()
        x, pos = _data(1024, seed=31)
        wide = torch.zeros(1024, 2 * H, HD, device="cuda", dtype=torch.bfloat16)
        wide[:, :H] = x
        heads_rope_tail_(wide[:, :H], freqs, pos, RD, inverse=True)
        self.assertTrue(torch.equal(wide[:, :H], _torch_ref(x, freqs, pos, True)))
        self.assertEqual(int(wide[:, H:].abs().sum()), 0, "wrote past the view")
        for heads in (6, 8, 48):       # 6: the power-of-two tile masks two heads
            x, pos = _data(256, seed=heads, heads=heads)
            y = heads_rope_tail_(x.clone(), freqs, pos, RD, inverse=True)
            self.assertTrue(torch.equal(y, _torch_ref(x, freqs, pos, True)), f"heads={heads}")


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class TiledEqualsRowKernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freqs = _freqs()

    def _same(self, x, pos, tag):
        x0 = x.clone()
        for mode in MODES:
            r = _rope(x, self.freqs, pos, mode, tiled=False)
            t = _rope(x, self.freqs, pos, mode, tiled=True)
            _assert_near(self, t, r, f"{tag} mode={mode}", x)
        self.assertTrue(torch.equal(x, x0), f"{tag}: the input was written")

    def test_every_row_count(self):
        for B in ROWS:
            with self.subTest(B=B):
                x, pos = _data(B, seed=B)
                self._same(x, pos, f"B={B}")

    def test_head_counts_off_the_16_head_tile(self):
        # 4, 8, 12 heads take 4 heads per program; 48 takes 16
        for heads in (4, 8, 12, 48):
            with self.subTest(heads=heads):
                x, pos = _data(1024, seed=heads, heads=heads)
                self._same(x, pos, f"heads={heads}")

    def test_int32_and_edge_positions(self):
        x, pos = _data(2048, seed=3, pos_dtype=torch.int32)
        self._same(x, pos, "int32 positions")
        for p in (0, P - 1):
            self._same(x, torch.full((2048,), p, device="cuda"), f"all rows at {p}")

    def test_wide_dynamic_range(self):
        # Each element scaled by 2^-8 .. 2^8. The RMS sum then rounds more in
        # fp32, so a different summation order would change the bf16 scale of
        # more heads. The scale is a power of two, so x stays exact in bf16.
        x, pos = _data(8192, seed=4)
        scale = torch.exp2(torch.randint(-8, 9, x.shape, device="cuda").float())
        self._same((x.float() * scale).to(torch.bfloat16), pos, "wide range")

    def test_non_contiguous_and_unaligned_inputs(self):
        x, pos = _data(2048, seed=5)
        wide = torch.zeros(2048, H, 2 * HD, device="cuda", dtype=torch.bfloat16)
        wide[..., :HD] = x
        self._same(wide[..., :HD], pos, "non-contiguous view")
        # contiguous, but 2 bytes past a 16-byte boundary: Triton compiles both
        # kernels without the alignment hint
        buf = torch.empty(x.numel() + 1, device="cuda", dtype=torch.bfloat16)
        odd = buf[1:].view(x.shape)
        odd.copy_(x)
        self.assertNotEqual(odd.data_ptr() % 16, 0)
        self._same(odd, pos, "unaligned")


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class TiledGraphTest(unittest.TestCase):
    """The q and o calls of one layer captured in a CUDA graph with the tiled
    kernel selected by row count: replay equals eager on the captured inputs and
    on new inputs copied into the same buffers."""

    def test_capture_replay_equals_eager(self):
        freqs = _freqs()
        for B in (2048, 8192):
            with self.subTest(B=B):
                x, pos = _data(B, seed=B + 1)
                sx, spos = x.clone(), pos.clone()
                eager = [_rope(sx, freqs, spos, m, tiled=None) for m in ("q", "o")]
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        for m in ("q", "o"):
                            _rope(sx, freqs, spos, m, tiled=None)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = [_rope(sx, freqs, spos, m, tiled=None) for m in ("q", "o")]
                g.replay()
                torch.cuda.synchronize()
                for m, a, b in zip(("q", "o"), out, eager):
                    self.assertTrue(torch.equal(a, b), f"B={B} {m}: replay differs from eager")
                x2, pos2 = _data(B, seed=B + 2)
                sx.copy_(x2)
                spos.copy_(pos2)
                g.replay()
                torch.cuda.synchronize()
                for m, a in zip(("q", "o"), out):
                    self.assertTrue(torch.equal(a, _rope(x2, freqs, pos2, m, tiled=True)),
                                    f"B={B} {m}: replay on new inputs differs from eager")
                    _assert_near(self, a, _rope(x2, freqs, pos2, m, tiled=False),
                                 f"B={B} {m}: replay vs the per-(row, head) kernel", x2)


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class HeadsRopeTimingTest(unittest.TestCase):
    """Median of ITERS calls, each timed with its own CUDA events, after WARMUP
    calls. A `torch.cuda._sleep` ahead of the timed calls keeps the GPU busy
    while the host queues them, so small row counts time the kernel, not the
    launch. ``bytes`` counts the input read and the output written."""

    def _median_ms(self, fn):
        for _ in range(WARMUP):
            fn()
        torch.cuda.synchronize()
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(ITERS)]
        if hasattr(torch.cuda, "_sleep"):
            torch.cuda._sleep(50_000_000)
        for a, b in ev:
            a.record()
            fn()
            b.record()
        torch.cuda.synchronize()
        return statistics.median(a.elapsed_time(b) for a, b in ev)

    def test_print_timing(self):
        freqs = _freqs()
        for B in TIMING_ROWS:
            x, pos = _data(B, seed=B + 9)
            nbytes = 2 * x.numel() * x.element_size()
            for mode in ("q", "o"):
                old = self._median_ms(lambda: _rope(x, freqs, pos, mode, tiled=False))
                new = self._median_ms(lambda: _rope(x, freqs, pos, mode, tiled=True))
                tail = ""
                if mode == "o":
                    from tnd.kernels.v4_decode_fused import heads_rope_tail_
                    y = x.clone()
                    t = self._median_ms(lambda: heads_rope_tail_(y, freqs, pos, RD, inverse=True))
                    tail = f" tail_inplace_ms={t:.4f}"
                print(f"[heads-rope] rows={B} mode={mode} old_ms={old:.4f} tiled_ms={new:.4f} "
                      f"bytes={nbytes} GB/s={nbytes / new / 1e6:.0f} "
                      f"old_GB/s={nbytes / old / 1e6:.0f}{tail}", flush=True)
                _assert_near(self, _rope(x, freqs, pos, mode, tiled=True),
                             _rope(x, freqs, pos, mode, tiled=False), f"rows={B} mode={mode}", x)


if __name__ == "__main__":
    unittest.main()
