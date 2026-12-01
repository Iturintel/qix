"""DeepSeek-V4.1's decode window table in one launch ( D2b)
`window_read_torch` is the chain `V41PagedRunner._attention_decode` ran (store read,
dequantisation, validity, cat with the new row), bit for bit; the decode road takes
the kernel on CUDA (`TND_V41_WINDOW_READ_FUSED`) and the chain elsewhere.

    python3 -m pytest tests/test_deepseek_v41_window_read.py -v
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels.v41_window_triton import window_read, window_read_fused, window_read_torch  # noqa: E402
from tnd.models.deepseek_v41_window import GROUP, dequant_window, quant_window  # noqa: E402

D = 512


def _store(n, seed, device="cpu"):
    """A window store's layer: fp8 values and e8m0 scales of random bf16 rows, rows of
    every magnitude (the scale bytes cover the range) and some all-zero rows."""
    g = torch.Generator().manual_seed(seed)
    rows = torch.randn(n, D, generator=g) * torch.logspace(-6, 4, n, base=2).view(n, 1)
    rows[::7] = 0
    rows = rows.to(torch.bfloat16).to(device)
    q, b = quant_window(rows)
    return q, b


def _chain(vals, scales, slots, valid, kv_new):
    idx = slots.clamp(min=0)
    v = vals.view(torch.uint8)[idx].view(torch.float8_e4m3fn)
    kv = dequant_window(v, scales[idx])
    return torch.cat([kv * valid.unsqueeze(-1).to(kv.dtype), kv_new.to(kv.dtype)], dim=1)


def _case(B, win, n, seed, device="cpu", S=1):
    g = torch.Generator().manual_seed(seed + 1)
    slots = torch.randint(-1, n, (B, win - 1), generator=g)
    valid = (slots >= 0) & (torch.rand(B, win - 1, generator=g) > 0.2)
    kv_new = (torch.randn(B, S, D, generator=g) * 3).to(torch.bfloat16)
    return slots.to(device), valid.to(device), kv_new.to(device)


class TwinIsTheChain(unittest.TestCase):
    def test_bit_equal_at_every_shape(self):
        vals, scales = _store(300, 1)
        for B, win in ((1, 2), (4, 128), (8, 512), (33, 64)):
            with self.subTest(B=B, win=win):
                slots, valid, kv_new = _case(B, win, 300, B * 1000 + win)
                got = window_read_torch(vals, scales, slots, valid, kv_new)
                want = _chain(vals, scales, slots, valid, kv_new)
                self.assertEqual(got.dtype, torch.bfloat16)
                self.assertEqual(tuple(got.shape), (B, win, D))
                self.assertTrue(torch.equal(got, want))
                # the new row is the last position, verbatim
                self.assertTrue(torch.equal(got[:, -1], kv_new[:, 0]))
                # invalid positions are zero, valid ones the dequantised store row
                prev = got[:, :-1]
                self.assertTrue(torch.equal(prev[~valid], torch.zeros_like(prev[~valid])))

    def test_the_chunk_road_appends_s_rows(self):
        vals, scales = _store(300, 6)
        for S in (2, 128, 2048):
            with self.subTest(S=S):
                slots, valid, kv_new = _case(1, 128, 300, 40 + S, S=S)
                got = window_read_torch(vals, scales, slots, valid, kv_new)
                want = _chain(vals, scales, slots, valid, kv_new)
                self.assertEqual(tuple(got.shape), (1, 127 + S, D))
                self.assertTrue(torch.equal(got, want))
                self.assertTrue(torch.equal(got[:, 127:], kv_new))
                # invalid positions are zero, valid ones the dequantised store row
                prev = got[:, :127]
                self.assertTrue(torch.equal(prev[~valid], torch.zeros_like(prev[~valid])))

    def test_window_read_runs_the_twin_off_cuda(self):
        vals, scales = _store(50, 2)
        slots, valid, kv_new = _case(3, 16, 50, 5)
        self.assertTrue(torch.equal(window_read(vals, scales, slots, valid, kv_new),
                                    window_read_torch(vals, scales, slots, valid, kv_new)))

    def test_flag(self):
        x = torch.zeros(1)
        with mock.patch.dict(os.environ, {"TND_V41_WINDOW_READ_FUSED": "0"}):
            self.assertFalse(window_read_fused(x))
        with mock.patch.dict(os.environ, {"TND_V41_WINDOW_READ_FUSED": "1"}):
            self.assertFalse(window_read_fused(x), "a CPU tensor takes the chain")


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA + Triton")
class KernelMatchesTheTwin(unittest.TestCase):
    def test_bit_equal_at_every_shape(self):
        from tnd.kernels.v41_window_triton import HAVE_TRITON
        if not HAVE_TRITON:
            self.skipTest("no Triton")
        vals, scales = _store(4096, 3, "cuda")
        for B, win, S in ((1, 2, 1), (1, 128, 1), (4, 128, 1), (8, 128, 1), (64, 128, 1), (128, 128, 1),
                          (3, 512, 1), (130, 64, 1), (1, 128, 2048), (1, 128, 512), (1, 512, 1161)):
            with self.subTest(B=B, win=win, S=S):
                slots, valid, kv_new = _case(B, win, 4096, B * 7 + win + S, "cuda", S=S)
                got = window_read(vals, scales, slots, valid, kv_new)
                want = window_read_torch(vals, scales, slots, valid, kv_new)
                mism = (got != want).float().mean().item()
                print(f"[window-read] B={B} win={win} S={S}: lanes differing {mism:.2e}", flush=True)
                self.assertTrue(torch.equal(got, want))

    def test_capture_replay(self):
        from tnd.kernels.v41_window_triton import HAVE_TRITON
        if not HAVE_TRITON:
            self.skipTest("no Triton")
        vals, scales = _store(1024, 4, "cuda")
        slots, valid, kv_new = _case(8, 128, 1024, 9, "cuda")
        out = torch.empty(8, 128, D, dtype=torch.bfloat16, device="cuda")
        f = lambda: window_read(vals, scales, slots, valid, kv_new, out=out)  # noqa: E731
        f()
        want = out.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            f()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, want))


if __name__ == "__main__":
    unittest.main()
