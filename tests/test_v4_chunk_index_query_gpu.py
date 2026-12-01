"""The chunk road's indexer query on the GPU: `index_query_rows` against
`V4Indexer.decode_query`, the torch chain it replaces on chunk 2+.

On chunk 2+ of a chunked prefill (`V4Attention._chunk_lists`) each CSA layer built
its indexer query in plain torch: RoPE, `cat`, a 7-pass Hadamard butterfly and the
fp4 round trip, ~37 launches per layer
(row 1 of the 2026-10-14 V4 chunk copy census).
`V4Indexer.decode_query` with the rows' device positions now makes one launch,
`index_query_rows`, which reads each row's position from device memory (DEC-1 R1). A captured chunk (`_ChunkGraphs`)
has its start only as the device tensor ``p_dev``, so the position must not be a
Python int.

GPU only (CUDA + Triton). Shapes are V4-Flash's indexer: 64 heads x 128, RoPE on
the last 64 dims, q_lora_rank 1,024, and its CSA RoPE table (YaRN, theta 160,000).
Pinned:
  * zero differing elements against `decode_query` at s in {1, 127, 2048, 8192}
    rows and chunk starts in {128, 457, 8192, 30000}. This is the bar
    tests/test_v4_index_prefill_fused.py holds for the fresh prefill;
  * `decode_query` with device positions takes the kernel on a CUDA bf16 chunk
    and returns the same values as its torch chain;
  * a CUDA graph captured at one start and replayed at another start gives what
    the eager call gives at the other start. The same graph also records
    `index_query_prefill` with an int start, which stays at the capture start:
    the freeze this test exists to catch;
  * one timing line per row count, ``[chunk-index-query] s=... torch_ms=...
    fused_ms=...``. Both sides include the indexer's `wq_b` GEMM, so the line
    compares what the chunk road ran before and after.
"""
from __future__ import annotations

import os
import statistics
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

from tnd.kernels.v4_index_prefill import HAVE_TRITON  # noqa: E402

GPU = torch.cuda.is_available() and HAVE_TRITON

H, HD, RD, QR = 64, 128, 64, 1024        # V4-Flash indexer heads, head dim, rope dim; q_lora_rank
P = 40_000                               # RoPE table rows: covers start 30,000 + 8,192 rows
ROWS = (1, 127, 2048, 8192)
STARTS = (128, 457, 8192, 30000)


def _n_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Elements whose values differ (``-0.0 == 0.0``; a NaN counts as differing)."""
    return int((a != b).sum())


@unittest.skipUnless(GPU, "needs CUDA + Triton")
class ChunkIndexQueryGpuTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from tnd.models.deepseek_v4_attention import precompute_freqs_cis
        from tnd.models.deepseek_v4_compressor import FP4_BLOCK, V4Indexer
        torch.manual_seed(0)
        cls.fp4 = FP4_BLOCK
        # dense bf16 wq_b: both sides call the same module, so its GEMM is not
        # under test; the transform after it is
        cls.ix = V4Indexer(dim=64, q_lora_rank=QR, index_n_heads=H, index_head_dim=HD,
                           rope_head_dim=RD, index_topk=512, ratio=4,
                           dtype=torch.bfloat16, dense_fp8=False).cuda().eval()
        cls.freqs = precompute_freqs_cis(RD, P, 65536, 160000.0, 16.0, 32.0, 1.0).cuda()

    def _qr(self, s: int, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cuda").manual_seed(seed)
        return torch.randn(s, 1, QR, device="cuda", dtype=torch.bfloat16, generator=g)

    def _want(self, qr: torch.Tensor, start: int) -> torch.Tensor:
        """What the chunk road computed before: `decode_query` with the eager
        road's `f_tok` (`V4Attention.forward`: ``freqs_cis[start_pos:start_pos + s]``)."""
        s = qr.shape[0]
        return self.ix.decode_query(qr, self.freqs[start:start + s].unsqueeze(1))

    def _rows(self, q_raw: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        from tnd.kernels.v4_index_prefill import index_query_rows
        return index_query_rows(q_raw, self.freqs, pos, H, HD, RD, self.fp4)

    @torch.no_grad()
    def test_equals_decode_query_bit_for_bit(self):
        for s in ROWS:
            for start in STARTS:
                with self.subTest(s=s, start=start):
                    qr = self._qr(s, seed=s * 7 + start)
                    want = self._want(qr, start)
                    pos = torch.arange(s, device="cuda") + start
                    got = self._rows(self.ix.wq_b(qr).reshape(s, -1), pos).view(s, 1, H, HD)
                    self.assertEqual(got.shape, want.shape)
                    self.assertEqual(got.dtype, want.dtype)
                    n = _n_diff(got, want)
                    dq = (got.float() - want.float()).abs()
                    self.assertEqual(n, 0, f"{n} of {want.numel()} elements differ, "
                                           f"max {dq.max().item():.4g}")

    @torch.no_grad()
    def test_int32_positions_read_the_same_rows(self):
        s, start = 127, 30000
        qr = self._qr(s, seed=5)
        q_raw = self.ix.wq_b(qr).reshape(s, -1)
        p64 = torch.arange(s, device="cuda") + start
        a = self._rows(q_raw, p64)
        b = self._rows(q_raw, p64.to(torch.int32))
        self.assertEqual(_n_diff(a, b), 0)

    @torch.no_grad()
    def test_the_chunk_road_takes_the_kernel(self):
        from tnd.kernels import v4_index_prefill as K
        s, start = 2048, 8192
        qr = self._qr(s, seed=11)                                # the chunk road's [s, 1, r]
        f_tok = self.freqs[start:start + s].unsqueeze(1)
        want = self._want(qr, start)
        pos = torch.arange(s, device="cuda") + start            # `_chunk_lists`' cc["pos"]
        with mock.patch.dict(os.environ, {"TND_V4_FUSED": "1", "TND_V4_FUSED_PREFILL": "1",
                                          "TND_V4_FUSED_PREFILL_INDEX": "1"}), \
                mock.patch.object(K, "index_query_rows", wraps=K.index_query_rows) as rows:
            got = self.ix.decode_query(qr, f_tok, self.freqs, pos)
        self.assertEqual(rows.call_count, 1, "took the torch chain")
        self.assertEqual(got.shape, (s, 1, H, HD))
        self.assertEqual(_n_diff(got, want), 0)

    @torch.no_grad()
    def test_graph_replayed_at_another_start(self):
        from tnd.kernels.v4_index_prefill import index_query_prefill
        for s, a, b in ((2048, 8192, 457), (127, 128, 30000)):
            with self.subTest(s=s, capture_at=a, replay_at=b):
                qr = self._qr(s, seed=a + b)
                q_raw = self.ix.wq_b(qr).reshape(s, -1)
                p_dev = torch.tensor(a, device="cuda", dtype=torch.long)

                def body():
                    # positions as `_prefill_layers_fused` builds `pos_flat` from `p_dev`
                    pos = torch.arange(s, device="cuda") + p_dev
                    rows = self._rows(q_raw, pos)
                    frozen = index_query_prefill(q_raw.view(1, s, -1), self.freqs, a,
                                                 H, HD, RD, self.fp4)
                    return rows, frozen

                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):                  # compile + warm up off the capture
                    body(); body()
                torch.cuda.current_stream().wait_stream(side)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    rows, frozen = body()

                want_a = self._rows(q_raw, torch.arange(s, device="cuda") + a)
                want_b = self._rows(q_raw, torch.arange(s, device="cuda") + b)
                self.assertGreater(_n_diff(want_a, want_b), 0,
                                   "the two starts give the same query; the test could not "
                                   "see a frozen start")
                p_dev.fill_(b)
                g.replay()
                torch.cuda.synchronize()
                self.assertEqual(_n_diff(rows, want_b), 0, "replay did not follow p_dev")
                self.assertEqual(_n_diff(rows.view(s, 1, H, HD), self._want(qr, b)), 0,
                                 "replay differs from decode_query at the replay start")
                # the int-start form recorded in the same graph stayed at `a`
                self.assertEqual(_n_diff(frozen.reshape(s, H, HD), want_a), 0)
                p_dev.fill_(a)
                g.replay()
                torch.cuda.synchronize()
                self.assertEqual(_n_diff(rows, want_a), 0)
                del g

    @torch.no_grad()
    def test_timing(self):
        start = 8192
        for s in (2048, 8192):
            qr = self._qr(s, seed=s)
            f_tok = self.freqs[start:start + s].unsqueeze(1)
            pos = torch.arange(s, device="cuda") + start
            torch_ms = _time_ms(lambda: self.ix.decode_query(qr, f_tok))
            fused_ms = _time_ms(lambda: self._rows(self.ix.wq_b(qr).reshape(s, -1), pos))
            wq_b_ms = _time_ms(lambda: self.ix.wq_b(qr))
            print(f"\n[chunk-index-query] s={s} start={start} torch_ms={torch_ms:.3f} "
                  f"fused_ms={fused_ms:.3f} (both include wq_b_ms={wq_b_ms:.3f})")
            self.assertGreater(torch_ms, 0.0)
            self.assertGreater(fused_ms, 0.0)


def _time_ms(fn, warmup: int = 3, iters: int = 20) -> float:
    """Median GPU time of ``fn`` in ms, CUDA events around each call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        fn()
        t1.record()
        t1.synchronize()
        times.append(t0.elapsed_time(t1))
    return statistics.median(times)


if __name__ == "__main__":
    unittest.main()
