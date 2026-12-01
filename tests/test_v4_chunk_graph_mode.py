"""The capturable form of chunk 2+ equals the eager chunk road.

`V4LayerStack.prefill_paged(p_dev=..., ctx_bucket=...)` is what
`V4ForCausalLM._ChunkGraphs` records: the chunk's start is a 0-d device tensor,
every table is ``ctx_bucket // ratio`` wide, and ``start_pos`` is only a
representative start for the Python-side shapes. A replay at any other start
must give what the eager road gives at that start.

Pinned on the CPU twin (toy V4: block 128, window 8, CSA ratio 4 with
index_topk 2, HCA ratio 128):
  * a 512-token prompt as an eager first chunk [0, 256) and a CAPTURE-FORM
    second chunk [256, 512) whose representative start is 128, not 256, gives
    the last logits and every arena the eager chunk road gives -- so nothing
    positional came from ``start_pos``;
  * the capture form makes no device->host read and no Python-scalar
    index-put (an unpinned host copy a capture refuses);
  * an unaligned start or length is refused (those stay eager);
  * a chunk that starts at one block (128, the first chunk after a
    prefix-cache hit) replays through the runner and equals the eager road,
    with the capture's representative start (768) far from the real one
    (P1c). Before, `bucket_for`
    replayed only starts of at least one chunk (``rows``);
  * with the fused compressor feed (``TND_V4_FEED_FUSED=1``, its Triton launch
    stood in for by the torch twin) a chunk that starts mid-block, at 130,
    replays through the runner and equals the eager road. Without the fused
    feed on every arena, the same chunk stays eager.
"""
from __future__ import annotations

import contextlib
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

import test_v4_chunk_prefill_road as road  # noqa: E402
from test_v4_chunk_road_host_reads import _READS  # noqa: E402
from test_v4_cuda_graph_safety import forbid_host_scalar_writes  # noqa: E402

BS = road.BS
N = 512                                   # four blocks
CTX = 1024                                # the captured bucket: eight blocks wide
BLOCKS = [1, 2, 3, 4]
TRASH = 7                                 # pads the block row out to the bucket


def _row():
    return torch.tensor(BLOCKS + [TRASH] * (CTX // BS - len(BLOCKS)))


def _slots(lo, hi):
    pos = torch.arange(lo, hi)
    return _row()[pos // BS] * BS + pos % BS


def _first_chunk(tokens):
    m = road._model()
    road._forward(m, tokens[:256], 0, n_total=N)                     # builds the arenas
    return m


def _eager_second(m, tokens):
    with torch.no_grad():
        return m.stack.prefill_paged(torch.tensor([tokens[256:N]]), m._win, _row(),
                                     _slots(256, N), comps=m._comps, start_pos=256)[0, -1]


def _captured_second(m, tokens, representative=128):
    with torch.no_grad():
        return m.stack.prefill_paged(torch.tensor([tokens[256:N]]), m._win, _row(),
                                     _slots(256, N), comps=m._comps,
                                     start_pos=representative,
                                     p_dev=torch.tensor(256), ctx_bucket=CTX)[0, -1]


class ChunkGraphModeTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(3)
        self.tokens = torch.randint(0, road.VOCAB, (N,)).tolist()

    def test_capture_form_equals_the_eager_road(self):
        a = _first_chunk(self.tokens)
        want = _eager_second(a, self.tokens)
        b = _first_chunk(self.tokens)
        got = _captured_second(b, self.tokens)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        ea, eb = road._arenas(a, N), road._arenas(b, N)
        for k in ea:
            torch.testing.assert_close(eb[k], ea[k], rtol=1e-4, atol=1e-4,
                                       msg=f"arena {k} differs between the capture form and eager")

    def test_capture_form_makes_no_host_read(self):
        m = _first_chunk(self.tokens)
        saved = {n: getattr(torch.Tensor, n) for n in _READS}
        hits = []

        def boom(name):
            def f(self, *a, **k):
                hits.append(name)
                return saved[name](self, *a, **k)
            return f
        # the grouped MXFP4 GEMM's CPU fallback loops over experts with host
        # reads; on CUDA it is one launch with none (as test_v4_cuda_graph_safety)
        import tnd.kernels.v4_grouped_moe as gm
        real = gm.grouped_mxfp4_gemm

        def exempt(*a, **k):
            for n, fn in saved.items():
                setattr(torch.Tensor, n, fn)
            try:
                return real(*a, **k)
            finally:
                for n in _READS:
                    setattr(torch.Tensor, n, boom(n))
        gm.grouped_mxfp4_gemm = exempt
        for n in _READS:
            setattr(torch.Tensor, n, boom(n))
        try:
            # and no `x[tensor_idx] = <python scalar>`: an unpinned host copy a
            # capture refuses, which the CPU allows silently
            with forbid_host_scalar_writes():
                _captured_second(m, self.tokens)
        finally:
            gm.grouped_mxfp4_gemm = real
            for n, fn in saved.items():
                setattr(torch.Tensor, n, fn)
        self.assertEqual(hits, [], f"host reads in the capture form: {hits[:10]}")

    def test_unaligned_chunk_is_refused(self):
        m = _first_chunk(self.tokens)
        with self.assertRaises(ValueError):
            with torch.no_grad():
                m.stack.prefill_paged(torch.tensor([self.tokens[256:500]]), m._win, _row(),
                                      _slots(256, 500), comps=m._comps, start_pos=256,
                                      p_dev=torch.tensor(256), ctx_bucket=CTX)


class ChunkAtTheWindowTest(unittest.TestCase):
    """P1c: `_ChunkGraphs.bucket_for` takes a start at or past the sliding
    window, not at or past ``rows``."""

    def test_bucket_for_takes_a_start_of_one_block(self):
        from tnd.models.deepseek_v4_runner import _ChunkGraphs
        # V4-Flash serving: 2,048-row chunks, 128-token blocks, window 128
        cg = _ChunkGraphs(2048, [4096, 8192], 256, torch.int32, 128, window=128)
        self.assertEqual(4096, cg.bucket_for(128, 2048))
        self.assertEqual(4096, cg.bucket_for(256, 2048))
        self.assertEqual(4096, cg.bucket_for(2048, 2048), "ends exactly on the bucket")
        self.assertEqual(8192, cg.bucket_for(2176, 2048))
        self.assertIsNone(cg.bucket_for(192, 2048), "a mid-block start stays eager")
        self.assertIsNone(cg.bucket_for(128, 1592), "a short tail stays eager")

    def test_a_start_under_the_window_stays_eager(self):
        from tnd.models.deepseek_v4_runner import _ChunkGraphs
        # 64-token blocks make a block-aligned start under a 128-token window
        cg = _ChunkGraphs(256, [1024], 16, torch.int32, 64, window=128)
        self.assertIsNone(cg.bucket_for(64, 256))
        self.assertEqual(1024, cg.bucket_for(128, 256))

    def test_the_runner_replays_a_chunk_at_one_block_and_equals_eager(self):
        import test_v4_chunk_graphs_runner as cgr
        rows, n = 256, 384                  # chunk [128, 384) ends in the 1,024 bucket

        def run(graphs: bool):
            m = road._model()
            cgr._forward(m, self.tokens[:BS], 0)
            cg = None
            if graphs:
                window = max(b.attn.window_size for b in m.stack.blocks)
                cg = cgr._EagerChunkGraphs(rows, [CTX], cgr.COLS, cgr._bt().dtype, BS,
                                           window=window)
                for C in cg.buckets:
                    cg._capture(m, C, "cpu")
                m._chunk_graphs = cg
            out = cgr._forward(m, self.tokens[BS:n], BS)
            return m, out[-1], cg

        torch.manual_seed(6)
        self.tokens = torch.randint(0, road.VOCAB, (n,)).tolist()
        a, want, _ = run(graphs=False)
        b, got, cg = run(graphs=True)
        self.assertEqual(1, cg.replays, "the chunk at 128 ran eagerly")
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        ea, eb = road._arenas(a, n), road._arenas(b, n)
        for k in ea:
            torch.testing.assert_close(eb[k], ea[k], rtol=1e-4, atol=1e-4, msg=f"arena {k}")


@contextlib.contextmanager
def _fused_feed(calls):
    """``TND_V4_FEED_FUSED=1`` on the CPU: `feed_fused_ok` passes and the Triton
    launch is stood in for by its torch twin, finishing in the toy's fp32 (as
    `test_v4_feed_fused_kernel.FusedFeedWiringTest`)."""
    from tnd.kernels import v4_compress_prefill as cp

    def kernel(comp, layer_row, block_table, starts, lens, kv, score, ape, norm_weight, eps,
               freqs_cis, rd, rotate, fp4_block=32, fp8_round=False):
        calls.append(comp.ratio)
        cp.compressor_feed_torch(comp, layer_row, block_table, starts, lens, kv, score, ape,
                                 norm_weight, eps, freqs_cis, rd, rotate, fp4_block,
                                 dtype=torch.float32)
    with mock.patch.dict(os.environ, {"TND_V4_FEED_FUSED": "1"}), \
            mock.patch.object(cp, "feed_fused_ok", lambda *a, **k: True), \
            mock.patch.object(cp, "compressor_feed", kernel):
        yield


class ChunkStartsMidBlockTest(unittest.TestCase):
    """P1c, second half: with the fused compressor feed (``TND_V4_FEED_FUSED=1``,
    ) a ``rows``-token chunk that starts mid-block
    replays. The fused feed reads the start from the device; the capture form's
    torch feed assumes a block-aligned start, so without the fused feed on every
    arena the start stays block-aligned."""

    def _after_first_chunk(self, p):
        import test_v4_chunk_graphs_runner as cgr
        m = road._model()
        cgr._forward(m, self.tokens[:p], 0)
        return m

    def test_bucket_for_takes_a_mid_block_start(self):
        from tnd.models.deepseek_v4_runner import _ChunkGraphs
        cg = _ChunkGraphs(2048, [4096, 8192], 256, torch.int32, 128, window=128)
        cg.any_start = True
        self.assertEqual(4096, cg.bucket_for(192, 2048))
        self.assertEqual(4096, cg.bucket_for(1301, 2048))
        self.assertEqual(8192, cg.bucket_for(2049, 2048))
        self.assertIsNone(cg.bucket_for(100, 2048), "a start under the window stays eager")
        self.assertIsNone(cg.bucket_for(192, 1592), "a short tail stays eager")

    def test_any_start_needs_the_fused_feed_on_every_arena(self):
        from tnd.kernels import v4_compress_prefill as cp
        from tnd.models.deepseek_v4_runner import _ChunkGraphs
        torch.manual_seed(7)
        self.tokens = torch.randint(0, road.VOCAB, (BS,)).tolist()
        m = self._after_first_chunk(BS)
        lanes = {id(b.attn.indexer.compressor) for b in m.stack.blocks
                 if b.attn.indexer is not None}
        self.assertTrue(lanes, "the toy has no indexer lane to leave out")
        with mock.patch.dict(os.environ, {"TND_V4_FEED_FUSED": "0"}), \
                mock.patch.object(cp, "feed_fused_ok", lambda *a, **k: True):
            self.assertFalse(_ChunkGraphs.any_start_ok(m), "flag off")
        with mock.patch.dict(os.environ, {"TND_V4_FEED_FUSED": "1"}):
            self.assertFalse(_ChunkGraphs.any_start_ok(m), "CPU tensors keep the torch feed")
        with _fused_feed([]):
            self.assertTrue(_ChunkGraphs.any_start_ok(m))
            with mock.patch.object(cp, "feed_fused_ok",
                                   lambda comp, module, kv, dtype: id(module) not in lanes):
                self.assertFalse(_ChunkGraphs.any_start_ok(m),
                                 "the indexer lanes keep the torch feed")

    def _run(self, p, rows, graphs: bool, fused: bool):
        """Tokens ``[0, p)`` eager, then ``[p, p + rows)`` through the runner;
        with ``graphs`` a `_ChunkGraphs` of ``rows`` rows captured by
        `capture_all` (CPU twin: the replay is an eager run of the static
        buffers)."""
        import test_v4_chunk_graphs_runner as cgr
        m = self._after_first_chunk(p)
        cg = None
        calls = []
        with (_fused_feed(calls) if fused else contextlib.nullcontext()):
            if graphs:
                window = max(b.attn.window_size for b in m.stack.blocks)
                cg = cgr._EagerChunkGraphs(rows, [CTX], cgr.COLS, cgr._bt().dtype, BS,
                                           window=window)
                cg.capture_all(m)
                m._chunk_graphs = cg
            out = cgr._forward(m, self.tokens[p:p + rows], p)
        return m, out[-1], cg, calls

    def test_the_runner_replays_a_mid_block_chunk_and_equals_eager(self):
        p, rows = 130, 256                  # chunk [130, 386) ends in the 1,024 bucket
        torch.manual_seed(8)
        self.tokens = torch.randint(0, road.VOCAB, (p + rows,)).tolist()
        a, want, _, _ = self._run(p, rows, graphs=False, fused=False)
        b, got, cg, calls = self._run(p, rows, graphs=True, fused=True)
        self.assertTrue(cg.any_start)
        self.assertEqual(1, cg.replays, "the chunk at 130 ran eagerly")
        self.assertEqual(5, len(calls), "one fused feed per arena per layer")
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        ea, eb = road._arenas(a, p + rows), road._arenas(b, p + rows)
        for k in ea:
            torch.testing.assert_close(eb[k], ea[k], rtol=1e-4, atol=1e-4, msg=f"arena {k}")

    def test_without_the_fused_feed_a_mid_block_chunk_stays_eager(self):
        p, rows = 130, 256
        torch.manual_seed(8)
        self.tokens = torch.randint(0, road.VOCAB, (p + rows,)).tolist()
        _, want, _, _ = self._run(p, rows, graphs=False, fused=False)
        _, got, cg, _ = self._run(p, rows, graphs=True, fused=False)
        self.assertFalse(getattr(cg, "any_start", False))
        self.assertEqual(0, cg.replays, "a mid-block chunk replayed through the torch feed")
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()


class PaddedChunkReplayTest(unittest.TestCase):
    """graphs-match-work step 4: a chunk SHORTER than a chunk graph's rows replays
    that graph padded. The real row count is a device tensor the fused compressor
    feed takes as the segment length, the pads have slot -1, and the head reads row
    n - 1. The logits and every arena -- read past the chunk's end, over the rows
    the pads occupied -- must equal the eager chunk road's: pads write nothing."""

    def test_a_padded_replay_equals_the_eager_chunk(self):
        import test_v4_chunk_graphs_runner as cgr
        p, n, rows = 130, 200, 256          # [130, 330) in a 256-row graph: 56 pad rows
        torch.manual_seed(9)
        tokens = torch.randint(0, road.VOCAB, (p + rows,)).tolist()
        a = road._model()
        cgr._forward(a, tokens[:p], 0)
        want = cgr._forward(a, tokens[p:p + n], p)[-1]
        b = road._model()
        cgr._forward(b, tokens[:p], 0)
        calls = []
        with _fused_feed(calls):
            window = max(blk.attn.window_size for blk in b.stack.blocks)
            cg = cgr._EagerChunkGraphs(rows, [CTX], cgr.COLS, cgr._bt().dtype, BS, window=window)
            cg.capture_all(b)
            b._chunk_graphs = cg
            got = cgr._forward(b, tokens[p:p + n], p)[-1]
        self.assertTrue(cg.padded)
        self.assertEqual(1, cg.replays, "the 200-row chunk ran eagerly")
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        ea, eb = road._arenas(a, p + rows), road._arenas(b, p + rows)
        for k in ea:
            torch.testing.assert_close(eb[k], ea[k], rtol=1e-4, atol=1e-4, msg=f"arena {k}")
