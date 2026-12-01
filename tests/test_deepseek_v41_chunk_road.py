"""DeepSeek-V4.1's chunk road: one row of at least a window of tokens (a prompt
chunk, a prefix-cache suffix) with no host read (`V41PagedRunner._attention_chunk`).

Part of running V4.1 on V4's kernels, step D (the
prefill-bearing convoy step).

What is pinned:
1. The road is taken for such rows on the fast road, and not on the reference
   road; ``tests/test_deepseek_v41_paged.py`` already holds it bit-equal to the
   eager model (two chunks at an odd start, a prefix-cache suffix).
2. At a bucket width (the captured pass's), a chunk pass reads nothing back from
   the GPU (MoE and Engram's CPU fallbacks exempt) and decodes the same tokens as
   at the exact width.
3. The compressor's partial group crosses chunk boundaries at every offset:
   chunks cut at 0..ratio-1 modulo the ratio equal the reference road's chunks
   bit for bit, and decode the tokens one prefill decodes. (One prefill is not
   bit-equal to a chunked one on x86: a GEMM over 24 rows rounds differently from
   one over 48, on both roads, by 0.02 in the logits; box 57666528, 2026-10-25.)

    python3 -m pytest tests/test_deepseek_v41_chunk_road.py -v
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

BS = 16


def _slots(bt_row, positions):
    return torch.tensor([int(bt_row[p // BS]) * BS + p % BS for p in positions])


@unittest.skipIf(torch is None, "torch not installed")
class ChunkRoad(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_model import _pair
        _, self.args, _, self.eager = _pair()
        self.x = torch.randint(0, self.args.vocab_size, (48,), generator=torch.Generator().manual_seed(5))
        self.bt = torch.tensor([[5, 9, 2, 7, 11, 13]], dtype=torch.int32)
        self._env = mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": "fast"})
        self._env.start()

    def tearDown(self):
        self._env.stop()

    def _runner(self):
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        return V41PagedRunner(self.eager, num_blocks=24, block_size=BS)

    def _run(self, r, lo, hi, **kw):
        n = hi - lo
        return r(self.x[lo:hi], torch.arange(lo, hi), slot_mapping=_slots(self.bt[0], range(lo, hi)),
                 block_table=self.bt, query_start_loc=torch.tensor([0, n]), **kw)[-1]

    def test_the_road_is_taken_for_a_window_or_more(self):
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        calls = []
        real = V41PagedRunner._attention_chunk

        def spy(self, *a, **k):
            calls.append(a[1].shape[1])
            return real(self, *a, **k)
        with mock.patch.object(V41PagedRunner, "_attention_chunk", spy), torch.inference_mode():
            r = self._runner()
            self._run(r, 0, 20)                                  # 20 >= window 8: the road
            self._run(r, 20, 25)                                 # 5 < window: the reference road
        self.assertEqual(calls, [20] * len(self.eager.layers))
        calls.clear()
        with mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": "reference"}), \
                mock.patch.object(V41PagedRunner, "_attention_chunk", spy), torch.inference_mode():
            r = self._runner()
            self._run(r, 0, 20)
        self.assertEqual(calls, [])

    def test_bucket_width_reads_nothing_back_and_decodes_the_same_tokens(self):
        """At a bucket width the padded top-k ranks a candidate-masked entry above
        the padding; the per-row top-k breaks that tie arbitrarily. The default
        tiny model (top-4 of 4 candidate positions) ties on every query, the real
        model (top-512 of 16,384) only on equal bf16 scores; this test's model has
        top-2 of 8, as the real one is shaped."""
        from test_deepseek_v41_decode_road import _no_host_reads
        from test_deepseek_v41_model import _pair
        _, _, _, self.eager = _pair(index_topk=2, candidate_topk_blocks=4)
        with torch.inference_mode():
            r = self._runner()
            self._run(r, 0, 25)
            exact = self._run(r, 25, 45)                         # width = exact entries
            r2 = self._runner()
            self._run(r2, 0, 25)
            r2._decode_max_len = 128                             # a captured pass's bucket
            toks, sl = self.x[25:45].view(1, 20), _slots(self.bt[0], range(25, 45)).view(1, 20)
            try:
                with _no_host_reads(self.eager):
                    wide = r2._pass(toks, torch.tensor([25]), self.bt, sl)[0]
            finally:
                r2._decode_max_len = 0
        self.assertTrue(torch.equal(exact.argmax(-1), wide.argmax(-1)))
        torch.testing.assert_close(exact, wide, atol=2e-3, rtol=2e-3)

    def _chunked(self, cuts):
        r = self._runner()
        lo = 0
        for hi in list(cuts) + [48]:
            out = self._run(r, lo, hi)
            lo = hi
        return out

    def test_every_chunk_offset_equals_the_reference_road(self):
        with torch.inference_mode():
            want = self._run(self._runner(), 0, 48)
            for cuts in ((24,), (25,), (26,), (27,), (15, 31)):   # every start modulo ratio 2; three chunks
                fast = self._chunked(cuts)
                with mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": "reference"}):
                    ref = self._chunked(cuts)
                self.assertTrue(torch.equal(fast, ref), f"cuts {cuts}: {(fast - ref).abs().max()}")
                self.assertTrue(torch.equal(fast.argmax(-1), want.argmax(-1)), f"cuts {cuts}")


if __name__ == "__main__":
    unittest.main()
