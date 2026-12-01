"""The decode-path indexer scores in batch chunks under an allocation cap.

WHY. Chunk 2+ of a chunked prefill runs as a decode step with one row per
token (`deepseek_v4_stack.py:440`), so a 2,048-token chunk is a 2,048-row
batch. The decode path called `index_scores` on the whole batch, bypassing the
`max_score_elems` chunker `build_dsa_index` already has. At 60k context that is
~24 GB of fp32 per CSA layer: a slowdown on a B300, an out-of-memory anywhere
smaller. Phase 1a of.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from tnd.dsa_index import (index_scores, select_blocks_decode,  # noqa: E402
                           select_blocks_decode_chunked)


def _case(B, Kc, H=4, di=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, 1, H, di, generator=g).to(torch.bfloat16)
    kv = torch.randn(B, Kc, di, generator=g).to(torch.bfloat16)
    hw = torch.rand(B, 1, H, generator=g)
    # ragged validity, like a padded plan: row b has (b % Kc) + 1 live entries
    valid = torch.arange(Kc).unsqueeze(0) < ((torch.arange(B) % Kc) + 1).unsqueeze(1)
    return q, kv, hw, valid


class ChunkedDecodeSelectTest(unittest.TestCase):

    def test_chunked_equals_unchunked_bit_for_bit(self):
        """The top-k is per row and k is shared, so chunking over B is exact."""
        q, kv, hw, valid = _case(B=37, Kc=50)
        ref = select_blocks_decode(index_scores(q.float(), kv.float(), hw)[:, 0], valid, 16)
        # cap chosen so the batch MUST split: per_row = H*Kc = 200; 37*200 > 1000
        got = select_blocks_decode_chunked(q, kv, hw, valid, 16, max_score_elems=1000)
        self.assertTrue(torch.equal(ref, got))

    def test_small_batch_takes_the_single_call(self):
        q, kv, hw, valid = _case(B=4, Kc=10)
        ref = select_blocks_decode(index_scores(q.float(), kv.float(), hw)[:, 0], valid, 8)
        got = select_blocks_decode_chunked(q, kv, hw, valid, 8)   # default cap, no split
        self.assertTrue(torch.equal(ref, got))

    def test_never_scores_more_than_the_cap_at_once(self):
        """Pin the invariant the guard exists for: no single `index_scores`
        call sees more than max_score_elems head-entry products."""
        import tnd.dsa_index as D
        q, kv, hw, valid = _case(B=64, Kc=30, H=4)
        seen = []
        real = D.index_scores

        def spy(qq, kk, ww):
            seen.append(qq.shape[0] * qq.shape[2] * kk.shape[1])
            return real(qq, kk, ww)

        D.index_scores = spy
        try:
            D.select_blocks_decode_chunked(q, kv, hw, valid, 8, max_score_elems=1000)
        finally:
            D.index_scores = real
        self.assertTrue(seen, "the spy never ran")
        self.assertTrue(all(n <= 1000 for n in seen), seen)
        self.assertGreater(len(seen), 1, "the batch should have been split")

    def test_an_uneven_tail_chunk_is_handled(self):
        """B not a multiple of the chunk size leaves a short last chunk."""
        q, kv, hw, valid = _case(B=23, Kc=40, H=2)
        ref = select_blocks_decode(index_scores(q.float(), kv.float(), hw)[:, 0], valid, 5)
        got = select_blocks_decode_chunked(q, kv, hw, valid, 5, max_score_elems=400)  # 5 rows/chunk
        self.assertTrue(torch.equal(ref, got))


if __name__ == "__main__":
    unittest.main()
