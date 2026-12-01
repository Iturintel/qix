"""The lightning indexer's selection is a function of the scores, not of the
batch or the padding: equal scores go to the lower entry index
(`tnd.dsa_index.topk_low_index`), at every selection site.

WHAT WAS WRONG. Every selection used ``torch.topk``, which breaks ties in an
order that depends on the width of the tensor. Indexer scores tie often: a
score is a weighted sum of ReLUs, so an entry that every head scores negative
is exactly 0.0. The decode step pads a sequence's entries to the batch's
largest count (`V4PagedCompressor.plan`, dynamic branch), so a sequence's
selection under ties depended on its batch-mates. A captured step pads to its
context bucket, and there the MTP chain picked different entries at width 12
and width 64 (found 2026-09-28, `tests/test_v4_select_verify.py`). One rule
now holds at all three sites: the decode selector (`select_blocks_decode`),
the prefill reference (`select_blocks`) and the fused prefill kernel
(`kernels.v4_index_prefill.index_select_prefill`, CUDA only; checked against
`select_blocks` by `tests/test_v4_index_prefill_fused.py`). So a chunked
prefill still selects what a one-shot prefill selects
(`test_v4_indexer_paged.SuffixPrefillScoresPrefixTest`).
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

from test_v4_cuda_graph_safety import forbid_host_reads, forbid_host_scalar_writes  # noqa: E402
from tnd.dsa_index import select_blocks, select_blocks_decode, topk_low_index  # noqa: E402


class TopkLowIndexTest(unittest.TestCase):

    def test_ties_go_to_the_lower_index(self):
        s = torch.tensor([[0.0, 0.5, 0.0, 0.0, 0.5, -1.0]])
        v, i = topk_low_index(s, 3)
        self.assertEqual([[1, 4, 0]], i.tolist())
        self.assertEqual([[0.5, 0.5, 0.0]], v.tolist())

    def test_padding_does_not_change_the_answer(self):
        torch.manual_seed(5)
        s = torch.randn(4, 12).relu()                 # many exact zeros
        pad = torch.cat([s, torch.full((4, 52), float("-inf"))], dim=1)
        for k in (2, 5, 12):
            self.assertEqual(topk_low_index(s, k)[1].tolist(), topk_low_index(pad, k)[1].tolist())

    def test_negative_zero_is_zero(self):
        s = torch.tensor([[-0.0, 0.0, -0.0]])
        self.assertEqual([[0, 1]], topk_low_index(s, 2)[1].tolist())

    def test_order_matches_topk_without_ties(self):
        torch.manual_seed(6)
        s = torch.randn(8, 100) * 10                  # negatives, positives, no ties
        s[0, :3] = torch.tensor([float("-inf"), -1e30, 1e30])
        want_v, want_i = s.topk(20, dim=-1)
        v, i = topk_low_index(s, 20)
        self.assertTrue(torch.equal(want_i, i))
        self.assertTrue(torch.equal(want_v, v))

    def test_no_host_read(self):
        with forbid_host_reads(), forbid_host_scalar_writes():
            topk_low_index(torch.randn(3, 40), 7)


class OneRuleAtEverySiteTest(unittest.TestCase):

    def test_the_decode_selection_does_not_depend_on_a_batch_mate(self):
        # A row with ties, alone (width 12) and next to a longer sequence
        # (width 40): the same entries.
        torch.manual_seed(8)
        s = torch.randn(1, 12).relu()
        alone = select_blocks_decode(s, torch.ones(1, 12, dtype=torch.bool), 4)
        wide = torch.cat([s, torch.zeros(1, 28)], dim=1)
        mate = torch.randn(1, 40)
        valid = torch.zeros(2, 40, dtype=torch.bool)
        valid[0, :12] = True
        valid[1] = True
        batched = select_blocks_decode(torch.cat([wide, mate]), valid, 4)
        self.assertEqual(sorted(alone[0].tolist()), sorted(batched[0].tolist()))

    def test_prefill_and_decode_select_alike_under_ties(self):
        # The last query of a prefill sees every entry, as decode does.
        torch.manual_seed(9)
        n, ratio = 12, 4
        s = torch.randn(1, 1, n).relu()
        pre = select_blocks(s, 4, ratio, prefill=True, q_offset=n * ratio - 1)
        dec = select_blocks_decode(s[:, 0], torch.ones(1, n, dtype=torch.bool), 4)
        self.assertEqual(sorted(pre[0, 0].tolist()), sorted(dec[0].tolist()))

    def test_the_prefill_sentinel_holds(self):
        # Fewer visible entries than k: the rest are -1, not low indices.
        s = torch.zeros(1, 1, 8)
        sel = select_blocks(s, 4, 4, prefill=True, q_offset=7)       # (7+1)//4 = 2 visible
        self.assertEqual([0, 1, -1, -1], sel[0, 0].tolist())
    # The fused prefill kernel (CUDA) against `select_blocks`:
    # tests/test_v4_index_prefill_fused.py, which runs on the GPU.


if __name__ == "__main__":
    unittest.main()
