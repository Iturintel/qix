"""The decode-path indexer score that gathers by flat id: twin, selector, step.

Lever 2 of the V4 long-prompt levers. The selecting decode step used to read every planned entry into a
``[B, Kc, d]`` tensor and score it through a ``[B, 1, H, Kc]`` fp32 temporary;
`select_blocks_decode_gathered` scores straight off the arena by flat id
(`index_score_gathered`, Triton, on CUDA under ``TND_V4_INDEX_KERNEL=1``; its
torch twin `index_score_gathered_ref` everywhere else). These tests hold on
the CPU:

* the twin equals the old chain (`read_planned` + `index_scores`): scores to
  fp32 rounding, selected sets equal ignoring ties -- and `select_blocks_decode`
  breaks ties toward the lower index on both, so the sets are equal outright;
* padding (``-1`` ids, invalid entries) is never selected;
* the batch chunker (``max_score_elems``) is exact;
* the graph-safe SELECTING step with the new route on equals the eager step
  with it off, and makes no host read;
* the Triton kernel equals the twin (GPU only, skipped here).

GPU list for the node (not run here): this file on CUDA;
`tests/test_v4_index_score_kernel.py`; `tests/test_v4_select_graphs.py`'s
replay test; `benchmarks/bench_v4_fused_check.py --prompt-len 2200` with
`TND_V4_FUSED_PARTS=index TND_V4_INDEX_KERNEL=1 TND_V4_SELECT_GRAPHS=1`; and
the decode step time at B=64 for contexts 2k vs 10k.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

from tnd import dsa_index  # noqa: E402
from tnd.dsa_index import (index_score_gathered_ref, index_scores,  # noqa: E402
                           select_blocks_decode, select_blocks_decode_chunked,
                           select_blocks_decode_gathered)

CUDA = torch.cuda.is_available()


def _rig(B=5, H=4, D=32, N=96, Kc=24, seed=0):
    """Random arena, per-row entry lists with a ragged valid prefix and -1 pads."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, 1, H, D, generator=g) * 0.5
    hw = torch.rand(B, 1, H, generator=g) - 0.3                        # some negative weights
    arena = torch.randn(N, D, generator=g) * 0.5
    ids = torch.randint(0, N, (B, Kc), generator=g)
    n_valid = torch.tensor([Kc, Kc - 1, 7, 1, 0][:B])
    valid = torch.arange(Kc).unsqueeze(0) < n_valid.unsqueeze(1)
    ids = torch.where(valid, ids, torch.full_like(ids, -1))
    return q, hw, arena, ids, valid


def _old_chain(q, hw, arena, ids, valid):
    """What the decode path computed before: the B-fold gather, zeroed pads."""
    ent = arena[ids.clamp(min=0)] * valid.unsqueeze(-1).to(arena.dtype)
    return index_scores(q.float(), ent.float(), hw)[:, 0]


class TwinTest(unittest.TestCase):

    def test_twin_scores_equal_the_old_chain_on_real_entries(self):
        q, hw, arena, ids, valid = _rig()
        ref = _old_chain(q, hw, arena, ids, valid)
        got = index_score_gathered_ref(q.reshape(5, 4, 32), arena, ids, hw.reshape(5, 4))
        torch.testing.assert_close(got[valid], ref[valid], rtol=1e-3, atol=1e-5)
        self.assertTrue(torch.isinf(got[~valid]).all(), "pads score -inf")
        self.assertTrue((got[~valid] < 0).all())

    def test_selected_sets_equal_the_old_chain(self):
        q, hw, arena, ids, valid = _rig()
        old = select_blocks_decode(_old_chain(q, hw, arena, ids, valid), valid, 3)
        new = select_blocks_decode_gathered(q, arena, ids, valid, hw, 3)
        self.assertTrue(torch.equal(old, new), f"\n{old}\n{new}")
        self.assertEqual([-1, -1, -1], new[4].tolist(), "a row with no entries")
        self.assertEqual([0, -1, -1], new[3].tolist(), "a row with one entry picks it and pads")

    def test_a_pad_is_never_selected_even_when_valid_says_so(self):
        # `valid` and the ids disagree (an id of -1 under a True mask): the
        # selector forces the id to -1 before scoring, so it cannot be picked.
        q, hw, arena, ids, valid = _rig()
        bad = ids.clone()
        bad[0, 0] = -1
        sel = select_blocks_decode_gathered(q, arena, bad, valid, hw, 3)
        self.assertNotIn(0, sel[0].tolist())

    def test_the_batch_chunker_is_exact(self):
        q, hw, arena, ids, valid = _rig()
        whole = select_blocks_decode_gathered(q, arena, ids, valid, hw, 3)
        parts = select_blocks_decode_gathered(q, arena, ids, valid, hw, 3, max_score_elems=1)
        self.assertTrue(torch.equal(whole, parts))

    def test_chunked_decode_form_agrees_too(self):
        q, hw, arena, ids, valid = _rig()
        ent = arena[ids.clamp(min=0)] * valid.unsqueeze(-1).to(arena.dtype)
        old = select_blocks_decode_chunked(q, ent, hw, valid, 3)
        new = select_blocks_decode_gathered(q, arena, ids, valid, hw, 3)
        self.assertTrue(torch.equal(old, new))


class SelectingStepTest(unittest.TestCase):
    """The graph-safe selecting decode step through the new route equals the
    eager step through the old one, and makes no host read."""

    def setUp(self):
        from test_v4_select_graphs import GraphSafeSelectingStepTest
        self.rig = GraphSafeSelectingStepTest("run_both")
        self.rig.setUp()

    def test_new_route_equals_old_route_and_reads_no_host(self):
        from test_v4_select_graphs import lane_width
        with mock.patch.dict(os.environ, {"TND_V4_INDEX_KERNEL": "0"}):
            _, _, eager_old = self.rig.run_both([(300, [1, 2, 3]), (44, [4])],
                                                kmax=lane_width(384))
        with mock.patch.dict(os.environ, {"TND_V4_INDEX_KERNEL": "1"}):
            calls = []
            real = dsa_index.select_blocks_decode_gathered

            def spy(*a, **k):
                calls.append(1)
                return real(*a, **k)
            with mock.patch.object(dsa_index, "select_blocks_decode_gathered", spy):
                _, safe_new, eager_new = self.rig.run_both([(300, [1, 2, 3]), (44, [4])],
                                                           kmax=lane_width(384))
        self.assertGreater(len(calls), 0, "the new route ran")
        self.rig.assert_same(safe_new, eager_old)
        self.rig.assert_same(eager_new, eager_old)


@unittest.skipUnless(CUDA, "needs a GPU (Triton)")
class KernelTest(unittest.TestCase):

    def test_kernel_equals_the_twin(self):
        from tnd.kernels.v4_index_score import index_score_gathered
        for B, H, D, N, Kc in ((5, 4, 32, 96, 24), (64, 64, 128, 4096, 2048), (3, 64, 128, 300, 130)):
            g = torch.Generator().manual_seed(B)
            q = (torch.randn(B, H, D, generator=g) * 0.5).to(torch.bfloat16).cuda()
            arena = (torch.randn(N, D, generator=g) * 0.5).to(torch.bfloat16).cuda()
            ids = torch.randint(0, N, (B, Kc), generator=g)
            n_valid = torch.randint(0, Kc + 1, (B,), generator=g)
            valid = torch.arange(Kc).unsqueeze(0) < n_valid.unsqueeze(1)
            ids = torch.where(valid, ids, torch.full_like(ids, -1)).cuda()
            hw = (torch.rand(B, H, generator=g) - 0.3).cuda()
            ref = index_score_gathered_ref(q, arena, ids, hw)
            got = index_score_gathered(q, arena, ids, hw)
            v = valid.cuda()
            torch.testing.assert_close(got[v], ref[v], rtol=1e-3, atol=1e-3 * ref[v].abs().max().item())
            self.assertTrue(torch.isinf(got[~v]).all())
            # the same SET per row: two scores a rounding apart may trade places in
            # `topk`'s score order, and the decode route hands its ids on in entry
            # order (`topk_flat_from_keys`), so the order carries nothing
            self.assertTrue(torch.equal(select_blocks_decode(got, v, 512).sort(-1).values,
                                        select_blocks_decode(ref, v, 512).sort(-1).values))


if __name__ == "__main__":
    unittest.main()
