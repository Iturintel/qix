"""The prompt selection's wide rows: two passes of the narrow selection (CPU).

`tnd.kernels.v4_index_score.topk_entries_wide` cuts a row into parts, takes each
part's top k, then the top k of the winners. It must return exactly what the torch
chain returns (`_topk_entries_chain`: ties to the lower entry, -0.0 = +0.0, entry
order, -1 where the pick is -inf). On a GPU the narrow selection is the Triton
kernel; here the chain itself stands in for it, so the test checks the cut and the
merge, which is all the wide route adds.

Before 2026-11-21 rows past 16,384 entries ran the chain on the GPU: on 1x B200 a
16,384-row chunk at 131,072 tokens of context spent 328 ms of 1,040 ms in its
``topk`` (benchmarks/bench_v4_deep_census.py).
"""
from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch")

from tnd.kernels import v4_index_score as vs  # noqa: E402


def _narrow(s, k, v, off, keep_pos_inf):
    return vs._topk_entries_chain(s, k, v, off, keep_pos_inf=keep_pos_inf)


def _scores(B, Kc, seed):
    """Scores with many exact ties, -0.0 and +0.0, as the indexer's ReLU sums give."""
    g = torch.Generator().manual_seed(seed)
    s = torch.randint(-6, 7, (B, Kc), generator=g).float() * 0.25
    s[s == 0] = torch.where(torch.rand(int((s == 0).sum()), generator=g) < 0.5,
                            torch.tensor(-0.0), torch.tensor(0.0))
    return s, g


@pytest.mark.parametrize("Kc,part,k", [(300, 64, 16), (257, 64, 16), (130, 64, 40), (64 * 4, 64, 16)])
def test_wide_route_equals_the_chain_with_ties_masks_and_arena_rows(Kc, part, k):
    """The case the change makes true: the same ids in the same places as the chain,
    with ties, both zeros, +-inf, a mask, an offset and the arena rows; a last part
    narrower than k (130 = 64 + 64 + 2 at k = 40) included."""
    s, g = _scores(5, Kc, seed=Kc + k)
    valid = torch.rand(5, Kc, generator=g) > 0.2
    valid[3] = False                                      # a row with nothing visible
    valid[4, : k // 2] = True
    valid[4, k // 2:] = False                             # fewer visible entries than k
    s[1, 3], s[1, Kc - 1], s[1, Kc // 2] = float("inf"), float("inf"), float("-inf")  # the chain spends a slot on +inf
    valid[1] = True
    flat = torch.randperm(Kc + 7, generator=g)
    want_sel, want_ent = vs._topk_entries_chain(s, k, valid, 11, flat)
    got_sel, got_ent = vs.topk_entries_wide(s, k, valid, 11, flat, part=part, narrow=_narrow)
    assert torch.equal(got_sel, want_sel)
    assert torch.equal(got_ent, want_ent)


def test_wide_route_with_no_rows_or_no_picks():
    """Boundary: zero rows, and k = 0, give empty int64 results without a launch."""
    s = torch.zeros(0, 300)
    sel, ent = vs.topk_entries_wide(s, 16, flat=torch.arange(300), part=64, narrow=_narrow)
    assert sel.shape == (0, 16) and sel.dtype == torch.int64 and ent.shape == (0, 16)
    sel, ent = vs.topk_entries_wide(torch.ones(2, 300), 0, part=64, narrow=_narrow)
    assert sel.shape == (2, 0) and ent is None


def test_wide_parts_refuses_a_row_whose_winners_would_not_fit_one_part():
    """Boundary: k = 512 fits 32 parts of 16,384 (524,288 entries); one more entry
    needs a 33rd part, whose winners would not fit one part, so that row keeps the
    chain."""
    assert vs.wide_parts(16384 + 1, 512) == 2
    assert vs.wide_parts(32 * 16384, 512) == 32
    assert vs.wide_parts(32 * 16384 + 1, 512) is None
