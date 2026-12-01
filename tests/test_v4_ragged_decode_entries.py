"""A ragged V4 step's entry table holds the decode rows' selected entries, not their whole
contexts (CPU).

`deepseek_v4_attention.compact_decode_entries`: FlashMLA gathers every entry of the step's
``flat`` table into its workspace (1 KB a bf16 entry). A decode row reads at most
``index_topk`` entries, yet its whole context was in ``flat``: 4x B300, V4-Flash, 28 decode
rows at 213k tokens beside a 16,384-row chunk added a 1,422 MiB workspace and the step ran out
of memory. The rows must attend the same entries in the
same order: ``flat2[sel2] == flat[sel]`` wherever ``sel >= 0``.

Run: ``python -m pytest tests/test_v4_ragged_decode_entries.py -q``
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "python"))

import torch  # noqa: E402

from tnd.models import deepseek_v4_attention as A  # noqa: E402


def _step(n_dec_entries, prompt_rows, n_prompt_entries, k, seed=0):
    """Decode rows first (one row each, ``n_dec_entries[i]`` entries), then one prompt
    segment; ``sel`` positions into ``flat``, ``ent_flat`` = ``flat[sel]``."""
    g = torch.Generator().manual_seed(seed)
    nd = len(n_dec_entries)
    segs = [(i, i + 1, 1000 + i) for i in range(nd)] + [(nd, nd + prompt_rows, 0)]
    n = list(n_dec_entries) + [n_prompt_entries]
    off, acc = [], 0
    for x in n:
        off.append(acc)
        acc += x
    flat = torch.randperm(10 * acc, generator=g)[:acc].long()
    T = nd + prompt_rows
    sel = torch.full((T, k), -1, dtype=torch.long)
    for r in range(nd):
        m = min(k, n[r])
        sel[r, :m] = off[r] + torch.randperm(n[r], generator=g)[:m]
    for t in range(prompt_rows):
        m = min(k, n_prompt_entries)
        sel[nd + t, :m] = off[nd] + torch.randperm(n_prompt_entries, generator=g)[:m]
    ent_flat = torch.where(sel >= 0, flat[sel.clamp(min=0)], torch.full_like(sel, -1))
    return segs, off, flat, sel, ent_flat, torch.arange(nd)


class CompactDecodeEntries(unittest.TestCase):

    def test_decode_rows_keep_only_their_selections_and_attend_the_same_entries(self):
        """The case the change makes true: three decode rows with 5,000-9,000 entries each beside
        a 64-row prompt with 900 entries, top-512: the table shrinks from 21,900 to
        900 + 3 x 512 entries and every row reads the same flat ids in the same order."""
        segs, off, flat, sel, ent_flat, dec = _step([5000, 9000, 7000], 64, 900, 512)
        flat2, sel2 = A.compact_decode_entries(segs, off, flat, sel, ent_flat, dec)
        self.assertEqual(flat2.numel(), 900 + 3 * 512)
        ok = sel >= 0
        self.assertTrue(torch.equal(sel2 >= 0, ok))
        self.assertTrue(torch.equal(flat2[sel2[ok]], flat[sel[ok]]))

    def test_nothing_to_save_or_an_unexpected_order_leaves_the_table(self):
        """Boundary: decode rows whose contexts are under top-k, no decode row, and a decode
        row after the prompt (not the BatchAssembler's order) keep ``flat`` and ``sel``."""
        segs, off, flat, sel, ent_flat, dec = _step([100, 300], 16, 900, 512)
        f2, s2 = A.compact_decode_entries(segs, off, flat, sel, ent_flat, dec)
        self.assertIs(f2, flat)
        self.assertIs(s2, sel)
        segs, off, flat, sel, ent_flat, _ = _step([], 16, 900, 512)
        self.assertIs(A.compact_decode_entries(segs, off, flat, sel, ent_flat, None)[0], flat)
        segs, off, flat, sel, ent_flat, dec = _step([5000], 16, 900, 512)
        moved = [segs[1], segs[0]]
        self.assertIs(A.compact_decode_entries(moved, off, flat, sel, ent_flat, dec)[0], flat)

    def test_the_override_keeps_the_whole_contexts(self):
        """``TND_V4_COMPACT_DECODE_ENTRIES=0`` (read at import; the module flag here)."""
        segs, off, flat, sel, ent_flat, dec = _step([5000], 16, 900, 512)
        saved = A.COMPACT_DECODE_ENTRIES
        A.COMPACT_DECODE_ENTRIES = False
        try:
            self.assertIs(A.compact_decode_entries(segs, off, flat, sel, ent_flat, dec)[0], flat)
        finally:
            A.COMPACT_DECODE_ENTRIES = saved


if __name__ == "__main__":
    unittest.main()
