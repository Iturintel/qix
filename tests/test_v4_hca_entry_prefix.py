"""A DeepSeek-V4 layer that does not select hands its entries on as an `EntryPrefix`.

An HCA layer (ratio 128, no indexer), or a CSA layer still under ``index_topk``, attends
every entry its row can see: entries ``0 .. nv[t] - 1``. The prompt roads used to build
that as two int64 ``[rows, entries]`` lists (`every` / `ent_all` on the chunk road,
`RaggedStep.every` on the ragged road): 2 GiB at 16,384 rows and a 1M-token context, the
whole growth of the startup reserve with depth. FlashMLA's
prefill now reads the prefix itself (`v4_flashmla_prefill.combine_indices`); every other
reader builds the lists on demand (`EntryPrefix.lists`).

Pinned here, on a CPU:

  * the prefix holds the same ids the built lists hold, on the ragged road (segments of
    different starts, decode rows, rows that see no entry) and on the chunk road;
  * the kernel's combined list from the prefix equals the one from the built lists;
  * a chunked prefill through FlashMLA's road (the op replaced by its torch twin) builds
    no ``[rows, entries]`` list and gives the same logits as the road fed the built lists.
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

from tnd.kernels import v4_flashmla_prefill as fm  # noqa: E402
from tnd.kernels.v4_flashmla_prefill import EntryPrefix  # noqa: E402
from tnd.models import deepseek_v4_attention as attn_mod  # noqa: E402
from tnd.models.deepseek_v4_attention import RaggedStep, _chunk_every  # noqa: E402


def _window_ids(T: int, W: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 50, (T, W), generator=g)
    return torch.where(torch.rand(T, W, generator=g) < 0.3, torch.full_like(ids, -1), ids)


class PrefixHoldsTheBuiltIds(unittest.TestCase):

    def test_ragged_prefix_equals_every(self):
        """The case the change makes true, on the ragged road: a context chunk at 300, a
        decode row at 1,000 and a fresh 4-row prompt (rows at positions 0..2 see no entry,
        the boundary) -- the prefix's ids are `RaggedStep.every`'s, and the combined
        kernel list from either is the same."""
        r, bs = 4, 16
        segs = [(0, 5, 300), (5, 6, 1000), (6, 10, 0)]
        pos = torch.cat([torch.arange(300, 305), torch.tensor([1000]), torch.arange(0, 4)])
        bt = torch.arange(3 * 64).view(3, 64)
        rg = RaggedStep(segs, pos, bt)
        comp = types.SimpleNamespace(block_size=bs, entries_per_block=bs // r)
        ent = rg.entries(comp, r)
        sel, ent_flat = rg.every(ent)
        p = EntryPrefix(ent["nv"], ent["off_row"], ent["kall"], lambda: rg.every(ent))
        self.assertEqual(p.shape, tuple(sel.shape))
        self.assertTrue(torch.equal(p.ids(), sel))
        got_sel, got_flat = p.lists()
        self.assertTrue(torch.equal(got_sel, sel) and torch.equal(got_flat, ent_flat))
        self.assertEqual(int(ent["nv"][6]), 0, "a row at position 0 sees no entry")
        self.assertEqual(int(ent["nv"][5]), ent["kall"], "the decode row sees the widest list")
        i1 = _window_ids(rg.T, 8, seed=1)
        want = fm.combine_indices_torch(i1, sel, 37)
        got = fm.combine_indices_torch(i1, p, 37)
        self.assertTrue(torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]))

    def test_chunk_prefix_equals_every_and_caches_like_the_old_road(self):
        """The chunk road: `_chunk_every` builds what the road built before, under the same
        keys, once; the prefix (no row offset) holds the same ids."""
        s, p0, r, n_ent = 24, 300, 128, 3
        js = torch.arange(n_ent)
        nv = (torch.arange(s) + p0 + 1) // r
        flat = torch.tensor([7, 11, 40])
        cc: dict = {}
        p = EntryPrefix(nv, None, n_ent, lambda: _chunk_every(cc, r, js, nv, flat, s, n_ent, "cpu"))
        self.assertFalse(cc, "nothing is built until a reader asks")
        every, ent_all = p.lists()
        self.assertIs(cc[("every", r)], every)
        self.assertIs(cc[("ent_all", r)], ent_all)
        self.assertTrue(torch.equal(p.ids(), every))
        self.assertTrue(torch.equal(ent_all, torch.where(every >= 0, flat[every.clamp(min=0)],
                                                         torch.full_like(every, -1))))
        self.assertIs(p.lists()[0], every, "built once per chunk")
        i1 = _window_ids(s, 128, seed=2)
        want = fm.combine_indices_torch(i1, every, 151)
        got = fm.combine_indices_torch(i1, p, 151)
        self.assertTrue(torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]))


class FlashMLARoadBuildsNoLists(unittest.TestCase):
    """A 300-token prompt in three chunks on the toy V4 of test_v4_chunk_prefill_road (CSA
    ratio 4 with live selection, HCA ratio 128), through FlashMLA's road with the op
    replaced by its torch twin, as the GPU runs it."""

    CUTS = (97, 203)

    def _run(self, expand: bool):
        import test_v4_chunk_prefill_road as rig
        g = torch.Generator().manual_seed(5)
        tokens = torch.randint(0, rig.VOCAB, (rig.N_TOK,), generator=g).tolist()
        caches, seen = [], []
        real_lists, real_arenas = attn_mod.V4Attention._chunk_lists, fm.attend_arenas

        def chunk_lists(self, *a, **k):
            out = real_lists(self, *a, **k)
            caches.append(a[5].get("chunk_cache"))
            return out

        def arenas(*a, **k):
            a = list(a)
            seen.append(type(a[6]).__name__ if a[6] is not None else None)
            if expand and isinstance(a[6], EntryPrefix):
                a[6] = a[6].ids()                  # the old road: the built list
            return real_arenas(*a, **k)

        fm.reset()
        self.addCleanup(fm.reset)
        with mock.patch.dict(os.environ, {fm.ENV_FLAG: "1"}), \
                mock.patch.object(attn_mod, "use_split_kernel", return_value=True), \
                mock.patch.object(attn_mod.V4Attention, "_chunk_lists", chunk_lists), \
                mock.patch.object(fm, "decide", lambda q: (True, "test: the op's twin")), \
                mock.patch.object(fm, "sparse_prefill", fm.sparse_prefill_torch), \
                mock.patch.object(fm, "attend_arenas", arenas):
            _, logits, _, _ = rig._run_chunked(self.CUTS, tokens)
        return logits, caches, seen

    def test_no_entry_list_and_the_same_logits(self):
        got, caches, seen = self._run(expand=False)
        want, _, _ = self._run(expand=True)
        self.assertIn("EntryPrefix", seen, "the HCA layer reached FlashMLA as a prefix")
        for cc in caches:
            for key in cc or {}:
                self.assertNotIn(key[0] if isinstance(key, tuple) else key, ("every", "ent_all"),
                                 f"a [rows, entries] list was built: {key}")
        self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
