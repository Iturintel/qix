"""`V4ForCausalLM._ChunkGraphs`: the runner replays a captured chunk 2+ and the
served logits and arenas equal the eager chunk road's.

CPU twin: the "graph" is an eager run of the same static buffers
(`_EagerChunkGraphs`, as `tests/test_v4_prefill_graphs.py` does for the
first-chunk graphs), which is what proves the packing -- the ids, slots,
block row and start the replay is fed. Toy V4 (block 128); a 512-token prompt
as [0, 256) and [256, 512), the second chunk replayed in a 1,024-token bucket.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

import test_v4_chunk_prefill_road as road  # noqa: E402
from tnd.models.deepseek_v4_runner import _ChunkGraphs  # noqa: E402

BS = road.BS
N = 512
ROWS = 256
CTX = 1024
COLS = CTX // BS
TRASH = road._Cache.num_blocks          # the runner's trash block: one past its ids


class _EagerChunkGraphs(_ChunkGraphs):
    """`_ChunkGraphs` whose "graph" is an eager run of the static buffers."""

    def _capture(self, model, C, dev, pad=None):
        key = self.key(C, pad)
        self._buf[key] = self._alloc(model, dev)
        self._graphs[key] = None

    def _replay(self, model, key):
        C = key if isinstance(key, int) else key[0]
        with torch.no_grad():
            self._buf[key]["logits"] = self._run(model, self._buf[key], C)


def _bt():
    return torch.tensor([[1, 2, 3, 4] + [TRASH] * (COLS - 4)])


def _forward(m, tokens, start):
    n = len(tokens)
    pos = torch.arange(n) + start
    bt = _bt()
    slots = bt[0][pos // BS] * BS + pos % BS
    with torch.no_grad():
        return m(torch.tensor(tokens), pos, kv_cache=road._Cache(), slot_mapping=slots,
                 block_table=bt, query_start_loc=torch.tensor([0, n]), num_prefills=1)


def _arenas(m):
    bt = _bt()[0][:4]
    pos = torch.arange(N)
    slots = bt[pos // BS] * BS + pos % BS
    out = {f"window[{li}]": m._win.read_slots(li, slots).clone()
           for li in range(m._win.pool.shape[0])}
    for r, c in m._comps.items():
        if r == "index":
            continue
        for row in range(c.entries.shape[0]):
            out[f"comp{r}[{row}]"] = c.read_entries(row, bt, N // c.ratio).clone()
    return out


class ChunkGraphsRunnerTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(5)
        self.tokens = torch.randint(0, road.VOCAB, (N,)).tolist()

    def _run(self, graphs: bool):
        m = road._model()
        _forward(m, self.tokens[:ROWS], 0)
        cg = None
        if graphs:
            cg = _EagerChunkGraphs(ROWS, [CTX], COLS, _bt().dtype, BS)
            cg.capture_all = lambda model: [cg._capture(model, C, "cpu") for C in cg.buckets]
            cg.capture_all(m)
            m._chunk_graphs = cg
        out = _forward(m, self.tokens[ROWS:N], ROWS)
        return m, out[-1], cg

    def test_replayed_chunk_equals_the_eager_road(self):
        a, want, _ = self._run(graphs=False)
        b, got, cg = self._run(graphs=True)
        self.assertEqual(cg.replays, 1, "the aligned 256-row chunk was replayed")
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        ea, eb = _arenas(a), _arenas(b)
        for k in ea:
            torch.testing.assert_close(eb[k], ea[k], rtol=1e-4, atol=1e-4, msg=f"arena {k}")

    def test_a_planned_chunk_replays_the_planners_pieces(self):
        """The graph planner's row plan (one piece of family 5 = bucket 1,024) is
        executed as handed, and the served logits equal the eager road's."""
        from test_v4_decode_best_fit import make_plan
        from tnd.models.deepseek_v4_runner import _ChunkFamily, _ChunkGraphSet
        _, want, _ = self._run(graphs=False)
        m = road._model()
        _forward(m, self.tokens[:ROWS], 0)
        cg = _EagerChunkGraphs(ROWS, [CTX], COLS, _bt().dtype, BS)
        for C in cg.buckets:
            cg._capture(m, C, "cpu")
        cs = _ChunkGraphSet([cg])
        f = _ChunkFamily(cs, m, CTX)
        f.fam, f.slots = 5, {0: ROWS}
        cs.families[5] = f
        m._chunk_graphs = cs
        m._step_plan = make_plan(rows=[(ROWS, N - ROWS, 5, 1, 1, (0,), 0)], prefill_route=1)
        got = _forward(m, self.tokens[ROWS:N], ROWS)[-1]
        self.assertEqual(cg.replays, 1)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        # the plan says eager: the same chunk runs on the eager road
        m2 = road._model()
        _forward(m2, self.tokens[:ROWS], 0)
        cs.families[5].model = m2
        m2._chunk_graphs = cs
        m2._step_plan = make_plan(rows=[(ROWS, N - ROWS, 5, 1, 0, (0,), 0)])
        got2 = _forward(m2, self.tokens[ROWS:N], ROWS)[-1]
        self.assertEqual(cg.replays, 1)
        torch.testing.assert_close(got2, want, rtol=1e-4, atol=1e-4)

    def test_only_aligned_full_chunks_replay(self):
        cg = _ChunkGraphs(ROWS, [CTX], COLS, torch.long, BS)
        self.assertEqual(cg.bucket_for(256, 256), CTX)
        self.assertIsNone(cg.bucket_for(256, 200), "a short chunk stays eager")
        self.assertIsNone(cg.bucket_for(300, 256), "a mid-block start stays eager")
        self.assertIsNone(cg.bucket_for(128, 256), "a start under one chunk stays eager")
        self.assertIsNone(cg.bucket_for(1024, 256), "past the largest bucket stays eager")


if __name__ == "__main__":
    unittest.main()
