"""DeepSeek-V4.1 chunk graphs (``V41ChunkGraphs``): the prompt-reading rank's
prefill-bearing convoy step, captured per (decode-row bucket, chunk bucket,
context bucket) and replayed from ``V41PagedRunner._forward_one``.

Part of running V4.1 on V4's kernels, step D.

The CUDA steps are replaced by eager runs over the static buffers
(`_CpuChunkBank`). The convoy is a fake plan (``has_prefill=True``) with the
MoE layers marked as EP layers, so `_forward_one` takes the convoy path. What
is pinned:

1. A step with 2 decode rows, one 20-token chunk and one convoy pad row
   replays the (4, 32, 64) key: the decode rows padded to 4 with dummies, the
   chunk padded to 32 tokens, the real length on the device. Its logits equal,
   bit for bit, the eager step's at the same context bucket, for every row and
   every later step. The decode rows also equal the eager step's at the exact
   width. The chunk's logits at a bucket width differ from the exact width's
   only by which of exactly tied index scores a query attends (bf16 ties: 1 in
   20 queries of this tiny model; the real model's top-512 of thousands makes
   such a swap a 1/512 change, and the passkey gate covers it).
2. The replay happens only when the convoy prefills, with one chunk row on
   this rank, and the step fits a captured key; otherwise the step runs eagerly
   with the reason counted. Every rank uses the agreed exchange bound.
3. The captured region reads nothing back from the GPU.

    python3 -m pytest tests/test_deepseek_v41_chunk_graphs.py -v
"""
from __future__ import annotations

import os
import sys
import types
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
A, B, C = 0, 1, 2            # sequences: A and B decode, C is the prompt being read
LENS = {A: 40, B: 23}
TABLES = {A: [5, 9, 2, 7, 11, 13], B: [1, 3, 14, 4, 6, 8], C: [10, 12, 15, 16, 17, 18]}
CHUNK = 20                   # C's chunks: 20 tokens each (>= window 8)


def _slots(bt_row, positions):
    return torch.tensor([int(bt_row[p // BS]) * BS + p % BS for p in positions])


if torch is not None:
    from tnd.models.deepseek_v41_graphs import V41ChunkGraphs

    class _CpuChunkBank(V41ChunkGraphs):
        @staticmethod
        def can_replay(ids):
            return True

        def _warm(self, buf, key):
            self._run_static(buf, key)

        def _record(self, key, buf):
            buf["out"] = self._run_static(buf, key)
            self._graphs[key] = "recorded"

        def _replay(self, key):
            self._buf[key]["out"] = self._run_static(self._buf[key], key)


def _plan(tokens, has_prefill=True, pads=()):
    return types.SimpleNamespace(tokens=tokens, multi_rows=1 if has_prefill else 0,
                                 has_single=True, has_prefill=has_prefill, pad_rows=frozenset(pads))


@unittest.skipIf(torch is None, "torch not installed")
class ChunkGraphs(unittest.TestCase):
    def setUp(self):
        from test_deepseek_v41_model import _pair
        _, self.args, _, self.eager = _pair(index_topk=2, candidate_topk_blocks=4)
        for blk in self.eager.layers:
            blk.ffn._ep_dispatcher = object()        # an EP layer, for _ep_moes(); the torch MoE ignores the pad
        g = torch.Generator().manual_seed(21)
        self.x = {k: torch.randint(0, self.args.vocab_size, (n,), generator=g) for k, n in LENS.items()}
        self.x[C] = torch.randint(0, self.args.vocab_size, (3 * CHUNK,), generator=g)
        self.bt = {k: torch.tensor([v], dtype=torch.int32) for k, v in TABLES.items()}
        self._env = mock.patch.dict(os.environ, {"TND_V41_DECODE_ROAD": "fast", "TND_V41_ONE_FORWARD": "1",
                                                 "TND_V41_GRAPH_CTX": "64,128"})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        for blk in self.eager.layers:
            blk.ffn._ep_dispatcher = None

    def _runner(self, bank=False):
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        r = V41PagedRunner(self.eager, num_blocks=24, block_size=BS)
        r._ep_bound = 64
        if bank:
            cg = _CpuChunkBank(r, (4,), (32,), (64, 128))
            cg.capture_all(cg.keys(6, BS), self.bt[A])
            r.chunk_graphs = cg
        return r

    def _prefill_ab(self, r):
        """A and B prefilled alone (plan-less steps)."""
        for k in (A, B):
            n = LENS[k]
            r(self.x[k], torch.arange(n), slot_mapping=_slots(self.bt[k][0], range(n)),
              block_table=self.bt[k], query_start_loc=torch.tensor([0, n]))

    def _step(self, r, dec_pos, c_lo, c_hi, pad_tokens=5):
        """One convoy step: decode rows for A and B at ``dec_pos``, C's chunk
        ``c_lo..c_hi``, and a prefill-shaped pad row (slot -1, zero table)."""
        toks = [torch.tensor([3]), torch.tensor([7]), self.x[C][c_lo:c_hi], torch.zeros(pad_tokens, dtype=torch.long)]
        pos = [torch.tensor([dec_pos[A]]), torch.tensor([dec_pos[B]]), torch.arange(c_lo, c_hi),
               torch.zeros(pad_tokens, dtype=torch.long)]
        sm = [_slots(self.bt[A][0], [dec_pos[A]]), _slots(self.bt[B][0], [dec_pos[B]]),
              _slots(self.bt[C][0], range(c_lo, c_hi)), torch.full((pad_tokens,), -1)]
        bt = torch.cat([self.bt[A], self.bt[B], self.bt[C], torch.zeros(1, 6, dtype=torch.int32)])
        lens = [1, 1, c_hi - c_lo, pad_tokens]
        qsl = torch.tensor([0] + [sum(lens[:i + 1]) for i in range(4)])
        r.set_ep_lockstep(_plan(int(qsl[-1]), pads=(3,)))
        r._decode_max_len = 0
        out = r(torch.cat(toks), torch.cat(pos), slot_mapping=torch.cat(sm), block_table=bt,
                query_start_loc=qsl, num_decodes=2, num_prefills=2, max_seq_len=max(dec_pos[A] + 1, c_hi))
        r.set_ep_lockstep(None)
        return out[0], out[1], out[int(qsl[3]) - 1]          # A's, B's, C's last-token logits

    def _run_all(self, bank, pin_width=None):
        from tnd.models.deepseek_v41_paged import V41PagedRunner
        real = V41PagedRunner._pass_packed

        def pinned(self_, *a, **k):
            """The eager CONVOY step at a captured step's bucket width (a plan-less
            prefill keeps its exact width, as it does with the bank)."""
            if self_._ep_plan is None:
                return real(self_, *a, **k)
            self_._decode_max_len = pin_width
            try:
                return real(self_, *a, **k)
            finally:
                self_._decode_max_len = 0
        with torch.inference_mode(), \
                mock.patch.object(V41PagedRunner, "_pass_packed", pinned if pin_width else real):
            r = self._runner(bank)
            self._prefill_ab(r)
            outs = []
            dec = {A: LENS[A], B: LENS[B]}
            for k in range(3):                                   # C's three chunks, A and B decoding alongside
                outs.append(self._step(r, dec, k * CHUNK, (k + 1) * CHUNK))
                dec = {A: dec[A] + 1, B: dec[B] + 1}
            # then C decodes alone, plan-less
            lg = outs[-1][2]
            for k in range(3):
                t = lg.argmax().view(1)
                p = 3 * CHUNK + k
                lg = r(t, torch.tensor([p]), slot_mapping=_slots(self.bt[C][0], [p]), block_table=self.bt[C],
                       num_decodes=1, num_prefills=0, max_seq_len=p + 1)[0]
                outs.append((lg,))
        return r, outs

    def test_replay_equals_the_eager_step_at_the_bucket_width(self):
        _, want = self._run_all(bank=False, pin_width=64)
        r, got = self._run_all(bank=True)
        self.assertEqual(r.chunk_replays, 3)
        self.assertEqual(r._chunk_eager, {})
        for k, (w, g) in enumerate(zip(want, got)):
            for j, (a, b) in enumerate(zip(w, g)):
                self.assertTrue(torch.equal(a, b), f"step {k} row {j}: {(a - b).abs().max()}")

    def test_decode_rows_and_the_first_chunk_equal_the_exact_width(self):
        _, exact = self._run_all(bank=False)
        _, got = self._run_all(bank=True)
        for k in range(3):
            for j in (0, 1):                                     # A's and B's logits, every convoy step
                self.assertTrue(torch.equal(exact[k][j], got[k][j]), f"step {k} row {j}")
        self.assertTrue(torch.equal(exact[0][2], got[0][2]))     # C's first chunk (no entries to tie on)

    def test_the_rule(self):
        with torch.inference_mode():
            r = self._runner(bank=True)
            self._prefill_ab(r)
            dec = {A: LENS[A], B: LENS[B]}
            # a chunk past the largest bucket: eager, counted
            self._step(r, dec, 0, 40)
            self.assertEqual(r.chunk_replays, 0)
            self.assertEqual(r._chunk_eager, {"chunk past the largest bucket": 1})
            # a chunk shorter than the window: eager
            r2 = self._runner(bank=True); self._prefill_ab(r2)
            self._step(r2, dec, 0, 5)
            self.assertEqual(r2._chunk_eager, {"chunk shorter than the window": 1})
            # a decode-only convoy (no prefill anywhere): the decode path, no chunk replay
            r3 = self._runner(bank=True); self._prefill_ab(r3)
            r3.set_ep_lockstep(_plan(2, has_prefill=False))
            toks = torch.tensor([3, 7]); pos = torch.tensor([LENS[A], LENS[B]])
            sm = torch.cat([_slots(self.bt[A][0], [LENS[A]]), _slots(self.bt[B][0], [LENS[B]])])
            r3(toks, pos, slot_mapping=sm, block_table=torch.cat([self.bt[A], self.bt[B]]),
               query_start_loc=torch.tensor([0, 1, 2]), num_decodes=2, num_prefills=0, max_seq_len=41)
            self.assertEqual(r3.chunk_replays, 0)
            self.assertEqual(r3._chunk_eager, {})

    def test_the_captured_pass_exchanges_at_the_agreed_bound(self):
        """Every MoE layer sees `_ep_pad_rows` = the rank's agreed bound inside
        `_chunk_at` (the value a recording bakes in), and None after it. Without
        it a replay bounded its exchange by its own rows while its peers used the
        bound, and the convoy deadlocked (box 57666528, 2026-10-25)."""
        seen = []
        with torch.inference_mode():
            r = self._runner(bank=False)
            self._prefill_ab(r)
            for blk in self.eager.layers:
                real = blk.ffn.forward
                blk.ffn.forward = (lambda f, m: lambda *a, **k: (seen.append(m._ep_pad_rows), f(*a, **k))[1])(real, blk.ffn)
            buf = {"ids": torch.zeros(36, dtype=torch.long), "pos": torch.arange(36), "sl": torch.full((36,), -1),
                   "bt": torch.full((5, 6), r.trash_block, dtype=torch.int32), "n": torch.tensor(20)}
            r._chunk_at(buf["ids"], buf["pos"], buf["sl"], buf["bt"], 4, 32, buf["n"], 64)
        self.assertEqual(set(seen), {64})
        self.assertTrue(all(blk.ffn._ep_pad_rows is None for blk in self.eager.layers))

    def test_the_captured_region_reads_nothing_back(self):
        from test_deepseek_v41_decode_road import _no_host_reads
        with torch.inference_mode():
            r = self._runner(bank=False)
            self._prefill_ab(r)
            buf = {"ids": torch.zeros(36, dtype=torch.long), "pos": torch.zeros(36, dtype=torch.long),
                   "sl": torch.full((36,), -1), "bt": torch.full((5, 6), r.trash_block, dtype=torch.int32),
                   "n": torch.tensor(20)}
            buf["ids"][:2] = torch.tensor([3, 7]); buf["pos"][:2] = torch.tensor([40, 23])
            buf["sl"][:2] = torch.cat([_slots(self.bt[A][0], [40]), _slots(self.bt[B][0], [23])])
            buf["bt"][:2] = torch.cat([self.bt[A], self.bt[B]])
            buf["ids"][4:24] = self.x[C][:20]; buf["pos"][4:] = torch.arange(32)
            buf["sl"][4:24] = _slots(self.bt[C][0], range(20)); buf["bt"][4] = self.bt[C][0]
            with _no_host_reads(self.eager):
                lg_d, lg_c = r._chunk_at(buf["ids"], buf["pos"], buf["sl"], buf["bt"], 4, 32, buf["n"], 64)
        self.assertEqual(tuple(lg_d.shape), (4, self.args.vocab_size))
        self.assertEqual(tuple(lg_c.shape), (1, self.args.vocab_size))
        self.assertTrue(torch.isfinite(lg_d[:2]).all() and torch.isfinite(lg_c).all())


if __name__ == "__main__":
    unittest.main()
