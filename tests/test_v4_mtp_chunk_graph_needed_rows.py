"""DeepSeek-V4 MTP: a CAPTURED later chunk runs the MTP block on a fixed gather of
its needed rows (step 2 of the MTP chunk needed-rows work).

TERMS. A *later chunk* ``[c, e)`` is a piece of a prompt from position ``c > 0``.
A *chunk graph* (`_ChunkGraphs`) records one later chunk of ``S`` rows; its start
``p`` and real row count ``n`` are device values, so one recording serves any
start and any ``n <= S``. The *needed set* is the rows whose MTP window entry a
later read can reach (`mtp_needed_rows`, step 1). With
``TND_V4_MTP_CHUNK_ROWS=needed``, window planes on and ``S > 3w`` (``w`` = window
= block size = 128), `V4LayerStack._mtp_chunk_captured` gathers ``3w`` = 384
*candidate* rows (`_mtp_candidates`): ``w - 1`` from row 0 and ``2w + 1`` ending
at the last real row. A candidate that is not needed, or that repeats a row, is
not *live*: it gets slot -1 and writes only the trash row. The last candidate is
the kept row, whose draft is used.

What is pinned, on the CPU:

1. `CandidateTest`, no model: the device needed set equals the host one for every
   chunk; the live candidates are exactly the needed rows, each once; the last
   candidate is the last real row. Exhaustive for small windows, sampled at 128.
2. `CapturedCallTest`: the recorded call itself (`_mtp_chunk_captured`), called
   directly on the tiny model with planes on, flag ``needed`` against ``all``,
   for aligned, unaligned, padded (``n < S``) and whole-chunk cases. Equal draft
   and draft logits; equal MTP entries on the needed rows; the MTP block writes
   the needed slots and slot -1 only; every other store row is untouched. Bit for
   bit with `_row_linear`, to 1e-5 with the real ``nn.Linear`` (the step-1 file
   says why). The narrowed call makes no host read.
3. `ReplayTest`: the same comparison through the runner's replay (the graph is
   stood in for by an eager run of its static buffers), one recording replayed
   at two starts and two real row counts.
4. `GateTest`: flag ``all``, planes off, or ``S <= 3w``: `decode_rows` gets all
   ``S`` rows, as before.

NOT COVERED HERE (needs a GPU): a real CUDA graph capture and replay of the
narrowed call; the fused window write (`norm_rope_write`) with slot -1 rows and
repeated trash writes; whether cuBLAS rounds a row the same at 384 and at ``S``
rows in bf16.

    cd tests && python -m unittest test_v4_mtp_chunk_graph_needed_rows -v
"""
from __future__ import annotations

import copy
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

torch.set_grad_enabled(False)

import test_v4_mtp_chunk_needed_rows as N  # noqa: E402
from test_v4_chunk_graph_mode import _fused_feed  # noqa: E402
from test_v4_mtp_chunk_graphs import _StandIn  # noqa: E402
from tnd.models.deepseek_v4_stack import (  # noqa: E402
    _mtp_candidates, mtp_needed_rows, mtp_needed_rows_dev)

BS = N.BS
S = 512                                  # recorded rows: more than 3 * 128
A = N.req(0, [3, 5, 8, 2, 9, 11, 13, 15, 17, 19])


# ---- 1. the candidates, no model ---------------------------------------------

class CandidateTest(unittest.TestCase):

    def _check(self, p: int, n: int, size: tuple):
        rows, w = size
        what = f"p={p} n={n} S={rows} w={w}"
        h, t = mtp_needed_rows(p, p + n, w)
        hd, td = mtp_needed_rows_dev(torch.tensor(p), torch.tensor(n), w)
        self.assertEqual((h - p, t - p), (int(hd), int(td)), f"{what}: device needed set")
        idx, live = _mtp_candidates(torch.tensor(p), torch.tensor(n), rows, w)
        got = idx[live].tolist()
        self.assertEqual(3 * w, idx.numel(), what)
        self.assertEqual(len(got), len(set(got)), f"{what}: a row is live twice")
        self.assertEqual({r - p for r in range(p, p + n) if r < h or r >= t}, set(got), what)
        self.assertTrue(bool(live[-1]) and int(idx[-1]) == n - 1, f"{what}: the kept row")
        self.assertTrue(0 <= int(idx.min()) and int(idx.max()) < rows, f"{what}: in range")

    def test_every_chunk_with_small_windows(self):
        for w, rows in ((4, 13), (4, 16), (4, 21), (8, 30)):
            for p in range(3 * w + 3):
                for n in range(1, rows + 1):
                    self._check(p, n, (rows, w))

    def test_the_served_window(self):
        ps = (0, 1, 2, 63, 127, 128, 129, 200, 255, 16384, 16385)
        ns = (1, 126, 127, 128, 129, 254, 257, 258, 381, 383, 384, 509, 512)
        for p in ps:
            for n in ns:
                self._check(p, n, (S, BS))


# ---- 2. the recorded call, called directly ------------------------------------

class _Chunk:
    """A model after the prefix ``[0, c)`` with the planes bound for the chunk
    ``[c, c + n)``, ready for a direct `_mtp_chunk_captured` call."""

    def __init__(self, c: int, n: int):
        self.c, self.n = c, n
        self.prompt = N.tokens(c + n, 11)
        run = N.Run(N.mtp_model(), "all")
        run.step(A, self.prompt[:c], 0)
        run.rule.sync(0, A.blocks, (c, c + n))
        self.real = N.slots_of(A.blocks, range(c, c + n))
        run.m._win.bind_planes(torch.tensor([A.blocks]),
                               torch.tensor([run.rule.table(A.blocks, N.WIDTH)]),
                               torch.tensor(self.real))
        self.m = run.m
        st = run.m.stack
        self.stream = torch.randn(S, 1, st.hc_mult, st.dim,
                                  generator=torch.Generator().manual_seed(c + n))

    def call(self, flag: str):
        """``(model, spy, draft)`` after the call on a copy, under ``flag``."""
        m = copy.deepcopy(self.m)
        with N._Spy(len(m.stack.blocks)) as spy:
            draft = self.bare(flag, m)
        return m, spy, draft

    def bare(self, flag: str, m):
        """The call on ``m`` under ``flag``, with no spy; the draft."""
        c, n = self.c, self.n
        ids = torch.tensor([self.prompt[c:] + [0] * (S - n)])
        where = (m._win, torch.tensor(A.blocks, dtype=torch.int32),
                 torch.tensor(self.real + [-1] * (S - n)), torch.tensor(c), torch.tensor([n - 1]))
        with mock.patch.object(m.stack, "mtp_chunk_rows_mode", flag):
            return m.stack._mtp_chunk_captured(self.stream, ids, torch.tensor([5]), where)


def _untouched(case, m, before, keep, what):
    """Every row of the MTP layer's store but the needed rows and the trash row
    holds what it held before the call."""
    layer = len(m.stack.blocks)
    rows = m._win.store_slots(torch.tensor(N.slots_of(A.blocks, keep))).tolist()
    other = torch.ones(before.shape[1], dtype=torch.bool)
    other[rows + [m._win.trash]] = False
    case.assertTrue(torch.equal(before[layer, other], m._win.pool[layer, other]),
                    f"{what}: a row outside the needed set was written")


class CapturedCallTest(unittest.TestCase):
    """Flag ``needed`` against ``all`` on the recorded call (plan §0 step 2 gate)."""

    def _compare(self, c: int, n: int, exact: bool) -> int:
        what = f"chunk [{c}, {c + n}) of {S} rows, exact={exact}"
        ch = _Chunk(c, n)
        before = ch.m._win.pool.clone()
        (m_a, s_a, d_a), (m_n, s_n, d_n) = ch.call("all"), ch.call("needed")
        keep = sorted(N.needed(c, c + n, BS))
        self.assertEqual([(S, None)], s_a.calls, f"{what}: flag all runs every row")
        self.assertEqual([(3 * BS, None)], s_n.calls, f"{what}: flag needed runs 384 rows")
        self.assertEqual(d_a.tolist(), d_n.tolist(), f"{what}: the draft")
        N.same(self, (s_a.logits[-1], s_n.logits[-1]), exact, f"{what}: the draft logits")
        N.same(self, (N.mtp_entries(m_a, A.blocks, keep), N.mtp_entries(m_n, A.blocks, keep)),
               exact, f"{what}: the needed entries")
        self.assertEqual(N.slots_of(A.blocks, keep), [s for s in s_n.writes if s >= 0],
                         f"{what}: live candidates write the needed slots, each once")
        self.assertEqual(3 * BS - len(keep), s_n.writes.count(-1), f"{what}: the rest write -1")
        _untouched(self, m_n, before, keep, what)
        return len(keep)

    def _both(self, c: int, n: int) -> int:
        k = self._compare(c, n, exact=False)
        with N.row_linear():
            self.assertEqual(k, self._compare(c, n, exact=True))
        return k

    def test_aligned(self):
        self.assertEqual(128, self._both(256, 512))

    def test_unaligned(self):
        self.assertEqual(56 + 200, self._both(200, 512))

    def test_the_largest_needed_set(self):
        self.assertEqual(381, self._both(129, 509))          # c = 1, e = 126 (mod 128)

    def test_padded_shorter_chunk(self):
        self.assertEqual(84 + 188, self._both(300, 400))

    def test_whole_chunk_needed_through_both_parts(self):
        # 300 rows, all needed: rows 0..42 come from the head candidates
        self.assertEqual(300, self._both(130, 300))

    def test_whole_chunk_needed_through_the_tail_only(self):
        self.assertEqual(200, self._both(100, 200))

    def test_the_narrowed_call_makes_no_host_read(self):
        """Under the host-read guards of tests/test_v4_cuda_graph_safety.py, with the
        CPU attention twin's own bounds check off (as test_v4_mtp_chunk_graphs.py
        does: the CUDA kernel has no such check)."""
        from test_v4_cuda_graph_safety import forbid_host_reads, forbid_host_scalar_writes
        from tnd.models import deepseek_v4_attention as attn_mod
        real = attn_mod._sparse_attn_torch

        def unchecked(*a, check=True, **k):
            return real(*a, check=False, **k)
        ch = _Chunk(200, 512)
        m = copy.deepcopy(ch.m)
        gather = mock.patch.object(type(m.stack), "_mtp_captured_rows", autospec=True,
                                   side_effect=type(m.stack)._mtp_captured_rows)
        with mock.patch.object(attn_mod, "_sparse_attn_torch", unchecked), gather as g, \
                forbid_host_reads(), forbid_host_scalar_writes():
            draft = ch.bare("needed", m)
        self.assertTrue(g.called, "the narrowed call ran")
        self.assertEqual((1,), tuple(draft.shape))


# ---- 3. through the runner's replay ------------------------------------------

class ReplayTest(unittest.TestCase):
    """One 512-row recording in the 1,280-token bucket, replayed for ``[200, 712)``
    (512 real rows) and ``[712, 1100)`` (388 real rows, padded). Flag ``needed``
    against ``all``, both through the replay, bit for bit under `_row_linear`."""

    CUTS = (0, 200, 712, 1100)

    def _run(self, flag: str):
        prompt = N.tokens(self.CUTS[-1], 12)
        out = []
        with _fused_feed([]), N.row_linear():
            run = N.Run(N.mtp_model(), flag)
            run.m.stack.mtp_chunk_rows_mode = flag      # the recording is made under this flag
            run.step(A, prompt[:self.CUTS[1]], 0)
            cg = _StandIn(S, [1280], N.WIDTH, torch.int32, BS, window=BS)
            cg.capture_all(run.m)
            run.m._chunk_graphs = cg
            for c, e in zip(self.CUTS[1:], self.CUTS[2:]):
                before = run.m._win.pool.clone()
                with N._Spy(len(run.m.stack.blocks)) as spy:
                    d = run.step(A, prompt[c:e], c)
                if flag == "needed":
                    _untouched(self, run.m, before, sorted(N.needed(c, e, BS)), f"replay [{c}, {e})")
                out.append((d, spy, N.mtp_entries(run.m, A.blocks, sorted(N.needed(c, e, BS)))))
        self.assertTrue(cg.padded)
        self.assertEqual(2, cg.replays, f"flag {flag}: both chunks replayed")
        return out

    def test_two_starts_two_row_counts(self):
        for k, (a, b) in enumerate(zip(self._run("all"), self._run("needed"))):
            (d_a, s_a, e_a), (d_n, s_n, e_n) = a, b
            self.assertEqual([(S, None)], s_a.calls[-1:], f"chunk {k}: flag all")
            self.assertEqual([(3 * BS, None)], s_n.calls[-1:], f"chunk {k}: flag needed")
            self.assertEqual(d_a, d_n, f"chunk {k}: the draft")
            N.same(self, (s_a.logits[-1], s_n.logits[-1]), True, f"chunk {k}: draft logits")
            N.same(self, (e_a, e_n), True, f"chunk {k}: the needed entries")


# ---- 4. the gate ---------------------------------------------------------------

class GateTest(unittest.TestCase):

    def _rows(self, flag: str, planes: int = N.PLANES, rows: int = S) -> tuple:
        """``(rows decode_rows got, whether the gather ran)``."""
        m = N.mtp_model(planes)
        N.Run(m, "all").step(N.req(1, [20]), N.tokens(8, 1), 0)    # builds the window store
        st = m.stack
        stream = torch.randn(rows, 1, st.hc_mult, st.dim)
        where = (m._win, torch.tensor(A.blocks, dtype=torch.int32),
                 torch.full((rows,), -1), torch.tensor(256), torch.tensor([rows - 1]))
        gather = mock.patch.object(type(st), "_mtp_captured_rows", autospec=True,
                                   side_effect=type(st)._mtp_captured_rows)
        with mock.patch.object(st, "mtp_chunk_rows_mode", flag), \
                N._Spy(len(st.blocks)) as spy, gather as g:
            st._mtp_chunk_captured(stream, torch.zeros(1, rows, dtype=torch.long),
                                   torch.tensor([1]), where)
        return spy.calls[0][0], g.called

    def test_needed_narrows(self):
        self.assertEqual((3 * BS, True), self._rows("needed"))

    def test_flag_all_runs_every_row(self):
        self.assertEqual((S, False), self._rows("all"))

    def test_planes_off_runs_every_row(self):
        self.assertEqual((S, False), self._rows("needed", planes=0))

    def test_a_recording_of_384_rows_or_fewer_runs_every_row(self):
        self.assertEqual((3 * BS, False), self._rows("needed", rows=3 * BS))
        self.assertEqual((200, False), self._rows("needed", rows=200))


if __name__ == "__main__":
    unittest.main(verbosity=2)
