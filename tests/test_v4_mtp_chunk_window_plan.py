"""DeepSeek-V4 MTP: the eager later-chunk call builds its window plan without a
host read (step 1 of the MTP chunk window-plan work).

TERMS. The *MTP block* is V4's extra decoder block; on a prompt chunk it writes
one window K/V entry per row and drafts one token from the chunk's last row. A
*later chunk* ``[c, e)`` starts at position ``c > 0``; it runs *eager* when no
chunk graph fits it (`V4LayerStack._mtp_chunk`, and `_mtp_chunk_rows` under
``TND_V4_MTP_CHUNK_ROWS=needed``). A *window plan* says, per row, which 128
stored window entries the row's attention reads. A *host read* copies a value
from the device to Python (``int(tensor)``).

Before the change the two calls passed no plan, so the MTP attention built one
with ``plan_window(graph_safe=False)``, whose bounds check is ``int(blk.max())``.
Now they build it with ``plan_window(graph_safe=True)`` and pass it as ``win_plan``.

What is pinned, on the CPU, with window planes on (block size = window = 128):

1. `NoHostReadTest`: the eager call, flag ``all`` and flag ``needed``, makes no
   host read under the guards of tests/test_v4_cuda_graph_safety.py; with the
   plan withheld (the call before the change) the same guard raises.
2. `SamePlanTest`: the call with the plan against the call with the plan
   withheld: the draft, the draft logits and every window entry of every layer
   are equal bit for bit, for an aligned chunk, an unaligned chunk, a chunk
   that starts below one window (``c < 128``) and a chunk that ENDS below one
   window (the kept row's window is not full, so the plan's validity mask
   decides what it reads), with both flag values. Both calls
   run the same rows, so the real ``nn.Linear`` needs no row-count stand-in.

NOT COVERED HERE (needs a GPU): the CUDA-only branches of the MTP call (the
fused mHC step, `norm_rope_write`, `heads_rope`, the split and FlashInfer
attention kernels); the nsys trace that shows the copy and the sync gone.

    cd tests && python -m unittest test_v4_mtp_chunk_window_plan -v
"""
from __future__ import annotations

import contextlib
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
from test_v4_cuda_graph_safety import forbid_host_reads, forbid_host_scalar_writes  # noqa: E402
from tnd.models.deepseek_v4_mtp import V4MTPBlock  # noqa: E402

A = N.req(0, [3, 5, 8, 2, 9, 11, 13, 15, 17, 19])
NEXT = 5                                 # the head's argmax at the last row


class _Calls:
    """Wraps `V4MTPBlock.decode_rows`: records per call the row count, whether a
    ``win_plan`` came in, and the last returned row (the draft logits).
    ``withhold`` drops the plan, which is the call before the change."""

    def __init__(self, withhold: bool):
        self.withhold, self.rows, self.planned, self.logits = withhold, [], [], []
        self.plan_len = []

    def __enter__(self):
        real, spy = V4MTPBlock.decode_rows, self

        def decode_rows(blk, stream, *a, **kw):
            if spy.withhold:
                kw.pop("win_plan", None)
            spy.rows.append(stream.shape[0])
            spy.planned.append(kw.get("win_plan") is not None)
            if kw.get("win_plan") is not None:
                spy.plan_len.append(len(kw["win_plan"]))
            out = real(blk, stream, *a, **kw)
            spy.logits.append(out[-1].clone())
            return out
        self._p = mock.patch.object(V4MTPBlock, "decode_rows", decode_rows)
        self._p.start()
        return self

    def __exit__(self, *exc):
        self._p.stop()


class _Eager:
    """A model after the prefix ``[0, c)`` with the planes bound for the chunk
    ``[c, c + n)``, ready for a direct `_mtp_chunk` call."""

    def __init__(self, c: int, n: int):
        self.c, self.n = c, n
        self.prompt = N.tokens(c + n, 21)
        run = N.Run(N.mtp_model(), "all")
        run.step(A, self.prompt[:c], 0)
        run.rule.sync(0, A.blocks, (c, c + n))
        self.slots = N.slots_of(A.blocks, range(c, c + n))
        run.m._win.bind_planes(torch.tensor([A.blocks]),
                               torch.tensor([run.rule.table(A.blocks, N.WIDTH)]),
                               torch.tensor(self.slots))
        self.m = run.m
        st = run.m.stack
        self.stream = torch.randn(n, 1, st.hc_mult, st.dim,
                                  generator=torch.Generator().manual_seed(c + n))

    def call(self, flag: str, withhold: bool, guard=None):
        """``(model, calls, draft)`` after `_mtp_chunk` on a copy, under ``flag``;
        ``guard`` (a context manager) wraps the call alone."""
        m = copy.deepcopy(self.m)
        where = (m._win, torch.tensor(A.blocks, dtype=torch.int32),
                 torch.tensor(self.slots), self.c)
        ids = torch.tensor(self.prompt[self.c:])
        with mock.patch.object(m.stack, "mtp_chunk_rows_mode", flag), \
                _Calls(withhold) as calls, (guard or contextlib.nullcontext()):
            draft = m.stack._mtp_chunk(self.stream, ids, torch.tensor(NEXT), where)
        return m, calls, draft


@contextlib.contextmanager
def _guards():
    """`forbid_host_reads` and `forbid_host_scalar_writes` together."""
    with forbid_host_reads(), forbid_host_scalar_writes():
        yield


# (c, n, rows flag needed runs): aligned (a tail only, a slice), unaligned (a
# head and a tail, a gather), below one window (every row is needed: today's call),
# ends below one window (the kept row at position 79 has 80 window entries, not 128)
CASES = {"aligned": (256, 384, 128), "unaligned": (200, 440, 56 + 128),
         "below one window": (50, 300, 300), "ends below one window": (20, 60, 60)}


class NoHostReadTest(unittest.TestCase):
    """Plan §6, first item."""

    @classmethod
    def setUpClass(cls):
        cls.ch = _Eager(*CASES["unaligned"][:2])

    def test_flag_all_makes_no_host_read(self):
        _, calls, draft = self.ch.call("all", withhold=False, guard=_guards())
        self.assertEqual(([440], [True]), (calls.rows, calls.planned))
        self.assertEqual([2], calls.plan_len, "(slots, valid): no masked list for every row")
        self.assertEqual((1,), tuple(draft.shape))

    def test_flag_needed_makes_no_host_read(self):
        _, calls, draft = self.ch.call("needed", withhold=False, guard=_guards())
        self.assertEqual(([CASES["unaligned"][2]], [True]), (calls.rows, calls.planned),
                         "the narrowed call ran, with the plan")
        self.assertEqual((1,), tuple(draft.shape))

    def test_the_guard_catches_the_call_before_the_change(self):
        """The plan withheld: the attention builds it with the bounds check, and
        the guard refuses that read. Without this the two tests above prove
        nothing."""
        for flag in ("all", "needed"):
            with self.subTest(flag=flag), \
                    self.assertRaisesRegex(RuntimeError, "device->host read"):
                self.ch.call(flag, withhold=True, guard=_guards())


class SamePlanTest(unittest.TestCase):
    """Plan §6, second item: with the plan against with it withheld, bit for bit."""

    def _compare(self, case: str):
        c, n, k = CASES[case]
        ch = _Eager(c, n)
        for flag in ("all", "needed"):
            what = f"{case} chunk [{c}, {c + n}), flag {flag}"
            m_old, s_old, d_old = ch.call(flag, withhold=True)
            m_new, s_new, d_new = ch.call(flag, withhold=False)
            self.assertEqual(k, len(N.needed(c, c + n, N.BS)), f"{case}: the needed rows")
            rows = k if flag == "needed" else n
            self.assertEqual(([rows], [False]), (s_old.rows, s_old.planned), what)
            self.assertEqual(([rows], [True]), (s_new.rows, s_new.planned), what)
            self.assertEqual(d_old.tolist(), d_new.tolist(), f"{what}: the draft")
            N.same(self, (s_old.logits[-1], s_new.logits[-1]), True, f"{what}: draft logits")
            N.same(self, (m_old._win.pool, m_new._win.pool), True, f"{what}: window entries")
            mtp = N.mtp_entries(m_new, A.blocks, range(c, c + n))
            self.assertTrue(bool(mtp.abs().sum() > 0), f"{what}: the MTP block wrote")

    def test_aligned_chunk(self):
        self._compare("aligned")

    def test_unaligned_chunk(self):
        self._compare("unaligned")

    def test_chunk_below_one_window(self):
        self._compare("below one window")

    def test_chunk_that_ends_below_one_window(self):
        self._compare("ends below one window")


if __name__ == "__main__":
    unittest.main(verbosity=2)
