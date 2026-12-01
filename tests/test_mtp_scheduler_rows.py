"""What the REAL C++ scheduler (`EngineCore`, prefix cache on) hands a drafting
model in the two situations of the 2026-11-13 MTP reject-flag read. No torch, no
model: the batches only. Runs wherever the compiled core imports (here: the WSL
build, ``TND_BUILD_DIR=/root/tnd-build``); skips otherwise.

  * H1's precondition: a request that finishes frees its draft slot and the next
    admitted request takes the SAME slot (last in, first out). When the prefix
    cache covers that request's prompt to its last token, its first row is ONE
    token, at the first uncached position, labelled prefill (``num_prefills`` 1,
    ``num_decodes`` 0, ``spec_k`` 0). The model runs that row in decode form; the
    model now clears the slot's reject flag for every prefill-region row
    (`V4ForCausalLM._clear_admitted_reject`, tests/test_v4_mtp_reject_flag.py).
  * A drafting request preempted and resumed replays its output tail as one
    prefill row. The speculative fold advances that row by its length, as every
    row without drafts (``SchedulerCore::advance_scheduled_rows_``); before
    2026-11-13 it advanced by the accepted count (1), and the next step replayed
    the tail again from one token further.

    TND_BUILD_DIR=/root/tnd-build python3 tests/test_mtp_scheduler_rows.py
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (os.environ.get("TND_BUILD_DIR"), "build_t28", "build"):
    if _cand:
        _p = _cand if os.path.isabs(_cand) else os.path.join(_HERE, "..", _cand)
        if os.path.isdir(_p):
            sys.path.insert(0, _p)
            sys.path.insert(0, os.path.join(_p, "tnd"))

import numpy as np  # noqa: E402

try:
    from _paged_core import EngineCore  # noqa: E402
except ImportError:
    try:
        from tnd._paged_core import EngineCore  # noqa: E402
    except ImportError:
        EngineCore = None

BS = 16


def rows_of(b) -> list:
    """``[(req, first position, tokens, spec_k, slot)]`` per row of a batch."""
    n = int(b.get("num_reqs", 0) or 0)
    if not n:
        return []
    qsl = np.asarray(b["query_start_loc"])[:n + 1]
    pos = np.asarray(b["positions"])
    return [(int(b["req_ids"][i]), int(pos[qsl[i]]), int(qsl[i + 1] - qsl[i]),
             int(b["spec_k"][i]), int(b["spec_slots"][i])) for i in range(n)]


def fold(e, b, finished=()):
    """The speculative fold of a step that accepted no draft: one token per row."""
    n = int(b.get("num_reqs", 0) or 0)
    if not n:
        return e.step_initial()
    ids = np.asarray(b["req_ids"])[:n].astype(np.uint64)
    acc = np.ones(n, np.int32)
    fin = np.array([int(r) in finished for r in ids], bool)
    return e.step(ids, np.full(n, 7, np.int32), fin,
                  np.asarray(b["req_indices"])[:n].astype(np.int32), acc,
                  np.arange(n + 1, dtype=np.int32))


@unittest.skipUnless(EngineCore is not None, "the compiled core (_paged_core) is not built here")
class SchedulerRowsTest(unittest.TestCase):

    def test_a_cache_hit_first_row_is_one_prefill_token_on_the_freed_slot(self):
        """The row shape the reject-flag fix relies on (`_clear_admitted_reject`,
        tests/test_v4_mtp_reject_flag.py): a new request's one-token first row is
        labelled prefill and takes the freed slot. The scheduler already behaved
        this way before that fix; this test pins it, it reproduces no defect."""
        e = EngineCore(64, BS, 4, 256, 16, True)
        prompt = np.arange(100, 132, dtype=np.int32)                # two full blocks
        e.add_request(1, prompt, 1, num_spec_tokens=1)               # C: the cold prefill
        b = fold(e, e.step_initial())
        self.assertEqual([], rows_of(b), "C finished")
        e.add_request(2, np.arange(200, 220, dtype=np.int32), 2, num_spec_tokens=1)   # A
        b = e.step_initial()
        a_slot = rows_of(b)[0][4]
        while rows_of(b):
            b = fold(e, b)
        e.add_request(3, np.concatenate([prompt, [5]]).astype(np.int32), 4,
                      num_spec_tokens=1)                             # B: 32 cached + 1
        b = e.step_initial()
        self.assertEqual([(3, 32, 1, 0, a_slot)], rows_of(b))
        self.assertEqual((0, 1), (int(b["num_decodes"]), int(b["num_prefills"])),
                         "the one-token first row sits in the prefill region")

    def test_a_resumed_replay_row_advances_by_its_length(self):
        """Two drafting requests on a pool too small for both: request 2 is
        preempted, re-admitted, and replays its outputs in one row. The next
        row starts where the replay ended and is a verify row with a draft."""
        e = EngineCore(8, BS, 2, 256, 8, False)
        e.add_request(1, np.arange(100, 130, dtype=np.int32), 40, num_spec_tokens=1)
        e.add_request(2, np.arange(200, 230, dtype=np.int32), 60, num_spec_tokens=1)
        b, rows2 = e.step_initial(), []
        for _ in range(60):
            rows = rows_of(b)
            if not rows:
                break
            rows2 += [r for r in rows if r[0] == 2]
            b = fold(e, b)
        replays = [k for k, r in enumerate(rows2) if r[1] >= 30 and r[2] > 2]
        self.assertEqual(1, len(replays), f"request 2 replays its tail once: {rows2}")
        (_, p0, n0, k0, _), (_, p1, n1, k1, _) = rows2[replays[0]], rows2[replays[0] + 1]
        self.assertEqual((0, p0 + n0, 2, 1), (k0, p1, n1, k1),
                         "the replay keeps no drafts; the next row verifies at its end")

if __name__ == "__main__":
    unittest.main(verbosity=2)
