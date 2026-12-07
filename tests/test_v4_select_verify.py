"""The MTP VERIFY step has a graph-safe SELECTING form, and speculative
decoding stays lossless through it (V4 selecting
decode graphs, row 5).

WHY THESE TESTS EXIST. With MTP on, the decode step is the verify step
(`V4ForCausalLM._decode_pairs`): two rows per sequence, group-major, through
one `_decode_paged(groups=2)`. Past `graph_ctx_limit` its CSA layers select,
and before this change `_VerifyGraphs` replayed only under the limit, so at
32k-token prompts every verify step ran eagerly. B300's per-GPU target needs
MTP on (parent plan Step 5), so the verify step needs the selecting graph the
plain decode step got. `_verify_rows(select_kmax=)` is that graph's region.

On the CPU these tests hold:

* the selecting verify rows make no host read and equal the eager verify
  rows: logits, drafts, and the per-sequence spec state they leave;
* its capture warmup (every row a dummy) touches no live state;
* the whole speculative chain stays lossless -- the plain greedy tokens,
  then the same logits after it -- when EVERY verify step past the limit runs
  through the graph-safe selecting form, for the model's own drafts, every
  draft right (every step accepts) and every draft wrong (every step rolls
  back). This is `test_v4_mtp_spec.MTPSpecTest` rerun through the new region.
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

from test_v4_mtp_spec import (  # noqa: E402
    BS, BT, VOCAB, MTPSpecTest, _slot, mtp_model, prefill)
from test_v4_cuda_graph_safety import forbid_host_reads, forbid_host_scalar_writes  # noqa: E402
from tnd.models import deepseek_v4_runner as runner_mod  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402

RATIO = 4
# The spec chain runs to context ~147 (prompt 10 + 135 new + the draft row);
# one bucket holds all of it.
CHAIN_BUCKET = 256


class GraphSafeSelectingVerifyRowsTest(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(11)
        self.prompt = torch.randint(0, VOCAB, (44,)).tolist()   # 11 entries > index_topk 2

    def rows(self, p):
        return (torch.tensor([int(self.prompt[-1])]), torch.tensor([p, p + 1]),
                torch.tensor([_slot(p), _slot(p + 1)]))

    def test_selecting_verify_rows_equal_the_eager_rows(self):
        a, b = mtp_model(), mtp_model()
        for mm in (a, b):
            prefill(mm, self.prompt)
        p = len(self.prompt)
        self.assertGreater(p + 2, a.graph_ctx_limit, "the verify step must select")
        ids0, pos_g, sl_g = self.rows(p)
        want, d_want, acc_want, em_want = b._verify_rows(ids0, pos_g, sl_g, BT,
                                                         max_seq_len=p + 2)
        with forbid_host_reads(), forbid_host_scalar_writes():
            got, d_got, acc_got, em_got = a._verify_rows(ids0, pos_g, sl_g, BT, 0,
                                                         select_kmax=64 // RATIO)
        self.assertTrue(torch.equal(acc_got, acc_want), "the accept decisions differ")
        self.assertTrue(torch.equal(em_got, em_want), "the emitted tokens differ")
        self.assertTrue(torch.equal(d_got, d_want), "the verified drafts differ")
        self.assertTrue(torch.equal(got.argmax(-1), want.argmax(-1)))
        rel = (got - want).norm() / want.norm()
        self.assertLess(float(rel), 1e-4, f"rel-L2 {float(rel):.2e}")
        self.assertTrue(torch.equal(a._spec_draft, b._spec_draft), "next drafts differ")
        self.assertTrue(torch.equal(a._spec_reject, b._spec_reject), "reject flags differ")
        self.assertEqual([0, 0], a._comps["index"].select_faults.tolist())

    def test_the_selecting_verify_warmup_touches_no_live_state(self):
        a = mtp_model()
        prefill(a, self.prompt)                  # blocks 1 and 2 are live
        comps = a._comps
        before = {k: (c.m.clone(), c.l.clone(), c.acc.clone(), c.entries.clone())
                  for k, c in comps.items()}
        pool_before = a._win.pool.clone()
        draft_before = a._spec_draft[:-1].clone()
        g = runner_mod._VerifyGraphs([4])
        buf = g._alloc(a, 4, BT)
        with forbid_host_reads(), forbid_host_scalar_writes():
            for _ in range(2):
                logits, d, _acc, _em = a._verify_rows(buf["ids0"], buf["pos_g"], buf["sl_g"],
                                                      buf["bt1"], 0, select_kmax=64 // RATIO)
        self.assertEqual((8, VOCAB), tuple(logits.shape))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual([0, 0], comps["index"].select_faults.tolist())
        for k, c in comps.items():
            for name, x, y in zip(("m", "l", "acc", "entries"), before[k],
                                  (c.m, c.l, c.acc, c.entries)):
                self.assertTrue(torch.equal(x[:, :-1], y[:, :-1]),
                                f"arena {k}.{name} changed outside the trash block")
        n_live = a._trash_block * BS
        self.assertTrue(torch.equal(pool_before[:, :n_live], a._win.pool[:, :n_live]),
                        "the window arena changed outside the trash block")
        self.assertTrue(torch.equal(draft_before, a._spec_draft[:-1]),
                        "a dummy row wrote a live sequence's draft")


_ORIG_VERIFY_ROWS = V4ForCausalLM._verify_rows


class LosslessThroughTheSelectingVerifyTest(MTPSpecTest):
    """`MTPSpecTest`'s three regimes, with every verify step past the limit
    run through `_verify_rows(select_kmax=)` under the host-read guards --
    what a `_VerifyGraphs` selecting replay executes."""

    calls = 0

    def _run(self, force):
        cls = type(self)

        def selecting(model, ids0, pos_g, sl_g, bt1, max_seq_len, select_kmax=None):
            if select_kmax is None and int(max_seq_len) > model.graph_ctx_limit:
                cls.calls += 1
                with forbid_host_reads(), forbid_host_scalar_writes():
                    return _ORIG_VERIFY_ROWS(model, ids0, pos_g, sl_g, bt1, 0,
                                             select_kmax=CHAIN_BUCKET // RATIO)
            return _ORIG_VERIFY_ROWS(model, ids0, pos_g, sl_g, bt1, max_seq_len,
                                     select_kmax=select_kmax)

        before = cls.calls
        with mock.patch.object(V4ForCausalLM, "_verify_rows", selecting):
            out = super()._run(force)
        self.assertGreater(cls.calls, before, "no verify step took the selecting form")
        return out


class VerifyGraphKeyTest(unittest.TestCase):
    """The replay decision in `_decode_pairs`, without a GPU: which key a step
    would replay, from host ints only."""

    def setUp(self):
        self.m = mtp_model()
        self.lim = self.m.graph_ctx_limit

    def test_the_family_off_keeps_todays_decision(self):
        with mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "0"}):
            self.assertTrue(self.m.cuda_graph_ok(self.lim))
            self.assertFalse(self.m.cuda_graph_ok(self.lim + 1))
            self.assertIsNone(self.m.select_kmax_for(self.lim + 1))

    def test_past_the_limit_the_width_covers_the_draft_row(self):
        env = {"TND_V4_SELECT_GRAPHS": "1", "TND_V4_SELECT_GRAPH_CTX": "64"}
        with mock.patch.dict(os.environ, env):
            p = 61                                     # rows at 61 and 62; max_seq_len p + 2
            kmax = self.m.select_kmax_for(p + 2)
        self.assertEqual(64 // RATIO, kmax)
        self.assertGreaterEqual(kmax, (p + 1 + 1) // RATIO, "the draft row's entries fit")


if __name__ == "__main__":
    unittest.main()
