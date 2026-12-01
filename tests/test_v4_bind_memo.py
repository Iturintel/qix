"""The per-step binds of DeepSeek-V4-Flash skip a step whose map would not change
.

`V4ForCausalLM.bind_window_planes` rebuilds the block -> plane map and
`bind_request_slots` points the step's blocks at their request rings once per step,
before the forward. A served decode step on one B200 spent ~0.2 ms of device time on
the plane map alone: ~40 small kernels and three copies, though a decode row moves
to a new block once every 128 tokens. Both binds now remember their last inputs and
return when the new ones are equal. These tests pin that:

1. an unchanged plane bind is skipped and the map is the one a fresh bind writes;
   a row that enters a new block binds again;
2. any other writer of the map (a step with no plane table) clears the memo, so the
   next bind runs (without it the map would stay empty and the window would be read
   from the trash row);
3. an unchanged ring bind is skipped, a row that starts a block is never skipped,
   and the logits of a decode script equal the ones with the memo off.

CPU only.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import test_v4_request_ring as RR  # noqa: E402
import test_v4_window_planes as WP  # noqa: E402

BS = WP.BS


def _planes_model():
    m = WP._model(WP.PLANES)
    m._window(WP._Cache(), "cpu", torch.float32)
    return m


BT = np.array([[3, 5, 8, 0], [9, 11, 0, 0]], dtype=np.int32)
PT = np.array([[7, 8, -1, -1], [-1, 10, -1, -1]], dtype=np.int32)


def _slots(*pos_blocks):
    """One decode token per row: (block, offset) -> slot."""
    return np.array([b * BS + o for b, o in pos_blocks], dtype=np.int64)


class PlaneBindMemoTest(unittest.TestCase):
    def test_an_unchanged_bind_is_skipped_and_the_map_stays_exact(self):
        m = _planes_model()
        m.bind_window_planes(BT, PT, _slots((5, 10), (11, 3)), max_seq_len=512)
        self.assertEqual(m.plane_binds_skipped, 0)
        first = m._win.b2p.clone()
        # the next decode step: same blocks, the next offset in each
        m.bind_window_planes(BT, PT, _slots((5, 11), (11, 4)), max_seq_len=512)
        self.assertEqual(m.plane_binds_skipped, 1)
        self.assertTrue(torch.equal(m._win.b2p, first))
        # row 0 enters block 8, which has no plane: a stage, so the map changes
        sm = _slots((8, 0), (11, 5))
        m.bind_window_planes(BT, PT, sm, max_seq_len=512)
        self.assertEqual(m.plane_binds_skipped, 1)
        fresh = _planes_model()
        fresh.bind_window_planes(BT, PT, sm, max_seq_len=512)
        self.assertTrue(torch.equal(m._win.b2p, fresh._win.b2p))
        self.assertEqual(int(m._win.b2p[8]), WP.PLANES)        # the first stage
        # a shorter reach trims a column off: another table, so it binds
        m.bind_window_planes(BT, PT, sm, max_seq_len=3 * BS)
        self.assertEqual(m.plane_binds_skipped, 1)

    def test_a_bind_without_the_stage_pass_writes_the_same_map(self):
        """Every written block has a plane: the stage pass is skipped and the map equals
        the full bind's. A written block with no plane still takes the stage pass."""
        planed = _slots((5, 10), (11, 3))                   # blocks 5 and 11: planes 8 and 10
        m = _planes_model()
        m.bind_window_planes(BT, PT, planed, max_seq_len=512)
        self.assertEqual(m.plane_stage_skips, 1)
        full = _planes_model()
        full._win.bind_planes(torch.from_numpy(BT[:, :4].copy()), torch.from_numpy(PT[:, :4].copy()),
                              torch.from_numpy(planed))
        self.assertTrue(torch.equal(m._win.b2p, full._win.b2p))
        m.bind_window_planes(BT, PT, _slots((8, 0), (11, 4)), max_seq_len=512)   # block 8: no plane
        self.assertEqual(m.plane_stage_skips, 1)
        self.assertEqual(int(m._win.b2p[8]), WP.PLANES)

    def test_another_writer_clears_the_memo(self):
        m = _planes_model()
        sm = _slots((5, 10), (11, 3))
        m.bind_window_planes(BT, PT, sm, max_seq_len=512)
        want = m._win.b2p.clone()
        m.bind_window_planes(None, None)                    # a probe step: every block to -1
        self.assertTrue(bool((m._win.b2p == -1).all()))
        m.bind_window_planes(BT, PT, sm, max_seq_len=512)  # the same arrays as the first bind
        self.assertEqual(m.plane_binds_skipped, 0)
        self.assertTrue(torch.equal(m._win.b2p, want))
        m.unbind_kv_cache()                                 # the memo must not keep the store
        self.assertIsNone(m._plane_bind_key)


class RingBindMemoTest(unittest.TestCase):
    def _script(self, memo: bool):
        """Two requests: prompts of 130 and 5 tokens, then decode steps that cross a
        block end (request 0 at 130.., 255 -> 256). Returns the logits of every step."""
        m = RR._model(ring=True)
        if not memo:
            bind = m.bind_request_slots

            def no_memo(*a, **k):
                m._ring_bind_key = None
                return bind(*a, **k)
            m.bind_request_slots = no_memo
        g = torch.Generator().manual_seed(1)
        tok = lambda n: torch.randint(0, RR.VOCAB, (n,), generator=g).tolist()  # noqa: E731
        outs = [RR._call(m, [RR._row(0, tok(130), 0, [3, 4, 6]), RR._row(1, tok(5), 0, [9])])]
        p0, p1 = 130, 5
        for _ in range(3):                                  # inside one block: skippable
            outs.append(RR._call(m, [RR._row(0, tok(1), p0, [3, 4, 6]), RR._row(1, tok(1), p1, [9])]))
            p0, p1 = p0 + 1, p1 + 1
        p0 = 2 * RR.BS - 1                                   # jump request 0 to the block end
        outs.append(RR._call(m, [RR._row(0, tok(1), p0, [3, 4, 6]), RR._row(1, tok(1), p1, [9])]))
        outs.append(RR._call(m, [RR._row(0, tok(1), p0 + 1, [3, 4, 6]), RR._row(1, tok(1), p1 + 1, [9])]))
        return m, outs

    def test_unchanged_ring_binds_are_skipped_and_change_nothing(self):
        m, got = self._script(memo=True)
        ref_m, ref = self._script(memo=False)
        self.assertEqual(ref_m.ring_binds_skipped, 0)
        self.assertGreaterEqual(m.ring_binds_skipped, 2)
        for a, b in zip(got, ref):
            self.assertTrue(torch.equal(a, b))

    def test_a_row_that_starts_a_block_is_never_skipped(self):
        m = RR._model(ring=True)
        bs = RR.BS
        RR._call(m, [RR._row(0, [i % RR.VOCAB for i in range(bs)], 0, [3, 4])])  # the window exists now
        n = m.ring_binds_skipped
        # position bs starts block 4: its ring is reset, twice in a row
        m.bind_request_slots(np.array([[3, 4]]), np.array([0]), np.array([bs]), np.array([1]))
        m.bind_request_slots(np.array([[3, 4]]), np.array([0]), np.array([bs]), np.array([1]))
        self.assertEqual(m.ring_binds_skipped, n)
        m.bind_request_slots(np.array([[3, 4]]), np.array([0]), np.array([bs + 1]), np.array([1]))
        m.bind_request_slots(np.array([[3, 4]]), np.array([0]), np.array([bs + 2]), np.array([1]))
        # the bind at bs already bound block 4 and reset its ring: both are skipped
        self.assertEqual(m.ring_binds_skipped, n + 2)


if __name__ == "__main__":
    unittest.main()
