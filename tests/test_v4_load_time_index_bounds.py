"""Two load-time `index out of bounds` asserts that ended every one-GPU DeepSeek-V4 start (CPU).

Both were first seen on a GPU, on 2026-11-11, in the `agent-replicas-b200` benchmark contract (one `tnd-serve` per
B200, `--max-blocks-per-seq 2126`), and both are index arithmetic a CPU reproduces. A device-side assert ends the CUDA
context, so the `except` around each of these steps did not save the server: the next device call raised.

1. MTP, the first decode graph capture (8x B200). Since the MTP state is keyed
   by the request slot it has `max_num_seqs + 1` entries. The model runner's own capture (`cuda_graph.py` `_capture`)
   passes no slots, so `_spec_key` fell back to the first block id, and the capture's dummy rows carry the trash block,
   whose id is the block pool's size: `_spec_reject[b0]` read past the array, once per row.

2. The selecting decode graphs' price run (4x B200, MTP off). `_SelectGraphs.measure` runs a
   real-looking row at the last position of each lane width. The widest lane is the first context bucket that HOLDS the
   block table, so with 2,126 blocks of 128 (272,128 tokens) it is the 524,288 bucket and the row sat at block 4,095 of
   2,126. `V4PagedCompressor.plan` clamps its block lookups when it is graph safe, except the closed entry's write
   block, which gathered past the table.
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

from test_v4_mtp_spec import BS, _Cache, mtp_model  # noqa: E402
from tnd.models import deepseek_v4_runner as R  # noqa: E402
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor  # noqa: E402

SLOTS = 4            # the engine's max_num_seqs; the block pool (`_Cache.num_blocks`, 8) is larger, as on a server


def capture_forward(m, rows):
    """The forward `cuda_graph.py` `_capture` runs: dummy rows (token 1, position 0, slot -1, block table 0). Since the
    merge with perf/mtp (648a0c0f) the capture hands every dummy row the trash slot (`_capture_spec_kwargs`), and a
    slot-keyed MTP forward without slots raises (`_need_spec_slots`) instead of keying the trash slot."""
    slots = m._trash_slots(rows, torch.device("cpu"))
    kw = {} if slots is None else {"spec_slots": slots}
    return m(torch.ones(rows, dtype=torch.long), torch.zeros(rows, dtype=torch.long), kv_cache=_Cache(),
             slot_mapping=torch.full((rows,), -1), block_table=torch.zeros(rows, 1, dtype=torch.long),
             query_start_loc=torch.arange(rows + 1), num_decodes=rows, num_prefills=0, max_seq_len=0, **kw)


class MtpCaptureWithoutSlotsTest(unittest.TestCase):

    def test_the_runners_capture_forward_runs_on_slot_keyed_state(self):
        """THE BUG. Before the fix this raised `index 8 is out of bounds for dimension 0 with size 5`."""
        m = mtp_model()
        m.set_spec_slot_space(SLOTS)
        out = capture_forward(m, 2)
        self.assertEqual(2, out.shape[0])
        self.assertEqual(SLOTS + 1, m._spec_draft.numel(), "slot space + the trash slot")
        self.assertLess(SLOTS, _Cache.num_blocks, "the trash block id is past the slot-keyed state, as on a server")

    def test_dummy_rows_write_only_the_trash_slot(self):
        """The boundary: the last entry is the trash slot, and no request's draft or reject flag changes."""
        m = mtp_model()
        m.set_spec_slot_space(SLOTS)
        capture_forward(m, 1)                           # binds the arenas and the speculative state
        m._spec_draft[:SLOTS] = torch.arange(100, 100 + SLOTS)
        m._spec_reject[:SLOTS] = 1
        capture_forward(m, 2)
        self.assertEqual(list(range(100, 100 + SLOTS)), m._spec_draft[:SLOTS].tolist())
        self.assertEqual([1] * SLOTS, m._spec_reject[:SLOTS].tolist())
        self.assertEqual(SLOTS, m._spec_trash_slot)

    def test_the_key_without_slots_is_the_trash_slot_only_on_slot_keyed_state(self):
        m = mtp_model()
        bt = torch.tensor([[3, 4], [5, 6]])
        self.assertEqual([3, 5], m._spec_key(bt, None).tolist(), "block keyed: the first block id, as before")
        m.set_spec_slot_space(SLOTS)
        capture_forward(m, 1)
        # Under MTP a forward without slots is an error (perf/mtp `_need_spec_slots`), not the trash slot.
        with self.assertRaisesRegex(ValueError, "no spec_slots"):
            m._spec_key(bt, None)
        self.assertEqual([1, 2], m._spec_key(bt, torch.tensor([1, 2], dtype=torch.int32)).tolist())
        # Slot-keyed state with MTP off (request slots only): the trash slot, as 18be8392 made it.
        with mock.patch.object(type(m), "spec_active", new_callable=mock.PropertyMock, return_value=False):
            self.assertEqual([SLOTS, SLOTS], m._spec_key(bt, None).tolist())

    def test_the_runners_graphs_replay_under_slot_keyed_mtp(self):
        """Those graphs take the request slots (`CUDAGraphRunner._capture_spec_kwargs`,
        `_populate_spec_slots`), so slot-keyed MTP does not send their steps to the eager path."""
        m = mtp_model()
        self.assertTrue(m.cuda_graph_ok(m.graph_ctx_limit), "block keyed: unchanged")
        m.set_spec_slot_space(SLOTS)
        self.assertTrue(m.spec_slots_available, "the forward takes spec_slots, which the graph feeds")
        self.assertTrue(m.cuda_graph_ok(1))
        self.assertTrue(m.cuda_graph_ok(m.graph_ctx_limit))
        self.assertFalse(m.cuda_graph_ok(m.graph_ctx_limit + 1), "past the limit: not this graph")

    def test_the_verify_graph_still_replays_under_slot_keyed_mtp(self):
        """`_VerifyGraphs` takes `spec_slots`, so the runner's refusal above must not reach it:
        asking `cuda_graph_ok` sent every verify step at or under the limit to `_verify_rows`."""
        m = mtp_model()
        m.set_spec_slot_space(SLOTS)
        self.assertEqual((True, None), m._verify_graph_kmax(1))
        self.assertEqual((True, None), m._verify_graph_kmax(m.graph_ctx_limit))
        # one token past the limit: the non-selecting graph no longer covers it
        replay, kmax = m._verify_graph_kmax(m.graph_ctx_limit + 1)
        self.assertFalse(m.plain_graph_ctx_ok(m.graph_ctx_limit + 1))
        self.assertEqual(replay, kmax is not None and m._comps is not None and "index" in m._comps)


def _priced(cols, rope=1 << 20, ratio=4):
    stack = types.SimpleNamespace(_rope_plain=torch.empty(rope, 0), _rope_compressed=torch.empty(rope, 0))
    return types.SimpleNamespace(stack=stack, _win=types.SimpleNamespace(block_size=BS), _indexed_ratio=lambda: ratio)


def _lanes(cols, limit=2051, ratio=4):
    """`V4ForCausalLM.select_graph_keys`' lane widths for a table of ``cols`` blocks."""
    m = types.SimpleNamespace(_select_graphs=types.SimpleNamespace(buckets=[1]), graph_ctx_limit=limit,
                              _indexed_ratio=lambda: ratio)
    # perf/mtp moved the width arithmetic into `_select_lane_widths` (verify graphs share it)
    m._select_lane_widths = lambda c, b: R.V4ForCausalLM._select_lane_widths(m, c, b)
    # the selecting widths only: None is the non-selecting lane
    return sorted({w for _, w in R.V4ForCausalLM.select_graph_keys(m, cols, BS) if w is not None})


class SelectPricePositionTest(unittest.TestCase):
    CONTRACT_COLS = 2126                 # --max-blocks-per-seq 2126: 272,128 tokens, not a context bucket

    def setUp(self):
        patch = mock.patch.dict(os.environ, {"TND_V4_SELECT_GRAPHS": "1"})
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("TND_V4_SELECT_GRAPH_CTX", None)

    def test_the_widest_lane_is_priced_inside_the_table(self):
        """THE BUG. The widest lane of a 2,126-block table serves contexts up to 524,288; its row ran at 524,287."""
        lanes = _lanes(self.CONTRACT_COLS)
        self.assertEqual(131072, lanes[-1])
        at = R._SelectGraphs.price_position(_priced(self.CONTRACT_COLS), lanes[-1], self.CONTRACT_COLS)
        self.assertEqual(self.CONTRACT_COLS * BS - 1, at)
        for kmax in lanes:
            at = R._SelectGraphs.price_position(_priced(self.CONTRACT_COLS), kmax, self.CONTRACT_COLS)
            self.assertLess(at // BS, self.CONTRACT_COLS, f"lane {kmax}")

    def test_a_lane_inside_the_table_and_a_short_rope_table_keep_their_position(self):
        """The boundaries: a lane the table holds is priced at its own last position, a table that IS a bucket at
        its last block, and the RoPE tables still bound it."""
        self.assertEqual(65536 * 4 - 1, R._SelectGraphs.price_position(_priced(2126), 65536, 2126))
        self.assertEqual(4096 * BS - 1, R._SelectGraphs.price_position(_priced(4096), 131072, 4096))
        self.assertEqual(999, R._SelectGraphs.price_position(_priced(2126, rope=1000), 65536, 2126))
        self.assertEqual(0, R._SelectGraphs.price_position(_priced(2126, rope=0), 65536, 2126))

    def test_a_graph_safe_plan_past_the_table_stays_in_bounds(self):
        """What would have caught it on a CPU: the plan a graph runs, at a position the table does not hold."""
        cols = 4
        bt = torch.full((1, cols), 7, dtype=torch.long)
        past = torch.tensor([cols * BS * 2 - 1])
        for ratio in (4, 128):
            c = V4PagedCompressor(n_layers=1, num_blocks=8, block_size=BS, ratio=ratio, width=8, device="cpu")
            c.plan(bt, past, graph_safe=True, need_entries=False)
            with self.assertRaises(IndexError, msg="the eager plan still refuses it"):
                c.plan(bt, past, graph_safe=False, need_entries=False)

    def test_the_clamp_changes_nothing_inside_the_table(self):
        bt = torch.tensor([[3, 5, 6, 7], [1, 2, 4, 0]])
        pos = torch.tensor([4 * BS - 1, 2 * BS])          # the table's last position, and a block's first
        for ratio in (4, 128):
            c = V4PagedCompressor(n_layers=1, num_blocks=8, block_size=BS, ratio=ratio, width=8, device="cpu")
            safe = c.plan(bt, pos, graph_safe=True, need_entries=False)
            eager = c.plan(bt, pos, graph_safe=False, need_entries=False)
            for k, v in eager.items():
                if torch.is_tensor(v):
                    self.assertTrue(torch.equal(v, safe[k]), f"ratio {ratio}: {k}")


if __name__ == "__main__":
    unittest.main()
