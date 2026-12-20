"""The engine picks each step's prompt rows from the memory the KV pool leaves (CPU).

`kv_growth.Grower.attach_budget` hands the engine a ladder of measured step margins and the
room; when the KV the engine needs outgrows the pool, the engine sizes the step for the room
left after the growth and asks for it, and `Grower.tick` maps it at the next forward, never
below the floor rung. The fake mapping library and the probe come from `test_kv_growth`.

Run: ``python -m pytest tests/test_kv_growth_budget.py -q``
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

from tnd import kv_growth as kg  # noqa: E402
from test_kv_growth import MIB, FakeLib, probe  # noqa: E402


class FakeBudget:
    """The engine's prompt-memory API (`_tnd_server.Server.set_prompt_memory_ladder`,
    `set_prompt_memory_room`, `prompt_memory_decision`), recording what it was told."""

    def __init__(self):
        self.ladder, self.floor, self.rooms, self.want, self.asked = None, None, [], 0, 0
        self.reserves = []

    def set_prompt_memory_ladder(self, rungs, floor_rows):
        self.ladder, self.floor = list(rungs), floor_rows

    def set_prompt_memory_room(self, headroom, block_bytes, grow_room, grow_chunk, reserve=0):
        self.rooms.append((headroom, block_bytes, grow_room, grow_chunk))
        self.reserves.append(reserve)

    def prompt_memory_decision(self):
        self.asked += 1
        return (0, self.want)


class _BudgetRig(unittest.TestCase):
    """A grower on the fake mapping library, attached to a `FakeBudget` engine."""

    U = MIB      # as MeasuredMarginTest: 1 U buys 512 blocks of 2 KiB

    def make(self, free, env=None, keep=False, cached=0, no_price_floor="half"):
        """``cached``: allocator cache a release does not return (graph pools).
        ``no_price_floor``: the floor while no step price exists (`Grower.attach`)."""
        lib = FakeLib()
        sp = kg.KvSpace(capacity=16384, blocks=1024, device="cpu", lib=lib)
        sp.tensor((2, 16384, 1024), 1, torch.uint8)
        st = types.SimpleNamespace(free=free, releases=0, blocks=1024, grown=[], caps=[],
                                   engine_blocks=1024)

        def mem(release):
            if release:
                st.releases += 1
            return st.free, 128 * MIB, cached

        def grow(n):            # the device memory the new blocks took: 2 KiB each
            st.grown.append(n)
            st.free -= (n - st.engine_blocks) * 2 * 1024
            st.engine_blocks = n
            return True
        # a line of 1.5 KiB a row: 6 U at the probe's 4,096 rows, 3 U at 2,048
        p = probe(rows=4096, b1=1536, reserve=6 * MIB)
        g = kg.Grower(sp, p, 0.9375, set_blocks=lambda n: setattr(st, "blocks", n), mem=mem,
                      block_size=128)
        b = FakeBudget()
        with mock.patch.dict(os.environ, env or {}, clear=False):
            g.attach(grow, st.caps.append, keep_util_share=keep, why="test", budget=b,
                     no_price_floor=no_price_floor)
        return g, sp, st, b


class DynamicBudgetTest(_BudgetRig):
    """The dynamic budget: the engine picks each step's
    prompt rows from the memory the KV pool leaves; when the KV it needs outgrows the
    pool, the pool grows into the prompt step's margin, never below the floor rung."""

    def test_the_pool_grows_into_the_margin_only_when_the_engine_asks(self):
        U = self.U
        g, sp, st, b = self.make(free=20 * U)
        # the ladder of measured margins and the floor (half the probe's rows)
        self.assertEqual([r for r, _ in b.ladder], [2048, 4096])
        self.assertEqual(b.ladder[-1][1], 6 * U)
        self.assertEqual(b.floor, 2048)
        settled = sp.blocks
        head, block_bytes, room, chunk = b.rooms[-1]
        self.assertGreaterEqual(head, 6 * U, "after the settle a full-budget step fits")
        self.assertEqual(block_bytes, 2 * 1024)
        releases = st.releases
        g.tick()                                     # the engine asks for nothing
        self.assertEqual((st.releases, sp.blocks), (releases, settled))
        b.want = 512                                 # 1 U of blocks
        g.tick()
        self.assertEqual(st.releases, releases + 1, "one release, for the growth")
        self.assertEqual(sp.blocks, settled + 512)
        self.assertEqual(b.rooms[-1][0], head - 1 * U, "the room handed back shrank by it")

    def test_growth_stops_at_the_floor_rung_and_then_the_engine_stops_asking(self):
        U = self.U
        g, sp, st, b = self.make(free=20 * U)
        settled = sp.blocks
        b.want = 1 << 20                             # far more than the margin
        g.tick()
        head = b.rooms[-1][0]
        self.assertGreaterEqual(head, 3 * U, "the 2,048-row floor rung still fits")
        self.assertLess(head, 3 * U + 2 * 1024, "and the rest went to the pool")
        self.assertGreater(sp.blocks, settled)
        g.tick()                                     # asks again: nothing left to map
        self.assertEqual(b.rooms[-1][2], 0, "grow_room 0: the engine stops asking")
        self.assertEqual(st.free, head, "nothing mapped past the floor")

    def test_off_keeps_the_fixed_budget_and_never_asks(self):
        g, sp, st, b = self.make(free=20 * self.U, env={"TND_PROMPT_BUDGET_DYNAMIC": "0"})
        self.assertIsNone(b.ladder)
        g.tick()
        self.assertEqual(b.asked, 0)



class KnifeEdgeTest(_BudgetRig):
    """The knife edge. A demand growth stopped with the room exactly
    at the floor rung (8,192 rows, 3.30 GiB on 1x B200). Serving keeps allocating after
    it (graph recordings for new batch sizes, kernels and buffers a new shape uses
    first), so the next read found the room a few MiB under the floor and every later
    prompt step ran one rung lower: `tr_gate1`, room 3.28 GiB, q_mt 76 steps of 6,144
    rows against 57 of 8,192, 407.7 against 432.6-434.3 out tok/s. The rig: the floor
    rung (2,048 rows) needs 3 U."""

    def test_an_allocation_after_the_growth_keeps_the_floor_rung(self):
        """Fails before the fix: the growth left exactly 3 U, and the 1/8 U taken after it
        put the room under the floor rung for good."""
        U = self.U
        g, sp, st, b = self.make(free=20 * U)
        floor = b.ladder[0][1]
        self.assertEqual(floor, 3 * U)
        st.free -= U // 4                     # serving took 1/4 U outside the pool
        b.want = 1 << 20                      # the KV outgrew the room
        g.tick()
        self.assertGreaterEqual(b.rooms[-1][0], floor + U // 4,
                                "the growth left what serving took since the settle")
        self.assertEqual(b.reserves[-1], U // 4)
        st.free -= U // 8                     # a later allocation, smaller than that
        g.tick()                              # the engine asks again: the room is read again
        self.assertEqual(b.rooms[-1][2], 0, "nothing left to map: the engine stops asking")
        self.assertGreaterEqual(b.rooms[-1][0], floor, "the floor rung still fits")

    def test_with_nothing_taken_since_the_settle_the_growth_still_reaches_the_floor(self):
        """Boundary: no allocation outside the pool since the settle, so no reserve; the pool
        grows down to the floor rung, as before the fix."""
        U = self.U
        g, sp, st, b = self.make(free=20 * U)
        b.want = 1 << 20
        g.tick()
        self.assertEqual(b.reserves[-1], 0, "no reserve")
        self.assertGreaterEqual(b.rooms[-1][0], 3 * U)
        self.assertLess(b.rooms[-1][0], 3 * U + 2 * 1024, "the rest went to the pool")

    def test_a_recording_while_serving_shrinks_the_room_at_once_and_stops_at_the_floor(self):
        """A graph recorded while serving takes device memory outside the allocator. The
        engine's room shrinks by it at once (before, only at the next growth read), and the
        next recording may take the room down to the floor rung at the cost of the largest
        recording seen, no further. 8 U of graph-pool cache stay after every release: the
        old capture rule (free + cache - one full step) alone would let it record."""
        U = self.U
        g, sp, st, b = self.make(free=20 * U)
        st.free -= U // 4
        b.want = 1 << 20
        g.tick()                               # room: the floor and a 1/4 U reserve
        total = 128 * U
        room0 = b.rooms[-1][0]
        self.assertGreaterEqual(g.capture_room(st.free, 8 * U, total), 0, "room to record")
        st.free -= U // 8                      # a recording took 1/8 U
        g.note_capture(U // 8)
        self.assertEqual(b.rooms[-1][0], room0 - U // 8, "the engine sees it now")
        self.assertEqual(b.reserves[-1], U // 4, "with the reserve its growth leaves")
        self.assertGreaterEqual(g.capture_room(st.free, 8 * U, total), 0, "one more fits")
        st.free -= U // 8
        g.note_capture(U // 8)
        self.assertGreaterEqual(b.rooms[-1][0], 3 * U, "the floor rung still fits")
        self.assertLess(g.capture_room(st.free, 8 * U, total), 0,
                        "a third would take the room under the floor: refused")
        g.note_capture(-(U // 8))              # a drop gave 1/8 U back
        self.assertEqual(b.rooms[-1][0], room0 - U // 8)


class KeptShareBudgetTest(_BudgetRig):
    """Under expert or tensor parallelism (and with
    an operator's ``--gpu-memory-utilization``) the pool keeps the GPU share outside
    ``util`` free (`kv_growth_keeps_util_share`). The budget was attached only without
    that share, so an EP rank kept its startup budget for the server's life. It is now
    attached there too, and its room is the free memory less the share. The fake GPU:
    128 U at util 0.9375, so the share is 8 U."""

    def test_with_the_share_kept_the_budget_attaches_and_its_room_leaves_the_share(self):
        U = self.U
        g, sp, st, b = self.make(free=20 * U, keep=True)
        self.assertIsNotNone(b.ladder, "the engine never got a ladder under the kept share")
        self.assertEqual([r for r, _ in b.ladder], [2048, 4096])
        self.assertEqual(g.share, 8 * U)
        # attach grew the pool into 20 - 6 - 8 = 6 U; the room left is one 4,096-row step
        self.assertEqual(st.grown, [1024 + 6 * 512])
        self.assertEqual(b.rooms[-1][0], 6 * U)

    def test_graph_pools_never_buy_the_prompt_room(self):
        """The 4x B300 EP4 case: the room beside
        the share (5 U) is below the top rung (6 U), and 8 U of graph pools stay cached
        after every release. The periodic growth used to count that cache as prompt
        room, map the 5 U, and leave the engine 0: every prompt step at the smallest
        rung (2,048 rows on the node). It now maps nothing and the room stays 5 U."""
        U = self.U
        g, sp, st, b = self.make(free=13 * U, keep=True, cached=8 * U)
        g.every = 1
        for _ in range(3):
            g.tick()
        self.assertEqual(st.grown, [])
        self.assertEqual(b.rooms[-1][0], 5 * U)
        self.assertGreaterEqual(b.rooms[-1][0], b.ladder[0][1], "the 2,048-row rung (3 U) fits")

    def test_the_first_map_leaves_the_captures_price_so_a_full_step_fits(self):
        """Under the kept share the pool maps the
        probe's count less the captures' price before the captures, and settles after
        them. The captures here cost 5 U against a 4 U price (4x B300 EP4: 1.5 GiB over
        13.39 GiB). Mapping the full count first leaves 13 - 8 share = 5 U of room, below
        the 4,096-row rung (6 U); the first map leaves 4 U more free, settle maps 3 U of
        it, and the room is the full rung."""
        U = self.U
        priced = 1024 + 4 * 512                     # the probe's count: 4 U past the rig's map
        first = kg.first_map_blocks(priced, 4 * U, 2 * 1024, keep_util_share=True)
        self.assertEqual(first, 1024, "the 4 U price stays unmapped")
        self.assertEqual(kg.first_map_blocks(priced, 4 * U, 2 * 1024, False), priced,
                         "without the share settle may grow into it: the probe's count")
        self.assertEqual(kg.first_map_blocks(5, 10 * U, 2 * 1024, True), 1, "never 0")
        _, _, _, b_old = self.make(free=13 * U, keep=True)        # full count mapped first
        self.assertEqual(b_old.rooms[-1][0], 5 * U)
        self.assertLess(b_old.rooms[-1][0], b_old.ladder[-1][1], "16,384 rows on the node: no")
        g, sp, st, b = self.make(free=17 * U, keep=True)          # the first map's 4 U free
        self.assertEqual(st.grown, [1024 + 3 * 512], "settle: 17 - 6 step - 8 share = 3 U")
        self.assertEqual(b.rooms[-1][0], 6 * U)
        self.assertGreaterEqual(b.rooms[-1][0], b.ladder[-1][1], "the top rung fits")

    def test_a_growth_never_maps_into_the_kept_share(self):
        """Boundary: the engine asks for far more than the margin; the pool stops at the
        floor rung above the share, not at the floor rung alone."""
        U = self.U
        g, sp, st, b = self.make(free=20 * U, keep=True)
        before = sp.blocks
        b.want = 1 << 20
        g.tick()
        self.assertGreater(sp.blocks, before)
        self.assertGreaterEqual(st.free, 8 * U + 3 * U, "the share and the floor rung stay free")
        self.assertLess(st.free, 8 * U + 3 * U + 2 * 1024, "and the rest went to the pool")
        self.assertEqual(b.rooms[-1][0], st.free - 8 * U)

    def test_a_periodic_growth_hands_the_engine_its_new_room(self):
        """`check` grows the pool into free memory beyond one full prompt step and the
        share; the engine is then told the smaller room, which still holds that step.
        Attach already grew to that line; 4 U freed later are what `check` takes."""
        U = self.U
        g, sp, st, b = self.make(free=20 * U, keep=True)
        before = len(b.rooms)
        st.free += 4 * U
        g.check(force=True)
        self.assertGreater(len(b.rooms), before, "the room was not republished")
        self.assertEqual(b.rooms[-1][0], 6 * U, "the 4,096-row rung (6 U) still fits")


class PricedFloorTest(_BudgetRig):
    """The floor rung comes from the start-up step price when a table exists. 1x H200,
    Qwen3.6, the half-budget floor let growth cut the chunk from 8,192 to
    4,096 rows for +1.5 % of the pool's KV, while the price table had 8,192 rows 10-14 % cheaper
    per prompt token. The ladder here is the real one (rungs of 2,048 rows up to 8,192), a
    rung is 3 U of KV, and the pool is 400 U, so cutting 8,192 to 4,096 frees 6 U = 1.5 %."""

    LADDER = [(r, 3 * (r // 2048) * MIB) for r in (2048, 4096, 6144, 8192)]
    # extra time per prompt token against 8,192 rows: 4,096 costs 12 %
    COST = {2048: 1.25, 4096: 1.12, 6144: 1.06, 8192: 1.0}

    @classmethod
    def step_ms(cls, p):
        return p * cls.COST[p] * 0.001

    def test_growth_keeps_a_chunk_that_is_cheaper_per_token_than_the_kv_it_gains(self):
        pool = 400 * MIB
        floor, why = kg.priced_floor_rows(self.LADDER, 8192, self.step_ms, pool)
        self.assertEqual(floor, 8192, "12 % per token at 4,096 against 1.5 % of the pool")
        self.assertIn("6144-row rung", why)
        self.assertIn("6.0 %", why, "the loss at the rung that stopped the walk")
        # the same prices with a pool 10x smaller: the KV a cut frees is 10x larger, so the
        # walk goes down to 4,096 (15 % against 12 %) and stops at 2,048 (22.5 % against 25 %)
        floor, why = kg.priced_floor_rows(self.LADDER, 8192, self.step_ms, 40 * MIB)
        self.assertEqual(floor, 4096)
        self.assertIn("2048-row rung", why)
        # no usable price at the top rung: today's half
        floor, why = kg.priced_floor_rows(self.LADDER, 8192, lambda p: None, pool)
        self.assertEqual(floor, 4096)
        self.assertIn("no step price", why)
        # the table arrives after `attach_budget` (`price_mixed_routes` runs once the pool has
        # settled): the grower re-hands the engine the ladder with the new floor rung. The rig's
        # ladder is [2048, 4096]; 2,048 rows cost 60 % more per token, far above the KV a cut frees
        g, sp, st, b = self.make(free=20 * self.U)
        self.assertEqual((b.floor, g.floor_rows), (2048, 2048), "half of 4,096 until the price")
        ladder = list(b.ladder)
        self.assertEqual(g.set_step_price(lambda p: p * (1.6 if p == 2048 else 1.0) * 0.001), 4096)
        self.assertEqual((b.floor, g.floor_rows), (4096, 4096))
        self.assertEqual(b.ladder, ladder, "the ladder itself is unchanged")
        self.assertEqual(g.floor_bytes, 6 * self.U, "growth now leaves the 4,096-row step's room")

    def test_a_flat_price_walks_to_the_lowest_rung_and_an_explicit_floor_wins(self):
        floor, why = kg.priced_floor_rows(self.LADDER, 8192, lambda p: p * 0.001, 400 * MIB)
        self.assertEqual(floor, 2048, "no loss per token: growth may cut the chunk to the lowest rung")
        self.assertIn("every rung down to 2048 rows", why)
        # without a price the floor is what it was: half the budget, the env value, one rung at least
        self.assertEqual(kg.budget_floor_rows(16384, env={}), 8192)
        self.assertEqual(kg.budget_floor_rows(16384, env={"TND_PROMPT_BUDGET_FLOOR": "4096"}), 4096)
        self.assertEqual(kg.budget_floor_rows(3000, env={}), kg.BUDGET_RUNG_ROWS)
        # `TND_PROMPT_BUDGET_FLOOR` beats the price: the 60 % loss would raise the floor to 4,096
        with mock.patch.dict(os.environ, {"TND_PROMPT_BUDGET_FLOOR": "2048"}, clear=False):
            g, sp, st, b = self.make(free=20 * self.U)
            self.assertEqual(g.set_step_price(lambda p: p * (1.6 if p == 2048 else 1.0) * 0.001), 2048)
        self.assertEqual((b.floor, g.floor_rows, g.floor_bytes), (2048, 2048, 3 * self.U))
        # a grower with no budget attached (a fixed budget) has no floor to move
        g2, *_ = self.make(free=20 * self.U, env={"TND_PROMPT_BUDGET_DYNAMIC": "0"})
        self.assertIsNone(g2.set_step_price(lambda p: p * 0.001))

    def test_a_hybrid_model_keeps_its_top_rung_where_the_top_rung_has_no_price(self):
        """ (1x H200, Qwen3.6): the table had no price at 8,192 rows, so the
        floor fell to half and growth cut every later chunk to 4,096. ``no_price_floor="top"``
        (a hybrid linear-attention model) keeps the top rung; ``"half"`` keeps today's floor."""
        pool = 400 * MIB
        floor, why = kg.priced_floor_rows(self.LADDER, 8192, lambda p: None, pool,
                                          no_price_floor="top")
        self.assertEqual(floor, 8192)
        self.assertIn("no step price at the 8192-row top rung", why)
        self.assertIn("the 2026-12-16 run", why)
        self.assertIn("the 2026-12-15 run", why)
        # a price at the top rung still decides: the 40 MiB pool walks down to 4,096, as above
        floor, _ = kg.priced_floor_rows(self.LADDER, 8192, self.step_ms, 40 * MIB,
                                        no_price_floor="top")
        self.assertEqual(floor, 4096, "the price walks down; only a missing price keeps the top")
        # the grower: the rig's ladder is [2048, 4096], half is 2,048, the top 4,096; the top holds
        # before the table (an EP or TP start never gets one) and where the table lacks the top
        g, sp, st, b = self.make(free=20 * self.U, no_price_floor="top")
        self.assertEqual((b.floor, g.floor_rows, g.floor_bytes), (4096, 4096, 6 * self.U))
        self.assertEqual(g.set_step_price(lambda p: None), 4096)
        self.assertEqual((b.floor, g.floor_rows), (4096, 4096))
        g, sp, st, b = self.make(free=20 * self.U)
        self.assertEqual(g.set_step_price(lambda p: None), 2048, "half is the default")
        # `TND_PROMPT_BUDGET_FLOOR` still wins, and a mode that is neither is refused
        with mock.patch.dict(os.environ, {"TND_PROMPT_BUDGET_FLOOR": "2048"}, clear=False):
            g, sp, st, b = self.make(free=20 * self.U, no_price_floor="top")
            self.assertEqual((b.floor, g.floor_rows), (2048, 2048))
        with self.assertRaises(ValueError):
            self.make(free=20 * self.U, no_price_floor="quarter")


if __name__ == "__main__":
    unittest.main()
