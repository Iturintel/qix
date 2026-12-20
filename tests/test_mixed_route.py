"""The route of a mixed step (whole or split), chosen per step from a price measured at load (CPU).

`tnd.mixed_route.RoutePrice` holds, per context bucket, the GPU ms of a dummy mixed step of each
(prompt tokens, decode rows) grid point by each route; `MixedRouteChooser` takes the cheaper
price, with a 3 % margin toward the static rule, and corrects a cell's price online only when
both routes were served there and differ clearly, by at most x1.15
. In a cell whose two prices are tied it takes the other
route on a bounded number of steps, so the correction has both routes to compare. Prices and step
times are injected; no GPU.

Run: ``python -m pytest tests/test_mixed_route.py -q``
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from tnd import mixed_route as mr  # noqa: E402
from tnd.mixed_route import MixedRouteChooser, RoutePrice, mixed_route_mode  # noqa: E402

P_GRID = [256, 2048, 4096, 8192, 16384]
D_GRID = [2, 8, 32, 128]
DEEP = 262144


def whole_ms(p, d, c):
    """Short contexts: the whole step wins large prompt parts (the split runs every dense GEMM
    and MoE layer a second time for the decode rows); deep contexts: the split wins by 10 %."""
    return (20.0 + 22.0 * p / 1000 + 0.10 * d) * (3.0 if c >= DEEP else 1.0)


def split_ms(p, d, c):
    if c >= DEEP:
        return 0.9 * whole_ms(p, d, c)
    return 12.0 + 23.0 * p / 1000 + 0.12 * d


def make_table(ctxs=(4096, DEEP)) -> RoutePrice:
    buckets = {}
    for c in ctxs:
        buckets[c] = {"P": list(P_GRID), "D": list(D_GRID),
                      "ms": {"whole": [[whole_ms(p, d, c) for d in D_GRID] for p in P_GRID],
                             "split": [[split_ms(p, d, c) for d in D_GRID] for p in P_GRID]},
                      "enq_ms": {r: [[1.0] * len(D_GRID) for _ in P_GRID] for r in mr.ROUTES},
                      "d_used": [list(D_GRID) for _ in P_GRID]}
    return RoutePrice(buckets)


def static(p):
    return p >= 4096


class TableLookupTest(unittest.TestCase):
    """The chooser takes the cheaper price at grid points and between them; near-ties keep the
    static rule; a step's context takes the nearest bucket."""

    def test_cheaper_route_by_shape_and_context(self):
        t = make_table()
        ch = MixedRouteChooser(t)
        # grid points, short context: 16,384 tokens whole (2.3 % cheaper), 2,048 split
        self.assertEqual(ch.choose(16384, 32, 4096, static(16384)), "whole")
        self.assertEqual(ch.choose(2048, 32, 4096, static(2048)), "split")
        # between grid points the prices are bilinear (exact for this linear model)
        self.assertAlmostEqual(t.price("whole", 12000, 20, 4096), whole_ms(12000, 20, 4096))
        self.assertAlmostEqual(t.price("split", 6000, 77, 4096), split_ms(6000, 77, 4096))
        # 12,000 tokens, 20 rows: whole 286.0 against split 290.4 ms, inside the 3 % margin:
        # the static rule's answer either way
        self.assertEqual(ch.choose(12000, 20, 4096, True), "whole")
        self.assertEqual(ch.choose(12000, 20, 4096, False), "split")
        # deep context (200k takes the 262,144 bucket): the split, even where the static
        # rule says whole
        self.assertEqual(t.bucket(200000), DEEP)
        self.assertEqual(ch.choose(16384, 32, 200000, True), "split")
        # 20k tokens is nearer 4,096 than 262,144 on a log scale
        self.assertEqual(t.bucket(20000), 4096)
        self.assertEqual(ch.choose(16384, 32, 20000, True), "whole")
        # outside the grid the edges hold: 100 tokens prices as 256, one row as two
        self.assertAlmostEqual(t.price("whole", 100, 1, 4096), whole_ms(256, 2, 4096))
        self.assertEqual(ch.decided, {"whole": 3, "split": 3})
        self.assertEqual((ch.priced, ch.flipped), (6, 0))

    def test_no_table_takes_the_static_rule(self):
        ch = MixedRouteChooser()
        self.assertFalse(ch.timed)
        self.assertEqual(ch.choose(16384, 32, 200000, True), "whole")
        self.assertEqual(ch.choose(256, 32, 4096, False), "split")
        self.assertEqual(ch.priced, 0)


class RefinementBoundTest(unittest.TestCase):
    """Online correction: none from one route alone or from noise; with both routes served
    and whole 40 % over its price, a factor after `MIN_SAMPLES` each, capped at x1.15."""

    def test_correction_needs_both_routes_and_is_bounded(self):
        t = make_table()
        ch = MixedRouteChooser(t)
        p, d, c = 16384, 32, 4096
        cell = t.cell(p, c)
        self.assertEqual(cell, (4096, 16384))
        for _ in range(20):         # whole served 40 % slower than priced; split never served
            ch.observe("whole", p, d, c, 1.4 * t.price("whole", p, d, c))
        self.assertEqual(ch.cells[cell]["k"], 1.0)
        self.assertEqual(ch.choose(p, d, c, True), "whole")
        for i in range(ch.MIN_SAMPLES - 1):
            ch.observe("split", p, 20 + i, c, (1 + 0.005 * (-1) ** i) * t.price("split", p, 20 + i, c))
        self.assertEqual(ch.cells[cell]["k"], 1.0)                  # 7 split samples: not yet
        ch.observe("split", p, 40, c, t.price("split", p, 40, c))
        self.assertAlmostEqual(ch.cells[cell]["k"], ch.MAX_FACTOR)  # 1.4 clipped to 1.15
        self.assertEqual(ch.choose(p, d, c, True), "split")         # the correction flips it
        self.assertEqual(ch.flipped, 1)
        # other cells keep the table
        self.assertEqual(ch.choose(16384, 32, 200000, False), "split")
        self.assertEqual(ch.choose(8192, 128, 4096, True), "whole")

    def test_noisy_residuals_give_no_correction(self):
        t = make_table()
        ch = MixedRouteChooser(t)
        p, d, c = 16384, 32, 4096
        for i in range(12):
            ch.observe("whole", p, d, c, (1.5 if i % 2 else 0.7) * t.price("whole", p, d, c))
            ch.observe("split", p, d, c, (1 + 0.01 * (i % 3)) * t.price("split", p, d, c))
        self.assertEqual(ch.cells[t.cell(p, c)]["k"], 1.0)
        self.assertEqual(ch.corrections, 0)


class DeterminismTest(unittest.TestCase):
    """The same table gives the same route for the same shape: two choosers, one built from the
    cache's JSON round trip, over a seeded sequence of shapes; and no decision takes the route
    its prices call dearer by more than the margin (only a tied cell samples the other route:
    `TiedCellSamplingTest`)."""

    def test_same_shapes_same_routes_and_never_the_dearer_route(self):
        t = make_table(ctxs=(4096, 16384, 65536, DEEP))
        t2 = RoutePrice.decode(json.loads(json.dumps(t.encode())))
        a, b = MixedRouteChooser(t), MixedRouteChooser(t2)
        rng = random.Random(7)
        shapes = [(rng.randint(50, 16384), rng.randint(1, 128), rng.randint(1000, 300000))
                  for _ in range(500)]
        ra = [a.choose(p, d, c, static(p)) for p, d, c in shapes]
        rb = [b.choose(p, d, c, static(p)) for p, d, c in shapes]
        self.assertEqual(ra, rb)
        self.assertGreater(ra.count("whole"), 50)
        self.assertGreater(ra.count("split"), 50)
        for (p, d, c), r in zip(shapes, ra):
            tw, ts = t.price("whole", p, d, c), t.price("split", p, d, c)
            dearer = "whole" if tw > ts * (1 + a.MARGIN) else (
                "split" if ts > tw * (1 + a.MARGIN) else None)
            self.assertNotEqual(r, dearer, (p, d, c))


class TiedCellSamplingTest(unittest.TestCase):
    """A cell whose two prices are within the margin takes the other route on one tied step in
    `MIN_SAMPLES`, at most `MIN_SAMPLES` times, so the correction can decide it; no other cell
    does (plan W2, D5; 24,990 mixed steps, every one the static split, 0
    cells corrected)."""

    P, D, C = 16384, 32, 4096       # whole 383.7 ms, split 392.7 ms: 2.3 %, inside the 3 % margin

    def _run(self, ch, steps, whole_over_price=1.0, static_whole=True):
        """``steps`` decisions at the tied shape, each served at its price (whole times
        ``whole_over_price``) and observed at once. The 1-based numbers of the steps that took
        the route the table did not pick (`MixedRouteChooser.explored` grew)."""
        t, other = ch.table, []
        for i in range(1, steps + 1):
            before = ch.explored
            route = ch.choose(self.P, self.D, self.C, static_whole)
            if ch.explored > before:
                other.append(i)
            ms = t.price(route, self.P, self.D, self.C) * (whole_over_price if route == "whole"
                                                         else 1.0)
            ch.observe(route, self.P, self.D, self.C, ms)
        return other

    def test_samples_the_other_route_spread_out_then_corrects(self):
        t = make_table()
        key = t.cell(self.P, self.C)
        # the whole route serves 40 % over its price, the split at its price: the table's
        # near-tie hides a clear loss; 8 split samples let the correction see it
        ch = MixedRouteChooser(t)
        other = self._run(ch, 200, whole_over_price=1.4)
        self.assertEqual(other, [8 * i for i in range(1, 9)])      # one in 8, never back to back
        self.assertEqual(ch.explored, 8)
        self.assertAlmostEqual(ch.cells[key]["k"], ch.MAX_FACTOR)  # 1.4 clipped to x1.15
        self.assertGreaterEqual(ch.flipped, 1)                     # after it, the split is chosen
        self.assertEqual(ch.choose(self.P, self.D, self.C, True), "split")
        self.assertIn("8 steps took the other route in 1 tied cells", ch.summary())
        # no difference: the sampling stops at its 8 steps and the table's choice stands
        ch = MixedRouteChooser(make_table())
        other = self._run(ch, 400)
        self.assertEqual(len(other), 8)
        self.assertEqual(ch.cells[key]["k"], 1.0)
        self.assertEqual(ch.choose(self.P, self.D, self.C, True), "whole")
        # the static rule split (a model with no merged step): the whole route is the one sampled
        ch = MixedRouteChooser(make_table())
        self.assertEqual(len(self._run(ch, 400, static_whole=False)), 8)

    def test_no_sampling_where_the_table_separates_or_has_no_price_or_no_timing(self):
        t = make_table()
        ch = MixedRouteChooser(t)
        # split 8 % cheaper at 2,048 tokens; the split 10 % cheaper at 200k context
        for _ in range(300):
            self.assertEqual(ch.choose(2048, 32, 4096, False), "split")
            self.assertEqual(ch.choose(16384, 32, 200000, True), "split")
        self.assertEqual(ch.explored, 0)
        # no table: the static rule, nothing to time
        none = MixedRouteChooser()
        self.assertEqual({none.choose(self.P, self.D, self.C, True) for _ in range(300)}, {"whole"})
        self.assertEqual(none.explored, 0)
        # a shape with no price (an empty prompt row): its residual would have no reference
        holes = make_table()
        for r in mr.ROUTES:
            holes.buckets[4096]["ms"][r][2] = [None] * len(D_GRID)       # the 4,096-token row
        self.assertTrue(math.isnan(holes.price("whole", 4096, 32, 4096)))
        un = MixedRouteChooser(holes)
        self.assertEqual({un.choose(4096, 32, 4096, False) for _ in range(300)}, {"split"})
        self.assertEqual(un.explored, 0)
        # a step exactly on a priced grid point, the next prompt row empty: priced (the empty
        # row has no weight), and between the two points still no price
        for r in mr.ROUTES:
            holes.buckets[4096]["ms"][r][2] = [float(whole_ms(4096, d, 4096) if r == "whole"
                                                     else split_ms(4096, d, 4096)) for d in D_GRID]
            holes.buckets[4096]["ms"][r][3] = [None] * len(D_GRID)
        self.assertAlmostEqual(holes.price("whole", 4096, 32, 4096), whole_ms(4096, 32, 4096))
        self.assertTrue(math.isnan(holes.price("split", 6000, 32, 4096)))
        # timings never read back: the bound is still 8 steps, 8 apart
        ch = MixedRouteChooser(make_table())
        picks = [ch.choose(self.P, self.D, self.C, True) for _ in range(1000)]
        self.assertEqual([i + 1 for i, r in enumerate(picks) if r == "split"],
                         [8 * i for i in range(1, 9)])


class PromptStepPriceTest(unittest.TestCase):
    """`mr.prompt_step_ms` feeds `kv_growth.priced_floor_rows`, which divides a lower rung's
    price by the top rung's. Both must come from the same context buckets (wave-1 review of
    a bucket with no top price sat in the lower rung's median only)."""

    @staticmethod
    def table(per_ctx):
        """``per_ctx``: ``{C: {P: ms or None}}``; both routes and every D column at that ms."""
        buckets = {}
        for c, by_p in per_ctx.items():
            P = sorted(by_p)
            ms = [[by_p[p]] * 2 for p in P]
            buckets[c] = {"P": P, "D": [2, 8], "ms": {"whole": ms, "split": ms},
                          "enq_ms": {r: [[1.0] * 2 for _ in P] for r in mr.ROUTES},
                          "d_used": [[2, 8] for _ in P]}
        return RoutePrice(buckets)

    def test_every_rung_is_priced_over_the_buckets_that_price_the_top(self):
        t = self.table({4096: {4096: 210.0, 8192: 400.0},
                        16384: {4096: 600.0, 8192: None}})   # P8192 did not fit beside the pool
        step_ms = mr.prompt_step_ms(t)
        self.assertEqual(step_ms(8192), 400.0)
        self.assertEqual(step_ms(4096), 210.0, "not median[210, 600] = 405")
        self.assertEqual(step_ms(16384), 800.0, "past the grid: the same time per token")

    def test_a_rung_one_of_those_buckets_lacks_has_no_price(self):
        t = self.table({4096: {4096: 210.0, 8192: 400.0},
                        16384: {4096: None, 8192: 900.0}})
        step_ms = mr.prompt_step_ms(t)
        self.assertEqual(step_ms(8192), 650.0)
        self.assertIsNone(step_ms(4096), "the floor walk stops at an unpriced rung")
        self.assertIsNone(mr.prompt_step_ms(self.table({4096: {4096: 1.0, 8192: None}}))(8192))


class PriceBatchTest(unittest.TestCase):
    """The dummy mixed step's layout: decode rows share the walked prefix and own their last
    block; the prompt part never writes a prefix block; slots and request slots in range."""

    def test_layout(self):
        bs, C = 128, 1024
        b = mr.price_batch(C, 256, 3, bs, 16, 1000, dec_base=8, pp_base=11)
        self.assertEqual((b["num_reqs"], b["num_decodes"], b["num_prefills"]), (4, 3, 1))
        self.assertEqual(b["num_tokens"], 3 + 256)
        bt = b["block_table"]
        for r in range(3):
            self.assertEqual(list(bt[r, :9]), list(range(8)) + [8 + r])
            self.assertEqual(int(b["positions"][r]), C)
            self.assertEqual(int(b["slot_mapping"][r]), (8 + r) * bs)
        self.assertEqual(list(b["seq_lens"]), [C + 1] * 3 + [C])
        # the later chunk: positions 768 .. 1023, prefix blocks 0..5 read, its own 11, 12 written
        self.assertEqual(list(bt[3, :8]), [0, 1, 2, 3, 4, 5, 11, 12])
        self.assertEqual(int(b["positions"][3]), 768)
        written = set((np.asarray(b["slot_mapping"]) // bs).tolist())
        self.assertTrue(all(k >= 8 for k in written))
        self.assertEqual(list(b["req_indices"]), [0, 1, 2, 3])
        self.assertEqual(list(b["sample_indices"]), [0, 1, 2, 258])
        self.assertEqual(b["max_seq_len"], C + 1)
        # P > C: ceil(1280 / 512) fresh prompts from position 0, in their own blocks
        b = mr.price_batch(512, 1280, 2, bs, 16, 1000, dec_base=4, pp_base=6)
        self.assertEqual(b["num_prefills"], 3)
        self.assertEqual(list(np.diff(b["query_start_loc"])), [1, 1, 512, 512, 256])
        self.assertEqual(int(b["positions"][2]), 0)
        self.assertEqual(sorted(set((np.asarray(b["slot_mapping"][2:]) // bs).tolist())),
                         list(range(6, 16)))
        with self.assertRaises(ValueError):
            mr.price_batch(1000, 256, 1, bs, 16, 1000, 8, 9)         # C not a block multiple

    def test_without_pairs_the_dict_is_the_old_code_s(self):
        """MTP off: `price_batch` (now on `memory_probe._row_batch`) gives the dict of its
        own code before the shared builder (b89f3b6b0), byte for byte."""
        for args in ((1024, 256, 3, 128, 16, 1000, 8, 11), (512, 1280, 2, 128, 16, 1000, 4, 6),
                     (4096, 4096, 1, 256, 40, 129280, 16, 17), (256, 256, 128, 256, 4, 7, 1, 129)):
            same_dict(self, mr.price_batch(*args), _old_price_batch(*args))

    def test_pairs_follow_the_assembler_layout(self):
        """MTP pairs (csrc/core/batch_assembler.cpp `place_decode_rows`): two positions C and
        C + 1 in the row's own block, both written, seq_len C + 2, sampled at the second, the
        draft's token 0; the step's speculative keys as the bridge sends them, no spec_slots
        (every row on the trash slot)."""
        bs, C = 128, 1024
        b = mr.price_batch(C, 256, 3, bs, 16, 1000, dec_base=8, pp_base=11, pairs=True)
        self.assertEqual((b["num_reqs"], b["num_decodes"], b["num_prefills"]), (4, 3, 1))
        self.assertEqual((b["num_tokens"], b["num_decode_tokens"], b["num_spec_rows"]),
                         (6 + 256, 6, 3))
        self.assertEqual(list(b["query_start_loc"][:4]), [0, 2, 4, 6])
        for r in range(3):
            self.assertEqual(list(b["positions"][2 * r:2 * r + 2]), [C, C + 1])
            self.assertEqual(list(b["slot_mapping"][2 * r:2 * r + 2]),
                             [(8 + r) * bs, (8 + r) * bs + 1])
            self.assertEqual(int(b["token_ids"][2 * r + 1]), 0)
        self.assertEqual(list(b["seq_lens"]), [C + 2] * 3 + [C])
        self.assertEqual(list(b["sample_indices"]), [1, 3, 5, 261])
        self.assertEqual(list(b["spec_k"]), [1, 1, 1, 0])
        self.assertEqual(b["max_seq_len"], C + 2)
        self.assertNotIn("spec_slots", b)
        # the prompt part is the MTP-off one, shifted by the drafts
        off = mr.price_batch(C, 256, 3, bs, 16, 1000, dec_base=8, pp_base=11)
        self.assertEqual(list(b["positions"][6:]), list(off["positions"][3:]))
        self.assertEqual(list(b["slot_mapping"][6:]), list(off["slot_mapping"][3:]))
        self.assertTrue((b["block_table"] == off["block_table"]).all())

    def test_window_plane_table(self):
        """The plane table the engine would send: a plane for the block a row's window reads
        and the block of its last token, middle blocks of a long prompt -1 (the model's stage
        planes); a block keeps its plane across steps; past the plane count, -1. Without it a
        dummy split step faulted on 1x B200 (plan §7.1)."""
        bs, C = 128, 1024
        b = mr.price_batch(C, 512, 3, bs, 16, 1000, dec_base=8, pp_base=11)
        plane_of = {}
        t = mr.window_plane_table(b, bs, plane_of, n_planes=100)
        for r in range(3):          # decode rows: prefix block 7 (shared, one plane) + own block
            self.assertEqual([int(x) for x in t[r, 7:9]], [plane_of[7], plane_of[8 + r]])
            self.assertTrue((t[r, :7] == -1).all() and (t[r, 9:] == -1).all())
        # the later chunk at 512..1023: reads block 3, writes 11..14; its last block gets a
        # plane, the middle ones none
        self.assertEqual(list(t[3, :8]), [-1, -1, -1, plane_of[3], -1, -1, -1, plane_of[14]])
        # the next step keeps the planes; a plane count of 4 leaves later blocks without one
        again = mr.window_plane_table(b, bs, plane_of, n_planes=100)
        self.assertTrue((again == t).all())
        few = {}
        t4 = mr.window_plane_table(b, bs, few, n_planes=4)
        self.assertEqual(len(few), 4)
        self.assertEqual(int((t4 >= 0).sum()), 4 + 2)    # block 7 is shared by three rows

    def test_grid(self):
        self.assertEqual(mr.prompt_grid(16384, 128), [256, 2048, 4096, 8192, 16384])
        self.assertEqual(mr.prompt_grid(12288, 128), [256, 2048, 4096, 8192, 12288])
        self.assertEqual(mr.decode_grid(128), [2, 8, 32, 128])
        self.assertEqual(mr.decode_grid(1), [1])
        self.assertEqual(mr.ctx_grid(916224, 128), [4096, 16384, 65536, 262144])
        self.assertEqual(mr.ctx_grid(2000, 128), [1920])
        # the top decode point beside 4 fresh prompts: 124 rows within max_num_seqs 128
        self.assertEqual(mr.shape_rows(4096, 16384, 128, 128, 16512), (124, 4))
        self.assertEqual(mr.shape_rows(65536, 16384, 128, 128, 16512), (127, 1))
        # MTP pairs: two tokens each, so 128 tokens of room beside the prompt hold 64 rows
        self.assertEqual(mr.shape_rows(4096, 16384, 128, 128, 16512, 2), (64, 4))
        self.assertEqual(mr.shape_rows(65536, 2048, 128, 128, 16512, 2), (127, 1))
        self.assertEqual(mr.blocks_needed(262144, 16384, 128, 128), 2048 + 128 + 128)


class RunnerRouteTest(unittest.TestCase):
    """`GenerationModelRunner._mixed_route`: overrides, the model's veto, the chooser with and
    without a table."""

    def _runner(self, mode, free=True, chooser=True, table=None):
        from tnd import model_runner as MR
        r = types.SimpleNamespace(
            _mixed_mode=mode,
            _mixed_chooser=MixedRouteChooser(table) if chooser else None,
            model=types.SimpleNamespace(merges_mixed_step=lambda b: b["num_tokens"] >= 4096,
                                        mixed_route_free=lambda b: free))
        r._model_merges = lambda b: MR.GenerationModelRunner._model_merges(r, b)
        return lambda b: MR.GenerationModelRunner._mixed_route(r, b)

    def test_overrides_veto_and_chooser(self):
        big = {"num_tokens": 16416, "num_decodes": 32, "max_seq_len": 200000}
        small = {"num_tokens": 1032, "num_decodes": 32, "max_seq_len": 9000}
        self.assertEqual(self._runner("split")(big), ("split", False))
        self.assertEqual(self._runner("whole")(small), ("whole", False))
        self.assertEqual(self._runner("static")(big), ("whole", False))
        self.assertEqual(self._runner("static")(small), ("split", False))
        self.assertEqual(self._runner("auto", free=False)(small), ("split", False))
        # no price yet: the static rule, untimed
        self.assertEqual(self._runner("auto")(big), ("whole", False))
        # with the price: the table (deep context: split), timed for the correction
        self.assertEqual(self._runner("auto", table=make_table())(big), ("split", True))
        with mock.patch.dict(os.environ, {"TND_MIXED_ROUTE": "bogus"}):
            self.assertEqual(mixed_route_mode(), "auto")
        self.assertEqual(mixed_route_mode({"TND_MIXED_ROUTE": "Static"}), "static")


    def test_the_prompt_size_of_a_pair_step_is_past_its_decode_tokens(self):
        """Under MTP a decode row is two tokens: the price's prompt size is the step's tokens
        past ``num_decode_tokens``, its decode size the rows (as `merges_mixed_step` counts)."""
        seen = []
        ch = MixedRouteChooser(make_table())
        ch.choose = lambda p, d, ctx, sw: seen.append((p, d, ctx)) or "split"
        from tnd import model_runner as MR
        ns = types.SimpleNamespace(_mixed_mode="auto", _mixed_chooser=ch,
                                   model=types.SimpleNamespace(merges_mixed_step=lambda b: False,
                                                               mixed_route_free=lambda b: True))
        ns._model_merges = lambda b: False
        pairs = {"num_tokens": 64 + 1024, "num_decodes": 32, "num_decode_tokens": 64,
                 "num_spec_rows": 32, "max_seq_len": 9000}
        MR.GenerationModelRunner._mixed_route(ns, pairs)
        MR.GenerationModelRunner._mixed_route(ns, {"num_tokens": 32 + 1024, "num_decodes": 32,
                                                   "max_seq_len": 9000})
        self.assertEqual(seen, [(1024, 32, 9000), (1024, 32, 9000)])


def same_dict(test, a: dict, b: dict) -> None:
    """Equal keys, and per key equal values: arrays of the same dtype and contents."""
    test.assertEqual(sorted(a), sorted(b))
    for k in a:
        if isinstance(a[k], np.ndarray):
            test.assertEqual(a[k].dtype, np.asarray(b[k]).dtype, k)
            test.assertTrue(np.array_equal(a[k], b[k]), k)
        else:
            test.assertEqual(type(a[k]), type(b[k]), k)
            test.assertEqual(a[k], b[k], k)


def _old_price_batch(C, P, D, block_size, max_blocks_per_seq, vocab_size, dec_base, pp_base):
    """`mixed_route.price_batch` at b89f3b6b0, verbatim but for its checks."""
    bs = int(block_size)
    C, P, D = int(C), int(P), int(D)
    k_pre = C // bs
    rows = []
    for r in range(D):
        rows.append((list(range(k_pre)) + [dec_base + r], C, 1))
    if P <= C:
        start = C - P
        k0 = start // bs
        rows.append((list(range(k0)) + list(range(pp_base, pp_base + P // bs)), start, P))
    else:
        nxt, left = pp_base, P
        while left > 0:
            n = min(C, left)
            k = n // bs
            rows.append((list(range(nxt, nxt + k)), 0, n))
            nxt += k
            left -= n
    nr = len(rows)
    T = sum(n for _, _, n in rows)
    bt = np.zeros((nr, int(max_blocks_per_seq)), dtype=np.int32)
    pos, slots, lens = [], [], []
    for i, (blocks, p0, n) in enumerate(rows):
        bt[i, :len(blocks)] = blocks
        p = np.arange(p0, p0 + n, dtype=np.int64)
        pos.append(p)
        slots.append(bt[i, p // bs].astype(np.int64) * bs + p % bs)
        lens.append(p0 + n)
    qsl = np.zeros(nr + 1, dtype=np.int32)
    qsl[1:] = np.cumsum([n for _, _, n in rows])
    return {
        "token_ids": ((np.arange(T, dtype=np.int64) * 7919 + 13) % max(1, int(vocab_size))
                      ).astype(np.int32),
        "positions": np.concatenate(pos).astype(np.int32),
        "slot_mapping": np.concatenate(slots).astype(np.int32),
        "block_table": bt,
        "seq_lens": np.asarray(lens, dtype=np.int32),
        "query_start_loc": qsl,
        "sample_indices": (qsl[1:] - 1).astype(np.int32),
        "req_ids": np.arange(nr, dtype=np.uint64),
        "req_indices": np.arange(nr, dtype=np.int32),
        "num_reqs": nr, "num_tokens": T,
        "num_decodes": D, "num_prefills": nr - D,
        "max_seq_len": int(max(lens)),
    }


class RouteTraceTest(unittest.TestCase):
    """`GenerationModelRunner._forward_routed` names a mixed step's route for the step trace
    (`forward_launch` puts it in the launch marks); any other step has none."""

    def test_the_route_a_mixed_step_took_is_kept_for_the_trace(self):
        from tnd import model_runner as MR
        calls = []
        # `_tp`: the runner's TND_TORCH_PROFILE window (None = off), set in __init__
        r = types.SimpleNamespace(
            _overlap_mode=True, _mixed_mode="split", _mixed_chooser=None, _tp=None,
            model=types.SimpleNamespace(merges_mixed_step=lambda b: False,
                                        mixed_route_free=lambda b: True),
            _forward_overlap=lambda b, sp, o, materialize: calls.append("split") or {},
            _forward_impl=lambda b, sp, o, materialize: calls.append("whole") or {})
        r._model_merges = lambda b: MR.GenerationModelRunner._model_merges(r, b)
        r._mixed_route = lambda b: MR.GenerationModelRunner._mixed_route(r, b)
        r._verify_rows_allow_split = lambda b: True        # no verify rows in these steps

        def fr(b):
            return MR.GenerationModelRunner._forward_routed(r, b, None, None, materialize=False)
        fr({"num_decodes": 3, "num_prefills": 1, "num_tokens": 1027, "max_seq_len": 9000})
        self.assertEqual((calls[-1], r._last_route), ("split", "split"))
        r._mixed_mode = "whole"
        fr({"num_decodes": 3, "num_prefills": 1, "num_tokens": 1027, "max_seq_len": 9000})
        self.assertEqual((calls[-1], r._last_route), ("whole", "whole"))
        # a decode-only step (and a prompt-only one) is not mixed: no route in the trace
        fr({"num_decodes": 4, "num_prefills": 0, "num_tokens": 4, "max_seq_len": 9000})
        self.assertEqual((calls[-1], r._last_route), ("whole", None))


if __name__ == "__main__":
    unittest.main()
