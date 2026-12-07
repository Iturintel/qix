"""The prompt-step margin the KV pool leaves free counts the allocator's footprint.

`GenerationModelRunner._measure_memory` measures, for every probe step, the live peak
(``max_memory_allocated``) and the footprint from an empty cache (``max_memory_reserved``).
Before 2026-11-23 only the live peak was kept free. On one B200 (V4-Flash, 8,192-row
budget, the HCA entry lists gone) the pool then grew to within 3.03 GiB of the device's
end, and every deep prompt step flushed the allocator's cache and retried about 42 times
(each flush synchronises the device): `j4` 279.3 -> 257.3 tok/s, `q_mt` 436 -> 353
. No GPU here: the arithmetic only.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "python"))

import numpy as np  # noqa: E402

from tnd.kv_growth import measured_growth_bytes  # noqa: E402
from tnd.memory_probe import (MemoryProbe, prefill_reserve,  # noqa: E402
                              prefill_reserve_with_footprint, step_margin)

GIB = 1 << 30


def _old_mixed_batch(rows, prompt_end, decodes, decode_ctx, block_size, max_blocks_per_seq,
                     vocab_size, dec_base, pp_base):
    """`memory_probe.mixed_batch` at b89f3b6b0, verbatim but for its checks."""
    bs = int(block_size)
    rows, prompt_end, decodes, decode_ctx = int(rows), int(prompt_end), int(decodes), int(decode_ctx)
    spec = []
    for r in range(decodes):
        spec.append((list(range(decode_ctx // bs)) + [int(dec_base) + r], decode_ctx, 1))
    start = prompt_end - rows
    spec.append((list(range(start // bs)) + list(range(int(pp_base), int(pp_base) + rows // bs)),
                 start, rows))
    nr = len(spec)
    T = decodes + rows
    bt = np.zeros((nr, int(max_blocks_per_seq)), dtype=np.int32)
    pos, slots, lens = [], [], []
    for i, (blocks, p0, n) in enumerate(spec):
        bt[i, :len(blocks)] = blocks
        p = np.arange(p0, p0 + n, dtype=np.int64)
        pos.append(p)
        slots.append(bt[i, p // bs].astype(np.int64) * bs + p % bs)
        lens.append(p0 + n)
    qsl = np.zeros(nr + 1, dtype=np.int32)
    qsl[1:] = np.cumsum([n for _, _, n in spec])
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
        "num_decodes": decodes, "num_prefills": 1,
        "max_seq_len": int(max(lens)),
    }


def _probe(live: int, foot: list, rows: int = 8192) -> MemoryProbe:
    fit = [(rows // 4, live // 4), (rows // 2, live // 2), (rows, live)]
    live_res = prefill_reserve(rows, fit)
    return MemoryProbe(rows=rows, fit_points=fit, other_peaks=[], walk=[], reserved_growth=0,
                       prefill_bytes=prefill_reserve_with_footprint(live_res, foot),
                       setup_bytes=0, live_bytes=live_res, footprint=max(foot, default=0))


class TheMarginHoldsTheFootprint(unittest.TestCase):

    def test_a_footprint_above_the_live_peak_is_what_the_pool_leaves_free(self):
        """The case the change makes true: the step's segments take 4.2 GiB from an empty
        cache while its live peak is 2.99 GiB; the pool leaves the 4.2 free (scaled to the
        8,320 rows a step can carry), not the 2.99."""
        p = _probe(int(2.99 * GIB), [int(3.1 * GIB), int(4.2 * GIB), int(3.8 * GIB)])
        self.assertEqual(p.prefill_bytes, int(4.2 * GIB))
        keep = step_margin(8192, p, 8320)
        self.assertEqual(keep, int(int(4.2 * GIB) * 8320 / 8192))
        self.assertEqual(measured_growth_bytes(int(10 * GIB), keep), int(10 * GIB) - keep)
        self.assertIn("allocator footprint 4.20 GiB", p.line())

    def test_no_footprint_keeps_the_live_reserve(self):
        """Boundary: a probe with no footprint measured (no step ran) and one whose
        footprints all sit under the live line keep the live reserve exactly."""
        live = int(2.99 * GIB)
        self.assertEqual(_probe(live, []).prefill_bytes, _probe(live, []).live_bytes)
        self.assertEqual(_probe(live, [int(1.0 * GIB)]).prefill_bytes,
                         _probe(live, []).live_bytes)


class TheMarginCoversTheDepthCapHeadroom(unittest.TestCase):
    """The startup reserve covers the context walk's deepest live peak over
    `DEPTH_CAP_HEADROOM`, so the depth caps (`tnd.serve.depth_cap_seeds`) do not cut the
    budget the probe measured. One B200, V4-Flash, lists on one stream: footprint 6.00 GiB,
    walk peak 5.93 GiB; the caps cut every 16,384-row step to 14,976 rows (`q_mt` -1.4 %,
    §4)."""

    def test_a_footprint_near_the_walk_peak_is_raised_to_the_headroom_and_seeds_no_cap(self):
        from tnd.memory_probe import DEPTH_CAP_HEADROOM
        from tnd.serve import depth_cap_seeds
        walk = [(0, int(5.93 * GIB)), (16384, int(5.93 * GIB)), (65536, int(5.94 * GIB))]
        live = int(5.93 * GIB)
        old = prefill_reserve_with_footprint(live, [int(6.00 * GIB)])
        new = prefill_reserve_with_footprint(live, [int(6.00 * GIB)], [p for _, p in walk])
        self.assertEqual(old, int(6.00 * GIB))
        self.assertEqual(new, int(int(5.94 * GIB) / DEPTH_CAP_HEADROOM))
        p = MemoryProbe(rows=16384, fit_points=[(16384, live)], other_peaks=[], walk=walk,
                        reserved_growth=0, prefill_bytes=new, setup_bytes=0, live_bytes=live,
                        footprint=int(6.00 * GIB))
        self.assertEqual(depth_cap_seeds(walk, 16384, step_margin(16384, p, 16512), 128), [])
        # the footprint-only reserve seeded a cap at every walked depth, position 0 included
        p_old = MemoryProbe(rows=16384, fit_points=[(16384, live)], other_peaks=[], walk=walk,
                            reserved_growth=0, prefill_bytes=old, setup_bytes=0, live_bytes=live,
                            footprint=int(6.00 * GIB))
        seeds = depth_cap_seeds(walk, 16384, step_margin(16384, p_old, 16512), 128)
        self.assertEqual([s for s, _ in seeds], [0, 16384, 65536])
        self.assertTrue(all(r < 16384 for _, r in seeds))

    def test_a_footprint_above_the_headroom_is_kept_as_it_is(self):
        """Boundary: two allocator pools (lists on the side stream) measured 7.07 GiB against a
        5.97 GiB walk peak; 5.97 / 0.9 = 6.63 is below it, so the reserve stays 7.07."""
        walk = [(0, int(5.97 * GIB))]
        self.assertEqual(prefill_reserve_with_footprint(int(5.97 * GIB), [int(7.07 * GIB)],
                                                        [p for _, p in walk]), int(7.07 * GIB))


class TheMixedStepShape(unittest.TestCase):
    """`memory_probe.mixed_step_shape` / `mixed_batch`: the startup probe's mixed step is the
    budget's prompt rows at the walk's depth beside the most decode rows one step carries,
    which read the KV pool's capacity shared out over them
    §3)."""

    def test_the_budget_beside_every_decode_row_a_step_can_carry(self):
        """1x B200 shape: 16,384 rows, 128 rows a step, a 16,512-token cap, a walk that ended
        at 901,120 tokens in a 7,158-block pool, about 1.04 M tokens of pool: 127 decode rows
        at 8,192 tokens each (1.04 M / 127, a block multiple); the prompt stays at the depth the
        pool leaves room for. A pool of 11.4 M tokens (1x B300) gives each row 89,728."""
        from tnd.memory_probe import mixed_step_shape
        self.assertEqual(mixed_step_shape(901120, 16384, 128, 16512, 7158, 128, 1_040_000),
                         ((7158 - 127 - 128) * 128, 127, 8064))
        self.assertEqual(mixed_step_shape(262144, 16384, 128, 16512, 7158, 128, 11_400_000),
                         (262144, 127, 89728))
        # the token cap binds first when it leaves fewer than max_rows - 1
        self.assertEqual(mixed_step_shape(262144, 16384, 128, 16400, 7158, 128, 1_040_000)[1], 16)

    def test_a_short_pool_runs_nothing(self):
        """Boundary: no room for a prefix as long as the chunk, or a step cap with no room for
        a decode row, runs no mixed step; a tiny pool still gives each row one block."""
        from tnd.memory_probe import mixed_step_shape
        self.assertIsNone(mixed_step_shape(32768, 16384, 128, 16512, 300, 128, 10 ** 6))
        self.assertIsNone(mixed_step_shape(262144, 16384, 128, 16384, 7158, 128, 10 ** 6))
        self.assertEqual(mixed_step_shape(262144, 16384, 128, 16512, 7158, 128, 1000)[2], 128)

    def test_the_batch_reads_the_prefix_and_writes_only_its_own_blocks(self):
        """`mixed_batch`: decode rows first, each at ``decode_ctx`` over the prefix's first
        blocks and writing its own block; the chunk ends at ``prompt_end`` and writes blocks
        from ``pp_base``; no slot of the prefix is written."""
        from tnd.memory_probe import mixed_batch
        b = mixed_batch(1024, 4096, 3, 512, 128, 64, 1000, 32, 35)
        self.assertEqual((b["num_decodes"], b["num_prefills"], b["num_tokens"]), (3, 1, 1027))
        self.assertEqual(b["query_start_loc"].tolist(), [0, 1, 2, 3, 1027])
        self.assertEqual(b["positions"][:3].tolist(), [512, 512, 512])
        self.assertEqual(b["positions"][3], 3072)
        self.assertEqual(b["block_table"][1, :5].tolist(), [0, 1, 2, 3, 33])
        self.assertEqual(b["seq_lens"].tolist(), [513, 513, 513, 4096])
        slots = b["slot_mapping"]
        self.assertTrue((slots // 128 >= 32).all(), "the prefix (blocks 0..31) is never written")
        self.assertEqual(sorted(set((slots[3:] // 128).tolist())), list(range(35, 43)))

    def test_without_pairs_the_batch_is_the_old_code_s(self):
        """MTP off: `mixed_batch` (now on `_row_batch`) gives its own dict of b89f3b6b0."""
        from tnd.memory_probe import mixed_batch
        for args in ((1024, 4096, 3, 512, 128, 64, 1000, 32, 35),
                     (16384, 262144, 127, 8064, 128, 8192, 129280, 2048, 2175),
                     (256, 256, 0, 256, 256, 8, 7, 1, 1)):
            new, old = mixed_batch(*args), _old_mixed_batch(*args)
            self.assertEqual(sorted(new), sorted(old))
            for k in new:
                if isinstance(new[k], np.ndarray):
                    self.assertEqual(new[k].dtype, old[k].dtype, k)
                    self.assertTrue(np.array_equal(new[k], old[k]), k)
                else:
                    self.assertEqual((type(new[k]), new[k]), (type(old[k]), old[k]), k)

    def test_pairs_under_mtp(self):
        """MTP: each decode row a pair (positions 512, 513 in its own block, seq_len 514,
        sampled at its draft position); the token cap holds half as many decode rows."""
        from tnd.memory_probe import mixed_batch, mixed_step_shape
        b = mixed_batch(1024, 4096, 3, 512, 128, 64, 1000, 32, 35, pairs=True)
        self.assertEqual((b["num_decodes"], b["num_tokens"], b["num_decode_tokens"],
                          b["num_spec_rows"]), (3, 1030, 6, 3))
        self.assertEqual(b["positions"][:6].tolist(), [512, 513] * 3)
        self.assertEqual(b["slot_mapping"][:2].tolist(), [32 * 128, 32 * 128 + 1])
        self.assertEqual(b["seq_lens"].tolist(), [514, 514, 514, 4096])
        self.assertEqual(b["sample_indices"].tolist(), [1, 3, 5, 1029])
        self.assertEqual(b["spec_k"].tolist(), [1, 1, 1, 0])
        self.assertEqual(mixed_step_shape(262144, 16384, 128, 16400, 7158, 128, 1_040_000, 2)[1],
                         8)

    def test_a_measured_mixed_step_drops_the_headroom(self):
        """The reserve is the largest measured footprint, the mixed step's included, and the
        depth caps' headroom over the walk peak is not added on top of a measured step."""
        walk = [int(5.93 * GIB)]
        self.assertEqual(prefill_reserve_with_footprint(int(5.93 * GIB), [int(6.0 * GIB), int(8.4 * GIB)],
                                                        walk, mixed_measured=True), int(8.4 * GIB))
        self.assertEqual(prefill_reserve_with_footprint(int(5.93 * GIB), [int(6.0 * GIB), int(6.2 * GIB)],
                                                        walk, mixed_measured=True), int(6.2 * GIB))
        self.assertEqual(prefill_reserve_with_footprint(int(5.93 * GIB), [int(6.0 * GIB)], walk),
                         int(int(5.93 * GIB) / 0.9))
        # with the mixed step measured, one largest allocation goes on top (§7); without it
        # the allowance is not added (the headroom stands in)
        self.assertEqual(prefill_reserve_with_footprint(int(4.9 * GIB), [int(4.95 * GIB)], walk,
                                                        mixed_measured=True, allowance=GIB),
                         int(4.95 * GIB) + GIB)
        self.assertEqual(prefill_reserve_with_footprint(int(5.93 * GIB), [int(6.0 * GIB)], walk,
                                                        allowance=GIB), int(int(5.93 * GIB) / 0.9))


class TheRungsComeFromAMeasuredLine(unittest.TestCase):
    """`memory_probe.rung_margin`: with two rungs measured at depth the ladder prices each rung
    from the line through them plus one largest allocation, not from the top rung scaled down
    ."""

    def _probe(self, rungs, prefill):
        return MemoryProbe(rows=16384, fit_points=[(16384, prefill)], other_peaks=[], walk=[],
                           reserved_growth=0, prefill_bytes=prefill, setup_bytes=0, mixed=rungs)

    def test_the_floor_rung_carries_its_fixed_cost(self):
        """1x B200 shape: footprints 2.70 GiB at 8,192 rows and 4.28 GiB at 16,384 (a fixed part
        the halving drops), largest allocations 0.5 / 1 GiB. The 8,192-row rung is priced at
        the line (2.70 + 0.5 GiB with 127 decode rows' slope), above the halved top (2.64)."""
        from tnd.memory_probe import rung_margin, step_margin
        rungs = [(155648, 8192, 0, 0, 0, int(2.70 * GIB), GIB // 2),
                 (155648, 16384, 0, 0, 0, int(4.28 * GIB), GIB)]
        p = self._probe(rungs, int(4.28 * GIB) + GIB)
        m = rung_margin(p, 8192)
        self.assertAlmostEqual(m / GIB, 2.70 + 0.5, delta=0.01)
        self.assertGreater(step_margin(8192, p, 8192), p.prefill_bytes * 8192 / 16384)
        self.assertEqual(step_margin(8192, p, 8192), m)
        # at the top the measured reserve still holds
        self.assertGreaterEqual(step_margin(16384, p, 16512), p.prefill_bytes)

    def test_one_rung_keeps_the_scaled_model(self):
        """Boundary: one rung measured (or none) gives no line: the old scaling stands."""
        from tnd.memory_probe import rung_margin, step_margin
        p = self._probe([(155648, 16384, 0, 0, 0, int(4.28 * GIB), GIB)], int(5.28 * GIB))
        self.assertIsNone(rung_margin(p, 8192))
        self.assertEqual(step_margin(16384, p, 16512), int(int(5.28 * GIB) * 16512 / 16384))


class TheDepthCapsTrustAMeasuredMixedStep(unittest.TestCase):

    def test_a_measured_mixed_step_seeds_caps_only_past_keep(self):
        """With the mixed step measured (`MemoryProbe.mixed`), `keep` holds the decode rows a
        real step carries, so a walked depth is capped only when its prompt-only peak does not
        fit `keep` itself: 9.5 GiB under a 10 GiB keep is not capped (it was at 0.9 x keep),
        11.44 GiB still is."""
        import types
        from tnd.serve import seed_prefill_depth_caps

        class Srv:
            def __init__(self):
                self.learned = []

            def learn_prefill_depth_cap(self, start, rows):
                self.learned.append((start, rows))
        probe = types.SimpleNamespace(rows=16384, walk=[(0, 6 * GIB), (131072, int(9.5 * GIB)),
                                                        (245760, int(11.44 * GIB))])
        runner = types.SimpleNamespace(memory_probe=probe,
                                       _kv_grower=types.SimpleNamespace(keep=10 * GIB))
        old = seed_prefill_depth_caps(runner, Srv(), 128, env={})
        self.assertEqual([s for s, _ in old], [131072, 245760])
        probe.mixed = [(245760, 16384, 127, 89728, int(9.8 * GIB), 10 * GIB, GIB)]
        srv = Srv()
        new = seed_prefill_depth_caps(runner, srv, 128, env={})
        self.assertEqual([s for s, _ in new], [245760])
        self.assertEqual(srv.learned, new)


if __name__ == "__main__":
    unittest.main()
