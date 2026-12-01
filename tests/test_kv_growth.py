"""The KV pool grows into memory proven free without moving (`tnd.kv_growth`).

On CPU a fake mapping library stands in for libtnd_alloc: it hands out a byte
buffer filled with 0xAB and records which granules were committed. A write into
a granule nobody committed would be an illegal-address fault on the GPU; here it
shows up as a byte that is no longer 0xAB. The GPU cases at the end run the real
library and a CUDA graph across a growth.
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
from tnd import memory_probe as mp  # noqa: E402
from tnd.kv_cache import PagedKVCache  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20
JUNK = 0xAB


class FakeLib:
    """`kv_growth.VmmLib` on CPU memory."""

    def __init__(self, gran=4096):
        self.gran = gran
        self.bufs, self.mapped = {}, {}
        self.next = 1 << 40

    def reserve(self, device, nbytes):
        size = -(-nbytes // self.gran) * self.gran
        base, self.next = self.next, self.next + size + self.gran
        self.bufs[base] = torch.full((size,), JUNK, dtype=torch.uint8)
        self.mapped[base] = set()
        return base, self.gran

    def commit(self, base, offset, nbytes):
        assert 0 <= offset and offset + nbytes <= self.bufs[base].numel(), "past the reservation"
        g = self.gran
        self.mapped[base].update(range(offset // g, -(-(offset + nbytes) // g)))

    def wrap(self, base, nbytes, device):
        return self.bufs[base][:nbytes]

    def granules(self):
        return sum(len(m) for m in self.mapped.values())

    def unmapped_writes(self):
        """Bytes outside every committed granule that are no longer JUNK."""
        bad = 0
        for base, buf in self.bufs.items():
            keep = torch.ones(buf.numel(), dtype=torch.bool)
            for gi in self.mapped[base]:
                keep[gi * self.gran:(gi + 1) * self.gran] = False
            bad += int((buf[keep] != JUNK).sum())
        return bad


def probe(rows=8192, b1=0.625 * MIB, b0=0.0, reserve=None):
    pts = [(r, int(b0 + b1 * r)) for r in (rows // 4, rows // 2, rows)]
    pb = reserve if reserve is not None else mp.prefill_reserve(rows, pts)
    return mp.MemoryProbe(rows=rows, fit_points=pts, other_peaks=[], walk=[],
                          reserved_growth=0, prefill_bytes=int(pb), setup_bytes=0)


class SpaceTest(unittest.TestCase):

    def test_only_mapped_blocks_and_the_tail_are_touched(self):
        lib = FakeLib()
        sp = kg.KvSpace(capacity=64, blocks=10, device="cpu", lib=lib)
        # [layers=3, cap + 1 trash, 4, 8] fp32: a block is 128 B in a slab
        t = sp.tensor((3, 65, 4, 8), 1, torch.float32, fill=float("-inf"))
        self.assertEqual(tuple(t.shape), (3, 65, 4, 8))
        self.assertTrue(bool(torch.isneginf(t[:, :10]).all()))
        self.assertTrue(bool(torch.isneginf(t[:, 64]).all()), "the trash block is mapped")
        self.assertEqual(lib.unmapped_writes(), 0)
        self.assertEqual(lib.granules() * lib.gran, sp.mapped_bytes())

        ptr = t.data_ptr()
        sp.grow(40)
        self.assertEqual(t.data_ptr(), ptr, "growth must not move the array")
        self.assertTrue(bool(torch.isneginf(t[:, :40]).all()))
        self.assertEqual(lib.unmapped_writes(), 0)
        self.assertEqual(lib.granules() * lib.gran, sp.mapped_bytes(),
                         "the Python granule count mirrors what was committed")
        with self.assertRaises(ValueError):
            sp.grow(65)

    def test_growth_outside_inference_mode_fills_arrays_made_inside_it(self):
        # 1x B200 start-up, 2026-11-12: the arrays are built in the runner's inference
        # mode, `Grower.settle` grows from the server's startup outside it, and
        # `fill_` raised "Inplace update to inference tensor outside InferenceMode"
        lib = FakeLib()
        sp = kg.KvSpace(capacity=16, blocks=2, device="cpu", lib=lib)
        with torch.inference_mode():
            t = sp.tensor((2, 17, 8), 1, torch.float32, fill=float("-inf"))
        self.assertTrue(t.is_inference())
        sp.grow(9)
        self.assertTrue(bool(torch.isneginf(t[:, :9]).all()))
        self.assertEqual(lib.unmapped_writes(), 0)

    def test_a_window_maps_whole_blocks_of_slots(self):
        lib = FakeLib()
        bs, cap = 16, 100
        sp = kg.KvSpace(capacity=cap, blocks=3, device="cpu", lib=lib)
        # V4PagedWindow: (cap + 1) blocks of `bs` slots, plus one trash slot
        t = sp.tensor((2, (cap + 1) * bs + 1, 8), 1, torch.uint8, fill=127, unit=bs)
        self.assertTrue(bool((t[:, :3 * bs] == 127).all()))
        self.assertTrue(bool((t[:, cap * bs:] == 127).all()))
        self.assertEqual(lib.unmapped_writes(), 0)
        sp.grow(7)
        self.assertTrue(bool((t[:, :7 * bs] == 127).all()))
        self.assertEqual(lib.unmapped_writes(), 0)

    def test_fit_is_the_most_blocks_that_fit(self):
        sp = kg.KvSpace(capacity=500, blocks=20, device="cpu", lib=FakeLib())
        sp.tensor((4, 2, 500, 3, 16), 2, torch.float16)       # 96 B a block
        sp.tensor((5, 501, 7), 1, torch.float32)               # 28 B a block + trash
        for budget in (0, sp.mapped_bytes(), sp.mapped_bytes() + 10_000, 10 * MIB):
            n = sp.fit(budget)
            self.assertGreaterEqual(n, sp.blocks)
            if n > sp.blocks:
                self.assertLessEqual(sp.mapped_bytes(n), budget)
            if n < sp.capacity:
                self.assertGreater(sp.mapped_bytes(n + 1), budget)
        self.assertEqual(sp.fit(10 * GIB), 500)

    def test_a_paged_cache_on_the_space_reads_back_what_it_wrote(self):
        lib = FakeLib()
        sp = kg.KvSpace(capacity=32, blocks=4, device="cpu", lib=lib)
        c = PagedKVCache(num_layers=2, num_kv_heads=2, head_dim=8, num_blocks=32,
                         block_size=4, dtype=torch.float32, device="cpu", space=sp)
        self.assertIs(c.space, sp)
        k = torch.randn(3, 2, 8)
        c.write(1, torch.tensor([1, 5, 14]), k, -k)
        self.assertTrue(torch.equal(c.key_cache(1)[3, :, 2], k[2]))
        sp.grow(9)
        c.write(0, torch.tensor([33]), k[:1], k[:1])           # block 8, new
        self.assertTrue(torch.equal(c.value_cache(0)[8, :, 1], k[0]))
        self.assertTrue(bool((c.cache[:, :, 4:8] == 0).all()), "new blocks start at zero")
        self.assertEqual(lib.unmapped_writes(), 0)

    def test_without_a_space_nothing_changes(self):
        t = kg.kv_full(None, (2, 3), 1, torch.float32, "cpu", fill=float("-inf"))
        self.assertTrue(bool(torch.isneginf(t).all()))
        self.assertTrue(bool((kg.kv_full(None, (2, 3), 1, torch.float16, "cpu") == 0).all()))


class V4OnTheSpaceTest(unittest.TestCase):
    """DeepSeek-V4's arenas from the space give the logits of the plain arenas,
    before and after a growth, and touch nothing that is not mapped."""

    def test_logits_equal_and_no_unmapped_write(self):
        import test_v4_cache_binding as vb
        from tnd.kv_cache import build_v4_kv_cache
        from tnd.models.deepseek_v4_runner import V4ForCausalLM

        def rig(space):
            torch.manual_seed(0)
            runner = V4ForCausalLM(vb._cfg(), max_seq_len=vb.MAX_SEQ, dtype=torch.float32)
            cache = build_v4_kv_cache(vb._cfg(), num_layers=vb.NL, num_gpu_blocks=vb.N_BLOCKS,
                                      block_size=vb.BS, head_dim=vb.HD, max_batch_size=vb.BATCH,
                                      dtype=torch.float32, device="cpu", space=space)
            return runner, runner._window(cache, "cpu", torch.float32)

        def logits(runner, win, row):
            ids = vb._ids(vb.N_PROMPT)
            with torch.no_grad():
                lg = runner.stack.prefill_paged(torch.tensor([ids]), win, row,
                                                vb._slots(row, range(vb.N_PROMPT)),
                                                comps=runner._comps)
                nxt = int(lg[0, -1].argmax())
                return lg[0, -1].clone(), vb._decode_one(runner.stack, win, runner._comps,
                                                         row, nxt, vb.N_PROMPT)

        lib = FakeLib(gran=64 * 1024)
        sp = kg.KvSpace(capacity=vb.N_BLOCKS, blocks=6, device="cpu", lib=lib)
        grown, gwin = rig(sp)
        plain, pwin = rig(None)
        self.assertEqual(grown._trash_block, vb.N_BLOCKS)
        self.assertEqual(len(sp.arrays), 1 + 2 + 1 + 3 * 3,
                         "window, two entry pools, the indexer pool, three rings")

        first = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        for a, b in zip(logits(grown, gwin, first), logits(plain, pwin, first)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(lib.unmapped_writes(), 0)

        sp.grow(12)
        later = torch.tensor([8, 9, 10, 11], dtype=torch.int32)    # new blocks only
        for a, b in zip(logits(grown, gwin, later), logits(plain, pwin, later)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertEqual(lib.unmapped_writes(), 0)


class PolicyArithmeticTest(unittest.TestCase):

    def test_headroom_on_the_step1_smoke(self):
        # 1xB300, V4-Flash, util 0.90: 31.43 GiB free after the real captures
        # against a 6.11 GiB transient and a 26.77 GiB util share
        total = int(267.69 * GIB)
        x = kg.growth_bytes(int(31.43 * GIB), 0, total, 0.90, int(6.11 * GIB))
        self.assertLess(x, 0, "the server already sits inside the util share")
        cached = int(1.45 * GIB)        # if that much is the allocator's cache ...
        x = kg.growth_bytes(int(31.43 * GIB), cached, total, 0.90, int(6.11 * GIB))
        self.assertLess(abs(x), int(0.02 * GIB), "... the release leaves about nothing")

    def test_the_cache_covers_part_of_the_transient(self):
        self.assertAlmostEqual(kg.growth_bytes(10 * GIB, 4 * GIB, 100 * GIB, 0.95, 6 * GIB),
                               10 * GIB - 2 * GIB - 5 * GIB, delta=16)
        self.assertAlmostEqual(kg.growth_bytes(10 * GIB, 8 * GIB, 100 * GIB, 0.95, 6 * GIB),
                               10 * GIB - 5 * GIB, delta=16)

    def test_the_reserve_below_the_probe_rows_is_a_model(self):
        p = probe(rows=8192, reserve=int(6.11 * GIB))
        self.assertEqual(mp.prefill_reserve_at(8192, p), int(6.11 * GIB))
        self.assertEqual(mp.prefill_reserve_at(16384, p), int(6.11 * GIB))
        # the plan's step-4 figure: max(2.50, 6.11 / 2) = 3.06 GiB at 4,096 rows
        self.assertAlmostEqual(mp.prefill_reserve_at(4096, p) / GIB, 3.055, places=2)
        with_intercept = probe(rows=8192, b0=2 * GIB, reserve=4 * GIB)
        self.assertGreaterEqual(mp.prefill_reserve_at(1024, with_intercept), 2 * GIB)

    def test_the_rows_cap(self):
        p = probe(rows=8192, reserve=int(6.11 * GIB))
        self.assertEqual(mp.prefill_rows_within(7 * GIB, 8192, p), 8192)
        r = mp.prefill_rows_within(3 * GIB, 8192, p)
        self.assertLess(r, 8192)
        self.assertLessEqual(mp.prefill_reserve_at(r, p), 3 * GIB)
        self.assertGreater(mp.prefill_reserve_at(r + 1, p), 3 * GIB)
        self.assertEqual(mp.prefill_rows_within(0, 8192, p), 1, "never 0: 0 turns the cap off")


class MapTimingTest(unittest.TestCase):
    """`KvSpace.log_map_timing` over `VmmLib.commit_stats`, on a fake ctypes library
    (the driver time of the mapping calls)."""

    @staticmethod
    def vmm(counters, with_stats=True, runs=None):
        """A `kg.VmmLib` over a fake ctypes library. ``counters``: ``{base: [granules,
        create_ns, map_ns, set_access_ns]}``, what the library would report. ``runs``:
        ``{base: driver allocations}`` for a library with ``tnd_vmm_arena_commit_runs``."""
        def commit_stats(base, out):
            if base not in counters:
                return 22                           # EINVAL: not an arena
            c = out.contents
            c.granules, c.create_ns, c.map_ns, c.set_access_ns = counters[base]
            return 0

        def commit_runs(base, out):
            if base not in runs:
                return 22
            out._obj.value = runs[base]
            return 0

        fake = types.SimpleNamespace(**{n: types.SimpleNamespace() for n in (
            "tnd_vmm_arena_reserve", "tnd_vmm_arena_commit", "tnd_vmm_arena_release")})
        if with_stats:
            fake.tnd_vmm_arena_commit_stats = commit_stats
        if runs is not None:
            fake.tnd_vmm_arena_commit_runs = commit_runs
        with mock.patch.object(kg.ctypes, "CDLL", return_value=fake):
            return kg.VmmLib("libfake.so")

    @staticmethod
    def space(lib, bases):
        sp = kg.KvSpace(capacity=8, blocks=0, device="cpu", lib=lib)
        sp.arrays = [types.SimpleNamespace(base=b) for b in bases]
        return sp

    def lines(self, sp):
        """What `log_map_timing` logs, as messages (a sentinel keeps `assertLogs` from
        failing when nothing is logged)."""
        with self.assertLogs("tnd.kv_growth", "INFO") as cm:
            sp.log_map_timing()
            kg.logger.info("sentinel")
        return [r.getMessage() for r in cm.records][:-1]

    def test_the_line_sums_the_arrays_and_reports_only_what_is_new(self):
        counters = {0x1000: [300, 3_000_000_000, 1_000_000_000, 500_000_000],
                    0x2000: [100, 1_000_000_000, 0, 500_000_000]}
        sp = self.space(self.vmm(counters), counters)
        # 400 granules; create 4.0 s + map 1.0 s + set_access 1.0 s = 6.0 s = 15 ms each
        self.assertEqual(self.lines(sp), [
            "KV map timing: 400 granules in 6.000 s (15.00 ms/granule): "
            "create 4.000 s, map 1.000 s, set_access 1.000 s"])
        counters[0x1000] = [310, 3_100_000_000, 1_000_000_000, 500_000_000]   # +10, +0.1 s
        self.assertEqual(self.lines(sp), [
            "KV map timing: 10 granules in 0.100 s (10.00 ms/granule): "
            "create 0.100 s, map 0.000 s, set_access 0.000 s"])
        self.assertEqual(self.lines(sp), [], "nothing mapped since: no line")

    def test_the_line_names_the_driver_allocations_the_granules_took(self):
        """One allocation per run of granules.
        The EP rank's 81,860 granules were 81,860 allocations; the line shows the
        ratio so the node A/B reads it off the log."""
        counters = {0x1000: [1024, 1_000_000_000, 0, 0], 0x2000: [512, 500_000_000, 0, 0]}
        runs = {0x1000: 2, 0x2000: 1}
        sp = self.space(self.vmm(counters, runs=runs), counters)
        self.assertEqual(self.lines(sp), [
            "KV map timing: 1536 granules (3 driver allocations) in 1.500 s (0.98 ms/granule): "
            "create 1.500 s, map 0.000 s, set_access 0.000 s"])
        counters[0x1000] = [1030, 1_000_000_000, 0, 0]
        runs[0x1000] = 3
        self.assertEqual(self.lines(sp)[0].split(" in ")[0],
                         "KV map timing: 6 granules (1 driver allocations)", "only what is new")

    def test_a_library_without_the_counters_logs_nothing_and_still_works(self):
        old = self.vmm({}, with_stats=False)
        self.assertIsNone(old.commit_stats(0x1000))
        self.assertEqual(self.lines(self.space(old, [0x1000])), [])
        self.assertEqual(self.lines(self.space(self.vmm({}), [0x1000])), [],
                         "a base the library does not know")
        self.assertEqual(self.lines(self.space(FakeLib(), [0x1000])), [],
                         "a library object with no commit_stats at all")


class GrowerTest(unittest.TestCase):

    # Slabs of 4,096 blocks x 1 KiB start on granule boundaries, and 2,048
    # blocks fill exactly one 2 MiB granule a slab, so growth always costs new
    # granules (the rounding case is its own test)
    def make(self, free, cached=0, total=100 * GIB, util=0.9, rows=None, engine_ok=True,
             blocks=2048):
        lib = FakeLib(gran=2 * MIB)
        sp = kg.KvSpace(capacity=4096, blocks=blocks, device="cpu", lib=lib)
        sp.tensor((2, 4096, 1024), 1, torch.uint8)            # 1 KiB a block a slab
        st = types.SimpleNamespace(free=free, cached=cached, releases=0, blocks=blocks,
                                   grown=[], caps=[])

        def mem(release):
            if release:
                st.releases += 1
                st.free, st.cached = st.free + st.cached, 0
            return st.free, total, st.cached

        def grow(n):
            st.grown.append(n)
            return engine_ok
        g = kg.Grower(sp, probe(rows=8192, reserve=6 * GIB), util,
                      set_blocks=lambda n: setattr(st, "blocks", n), mem=mem, rows=rows)
        g.attach(grow, st.caps.append)
        return g, sp, st

    def test_no_room_no_release_no_growth(self):
        g, sp, st = self.make(free=16 * GIB)        # 16 - 6 - 10 = 0
        self.assertEqual(st.releases, 1, "attach settles once, before the first request")
        g.tick()
        self.assertEqual((st.releases, st.grown, sp.blocks), (1, [], 2048),
                         "no second release for nothing")
        self.assertEqual(st.caps, [], "the probe's rows fit: no cap")

    def test_the_granule_rounding_is_taken_first_and_costs_nothing(self):
        g, sp, st = self.make(free=16 * GIB, blocks=1000)
        mapped = sp.mapped_bytes()
        g.tick()
        self.assertEqual(st.grown, [2048], "the rest of the mapped granule")
        self.assertEqual(sp.mapped_bytes(), mapped)

    def test_room_after_the_release_grows_the_engine_too(self):
        g, sp, st = self.make(free=16 * GIB, cached=2 * GIB)     # 18 - 6 - 10 = 2 GiB
        g.tick()
        self.assertEqual(st.releases, 1)
        self.assertEqual(len(st.grown), 1)
        n = st.grown[0]
        self.assertEqual((sp.blocks, st.blocks), (n, n))
        self.assertEqual(n, 4096)
        self.assertLessEqual(sp.mapped_bytes() - sp.mapped_bytes(2048), 2 * GIB)
        g.tick()                                                  # not a check step
        self.assertEqual(st.releases, 1)

    def test_a_release_that_buys_nothing_is_not_repeated(self):
        g, sp, st = self.make(free=0)
        g.every = 1
        # 8 GiB cached that the release cannot return (live fragments): the
        # estimate says 2 GiB, the exact headroom 0
        calls = []

        def mem(release):
            calls.append(release)
            return 10 * GIB, 100 * GIB, 8 * GIB
        g.mem = mem
        g.tick()
        g.tick()
        self.assertEqual(st.grown, [])
        self.assertEqual(calls, [False, True, False], "one release, then estimates only")
        self.assertAlmostEqual(g.refused, 2 * GIB, delta=16)

    def test_the_engine_refusing_rolls_back_the_runner_count(self):
        g, sp, st = self.make(free=20 * GIB, engine_ok=False)
        g.tick()
        self.assertEqual(st.grown, [4096])
        self.assertEqual(st.blocks, 2048)

    def test_short_memory_caps_prompt_steps_and_lifts_the_cap(self):
        g, sp, st = self.make(free=4 * GIB)
        g.every = 1
        g.tick()
        self.assertEqual(len(st.caps), 1)
        self.assertLess(st.caps[0], 8192)
        g.mem = lambda release: (8 * GIB, 100 * GIB, 0)
        g.tick()
        self.assertEqual(st.caps[-1], 0, "the probe's rows fit again: cap lifted")
        g.tick()
        self.assertEqual(len(st.caps), 2, "no engine call when nothing changes")

    def test_keeping_room_for_fewer_rows_caps_them_from_the_start(self):
        g, sp, st = self.make(free=16 * GIB, rows=4096)
        self.assertEqual(st.caps, [4096])
        self.assertEqual(g.transient, mp.prefill_reserve_at(4096, g.probe))

    def test_no_engine_no_growth(self):
        lib = FakeLib()
        sp = kg.KvSpace(capacity=10, blocks=5, device="cpu", lib=lib)
        g = kg.Grower(sp, probe(), 0.9, set_blocks=None,
                      mem=lambda r: self.fail("must not read memory"))
        g.tick()


class MeasuredMarginTest(unittest.TestCase):
    """With nobody's util to respect, the pool grows
    right after the captures into all free memory beyond one prompt step's measured
    margin; the allocator's cache (graph pools) does not count towards that margin."""

    # Memory in units U of 1 MiB so the fake mapping stays small: a block is two 1 KiB
    # slabs (2 KiB), so 1 U buys 512 blocks. The rule is the same at GiB scale.
    U = MIB

    def make(self, free, cached=0, total=128 * MIB, util=0.9375, growth=0, reserve=6 * MIB,
             keep_util_share=False, engine_ok=True, step_rows=0, serve_costs=None):
        lib = FakeLib()
        sp = kg.KvSpace(capacity=8192, blocks=1024, device="cpu", lib=lib)
        sp.tensor((2, 8192, 1024), 1, torch.uint8)            # 1 KiB a block a slab, 2 slabs
        st = types.SimpleNamespace(free=free, cached=cached, releases=0, blocks=1024,
                                   grown=[], caps=[])

        def mem(release):
            if release:     # half the cache comes back; the other half is graph pools
                st.releases += 1
                st.free, st.cached = st.free + st.cached // 2, st.cached - st.cached // 2
            return st.free, total, st.cached

        def grow(n):
            st.grown.append(n)
            if engine_ok:
                st.free -= (n - st.blocks) * 2 * 1024
            return engine_ok
        p = probe(rows=4096, reserve=reserve)
        p.reserved_growth = growth
        g = kg.Grower(sp, p, util, set_blocks=lambda n: setattr(st, "blocks", n), mem=mem,
                      block_size=128, step_rows=step_rows)
        if serve_costs is not None:
            g.measured_serve_step(serve_costs)
        g.attach(grow, st.caps.append, keep_util_share=keep_util_share, why="test")
        return g, sp, st

    def test_the_serving_steps_raise_the_margin_by_what_they_measured(self):
        # 1x H100, gpt-oss-120b, run 20261122015817 in units: the probe's margin was 0.26 GiB
        # and the first served step needed 0.10 GiB more before its logits allocation.
        # Readings injected per step: free before/after, reserved peak, reserved after.
        U = self.U
        prompt = mp.serve_step_cost(free0=40 * U, free1=39 * U, reserved_peak=20 * U,
                                    reserved1=12 * U)
        decode = mp.serve_step_cost(free0=39 * U, free1=39 * U, reserved_peak=15 * U,
                                    reserved1=12 * U)
        self.assertEqual((prompt, decode), ((8 * U, 1 * U), (3 * U, 0)),
                         "transient = reserved peak above what the step left; persistent = "
                         "free memory not given back")
        self.assertEqual(mp.serve_step_cost(10, 12, 5, 9), (0, 0), "negative readings are 0")
        self.assertEqual(mp.serve_margin(6 * U, [prompt, decode]), (9 * U, 8 * U, 1 * U))
        self.assertEqual(mp.serve_margin(10 * U, [prompt, decode])[0], 11 * U,
                         "a deeper probe peak still wins over a shallow serving step")
        g, sp, st = self.make(free=20 * U, reserve=6 * U, serve_costs=[prompt, decode])
        self.assertEqual((g.margin, g.keep, g.serve_step), (6 * U, 9 * U, (8 * U, 1 * U)))
        self.assertEqual(st.grown, [1024 + 11 * 512], "20 - 9 = 11 U more, not 20 - 6 = 14")
        self.assertGreaterEqual(st.free, 9 * U, "the measured reserve stays free")
        self.assertEqual(self.make(free=20 * U, reserve=6 * U)[0].keep, 6 * U,
                         "unmeasured: the probe's margin, as before")

    def test_the_margin_is_the_measured_peak_scaled_to_the_step(self):
        p = probe(rows=4096, reserve=int(5.26 * GIB))      # 1x B200, V4-Flash, --model only
        self.assertEqual(mp.step_margin(4096, p), int(5.26 * GIB))
        # a step carries the 4,096-row chunk plus one row per decode request (128)
        self.assertEqual(mp.step_margin(4096, p, 4224), int(int(5.26 * GIB) * 4224 / 4096))
        self.assertEqual(mp.step_margin(4096, p, 2048), int(5.26 * GIB), "never below the peak")
        # the cache growth over the probe is not a property of one step: not added
        for g in (int(6.61 * GIB), int(10.22 * GIB)):
            p.reserved_growth = g
            self.assertEqual(mp.step_margin(4096, p), int(5.26 * GIB))
        self.assertEqual(mp.step_margin(2048, p), mp.prefill_reserve_at(2048, p))

    def test_attach_grows_into_free_memory_beyond_the_margin(self):
        U = self.U
        g, sp, st = self.make(free=20 * U, reserve=7 * U)      # keep 7 U
        self.assertEqual(st.releases, 1, "one release, before the first request")
        self.assertEqual(len(st.grown), 1)
        n = st.grown[0]
        self.assertEqual((sp.blocks, st.blocks), (n, n))
        self.assertEqual(n, 1024 + 13 * 512, "20 - 7 = 13 U more")
        self.assertGreaterEqual(st.free, 7 * U, "the margin stays free")
        self.assertEqual(st.caps, [], "the probe's rows fit: no cap")

    def test_the_graph_pools_cache_does_not_pay_for_the_margin(self):
        U = self.U
        g, sp, st = self.make(free=4 * U, cached=16 * U, reserve=7 * U)
        self.assertEqual(st.grown, [1024 + 5 * 512], "(4 + 8 released) - 7 = 5 U, not 13")
        self.assertGreaterEqual(st.free, 7 * U)

    def test_no_room_beyond_the_margin_no_growth_and_no_second_release(self):
        U = self.U
        g, sp, st = self.make(free=5 * U, cached=2 * U)          # 5 + 1 released - 6 = 0
        self.assertEqual(st.grown, [])
        self.assertEqual(st.releases, 1)
        g.tick()                                        # step 1: the estimate is remembered
        self.assertEqual(st.releases, 1)

    def test_the_operator_util_keeps_the_share_and_grows_before_the_first_request(self):
        """A kept share used to wait for step 1,
        and that growth held the first step for 110.8 s on every 4x B300 EP4 rank."""
        U = self.U
        g, sp, st = self.make(free=20 * U, keep_util_share=True)
        self.assertEqual((st.releases, st.grown), (1, [1024 + 6 * 512]),
                         "20 - 6 prompt step - 8 share = 6 U, at attach")
        g.tick()
        self.assertEqual((st.releases, st.grown), (1, [1024 + 6 * 512]),
                         "step 1 neither releases nor grows")

    def test_the_graph_pools_cache_does_not_pay_for_the_margin_under_the_kept_share(self):
        """Under EP the share is kept, and the
        cache left after a release (graph pools) used to pay for the prompt step. On
        4x B300 EP4 the growth then took the whole prompt room and every prompt step
        ran at 2,048 rows. Release: 20 + 4 = 24 U free, 4 U still cached."""
        U = self.U
        g, sp, st = self.make(free=20 * U, cached=8 * U, keep_util_share=True)
        self.assertEqual(st.grown, [1024 + 10 * 512], "24 - 6 step - 8 share = 10 U, not 14")
        self.assertGreaterEqual(st.free - 8 * U, 6 * U, "one prompt step fits beside the share")

    def test_the_util_share_is_worth_its_size_in_blocks(self):
        U = self.U
        a = self.make(free=20 * U, reserve=7 * U)[2].grown[0]
        b_g, _, b = self.make(free=20 * U, reserve=7 * U, keep_util_share=True)
        b_g.tick()
        self.assertEqual(a - b.grown[0], 8 * 512, "the 8 U share")

    def test_a_step_with_more_rows_than_the_probe_keeps_more(self):
        U = self.U
        a = self.make(free=20 * U, reserve=6 * U)[2].grown[0]
        b = self.make(free=20 * U, reserve=6 * U, step_rows=8192)[2].grown[0]
        self.assertEqual(a - b, 6 * 512, "8,192 rows keep twice the 4,096-row peak")


class KeepUtilShareRuleTest(unittest.TestCase):
    """Who set gpu_memory_utilization decides whether the pool may grow past it."""

    def rule(self, util=None, ep=1, tp=1, env=None):
        args = types.SimpleNamespace(gpu_memory_utilization=util, expert_parallel_size=ep,
                                     tensor_parallel_size=tp)
        with mock.patch.dict(os.environ, {}, clear=False):
            for k in ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE", "WORLD_SIZE"):
                os.environ.pop(k, None)
            return kg.kv_growth_keeps_util_share(args, env if env is not None else {})

    def test_nobody_set_it(self):
        self.assertFalse(self.rule()[0])

    def test_the_operator_set_it(self):
        keep, why = self.rule(util=0.9)
        self.assertTrue(keep)
        self.assertIn("operator", why)

    def test_the_auto_config_plan_set_it(self):
        self.assertFalse(self.rule(util=0.95, env={"TND_AUTOCONFIG_ARGS": "gpu-memory-utilization"})[0])
        self.assertTrue(self.rule(util=0.95, env={"TND_AUTOCONFIG_ARGS": "max-num-seqs"})[0])
        self.assertTrue(self.rule(util=0.95, env={"TND_AUTOCONFIG_ARGS": ""})[0])

    def test_collectives_keep_it(self):
        self.assertTrue(self.rule(ep=2)[0])
        self.assertTrue(self.rule(tp=4)[0])
        self.assertTrue(self.rule(util=0.95, ep=4,
                                  env={"TND_AUTOCONFIG_ARGS": "gpu-memory-utilization"})[0])


class RunnerWiringTest(unittest.TestCase):
    """Which pools may grow (plan §4.1), decided by `_kv_space`."""

    def runner(self, **kvb):
        from tnd.model_runner import GenerationModelRunner
        r = GenerationModelRunner.__new__(GenerationModelRunner)
        r.device = "cpu"
        r._kvb = types.SimpleNamespace(**{"arena_bytes_per_block": None, "v4_ratios": None,
                                          "kv_lora_rank": 0, **kvb})
        return r

    def space(self, r, n=100, cap=200, rdma=False, tp=1, lib=True):
        with mock.patch("tnd.kv_cache.rdma_enabled", lambda: rdma), \
             mock.patch("tnd.config.tp_world_size", lambda: tp), \
             mock.patch("tnd.kv_growth.load_vmm_lib", lambda: FakeLib() if lib else None):
            return r._kv_space(n, cap)

    def test_the_reasons_to_stay_fixed(self):
        r = self.runner()
        self.assertIsNotNone(self.space(r))
        self.assertIsNone(self.space(r, cap=100))
        self.assertIsNone(self.space(r, rdma=True))
        self.assertIsNone(self.space(r, lib=False))
        r._tp_group = object()
        self.assertIsNone(self.space(r, tp=2))
        self.assertIsNotNone(self.space(r, tp=1))
        self.assertIsNone(self.space(self.runner(arena_bytes_per_block=7)),
                          "model-owned arenas (V4.1) stay fixed")
        self.assertIsNotNone(self.space(self.runner(arena_bytes_per_block=7, v4_ratios=[4])),
                             "V4's arenas come from the space")

    def test_a_step_carries_the_budget_plus_one_row_per_request(self):
        # 1x B200, 2026-11-12: the step cap is the parser's 8,192, the budget 4,096, 128
        # rows; kept at 8,192 rows the margin was 10.52 GiB and the pool shrank to 2,420
        r = self.runner()
        r.max_batch_size = 128
        r.max_num_batched_tokens = 8192
        self.assertEqual(r._step_rows(4096), 4224)
        r.max_num_batched_tokens = 4100
        self.assertEqual(r._step_rows(4096), 4100)
        r.max_num_batched_tokens = 0
        self.assertEqual(r._step_rows(4096), 4224)

    def test_the_space_holds_the_measured_blocks(self):
        sp = self.space(self.runner(), n=123, cap=456)
        self.assertEqual((sp.blocks, sp.capacity), (123, 456))


@unittest.skipUnless(torch.cuda.is_available() and kg.load_vmm_lib() is not None,
                     "needs a GPU and libtnd_alloc.so with tnd_vmm_arena_*")
class GpuTest(unittest.TestCase):

    def test_a_graph_captured_before_growth_writes_a_new_block(self):
        lib = kg.load_vmm_lib()
        sp = kg.KvSpace(capacity=4096, blocks=64, device="cuda", lib=lib)
        kv = sp.tensor((4, 2, 4096, 8, 16, 64), 2, torch.bfloat16)   # 16 KiB a block
        ptr = kv.data_ptr()
        idx = torch.zeros(1, dtype=torch.long, device="cuda")
        val = torch.ones(4, 2, 1, 8, 16, 64, dtype=torch.bfloat16, device="cuda")
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            kv.index_copy_(2, idx, val)                       # warm
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            kv.index_copy_(2, idx, val)
        sp.grow(1000)
        self.assertEqual(kv.data_ptr(), ptr)
        self.assertEqual(float(kv[:, :, 64:1000].float().abs().sum()), 0.0)
        idx.fill_(999)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(bool((kv[:, :, 999] == 1).all()), "the graph wrote a grown block")
        self.assertEqual(float(kv[:, :, 0].float().sum()), float(val.numel()))

    def test_the_fp8_window_dtypes_wrap(self):
        lib = kg.load_vmm_lib()
        sp = kg.KvSpace(capacity=256, blocks=8, device="cuda", lib=lib)
        pay = sp.tensor((3, 257 * 128 + 1, 448), 1, torch.float8_e4m3fn, unit=128)
        sc = sp.tensor((3, 257 * 128 + 1, 7), 1, torch.uint8, fill=127, unit=128)
        self.assertEqual(pay.dtype, torch.float8_e4m3fn)
        self.assertTrue(bool((sc[:, :8 * 128] == 127).all()))
        sp.grow(100)
        self.assertTrue(bool((sc[:, :100 * 128] == 127).all()))


if __name__ == "__main__":
    unittest.main()
