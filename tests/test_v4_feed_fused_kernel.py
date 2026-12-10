"""The fused compressor feed's torch twin equals the serial reference (P4 of
).

`kernels/v4_compress_prefill.compressor_feed` is ONE Triton launch per arena per
layer that feeds SEGMENTS -- runs of consecutive tokens ``p .. p + s - 1`` of a
sequence whose arenas already hold everything before ``p`` -- seeded from the fp32
ring the earlier tokens left. Its torch twin, `compressor_feed_torch`, runs the
same state machine on the CPU. This file pins the twin to the serial reference
the model was proven against: `V4PagedCompressor._feed_chunk_serial` + the
module's `finish_entry` + `write_entries_at` (`V4Attention._feed_context`'s
torch path with ``TND_V4_CHUNK_FEED_BATCHED=0``).

Compared, after one feed, on arenas that start out RANDOM in every slot of every
block (so a read from the wrong slot or a write to the wrong place shows):
  * the whole ring (m, l, acc) of every block and both layer rows (the feed
    writes layer row 1; row 0 must not move),
  * the whole entry arena,
  * the per-block key coverage bits.

Shapes: every start modulo 128 on the plain (ratio-128) lane and every start
modulo 4 at the start, middle and end of a block on the overlap (ratio-4) and
indexer (ratio-4, Hadamard + fp4) lanes, each with s in {1, 3, 4, 5, 127, 128,
2047, 2048}; starts inside the first block and at 0; several segments of
different sequences in one call; bf16 activations and a bf16 entry arena.

Also the wiring (`FusedFeedWiringTest`), on the CPU toy V4: with
``TND_V4_FEED_FUSED=1`` and the kernel stood in for by the twin, chunk 2+ takes
the fused feed -- one call per arena per layer -- and a chunked prompt still
equals the whole prompt; the capture form (`p_dev`) then runs at a start that is
not block-aligned; with the flag off, or on CPU tensors, nothing changes.

CPU only. The Triton kernel is pinned to the twin in
`tests/test_v4_feed_fused_kernel_gpu.py`.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from tnd.kernels import v4_compress_prefill as cp  # noqa: E402
from tnd.models.deepseek_v4_compressor import V4Compressor  # noqa: E402
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor  # noqa: E402

BS = 128                      # tokens per block (V4 runs 128 or 256)
RD = 8                        # rope dims of an entry
NL = 2                        # layer rows per arena; the feed writes row 1
SIZES = (1, 3, 4, 5, 127, 128, 2047, 2048)
# lane -> (ratio, entry width, rotate): the HCA lane, the CSA attention lane, and
# the CSA indexer lane (Hadamard + fp4 on finish)
LANES = {"plain": (128, 16, False), "overlap": (4, 16, False), "indexer": (4, 32, True)}


def _freqs(n: int, rd: int, theta: float = 160000.0) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2).float() / rd))
    t = torch.arange(n).float()
    return torch.polar(torch.ones(n, rd // 2), torch.outer(t, inv)).to(torch.complex64)


FREQS = _freqs(8192, RD)


def _module(lane: str, seed: int = 0) -> V4Compressor:
    """The compressor that owns ``ape`` and the norm weight for ``lane``."""
    ratio, width, rotate = LANES[lane]
    torch.manual_seed(seed)
    mod = V4Compressor(32, width, RD, ratio, rotate=rotate)
    with torch.no_grad():
        mod.ape.normal_()
        mod.norm.weight.uniform_(0.5, 1.5)
    return mod


def _arena(lane: str, n_blocks: int, seed: int,
           entry_dtype: torch.dtype = torch.float32) -> V4PagedCompressor:
    """An arena whose every ring slot and entry holds a distinct random value."""
    ratio, width, _ = LANES[lane]
    g = torch.Generator().manual_seed(seed)
    c = V4PagedCompressor(NL, n_blocks, BS, ratio, width, device="cpu",
                          entry_dtype=entry_dtype)
    c.m.copy_(torch.randn(c.m.shape, generator=g) * 2)
    c.l.copy_(torch.rand(c.l.shape, generator=g) + 0.5)
    c.acc.copy_(torch.randn(c.acc.shape, generator=g))
    c.entries.copy_(torch.randn(c.entries.shape, generator=g).to(entry_dtype))
    return c


def _serial(c, row, p, kv, sc, mod, dtype):
    """The reference: `_feed_chunk_serial`, the module's `finish_entry`,
    `write_entries_at` -- `V4Attention._feed_context`'s torch path."""
    js, ent = c._feed_chunk_serial(1, row, p, kv.float(), sc.float(), mod.ape)
    if js.numel():
        e = mod.finish_entry(ent, FREQS[js * c.ratio].unsqueeze(1), dtype)
        c.write_entries_at(1, row, js, e.reshape(js.numel(), -1))


def _twin(c, rows, starts, lens, kv, sc, mod, dtype, finish=None):
    cp.compressor_feed_torch(c, 1, rows, torch.tensor(starts), torch.tensor(lens), kv, sc,
                             mod.ape, mod.norm.weight, mod.norm.eps, FREQS, RD, mod.rotate,
                             dtype=dtype, finish=finish)


def _assert_same(tc, a, b, what: str, fp4: bool):
    """Every ring slot, every entry, every coverage bit of two arenas."""
    for name in ("m", "l", "acc"):
        x, y = getattr(a, name), getattr(b, name)
        fin = torch.isfinite(x)
        tc.assertTrue(torch.equal(fin, torch.isfinite(y)), f"{what}: {name}: -inf pattern differs")
        torch.testing.assert_close(y[fin], x[fin], rtol=1e-6, atol=1e-6,
                                   msg=lambda m, n=name: f"{what}: ring {n}: {m}")
    x, y = a.entries.float(), b.entries.float()
    if fp4:
        # fp4 rounding is a step function: a raw entry that differs in its last
        # bit may round to the neighbouring e2m1 code. The twin is bit-exact
        # against the serial form today; this keeps the check honest if a torch
        # release changes a reduction order -- at most 1 in 1,000 values may sit
        # on such a step.
        bad = (x - y).abs() > 1e-6 + 1e-6 * x.abs()
        tc.assertLessEqual(int(bad.sum()), max(1, bad.numel() // 1000),
                           f"{what}: {int(bad.sum())} indexer entry values differ")
    else:
        torch.testing.assert_close(y, x, rtol=1e-6, atol=1e-6,
                                   msg=lambda m: f"{what}: entries: {m}")
    tc.assertTrue(torch.equal(a._indexer_keyed, b._indexer_keyed),
                  f"{what}: key coverage bits differ")


def _case(tc, lane: str, segs, seed: int = 0, dtype=torch.float32,
          entry_dtype=torch.float32, in_dtype=torch.float32, finish=None):
    """Feed ``segs`` = [(p, s), ...] (distinct sequences) serially into one arena
    and in ONE twin call into another; compare."""
    ratio, width, rotate = LANES[lane]
    coff = 2 if ratio == 4 else 1
    mod = _module(lane, seed)
    g = torch.Generator().manual_seed(seed + 101)
    need = [(p + s - 1) // BS + 1 for p, s in segs]
    nb = sum(need) + 2
    perm = torch.randperm(nb, generator=g)
    rows, lo = [], 0
    for n in need:                                    # disjoint, scattered blocks per sequence
        rows.append(perm[lo:lo + n])
        lo += n
    spare = perm[-1]                                  # a block no sequence holds: row padding
    T = sum(s for _, s in segs)
    kv = torch.randn(T, coff * width, generator=g).to(in_dtype)
    sc = torch.randn(T, coff * width, generator=g).to(in_dtype)
    a = _arena(lane, nb, seed + 1, entry_dtype)
    b = _arena(lane, nb, seed + 1, entry_dtype)
    cols = max(need)
    bt = torch.stack([torch.cat([r, spare.repeat(cols - r.numel())]) for r in rows])
    with torch.no_grad():
        r0 = 0
        for (p, s), row in zip(segs, rows):
            _serial(a, row, p, kv[r0:r0 + s], sc[r0:r0 + s], mod, dtype)
            r0 += s
        _twin(b, bt, [p for p, _ in segs], [s for _, s in segs], kv, sc, mod, dtype, finish)
    _assert_same(tc, a, b, f"{lane} segments {segs}", fp4=rotate)


class TwinEqualsSerialTest(unittest.TestCase):

    def test_plain_lane_every_start_mod_128(self):
        for res in range(128):
            for s in SIZES:
                with self.subTest(p=256 + res, s=s):
                    _case(self, "plain", [(256 + res, s)], seed=res)

    def test_overlap_lane_every_start_mod_4(self):
        # every residue mod 4 at the start, the middle and the end of a block
        for off in (0, 1, 2, 3, 62, 63, 64, 65, 124, 125, 126, 127):
            for s in SIZES:
                with self.subTest(p=256 + off, s=s):
                    _case(self, "overlap", [(256 + off, s)], seed=off)

    def test_indexer_lane_every_start_mod_4(self):
        for off in (0, 1, 2, 3, 62, 63, 64, 65, 124, 125, 126, 127):
            for s in SIZES:
                with self.subTest(p=256 + off, s=s):
                    _case(self, "indexer", [(256 + off, s)], seed=off)

    def test_starts_inside_the_first_block(self):
        # the block of token p-1 IS the first block written
        for lane in LANES:
            for p in (1, 2, 3, 4, 5, 127):
                for s in SIZES:
                    with self.subTest(lane=lane, p=p, s=s):
                        _case(self, lane, [(p, s)], seed=p)

    def test_a_segment_from_position_zero(self):
        for lane in LANES:
            for s in SIZES:
                with self.subTest(lane=lane, s=s):
                    _case(self, lane, [(0, s)])

    def test_several_segments_in_one_call(self):
        # a 2,048-row chunk, decode-shaped rows, a fresh prompt, a short tail
        # across a block end, and block-aligned / ratio-aligned / unaligned starts
        segs = [(300, 2048), (0, 5), (1001, 1), (513, 127), (258, 3), (1024, 128),
                (126, 6), (2048, 1)]
        for lane in LANES:
            with self.subTest(lane=lane):
                _case(self, lane, segs, seed=7)

    def test_bf16_activations_and_entry_arena(self):
        # the served configuration: bf16 projections, finish in bf16, bf16 arena
        for lane in ("overlap", "indexer", "plain"):
            for p, s in ((300, 2048), (257, 5), (383, 128), (1, 1)):
                with self.subTest(lane=lane, p=p, s=s):
                    _case(self, lane, [(p, s)], seed=p, dtype=torch.bfloat16,
                          entry_dtype=torch.bfloat16, in_dtype=torch.bfloat16)

    def test_mirror_finisher_equals_the_module_finisher(self):
        # `finish_entries_torch` (what the GPU test compares the kernel against)
        # is the module's `finish_entry`
        for lane in LANES:
            mod = _module(lane, 3)
            raw = torch.randn(9, LANES[lane][1])
            js = torch.arange(9) * 5 + 2
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(lane=lane, dtype=dtype):
                    want = mod.finish_entry(raw, FREQS[js * mod.ratio].unsqueeze(1), dtype).reshape(9, -1)
                    got = cp.finish_entries_torch(raw, js, mod.ratio, mod.norm.weight, mod.norm.eps,
                                                  FREQS, RD, mod.rotate, dtype=dtype)
                    self.assertEqual(got.dtype, want.dtype)
                    self.assertTrue(torch.equal(got, want), f"{lane} {dtype}: mirror differs")

    def test_the_twin_with_its_own_finisher_equals_the_serial_form(self):
        # finish=None is how the GPU test and the wiring test run the twin
        for lane in LANES:
            with self.subTest(lane=lane):
                _case(self, lane, [(300, 2048), (258, 3)], seed=11, finish=None)

    def test_refuses_mismatched_segments(self):
        c = _arena("overlap", 8, 0)
        mod = _module("overlap")
        kv = torch.zeros(10, 32)
        with self.assertRaises(ValueError):
            _twin(c, torch.zeros(2, 4, dtype=torch.long), [3], [10], kv, kv, mod, torch.float32)
        with self.assertRaises(ValueError):
            _twin(c, torch.zeros(1, 4, dtype=torch.long), [3], [11], kv, kv, mod, torch.float32)


SLOTS = 5                     # request slots of a per-request HCA ring; the last is trash


def _ring_case(tc, segs, bs: int, seed: int = 0):
    """Feed ``segs`` = [(p, s, slot, bank), ...] (distinct sequences) serially into
    a per-BLOCK HCA arena and in ONE twin call into a per-REQUEST one
    (``ring_slots``) whose bank starts with the state the per-block ring carries
    in, every block of the segment bound to the bank. The entries and coverage
    must match, each bank must hold the per-block ring of the segment's last
    block, and nothing else in the ring may move. Returns the per-request arena."""
    ratio, width, _ = LANES["plain"]
    mod = _module("plain", seed)
    g = torch.Generator().manual_seed(seed + 101)
    need = [(p + s - 1) // bs + 1 for p, s, _, _ in segs]
    nb = sum(need) + 2
    perm = torch.randperm(nb, generator=g)
    rows, lo = [], 0
    for n in need:
        rows.append(perm[lo:lo + n])
        lo += n
    cols = max(need)
    bt = torch.stack([torch.cat([r, perm[-1].repeat(cols - r.numel())]) for r in rows])
    T = sum(s for _, s, _, _ in segs)
    kv = torch.randn(T, width, generator=g)
    sc = torch.randn(T, width, generator=g)
    ref = V4PagedCompressor(NL, nb, bs, ratio, width, device="cpu")
    got = V4PagedCompressor(NL, nb, bs, ratio, width, device="cpu", ring_slots=SLOTS)
    for c in (ref, got):
        c.m.copy_(torch.randn(c.m.shape, generator=g) * 2)
        c.l.copy_(torch.rand(c.l.shape, generator=g) + 0.5)
        c.acc.copy_(torch.randn(c.acc.shape, generator=g))
    ref.entries.copy_(torch.randn(ref.entries.shape, generator=g))
    got.entries.copy_(ref.entries)
    banks = []
    for (p, s, slot, bank), row in zip(segs, rows):
        ra = 2 * slot + bank
        banks.append(ra)
        prev = row[max(p - 1, 0) // bs]
        for name in ("m", "l", "acc"):
            getattr(got, name)[:, ra] = getattr(ref, name)[:, prev]
        blocks = row[p // bs:(p + s - 1) // bs + 1]
        got.ring_bind(blocks, torch.full_like(blocks, ra))
    before = {name: getattr(got, name).clone() for name in ("m", "l", "acc")}
    with torch.no_grad():
        r0 = 0
        for (p, s, _, _), row in zip(segs, rows):
            _serial(ref, row, p, kv[r0:r0 + s], sc[r0:r0 + s], mod, torch.float32)
            r0 += s
        _twin(got, bt, [p for p, _, _, _ in segs], [s for _, s, _, _ in segs], kv, sc, mod,
              torch.float32)
    what = f"per-request ring bs={bs} segments {segs}"
    torch.testing.assert_close(got.entries, ref.entries, rtol=1e-6, atol=1e-6,
                               msg=lambda m: f"{what}: entries: {m}")
    tc.assertTrue(torch.equal(got._indexer_keyed, ref._indexer_keyed),
                  f"{what}: key coverage bits differ")
    moved = torch.zeros(got.m.shape[:2], dtype=torch.bool)
    for (p, s, _, _), row, ra in zip(segs, rows, banks):
        last = row[(p + s - 1) // bs]
        moved[1, ra] = True
        for name in ("m", "l", "acc"):
            want, have = getattr(ref, name)[1, last], getattr(got, name)[1, ra]
            fin = torch.isfinite(want)
            tc.assertTrue(torch.equal(fin, torch.isfinite(have)),
                          f"{what}: bank {ra} {name}: -inf pattern differs from the last block's ring")
            torch.testing.assert_close(have[fin], want[fin], rtol=1e-6, atol=1e-6,
                                       msg=lambda m, n=name, a=ra: f"{what}: bank {a} {n}: {m}")
    for name in ("m", "l", "acc"):
        tc.assertTrue(torch.equal(getattr(got, name)[~moved], before[name][~moved]),
                      f"{what}: {name} moved outside the segments' banks")
    return got, banks


def _empty(c, ra) -> bool:
    return bool(torch.isneginf(c.m[1, ra]).all() and (c.l[1, ra] == 0).all()
                and (c.acc[1, ra] == 0).all())


class PerRequestRingTest(unittest.TestCase):
    """`compressor_feed_torch` on an HCA arena whose accumulators live in a
    request's bank (`V4PagedCompressor`, ``ring_slots``) leaves the bank with
    what the serial feed leaves in the segment's last block."""

    def test_mid_block_start_across_block_ends_to_mid_block(self):
        for bs in (128, 256):
            for bank in (0, 1):
                with self.subTest(bs=bs, bank=bank):
                    p, s = 2 * bs + 45, 2 * bs + 100           # crosses 3 (bs 128) / 2 block ends
                    got, (ra,) = _ring_case(self, [(p, s, 1, bank)], bs, seed=bs + bank)
                    self.assertFalse(_empty(got, ra), "the segment ends mid-window: the entry is open")

    def test_a_segment_that_ends_on_a_block_end_leaves_the_bank_empty(self):
        for bs in (128, 256):
            with self.subTest(bs=bs):
                p = 2 * bs + 45
                got, (ra,) = _ring_case(self, [(p, 5 * bs - p, 2, 1)], bs, seed=3)
                self.assertTrue(_empty(got, ra))

    def test_a_segment_inside_one_block(self):
        for bs in (128, 256):
            for p, s in ((2 * bs + 10, 50), (2 * bs + 3, bs - 10)):
                with self.subTest(bs=bs, p=p, s=s):
                    got, (ra,) = _ring_case(self, [(p, s, 0, 1)], bs, seed=p)
                    self.assertFalse(_empty(got, ra))

    def test_block_aligned_and_zero_starts(self):
        for bs in (128, 256):
            for p, s in ((3 * bs, bs + 7), (0, 2 * bs + 5), (bs, 1)):
                with self.subTest(bs=bs, p=p, s=s):
                    _ring_case(self, [(p, s, 3, 0)], bs, seed=p + s)

    def test_several_segments_in_one_call(self):
        segs = [(301, 700, 0, 1), (0, 5, 1, 0), (1001, 1, 2, 1), (513, 127, 3, 0)]
        for bs in (128, 256):
            with self.subTest(bs=bs):
                _ring_case(self, segs, bs, seed=17)


class GatesTest(unittest.TestCase):

    def test_flag_is_on_by_default(self):
        """Default ON since 2026-10-13 (+25 % c64 prompt tok/s on a B300);
        ``TND_V4_FEED_FUSED=0`` turns it off."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TND_V4_FEED_FUSED", None)
            self.assertTrue(cp.feed_fused_on())
        with mock.patch.dict(os.environ, {"TND_V4_FEED_FUSED": "0"}):
            self.assertFalse(cp.feed_fused_on())

    def test_cpu_tensors_do_not_take_the_kernel(self):
        c = _arena("overlap", 4, 0)
        self.assertFalse(cp.feed_fused_ok(c, _module("overlap"), torch.zeros(4, 32),
                                          torch.bfloat16))

    def test_kernel_refuses_cpu_tensors(self):
        c = _arena("overlap", 4, 0)
        mod = _module("overlap")
        with self.assertRaises(RuntimeError):
            cp.compressor_feed(c, 1, torch.zeros(1, 4, dtype=torch.long), torch.tensor([4]),
                               torch.tensor([4]), torch.zeros(4, 32), torch.zeros(4, 32), mod.ape,
                               mod.norm.weight, mod.norm.eps, FREQS, RD, False)

    def test_keyed_bytes_is_a_view_of_the_coverage_bits(self):
        c = _arena("indexer", 6, 0)
        c.keyed_bytes()[4] = 1
        self.assertTrue(bool(c.keyed(torch.tensor([4]))[0]))
        self.assertFalse(bool(c.keyed(torch.tensor([3]))[0]))


# ---- the wiring, on the CPU toy V4 ---------------------------------------------------

import test_v4_chunk_prefill_road as road  # noqa: E402
import test_v4_chunk_graph_mode as gm  # noqa: E402
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor as _PC  # noqa: E402


def _twin_kernel(calls):
    """Stands in for the Triton launch: the twin, finishing in the toy's fp32."""
    def run(comp, layer_row, block_table, starts, lens, kv, score, ape, norm_weight, eps,
            freqs_cis, rd, rotate, fp4_block=32, fp8_round=False, ring_block_table=None):
        assert not fp8_round, "the toy has no kv_fp8 compressor"
        calls.append((comp.ratio, comp.width, int(layer_row), int(lens.reshape(-1)[0])))
        cp.compressor_feed_torch(comp, layer_row, block_table, starts, lens, kv, score, ape,
                                 norm_weight, eps, freqs_cis, rd, rotate, fp4_block,
                                 dtype=torch.float32, ring_block_table=ring_block_table)
    return run


class FusedFeedWiringTest(unittest.TestCase):

    def setUp(self):
        # This class checks the fused feed's chunk wiring against the serial torch feed. The
        # fp8 entry rounding V4 applies by declaration (deepseek_v4_runner, "THE MODEL'S
        # ROUNDING", 2026-11-22) is checked on its own by the FP8-page tests; here it is kept
        # off on both sides, so a rounding boundary cannot hide or fake a wiring difference.
        import tnd.models.deepseek_v4_runner as _runner
        decl = _runner.v4_lane_declarations
        patcher = mock.patch.object(_runner, "v4_lane_declarations",
                                    lambda *a, **k: {**decl(*a, **k), "entries": None})
        patcher.start()
        self.addCleanup(patcher.stop)
        torch.manual_seed(1)
        self.tokens = torch.randint(0, road.VOCAB, (road.N_TOK,)).tolist()
        self.one_model = road._model()
        self.one = road._forward(self.one_model, self.tokens, 0)
        self.one_arenas = road._arenas(self.one_model, road.N_TOK)

    def _fused(self, cuts):
        calls = []
        with mock.patch.dict(os.environ, {"TND_V4_FEED_FUSED": "1"}), \
                mock.patch.object(cp, "feed_fused_ok", lambda *a, **k: True), \
                mock.patch.object(cp, "compressor_feed", _twin_kernel(calls)), \
                mock.patch.object(_PC, "feed_chunk", wraps=_PC.feed_chunk, autospec=True) as torch_feed:
            m, got, road_calls, _ = road._run_chunked(cuts, self.tokens)
        self.assertGreater(road_calls, 0, "chunk 2+ did not take the prefill road")
        self.assertEqual(torch_feed.call_count, 0, "the torch feed still ran")
        return m, got, calls

    def _check_equal(self, m, got, cuts):
        torch.testing.assert_close(got, self.one, rtol=1e-4, atol=1e-4)
        arenas = road._arenas(m, road.N_TOK)
        for k in self.one_arenas:
            if k.startswith("index"):
                self._assert_fp4_arena_close(k, arenas[k], self.one_arenas[k], cuts)
            else:
                torch.testing.assert_close(arenas[k], self.one_arenas[k], rtol=1e-4, atol=1e-4,
                                           msg=f"arena {k} differs after chunks at {cuts}")

    def _assert_fp4_arena_close(self, key, fused, serial, cuts):
        """Compare an `index`-prefixed arena (the rotating indexer lanes, which
        round every entry to fp4 -- `deepseek_v4_compressor.py`'s `rotate=True`
        path).

        Measured 2026-11-19 (preflight container, torch 2.8.0 cpu, linux/amd64,
        seed 1, cuts [97, 203]): entry 61 of `index4[0]` held the pre-quantisation
        value 0.6249999403953552 on the whole-prompt (serial) path and
        0.6250000596046448 on the chunked (fused) path -- a difference of one
        fp32 ULP, from the two paths summing the same terms in a different
        order (`V4PagedCompressor._feed_chunk_serial` runs once over the whole
        prompt; the fused feed runs once per chunk over a running fp32 ring).
        That pair straddles 0.625 = 1.25 * scale, and 1.25 is exactly the
        midpoint between the e2m1 codes 1 and 1.5 (`round_to_e2m1`'s 15-value
        grid, scale 0.5 here). One path rounds down, the other up, so a
        difference of one ULP before quantisation becomes 0.25 after it, while
        every other element of the same row differs by at most the same few
        ULPs and rounds to the SAME code (`tests/test_attention_sink.py`'s
        docstring makes the general point: a discontinuous quantiser turns
        continuous noise into a step). That is a property of comparing two
        fp32 reductions through a 15-point grid, not a defect in either feed.

        So this assigns one entry per row a budget of one e2m1 grid step
        (computed from that entry's own scale, not a fixed number) before
        failing, and keeps the plain `rtol=atol=1e-4` check everywhere else in
        the row. A real bug -- wrong rows, a transposed lane, a dropped
        chunk -- moves far more than one entry, or moves one entry by more
        than a grid step, and still fails.
        """
        from tnd.models.deepseek_v4_quant import FP4_MAX

        diff = (fused.float() - serial.float()).abs()
        close = diff <= 1e-4 + 1e-4 * serial.float().abs()
        if close.all():
            return

        bad = (~close).nonzero()
        self.assertLessEqual(
            bad.shape[0], diff.shape[0],
            f"arena {key} differs at {bad.shape[0]} of {diff.numel()} entries after "
            f"chunks at {cuts}; expected at most one boundary entry per row")

        for row in bad[:, 0].tolist():
            amax = serial[row].float().abs().amax().clamp(min=FP4_MAX * (2.0 ** -126))
            scale = 2.0 ** torch.ceil(torch.log2(amax / FP4_MAX))
            step_budget = 2.0 * scale.item()  # the largest gap in {0,.5,1,1.5,2,3,4,6}
            row_diff = diff[row]
            self.assertLessEqual(
                row_diff.max().item(), step_budget,
                f"arena {key} row {row} differs by more than one fp4 grid step "
                f"({row_diff.max().item():.6g} > {step_budget:.6g} at scale {scale.item():.6g}) "
                f"after chunks at {cuts}; a quantisation-boundary ULP flip does not move a row "
                f"by more than this")
            self.assertLessEqual(
                int((row_diff > 1e-4).sum().item()), 1,
                f"arena {key} row {row} has more than one entry outside tolerance after "
                f"chunks at {cuts}; a single boundary flip moves at most one")

    def test_chunked_prompt_through_the_fused_feed_equals_the_whole_prompt(self):
        cuts = [97, 203]
        m, got, calls = self._fused(cuts)
        self._check_equal(m, got, cuts)
        # the toy has two CSA layers (an attention arena + an indexer lane each)
        # and one HCA layer: 5 launches per chunk, 2 chunks after the first
        self.assertEqual(len(calls), 10, f"one launch per arena per layer per chunk: {calls}")

    def test_many_short_chunks(self):
        # 1-, 4- and 31-token chunks, a chunk ending on a block end, unaligned starts
        cuts = [5, 9, 40, 129, 130, 250]
        m, got, _ = self._fused(cuts)
        self._check_equal(m, got, cuts)

    def test_flag_off_never_calls_the_fused_feed(self):
        boom = mock.Mock(side_effect=AssertionError("fused feed called with the flag off"))
        with mock.patch.dict(os.environ, {"TND_V4_FEED_FUSED": "0"}), \
                mock.patch.object(cp, "compressor_feed", boom):
            m, got, _, _ = road._run_chunked([97, 203], self.tokens)
        boom.assert_not_called()
        self._check_equal(m, got, [97, 203])

    def test_flag_on_cpu_tensors_keep_the_torch_feed(self):
        boom = mock.Mock(side_effect=AssertionError("fused feed called on CPU tensors"))
        with mock.patch.dict(os.environ, {"TND_V4_FEED_FUSED": "1"}), \
                mock.patch.object(cp, "compressor_feed", boom):
            m, got, _, _ = road._run_chunked([97, 203], self.tokens)
        boom.assert_not_called()
        self._check_equal(m, got, [97, 203])

    def test_capture_form_replays_at_a_start_that_is_not_block_aligned(self):
        # Without the fused feed the capture form refuses such a chunk
        # (`test_v4_chunk_graph_mode.test_unaligned_chunk_is_refused`): the batched
        # feed needs block-aligned starts. The fused feed reads the start from the
        # device, so the same capture form runs at 301 with a representative 136.
        torch.manual_seed(3)
        tokens = torch.randint(0, road.VOCAB, (gm.N,)).tolist()
        p = 301

        def first():
            m = road._model()
            road._forward(m, tokens[:p], 0, n_total=gm.N)
            return m
        a = first()
        with torch.no_grad():
            want = a.stack.prefill_paged(torch.tensor([tokens[p:gm.N]]), a._win, gm._row(),
                                         gm._slots(p, gm.N), comps=a._comps, start_pos=p)[0, -1]
        b = first()
        calls = []
        with mock.patch.dict(os.environ, {"TND_V4_FEED_FUSED": "1"}), \
                mock.patch.object(cp, "feed_fused_ok", lambda *a_, **k: True), \
                mock.patch.object(cp, "compressor_feed", _twin_kernel(calls)), torch.no_grad():
            got = b.stack.prefill_paged(torch.tensor([tokens[p:gm.N]]), b._win, gm._row(),
                                        gm._slots(p, gm.N), comps=b._comps, start_pos=136,
                                        p_dev=torch.tensor(p), ctx_bucket=gm.CTX)[0, -1]
        self.assertEqual(len(calls), 5)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        ea, eb = road._arenas(a, gm.N), road._arenas(b, gm.N)
        for k in ea:
            torch.testing.assert_close(eb[k], ea[k], rtol=1e-4, atol=1e-4,
                                       msg=f"arena {k} differs between the capture form and eager")


if __name__ == "__main__":
    unittest.main()
