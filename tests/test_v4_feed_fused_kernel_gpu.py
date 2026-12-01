"""The fused compressor feed's Triton kernel against its torch twin, on a GPU
(P4 of).

`kernels/v4_compress_prefill.compressor_feed` (one launch per arena per layer)
against `compressor_feed_torch` (the state machine `tests/test_v4_feed_fused_kernel.py`
pins to the serial reference), on the same random arenas and the same bf16
projections, at the served widths: the HCA lane (ratio 128, width 512), the CSA
attention lane (ratio 4, width 512) and the CSA indexer lane (ratio 4, width 128,
Hadamard + fp4). Block sizes 128 and 256.

Pinned:
  * every ring slot of every block (both layer rows), every entry, every key
    coverage bit -- for every start modulo 4 at the start, middle and end of a
    block (ratio 4), every start modulo 128 (ratio 128), and s in {1, 3, 4, 5,
    127, 128, 2047, 2048};
  * several segments of different sequences in one launch;
  * a CUDA-graph capture replayed at a different start equals the eager launch
    at that start;
  * the launch makes no device->host read (CUDA sync-debug mode "error", and no
    tensor->Python conversion);
  * `V4Attention._feed_context` with ``TND_V4_FEED_FUSED=1`` leaves the arenas the
    torch feed leaves, eager and with a device start;
  * on a per-request HCA ring (``ring_slots``): the feed and prefill kernels, and
    the fused decode step `v4_decode_fused.compressor_step`, plain and with the
    speculative shadow, against the torch decode step; a CUDA-graph replay of the
    decode step after the blocks are bound to other slots equals an eager launch
    of the same kernel.

Entries are compared as the fused-prefill test compares them
(`tests/test_v4_compress_prefill_fused.py`): the kernel pools in tiles and rounds
through bf16 at the module's points, so a value may sit on the other side of a
bf16 or e2m1 rounding step from the twin's.
"""
from __future__ import annotations

import copy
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

RD = 64
NL = 2
SIZES = (1, 3, 4, 5, 127, 128, 2047, 2048)
LANES = {"plain": (128, 512, False), "overlap": (4, 512, False), "indexer": (4, 128, True)}
_ON_GPU = torch.cuda.is_available() and cp.HAVE_TRITON


def _freqs(n: int, rd: int, theta: float = 160000.0) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2).float() / rd))
    t = torch.arange(n).float()
    return torch.polar(torch.ones(n, rd // 2), torch.outer(t, inv)).to(torch.complex64)


def _module(lane, seed=0):
    ratio, width, rotate = LANES[lane]
    torch.manual_seed(seed)
    mod = V4Compressor(64, width, RD, ratio, rotate=rotate).cuda()
    with torch.no_grad():
        mod.ape.normal_()
        mod.norm.weight.uniform_(0.5, 1.5)
    return mod


def _arena(lane, n_blocks, bs, seed):
    ratio, width, _ = LANES[lane]
    g = torch.Generator(device="cuda").manual_seed(seed)
    c = V4PagedCompressor(NL, n_blocks, bs, ratio, width, device="cuda",
                          entry_dtype=torch.bfloat16)
    c.m.copy_(torch.randn(c.m.shape, generator=g, device="cuda") * 2)
    c.l.copy_(torch.rand(c.l.shape, generator=g, device="cuda") + 0.5)
    c.acc.copy_(torch.randn(c.acc.shape, generator=g, device="cuda"))
    c.entries.copy_(torch.randn(c.entries.shape, generator=g, device="cuda").to(torch.bfloat16))
    return c


def _clone(c):
    d = V4PagedCompressor(c.n_layers, c.num_blocks, c.block_size, c.ratio, c.width,
                          device="cuda", entry_dtype=c.entries.dtype)
    for name in ("m", "l", "acc", "entries", "_indexer_keyed"):
        getattr(d, name).copy_(getattr(c, name))
    return d


class _Setup:
    """Segments, block rows, projections and two identical arenas for one case."""

    def __init__(self, lane, segs, bs=128, seed=0):
        ratio, width, rotate = LANES[lane]
        coff = 2 if ratio == 4 else 1
        self.lane, self.segs, self.rotate = lane, segs, rotate
        self.mod = _module(lane, seed)
        g = torch.Generator().manual_seed(seed + 101)
        need = [(p + s - 1) // bs + 1 for p, s in segs]
        nb = sum(need) + 2
        perm = torch.randperm(nb, generator=g)
        rows, lo = [], 0
        for n in need:
            rows.append(perm[lo:lo + n])
            lo += n
        cols = max(need)
        self.bt = torch.stack([torch.cat([r, perm[-1].repeat(cols - r.numel())])
                               for r in rows]).to(torch.int32).cuda()
        T = sum(s for _, s in segs)
        self.kv = torch.randn(T, coff * width, generator=g).to(torch.bfloat16).cuda()
        self.sc = torch.randn(T, coff * width, generator=g).to(torch.bfloat16).cuda()
        self.starts = torch.tensor([p for p, _ in segs], dtype=torch.int32, device="cuda")
        self.lens = torch.tensor([s for _, s in segs], dtype=torch.int32, device="cuda")
        self.freqs = _freqs(8192, RD).cuda()
        self.ref = _arena(lane, nb, bs, seed + 1)
        self.got = _clone(self.ref)

    def args(self, comp, starts=None):
        m = self.mod
        return (comp, 1, self.bt, self.starts if starts is None else starts, self.lens,
                self.kv, self.sc, m.ape, m.norm.weight, m.norm.eps, self.freqs, RD, m.rotate)

    def twin(self, comp, starts=None):
        cp.compressor_feed_torch(*self.args(comp, starts), dtype=torch.bfloat16)

    def kernel(self, comp, starts=None):
        cp.compressor_feed(*self.args(comp, starts))


def _assert_close_arenas(tc, ref, got, what, fp4):
    for name in ("m", "l", "acc"):
        a, b = getattr(ref, name), getattr(got, name)
        fin = torch.isfinite(a)
        tc.assertTrue(torch.equal(fin, torch.isfinite(b)), f"{what}: {name}: -inf pattern differs")
        scale = a[fin].abs().max().item() + 1
        err = (a[fin] - b[fin]).abs().max().item() if fin.any() else 0.0
        tc.assertLess(err, 1e-4 * scale, f"{what}: ring {name} differs by {err:.3g}")
    a, b = ref.entries.float(), got.entries.float()
    d = (a - b).abs()
    scale = a.abs().max().item() + 1e-6
    tc.assertLess(d.max().item() / scale, 2e-2 if not fp4 else 2.5e-1,
                  f"{what}: entries differ by {d.max().item():.4g} of {scale:.4g}")
    tc.assertLess(d.mean().item() / scale, 1e-3, f"{what}: entries differ on average")
    tc.assertTrue(torch.equal(ref._indexer_keyed, got._indexer_keyed),
                  f"{what}: key coverage bits differ")


@unittest.skipUnless(_ON_GPU, "needs CUDA + Triton")
class KernelEqualsTwinTest(unittest.TestCase):

    def _check(self, lane, segs, bs=128, seed=0):
        st = _Setup(lane, segs, bs, seed)
        with torch.no_grad():
            st.twin(st.ref)
            st.kernel(st.got)
        torch.cuda.synchronize()
        _assert_close_arenas(self, st.ref, st.got, f"{lane} bs={bs} segments {segs}", st.rotate)

    def test_ratio4_lanes_every_start_mod_4(self):
        for lane in ("overlap", "indexer"):
            for bs in (128, 256):
                for off in (0, 1, 2, 3, 62, 63, 64, 65, bs - 4, bs - 3, bs - 2, bs - 1):
                    for s in SIZES:
                        with self.subTest(lane=lane, bs=bs, p=2 * bs + off, s=s):
                            self._check(lane, [(2 * bs + off, s)], bs, seed=off)

    def test_ratio128_every_start_mod_128(self):
        for res in range(128):
            for s in SIZES:
                with self.subTest(p=256 + res, s=s):
                    self._check("plain", [(256 + res, s)], 128, seed=res)

    def test_starts_in_the_first_block_and_at_zero(self):
        for lane in LANES:
            for p in (0, 1, 2, 3, 5, 127):
                for s in SIZES:
                    with self.subTest(lane=lane, p=p, s=s):
                        self._check(lane, [(p, s)], 128, seed=p)

    def test_several_segments_in_one_launch(self):
        segs = [(300, 2048), (0, 5), (1001, 1), (513, 127), (258, 3), (1024, 128),
                (126, 6), (2048, 1)]
        for lane in LANES:
            with self.subTest(lane=lane):
                self._check(lane, segs, 128, seed=7)

    def test_a_chunk_beside_many_decode_rows(self):
        """A merged mixed step: one chunk, then 40 one-row decode segments at
        assorted starts (block-aligned, window-aligned, neither), and one empty
        segment. Each segment owns ``len // ratio + 2`` programs of the 1-D grid, so
        the decode rows' programs sit past the chunk's; a wrong segment lookup
        leaves some decode row's ring or entry unwritten."""
        segs = [(4096, 1500)] + [(1024 + 37 * i, 1) for i in range(20)] + [(700, 0)] \
            + [(128 * i + (i % 5), 1) for i in range(1, 21)]
        for lane in LANES:
            with self.subTest(lane=lane):
                self._check(lane, segs, 128, seed=11)

    def test_capture_replays_at_another_start(self):
        # captured at a block-aligned start, replayed at one that is not
        for lane in LANES:
            with self.subTest(lane=lane):
                st = _Setup(lane, [(457, 2048)], 128, seed=5)     # the table fits both starts
                init = _clone(st.ref)
                starts = torch.tensor([256], dtype=torch.int32, device="cuda")
                st.kernel(_clone(init), starts)                    # JIT before capture
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    st.kernel(st.got, starts)
                for name in ("m", "l", "acc", "entries", "_indexer_keyed"):
                    getattr(st.got, name).copy_(getattr(init, name))
                starts.fill_(457)
                g.replay()
                st.kernel(st.ref, torch.tensor([457], dtype=torch.int32, device="cuda"))
                torch.cuda.synchronize()
                for name in ("m", "l", "acc", "entries", "_indexer_keyed"):
                    self.assertTrue(torch.equal(getattr(st.ref, name), getattr(st.got, name)),
                                    f"{lane}: {name} differs between the replay and the eager launch")

    def test_no_host_reads(self):
        st = _Setup("indexer", [(301, 2048), (77, 1)], 128, seed=9)
        st.kernel(_clone(st.ref))                                  # JIT outside the guard
        torch.cuda.synchronize()
        _assert_no_host_reads(self, lambda: st.kernel(st.got))


def _assert_no_host_reads(tc, run):
    """``run()`` makes no device->host read: CUDA sync-debug mode "error", and no
    tensor->Python conversion."""
    from test_v4_chunk_road_host_reads import _READS
    from test_v4_cuda_graph_safety import forbid_host_scalar_writes
    saved = {n: getattr(torch.Tensor, n) for n in _READS}
    hits = []

    def boom(name):
        def f(self, *a, **k):
            hits.append(name)
            return saved[name](self, *a, **k)
        return f
    for n in _READS:
        setattr(torch.Tensor, n, boom(n))
    prev = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with forbid_host_scalar_writes():
            run()
    finally:
        torch.cuda.set_sync_debug_mode(prev)
        for n, fn in saved.items():
            setattr(torch.Tensor, n, fn)
    tc.assertEqual(hits, [], f"host reads in compressor_feed: {hits[:10]}")


# ---- a per-request HCA ring (`V4PagedCompressor`, ``ring_slots``) -----------------

SLOTS = 48                    # request slots; the last is the trash slot


def _ring_arena(n_blocks, bs, seed, ring_slots=SLOTS):
    """A ratio-128 arena at the served width, random in every ring address and
    entry; per request when ``ring_slots``, else per block."""
    ratio, width, _ = LANES["plain"]
    g = torch.Generator(device="cuda").manual_seed(seed)
    c = V4PagedCompressor(NL, n_blocks, bs, ratio, width, device="cuda",
                          entry_dtype=torch.bfloat16, ring_slots=ring_slots)
    c.m.copy_(torch.randn(c.m.shape, generator=g, device="cuda") * 2)
    c.l.copy_(torch.rand(c.l.shape, generator=g, device="cuda") + 0.5)
    c.acc.copy_(torch.randn(c.acc.shape, generator=g, device="cuda"))
    c.entries.copy_(torch.randn(c.entries.shape, generator=g, device="cuda").to(torch.bfloat16))
    return c


def _copy_state(dst, src):
    for name in ("m", "l", "acc", "entries", "_indexer_keyed"):
        getattr(dst, name).copy_(getattr(src, name))


def _bind(c, rows, segs, bs):
    """Every block a segment's tokens fall in -> its bank ``2 * slot + bank``."""
    for (p, s, slot, bank), row in zip(segs, rows):
        if s > 0:
            blocks = row[p // bs:(p + s - 1) // bs + 1].cuda()
            c.ring_bind(blocks, torch.full_like(blocks, 2 * slot + bank))


class _RingSetup:
    """``segs`` = [(p, s, slot, bank), ...] of distinct sequences on two identical
    per-request arenas (twin / kernel), every block of a segment bound to its bank."""

    def __init__(self, segs, bs=128, seed=0):
        _, width, _ = LANES["plain"]
        self.segs, self.bs = segs, bs
        self.mod = _module("plain", seed)
        g = torch.Generator().manual_seed(seed + 101)
        need = [(p + max(s, 1) - 1) // bs + 1 for p, s, _, _ in segs]
        nb = sum(need) + 2
        perm = torch.randperm(nb, generator=g)
        self.rows, lo = [], 0
        for n in need:
            self.rows.append(perm[lo:lo + n])
            lo += n
        cols = max(need)
        self.bt = torch.stack([torch.cat([r, perm[-1].repeat(cols - r.numel())])
                               for r in self.rows]).to(torch.int32).cuda()
        T = sum(s for _, s, _, _ in segs)
        self.kv = torch.randn(T, width, generator=g).to(torch.bfloat16).cuda()
        self.sc = torch.randn(T, width, generator=g).to(torch.bfloat16).cuda()
        self.starts = torch.tensor([p for p, _, _, _ in segs], dtype=torch.int32, device="cuda")
        self.lens = torch.tensor([s for _, s, _, _ in segs], dtype=torch.int32, device="cuda")
        self.freqs = _freqs(8192, RD).cuda()
        self.ref = _ring_arena(nb, bs, seed + 1)
        self.got = _ring_arena(nb, bs, seed + 1)
        for c in (self.ref, self.got):
            _bind(c, self.rows, segs, bs)

    def args(self, comp, starts=None):
        m = self.mod
        return (comp, 1, self.bt, self.starts if starts is None else starts, self.lens,
                self.kv, self.sc, m.ape, m.norm.weight, m.norm.eps, self.freqs, RD, m.rotate)

    def scratch(self):
        """Ring addresses the kernel may write and the twin does not: the slots'
        other banks (the wrapper copies each bank there) and the trash slot (an
        empty segment's start block is unbound, so its copy lands there)."""
        t = self.ref.ring_trash
        return sorted({(2 * slot + bank) ^ 1 for _, _, slot, bank in self.segs} | {t, t + 1})


class _DecodeRings:
    """Decode rows on twin per-request HCA arenas (``ref`` for the torch step,
    ``got`` for `compressor_step`). Row b owns three blocks of its own and is
    request slot ``slots[b]``; `bind` does what `V4ForCausalLM.bind_request_slots`
    does for a decode step: the token's block -> the slot's bank 0, and both
    banks emptied for a row that starts on a block boundary."""

    POS0 = (0, 3, 127, 128, 255, 129)
    SLOTS = (5, 0, 17, 3, 46, 9)

    def __init__(self, seed=0, shadow=False):
        from tnd.kernels.v4_decode_fused import compressor_step
        self.step_fn = compressor_step
        self.ratio, width, _ = LANES["plain"]
        self.bs, B = 128, len(self.POS0)
        self.mod = _module("plain", seed)
        self.freqs = _freqs(8192, RD).cuda()
        g = torch.Generator().manual_seed(seed + 7)
        nb = 3 * B
        self.bt = torch.randperm(nb, generator=g).view(B, 3).to(torch.int32).cuda()
        self.slots = torch.tensor(self.SLOTS, dtype=torch.long, device="cuda")
        self.ref = _ring_arena(nb, self.bs, seed + 1)
        if shadow:
            self.ref.alloc_shadow()
            gs = torch.Generator(device="cuda").manual_seed(seed + 3)
            self.ref.shadow_m.copy_(torch.randn(self.ref.shadow_m.shape, generator=gs, device="cuda") * 2)
            self.ref.shadow_l.copy_(torch.rand(self.ref.shadow_l.shape, generator=gs, device="cuda") + 0.5)
            self.ref.shadow_acc.copy_(torch.randn(self.ref.shadow_acc.shape, generator=gs, device="cuda"))
        self.got = copy.deepcopy(self.ref)
        self.width, self.B = width, B

    def bind(self, c, pos, slots=None):
        slots = self.slots if slots is None else slots
        rows = torch.arange(self.B, device="cuda")
        blocks = self.bt[rows, pos // self.bs].long()
        rings = 2 * slots
        c.ring_bind(blocks, rings)
        fresh = rings[pos % self.bs == 0]
        if fresh.numel():
            c.ring_reset(torch.cat([fresh, fresh ^ 1]))

    def inputs(self, g):
        n = self.B, self.width
        return (torch.randn(*n, generator=g, device="cuda").to(torch.bfloat16),
                torch.randn(*n, generator=g, device="cuda").to(torch.bfloat16))

    def plan(self, c, pos):
        return c.plan(self.bt, pos, graph_safe=True, need_entries=False)

    def torch_step(self, pos, kv, sc, shadow=None):
        plan, m = self.plan(self.ref, pos), self.mod
        ent = self.ref.feed_planned(1, plan, kv.float(), sc.float(), m.ape, shadow=shadow)
        fe = self.freqs[plan["j"] * self.ratio].unsqueeze(1)
        self.ref.write_planned(1, plan, m.finish_entry(ent, fe, torch.bfloat16).reshape(self.B, -1))

    def kernel_step(self, pos, kv, sc, shadow=None):
        m = self.mod
        self.step_fn(self.got, 1, self.plan(self.got, pos), kv, sc, m.ape, m.norm.weight,
                     m.norm.eps, self.freqs, RD, rotate=False, shadow=shadow)


@unittest.skipUnless(_ON_GPU, "needs CUDA + Triton")
class PerRequestRingKernelTest(unittest.TestCase):
    """`compressor_feed` and `compressor_prefill` on an HCA arena whose open
    accumulator lives in a request's bank. The bank is ONE address for every
    block of a segment, so a kernel that let more than one program store it, or
    let program 0 read it while another program stores it, differs from the twin
    here."""

    def _check(self, segs, bs=128, seed=0):
        st = _RingSetup(segs, bs, seed)
        with torch.no_grad():
            cp.compressor_feed_torch(*st.args(st.ref), dtype=torch.bfloat16)
            cp.compressor_feed(*st.args(st.got))
        torch.cuda.synchronize()
        scratch = torch.tensor(st.scratch(), device="cuda")
        for name in ("m", "l", "acc"):
            getattr(st.got, name)[:, scratch] = getattr(st.ref, name)[:, scratch]
        _assert_close_arenas(self, st.ref, st.got, f"ring bs={bs} segments {segs}", False)

    def test_one_segment_per_launch(self):
        for bs in (128, 256):
            for p, s in ((2 * bs + 45, 2 * bs + 100),    # mid-block start, block ends crossed, mid-block end
                         (2 * bs + 45, 3 * bs - 45),     # ends on a block end: the bank is left empty
                         (2 * bs + 10, 50), (2 * bs + 3, bs - 10),    # inside one block
                         (3 * bs, bs + 7), (0, 2 * bs + 5), (bs + 1, 1), (301, 2048)):
                for bank in (0, 1):
                    with self.subTest(bs=bs, p=p, s=s, bank=bank):
                        self._check([(p, s, 3, bank)], bs, seed=p + s + bank)

    def test_several_segments_in_one_launch(self):
        # a long chunk and short multi-block segments that start mid-block (the
        # conditions under which program 0's read and the last block's store hit
        # one bank), decode-shaped rows, a fresh prompt, an empty segment
        segs = ([(4096 + 45, 1500, 0, 1), (301, 700, 1, 0), (513, 400, 2, 1), (0, 5, 3, 0),
                 (700, 0, 4, 0)]
                + [(128 * i + 37 * (i % 3) + 1, 1, 5 + i, i % 2) for i in range(1, 30)])
        for bs in (128, 256):
            with self.subTest(bs=bs):
                self._check(segs, bs, seed=13)

    def test_repeated_launches_agree(self):
        # a store race on the bank would show as launches that disagree
        st = _RingSetup([(301 + 768 * i, 868, i, i % 2) for i in range(8)], 128, seed=21)
        init = _ring_arena(st.got.num_blocks, 128, 0)
        _copy_state(init, st.got)
        outs = []
        for _ in range(20):
            _copy_state(st.got, init)
            cp.compressor_feed(*st.args(st.got))
            torch.cuda.synchronize()
            outs.append(tuple(getattr(st.got, n).clone() for n in ("m", "l", "acc")))
        for o in outs[1:]:
            for a, b in zip(outs[0], o):
                self.assertTrue(torch.equal(a, b), "two launches left different rings")

    def test_capture_replays_with_the_step_binding(self):
        # captured at one start and one binding, replayed at another start with
        # the blocks bound to another slot and bank: the ring addresses are read
        # at replay
        bs = 128
        st = _RingSetup([(457, 2048, 2, 0)], bs, seed=5)
        init = _ring_arena(st.got.num_blocks, bs, 0)
        _copy_state(init, st.ref)
        starts = torch.tensor([256], dtype=torch.int32, device="cuda")
        _bind(st.got, st.rows, [(256, 2048, 2, 0)], bs)
        warm = _ring_arena(st.got.num_blocks, bs, 0)
        _copy_state(warm, init)
        warm.ring_of.copy_(st.got.ring_of)
        cp.compressor_feed(*st.args(warm, starts))                  # JIT before capture
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cp.compressor_feed(*st.args(st.got, starts))
        _copy_state(st.got, init)
        for c in (st.ref, st.got):
            _bind(c, st.rows, [(457, 2048, 7, 1)], bs)
        starts.fill_(457)
        g.replay()
        cp.compressor_feed(*st.args(st.ref, torch.tensor([457], dtype=torch.int32, device="cuda")))
        torch.cuda.synchronize()
        for name in ("m", "l", "acc", "entries", "_indexer_keyed"):
            self.assertTrue(torch.equal(getattr(st.ref, name), getattr(st.got, name)),
                            f"{name} differs between the replay and the eager launch")

    def test_no_host_reads(self):
        st = _RingSetup([(301, 2048, 0, 1), (77, 1, 1, 0)], 128, seed=9)
        cp.compressor_feed(*st.args(st.ref))                        # JIT outside the guard
        torch.cuda.synchronize()
        _assert_no_host_reads(self, lambda: cp.compressor_feed(*st.args(st.got)))

    def test_prefill_stores_the_last_block_ring_in_the_bank(self):
        # the per-block launch's ring of the block of token L-1 is the bank's state;
        # the row without a binding (a pad row on the trash block) writes the trash slot
        ratio, width, _ = LANES["plain"]
        for bs in (128, 256):
            with self.subTest(bs=bs):
                lengths, S = [300, 133, 64, 7, 256, 0], 300
                B, nblk = len(lengths), (S + bs - 1) // bs
                g = torch.Generator().manual_seed(bs)
                perm = torch.randperm(B * nblk + 1, generator=g)
                trash_blk = perm[-1]
                bt = perm[:B * nblk].view(B, nblk).clone()
                bt[-1] = trash_blk                                  # the pad row
                bt = bt.to(torch.int32).cuda()
                mod = _module("plain", bs)
                kv = torch.randn(B, S, width, generator=g).to(torch.bfloat16).cuda()
                sc = torch.randn(B, S, width, generator=g).to(torch.bfloat16).cuda()
                L = torch.tensor(lengths, dtype=torch.int32, device="cuda")
                freqs = _freqs(8192, RD).cuda()
                blk = _ring_arena(B * nblk + 1, bs, 3, ring_slots=None)
                req = _ring_arena(B * nblk + 1, bs, 3)
                req.entries.copy_(blk.entries)
                banks = []
                for b, n in enumerate(lengths[:-1]):
                    ra = 2 * b + (b % 2)
                    banks.append(ra)
                    blocks = bt[b, :(n - 1) // bs + 1].long()
                    req.ring_bind(blocks, torch.full_like(blocks, ra))
                before = {n: getattr(req, n).clone() for n in ("m", "l", "acc")}
                outs = []
                with torch.no_grad():
                    for c in (blk, req):
                        outs.append(cp.compressor_prefill(
                            c, 1, bt, kv, sc, mod.ape, mod.norm.weight, mod.norm.eps, freqs,
                            RD, False, L))
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(outs[0], outs[1]), "dense entries differ")
                self.assertTrue(torch.equal(blk.entries, req.entries), "stored entries differ")
                self.assertTrue(torch.equal(blk._indexer_keyed, req._indexer_keyed))
                moved = torch.zeros(req.m.shape[:2], dtype=torch.bool, device="cuda")
                moved[:, req.ring_trash] = True                     # the pad row's
                for b, (n, ra) in enumerate(zip(lengths, banks)):
                    last = bt[b, (n - 1) // bs].long()
                    moved[1, ra] = True
                    for name in ("m", "l", "acc"):
                        self.assertTrue(torch.equal(getattr(req, name)[1, ra], getattr(blk, name)[1, last]),
                                        f"row {b} (L={n}): bank {ra} {name} is not the ring of block {int(last)}")
                for name in ("m", "l", "acc"):
                    self.assertTrue(torch.equal(getattr(req, name)[~moved], before[name][~moved]),
                                    f"{name} moved outside the rows' banks")

    # ---- the fused decode step (`v4_decode_fused.compressor_step`) ---------
    # With a per-request ring, `V4PagedCompressor.plan` turns the token's block
    # into its ring address, and the unchanged decode kernel indexes m/l/acc
    # (and, under MTP, the shadow) by that address.

    def test_decode_step_on_request_rings(self):
        # the kernel against the torch step
        st = _DecodeRings(seed=31)
        g = torch.Generator(device="cuda").manual_seed(31)
        pos0 = torch.tensor(st.POS0, device="cuda")
        with torch.no_grad():
            for step in range(9):                   # rows close entries and cross block ends
                pos = pos0 + step
                for c in (st.ref, st.got):
                    st.bind(c, pos)
                kv, sc = st.inputs(g)
                st.torch_step(pos, kv, sc)
                st.kernel_step(pos, kv, sc)
        torch.cuda.synchronize()
        _assert_close_arenas(self, st.ref, st.got, "decode on request rings", False)

    def test_decode_shadow_on_request_rings(self):
        # Speculative rollback, against the torch step: a rejected row reloads its
        # accumulators from the shadow row of its request slot, an accepted row
        # continues from its ring, and every row stores its post-update state in
        # the shadow. Each step first overwrites every row's ring with other valid
        # state (what a rejected draft would have left there), so the ring and the
        # shadow differ: a kernel that took the wrong one differs from the twin.
        # Rows alternate rejected / accepted every step, so the mid-block rows
        # (start 3 and 129) are rejected on some steps and accepted on others.
        st = _DecodeRings(seed=37, shadow=True)
        g = torch.Generator(device="cuda").manual_seed(37)
        pos0 = torch.tensor(st.POS0, device="cuda")
        rings = 2 * st.slots
        with torch.no_grad():
            for step in range(12):
                pos = pos0 + step
                for c in (st.ref, st.got):
                    st.bind(c, pos)
                live = st.ref.m[:, rings].shape
                m = torch.randn(live, generator=g, device="cuda") * 2
                l = torch.rand(live, generator=g, device="cuda") + 0.5
                acc = torch.randn(live, generator=g, device="cuda")
                for c in (st.ref, st.got):
                    c.m[:, rings], c.l[:, rings], c.acc[:, rings] = m, l, acc
                kv, sc = st.inputs(g)
                rej = ((torch.arange(st.B, device="cuda") + step) % 2).to(torch.uint8)
                st.torch_step(pos, kv, sc, shadow=(st.slots, rej))
                st.kernel_step(pos, kv, sc, shadow=(st.slots, rej))
        torch.cuda.synchronize()
        _assert_close_arenas(self, st.ref, st.got, "decode shadow on request rings", False)
        for name in ("shadow_m", "shadow_l", "shadow_acc"):
            a, b = getattr(st.ref, name), getattr(st.got, name)
            fin = torch.isfinite(a)
            self.assertTrue(torch.equal(fin, torch.isfinite(b)), f"{name}: -inf pattern differs")
            err = (a[fin] - b[fin]).abs().max().item() if fin.any() else 0.0
            self.assertLess(err, 1e-4 * (a[fin].abs().max().item() + 1), f"{name} differs by {err:.3g}")

    def test_decode_capture_replays_with_the_step_binding(self):
        # plan + step captured at one binding, replayed after the blocks are
        # bound to other slots at other positions: ring_of is read at replay.
        # Compared with an eager launch of the same kernel (bit-equal), not with
        # the torch step; the two tests above compare the kernel with torch.
        st = _DecodeRings(seed=41)
        g = torch.Generator(device="cuda").manual_seed(41)
        pos = torch.tensor(st.POS0, device="cuda")
        kv, sc = st.inputs(g)
        init = copy.deepcopy(st.got)
        st.bind(st.got, pos)
        warm = copy.deepcopy(st.got)
        st.step_fn(warm, 1, st.plan(warm, pos), kv, sc, st.mod.ape, st.mod.norm.weight,
                   st.mod.norm.eps, st.freqs, RD, rotate=False)         # JIT before capture
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            st.kernel_step(pos, kv, sc)
        _copy_state(st.got, init)
        _copy_state(st.ref, init)
        pos_b = torch.tensor((256, 300, 383, 129, 370, 200), device="cuda")   # 3 blocks a row
        slots_b = torch.tensor((1, 44, 2, 30, 6, 12), dtype=torch.long, device="cuda")
        for c in (st.ref, st.got):
            st.bind(c, pos_b, slots_b)
        pos.copy_(pos_b)
        kv2, sc2 = st.inputs(g)
        kv.copy_(kv2)
        sc.copy_(sc2)
        graph.replay()
        with torch.no_grad():
            st.step_fn(st.ref, 1, st.plan(st.ref, pos_b), kv2, sc2, st.mod.ape,
                       st.mod.norm.weight, st.mod.norm.eps, st.freqs, RD, rotate=False)
        torch.cuda.synchronize()
        for name in ("m", "l", "acc", "entries", "_indexer_keyed"):
            self.assertTrue(torch.equal(getattr(st.ref, name), getattr(st.got, name)),
                            f"{name} differs between the replay and the eager launch")


@unittest.skipUnless(_ON_GPU, "needs CUDA + Triton")
class FeedContextFlagTest(unittest.TestCase):
    """`V4Attention._feed_context` with the flag on equals it with the flag off."""

    def _layer(self):
        from tnd.models.deepseek_v4_attention import V4Attention
        torch.manual_seed(0)
        attn = V4Attention(0, 64, 4, 128, RD, 32, 8, 2, 8, 4, 8192, index_n_heads=4,
                           index_head_dim=128, index_topk=2, dtype=torch.bfloat16).cuda()
        with torch.no_grad():
            for mod in (attn.compressor, attn.indexer.compressor):
                mod.ape.normal_()
                mod.norm.weight.uniform_(0.5, 1.5)
        return attn

    def test_flag_on_equals_flag_off(self):
        attn = self._layer()
        freqs = _freqs(8192, RD).cuda()
        for lane, module, finish in (("attn", attn.compressor, attn.compressor.finish_entry),
                                     ("index", attn.indexer.compressor, attn.indexer.finish_entry)):
            for p, s, dev_start in ((301, 2048, False), (256, 2048, True), (383, 5, False),
                                    (300, 1, True)):
                with self.subTest(lane=lane, p=p, s=s, device_start=dev_start):
                    W = module.norm.weight.numel()
                    nb = (p + s) // 128 + 3
                    g = torch.Generator(device="cuda").manual_seed(p + s)
                    ref = V4PagedCompressor(NL, nb, 128, 4, W, device="cuda")
                    for t, f in ((ref.m, lambda x: x * 2), (ref.l, lambda x: x.abs() + 0.5),
                                 (ref.acc, lambda x: x)):
                        t.copy_(f(torch.randn(t.shape, generator=g, device="cuda")))
                    got = _clone(ref)
                    brow = torch.randperm(nb - 1).cuda()[: (p + s - 1) // 128 + 1]
                    x = torch.randn(s, 2 * W, generator=g, device="cuda").to(torch.bfloat16)
                    y = torch.randn(s, 2 * W, generator=g, device="cuda").to(torch.bfloat16)
                    p_dev = torch.tensor(p, device="cuda") if dev_start else None
                    rep = 128 if dev_start else p                       # a representative start
                    with torch.no_grad():
                        with mock.patch.dict(os.environ, {"TND_V4_FEED_FUSED": "0"}):
                            attn._feed_context(ref, 1, brow, p, x, y, module, finish, freqs,
                                               torch.bfloat16, False)
                        with mock.patch.dict(os.environ, {"TND_V4_FEED_FUSED": "1"}):
                            attn._feed_context(got, 1, brow, rep, x, y, module, finish, freqs,
                                               torch.bfloat16, False, p_dev=p_dev)
                    torch.cuda.synchronize()
                    _assert_close_arenas(self, ref, got, f"{lane} p={p} s={s}", lane == "index")


if __name__ == "__main__":
    unittest.main()
