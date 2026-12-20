"""The host tier's real copy path on CPU (`tnd.kv_host_tier.KVHostTier`). No GPU.

`KVHostTier` reaches streams, events and the driver through ``self._gpu``
(`torch.cuda` in serving). `FakeGpu` below stands in for it: every tensor is a
CPU tensor, every copy runs when the host issues it, and each stream records
the events it was told to wait for. So the test runs the same
`_spill_chunk` / `_restore_chunk` code a server runs, in the host's issue
order, and reads the bytes back.

What this covers: every index the copy path computes (block ids against each
pool tensor, the block axis, ``unit`` rows per block, the word views of mapped
copies, staging chunks, slot runs cut at registration bounds), in a fixed
order of spill, restore and reuse. What it cannot cover: two streams running
at once. tests/test_kv_host_tier_gpu.py delays each stream on a GPU for that.
"""
from __future__ import annotations

import contextlib
import os
import sys

import numpy as np
import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from tnd.kv_host_tier import (  # noqa: E402
    WINDOW_KEYS, KVHostTier, PoolTensor, check_copy_indices, window_line, word_view,
)


class _Event:
    def __init__(self, enable_timing=False):
        self.on = None

    def record(self, stream=None):
        self.on = stream

    def query(self):
        return True

    def elapsed_time(self, other):
        return 0.0


class _Stream:
    def __init__(self, device=None, name="side"):
        self.name = name
        self.waits = []
        self.syncs = 0

    def wait_event(self, ev):
        self.waits.append(ev)

    def synchronize(self):
        self.syncs += 1


class _Cudart:
    def cudaHostRegister(self, ptr, nbytes, flags):
        return 0

    def cudaHostUnregister(self, ptr):
        return 0


class FakeGpu:
    """`torch.cuda` as `KVHostTier` uses it, with nothing asynchronous."""
    Event = _Event

    def __init__(self):
        self.fwd = _Stream(name="forward")
        self.made = []

    def Stream(self, device=None):
        s = _Stream(device)
        self.made.append(s)
        return s

    def current_stream(self, device=None):
        return self.fwd

    @contextlib.contextmanager
    def stream(self, s):
        yield

    def current_device(self):
        return 0

    def cudart(self):
        return _Cudart()

    def _sleep(self, cycles):
        pass


def _i32(*v):
    return np.array(v, dtype=np.int32)


def _tier(spaces, host_slots, cap, mapped=False, mapped_blocks=None, check=True):
    """A tier over CPU tensors with the deep check on (``check=False``: the bounds
    every chunk meets in production). ``mapped``: the host tensors are also given
    as word views, the layout of a mapped copy."""
    gpu = FakeGpu()
    tier = KVHostTier(spaces, host_slots, max_copy_per_step=cap, device="cpu", gpu=gpu,
                      register=lambda ptr, n: 0, check=check, mapped_blocks=mapped_blocks)
    for s in tier.spaces:
        s.lazy.ensure(s.host_slots)     # every slot registered: no race with the pin thread
        s.map_tried = True              # no CUDA view on a CPU
        if mapped:
            s.host_dev = [word_view(h, s.host_slots) for h in s.host]
    return tier, gpu


def _block(t, axis, b, unit=1):
    return t.narrow(axis, b * unit, unit).clone()


def test_every_device_index_buffer_exists_before_the_first_pump(monkeypatch):
    """The first pump of an autobench run (Qwen3.6 on 1x H200 and
    ) made `_conv_idx_gpu` itself, on the forward stream's allocator pool.
    The block it got was a step temporary a queued forward kernel still read, and the spill
    stream wrote the rotated block ids over it: `index_copy_(): index out of bounds` in
    block 0, thread 0..n-1, n the rotated block count. Two streams at once cannot run on a
    CPU, so this pins the cause: every device index buffer is made at construction, after
    the current stream drained once, and no copy path allocates a device tensor again."""
    L, H, B, D, NB = 3, 2, 4, 8, 12
    pool = torch.randn((L, 2, NB, H, B, D)).to(torch.bfloat16)
    tier, gpu = _tier({"blocks": [PoolTensor("kv", lambda: pool, axis=2)]}, {"blocks": 12},
                      cap=3, mapped=True)
    s = tier.space("blocks")
    assert gpu.fwd.syncs == 1               # drained after the buffers were made, before any copy
    assert [tuple(b.shape) for b in tier._conv_idx_gpu] == [(3,), (3,)]
    assert tuple(s.idx_gpu.shape) == tuple(s.rslot_gpu.shape) == (3,) and len(s.slot_gpu) == 2
    held = [id(b) for b in tier._conv_idx_gpu]
    made = []
    real_empty = torch.empty

    def empty(*a, **kw):
        if kw.get("device") is not None:
            made.append((a, kw))
        return real_empty(*a, **kw)

    monkeypatch.setattr(torch, "empty", empty)
    tier.run_step({"rotate_blocks": _i32(4, 1, 6, 9, 2), "rotate_slots": _i32(7, 6, 5, 4, 3),
                   "rotate_lens": _i32(5)})
    assert tier.after_launch() == 3         # the first pump: one chunk of the 3 staging rows
    tier.run_step({"spill_blocks": _i32(0), "spill_slots": _i32(0),
                   "restore_slots": _i32(4), "restore_blocks": _i32(11)})
    assert tier.pump(budget_s=1e9) == 2
    assert made == [] and [id(b) for b in tier._conv_idx_gpu] == held
    tier.close()


def test_a_bad_id_raises_on_the_host_without_the_debug_check():
    """`TND_KV_HOST_CHECK` is off in serving. A block past the pool, a slot past the
    registered ones and a rotated block past the pool still raise `IndexError` on the host,
    naming the id, before any launch, and the deep check does not run."""
    L, H, B, D, NB = 3, 2, 4, 8, 12
    for mapped in (False, True):
        pool = torch.randn((L, 2, NB, H, B, D)).to(torch.bfloat16)
        tier, _gpu = _tier({"blocks": [PoolTensor("kv", lambda: pool, axis=2)]},
                           {"blocks": 9}, cap=3, mapped=mapped, check=False)
        s = tier.space("blocks")
        with pytest.raises(IndexError, match=r"block 12 .* outside \[0, 12\) of kv"):
            tier.run_step({"spill_blocks": _i32(12), "spill_slots": _i32(0)})
        with pytest.raises(IndexError, match=r"block 40 .* outside \[0, 12\) of kv"):
            tier.run_step({"restore_slots": _i32(0), "restore_blocks": _i32(40)})
        # A rotated conversation fails in the step that carries it, with nothing queued.
        with pytest.raises(IndexError, match=r"block 12 .* outside \[0, 12\) of kv"):
            tier.run_step({"rotate_blocks": _i32(5, 12), "rotate_slots": _i32(1, 2)})
        assert tier.conversation_backlog() == 0 and not s.host[0].any()
        if mapped:
            s.lazy.pinned = 4               # a mapped copy reads registered slots only
            with pytest.raises(IndexError, match=r"host slot 5 .* past the 4 registered slots of 9"):
                tier.spill(_i32(1), _i32(5), mapped=True)
        assert tier.counters["checked_chunks"] == 0
        tier.close()


def test_copy_indices_in_a_fixed_order_of_spill_restore_and_reuse(caplog):
    caplog.set_level("INFO", logger="tnd.kv_host_tier")
    torch.manual_seed(0)
    L, H, B, D, NB = 3, 2, 4, 8, 12
    for dtype, mapped in ((torch.bfloat16, False), (torch.bfloat16, True),
                          (torch.uint8, True)):              # bf16 pool, and an FP8 pool's bytes
        if dtype == torch.uint8:
            pool = torch.randint(0, 255, (L, 2, NB, H, B, D), dtype=torch.uint8)
        else:
            pool = torch.randn((L, 2, NB, H, B, D)).to(dtype)
        ref = pool.clone()
        box = {"kv": pool}
        live = {"n": NB}
        tier, gpu = _tier({"blocks": [PoolTensor("kv", lambda: box["kv"], axis=2)]},
                          {"blocks": 9}, cap=3, mapped=mapped,
                          mapped_blocks=lambda: live["n"])
        s = tier.space("blocks")
        # 1. Seven blocks leave in one step: three chunks of the 3 staging rows,
        #    slots out of order (a reused slot stack hands them out descending).
        src = _i32(0, 5, 2, 7, 9, 4, 11)
        slots = _i32(6, 5, 4, 3, 8, 0, 1)
        tier.run_step({"spill_blocks": src, "spill_slots": slots})
        assert tier.counters["spill_chunks"] == 3
        for b, sl in zip(src, slots):
            assert torch.equal(s.host[0][int(sl)], ref[:, :, int(b)]), (dtype, mapped, b)
        # 2. One step spills block 3 into slot 2 and restores slot 6 (block 0's
        #    bytes) into that same block 3: the spill reads block 3 first.
        box["kv"][:, :, 0].zero_()                          # block 0 got a new owner
        tier.run_step({"spill_blocks": _i32(3), "spill_slots": _i32(2),
                       "restore_slots": _i32(6), "restore_blocks": _i32(3)})
        assert torch.equal(s.host[0][2], ref[:, :, 3])
        assert torch.equal(box["kv"][:, :, 3], ref[:, :, 0])
        # 3. One step spills block 1 into slot 7 and restores slot 7 into block
        #    10: the restore reads what that spill wrote, and its stream was
        #    told to wait for the spill.
        n_waits = len(tier.restore_stream.waits)
        tier.run_step({"spill_blocks": _i32(1), "spill_slots": _i32(7),
                       "restore_slots": _i32(7), "restore_blocks": _i32(10)})
        assert torch.equal(box["kv"][:, :, 10], ref[:, :, 1])
        spill_tick = int(s.last_spill[7])
        assert s.spill_ev[spill_tick % 8] in tier.restore_stream.waits[n_waits:]
        # 4. A slot is reused for new content while its old restore is behind
        #    it: slot 6 now takes block 5, and the spill stream waits for the
        #    restore of step 2 that read slot 6.
        n_waits = len(tier.spill_stream.waits)
        tier.run_step({"spill_blocks": _i32(5), "spill_slots": _i32(6)})
        assert torch.equal(s.host[0][6], ref[:, :, 5])
        assert s.restore_ev[int(s.last_restore[6]) % 8] in tier.spill_stream.waits[n_waits:]
        # 5. The pool is reallocated larger (`PagedKVCache.resize`): a restore
        #    writes the live tensor, and a block id of the new range is valid.
        grown = torch.zeros((L, 2, NB + 4, H, B, D), dtype=dtype)
        grown[:, :, :NB].copy_(box["kv"])
        box["kv"] = grown
        live["n"] = NB + 4
        tier.run_step({"restore_slots": _i32(4, 3), "restore_blocks": _i32(NB + 3, NB)})
        assert torch.equal(grown[:, :, NB + 3], ref[:, :, 2])
        assert torch.equal(grown[:, :, NB], ref[:, :, 7])
        # 6. The bounds. A block past the tensor; a block the growable pool has
        #    not mapped (the tensor is shaped for more); a slot twice in a spill.
        with pytest.raises(IndexError, match=r"block 16 .* outside \[0, 16\) of kv"):
            tier.run_step({"spill_blocks": _i32(16), "spill_slots": _i32(0)})
        live["n"] = 13
        with pytest.raises(IndexError, match=r"block 14 .* has no memory: the pool maps 13"):
            tier.run_step({"restore_slots": _i32(0), "restore_blocks": _i32(14)})
        with pytest.raises(IndexError, match=r"host slot 1 is written 2 times"):
            tier.run_step({"spill_blocks": _i32(0, 2), "spill_slots": _i32(1, 1)})
        assert tier.counters["checked_chunks"] > 0
        tier.close()

    # Rotated-out conversations (`spill_conversation`): queued by the step that
    # carries the lists, copied later on the spill stream, and finished early
    # only where a block is reused or a slot is read first.
    for mapped in (False, True):
        pool = torch.randn((L, 2, NB, H, B, D)).to(torch.bfloat16)
        ref = pool.clone()
        tier, gpu = _tier({"blocks": [PoolTensor("kv", lambda: pool, axis=2)]},
                          {"blocks": 12}, cap=3, mapped=mapped)
        s, c = tier.space("blocks"), tier.counters
        fwd_waits = len(gpu.fwd.waits)
        w0 = tier.window_counters()
        # 1. Two conversations ride one batch. The step launches nothing.
        assert tier.run_step({"rotate_blocks": _i32(4, 1, 6, 9, 2, 8, 10),
                              "rotate_slots": _i32(7, 6, 5, 4, 3, 0, 1),
                              "rotate_lens": _i32(5, 2)}) is False
        assert c["conversations"] == 2 and tier.conversation_backlog() == 7
        assert c["conv_chunks"] == 0 and c["steps"] == 0 and not s.host[0].any()
        # 2. One pump with no budget issues one staging chunk: the three lowest
        #    slots of the first conversation, one run although the pool handed
        #    its slots out descending.
        runs = c["run_copies"]
        assert tier.pump(budget_s=0.0) == 3
        for b, sl in ((2, 3), (9, 4), (6, 5)):
            assert torch.equal(s.host[0][sl], ref[:, :, b])
        assert mapped or c["run_copies"] - runs == 1
        # 3. Block 4 gets a new owner while its copy is queued (block 9's copy
        #    is done): the step copies block 4 before anything writes it.
        assert tier.run_step({"rotate_flush": _i32(4, 9)}) is True
        assert c["conv_forced"] == 1 and torch.equal(s.host[0][7], ref[:, :, 4])
        pool[:, :, 4].zero_()
        # 4. A hit restores slot 6 while block 1's copy into it is queued: the
        #    copy runs first and the restore stream waits for it.
        n_waits = len(tier.restore_stream.waits)
        tier.run_step({"restore_slots": _i32(6), "restore_blocks": _i32(11)})
        assert c["conv_forced"] == 2 and torch.equal(pool[:, :, 11], ref[:, :, 1])
        assert s.spill_ev[int(s.last_spill[6]) % 8] in tier.restore_stream.waits[n_waits:]
        # 5. The host reuses slot 0 (queued for block 8) for an evicted block 3:
        #    the queued copy is dropped, not run over the new content.
        tier.run_step({"spill_blocks": _i32(3), "spill_slots": _i32(0)})
        # 6. The rest drains off the step: only block 10 is left to copy.
        assert tier.pump(budget_s=1e9) == 1
        assert torch.equal(s.host[0][1], ref[:, :, 10])
        assert torch.equal(s.host[0][0], ref[:, :, 3])
        assert tier.conversation_backlog() == 0
        assert (c["conv_queued"], c["conv_copied"], c["conv_forced"], c["conv_dropped"]) \
            == (7, 4, 2, 3)
        # 7. The runner's hook: nothing queued, nothing done; one conversation
        #    queued, one chunk issued behind the forward it follows.
        assert tier.after_launch() == 0
        tier.run_step({"rotate_blocks": _i32(5), "rotate_slots": _i32(9)})
        assert tier.after_launch() == 1 and torch.equal(s.host[0][9], ref[:, :, 5])
        # The forward stream never waited for a conversation copy that was done.
        assert tier._conv_ev not in gpu.fwd.waits[fwd_waits:]
        # What the rotation cost, split by where the host time went: one line
        # answers whether the tier held a step back.
        w1 = tier.window_counters()
        d = {k: w1[k] - w0[k] for k in WINDOW_KEYS}
        per_block = L * 2 * H * B * D * 2
        assert (d["spilled"], d["restored"], d["conv_forced"], d["conv_copied"]) == (1, 1, 2, 5)
        assert (d["spill_bytes"], d["forced_bytes"], d["conv_bytes"]) \
            == (per_block, 2 * per_block, 5 * per_block)
        assert 0 < d["forced_s"] <= d["host_s"] and d["pump_s"] > 0 and d["pumps"] == 3
        line = window_line(d, seconds=1.0, step_max_s=0.0, pump_max_s=0.0, backlog=0,
                           step_period_s=tier.step_period_s, restore_us=0.0,
                           register_max_s=0.0)
        assert "on the step path: 1 blocks spilled" in line and "2 rotated blocks forced" in line
        assert "off the step path: 5 rotated blocks copied" in line
        assert tier.step_period_s > 0
        tier.close()
    assert any(r.message.startswith("kv host tier window:") for r in caplog.records)

    # A mapped copy may name only registered slots; the view spans all of them.
    with pytest.raises(IndexError, match=r"host slot 5 .* past the 4 registered slots of 9"):
        check_copy_indices("blocks", "restore", _i32(1), _i32(5),
                           pool=[("kv", (3, 2, 12, 2, 4, 8), 2, 1)], host_slots=9,
                           pinned_slots=4)

    # DeepSeek-V4: the real tensor list of a toy model with window planes and
    # the compressor state on them (the serving layout). Blocks [3, 5] and
    # their planes go to the host and come back as blocks [7, 9] on new planes;
    # the resumed request's logits equal a model that moved nothing.
    v4 = pytest.importorskip("test_v4_host_tier_tensors")
    wp = v4.wp
    from tnd.kv_host_tier import v4_pool_tensors
    want = v4._reference(wp.PLANES, ring=True, state=True)
    m, book, a = v4._prefill(wp.PLANES, ring=True, state=True)
    spaces = v4_pool_tensors(None, m)
    tier, gpu = _tier({k: spaces[k] for k in ("blocks", "planes")},
                      {"blocks": 6, "planes": 4}, cap={"blocks": 1, "planes": 1}, mapped=True)
    old_planes = [book.plane[b] for b in v4.A_BLOCKS]
    tier.run_step({"spill_blocks": _i32(*v4.A_BLOCKS), "spill_slots": _i32(4, 1),
                   "spill_planes": _i32(*old_planes), "spill_plane_slots": _i32(2, 0)})
    g = torch.Generator().manual_seed(5)
    for name, ids in (("blocks", v4.A_BLOCKS + v4.NEW_BLOCKS), ("planes", old_planes)):
        for t in spaces[name]:
            v = t.blocks_view()
            i = torch.tensor(ids)
            v.index_copy_(0, i, v4._garbage_like(v.index_select(0, i), g))
    for b in v4.A_BLOCKS:
        del book.plane[b]
    for b in v4.NEW_BLOCKS:
        book.plane[b] = book.next
        book.next += 1
    new_planes = [book.plane[b] for b in v4.NEW_BLOCKS]
    tier.run_step({"restore_slots": _i32(4, 1), "restore_blocks": _i32(*v4.NEW_BLOCKS),
                   "restore_plane_slots": _i32(2, 0), "restore_planes": _i32(*new_planes)})
    for t in spaces["requests"]:        # a new request holds the slot: never copied
        t.get().copy_(v4._garbage_like(t.get(), g))
    got = v4._call(m, [(a[256:], 256, v4.NEW_BLOCKS + [v4.TAIL])], book, True)
    assert torch.equal(want, got), (want - got).abs().max()
    # The plane tensors differ in length: the ring has planes + stages + 1 rows,
    # the window arena planes x block_size + 1. An id valid for one and not the
    # other is named with the tensor it misses.
    rows = {t.name: t.blocks_view().shape[0] for t in spaces["planes"]}
    assert len(set(rows.values())) > 1, rows
    with pytest.raises(IndexError, match=r"block %d .* outside \[0, %d\) of " % (
            min(rows.values()), min(rows.values()))):
        tier.run_step({"spill_planes": _i32(min(rows.values())), "spill_plane_slots": _i32(3)})
    tier.close()


def test_mla_kv_cache_spill_restore_grow_and_always_on_mapped_blocks_refusal():
    """`MLAPagedKVCache` declares a `HostTierSpec` (`axis=1`), works with a
    growable `KvSpace`, and enforces `mapped_blocks` bounds EVEN when
    `check=False` (production mode, `TND_KV_HOST_CHECK` off)."""
    from tnd.kv_cache import MLAPagedKVCache
    from tnd.kv_host_tier import check_against_spec, host_tier_spec_for
    from tnd.kv_spec import mla_cache_spec

    class _FakeKvSpace:
        def __init__(self, initial: int, capacity: int):
            self.blocks = initial
            self.capacity = capacity

        def tensor(self, shape, axis, dtype, fill=0, unit=1):
            return torch.full(shape, fill, dtype=dtype, device="cpu")

        def grow(self, new_blocks: int) -> None:
            assert self.blocks <= new_blocks <= self.capacity
            self.blocks = new_blocks

    torch.manual_seed(13)
    L, BS, R_KV, R_PE, CAP, INIT = 3, 4, 16, 8, 12, 6
    space = _FakeKvSpace(INIT, CAP)
    mla = MLAPagedKVCache(
        num_layers=L, num_blocks=CAP, block_size=BS,
        kv_lora_rank=R_KV, qk_rope_head_dim=R_PE,
        dtype=torch.bfloat16, device="cpu", space=space,
    )
    mla.cache[:, :INIT].copy_(torch.randn((L, INIT, BS, R_KV + R_PE), dtype=torch.bfloat16))
    ref = mla.cache.clone()

    tspec = host_tier_spec_for(mla)
    assert tspec.family == "mla"
    assert tspec.logical_gpu_blocks == CAP
    assert tspec.mapped_blocks is not None and tspec.mapped_blocks() == INIT
    cspec = mla_cache_spec(num_layers=L, kv_lora_rank=R_KV, qk_rope_head_dim=R_PE,
                           dtype=torch.bfloat16)
    assert check_against_spec(tspec, cspec, BS) == 0

    for mapped in (False, True):
        # check=False: production mode (`TND_KV_HOST_CHECK=0`). `mapped_blocks`
        # must still refuse unmapped block ids before any copy launches.
        tier, _gpu = _tier(tspec.copied_spaces(), {"blocks": 8}, cap=2, mapped=mapped,
                           mapped_blocks=tspec.mapped_blocks, check=False)
        try:
            tier.run_step({"spill_blocks": _i32(0, 2, 5), "spill_slots": _i32(3, 1, 0)})
            mla.cache[:, [1, 3, 4]].zero_()
            tier.run_step({"restore_slots": _i32(3, 1, 0), "restore_blocks": _i32(1, 3, 4)})
            for src_b, dst_b in ((0, 1), (2, 3), (5, 4)):
                assert torch.equal(mla.cache[:, dst_b], ref[:, src_b])
            # Unmapped tail block 6 (< capacity 12) refused on spill, restore, and rotate
            with pytest.raises(IndexError, match=r"block 6 .* has no memory: the pool maps 6"):
                tier.run_step({"spill_blocks": _i32(6), "spill_slots": _i32(2)})
            with pytest.raises(IndexError, match=r"block 7 .* has no memory: the pool maps 6"):
                tier.run_step({"restore_slots": _i32(3), "restore_blocks": _i32(7)})
            with pytest.raises(IndexError, match=r"block 6 .* has no memory: the pool maps 6"):
                tier.run_step({"rotate_blocks": _i32(1, 6), "rotate_slots": _i32(4, 5)})
            assert tier.counters["checked_chunks"] == 0
            # Grow space from 6 -> 10: block 9 becomes legal, block 10 stays refused
            space.grow(10)
            tier.run_step({"restore_slots": _i32(3), "restore_blocks": _i32(9)})
            assert torch.equal(mla.cache[:, 9], ref[:, 0])
            with pytest.raises(IndexError, match=r"block 10 .* has no memory: the pool maps 10"):
                tier.run_step({"restore_slots": _i32(1), "restore_blocks": _i32(10)})
            # Restore baseline state for second loop iteration
            mla.cache.copy_(ref)
            space.blocks = INIT
        finally:
            tier.close()


@pytest.mark.parametrize("window_planes", [0, 4])
def test_v41_arena_owned_fp8_window_spill_restore_and_spec_conservation(window_planes: int):
    """`ArenaOwnedKVCache` + `V41ServeModel` (with `float8_e4m3fn` window tensors):
    `PoolTensor.copy_dtype()` views FP8 as uint8 so CPU `index_select`/`index_copy_`
    copies every arena bit-exact, both with `window_planes=0` and `window_planes>0`,
    and `check_against_spec` validates byte conservation for both blocks and planes."""
    from test_deepseek_v41_serve_wiring import _tiny
    from tnd.kv_cache import ArenaOwnedKVCache
    from tnd.kv_host_tier import WindowPlanePolicy, check_against_spec, host_tier_spec_for
    from tnd.models.deepseek_v41_model import V41Model
    from tnd.models.deepseek_v41_serve import V41ServeModel

    torch.manual_seed(29)
    _, cfg, hasher = _tiny()
    # Window planes require block_size == cfg.window_size (8 on the tiny fixture).
    bs = int(cfg.window_size)
    inner = V41Model(cfg, hasher, max_batch_size=1, max_seq_len=256, eager_caches=False)
    model = V41ServeModel(inner)
    if window_planes:
        model.set_window_planes(window_planes)
    nb = 8
    cache = ArenaOwnedKVCache(
        num_layers=cfg.n_layers, num_kv_heads=1, head_dim=cfg.head_dim,
        num_blocks=nb, block_size=bs, dtype=torch.bfloat16, device="cpu",
        arena_bytes_per_block=model.kv_bytes_per_block(bs),
    )
    runner = model._runner_for(cache)

    # Populate every arena with distinct finite non-zero patterns, including FP8 window.
    for li, t in runner.comp.items():
        t[:nb].copy_(torch.randn_like(t[:nb]))
    for li, (pk, ps) in runner.pend.items():
        pk[:nb].copy_(torch.randn_like(pk[:nb]))
        ps[:nb].copy_(torch.randn_like(ps[:nb]))
    for li, t in runner.keys.items():
        t[:nb].copy_(torch.randn_like(t[:nb]))
    runner.tokens[: nb * bs].copy_(torch.randint(1, cfg.vocab_size, (nb * bs,), dtype=torch.int64))
    n_win_blocks = window_planes or nb
    for li in range(runner.window.n_layers):
        slots = torch.arange(n_win_blocks * bs, dtype=torch.long)
        kv = torch.randn((n_win_blocks * bs, cfg.head_dim), dtype=torch.bfloat16)
        runner.window.write(li, slots, kv)

    tspec = host_tier_spec_for(cache, model)
    assert tspec.family == "v41"
    assert tspec.logical_gpu_blocks == nb
    cspec = model.kv_cache_spec(bs)
    assert check_against_spec(tspec, cspec, bs) == 0
    if window_planes:
        assert isinstance(tspec.plane_policy, WindowPlanePolicy)
        assert tspec.plane_policy.gpu_planes == window_planes
        # Dropping a plane tensor must fail check_against_spec
        bad_planes = {"blocks": tspec.spaces["blocks"], "planes": tspec.spaces["planes"][:1]}
        with pytest.raises(RuntimeError, match="plane's tensors"):
            check_against_spec(bad_planes, cspec, bs)
        # Missing the planes space entirely must also fail check_against_spec
        with pytest.raises(RuntimeError, match="plane's tensors"):
            check_against_spec({"blocks": tspec.spaces["blocks"]}, cspec, bs)
        from tnd.kv_host_tier import HostTierSpec
        active_missing = HostTierSpec(
            family="v41",
            spaces={"blocks": tspec.spaces["blocks"]},
            logical_gpu_blocks=tspec.logical_gpu_blocks,
            plane_policy=WindowPlanePolicy(gpu_planes=window_planes),
        )
        with pytest.raises(RuntimeError, match="plane's tensors"):
            check_against_spec(active_missing, cspec, bs)
    else:
        assert tspec.plane_policy is None
        bad_blocks = {"blocks": tspec.spaces["blocks"][:-1]}
        with pytest.raises(RuntimeError, match="block's tensors"):
            check_against_spec(bad_blocks, cspec, bs)

    # Verify float8_e4m3fn window.vals exposes uint8 copy_dtype and zero-copy view
    win_space = "planes" if window_planes else "blocks"
    vals_pt = next(t for t in tspec.spaces[win_space] if "window.vals" in t.name)
    assert vals_pt.get().dtype == torch.float8_e4m3fn
    assert vals_pt.copy_dtype() == torch.uint8
    assert vals_pt.blocks_view().dtype == torch.uint8

    # Snapshot originals before spilling
    orig_blocks = {t.name: t.blocks_view().clone() for t in tspec.spaces["blocks"]}
    orig_planes = {t.name: t.blocks_view().clone() for t in tspec.spaces.get("planes", ())}

    host_slots = {"blocks": 6}
    if window_planes:
        host_slots["planes"] = 4
    tier, _gpu = _tier(tspec.copied_spaces(), host_slots, cap=2, mapped=True, check=True)
    try:
        batch = {"spill_blocks": _i32(1, 3), "spill_slots": _i32(4, 0)}
        if window_planes:
            batch.update({"spill_planes": _i32(0, 2), "spill_plane_slots": _i32(3, 1)})
        tier.run_step(batch)

        # Wipe GPU destinations [4, 6] (and planes [1, 3])
        for t in tspec.spaces["blocks"]:
            t.blocks_view().index_fill_(0, torch.tensor([4, 6]), 0)
        for t in tspec.spaces.get("planes", ()):
            t.blocks_view().index_fill_(0, torch.tensor([1, 3]), 0)

        rbatch = {"restore_slots": _i32(4, 0), "restore_blocks": _i32(4, 6)}
        if window_planes:
            rbatch.update({"restore_plane_slots": _i32(3, 1), "restore_planes": _i32(1, 3)})
        tier.run_step(rbatch)

        for t in tspec.spaces["blocks"]:
            v = t.blocks_view()
            assert torch.equal(v[4], orig_blocks[t.name][1]), t.name
            assert torch.equal(v[6], orig_blocks[t.name][3]), t.name
        for t in tspec.spaces.get("planes", ()):
            v = t.blocks_view()
            assert torch.equal(v[1], orig_planes[t.name][0]), t.name
            assert torch.equal(v[3], orig_planes[t.name][2]), t.name
        # Confirm V41WindowStore.read_planned returns bit-exact bf16 values on restored blocks/planes
        dst_win, src_win = (1, 0) if window_planes else (4, 1)
        slots_dst = torch.arange(dst_win * bs, (dst_win + 1) * bs, dtype=torch.long)
        slots_src = torch.arange(src_win * bs, (src_win + 1) * bs, dtype=torch.long)
        valid = torch.ones(bs, dtype=torch.bool)
        for li in range(runner.window.n_layers):
            assert torch.equal(
                runner.window.read_planned(li, slots_dst, valid),
                runner.window.read_planned(li, slots_src, valid),
            )
    finally:
        tier.close()
