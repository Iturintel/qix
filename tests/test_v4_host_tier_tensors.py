"""DeepSeek-V4 host tier, the tensor list ( B4). CPU only.

`tnd.kv_host_tier.v4_pool_tensors` names every tensor a prefix hit on a block
reads. A missing tensor gives a wrong answer and raises nothing. So this test
runs the real toy V4 model (`tests/test_v4_window_planes.py`'s config, with and
without window planes):

1. prefill a 256-token prompt into blocks [3, 5];
2. copy every listed tensor's rows of those blocks (and their planes) aside, as
   a spill would;
3. overwrite blocks 3 and 5 (and their planes) with garbage;
4. copy the saved rows into new blocks [7, 9] (and new planes), as a restore
   would;
5. resume a request that shares the 256 tokens, from blocks [7, 9, 12].

Its logits must equal a model that never moved anything, bit for bit. An
ablation then leaves one tensor unrestored at a time and records whether the
answer changes. That table is the evidence in the B4 doc; the tensors a hit is
known to read (entries, indexer keys, the ratio-4 rings, the window rows or
plane, the lane's keyed mark) must each change it.

The copies here are CPU `index_select` / `index_copy_` over the same
`PoolTensor.blocks_view` the GPU tier uses; tests/test_kv_host_tier_gpu.py
covers the GPU copy itself.

``ring=True`` builds the model as a server does: with request slots
(`set_spec_slot_space`), so the ratio-128 softmax ring is per REQUEST SLOT,
``[L, 2 x (slots + 1), ...]``, and every step binds its rows to their slots
(`bind_request_slots`). That ring must be listed under "requests" and never
copied: before it was listed as per-block, and a
copy of block 7 or 9 indexed past its 6 rows (the B200 assert of 2026-11-16).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import test_v4_window_planes as wp  # noqa: E402

from tnd.kv_host_tier import check_against_spec, v4_pool_tensors  # noqa: E402

A_BLOCKS, NEW_BLOCKS, TAIL = [3, 5], [7, 9], 12
# Request slots of the ring=True model: 2 x (2 + 1) = 6 ring rows, fewer than
# the block ids 7 and 9 a restore writes.
SLOTS = 2
REQ = 1            # the request slot every row below runs in


def _model(planes, ring, state=False):
    """``state``: with planes, the CSA compressor state on them (W6), so the ring
    tensors are listed under "planes" and copied by plane id."""
    m = wp._model(planes, state)
    if ring:
        m.set_spec_slot_space(SLOTS)
    return m


def _call(m, rows, book, ring):
    """`test_v4_window_planes._call`, with the rows bound to request slot REQ
    first when the model keeps its ratio-128 ring per request."""
    if ring:
        width = max(len(b) for _, _, b in rows)
        bt = np.array([b + [0] * (width - len(b)) for _, _, b in rows], dtype=np.int32)
        m.bind_request_slots(bt, np.full(len(rows), REQ), np.array([s for _, s, _ in rows]),
                             np.array([len(t) for t, _, _ in rows]))
    return wp._call(m, rows, book)


def _tokens(n, seed=17):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, wp.VOCAB, (n,), generator=g).tolist()


def _prefill(planes, ring=False, state=False):
    m, book = _model(planes, ring, state), (wp.Book() if planes else None)
    a = _tokens(296)
    _call(m, [(a[:128], 0, A_BLOCKS)], book, ring)
    _call(m, [(a[128:256], 128, A_BLOCKS)], book, ring)
    return m, book, a


def _reference(planes, ring=False, state=False):
    m, book, a = _prefill(planes, ring, state)
    return _call(m, [(a[256:], 256, A_BLOCKS + [TAIL])], book, ring)


def _garbage_like(t, g):
    if t.dtype == torch.bool:
        return torch.zeros_like(t)
    return torch.randn(t.shape, generator=g, dtype=torch.float32).to(t.dtype) * 3


def _moved(planes, skip=(), ring=False, state=False):
    """Spill blocks [3, 5], wreck them, restore into [7, 9]; resume. ``skip``:
    tensor names left unrestored (they keep garbage in the new blocks)."""
    m, book, a = _prefill(planes, ring, state)
    spaces = v4_pool_tensors(None, m)
    g = torch.Generator().manual_seed(5)
    src = torch.tensor(A_BLOCKS)
    dst = torch.tensor(NEW_BLOCKS)
    saved = {}
    for t in spaces["blocks"]:
        saved[t.name] = t.blocks_view().index_select(0, src).clone()
    if planes:
        p_src = torch.tensor([book.plane[b] for b in A_BLOCKS])
        for t in spaces["planes"]:
            saved[t.name] = t.blocks_view().index_select(0, p_src).clone()
    # Wreck the old blocks and the new ones (a new owner's leftovers).
    for t in spaces["blocks"]:
        v = t.blocks_view()
        for ids in (src, dst):
            v.index_copy_(0, ids, _garbage_like(v.index_select(0, ids), g))
    if planes:
        for t in spaces["planes"]:
            v = t.blocks_view()
            v.index_copy_(0, p_src, _garbage_like(v.index_select(0, p_src), g))
        for b in A_BLOCKS:
            del book.plane[b]
        for b in NEW_BLOCKS:
            book.plane[b] = book.next
            book.next += 1
        p_dst = torch.tensor([book.plane[b] for b in NEW_BLOCKS])
        for t in spaces["planes"]:
            v = t.blocks_view()
            v.index_copy_(0, p_dst, _garbage_like(v.index_select(0, p_dst), g))
    # Restore.
    for t in spaces["blocks"]:
        if t.name not in skip:
            t.blocks_view().index_copy_(0, dst, saved[t.name])
    if planes:
        for t in spaces["planes"]:
            if t.name not in skip:
                t.blocks_view().index_copy_(0, p_dst, saved[t.name])
    if ring:
        # A new request takes the slot the old one held: whatever the ring rows
        # hold now is not the resumed request's state (the bind empties them).
        for t in spaces["requests"]:
            v = t.get()
            v.copy_(_garbage_like(v, g))
    return _call(m, [(a[256:], 256, NEW_BLOCKS + [TAIL])], book, ring), spaces


#: (window planes, CSA compressor state on them, W6)
ARMS = [(0, False), (wp.PLANES, False), (wp.PLANES, True)]
CSA_RING = {"comps[4].m", "comps[4].l", "comps[4].acc",
            "comps['index'].m", "comps['index'].l", "comps['index'].acc"}


@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("planes,state", ARMS)
def test_restored_blocks_resume_bit_exact(planes, state, ring):
    ref = _reference(planes, ring, state)
    got, _ = _moved(planes, ring=ring, state=state)
    assert torch.equal(ref, got), (ref - got).abs().max()


@pytest.mark.parametrize("planes,state", ARMS)
def test_each_tensor_has_the_index_it_is_read_by(planes, state):
    """Index kinds. With request slots the ratio-128 ring is per request slot
    (rows = 2 x (slots + 1)) and is listed under "requests"; every "blocks"
    tensor has one row per block of the pool. Without request slots the ring is
    per block. Fails on the tree before, which had
    no "requests" list and put the ratio-128 ring under "blocks". With the CSA
    state on the planes (W6) the ratio-4 rings are "planes" tensors, one row per
    plane plus the trash row."""
    m, _, _ = _prefill(planes, ring=True, state=state)
    spaces = v4_pool_tensors(None, m)
    req = {t.name for t in spaces["requests"]}
    assert req == {"comps[128].m", "comps[128].l", "comps[128].acc"}
    for t in spaces["requests"]:
        assert t.get().shape[1] == 2 * (SLOTS + 1)
    blk = {t.name for t in spaces["blocks"]}
    assert not (blk & req)
    pln = {t.name for t in spaces.get("planes", [])}
    assert CSA_RING <= (pln if state else blk)
    assert not (CSA_RING & (blk if state else pln))
    n_blocks = m._comps[4].num_blocks
    for t in spaces["blocks"]:
        assert t.blocks_view().shape[0] in (n_blocks, n_blocks + 1), t.name
    for t in spaces.get("planes", []):
        want = wp.PLANES + wp.STAGES + (1 if t.name in CSA_RING else 0)   # + the trash row
        assert t.blocks_view().shape[0] == want, t.name
    # without request slots the same ring is per block
    m2, _, _ = _prefill(planes, ring=False)
    sp2 = v4_pool_tensors(None, m2)
    assert sp2["requests"] == []
    assert "comps[128].m" in {t.name for t in sp2["blocks"]}


@pytest.mark.parametrize("ring", [False, True])
def test_tensors_agree_with_the_spec(ring):
    """`check_against_spec` passes: the block tensors are the spec's "blocks"
    lanes plus the coverage marks, with and without request slots (the spec puts
    the ratio-128 state in "requests" when the server has slots). The spec
    prices entries and window rows at bf16, as served, so this model is bf16."""
    import types
    from unittest import mock
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    torch.manual_seed(0)
    with mock.patch.dict(os.environ, {"TND_V4_WINDOW_PLANES": "0"}):
        m = V4ForCausalLM(types.SimpleNamespace(**wp.CFG), max_seq_len=1024,
                          dtype=torch.bfloat16)
    if ring:
        m.set_spec_slot_space(SLOTS)
    _call(m, [(list(range(10)), 0, [3])], None, ring)
    spaces = v4_pool_tensors(None, m)
    marks = sum(t.block_bytes() for t in spaces["blocks"] if t.name.endswith("_indexer_keyed"))
    assert check_against_spec(spaces, m.kv_cache_spec(wp.BS), wp.BS) == marks
    # one tensor missing: the check raises
    short = {"blocks": [t for t in spaces["blocks"] if t.name != "comps[4].acc"]}
    with pytest.raises(RuntimeError, match="cache spec"):
        check_against_spec(short, m.kv_cache_spec(wp.BS), wp.BS)


@pytest.mark.parametrize("planes,state", ARMS)
def test_block_bytes_match_the_budget(planes, state):
    """The listed tensors are exactly what `kv_bytes_per_block` charges, plus one
    byte per compressor for the keyed mark (not in the budget). The budget prices
    entries and window rows at bf16, as served, so this model is bf16. With W6
    the "planes" tensors are the window rows plus the spec's ``planes`` state
    lanes (`plane_state_bytes`), per plane."""
    import types
    from unittest import mock
    from tnd.models import deepseek_v4_paged_window as pw
    from tnd.models.deepseek_v4_runner import V4ForCausalLM
    torch.manual_seed(0)
    with mock.patch.dict(os.environ, {"TND_V4_WINDOW_PLANES": "0"}):
        m = V4ForCausalLM(types.SimpleNamespace(**wp.CFG), max_seq_len=1024,
                          dtype=torch.bfloat16)
    if planes:
        with mock.patch.object(pw, "fused_ring_writers", lambda: ""), \
                mock.patch.dict(os.environ, {"TND_V4_STATE_PLANES": "1" if state else "0"}):
            m.set_window_planes(planes, wp.STAGES)
        assert m.state_planes == state
    wp._call(m, [(list(range(10)), 0, [3])], wp.Book() if planes else None)
    spaces = v4_pool_tensors(None, m)
    marks = [t for t in spaces["blocks"] if t.name.endswith("_indexer_keyed")]
    per_block = sum(t.block_bytes() for t in spaces["blocks"])
    assert per_block - len(marks) == m.kv_bytes_per_block(wp.BS)
    if planes:
        rows = m._win.pool.shape[0]
        spec = m.kv_cache_spec(wp.BS)
        state_lanes = [ln for ln in spec.lanes if ln.space == "planes" and ln.ratio == 0]
        assert bool(state_lanes) == state
        assert sum(t.block_bytes() for t in spaces["planes"]) == \
            rows * wp.BS * m._win.pool.shape[-1] * m._win.pool.element_size() \
            + pw.plane_state_bytes(state_lanes, wp.BS)


# Tensors that a hit at a block boundary is expected to read (doc §3).
MUST = {
    "comps[4].entries", "comps[128].entries", "comps['index'].entries",
    "comps[4].m", "comps[4].l", "comps[4].acc",
    "comps['index'].m", "comps['index'].l", "comps['index'].acc",
    "comps['index']._indexer_keyed",
}


@pytest.mark.parametrize("planes,state", ARMS)
def test_ablation_each_needed_tensor_changes_the_answer(planes, state):
    ref = _reference(planes, state=state)
    _, spaces = _moved(planes, state=state)
    names = [t.name for t in spaces["blocks"]] + [t.name for t in spaces.get("planes", [])]
    report = {}
    for name in names:
        try:
            got, _ = _moved(planes, skip={name}, state=state)
            report[name] = "same" if torch.equal(ref, got) else \
                f"differs ({(ref - got).abs().max().item():.3g})"
        except Exception as e:  # noqa: BLE001 - a guard raising is "needed"
            report[name] = f"raises {type(e).__name__}"
    print(f"\nplanes={planes}")
    for k, v in report.items():
        print(f"  {k:36} {v}")
    window = "_win.pool (plane)" if planes else "_win.pool"
    for name in MUST | {window}:
        assert report.get(name, "same") != "same", f"{name}: restoring it changed nothing"
