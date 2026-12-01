"""Later chunks execute the graph planner's cut (CPU).

§10.4 and §10.6. The C++ planner cuts a chunk
``[p, p + L)`` into recorded sizes of one context bucket (its chunk family), the
last piece padded; `_ChunkGraphSet.plan_pieces` maps the plan's slots back to
replay keys and checks each piece's own preconditions. The cover arithmetic is
tested in C++ (tests/test_graph_planner.cpp: the PLAN law, parity with G2). The
padded replay itself (pads never fed to a compressor, logits from row n - 1)
needs the fused CUDA feed and is checked on the GPU.
"""
from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
torch = pytest.importorskip("torch")

import tnd.models.deepseek_v4_runner as R  # noqa: E402

_CTX = (4096, 8192, 16384, 32768)
_SIZES = (8192, 4096, 2048, 1024, 512, 256, 128)


def _set():
    members = []
    for rows in _SIZES:
        m = R._ChunkGraphs(rows, _CTX, cols=256, bt_dtype=torch.int32, block_size=128, window=128)
        m.any_start = m.padded = True
        for C in m.buckets:
            m._graphs[C] = object()                 # "captured"
            m.capture_ms[C] = 50.0
            m.obs_g[C] = [(rows, rows, 27.0 + 0.032 * rows), (rows, rows // 2,
                                                             27.0 + 0.021 * rows)]
            m.obs_e[C] = [(rows, 100.0 + 0.025 * rows)]
        members.append(m)
    return R._ChunkGraphSet(members)


def _family(cs, C, fam=3):
    """Family ``fam`` = context bucket ``C``, slots in size order (what
    `_ChunkGraphSet.register` does with a real planner). Returns rows -> slot."""
    f = R._ChunkFamily(cs, None, C)
    f.fam = fam
    f.slots = {s: r for s, r in enumerate(r for r in sorted(cs._by_rows)
                                          if cs._by_rows[r].has(C))}
    cs.families[fam] = f
    return {r: s for s, r in f.slots.items()}


def test_the_planned_pieces_replay_in_order_the_last_one_padded():
    cs = _set()
    slot = _family(cs, 16384)
    pieces = cs.plan_pieces(3, (slot[4096], slot[1024], slot[512], slot[128]), 8192, 5708)
    assert pieces == [((4096, 16384), 4096), ((1024, 16384), 1024), ((512, 16384), 512),
                      ((128, 16384), 76)]
    assert cs.plan_pieces(3, (slot[8192],), 8192, 5708) == [((8192, 16384), 5708)]


def test_a_piece_its_member_cannot_replay_is_refused():
    cs = _set()
    slot = _family(cs, 16384)
    assert cs.plan_pieces(3, (slot[512],), 64, 300) is None          # start under the window
    assert cs.plan_pieces(9, (slot[512],), 8192, 300) is None        # not a family of this set
    assert cs.plan_pieces(3, (63,), 8192, 300) is None               # not a slot of the family
    assert cs.plan_pieces(3, (slot[256],), 8192, 300) is None        # holds 256 of 300 rows
    for m in cs._by_rows.values():
        m.padded = False                                               # no fused feed: no pads
    assert cs.plan_pieces(3, (slot[512],), 8192, 300) is None
    assert cs.plan_pieces(3, (slot[4096], slot[2048]), 8192, 6144) == [
        ((4096, 16384), 4096), ((2048, 16384), 2048)]


def test_without_a_plan_a_chunk_replays_an_exact_size_only():
    cs = _set()
    assert R._chunk_cut(cs, 8192, 4096) == [((4096, 16384), 4096)]
    assert R._chunk_cut(cs, 8192, 5708) is None


class _Planner:
    """The `GraphPlanner` calls `register` makes, recorded."""

    def __init__(self):
        self.fams, self.recs, self.seeds = [], [], []

    def add_family(self, kind, ctx, quantum, max_rows, **kw):
        self.fams.append((kind, ctx, quantum, max_rows, kw))
        return len(self.fams) - 1

    def add_recording(self, fam, rows, capture_ms=0.0, warm_ms=0.0, nbytes=0):
        self.recs.append((fam, rows, capture_ms))
        return sum(1 for r in self.recs if r[0] == fam) - 1

    def seed(self, fam, slots, real_rows, ms):
        self.seeds.append((fam, tuple(slots), real_rows, ms))


def test_every_context_bucket_is_one_planner_family_seeded_at_load():
    from tnd.graph_family import PlannerHost
    cs = _set()
    host = PlannerHost(_Planner(), 256)
    cs.register(None, host)
    p = host.planner
    assert [f[1] for f in p.fams] == list(_CTX)
    kind, ctx, q, max_rows, kw = p.fams[2]
    assert (kind, q, max_rows) == ("chunk", 128, 8192)
    assert kw == {"split_ok": True, "pad_ok": True, "min_start": 128, "start_align": 1}
    # bucket 16,384 holds every size up to 8,192 (a capture starts at C - rows >= rows)
    assert sorted(r for f, r, _ in p.recs if f == 2) == sorted(_SIZES)
    graph = [s for s in p.seeds if s[0] == 2 and s[1]]
    eager = [s for s in p.seeds if s[0] == 2 and not s[1]]
    assert len(graph) == 2 * len(_SIZES) and len(eager) == len(_SIZES)
    f = cs.families[2]
    assert f.C == 16384 and sorted(f.slots.values()) == sorted(_SIZES)


def test_the_planner_records_a_chunk_size_and_drops_it(monkeypatch):
    """The capture the planner asks for (`_ChunkFamily.capture`): a new size at
    one bucket, one warm-up when warm, no eager price points (the load seeds the
    eager line); the all-pad price comes from the two replay points."""
    cs = _set()
    _family(cs, 16384)
    calls = []

    def fake_capture(self, model, C, dev, pad=None, warm=0, eager_prices=True):
        calls.append((self.rows, C, warm, eager_prices))
        self._graphs[C] = object()
        self.capture_ms[C], self.warm_ms[C] = 80.0, 30.0
        self.obs_g.setdefault(C, []).extend([(self.rows, self.rows, 27.0 + 0.032 * self.rows),
                                             (self.rows, self.rows // 2,
                                              27.0 + 0.021 * self.rows)])

    monkeypatch.setattr(R._ChunkGraphs, "_capture", fake_capture)
    f = cs.families[3]
    f.model = types.SimpleNamespace(
        stack=types.SimpleNamespace(lm_head=types.SimpleNamespace(weight=torch.zeros(1))))
    cap, warm, nbytes, pad, real = f.capture(40, 300, 1)
    assert calls == [(300, 16384, 1, False)]
    assert (cap, warm, nbytes) == (80.0, 30.0, 0)
    assert real == pytest.approx(27.0 + 0.032 * 300)
    assert pad == pytest.approx(27.0 + 0.010 * 300)       # n = 0 on the line through the two
    assert 300 in cs.rows and f.slots[40] == 300
    assert cs.plan_pieces(3, (40,), 8192, 300) == [((300, 16384), 300)]
    f.drop(40)
    assert cs.plan_pieces(3, (40,), 8192, 300) is None
    assert 16384 not in cs._by_rows[300].buckets
