"""The graph planner's worth rule at load.

A size records at load only when the share of prefill time its replay saves beats
the share of the KV pool its bytes take (`GraphPlanner.set_kv_bytes`), weighed
smallest first. A size left out stays an open want the planner may record while
serving. CPU only: the executors are fakes; the planner is the real C++ one
(`tnd._paged_core.GraphPlanner`, host build).

`test_v4_flash_measured_prices_choose_per_bucket` feeds the planner the prices
DeepSeek-V4-Flash measured on one B200 (2026-11-17) and asserts the sizes it
records at each context bucket.
"""
from __future__ import annotations

import logging
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

from test_graph_planner_api import planner_module  # noqa: E402

from tnd import graph_family as gf  # noqa: E402

MiB = 1 << 20
GiB = 1 << 30

# DeepSeek-V4-Flash, one B200, `--model` only, tree 2424e2a3, 2026-11-17. Source:
# that run's server log, the lines "V4 chunk graphs, N rows, ms per replay / eager forward by
# context bucket" (one replay of an N-row chunk graph / one eager forward of the
# same N rows at the same start, both timed at load by `_ChunkGraphs._price_key`).

V4_FLASH_REPLAY_EAGER = {
    # rows: {context bucket: (replay ms, eager ms)}
    128: {4096: (19.7, 77.0), 8192: (19.9, 76.7), 16384: (19.7, 77.1), 32768: (21.6, 76.8),
          65536: (22.3, 77.1), 131072: (29.5, 86.0), 262144: (35.1, 85.1),
          524288: (49.3, 86.2), 1048576: (73.8, 87.4)},
    256: {4096: (24.6, 77.0), 8192: (24.4, 76.5), 16384: (25.3, 77.2), 32768: (26.8, 77.0),
          65536: (29.1, 77.7), 131072: (39.6, 85.8), 262144: (52.1, 86.8),
          524288: (74.3, 86.4), 1048576: (118.3, 122.5)},
    512: {4096: (29.5, 78.6), 8192: (30.5, 77.8), 16384: (31.2, 78.5), 32768: (34.5, 78.1),
          65536: (36.9, 78.3), 131072: (55.8, 87.0), 262144: (75.2, 88.0),
          524288: (115.4, 118.7), 1048576: (209.8, 214.0)},
    1024: {4096: (42.4, 77.1), 8192: (43.7, 77.7), 16384: (46.3, 77.9), 32768: (50.0, 78.5),
           65536: (55.7, 78.0), 131072: (88.2, 92.1), 262144: (126.6, 129.8),
           524288: (208.1, 211.6), 1048576: (392.4, 396.8)},
    2048: {4096: (63.2, 79.9), 8192: (64.5, 79.6), 16384: (68.1, 80.0), 32768: (72.5, 79.1),
           65536: (83.2, 85.6), 131072: (144.3, 148.8), 262144: (223.7, 227.1),
           524288: (385.9, 391.2), 1048576: (750.8, 757.7)},
    4096: {8192: (105.0, 104.6), 16384: (108.3, 110.2), 32768: (119.5, 122.2),
           65536: (139.1, 142.3), 131072: (262.3, 265.4), 262144: (419.5, 425.1),
           524288: (742.7, 748.8), 1048576: (1468.6, 1478.5)},
}
# The same server's decode lane of width 65,536 ("graph planner family 11 (decode
# lane width 65536): D per recording ...; eager E0 67.449"): replay 8.7-16.2 ms
# against an eager decode of 67.4 ms.
V4_FLASH_LANE_65536 = {1: 8.707, 2: 8.952, 4: 9.295, 8: 9.739, 16: 10.202, 32: 11.27,
                       64: 13.725, 128: 16.232}
V4_FLASH_LANE_EAGER = 67.449


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    # the worth rule is opt-in since 2026-11-17 (`graph_family.record_all`); these tests
    # are about the rule, so they turn it on
    monkeypatch.setenv("TND_GRAPH_RECORD_ALL", "0")
    gf.NEED.clear()
    gf.POISON.clear()
    gf.POOL_HIGH[0] = 0
    yield
    gf.NEED.clear()
    gf.POISON.clear()
    gf.POOL_HIGH[0] = 0


class TableFamily:
    """An executor priced from tables: ``D[rows]`` per replay, ``E[rows]`` per eager
    forward, ``peak(rows)`` bytes of transient memory. Like `_ChunkFamily` it prices
    eager without capturing (`eager_price`) and seeds the eager forward of each size
    it captures."""

    def __init__(self, D, E, peak=lambda r: 0, planner=None, fam=None):
        self.D, self.E, self.peak = D, E, peak
        self.calls = []                 # rows, in capture order
        self.eager_calls = []
        self.planner, self.fam = planner, fam

    def eager_price(self, rows):
        self.eager_calls.append(rows)
        return self.E[rows], self.peak(rows)

    def capture_at_load(self, slot, rows, warm, priced):
        self.calls.append(rows)
        if priced and self.planner is not None:
            self.planner.seed(self.fam, [], rows, self.E[rows])
        d = self.D[rows]
        return 100.0, 40.0, int(self.peak(rows)), d, d

    def drop(self, slot):
        pass


def _family(pc, kind="chunk", ctx=65536, q=128, max_rows=4096, kv=12 * GiB, reach=None):
    host = gf.PlannerHost(pc.GraphPlanner(), 256)
    host.kv_bytes = (lambda: kv) if kv is not None else None
    host.reach_tokens = (lambda: reach) if reach is not None else None
    return host


def _load(pc, host, name, D, E, peak=lambda r: 0, kind="chunk", ctx=65536, q=128,
          reach_from=None, rule=True, seed_eager=False):
    max_rows = max(D)
    ex = TableFamily(D, E, peak)
    fam = host.add_family(ex, name, kind, ctx, q, max_rows)
    ex.planner, ex.fam = host.planner, fam
    if seed_eager:                      # a family priced before capture_at_load (the lanes)
        host.planner.seed(fam, [], min(D), E[min(D)])
        host.planner.seed(fam, [], max_rows, E[max_rows])
        ex.eager_price = None           # noqa: no own eager price
    rep = gf.capture_at_load(host, fam, name, ex, [(r, 0) for r in sorted(D, reverse=True)],
                             room=lambda: 1 << 50, rule=rule, reach_from=reach_from)
    return ex, fam, rep


def _chunk_tables(C):
    rows = [r for r in sorted(V4_FLASH_REPLAY_EAGER) if C in V4_FLASH_REPLAY_EAGER[r]]
    D = {r: V4_FLASH_REPLAY_EAGER[r][C][0] for r in rows}
    E = {r: V4_FLASH_REPLAY_EAGER[r][C][1] for r in rows}
    return D, E


def test_a_size_whose_replay_is_not_cheaper_than_eager_is_left_open(caplog):
    """Context 8,192 of V4-Flash: the 4,096-row replay (105.0 ms) costs more than
    eager (104.6 ms). Bytes free (kv 0): only the saving decides."""
    pc = planner_module()
    host = _family(pc, kv=0)
    D, E = _chunk_tables(8192)
    with caplog.at_level(logging.INFO, logger="tnd.graph_family"):
        ex, fam, rep = _load(pc, host, "chunk context 8192", D, E, ctx=8192)
    assert ex.eager_calls == [128, 4096], "eager priced at both ends before any capture"
    assert ex.calls == sorted(ex.calls), "captured smallest first"
    assert sorted(r for r, _ in rep.recorded) == [128, 256, 512, 1024, 2048]
    assert [(r, w) for r, w, _, _ in rep.left_open] == [(4096, 1)]
    assert "left open for serving 4096 (replay not cheaper than eager" in caplog.text
    # the left-open size is still the planner's: a 4,096-row chunk is planned, eager
    host.planner.start(threaded=False)
    assert host.planner.plan(fam, 4096)[0] == gf.EAGER


def test_a_size_whose_bytes_are_worth_more_than_its_saving_is_left_open(caplog):
    """Context 65,536 of V4-Flash with a 4 GiB KV pool and a transient of 150 KiB
    per row: the 2,048 saves 1.5 % of the pass's prefill time (the planner's
    S / W0) and its 150 MiB above the 1,024's peak are 3.7 % of the pool, so it
    stays open; the sizes up to 1,024 record."""
    pc = planner_module()
    host = _family(pc, kv=4 * GiB)
    D, E = _chunk_tables(65536)
    with caplog.at_level(logging.INFO, logger="tnd.graph_family"):
        ex, fam, rep = _load(pc, host, "chunk context 65536", D, E, peak=lambda r: r * 150 * 1024)
    assert sorted(r for r, _ in rep.recorded) == [128, 256, 512, 1024]
    sf, bf = next((s_, b_) for r, w, s_, b_ in rep.left_open if r == 2048 and w == 2)
    assert 0.01 < sf < bf and abs(bf - 150 * MiB / (4 * GiB)) < 1e-3
    assert gf.POOL_HIGH[0] == 1024 * 150 * 1024
    assert "2048 (saves 1.48 % of prefill time, its bytes 3.66 % of the KV pool)" in caplog.text


def test_the_worth_rule_is_off_unless_asked(monkeypatch):
    monkeypatch.delenv("TND_GRAPH_RECORD_ALL", raising=False)
    assert gf.record_all()
    monkeypatch.setenv("TND_GRAPH_RECORD_ALL", "1")
    assert gf.record_all()
    monkeypatch.setenv("TND_GRAPH_RECORD_ALL", "0")
    assert not gf.record_all()


@pytest.mark.parametrize("switch", ["1", None])
def test_without_the_rule_every_want_that_fits_records(monkeypatch, switch):
    pc = planner_module()
    if switch is None:
        monkeypatch.delenv("TND_GRAPH_RECORD_ALL", raising=False)   # the default
    else:
        monkeypatch.setenv("TND_GRAPH_RECORD_ALL", switch)
    host = _family(pc, kv=0)
    D, E = _chunk_tables(8192)
    ex, fam, rep = _load(pc, host, "chunk context 8192", D, E, ctx=8192)
    assert sorted(r for r, _ in rep.recorded) == [128, 256, 512, 1024, 2048, 4096]
    assert not rep.left_open
    assert ex.eager_calls == [], "the off arm prices as before: inside the captures"


def test_rule_false_records_every_want_that_fits():
    """`TND_V4_CHUNK_GRAPH_ROWS` set: the chunk families pass rule=False."""
    pc = planner_module()
    host = _family(pc, kv=0)
    D, E = _chunk_tables(8192)
    _, _, rep = _load(pc, host, "chunk context 8192", D, E, ctx=8192, rule=False)
    assert sorted(r for r, _ in rep.recorded) == [128, 256, 512, 1024, 2048, 4096]


def test_a_family_no_request_can_reach_yet_is_left_for_serving(caplog):
    """Chunks of the 1,048,576 bucket end past 524,288 tokens; with 160,000 tokens
    in the pool at load (V4-Flash, one B200) no request can run there yet."""
    pc = planner_module()
    host = _family(pc, kv=12 * GiB, reach=160000)
    D, E = _chunk_tables(1048576)
    with caplog.at_level(logging.INFO, logger="tnd.graph_family"):
        ex, fam, rep = _load(pc, host, "chunk context 1048576", D, E, ctx=1048576,
                             reach_from=524288)
    assert ex.calls == [] and ex.eager_calls == []
    assert sorted(r for r, _, _, _ in rep.left_open) == sorted(D)
    assert all(w == 3 for _, w, _, _ in rep.left_open)
    assert "no request can reach this context yet" in caplog.text
    assert "the KV pool holds 160000 now" in caplog.text
    # ... and a family it can reach records
    D2, E2 = _chunk_tables(262144)
    ex2, _, rep2 = _load(pc, host, "chunk context 262144", D2, E2, ctx=262144, reach_from=131072)
    assert rep2.recorded


def test_decode_like_families_keep_every_size():
    """Replay beats eager 4-8x on a decode lane (V4-Flash width 65,536: 8.7-16.2 ms
    against 67.4 ms); its recordings take a few MiB of a 12 GiB pool. Every size
    records. The runner's decode graphs, which have no eager price, keep every
    size too (nothing to weigh against)."""
    pc = planner_module()
    host = _family(pc, kv=12 * GiB)
    E = {b: V4_FLASH_LANE_EAGER for b in V4_FLASH_LANE_65536}
    gf.NEED["lane"] = {b: 2 * MiB for b in V4_FLASH_LANE_65536}
    _, _, rep = _load(pc, host, "lane", V4_FLASH_LANE_65536, E, kind="decode", ctx=65536, q=1,
                      seed_eager=True)
    assert sorted(r for r, _ in rep.recorded) == sorted(V4_FLASH_LANE_65536)
    assert not rep.left_open and not rep.refused
    # no eager price at all (the runner's decode graphs: E0 nan)
    ex = TableFamily(V4_FLASH_LANE_65536, E)
    ex.eager_price = None
    fam = host.add_family(ex, "decode graphs", "decode", 2**31 - 1, 1, 128)
    rep = gf.capture_at_load(host, fam, "decode graphs", ex,
                             [(b, 0) for b in sorted(V4_FLASH_LANE_65536, reverse=True)],
                             room=lambda: 1 << 50)
    assert sorted(r for r, _ in rep.recorded) == sorted(V4_FLASH_LANE_65536)


# THE BYTES OF A V4-FLASH CHUNK GRAPH, a model from two measurements (one B200,
# 2026-11-17, shared graph pool reserved at load): every size up to 1,024 rows at
# every bucket, 3.20 GiB, all of it taken by the 1,048,576 family (arm chunk_small,
# fin_g0_chunk2/chunk_small/server.log "family 0 (chunk context 1048576): recorded
# rows [128, 256, 512, 1024] (3270.0 MiB)", the other families 0-2 MiB); every size
# up to 4,096, 4.54 GiB (fin_f1/base). So at 1,048,576: peak(rows) = 2.75 GiB +
# 0.445 GiB per 1,024 rows. Scaling it with the context (C / 1,048,576) is NOT
# measured: the indexer's per-row tables are C / 4 wide, which is why it is the
# guess. The KV pool if no chunk graph records: 7.69 GiB mapped after the captures
# + the 4.54 GiB pool = 12.2 GiB. The pool at load held 1,250 blocks of 128 tokens
# (160,000 tokens: "KV pool: 1250 blocks (160000 tokens)").
V4_FLASH_KV_BYTES = int(12.2 * GiB)
V4_FLASH_REACH_AT_LOAD = 160000


def v4_flash_peak(C):
    return lambda r: (2.75 + 0.445 * r / 1024) * GiB * C / 1048576


# What the rule records per bucket, widest first as the runner captures. Read:
# the 524,288 and 1,048,576 families are left for serving (no request reaches
# them with 160,000 tokens in the pool); 262,144 sets the pool's mark at its
# 1,024 (0.80 GiB against today's 4.54); the 2,048 there saves 0.37 % of a pass
# and its bytes are 0.91 % of the pool; narrower families fit under the mark, so
# only the saving decides there and 4,096 records where its replay is cheaper.
V4_FLASH_CHOSEN = {
    1048576: [],
    524288: [],
    262144: [128, 256, 512, 1024],
    131072: [128, 256, 512, 1024, 2048, 4096],
    65536: [128, 256, 512, 1024, 2048, 4096],
    32768: [128, 256, 512, 1024, 2048, 4096],
    16384: [128, 256, 512, 1024, 2048],
    8192: [128, 256, 512, 1024, 2048],
    4096: [128, 256, 512, 1024, 2048],
}
# The same with no reach check (every family weighed): the 1,048,576 family's
# fixed 2.75 GiB makes everything above 256 rows there cost more than it saves.
V4_FLASH_CHOSEN_ALL_REACHED_1M = [128, 256]


def _v4_load_all(pc, reach):
    gf.POOL_HIGH[0] = 0
    host = _family(pc, kv=V4_FLASH_KV_BYTES, reach=reach)
    ladder = sorted(V4_FLASH_CHOSEN)
    got, why = {}, {}
    for C in sorted(ladder, reverse=True):
        D, E = _chunk_tables(C)
        below = max((c for c in ladder if c < C), default=0)
        _, _, rep = _load(pc, host, f"chunk context {C}", D, E, ctx=C, peak=v4_flash_peak(C),
                          reach_from=below)
        got[C] = sorted(r for r, _ in rep.recorded)
        why[C] = {r: (w, s_, b_) for r, w, s_, b_ in rep.left_open}
    return got, why


def test_v4_flash_measured_prices_choose_per_bucket():
    pc = planner_module()
    got, why = _v4_load_all(pc, V4_FLASH_REACH_AT_LOAD)
    assert got == V4_FLASH_CHOSEN
    assert all(w == 3 for w, _, _ in why[1048576].values()) and len(why[1048576]) == 6
    assert why[262144][2048][0] == 2 and why[262144][4096][0] == 1
    assert gf.POOL_HIGH[0] == int(v4_flash_peak(262144)(1024))
    got, _ = _v4_load_all(pc, None)
    assert got[1048576] == V4_FLASH_CHOSEN_ALL_REACHED_1M


def test_the_runner_weighs_against_the_pool_it_would_grow_and_reads_its_reach():
    """`GenerationModelRunner._graph_kv_bytes`: what the KV pool maps plus the room
    it would grow into; 0 for a fixed pool. `_graph_reach_tokens`: blocks x block
    size now."""
    import types
    from tnd.model_runner import GenerationModelRunner as MR
    r = MR.__new__(MR)
    r._kv_grower = None
    r.num_gpu_blocks = 1250
    r.kv_cache = types.SimpleNamespace(block_size=128)
    assert r._graph_kv_bytes() == 0
    assert r._graph_reach_tokens() == 160000
    r._kv_grower = types.SimpleNamespace(space=types.SimpleNamespace(mapped_bytes=lambda: 7 * GiB),
                                         block_size=128)
    r._graph_room_measured = lambda: 5 * GiB
    assert r._graph_kv_bytes() == 12 * GiB
    r._graph_room_measured = lambda: -GiB
    assert r._graph_kv_bytes() == 7 * GiB
