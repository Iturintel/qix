"""KV-cache round 2 under expert parallelism: what the ranks agree on at load (CPU).

the round-2-under-EP design, row B. Rule 2 of its §1:
a load-time decision must be the same on every rank if and only if it changes an
exchange's size, the number of exchanges in a step, or the set of graph buckets
``T_group`` rounds to. Rank-local compute and storage may differ.

Every agreement in `tnd._ep_load_agree` is a collective over the EP dispatcher's
byte all-to-all. Here an in-process group stands in for it: each simulated rank
runs on its own thread, and ``exchange`` blocks until every rank has sent, as the
all-to-all does. A rank that skipped a collective would leave the others waiting,
so every test joins its threads with a timeout and fails on a hang.
"""
from __future__ import annotations

import ast
import os
import sys
import threading
import types

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch")

from tnd import _ep_load_agree as la  # noqa: E402

GIB = 1 << 30


class _Group:
    """An in-process EP group: ``exchange`` returns every rank's tensor in rank
    order once every rank has sent, like the byte all-to-all."""

    def __init__(self, world):
        self.world = world
        self.slots = [None] * world
        self.barrier = threading.Barrier(world, timeout=20)

    def exchange_for(self, rank):
        def exchange(t):
            self.slots[rank] = t.clone()
            self.barrier.wait()
            out = torch.stack(self.slots)
            self.barrier.wait()
            return out
        return exchange


def _run(world, fn):
    """``fn(rank, exchange)`` on ``world`` threads; returns each rank's result
    or the exception it raised. Fails on a hang."""
    group = _Group(world)
    out = [None] * world

    def body(rank):
        try:
            out[rank] = fn(rank, group.exchange_for(rank))
        except BaseException as e:  # noqa: BLE001 -- the test reads it
            out[rank] = e

    threads = [threading.Thread(target=body, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "a rank hung in a collective"
    return out


# ---------------------------------------------------------------------------
# Item 1: depth caps seeded at load
# ---------------------------------------------------------------------------

class _Server:
    def __init__(self):
        self.learned = []

    def learn_prefill_depth_cap(self, start, rows):
        self.learned.append((start, rows))


def _runner(walk, keep, rows=16384):
    probe = types.SimpleNamespace(walk=walk, rows=rows)
    return types.SimpleNamespace(memory_probe=probe, device="cpu",
                                 _kv_grower=types.SimpleNamespace(keep=keep))


class TestDepthCapSeeds:
    def test_the_ranks_end_with_one_table_and_the_tightest_rows_win(self):
        from tnd.serve import seed_prefill_depth_caps
        # Three ranks walked the same positions and measured different peaks.
        walks = [
            [(0, 5 * GIB), (65536, 11 * GIB), (81920, 12 * GIB)],
            [(0, 5 * GIB), (65536, 12 * GIB)],
            [(0, 5 * GIB), (65536, 10 * GIB), (81920, 13 * GIB), (98304, 13 * GIB)],
        ]
        servers = [_Server() for _ in walks]

        def fn(rank, ex):
            return seed_prefill_depth_caps(_runner(walks[rank], keep=10 * GIB),
                                           servers[rank], 128, env={}, exchange=ex)

        got = _run(3, fn)
        assert not any(isinstance(g, BaseException) for g in got), got
        assert got[0] == got[1] == got[2]
        assert servers[0].learned == servers[1].learned == servers[2].learned
        from tnd.serve import depth_cap_seeds
        per_rank = [depth_cap_seeds(w, 16384, 10 * GIB, 128) for w in walks]
        for start, rows in got[0]:
            assert rows == min(r for seeds in per_rank for s, r in seeds if s == start)
        # rank 1's walk stopped early; rank 2's deeper seed still reaches it
        assert any(s == 98304 for s, _ in got[1])

    def test_a_rank_with_no_seeds_still_meets_the_group_and_learns_its_seeds(self):
        from tnd.serve import seed_prefill_depth_caps
        servers = [_Server(), _Server()]
        runners = [_runner([(0, 5 * GIB), (65536, 12 * GIB)], keep=10 * GIB),
                   types.SimpleNamespace(memory_probe=None, device="cpu", _kv_grower=None)]

        def fn(rank, ex):
            return seed_prefill_depth_caps(runners[rank], servers[rank], 128, env={},
                                           exchange=ex)

        got = _run(2, fn)
        assert got[0] == got[1] and got[0], got
        assert servers[1].learned == servers[0].learned

    def test_the_switch_off_on_one_rank_stops_every_rank(self):
        from tnd.serve import seed_prefill_depth_caps
        envs = [{}, {"TND_OOM_DEPTH_CAP": "0"}]

        def fn(rank, ex):
            return seed_prefill_depth_caps(_runner([(0, 12 * GIB)], keep=10 * GIB),
                                           _Server(), 128, env=envs[rank], exchange=ex)

        got = _run(2, fn)
        for g in got:
            assert isinstance(g, RuntimeError) and "TND_OOM_DEPTH_CAP" in str(g)


class TestContextWalk:
    """`GenerationModelRunner._walk_context` on two ranks whose peaks differ.
    Every walked chunk is a forward that exchanges with the peers; a rank that
    stopped walking one chunk early would leave its peer waiting inside that
    chunk's exchanges. Run on the CPU with the CUDA calls stubbed."""

    def _walk(self, monkeypatch, peaks_per_rank, build_fails=()):
        from tnd.model_runner import GenerationModelRunner
        for name in ("synchronize", "empty_cache"):
            monkeypatch.setattr(torch.cuda, name, lambda *a, **k: None)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 0)
        monkeypatch.setattr(la, "runner_exchange", lambda r: r._exchange)
        walked = [[] for _ in peaks_per_rank]

        def fn(rank, ex):
            builds = [0]

            def build(n):
                builds[0] += 1
                if (rank, builds[0]) in build_fails:
                    raise torch.cuda.OutOfMemoryError("probe pool")

            me = types.SimpleNamespace(
                device="cpu", _kvb=types.SimpleNamespace(block_size=16), max_blocks_per_seq=64,
                num_gpu_blocks=0, _build_kv_cache=build, _release_kv=lambda: None,
                _exchange=ex)

            def step(rows, start):
                if rows == 16 and start == 0:
                    return 0
                walked[rank].append(start)
                return peaks_per_rank[rank](start)

            return GenerationModelRunner._walk_context(me, 64, step)

        got = _run(len(peaks_per_rank), fn)
        assert not any(isinstance(g, BaseException) for g in got), got
        return got, walked

    def test_every_rank_walks_the_same_chunks_when_one_rank_flattens_first(self, monkeypatch):
        flat = lambda s: 100                    # flat from the start
        rising = lambda s: 100 + s              # still rising
        got, walked = self._walk(monkeypatch, [flat, rising])
        assert walked[0] == walked[1]
        assert len(walked[0]) > 3, "the walk stopped when only one rank was flat"

    def test_a_pool_that_does_not_fit_on_one_rank_is_halved_on_every_rank(self, monkeypatch):
        flat = lambda s: 100
        got, walked = self._walk(monkeypatch, [flat, flat], build_fails={(1, 1)})
        assert walked[0] == walked[1]
        assert max(walked[0]) < 64 * 16 // 2, "rank 0 walked the full pool rank 1 could not build"


# ---------------------------------------------------------------------------
# Item 3: KV lane formats decided at load
# ---------------------------------------------------------------------------

class _Lane:
    def __init__(self, fmt):
        self.format = fmt

    @property
    def bytes_per_entry(self):
        return 2 if self.format == "native" else 1


class _Spec:
    def __init__(self, formats):
        self.formats = dict(formats)

    def with_lane(self, name, format, reason=""):
        s = _Spec(self.formats)
        s.formats[name] = format
        return s

    def lane(self, name):
        return _Lane(self.formats[name])


class TestLaneDecisions:
    def _decisions(self, compact):
        from tnd.kv_spec import NATIVE, LaneDecision
        return [LaneDecision(name, "mxfp4", "mxfp4" if c else NATIVE, "" if c else "(b) off grid",
                             bytes_per_entry=1 if c else 2)
                for name, c in compact.items()]

    def test_a_lane_is_compact_only_when_every_rank_says_so(self):
        from tnd.kv_spec import NATIVE
        per_rank = [{"index_keys": True, "entries": True},
                    {"index_keys": False, "entries": True}]

        def fn(rank, ex):
            spec = _Spec({k: ("mxfp4" if v else NATIVE) for k, v in per_rank[rank].items()})
            return la.agree_lane_decisions(ex, spec, self._decisions(per_rank[rank]), "cpu")

        got = _run(2, fn)
        for spec, ds in got:
            assert [d.format for d in ds] == [NATIVE, "mxfp4"]
            assert spec.formats == {"index_keys": NATIVE, "entries": "mxfp4"}
        assert "(EP)" in got[0][1][0].why          # rank 0 says why it went native

    def test_different_cache_specs_stop_every_rank(self):
        def fn(rank, ex):
            return la.agree_lanes_compact(ex, [True] * (rank + 1), "cpu")

        for g in _run(2, fn):
            assert isinstance(g, RuntimeError) and "cache specs" in str(g)


# ---------------------------------------------------------------------------
# Item 4: the mHC route is rank-local compute (DeepSeek-V4 only)
# ---------------------------------------------------------------------------

def test_the_mhc_route_timing_touches_no_ep_exchange():
    """`tnd.kernels.v4_mhc_fused` times its routes on local tensors; nothing in it
    names the EP dispatcher or its ops. Two ranks may then pick different routes:
    that changes the numbers of their own rows, never an exchange."""
    path = os.path.join(_HERE, "..", "python", "tnd", "kernels", "v4_mhc_fused.py")
    tree = ast.parse(open(path).read())
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    mods = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
            for a in n.names} | {n.module or "" for n in ast.walk(tree)
                                 if isinstance(n, ast.ImportFrom)}
    for bad in ("_ep_ops", "_ep_runner", "ep_dispatch", "all_to_all_bytes", "_ep_dispatcher",
                "all_reduce", "tnd_ep"):
        assert bad not in names and not any(bad in m for m in mods), bad


# ---------------------------------------------------------------------------
# Item 5: the host-RAM tier on a node of several ranks
# ---------------------------------------------------------------------------

class TestHostTierShare:
    def test_n_ranks_on_one_node_each_take_one_nth_of_the_room(self):
        from tnd.kv_host_tier import host_reserve_bytes, resolve_host_tier_bytes
        mem = dict(mem_total=2000 * GIB, mem_available=1800 * GIB)
        alone = resolve_host_tier_bytes(None, **mem)
        assert alone == 1800 * GIB - host_reserve_bytes(2000 * GIB)
        assert resolve_host_tier_bytes(None, share=4, **mem) <= alone // 4
        # an explicit size is cut to the share too
        assert resolve_host_tier_bytes(1000, share=4, **mem) == alone // 4

    def test_ranks_count_only_the_ranks_on_their_own_node(self):
        keys = [(1, 2), (1, 2), (7, 8)]
        got = _run(3, lambda r, ex: la.ranks_on_this_node(ex, "cpu", key=keys[r]))
        assert got == [2, 2, 1]

    def test_every_rank_counts_even_with_its_tier_off_and_sizes_its_share(self, monkeypatch):
        from tnd import serve
        monkeypatch.setattr(la, "node_key", lambda: (5, 5))
        asked = [None, None]

        class Runner:
            kv_cache = None
            device = "cpu"

            def __init__(self, rank):
                self.rank = rank

            def enable_kv_host_tier(self, gib, min_pools=0.0, share=1, **kw):
                asked[self.rank] = (gib, share)
                return None

        args = [types.SimpleNamespace(kv_host_tier_gib="auto", prefix_caching=True,
                                      tensor_parallel_size=1, expert_parallel_size=2),
                types.SimpleNamespace(kv_host_tier_gib="0", prefix_caching=True,
                                      tensor_parallel_size=1, expert_parallel_size=2)]

        def fn(rank, ex):
            serve.attach_kv_host_tier(Runner(rank), args[rank], {}, exchange=ex)
            return True

        assert _run(2, fn) == [True, True]
        assert asked[0] == (None, 2) and asked[1] is None

    def test_the_flag_is_served_under_ep_and_refused_under_tp(self):
        from tnd import serve
        a = dict(prefix_caching=True, tensor_parallel_size=1)
        assert serve.kv_host_tier_request(
            types.SimpleNamespace(kv_host_tier_gib="auto", expert_parallel_size=4, **a)) is None
        with pytest.raises(SystemExit):
            serve.kv_host_tier_request(types.SimpleNamespace(
                kv_host_tier_gib="auto", prefix_caching=True, tensor_parallel_size=2,
                expert_parallel_size=1))


# ---------------------------------------------------------------------------
# --max-num-seqs under EP: the bucket list the convoy rounds T_group to
# ---------------------------------------------------------------------------

def test_the_group_takes_the_smallest_max_num_seqs():
    from tnd.serve import agree_ep_max_num_seqs
    caps = [128, 96, 128]
    got = _run(3, lambda r, ex: agree_ep_max_num_seqs(
        types.SimpleNamespace(device="cpu"), caps[r], exchange=ex))
    assert got == [96, 96, 96]


def test_without_peers_nothing_is_exchanged():
    assert la.load_exchange(None) is None
    assert la.load_exchange(types.SimpleNamespace(world_size=lambda: 1)) is None
    from tnd.serve import agree_ep_max_num_seqs
    assert agree_ep_max_num_seqs(types.SimpleNamespace(device="cpu"), 64) == 64
