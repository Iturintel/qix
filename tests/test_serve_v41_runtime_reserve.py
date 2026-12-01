"""DeepSeek-V4.1's per-GPU budget holds back what the engine's start-up memory measurement holds
back: the prefill transient, the decode and chunk graph pools and the runtime's own memory
(`deepseek_v41_budget.runtime_reserve_bytes`, `serve._v41_runtime_reserve`).

Step 3 of the V4.1 auto max-num-seqs work. On 4x B200 (2026-10-26)
the budget with the KV sizer's flat 2.0 GB headroom predicted 960,943 KV token slots per rank and
the engine sized 677,120 (rank 0's server log).

    PYTHONPATH=python python3.11 -m pytest tests/test_serve_v41_runtime_reserve.py -v
"""
import argparse
import importlib.machinery
import json
import os
import sys
import types

import pytest

pytest.importorskip("torch")
serve = pytest.importorskip("tnd.serve")

from tnd.models.deepseek_v41 import V41Config  # noqa: E402
from tnd.models.deepseek_v41_budget import rank_budget, runtime_reserve_bytes  # noqa: E402

_FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "deepseek_v41",
                    "config.json")
_GIB, _MIB = 1 << 30, 1 << 20
_GRAPHS = "tnd.models.deepseek_v41_graphs"


def _cfg():
    with open(_FIX) as fh:
        return V41Config.from_dict(json.load(fh))


def _args(**kw):
    base = dict(max_num_batched_tokens=8192, max_prefill_tokens=2048)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("TND_MAX_PREFILL_TOKENS", "TND_V41_ONE_FORWARD"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def graphs(monkeypatch):
    """perf/v41-next's graph module, as far as the budget reads it (`deepseek_v41_graphs`)."""
    mod = types.ModuleType(_GRAPHS)
    mod.__spec__ = importlib.machinery.ModuleSpec(_GRAPHS, None)
    mod.state = dict(decode=True, chunk=True)
    mod.ctx_buckets = lambda: (4096, 8192, 16384, 32768)
    mod.graphs_on = lambda: mod.state["decode"]
    mod.chunk_graphs_on = lambda: mod.state["chunk"]
    mod.chunk_row_buckets = lambda: (512, 1024, 2048)
    mod.chunk_dec_buckets = lambda: (8, 32)
    monkeypatch.setitem(sys.modules, _GRAPHS, mod)
    return mod


class TestTheMeasuredLines:
    def test_the_prefill_line_is_the_probes(self):
        # "prefill reserve 2.96 GiB for 2048 rows (line 0.28 GiB + 1.215 MiB/row, off by <= 0.250 GiB)"
        r = runtime_reserve_bytes(2048)
        assert r["prefill"] == pytest.approx(2.96 * _GIB, rel=0.005)
        assert r["decode_graphs"] == r["chunk_graphs"] == 0

    def test_the_decode_pool_is_the_largest_graphs(self):
        # "decode graphs captured at load: 32 ... 1178 MB" at batch 128, context <= 32,768
        r = runtime_reserve_bytes(2048, decode_rows=128, decode_ctx=32768)
        assert r["decode_graphs"] == pytest.approx(1178e6, rel=1e-6)
        assert runtime_reserve_bytes(2048, decode_rows=64, decode_ctx=8192)["decode_graphs"] == \
            pytest.approx(1178e6 / 8, rel=1e-6)

    def test_a_chunk_graph_holds_its_chunks_prefill_and_its_decode_rows(self):
        # "chunk graphs captured at load: 24 ... 3114 MB" for 32 rows + a 2,048-token chunk
        r = runtime_reserve_bytes(2048, chunk_rows=2048, chunk_decode_rows=32, chunk_ctx=32768)
        assert r["chunk_graphs"] == pytest.approx(3114e6, rel=0.04)

    def test_the_budget_predicts_the_4xb200_pool(self):
        """The fit-check line said usable 174.5 GB at --max-num-batched-tokens 8192; the engine
        sized 5,290 blocks x 128 = 677,120 token slots."""
        r = runtime_reserve_bytes(2048, decode_rows=128, decode_ctx=32768, chunk_rows=2048,
                                  chunk_decode_rows=32, chunk_ctx=32768)
        b = rank_budget(_cfg(), 4, int(174.5e9), max_tokens=8192, reserve_bytes=r["total"])
        assert b.kv_tokens == pytest.approx(677_120, rel=0.01)
        old = rank_budget(_cfg(), 4, int(174.5e9), max_tokens=8192, reserve_bytes=2_000_000_000)
        assert old.kv_tokens > 1.4 * 677_120


class TestServeFlags:
    def test_a_tree_without_v41_graphs_holds_no_graph_pool(self, monkeypatch):
        monkeypatch.setitem(sys.modules, _GRAPHS, None)
        monkeypatch.setattr("importlib.util.find_spec", lambda name, *a: None)
        r = serve._v41_runtime_reserve(_args(), world=4, block_size=128, max_blocks_per_seq=256,
                                       rows=128)
        assert r["decode_graphs"] == r["chunk_graphs"] == 0
        assert r["prefill"] == runtime_reserve_bytes(2048)["prefill"]

    @pytest.mark.parametrize("given, env, want", [
        (2048, None, 2048),
        (None, None, 2048),        # auto-config gives V4.1 2,048 after the budget is read
        (None, "1024", 1024),      # an operator's TND_MAX_PREFILL_TOKENS
        (16384, None, 8192),       # never more than the step's token budget
        (0, None, 8192),           # 0: no prefill budget, the step's token budget bounds it
    ])
    def test_the_prompt_rows_are_the_probes(self, monkeypatch, graphs, given, env, want):
        if env is not None:
            monkeypatch.setenv("TND_MAX_PREFILL_TOKENS", env)
        r = serve._v41_runtime_reserve(_args(max_prefill_tokens=given), world=1, block_size=128,
                                       max_blocks_per_seq=256, rows=128)
        assert r["prefill"] == runtime_reserve_bytes(want)["prefill"]

    def test_decode_rows_round_up_to_their_batch_bucket(self, graphs):
        r = serve._v41_runtime_reserve(_args(), world=1, block_size=128, max_blocks_per_seq=256,
                                       rows=100)
        assert r["decode_graphs"] == runtime_reserve_bytes(
            2048, decode_rows=128, decode_ctx=32768)["decode_graphs"]

    def test_the_context_bucket_is_the_largest_one_sequence_reaches(self, graphs):
        r = serve._v41_runtime_reserve(_args(), world=1, block_size=128, max_blocks_per_seq=64,
                                       rows=128)   # 8,192-token sequences
        assert r["decode_graphs"] == runtime_reserve_bytes(
            2048, decode_rows=128, decode_ctx=8192)["decode_graphs"]

    def test_chunk_graphs_need_ep_and_the_one_forward(self, monkeypatch, graphs):
        kw = dict(block_size=128, max_blocks_per_seq=256, rows=128)
        assert serve._v41_runtime_reserve(_args(), world=4, **kw)["chunk_graphs"] == 0
        monkeypatch.setenv("TND_V41_ONE_FORWARD", "1")
        assert serve._v41_runtime_reserve(_args(), world=1, **kw)["chunk_graphs"] == 0
        on = serve._v41_runtime_reserve(_args(), world=4, **kw)
        assert on["chunk_graphs"] == runtime_reserve_bytes(
            2048, chunk_rows=2048, chunk_decode_rows=32, chunk_ctx=32768)["chunk_graphs"]

    def test_a_family_switched_off_holds_no_pool(self, monkeypatch, graphs):
        monkeypatch.setenv("TND_V41_ONE_FORWARD", "1")
        graphs.state.update(decode=False, chunk=False)
        r = serve._v41_runtime_reserve(_args(), world=4, block_size=128, max_blocks_per_seq=256,
                                       rows=128)
        assert r["decode_graphs"] == r["chunk_graphs"] == 0

    def test_the_fit_check_reads_the_same_reserve(self, monkeypatch, graphs):
        monkeypatch.setenv("TND_V41_ONE_FORWARD", "1")
        a = _args()
        want = serve._v41_runtime_reserve(a, world=4, block_size=128, max_blocks_per_seq=256,
                                          rows=128)["total"]
        b = serve._v41_rank_budget(_cfg(), a, world=4, usable_bytes=int(250e9), block_size=128,
                                   max_blocks_per_seq=256, rows=128, planes=0)
        assert b.reserve == want
