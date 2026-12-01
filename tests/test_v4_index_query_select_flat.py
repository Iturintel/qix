"""DEC-1 R1 and R2: fewer launches for the indexer query and the decode selection,
the same numbers. The CPU half; the Triton kernels are pinned on a GPU in
`tests/test_v4_index_query_select_flat_gpu.py`.

R1. `V4Indexer.decode_query(qr, f_tok, freqs_cis, positions)` takes ONE Triton
launch after ``wq_b`` (`index_query_rows`) where the fused prefill index runs
(`_fused_prefill_index_ok`), for the ~73 of the torch chain. Positions are read
per row from a device tensor at every call site -- decode (`positions`), chunk 2+
(``p_dev + arange``, never the capture's representative start) and ragged
(`RaggedStep.pos`). Pinned here:
  * the positions form equals the ``f_tok`` form on the CPU, row by row;
  * the kernel route is refused off CUDA and taken only under the gate;
  * with the route forced on and the kernel stood in for by the torch chain at
    the positions it is handed, the selecting decode step (eager and
    graph-safe), the captured chunk form and a ragged step give exactly what
    they give without it, and each call site hands over the right positions.

R2. On the gathered route that feeds the split attention kernel, the score
kernel writes `low_index_key` itself, ``topk`` keeps the tie rule, and one
launch (`select_flat_from_keys`) turns the top keys into the int32 flat ids the
kernel reads: no masks, sentinel, `selected_flat_ids`, ``where`` or cast.
Pinned here on the twin (`select_flat_ref`): ``torch.equal`` with
`select_blocks_decode` + `selected_flat_ids` + ``where`` + int32 on forced ties
at 0.0 and -0.0, +-inf scores, all-invalid rows, padding past ``n_comp``, lane
widths 2,048/4,096/8,192; the selecting decode step hands the split kernel
those ids; every other route still gets entry numbers.

Mutation checks: drop the -0.0 fold in `select_flat_ref` (dsa_index.py) ->
`test_twin_equals_the_old_chain` fails (row 1, mixed-sign zeros); drop the
``KEY_HI_POS_INF`` test -> the same test fails (row 0, +inf); pass ``p`` for
``p_off`` at the chunk call site (attention.py `_chunk_lists`) ->
`test_chunk_capture_form_reads_device_positions` fails.
"""
from __future__ import annotations

import copy
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

from tnd import dsa_index  # noqa: E402
from tnd.dsa_index import (select_blocks_decode, select_blocks_decode_gathered,  # noqa: E402
                           select_flat_ref)
from tnd.kernels import v4_index_prefill as qk  # noqa: E402
from tnd.kernels.v4_rotate import rotate_activation  # noqa: E402
from tnd.models import deepseek_v4_attention as attn_mod  # noqa: E402
from tnd.models import deepseek_v4_compressor as comp_mod  # noqa: E402
from tnd.models.deepseek_v4_attention import apply_rotary_emb  # noqa: E402
from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor  # noqa: E402
from tnd.models.deepseek_v4_quant import fp4_act_quant  # noqa: E402


def _freqs(n: int, rd: int, theta: float = 10000.0) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, rd, 2).float() / rd))
    t = torch.arange(n).float()
    return torch.polar(torch.ones(n, rd // 2), torch.outer(t, inv)).to(torch.complex64)


def _indexer(seed=0):
    torch.manual_seed(seed)
    ix = comp_mod.V4Indexer(dim=64, q_lora_rank=32, index_n_heads=4, index_head_dim=32,
                            rope_head_dim=16, index_topk=2, ratio=4, dense_fp8=False)
    for p in ix.parameters():
        p.data.normal_(0, 0.2)
    return ix


class _ForcedRoute:
    """The R1 route forced on, `index_query_rows` stood in for by the torch chain
    at the positions it is handed (what the kernel computes, bit for bit, on a
    GPU). Records every ``positions`` tensor."""

    def __init__(self):
        self.seen = []

    def _rows(self, q_raw, freqs_cis, positions, n_heads, head_dim, rope_dim, fp4_block=32):
        self.seen.append(positions.clone())
        q = q_raw.reshape(q_raw.shape[0], 1, n_heads, head_dim)
        f = freqs_cis[positions].unsqueeze(1)
        q = torch.cat([q[..., :-rope_dim], apply_rotary_emb(q[..., -rope_dim:], f)], dim=-1)
        return fp4_act_quant(rotate_activation(q), fp4_block)[:, 0]

    def __enter__(self):
        real = comp_mod.V4Indexer.decode_query

        def decode_query(ix, *a, **k):                 # the gate open for decode_query only:
            with mock.patch.object(comp_mod, "_fused_prefill_index_ok", lambda x: True):
                return real(ix, *a, **k)               # a prefill keeps its own route
        self._p = [mock.patch.object(comp_mod.V4Indexer, "decode_query", decode_query),
                   mock.patch.object(qk, "index_query_rows", self._rows)]
        for p in self._p:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._p):
            p.stop()


class QueryRouteTest(unittest.TestCase):

    def test_positions_form_equals_the_f_tok_chain_row_by_row(self):
        ix = _indexer()
        freqs = _freqs(40000, 16)
        qr = torch.randn(6, 1, 32)
        pos = torch.tensor([0, 7, 2051, 13, 32767, 39999])          # per row, unsorted
        with torch.no_grad():
            got = ix.decode_query(qr, None, freqs, pos)
            want = ix.decode_query(qr, freqs[pos].unsqueeze(1))
            self.assertTrue(torch.equal(got, want))
            for i, p in enumerate(pos.tolist()):
                one = ix.decode_query(qr[i:i + 1], freqs[p:p + 1].unsqueeze(1))
                self.assertTrue(torch.equal(got[i:i + 1], one), f"row {i} at {p}")

    def test_rows_kernel_is_refused_off_cuda(self):
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            qk.index_query_rows(torch.zeros(2, 128, dtype=torch.bfloat16), _freqs(8, 16),
                                torch.zeros(2, dtype=torch.long), 4, 32, 16)

    def test_route_only_under_the_gate(self):
        ix = _indexer()
        freqs, qr, pos = _freqs(64, 16), torch.randn(3, 1, 32), torch.tensor([1, 5, 9])
        with torch.no_grad():
            with _ForcedRoute() as r:
                on = ix.decode_query(qr, None, freqs, pos)
                ix.decode_query(qr, freqs[pos].unsqueeze(1))        # no positions: the chain
            self.assertEqual(1, len(r.seen))
            self.assertTrue(torch.equal(r.seen[0], pos))
            with mock.patch.object(qk, "index_query_rows", side_effect=AssertionError("taken")):
                off = ix.decode_query(qr, None, freqs, pos)         # CPU: gate closed
        self.assertTrue(torch.equal(on, off))


class CallSiteTest(unittest.TestCase):
    """Every call site, the route forced on: the same output, the right positions."""

    def test_selecting_decode_step(self):
        from test_v4_select_graphs import GraphSafeSelectingStepTest, lane_width
        rig = GraphSafeSelectingStepTest("run_both")
        seqs = [(300, [1, 2, 3]), (44, [4])]
        rig.setUp()
        _, safe0, eager0 = rig.run_both(seqs, kmax=lane_width(384))
        with _ForcedRoute() as r:
            _, safe1, eager1 = rig.run_both(seqs, kmax=lane_width(384))
        self.assertTrue(torch.equal(safe0, safe1))
        self.assertTrue(torch.equal(eager0, eager1))
        self.assertGreater(len(r.seen), 0, "the route ran")
        for p in r.seen:
            self.assertEqual([300, 44], p.tolist())

    def test_chunk_capture_form_reads_device_positions(self):
        import test_v4_chunk_graph_mode as cg
        torch.manual_seed(3)
        toks = torch.randint(0, cg.road.VOCAB, (cg.N,)).tolist()
        a, b, c = cg._first_chunk(toks), cg._first_chunk(toks), cg._first_chunk(toks)
        plain = cg._captured_second(c, toks)
        with _ForcedRoute() as r:
            want = cg._eager_second(a, toks)
            got = cg._captured_second(b, toks, representative=128)
        self.assertGreater(len(r.seen), 0, "the route ran")
        for p in r.seen:
            self.assertEqual(list(range(256, cg.N)), p.tolist(), "the capture's start leaked in")
        self.assertTrue(torch.equal(got, plain))
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)

    def test_ragged_step(self):
        import test_v4_ragged_forward as rf
        history, rows = rf.MIXES["chunk_and_decodes"]
        m = rf.road._model()
        for h in history:
            rf._step(m, h, rf.OFF)
        a, b = copy.deepcopy(m), copy.deepcopy(m)
        want, last = rf._step(a, rows, rf.ON)
        with _ForcedRoute() as r:
            got, _ = rf._step(b, rows, rf.ON)
        self.assertTrue(torch.equal(got[last], want[last]))          # the rows it samples
        for k, x in rf._arenas(a).items():
            self.assertTrue(torch.equal(x, rf._arenas(b)[k]), k)
        self.assertGreater(len(r.seen), 0, "the route ran")
        flat = [p for _, lo, hi in rows for p in range(lo, hi)]
        for p in r.seen:
            self.assertEqual(flat, p.tolist())


def _old_flat_from(sel, bt, ratio, block_size, epb):
    """Today's chain after the selection: `selected_flat_ids`, the where, the cast."""
    geom = SimpleNamespace(ratio=ratio, block_size=block_size, entries_per_block=epb)
    ids, ok = V4PagedCompressor.selected_flat_ids(geom, bt, sel)
    return torch.where(ok, ids, torch.full_like(ids, -1)).to(torch.int32)


def _old_flat(score, valid, k, *flat_of):
    return _old_flat_from(select_blocks_decode(score, valid, k), *flat_of)


class SelectFlatTest(unittest.TestCase):
    RATIO, BLOCK, EPB, K = 4, 256, 64, 512

    def _case(self, Kc, seed):
        g = torch.Generator().manual_seed(seed)
        B = 5
        score = torch.randn(B, Kc, generator=g)
        n = torch.tensor([Kc, Kc, 700, 0, 300])                    # row 4: fewer than k
        valid = torch.arange(Kc).view(1, -1) < n.view(-1, 1)
        score[0, 5] = float("inf")                                 # isinf -> -1, picked first
        score[0, 9] = float("-inf")
        # row 1: 100 positive scores, then mixed-sign zeros; k cuts into the zeros
        score[1, 100:] = torch.where(torch.rand(Kc - 100, generator=g) < 0.5, 0.0, -0.0)
        score[1, :100] = torch.rand(100, generator=g) + 0.1
        score[2, 50:60] = 0.0                                      # ties inside the valid prefix
        score[2, 60:70] = -0.0
        cols = (Kc * self.RATIO) // self.BLOCK
        bt = torch.randint(0, 10_000, (B, cols), generator=g, dtype=torch.int32)
        return score, valid, bt

    def test_twin_equals_the_old_chain(self):
        for Kc in (2048, 4096, 8192):
            score, valid, bt = self._case(Kc, Kc)
            args = (bt, self.RATIO, self.BLOCK, self.EPB)
            want = _old_flat(score, valid, self.K, *args)
            got = select_flat_ref(score, valid, self.K, *args)
            self.assertEqual(torch.int32, got.dtype)
            self.assertTrue(torch.equal(got, want), f"Kc={Kc}")
            self.assertEqual(-1, int(got[0, 0]), "+inf is the sentinel, as isinf says")
            self.assertTrue((got[3] == -1).all(), "an all-invalid row")
            self.assertTrue((got[4, 300:] == -1).all() and (got[4, :300] >= 0).all())

    def test_gathered_flat_of_equals_the_old_chain(self):
        from test_v4_index_kernels import _rig
        q, hw, arena, ids, valid = _rig(Kc=64)
        bt = torch.randint(0, 50, (5, 1), dtype=torch.int32)
        args = (bt, self.RATIO, self.BLOCK, self.EPB)
        want = _old_flat_from(select_blocks_decode_gathered(q, arena, ids, valid, hw, 3), *args)
        for cap in (1 << 28, 1):                                   # whole and chunked over B
            got = select_blocks_decode_gathered(q, arena, ids, valid, hw, 3,
                                                max_score_elems=cap, flat_of=args)
            self.assertTrue(torch.equal(got, want), f"max_score_elems={cap}")

    def test_split_route_gets_flat_ids_every_other_route_entry_numbers(self):
        from test_v4_select_graphs import GraphSafeSelectingStepTest, lane_width
        from tnd.kernels import v4_sparse_attn_split as split
        real_sel, real_attn = dsa_index.select_blocks_decode_gathered, split.sparse_attn_2src
        calls, handed = [], []

        def sel_spy(*a, **k):
            out = real_sel(*a, **k)
            fo = k.get("flat_of")
            calls.append(fo is not None)
            if fo is not None:
                want = _old_flat_from(real_sel(*a, **{**k, "flat_of": None}), *fo)
                self.assertTrue(torch.equal(out, want), "flat ids differ from today's chain")
            return out

        def attn_spy(q, tab1, idx1, tab2, idx2, *a, **k):
            handed.append(idx2)
            return real_attn(q, tab1, idx1, tab2, idx2, *a, **k)
        rig = GraphSafeSelectingStepTest("run_both")
        rig.setUp()
        with mock.patch.object(dsa_index, "select_blocks_decode_gathered", sel_spy), \
                mock.patch.object(split, "sparse_attn_2src", attn_spy):
            rig.run_both([(300, [1, 2, 3]), (44, [4])], kmax=lane_width(384))   # torch route
            self.assertTrue(calls and not any(calls), "the torch attention route got flat ids")
            calls.clear()
            with mock.patch.object(attn_mod, "use_split_kernel", lambda t: True):
                rig.run_both([(300, [1, 2, 3]), (44, [4])], kmax=lane_width(384))
        self.assertTrue(calls and all(calls), "the split route did not take flat ids")
        self.assertTrue(any(i is not None and i.dtype == torch.int32 for i in handed))
        # #872's TND_V4_SELECT_FUSED=0 sends the split route back to entry numbers
        calls.clear()
        with mock.patch.object(dsa_index, "select_blocks_decode_gathered", sel_spy), \
                mock.patch.object(attn_mod, "use_split_kernel", lambda t: True), \
                mock.patch.dict(os.environ, {"TND_V4_SELECT_FUSED": "0"}):
            rig.run_both([(300, [1, 2, 3]), (44, [4])], kmax=lane_width(384))
        self.assertTrue(calls and not any(calls), "TND_V4_SELECT_FUSED=0 kept the key route")



if __name__ == "__main__":
    unittest.main()
