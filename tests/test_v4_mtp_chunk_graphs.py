"""DeepSeek-V4 MTP: a later chunk replays a chunk graph that carries the MTP block
(phase C1 of the MTP chunk graphs).

TERMS. A *later chunk* is a prompt row that starts past position 0. A *chunk
graph* (`_ChunkGraphs`) records one later chunk of ``rows`` tokens in the form
`V4LayerStack.prefill_paged(p_dev=..., ctx_bucket=..., n_dev=...)`: the start
``p`` and the real row count ``n`` are 0-d device tensors, so one recording
serves any start and any shorter chunk (padded). Under MTP the recording also
runs the MTP block (`V4LayerStack._captured_chunk`, `_mtp_chunk_captured`) and
returns the draft; the runner stores it after the replay (`_replay_context_row`).

WHAT IS PROVEN ON THE CPU. The replay is stood in for by an eager run of the
same static buffers (`_StandIn`, as tests/test_v4_chunk_graphs_runner.py does).
Every case runs the same requests on two copies of the tiny MTP model (the
fixtures of tests/test_v4_mtp_prefill_graphs.py): one with chunk graphs, one
eager. Compared after each step: the logits of the rows the step returns (to
1e-4: the capture form reads tables ``ctx_bucket`` wide and the eager road
reads them as wide as the context, the tolerance of the existing chunk-graph
tests), the draft store and the reject flags exactly, and the window K/V of
every layer (the MTP block's included), every compressor ring, shadow and the
indexer arena (to 1e-4). The fused compressor feed is stood in for by its torch
twin (``_fused_feed``) in both arms where a case needs mid-block starts or
padded replays.

  * a full chunk at a block-aligned start, without the fused feed;
  * chunks that do not end the prompt and then one that does, starting
    mid-block, followed by verify steps that must give the same tokens;
  * a padded shorter chunk (n < rows);
  * ONE set of static buffers replayed at two starts and two real row counts,
    neither the representative start the capture runs at;
  * a row cut into two pieces (`_replay_context_row`): every piece writes the
    MTP block's cache; a piece that is not last is fed the real next token;
    only the last piece's draft is stored;
  * a later chunk beside a verify row (one `_forward_paged`, the verify row through `_pairs_into`);
  * the capture form with MTP makes no device-to-host read and no Python-scalar
    index-put; GRAPH_HITS records a replayed later chunk as a hit.

NOT HERE: a real capture (`MtpChunkGraphGpuTest`, GPU only, written not run).

    PYTHONPATH=python python tests/test_v4_mtp_chunk_graphs.py
"""
from __future__ import annotations

import contextlib
import copy
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

torch.set_grad_enabled(False)

import test_v4_mtp_prefill_graphs as G  # noqa: E402
from test_v4_chunk_graph_mode import _fused_feed  # noqa: E402
import tnd.models.deepseek_v4_runner as R  # noqa: E402

ROWS, C = 64, 256                   # 64-row graphs in the 256-token bucket (2 blocks)
ENV = {**G.ENV, **G.GEMV}


class _StandIn(R._ChunkGraphs):
    """`_ChunkGraphs` whose "graph" is an eager run of the static buffers."""

    def _capture(self, model, *at, **kw):
        """``at = (bucket, device, ...)``, as `_ChunkGraphs._capture` takes them."""
        key = self.key(at[0], kw.get("pad"))
        self._buf[key] = self._alloc(model, at[1])
        self._graphs[key] = None

    def _replay(self, model, key):
        C_ = key if isinstance(key, int) else key[0]
        R._PrefillGraphs._keep_outputs(self._buf[key], self._run(model, self._buf[key], C_))


def chunk_graphs(m, rows=ROWS):
    cg = _StandIn(rows, [C], G.COLS, torch.int32, G.BS, window=8)
    cg.capture_all(m)
    return cg


def pair(prefix, rows=ROWS):
    """``(eager, graphs)``: two warmed copies after ``prefix`` (a list of step
    rows); the second one with ``rows``-row chunk graphs captured."""
    base = G.mtp_model()
    G.warm(base)
    for step_rows in prefix:
        G.step(base, step_rows)
    eager, cand = copy.deepcopy(base), copy.deepcopy(base)
    cand._chunk_graphs = chunk_graphs(cand, rows=rows)
    return eager, cand


class LaterChunkGraphTest(unittest.TestCase):

    def setUp(self):
        p = mock.patch.dict(os.environ, ENV)
        p.start()
        self.addCleanup(p.stop)

    def _same(self, eager, cand, rows, verify=()):
        lg_e = G.step(eager, rows, verify)
        lg_c = G.step(cand, rows, verify)
        torch.testing.assert_close(lg_c, lg_e, rtol=G.TOL, atol=G.TOL)
        self.assertEqual(lg_c.argmax(-1).tolist(), lg_e.argmax(-1).tolist())
        self.assertEqual([], G.differences(G.state(cand), G.state(eager)))
        return lg_e

    def _verify_steps(self, eager, cand, at, n=3):
        """``n`` verify steps of request 0 from ``at = (token, position)``."""
        tok, p = at
        for _ in range(n):
            lg = self._same(eager, cand, [(0, [tok, 0], p)], verify=(0,))
            tok, p = int(lg[0].argmax()), p + 1   # follow the first row; the stores decide
        return tok

    def test_a_full_chunk_at_a_block_aligned_start(self):
        """Without the fused feed the capture form's torch feed takes block-aligned
        chunks only: a 128-row graph, the chunk [128, 256) (the request's two
        blocks are then full, so no verify step follows here)."""
        prompt = G.tokens(256, 1)
        eager, cand = pair([[(0, prompt[:128], 0)]], rows=128)
        self.assertFalse(cand._chunk_graphs.any_start)
        self._same(eager, cand, [(0, prompt[128:256], 128)])
        self.assertEqual(1, cand._chunk_graphs.replays)
        self.assertEqual([0], G.state(cand)["reject"][:1].tolist(), "reject flag cleared")

    def test_chunks_that_do_not_and_do_end_the_prompt(self):
        prompt = G.tokens(200, 2)
        with _fused_feed([]):
            eager, cand = pair([[(0, prompt[:72], 0)]])
            self.assertTrue(cand._chunk_graphs.any_start)
            self._same(eager, cand, [(0, prompt[72:136], 72)])          # mid-block, not the end
            lg = self._same(eager, cand, [(0, prompt[136:200], 136)])  # the prompt's end
            self.assertEqual(2, cand._chunk_graphs.replays)
            self._verify_steps(eager, cand, (int(lg[0].argmax()), 200))

    def test_a_padded_shorter_chunk(self):
        prompt = G.tokens(140, 3)
        with _fused_feed([]):
            eager, cand = pair([[(0, prompt[:100], 0)]])
            self.assertTrue(cand._chunk_graphs.padded)
            self._same(eager, cand, [(0, prompt[100:140], 100)])       # 40 of 64 rows real
            self.assertEqual(1, cand._chunk_graphs.replays)

    def test_one_recording_at_two_starts_and_two_row_counts(self):
        """The same static buffers replayed at starts 72 and 136 with 64 and then
        40 real rows; the capture's representative start is 192."""
        prompt = G.tokens(176, 4)
        with _fused_feed([]):
            eager, cand = pair([[(0, prompt[:72], 0)]])
            cg = cand._chunk_graphs
            buf = cg._buf[C]
            self._same(eager, cand, [(0, prompt[72:136], 72)])
            self._same(eager, cand, [(0, prompt[136:176], 136)])
            self.assertIs(buf, cg._buf[C], "one set of static buffers")
            self.assertEqual((136, 40), (int(buf["p"]), int(buf["n"])))
            self.assertNotIn(C - ROWS, (72, 136))
            self.assertEqual(2, cg.replays)

    def test_a_row_cut_in_two_pieces(self):
        """`_replay_context_row` with two 32-row pieces of a 64-row chunk equals the
        eager 64-row chunk: the first piece's last row is fed the real token 104,
        not a guess, so the MTP block's cache at position 103 is the eager one."""
        prompt = G.tokens(136, 5)
        with _fused_feed([]):
            base = G.mtp_model()
            G.warm(base)
            G.step(base, [(0, prompt[:72], 0)])
            eager, cand = copy.deepcopy(base), copy.deepcopy(base)
            cs = R._ChunkGraphSet([chunk_graphs(cand, rows=32)])
            lg_e = G.step(eager, [(0, prompt[72:136], 72)])
            ids = torch.tensor(prompt[72:136])
            sl = torch.tensor([G.slot_of(0, p) for p in range(72, 136)])
            bt = torch.tensor([G.blocks_of(0)], dtype=torch.int32)
            pieces = [((32, C), 32), ((32, C), 32)]
            with mock.patch.object(cand, "_spec_seed", wraps=cand._spec_seed) as seed:
                lg = cand._replay_context_row(cs, (0, 72, pieces), (ids, sl, [0, 64]),
                                              (bt, torch.tensor([0], dtype=torch.int32)))
        self.assertEqual(1, seed.call_count, "only the last piece's draft is stored")
        torch.testing.assert_close(lg, lg_e[0], rtol=G.TOL, atol=G.TOL)
        self.assertEqual([], G.differences(G.state(cand), G.state(eager)))

    def test_a_later_chunk_beside_a_verify_row(self):
        p0, p1 = G.tokens(40, 6), G.tokens(136, 7)
        with _fused_feed([]):
            eager, cand = pair([[(0, p0, 0)], [(1, p1[:72], 0)]])
            tok = int(G.step(copy.deepcopy(eager), [(0, [p0[-1]], 39)])[0].argmax())
            with mock.patch.object(R.V4ForCausalLM, "_pairs_into", autospec=True,
                                   side_effect=R.V4ForCausalLM._pairs_into) as fs:
                self._same(eager, cand, [(0, [tok, 0], 40), (1, p1[72:136], 72)], verify=(0,))
            self.assertEqual(2, fs.call_count)
            self.assertEqual(1, cand._chunk_graphs.replays)

    def test_graph_hits_record_a_replayed_later_chunk(self):
        prompt = G.tokens(256, 8)
        eager, cand = pair([[(0, prompt[:128], 0)]], rows=128)
        with mock.patch.object(R.GRAPH_HITS, "record") as rec:
            G.step(cand, [(0, prompt[128:256], 128)])
        self.assertIn(("later_chunk", True, 128), [c.args for c in rec.call_args_list])
        with mock.patch.object(R.GRAPH_HITS, "record") as rec:
            G.step(eager, [(0, prompt[128:256], 128)])
        self.assertIn(("later_chunk", False, 128, "no_recording"),
                      [c.args for c in rec.call_args_list])


class CaptureFormTest(unittest.TestCase):
    """The recorded call itself."""

    def setUp(self):
        for cm in (mock.patch.dict(os.environ, ENV), _fused_feed([])):
            cm.__enter__()
            self.addCleanup(cm.__exit__, None, None, None)

    def _after_prompt(self):
        m = G.mtp_model()
        G.warm(m)
        prompt = G.tokens(192, 9)
        G.step(m, [(0, prompt[:128], 0)])
        return m, prompt

    def _call(self, m, prompt, **kw):
        ids = torch.tensor([prompt[128:192]])
        sl = torch.tensor([G.slot_of(0, p) for p in range(128, 192)])
        return m.stack.prefill_paged(ids, m._win, torch.tensor(G.blocks_of(0), dtype=torch.int32),
                                     sl, comps=m._comps, start_pos=C - ROWS,
                                     p_dev=torch.tensor(128), ctx_bucket=C, **kw)

    def test_returns_the_draft_with_mtp_and_the_logits_without(self):
        m, prompt = self._after_prompt()
        a, b = copy.deepcopy(m), copy.deepcopy(m)
        plain = self._call(a, prompt)
        logits, draft = self._call(b, prompt, with_mtp=True, mtp_next=torch.tensor(-1))
        self.assertEqual((1, 1, G.VOCAB), tuple(plain.shape))
        self.assertTrue(torch.equal(plain, logits), "the main layers are unchanged")
        self.assertEqual((1,), tuple(draft.shape))

    def test_the_mtp_part_makes_no_host_read(self):
        """The new part of the recording, the MTP block from device start and row
        count (`_mtp_chunk_captured`), under the host-read and Python-scalar-write
        guards. The main layers' capture form has its own test
        (tests/test_v4_chunk_graph_mode.py); on the CPU the fused feed's torch twin
        reads the host, which the CUDA kernel does not."""
        from test_v4_cuda_graph_safety import forbid_host_reads, forbid_host_scalar_writes
        from tnd.models import deepseek_v4_attention as attn_mod
        real = attn_mod._sparse_attn_torch

        def unchecked(*a, check=True, **k):          # the CPU twin's bounds check only
            return real(*a, check=False, **k)
        m, prompt = self._after_prompt()
        st = m.stack
        rows = torch.randn(ROWS, 1, st.hc_mult, st.dim)
        ids = torch.tensor([prompt[128:192]])
        sl = torch.tensor([G.slot_of(0, p) for p in range(128, 168)] + [-1] * 24)
        where = (m._win, torch.tensor(G.blocks_of(0), dtype=torch.int32), sl,
                 torch.tensor(128), torch.tensor([39]))
        with mock.patch.object(attn_mod, "_sparse_attn_torch", unchecked),                 forbid_host_reads(), forbid_host_scalar_writes():
            draft = st._mtp_chunk_captured(rows, ids, torch.tensor([5]), where)
        self.assertEqual((1,), tuple(draft.shape))

    def test_the_static_buffers_carry_next_only_under_mtp(self):
        m, _ = self._after_prompt()
        cg = R._ChunkGraphs(ROWS, [C], G.COLS, torch.int32, G.BS, window=8)
        self.assertIn("next", cg._alloc(m, "cpu"))
        with mock.patch.object(R.V4ForCausalLM, "spec_active", False):
            self.assertNotIn("next", cg._alloc(m, "cpu"))
        self.assertEqual("prefill_side", R._prompt_side_family(m))


def _gpu_ready() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


@unittest.skipUnless(_gpu_ready(), "captures real CUDA graphs: needs CUDA + Triton")
class MtpChunkGraphGpuTest(unittest.TestCase):
    """Real chunk graphs under MTP on the tiny model in bf16: captured once,
    replayed at several starts and real row counts, each compared with the
    eager MTP later chunk on a copy of the model."""

    CASES = ((72, 64), (136, 40), (128, 64))         # (start, real rows)

    def setUp(self):
        p = mock.patch.dict(os.environ, {**ENV, "TND_V4_FEED_FUSED": "1"})
        p.start()
        self.addCleanup(p.stop)

    def test_replays_equal_the_eager_chunk(self):
        prompt = G.tokens(200, 10)
        base = G.mtp_model("cuda", torch.bfloat16)
        G.step(base, [(G.MAX_REQS - 1, G.tokens(3, 99), 0)], device="cuda")
        for start, n in self.CASES:
            self._case(base, prompt, start, n)

    def _case(self, base, prompt, start, n):
        """One capture and replay at ``start`` with ``n`` real rows, against the
        eager MTP later chunk on a copy of the same model."""
        eager, cand = copy.deepcopy(base), copy.deepcopy(base)
        for m in (eager, cand):
            G.step(m, [(0, prompt[:start], 0)], device="cuda")
            m._spec_reject.fill_(1)
        cg = R._ChunkGraphs(ROWS, [C], G.COLS, torch.int32, G.BS, window=8)
        cg.capture_all(cand)
        cand._chunk_graphs = cg
        # The first context row a model runs is forced eager, to measure its transient peak
        # (`reserve_check`, `peak_pending` in `_forward_paged`). Every case runs on a fresh
        # deep copy, so without this the compared row is that measurement and never replays
        # (found on a B300, 2026-11-13).
        cand._chunk_peak_logged = True
        self.assertIn("draft", cg._buf[C])
        rows = [(0, prompt[start:start + n], start)]
        lg_e = G.step(eager, rows, device="cuda")
        lg_c = G.step(cand, rows, device="cuda")
        torch.cuda.synchronize()
        self.assertEqual(1, cg.replays, f"start {start}: replayed")
        s_e, s_c = G.state(eager), G.state(cand)
        nan = [k for k, v in list(s_c.items()) + [("logits", lg_c)]
               if v.is_floating_point() and torch.isnan(v).any()]
        self.assertEqual([], nan, "NaN after the replay")
        torch.testing.assert_close(lg_c.float(), lg_e.float(), rtol=2e-2, atol=2e-2)
        self.assertEqual(s_e["draft"][:1].tolist(), s_c["draft"][:1].tolist(), f"{start}")
        self.assertEqual([0], s_c["reject"][:1].tolist())
        self.assertEqual([], G.differences({k: v.float() for k, v in s_c.items()},
                                           {k: v.float() for k, v in s_e.items()}, tol=2e-2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
