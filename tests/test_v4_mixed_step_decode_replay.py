"""The decode rows of a MIXED step replay a selecting decode graph (CPU).

A mixed step carries prefill rows (a prompt, or chunk 2+ of a long prompt) and
1-token decode rows in one forward (`V4ForCausalLM._forward_paged`). Until
the V4 step-level fixes (P1a) the decode rows ran
`_decode_paged(max_seq_len=0)` eagerly: with no context bound the step reads
its entry count from the device (a host sync behind the prefill chunk), then
launches the whole 43-layer decode forward kernel by kernel. On 4xB300
(one benchmark run, EP4) the EP path's copy of these rows ran the
same eager call in all 350 prefill-bearing steps, 156.9 ms each. A server on
one GPU runs these rows in `_forward_paged`, the path tested here.

Now they take the route a pure decode step takes (`_decode_rows`, shared with
`_decode_step`): with the runner's `max_seq_len` (a host int that bounds every
row of the batch) they replay a `_SelectGraphs` graph when the context fits a
selecting bucket and the batch fits a batch bucket.

Pinned here, on the toy V4 (fp32, CSA ratio 4, index_topk 2, so
`graph_ctx_limit` is 11 tokens; block 128):

* one chunk-2+ row plus three decode rows past the limit replay one graph, and
  the queued fault copy follows the replay;
* the decode rows' logits equal the eager step's, and the chunk row's logits
  are untouched;
* the decode rows make no device->host read;
* a step that passes no `max_seq_len` to its 1-token rows (`_forward_paged`
  beside MTP rows of two positions) keeps the eager step it had.

The bank's CUDA steps (warm-up stream, capture, replay) are eager runs of the
same static buffers, as in `tests/test_v4_select_graphs_ep.py`.
"""
from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

from test_v4_cuda_graph_safety import _Cache, forbid_host_reads, stacked_model  # noqa: E402
from test_v4_decode_indexer import BS  # noqa: E402
from tnd.models import deepseek_v4_runner as runner_mod  # noqa: E402

# Three decode sequences (blocks 1-3) and one prompt in chunks (block 4).
DECODE_LENS = [44, 30, 20]          # tokens already in the arenas; all past the limit
CHUNK_START, CHUNK_LEN = 16, 16     # chunk 2 of the prompt: positions 16..31
SELECT_ENV = {"TND_V4_SELECT_GRAPHS": "1", "TND_V4_SELECT_GRAPH_CTX": "64"}


class _CpuBank(runner_mod._SelectGraphs):
    """`_SelectGraphs` with eager stand-ins for its CUDA steps."""

    def can_replay(self, ids):
        return True

    def _warm(self, model, buf, kmax, warm=0):
        for _ in range(1 if warm else 2):
            model._decode_paged(buf["ids"], buf["pos"], buf["sl"], buf["bt"], 0,
                                select_kmax=kmax)

    def _record(self, model, key, buf, kmax):
        self._graphs[key] = None

    def _replay(self, model, key):
        buf = self._buf[key]
        buf["out"] = model._decode_paged(buf["ids"], buf["pos"], buf["sl"], buf["bt"], 0,
                                         select_kmax=key[1])


def _slot(block, p):
    return block * BS + p % BS


def _prefill(m, tokens, block):
    n = len(tokens)
    with torch.no_grad():
        m(torch.tensor(tokens), torch.arange(n), kv_cache=_Cache(),
          slot_mapping=torch.tensor([_slot(block, p) for p in range(n)]),
          block_table=torch.tensor([[block]]), query_start_loc=torch.tensor([0, n]),
          num_prefills=1)


class MixedStepDecodeReplayTest(unittest.TestCase):

    def setUp(self):
        # This test drives the per-kind route (prompts / context rows / decode rows
        # as separate calls); P6's ragged route is default ON since 2026-10-13.
        _p = mock.patch.dict(os.environ, {"TND_V4_RAGGED": "0"})
        _p.start()
        self.addCleanup(_p.stop)
        torch.manual_seed(7)
        self.toks = torch.randint(0, 64, (200,)).tolist()

    def _model(self, bank: bool):
        """A model with the three decode sequences and the prompt's first chunk
        in its arenas; with ``bank`` it carries a CPU selecting-graph bank."""
        m = stacked_model()
        for i, n in enumerate(DECODE_LENS):
            _prefill(m, self.toks[i * 40:i * 40 + n], block=1 + i)
        _prefill(m, self.toks[160:160 + CHUNK_START], block=4)
        m.queued = []
        # pinned host memory needs a CUDA build; count the queued copies instead
        m._queue_select_faults = lambda: m.queued.append(1)
        m._select_graphs = _CpuBank([1, 2, 4]) if bank else None
        return m

    def _mixed_step(self, m, max_seq_len):
        """Decode rows first (as `BatchAssembler` orders them), then the chunk."""
        ids = [self.toks[i * 40 + n] for i, n in enumerate(DECODE_LENS)]
        pos = list(DECODE_LENS)
        slots = [_slot(1 + i, p) for i, p in enumerate(pos)]
        chunk = range(CHUNK_START, CHUNK_START + CHUNK_LEN)
        ids += self.toks[160 + CHUNK_START:160 + CHUNK_START + CHUNK_LEN]
        pos += list(chunk)
        slots += [_slot(4, p) for p in chunk]
        nd = len(DECODE_LENS)
        with torch.no_grad():
            return m(torch.tensor(ids), torch.tensor(pos), kv_cache=_Cache(),
                     slot_mapping=torch.tensor(slots),
                     block_table=torch.tensor([[1], [2], [3], [4]]),
                     query_start_loc=torch.tensor([0, 1, 2, 3, 3 + CHUNK_LEN]),
                     num_decodes=nd, num_prefills=1, max_seq_len=max_seq_len)

    def _max_seq_len(self):
        return max(max(DECODE_LENS) + 1, CHUNK_START + CHUNK_LEN)

    def test_the_decode_rows_replay_one_selecting_graph(self):
        nd = len(DECODE_LENS)
        with mock.patch.dict(os.environ, SELECT_ENV):
            a, b = self._model(bank=True), self._model(bank=False)
            self.assertGreater(min(DECODE_LENS) + 1, a.graph_ctx_limit,
                               "every decode row must select")
            got = self._mixed_step(a, self._max_seq_len())
            want = self._mixed_step(b, self._max_seq_len())
        self.assertEqual(1, a._select_graphs.replays, "the decode rows ran eagerly")
        self.assertEqual([1], a.queued, "the replay must queue its fault counters")
        self.assertTrue(torch.equal(got[:nd].argmax(-1), want[:nd].argmax(-1)))
        rel = (got[:nd] - want[:nd]).norm() / want[:nd].norm()
        self.assertLess(float(rel), 1e-4, f"rel-L2 {float(rel):.2e}")
        torch.testing.assert_close(got[-1], want[-1], rtol=0, atol=0,
                                   msg="the chunk row's sampled logits changed")

    def test_the_decode_rows_make_no_host_read(self):
        with mock.patch.dict(os.environ, SELECT_ENV):
            a = self._model(bank=True)
            real = a._decode_paged

            def guarded(*args, **kw):
                with forbid_host_reads():
                    return real(*args, **kw)
            a._decode_paged = guarded
            self._mixed_step(a, self._max_seq_len())
        self.assertEqual(1, a._select_graphs.replays)

    def test_no_max_seq_len_keeps_the_eager_step(self):
        """`_forward_paged` beside MTP rows of two positions runs its 1-token rows without a
        bound. The rows then decide selection from the plan, as before."""
        with mock.patch.dict(os.environ, SELECT_ENV):
            a = self._model(bank=True)
            calls = []
            real = a._decode_paged

            def spy(*args, **kw):
                calls.append(args[4] if len(args) > 4 else kw.get("max_seq_len"))
                return real(*args, **kw)
            a._decode_paged = spy
            self._mixed_step(a, 0)
        self.assertEqual(0, a._select_graphs.replays)
        self.assertEqual([0], calls)


if __name__ == "__main__":
    unittest.main()
