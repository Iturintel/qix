"""Which stream each half of the L1-C overlap split runs on (CPU).

`ModelRunner._forward_overlap` runs a mixed step's decode half and prefill half at
the same time on two CUDA streams. PyTorch's caching allocator keeps one pool per
stream, and the prefill half holds the step's large transient, the same transient
every prompt-only or merged step allocates on the main stream. So by default
(`model_runner.overlap_prefill_on_main`) the prefill half runs on the main stream
and the decode half on a decode stream; ``TND_OVERLAP_PREFILL_MAIN=0`` restores
the old placement (phase 1).

The real `_forward_overlap` is driven with both halves stubbed, as in
`tests/test_overlap_enqueue_order.py`; a fake `torch.cuda.stream` records which
stream is current when each half is enqueued.

Run: ``python -m pytest tests/test_overlap_stream_placement.py -q``
"""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))


class _Fake:
    def cpu(self):
        return self

    def numpy(self):
        return np.zeros(0, dtype="int32")

    def astype(self, *_a, **_k):
        return np.zeros(0, dtype="int32")


def _run(env: dict, pf_graph: bool = False, decode_first: bool = True,
         materialize: bool = False, log: list | None = None):
    """Run `_forward_overlap` once; return (stream per half, main stream, runner stub).

    ``pf_graph``: one fresh greedy prompt row and a prefill graph runner stub, so the
    prefill half replays the captured prefill graph. ``log`` collects, in order, every
    cross-stream wait (``("wait", waiter, waited_on)``) and each half's enqueue
    (``("decode", stream)``, ``("pf_graph", stream)``, ``("prefill", stream)``)."""
    from tnd import model_runner as MR

    stack: list = []
    log = [] if log is None else log
    main = mock.MagicMock(name="main")
    main.wait_stream.side_effect = lambda other: log.append(("wait", main, other))
    made = []

    class _Ctx:
        def __init__(self, s):
            self.s = s

        def __enter__(self):
            stack.append(self.s)

        def __exit__(self, *a):
            stack.pop()

    def new_stream(device=None, priority=0):
        s = mock.MagicMock(name=f"stream{len(made)}")
        s.priority = priority
        s.wait_stream.side_effect = lambda other, s=s: log.append(("wait", s, other))
        made.append(s)
        return s

    fake_torch = mock.MagicMock()
    fake_torch.cuda.Stream.side_effect = new_stream
    fake_torch.cuda.current_stream.return_value = main
    fake_torch.cuda.stream.side_effect = _Ctx
    fake_torch.cat.return_value = _Fake()

    on = {}
    model = types.SimpleNamespace()

    def forward_impl(batch, sampling_params, oti, materialize=True):
        kind = "decode" if int(batch.get("num_prefills", 0)) == 0 else "prefill"
        on[kind] = stack[-1] if stack else main
        log.append((kind, on[kind]))
        if kind == "prefill":
            # what V4's `_replay_alone` waits on before a captured prefill-side replay
            on["join"] = getattr(model, "_decode_join", None)
        return {"req_ids": [], "req_indices": [], "tokens": _Fake(), "finished": _Fake()}

    self = types.SimpleNamespace(
        device="cuda:0", _prefill_stream=None, _decode_stream=None,
        _overlap_decode_priority=False, _overlap_decode_first=decode_first,
        _prefill_graph_runner=None, _ovl_prof=False,
        _ovl_stats={"n": 0, "pf_enq": 0.0, "dec_enq": 0.0, "sync": 0.0, "pf_graph_hits": 0},
        _forward_impl=forward_impl, _tp_skip=0, _tp_count=0, _tp_step=0, _tp=None,
        _step_plan=None, model=model,
        # the join of the two halves (`_join_unmaterialised`, perf/mtp's split with verify rows)
        _join_unmaterialised=MR.GenerationModelRunner._join_unmaterialised)
    self._batch_slice_decode_only = (
        lambda b: MR.GenerationModelRunner._batch_slice_decode_only(self, b))
    self._batch_slice_prefill_only = (
        lambda b: MR.GenerationModelRunner._batch_slice_prefill_only(self, b))
    if pf_graph:
        def pf_run(**_kw):
            log.append(("pf_graph", stack[-1] if stack else main))
            return _Fake(), _Fake()
        self._prefill_graph_runner = types.SimpleNamespace(
            buckets=(128, 256, 512, 1024, 2048), run=pf_run, refusal=lambda n, t: None)
        # four decode rows and ONE fresh prompt of 10 tokens: the prefill graph's gate
        nd, npf, nt = 4, 1, 14
        seq_lens = np.array([10, 10, 10, 10, 10], np.int32)
        qsl = np.array([0, 1, 2, 3, 4, 14], np.int32)
    else:
        nd, npf, nt = 4, 2, 24
        seq_lens = np.full(nd + npf, 10, np.int32)
        qsl = np.array([0, 1, 2, 3, 4, 14, 24], np.int32)
    batch = {
        "num_decodes": nd, "num_reqs": nd + npf, "num_tokens": nt, "num_prefills": npf,
        "token_ids": np.zeros(nt, np.int32), "positions": np.zeros(nt, np.int32),
        "slot_mapping": np.zeros(nt, np.int32),
        "block_table": np.zeros((nd + npf, 4), np.int32),
        "seq_lens": seq_lens,
        "query_start_loc": qsl,
        "req_ids": np.arange(nd + npf, dtype=np.uint64),
        "req_indices": np.arange(nd + npf, dtype=np.int32), "max_seq_len": 10,
    }
    with mock.patch.object(MR, "torch", fake_torch), mock.patch.dict(os.environ, env):
        MR.GenerationModelRunner._forward_overlap(
            self, batch, types.SimpleNamespace(temperature=0.0, ignore_eos=False), None,
            materialize=materialize)
    return on, main, self


class OverlapStreamPlacement(unittest.TestCase):

    def test_prefill_half_on_the_main_stream_by_default(self):
        on, main, r = _run({"TND_OVERLAP_PREFILL_MAIN": "1"})
        self.assertIs(on["prefill"], main)
        self.assertIsNotNone(r._decode_stream)
        self.assertIs(on["decode"], r._decode_stream)
        self.assertIsNone(r._prefill_stream)          # no side stream made for prefill
        # the decode stream forks from the main stream and joins it before the cat
        r._decode_stream.wait_stream.assert_called_with(main)
        main.wait_stream.assert_any_call(r._decode_stream)
        # a captured prefill-side replay waits for the stream the decode graph replayed on:
        # without that wait two graphs replay at once (the 2026-11-16 crash, reproduced in
        # §3.2)
        self.assertIs(on["join"], r._decode_stream)

    def test_flag_off_restores_prefill_on_the_side_stream(self):
        on, main, r = _run({"TND_OVERLAP_PREFILL_MAIN": "0"})
        self.assertIs(on["decode"], main)
        self.assertIsNotNone(r._prefill_stream)
        self.assertIs(on["prefill"], r._prefill_stream)
        self.assertIsNone(r._decode_stream)
        main.wait_stream.assert_any_call(r._prefill_stream)
        self.assertIs(on["join"], main)


class PrefillGraphJoinsDecodeStream(unittest.TestCase):
    """with the prefill half on the main stream and the decode half on the
    decode stream, a captured prefill graph and the decode graph must not replay at the
    same time (STREAM CHOICE in `_forward_overlap`). An eager prefill half keeps
    overlapping the decode half."""

    def _ordered(self, decode_first, materialize):
        log: list = []
        on, main, r = _run({"TND_OVERLAP_PREFILL_MAIN": "1"}, pf_graph=True,
                           decode_first=decode_first, materialize=materialize, log=log)
        dec = r._decode_stream
        self.assertIsNotNone(dec)
        self.assertIn(("pf_graph", main), log)          # the graph replays on the main stream
        self.assertIs(on["decode"], dec)
        i_pf = log.index(("pf_graph", main))
        i_dec = log.index(("decode", dec))
        if decode_first:
            # the main stream joins the decode stream after the decode half, before the graph
            self.assertLess(i_dec, i_pf)
            waits = [k for k in range(i_dec, i_pf) if log[k] == ("wait", main, dec)]
            self.assertTrue(waits, log)
        else:
            # the decode stream joins the main stream after the graph, before the decode half
            self.assertLess(i_pf, i_dec)
            waits = [k for k in range(i_pf, i_dec) if log[k] == ("wait", dec, main)]
            self.assertTrue(waits, log)
        # the join before the sampled tokens are read is unchanged
        self.assertEqual(log[-1], ("wait", main, dec))

    def test_decode_first_async(self):
        self._ordered(decode_first=True, materialize=False)

    def test_decode_first_materialised(self):
        self._ordered(decode_first=True, materialize=True)

    def test_prefill_first_async(self):
        self._ordered(decode_first=False, materialize=False)

    def test_prefill_first_materialised(self):
        self._ordered(decode_first=False, materialize=True)

    def test_eager_prefill_half_still_overlaps(self):
        log: list = []
        on, main, r = _run({"TND_OVERLAP_PREFILL_MAIN": "1"}, log=log)
        dec = r._decode_stream
        i_dec = log.index(("decode", dec))
        i_pf = log.index(("prefill", main))
        # no wait between the two halves: only the fork before and the join after
        self.assertNotIn(("wait", main, dec), log[i_dec:i_pf])
        self.assertEqual(log[:1], [("wait", dec, main)])
        self.assertEqual(log[-1], ("wait", main, dec))

    def test_prefill_graph_on_the_side_placement_is_unchanged(self):
        # TND_OVERLAP_PREFILL_MAIN=0: no decode stream, both halves on the main stream
        log: list = []
        on, main, r = _run({"TND_OVERLAP_PREFILL_MAIN": "0"}, pf_graph=True, log=log)
        self.assertIsNone(r._decode_stream)
        self.assertIn(("pf_graph", main), log)
        self.assertIs(on["decode"], main)


if __name__ == "__main__":
    unittest.main()
