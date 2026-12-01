"""FlashInferPrefillRunner's sink mode (G3b). CPU only, no GPU, no flashinfer.

gpt-oss needs an attention sink on prefill and decode, and a 128-token window on half its
layers. FlashInfer v0.6.13 (the version CMakeLists.txt pins) ships both in one wrapper:
``BatchAttentionWithAttentionSinkWrapper``, a subclass of the ``BatchPrefillWithPagedKVCacheWrapper``
this runner already wraps, FA3 on sm_90a (FlashInfer's own tests/attention/test_attention_sink.py).
So the sink path is one constructor flag on the existing runner, not a new kernel.

This file checks the WIRING against a recording fake ``flashinfer`` module: which wrapper is
built and with what, what plan() and run() receive, and every refusal. It cannot check numerics;
that needs an H100/H200 run (autobench).
"""
from __future__ import annotations

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch  # noqa: E402

import tnd.flashinfer_attention as fa  # noqa: E402


class _Recorder:
    kind = "?"

    def __init__(self, workspace, **kw):
        self.ctor = kw
        self.plans: list[tuple[tuple, dict]] = []
        self.runs: list[tuple[tuple, dict]] = []

    def plan(self, *args, **kw):
        self.plans.append((args, kw))

    def run(self, *args, **kw):
        self.runs.append((args, kw))
        return args[0]


def _fake_flashinfer(with_sink_class: bool = True) -> types.ModuleType:
    mod = types.ModuleType("flashinfer")

    class Prefill(_Recorder):
        kind = "prefill"

    mod.BatchPrefillWithPagedKVCacheWrapper = Prefill

    class Decode(_Recorder):
        kind = "decode"

        def run(self, *args, **kw):
            self.runs.append((args, kw))
            q = args[0]
            if kw.get("return_lse"):
                # a fixed, row- and head-dependent base-2 lse the test can recompute
                lse = torch.arange(q.shape[0] * q.shape[1], dtype=torch.float32).view(
                    q.shape[0], q.shape[1]) / 4.0
                return q, lse
            return q

    mod.BatchDecodeWithPagedKVCacheWrapper = Decode
    if with_sink_class:
        class Sink(_Recorder):
            kind = "sink"

        mod.BatchAttentionWithAttentionSinkWrapper = Sink
    return mod


class _KVCache:
    """`cache[layer, 0/1]` is the per-layer K / V view the runner slices."""

    def __init__(self, layers=2, blocks=8, kv_heads=2, page=16, head_dim=64):
        self.cache = torch.zeros(layers, 2, blocks, kv_heads, page, head_dim,
                                 dtype=torch.bfloat16)


class _FakeFlashinferCase(unittest.TestCase):
    """Installs the recording fake ``flashinfer`` for each test and restores the real one after."""

    def setUp(self) -> None:
        self._saved = {k: getattr(fa, k) for k in ("_flashinfer_available", "_CSR_FAST")}
        self._saved_mod = sys.modules.get("flashinfer")
        fa._flashinfer_available = True
        fa._CSR_FAST = False
        sys.modules["flashinfer"] = _fake_flashinfer()

    def tearDown(self) -> None:
        for k, v in self._saved.items():
            setattr(fa, k, v)
        if self._saved_mod is None:
            sys.modules.pop("flashinfer", None)
        else:
            sys.modules["flashinfer"] = self._saved_mod


class SinkRunnerWiringTest(_FakeFlashinferCase):
    def _runner(self, **kw):
        args = dict(max_num_seqs=2, max_blocks_per_seq=4, page_size=16, num_qo_heads=8,
                    num_kv_heads=2, head_dim=64, dtype=torch.bfloat16, device="cpu",
                    workspace_mb=1)
        args.update(kw)
        return fa.FlashInferPrefillRunner(**args)

    def _prepare(self, runner):
        bt = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32)
        seq_lens = torch.tensor([40, 20], dtype=torch.int32)
        qo_indptr = torch.tensor([0, 3, 4], dtype=torch.int32)
        runner.prepare(bt, seq_lens, qo_indptr, scale=0.125)

    def test_sink_mode_builds_flashinfers_sink_wrapper_for_the_layer_class_window(self):
        r = self._runner(sink_window_left=127)
        self.assertEqual(r._wrapper.kind, "sink")
        ctor = r._wrapper.ctor
        self.assertEqual(ctor["window_left"], 127)
        self.assertEqual(ctor["head_dim_qk"], 64)
        self.assertEqual(ctor["head_dim_vo"], 64)
        self.assertEqual(ctor["q_data_type"], torch.bfloat16)
        self.assertEqual(ctor["kv_data_type"], torch.bfloat16)
        self.assertEqual(ctor["kv_layout"], "HND")
        self.assertEqual(ctor["backend"], "auto")

    def test_sink_mode_plans_with_the_window_and_runs_with_sink_then_scale(self):
        r = self._runner(sink_window_left=-1)
        self._prepare(r)
        _, plan_kw = r._wrapper.plans[-1]
        self.assertEqual(plan_kw["window_left"], -1)
        self.assertTrue(plan_kw["causal"])
        self.assertNotIn("sm_scale", plan_kw)  # the sink variant takes it at run()
        self.assertNotIn("pos_encoding_mode", plan_kw)

        kv = _KVCache()
        q = torch.zeros(4, 8, 64, dtype=torch.bfloat16)
        sink = torch.zeros(8, dtype=torch.float32)
        r.run_only(q, kv, 1, sink=sink)
        args, kw = r._wrapper.runs[-1]
        self.assertIs(args[0], q)
        self.assertEqual(len(args[1]), 2)            # (k, v)
        self.assertIs(args[2], sink)
        self.assertEqual(args[3], 0.125)
        self.assertEqual(kw, {})

    def test_sink_mode_in_graph_mode_keeps_the_fixed_buffers(self):
        r = self._runner(sink_window_left=127, enable_cuda_graph=True)
        ctor = r._wrapper.ctor
        self.assertTrue(ctor["use_cuda_graph"])
        self.assertIs(ctor["qo_indptr_buf"], r._qo_indptr_buf)
        self.assertIs(ctor["paged_kv_indices_buf"], r._indices_buf)
        self._prepare(r)
        _, plan_kw = r._wrapper.plans[-1]
        self.assertTrue(plan_kw["disable_split_kv"])
        self.assertEqual(plan_kw["window_left"], 127)

    def test_a_sink_runner_refuses_a_call_without_the_sink(self):
        r = self._runner(sink_window_left=127)
        self._prepare(r)
        with self.assertRaises(ValueError):
            r.run_only(torch.zeros(4, 8, 64, dtype=torch.bfloat16), _KVCache(), 0)

    def test_a_plain_runner_refuses_a_sink(self):
        r = self._runner()
        self._prepare(r)
        with self.assertRaises(ValueError):
            r.run_only(torch.zeros(4, 8, 64, dtype=torch.bfloat16), _KVCache(), 0,
                       sink=torch.zeros(8))

    def test_a_plain_runner_is_unchanged(self):
        r = self._runner()
        self.assertEqual(r._wrapper.kind, "prefill")
        self.assertNotIn("window_left", r._wrapper.ctor)
        self._prepare(r)
        _, plan_kw = r._wrapper.plans[-1]
        self.assertEqual(plan_kw["sm_scale"], 0.125)
        self.assertEqual(plan_kw["pos_encoding_mode"], "NONE")
        self.assertNotIn("window_left", plan_kw)
        q = torch.zeros(4, 8, 64, dtype=torch.bfloat16)
        r.run_only(q, _KVCache(), 0)
        args, kw = r._wrapper.runs[-1]
        self.assertEqual(len(args), 2)
        self.assertEqual(kw, {})

    def test_a_flashinfer_without_the_sink_wrapper_is_refused(self):
        sys.modules["flashinfer"] = _fake_flashinfer(with_sink_class=False)
        with self.assertRaises(RuntimeError):
            self._runner(sink_window_left=127)

    def test_a_sink_runner_over_an_fp8_kv_cache_is_refused(self):
        with self.assertRaises(NotImplementedError):
            self._runner(sink_window_left=127, kv_dtype=torch.float8_e4m3fn)


class SinkDecodeRunnerTest(_FakeFlashinferCase):
    """W9c (plan §0.2.13): gpt-oss decode rows on FlashInfer's decode kernel, sink applied after."""

    def _decode(self, **kw):
        args = dict(max_num_seqs=2, max_blocks_per_seq=4, page_size=16, num_qo_heads=8,
                    num_kv_heads=2, head_dim=64, dtype=torch.bfloat16, device="cpu",
                    workspace_mb=1, sink_window_left=127)
        args.update(kw)
        return fa.FlashInferSinkDecodeRunner(**args)

    def test_sink_decode_plans_the_window_and_corrects_the_output_by_the_lse(self):
        r = self._decode()
        self.assertEqual(r._wrapper.kind, "decode")
        self.assertTrue(r._wrapper.ctor["use_tensor_cores"])
        bt = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int32)
        r.prepare(bt, torch.tensor([40, 20], dtype=torch.int32),
                  torch.tensor([0, 1, 2], dtype=torch.int32), scale=0.125)
        _, plan_kw = r._wrapper.plans[-1]
        self.assertEqual(plan_kw["window_left"], 127)
        self.assertEqual(plan_kw["sm_scale"], 0.125)
        self.assertEqual(plan_kw["pos_encoding_mode"], "NONE")

        q = torch.randn(2, 8, 64).to(torch.bfloat16)
        sink = torch.linspace(-2.0, 2.0, 8)
        out = r.run_only(q, _KVCache(), 1, sink=sink)
        _, run_kw = r._wrapper.runs[-1]
        self.assertTrue(run_kw["return_lse"])
        lse = torch.arange(16, dtype=torch.float32).view(2, 8) / 4.0
        torch.testing.assert_close(out, fa.apply_sink_correction(q, lse, sink))
        self.assertFalse(torch.equal(out, q))              # the sink changed the output

        with self.assertRaises(ValueError):
            r.run_only(q, _KVCache(), 1)                     # no sink: refused
        with self.assertRaises(NotImplementedError):
            self._decode(kv_dtype=torch.float8_e4m3fn)       # fp8 KV: refused

    def test_the_correction_equals_softmax_with_the_sink_appended(self):
        torch.manual_seed(0)
        rows, heads, keys, dim = 3, 4, 7, 16
        logits = torch.randn(rows, heads, keys, dtype=torch.float64)
        v = torch.randn(keys, dim, dtype=torch.float64)
        sink = torch.tensor([-1.0, 0.0, 1.5, float("-inf")], dtype=torch.float64)
        out = torch.softmax(logits, -1) @ v
        lse2 = torch.logsumexp(logits, -1) * fa._LOG2E          # FlashInfer's base-2 lse
        got = fa.apply_sink_correction(out.float(), lse2.float(), sink.float())
        with_sink = torch.cat([logits, sink.view(1, heads, 1).expand(rows, heads, 1)], -1)
        want = torch.softmax(with_sink, -1)[..., :keys] @ v
        torch.testing.assert_close(got, want.float(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(got[:, 3], out[:, 3].float())  # a -inf sink is a no-op


if __name__ == "__main__":
    unittest.main()
