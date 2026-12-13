"""The runner's own decode graphs record through the graph planner at load
.

`CUDAGraphRunner.load_through_planner` registers the "decode graphs" family and
captures its buckets through `graph_family.capture_at_load`; a bucket that fails is
reported to the planner, the family keeps the others, and the planner plans the
failed row count as a cover of them. `register_graph_family` (run by
`graph_family.build_host` after the captures) then seeds prices on the same family
instead of registering a second one.

* `StubbedCaptureTest` (CPU): the per-bank captures are stubbed.
* `RealCaptureTest` (GPU + the TND CUDA library, `torch.classes.tnd_paged.CUDAGraphBuffers`):
  a toy DeepSeek-V4 and a real `CUDAGraphRunner`; bucket 2 raises inside its capture.
  Skipped where the library is not built (the RTX 5080 PC's host build).
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

from test_graph_planner_api import planner_module  # noqa: E402

from tnd import graph_family as gf  # noqa: E402
from tnd.cuda_graph import CUDAGraphRunner, _cuda_graph_buffers_available  # noqa: E402

FAIL_MSG = "operation not permitted when stream is capturing"


def _stub_runner(buckets=(1, 2, 4, 8), fail=(), fi=False, poison_at=None):
    r = CUDAGraphRunner.__new__(CUDAGraphRunner)
    r.buckets = tuple(buckets)
    r.device = "cpu"
    r._graphs, r._graphs_fi, r._graphs_mla = {}, {}, {}
    r._mla_template = None
    r._fi_template = object() if fi else None
    r._capture_poisoned = False
    r._capture_root_error = None
    r._replay_cost = None
    r._replay_cost_family = None
    r.calls = []

    def cap(bank):
        def f(b):
            r.calls.append((bank, b))
            if b == poison_at:
                raise RuntimeError("beginAllocateToPool: already recording to mempool_id (0, 1)")
            if (bank, b) in fail or b in fail:
                raise RuntimeError(FAIL_MSG)
            getattr(r, {"v1": "_graphs", "fi": "_graphs_fi"}[bank])[b] = object()
        return f

    r._capture = cap("v1")
    r._capture_fi = cap("fi")
    return r


def _host(pc, kv=None):
    host = gf.PlannerHost(pc.GraphPlanner(), 8)
    host.room = lambda: 1 << 40
    host.kv_bytes = kv
    return host


class StubbedCaptureTest(unittest.TestCase):

    def setUp(self):
        gf.NEED.clear()
        gf.POISON.clear()

    def test_a_failed_bucket_is_reported_and_covered(self):
        pc = planner_module()
        for kv in (None, lambda: 12 << 30):        # rule off, and on (no eager price: no weighing)
            r = _stub_runner(fail={2})
            host = _host(pc, kv)
            with self.assertLogs("tnd.cuda_graph", level="WARNING") as logs:
                r.load_through_planner(host, 16384)
            self.assertEqual(r.captured_buckets, (1, 4, 8))
            fam = r._load_fam
            self.assertEqual(sorted(r._slot_bucket.values()), [1, 4, 8])
            self.assertEqual(sorted(host.planner.slot_rows(fam, s) for s in r._slot_bucket),
                             [1, 4, 8])
            self.assertTrue(any("capture failed 2 (RuntimeError" in m for m in logs.output),
                            logs.output)
            # largest first (no eager price to weigh against), as capture_all did
            self.assertEqual([b for _, b in r.calls], [8, 4, 2, 1])
            # build_host's registration reuses the family and seeds its prices
            r._replay_cost = {1: 7.1, 4: 7.3, 8: 7.5}
            r.register_graph_family(host, 16384)
            self.assertEqual(host.planner.n_families, 1)
            self.assertEqual(r._plan_fam, fam)
            host.planner.start(threaded=False)
            route, slots, _, _, _ = host.planner.plan(fam, 2)
            self.assertEqual(route, gf.COVER, "the failed bucket replays a cover, not eager")
            self.assertTrue(set(host.planner.slot_rows(fam, s) for s in slots) <= {1, 4})

    def test_a_built_in_failure_beside_a_flashinfer_bank_costs_nothing(self):
        pc = planner_module()
        r = _stub_runner(fail={("v1", 4)}, fi=True)
        host = _host(pc)
        with self.assertLogs("tnd.cuda_graph", level="WARNING"):
            r.load_through_planner(host, 16384)
        self.assertEqual(r.captured_buckets, (1, 2, 4, 8))      # the FlashInfer bank
        self.assertNotIn(4, r._graphs)

    def test_a_pool_left_recording_stops_the_family(self):
        pc = planner_module()
        r = _stub_runner(poison_at=4)
        host = _host(pc)
        r.load_through_planner(host, 16384)
        self.assertTrue(r.capture_poisoned)
        self.assertEqual([b for _, b in r.calls], [8, 4])
        self.assertTrue(gf.POISON)

    def test_the_model_runner_uses_it_only_with_a_host_and_no_refusal(self):
        from tnd.model_runner import GenerationModelRunner as MR
        mr = MR.__new__(MR)
        got = []
        mr._graph_runner = types.SimpleNamespace(
            load_through_planner=lambda host, limit: got.append((host, limit)))
        mr.model = types.SimpleNamespace()
        self.assertFalse(mr._decode_graphs_through_planner(None))
        self.assertTrue(mr._decode_graphs_through_planner("H"))
        self.assertEqual(got, [("H", 2**31 - 1)])
        mr.model = types.SimpleNamespace(cuda_graph_ok=lambda n: False, graph_ctx_limit=4096)
        self.assertFalse(mr._decode_graphs_through_planner("H"))
        mr.model = types.SimpleNamespace(cuda_graph_ok=lambda n: True, graph_ctx_limit=4096)
        self.assertTrue(mr._decode_graphs_through_planner("H"))
        self.assertEqual(got[-1], ("H", 4096))


class SlotCapTest(unittest.TestCase):
    """One planner family records at most `kMaxSlots` sizes; the Python side budgets the
    decode ladder against the same number."""

    def test_the_python_cap_is_the_header_cap(self):
        import re
        hdr = os.path.join(os.path.dirname(_HERE), "csrc", "core", "graph_planner.h")
        with open(hdr) as f:
            m = re.search(r"constexpr\s+int\s+kMaxSlots\s*=\s*(\d+)\s*;", f.read())
        self.assertIsNotNone(m, "kMaxSlots not found in graph_planner.h")
        self.assertEqual(int(m.group(1)), gf.GRAPH_PLANNER_MAX_SLOTS)
        self.assertEqual(gf.planner_slot_cap(None), gf.GRAPH_PLANNER_MAX_SLOTS)


@unittest.skipUnless(torch.cuda.is_available() and _cuda_graph_buffers_available(),
                     "needs a GPU and the TND CUDA library (CUDAGraphBuffers)")
class RealCaptureTest(unittest.TestCase):

    def test_a_failed_bucket_costs_that_bucket_only(self):
        os.environ.update({"TND_V4_MOE_KERNEL": "mx4", "TND_V4_MOE_FORCE_MX4": "1"})
        from tnd.models.deepseek_v4_runner import V4ForCausalLM
        pc = planner_module()
        vocab, bs, cols = 256, 128, 8
        cfg = dict(
            architectures=["DeepseekV4ForCausalLM"], compress_ratios=[0, 4, 128, 4, 0],
            num_hidden_layers=4, hidden_size=128, num_attention_heads=16, head_dim=64,
            qk_rope_head_dim=16, q_lora_rank=64, o_lora_rank=16, o_groups=2, sliding_window=128,
            vocab_size=vocab, rope_theta=10000, compress_rope_theta=160000,
            rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                          "beta_fast": 32, "beta_slow": 1},
            index_n_heads=16, index_head_dim=64, index_topk=16, n_routed_experts=4,
            num_experts_per_tok=2, moe_intermediate_size=128, num_hash_layers=1,
            n_shared_experts=1, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
            swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6,
            num_nextn_predict_layers=0)

        class Cache:
            num_blocks, block_size, dtype = 32, bs, torch.bfloat16

        torch.manual_seed(0)
        m = V4ForCausalLM(types.SimpleNamespace(**cfg), max_seq_len=4096,
                          dtype=torch.bfloat16).to("cuda")
        cache = Cache()
        with torch.inference_mode():          # bind the arenas, as the runner's warm-up does
            m(torch.tensor([1], device="cuda"), torch.tensor([0], device="cuda"), kv_cache=cache,
              slot_mapping=torch.tensor([31 * bs], device="cuda"),
              block_table=torch.tensor([[31] * cols], dtype=torch.long, device="cuda"),
              query_start_loc=torch.tensor([0, 1], device="cuda"), num_prefills=1,
              num_decodes=0, max_seq_len=1)
        m.prepare_for_graph_capture([1, 2, 4])
        runner = CUDAGraphRunner(model=m, kv_cache=cache, max_batch_size=4,
                                 max_blocks_per_seq=cols, vocab_size=vocab, device="cuda",
                                 buckets=(1, 2, 4))
        real = runner._capture

        def capture(bucket):
            if bucket == 2:
                g = torch.cuda.CUDAGraph()
                from tnd.graph_pool import capture as graph_capture
                with graph_capture(g, pool=runner._pool):
                    torch.tensor([1.0], device="cuda")     # a host copy: refused in a capture
            return real(bucket)

        runner._capture = capture
        host = _host(pc, kv=lambda: 1 << 30)
        with torch.inference_mode():
            runner.load_through_planner(host, m.graph_ctx_limit)
            self.assertEqual(runner.captured_buckets, (1, 4))
            self.assertFalse(runner.capture_poisoned)
            runner.measure_replay_costs()                  # replays every captured bucket
        self.assertEqual(sorted(runner._replay_cost or {}), [1, 4])
        runner.register_graph_family(host, m.graph_ctx_limit)
        self.assertEqual(host.planner.n_families, 1)
        host.planner.start(threaded=False)
        route, slots, _, _, _ = host.planner.plan(runner._plan_fam, 2)
        self.assertEqual(route, gf.COVER)


if __name__ == "__main__":
    unittest.main()
