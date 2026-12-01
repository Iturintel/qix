"""TND_V4_CHUNK_PROFILE: GPU time of a V4 context-chunk step, by region.

The 7,500 plan (V4 SWE-bench at 7,500 tok/s per GPU) gates
every phase on milliseconds per region of one 2,048-row chunk. Until this module the
only breakdown came from a one-off profiler run on a node. These tests pin:

* the classifier: every launched V4 Triton kernel has a region, and real library
  kernel names (cuBLASLt, FlashMLA, FlashInfer MoE, aten copy/elementwise) land
  where the plan's regions say;
* the summary arithmetic and the env contract;
* the runner hook: off costs nothing, armed profiles exactly the qualifying
  context-chunk steps and returns the forward's own output.

CPU only: the profiler's CUDA side is replaced by a stub.
"""
from __future__ import annotations

import ast
import io
import json
import os
import pathlib
import re
import sys
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "python"))

import torch  # noqa: E402

from tnd.models import deepseek_v4_chunk_profile as cp  # noqa: E402
from tnd.models import deepseek_v4_runner as runner_mod  # noqa: E402
from tnd.models.deepseek_v4_runner import V4ForCausalLM  # noqa: E402

# The tnd package the tests import: python/tnd in the repo, the DEB's copy on a GPU
# node, where the bundle carries tests/ only. A repo-relative path found no kernel
# file there (one CI run) and one test passed with nothing to check.
PKG = pathlib.Path(cp.__file__).resolve().parent.parent
KERNELS = PKG / "kernels"


def _triton_defs(path: pathlib.Path) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.FunctionDef) and any(
                ast.unparse(d).startswith(("triton.jit", "triton.autotune", "triton.heuristics",
                                           "gluon.jit"))
                for d in node.decorator_list):
            out.append(node.name)
    return out


def _launched(names: list[str]) -> set[str]:
    """Names launched as kernels (`name[grid](...)`) anywhere under python/tnd."""
    src = "\n".join(p.read_text(encoding="utf-8") for p in PKG.rglob("*.py"))
    return {n for n in names if re.search(rf"\b{re.escape(n)}\[", src)}


class TritonKernelsHaveARegionTest(unittest.TestCase):
    def test_the_kernel_files_are_found(self):
        """Every check below is vacuous without them."""
        self.assertGreaterEqual(len(list(KERNELS.glob("v4_*.py"))), 10, KERNELS)
        self.assertGreaterEqual(len(cp.triton_kernel_regions(KERNELS)), 30)
        self.assertEqual(cp.triton_kernel_regions(), cp.triton_kernel_regions(KERNELS))

    def test_every_launched_v4_triton_kernel_is_classified(self):
        regions = cp.triton_kernel_regions(KERNELS)
        missing = []
        for path in sorted(KERNELS.glob("v4_*.py")):
            for name in _launched(_triton_defs(path)):
                if cp.classify(name, regions) == "other":
                    missing.append(f"{path.name}:{name}")
        self.assertEqual([], missing, "add the file to FILE_REGION or the kernel to KERNEL_REGION")

    def test_the_plan_regions_name_their_kernels(self):
        regions = cp.triton_kernel_regions(KERNELS)
        for name, region in [("_attn_2src_kernel", "attention"), ("_hc_post_pre_kernel", "mhc"),
                             ("_hc_post_pre_tiled_kernel", "mhc"), ("_fp8_gemm_kernel", "gemm"),
                             ("_compressor_feed_kernel", "compressor"), ("_gather_ws_kernel", "attention"),
                             ("_index_score_kernel", "indexer"), ("_tiled_kernel", "moe"),
                             ("_gate_select_kernel", "moe"), ("_compressor_step_kernel", "compressor")]:
            self.assertEqual(region, cp.classify(name, regions), name)

    def test_gluon_kernels_have_their_region(self):
        """`@gluon.jit` kernels are found like `@triton.jit` ones: the tcgen05 decode and
        prompt scores count as indexer time, not "other" (census G1, 2026-11-21)."""
        regions = cp.triton_kernel_regions(KERNELS)
        for name in ("_score_decode_tc_kernel", "_score_tc_kernel"):
            self.assertEqual("indexer", cp.classify(name, regions), name)
        gluon = [n for p in sorted(KERNELS.glob("v4_*.py"))
                 for n in _launched(_triton_defs(p)) if n in ("_score_decode_tc_kernel", "_score_tc_kernel")]
        self.assertEqual(sorted(gluon), ["_score_decode_tc_kernel", "_score_tc_kernel"],
                         "the launch scan must see the Gluon kernels too")

    def test_device_helpers_of_a_mixed_file_are_not_kernels(self):
        """v4_decode_fused.py's `_hadamard` etc. are @triton.jit device functions."""
        regions = cp.triton_kernel_regions(KERNELS)
        self.assertNotIn("_hadamard", regions)
        self.assertNotIn("_rope_all_pairs", regions)


class LibraryKernelsTest(unittest.TestCase):
    CASES = [
        ("nvjet_tst_128x256_64x4_1x2_h_bz_coopB_TNN", "gemm"),
        ("void cutlass::device_kernel<cutlass::gemm::kernel::GemmUniversal<...>>", "gemm"),
        ("sm90_xmma_gemm_bf16bf16_bf16f32_f32_tn_n_tilesize128x128x64", "gemm"),
        ("void sm100::prefill::sparse_fwd::head64::sparse_attn_fwd_kernel<...>", "attention"),
        ("bmm_MxE2m1MxE4m3_Fp32_t128x8x256u2_s6_et128x8_m128x8x32_cga1x1x1_16dp256b", "moe"),
        ("void tensorrt_llm::kernels::cutlass_kernels::MoeGemmKernel<...>", "moe"),
        ("void moe::dev::routing::routingRenormalize::routingIndicesClusterKernel<...>", "moe"),
        ("void at::native::sbtopk::gatherTopK<float, unsigned int, 2, false>(...)", "indexer"),
        # DeepGEMM's indexer score: "deep_gemm::" must not file it under gemm
        ("void deep_gemm::sm100_fp8_paged_mqa_logits<64u, 128u, 32u, ...>(...)", "indexer"),
        ("void deep_gemm::smxx_paged_mqa_logits_metadata<32u, 132u>(...)", "indexer"),
        ("void at::native::elementwise_kernel<128, 2, at::native::direct_copy_kernel_cuda(...)>", "copy"),
        ("Memcpy DtoD (Device -> Device)", "copy"),
        ("Memset (Device)", "copy"),
        ("void at::native::(anonymous namespace)::CatArrayBatchedCopy<...>", "copy"),
        ("void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>>", "elementwise"),
        ("void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float>>", "elementwise"),
        ("void at::native::index_elementwise_kernel<128, 4, ...>", "elementwise"),
        ("ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)", "nccl"),
        ("ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)", "nccl"),
        ("ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)", "nccl"),
        # the warp-per-head CUDA kernels of the V4 decode fusions
        ("void tnd::(anonymous namespace)::index_query_kernel<long, true>(__nv_bfloat16 const*, ...)", "indexer"),
        ("void tnd::(anonymous namespace)::heads_norm_rope_kernel<long, true, false>(...)", "elementwise"),
        ("void tnd::(anonymous namespace)::heads_rope_fp8_dg_kernel<long, true>(...)", "elementwise"),
        ("some_unknown_kernel", "other"),
    ]

    def test_names(self):
        for name, region in self.CASES:
            self.assertEqual(region, cp.classify(name, {}), name)

    def test_a_triton_name_wins_over_the_library_rules(self):
        """`_mxfp4_gemm_kernel` contains "gemm" but is an MoE kernel (deepseek_v4_packed.py)."""
        regions = cp.triton_kernel_regions(KERNELS)
        self.assertEqual("moe", cp.classify("_mxfp4_gemm_kernel", regions))


class SummariseTest(unittest.TestCase):
    EVENTS = [("_attn_2src_kernel", 2_000_000), ("_attn_2src_kernel", 1_000_000),
              ("nvjet_tst_x", 500_000), ("Memcpy DtoD (Device -> Device)", 250_000),
              ("attn: q path", 9_000_000), ("mystery", 100_000)]

    def setUp(self):
        self.s = cp.summarise(self.EVENTS, {"_attn_2src_kernel": "attention"})

    def test_every_region_is_reported_in_order(self):
        self.assertEqual(list(cp.REGIONS), list(self.s["regions"]))

    def test_ms_and_calls_per_region(self):
        r = self.s["regions"]
        self.assertEqual({"ms": 3.0, "calls": 2}, r["attention"])
        self.assertEqual({"ms": 0.5, "calls": 1}, r["gemm"])
        self.assertEqual({"ms": 0.25, "calls": 1}, r["copy"])
        self.assertEqual({"ms": 0.1, "calls": 1}, r["other"])

    def test_a_record_function_span_is_not_a_kernel(self):
        self.assertEqual(5, self.s["kernels"])
        self.assertEqual(3.85, self.s["device_ms"])

    def test_top_is_by_time_and_other_names_are_listed(self):
        self.assertEqual("_attn_2src_kernel", self.s["top"][0]["kernel"])
        self.assertEqual(2, self.s["top"][0]["calls"])
        self.assertEqual(["mystery"], self.s["other_names"])

    def test_the_line_names_each_region_seen(self):
        step = {"profile": 1, "context_rows": [(10240, 2048)], "prompts": 0, "decode_rows": 3,
                "wall_ms": 4.2}
        line = cp.format_line(self.s, step)
        self.assertTrue(line.startswith("[TND_V4_CHUNK_PROFILE] profile=1 context_rows=10240+2048 "))
        self.assertIn("attention 3.0 ms (2)", line)
        self.assertNotIn("moe", line)


COPY = "void at::native::elementwise_kernel<128, 2, at::native::direct_copy_kernel_cuda(...)>"
ADD = "void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>>"


class SiteOfAFrameTest(unittest.TestCase):
    """TND_V4_CHUNK_PROFILE_STACK names the tnd line that launched each kernel: one
    8,192-row chunk spent 94 ms in copy kernels (one measured run) and the kernel
    names alone cannot say which `.to()` or `torch.cat` launched them."""

    def _site(self, stack):
        s = cp.summarise_sites([("aten::copy_", stack, [(COPY, 10.0)])], {})
        self.assertEqual(1, len(s["sites"]))
        return s["sites"][0]["site"]

    def test_an_absolute_dist_packages_frame(self):
        self.assertEqual("tnd/models/deepseek_v4_runner.py:812 _prefill", self._site(
            ["/usr/lib/python3/dist-packages/tnd/models/deepseek_v4_runner.py(812): _prefill"]))

    def test_a_relative_tnd_frame(self):
        self.assertEqual("tnd/kernels/v4_fp8_linear.py:40 fp8_linear",
                         self._site(["tnd/kernels/v4_fp8_linear.py(40): fp8_linear"]))

    def test_frames_outside_tnd_are_skipped(self):
        """Innermost first: the built-in and torch's own frame come before the tnd
        line, and the outer tnd frame comes after it."""
        self.assertEqual("tnd/models/deepseek_v4_runner.py:900 forward", self._site(
            ["<built-in method to of Tensor object at 0x7f0012345678>",
             "torch/nn/functional.py(5000): pad",
             "/opt/venv/lib/python3.12/site-packages/tnd_extras/x.py(7): helper",
             "/opt/venv/lib/python3.12/site-packages/tnd/models/deepseek_v4_runner.py(900): forward",
             "tnd/models/deepseek_v4_runner.py(10): outer"]))

    def test_a_checkout_named_tnd_does_not_enter_the_site(self):
        self.assertEqual("tnd/models/x.py:3 f", self._site(["/home/u/tnd/python/tnd/models/x.py(3): f"]))

    def test_no_tnd_frame(self):
        self.assertEqual("<no tnd frame>", self._site(["torch/nn/functional.py(5000): pad",
                                                       "bench.py(3): <module>"]))
        self.assertEqual(cp.NO_TND_FRAME, self._site([]))


class SummariseSitesTest(unittest.TestCase):
    RECORDS = [
        ("aten::copy_", ["tnd/models/r.py(10): a"], [(COPY, 3000.0), (COPY, 1000.0)]),
        ("aten::copy_", ["tnd/models/r.py(20): b"], [(COPY, 2500.0)]),
        ("aten::add", ["tnd/models/r.py(10): a"], [(ADD, 500.0)]),
        ("aten::copy_", ["tnd/models/r.py(10): a"], [(COPY, 1000.0)]),      # same site and op again
        ("attn: q path", ["tnd/models/r.py(30): c"], [("_attn_2src_kernel", 200.0),
                                                     ("attn: q path", 9000.0)]),
    ]

    def setUp(self):
        self.s = cp.summarise_sites(self.RECORDS, {"_attn_2src_kernel": "attention"})

    def test_kernels_add_up_per_region_site_and_op_ranked_by_time(self):
        self.assertEqual([
            {"region": "copy", "site": "tnd/models/r.py:10 a", "op": "aten::copy_", "calls": 3, "ms": 5.0},
            {"region": "copy", "site": "tnd/models/r.py:20 b", "op": "aten::copy_", "calls": 1, "ms": 2.5},
            {"region": "elementwise", "site": "tnd/models/r.py:10 a", "op": "aten::add", "calls": 1, "ms": 0.5},
            {"region": "attention", "site": "tnd/models/r.py:30 c", "op": "attn: q path", "calls": 1,
             "ms": 0.2},
        ], self.s["sites"])

    def test_a_record_function_span_is_not_a_kernel(self):
        self.assertEqual(6, sum(v["calls"] for v in self.s["by_region"].values()))
        self.assertNotIn("other", self.s["by_region"])

    def test_top_cuts_the_sites_but_not_the_region_totals(self):
        s = cp.summarise_sites(self.RECORDS, {"_attn_2src_kernel": "attention"}, top=2)
        self.assertEqual([5.0, 2.5], [e["ms"] for e in s["sites"]])
        self.assertEqual({"attention": {"ms": 0.2, "calls": 1}, "copy": {"ms": 7.5, "calls": 4},
                          "elementwise": {"ms": 0.5, "calls": 1}}, s["by_region"])
        self.assertEqual(list(s["by_region"]), ["attention", "copy", "elementwise"])     # REGIONS order


class EnvTest(unittest.TestCase):
    def _from(self, **env):
        keys = [k for k in os.environ if k.startswith("TND_V4_CHUNK_PROFILE")]
        with mock.patch.dict(os.environ, {k: "" for k in keys}):
            for k in keys:
                del os.environ[k]
            os.environ.update(env)
            return cp.ChunkProfiler.from_env()

    def test_off_by_default(self):
        p = self._from()
        self.assertFalse(p.armed)
        self.assertEqual((8192, 2048, 2), (p.min_start, p.min_rows, p.skip))

    def test_armed_with_a_count(self):
        p = self._from(TND_V4_CHUNK_PROFILE="3", TND_V4_CHUNK_PROFILE_MIN_START="4096",
                       TND_V4_CHUNK_PROFILE_SKIP="0", TND_V4_CHUNK_PROFILE_DIR="/tmp/x")
        self.assertTrue(p.armed)
        self.assertEqual((3, 4096, 0, "/tmp/x"), (p.remaining, p.min_start, p.skip, p.out_dir))

    def test_a_typo_stops_the_start(self):
        """A silently ignored value would waste a whole contract run."""
        for bad in ("yes", "-1", "2.5"):
            with self.assertRaises(ValueError, msg=bad):
                self._from(TND_V4_CHUNK_PROFILE=bad)

    def test_stack_is_on_with_one_only(self):
        self.assertFalse(self._from(TND_V4_CHUNK_PROFILE="1").stack)
        self.assertTrue(self._from(TND_V4_CHUNK_PROFILE="1", TND_V4_CHUNK_PROFILE_STACK="1").stack)
        self.assertFalse(self._from(TND_V4_CHUNK_PROFILE="1", TND_V4_CHUNK_PROFILE_STACK="0").stack)


class StepInfoTest(unittest.TestCase):
    def test_qualifies_on_a_long_late_context_row(self):
        p = cp.ChunkProfiler(count=1, min_start=8192, min_rows=2048, skip=0)
        self.assertEqual({"context_rows": [(10240, 2048)], "prompts": 1, "decode_rows": 2},
                         p.step_info([2048, 500, 1, 1], [10240, 0, 9000, 300]))

    def test_short_or_early_rows_and_pure_prompts_do_not(self):
        p = cp.ChunkProfiler(count=1, min_start=8192, min_rows=2048, skip=0)
        self.assertIsNone(p.step_info([2048], [4096]))
        self.assertIsNone(p.step_info([1000], [10240]))
        self.assertIsNone(p.step_info([2048, 2048], [0, 0]))

    def test_skip_counts_qualifying_steps_only(self):
        p = cp.ChunkProfiler(count=1, min_start=100, min_rows=10, skip=1)
        self.assertIsNone(p.step_info([50], [0]))
        self.assertEqual(1, p.skip)
        self.assertIsNone(p.step_info([50], [200]))
        self.assertIsNotNone(p.step_info([50], [300]))


class _Event:
    def __init__(self, name, ns):
        self._n, self._ns = name, ns

    def name(self):
        return self._n

    def duration_ns(self):
        return self._ns

    def device_type(self):
        return torch.autograd.DeviceType.CUDA


class _Prof:
    def __init__(self, *a, **k):
        evs = [_Event("_attn_2src_kernel", 3_000_000), _Event("nvjet_tst_x", 1_000_000)]
        self.profiler = types.SimpleNamespace(
            kineto_results=types.SimpleNamespace(events=lambda: evs))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _StackProf(_Prof):
    """`_Prof` plus what the `_STACK` report reads: the FunctionEvents with their
    kernels, and the Python event tree. One `.to()` at runner line 812 launched one
    1.5 ms copy."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        from torch._C._profiler import _EventType
        caller = types.SimpleNamespace(
            file_name="/usr/lib/python3/dist-packages/tnd/models/deepseek_v4_runner.py",
            line_number=812, function_name="_prefill")
        to = types.SimpleNamespace(tag=_EventType.PyCCall, extra_fields=types.SimpleNamespace(caller=caller),
                                   parent=None, children=[])
        op = types.SimpleNamespace(tag=_EventType.TorchOp, correlation_id=7, parent=to, children=[])
        to.children.append(op)
        self.profiler.kineto_results.experimental_event_tree = lambda: [to]
        self._events = [
            types.SimpleNamespace(name="aten::copy_", id=7, stack=[],
                                  kernels=[types.SimpleNamespace(name=COPY, device=0, duration=1500.0)]),
            types.SimpleNamespace(name="aten::empty", id=8, stack=[], kernels=[]),
        ]

    def events(self):
        return self._events


class RunTest(unittest.TestCase):
    def _patches(self, capturing=False, prof=_Prof):
        self.profile_mock = mock.MagicMock(side_effect=prof)
        return [mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=capturing),
                mock.patch.object(torch.cuda, "synchronize", return_value=None),
                mock.patch.object(torch.cuda, "get_device_name", return_value="FakeGPU"),
                mock.patch("torch.profiler.profile", self.profile_mock)]

    def _run(self, p, capturing=False, prof=_Prof):
        ps = self._patches(capturing, prof)
        for x in ps:
            x.start()
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                out = p.run(lambda: "logits", {"context_rows": [(10240, 2048)], "prompts": 0,
                                               "decode_rows": 0})
            return out, buf.getvalue()
        finally:
            for x in ps:
                x.stop()

    def test_returns_the_forward_output_and_prints_two_lines(self):
        p = cp.ChunkProfiler(count=1, skip=0)
        out, text = self._run(p)
        self.assertEqual("logits", out)
        self.assertFalse(p.armed)
        lines = text.strip().splitlines()
        self.assertEqual(2, len(lines))
        self.assertIn("attention 3.0 ms (1)", lines[0])
        rec = json.loads(lines[1].split(" ", 1)[1])
        self.assertEqual((1, "FakeGPU", 4.0), (rec["profile"], rec["device"], rec["device_ms"]))

    def test_writes_the_json_when_a_directory_is_set(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = cp.ChunkProfiler(count=1, skip=0, out_dir=os.path.join(d, "prof"))
            self._run(p)
            files = list(pathlib.Path(d, "prof").glob("v4_chunk_profile_*_1.json"))
            self.assertEqual(1, len(files))
            self.assertEqual(3.0, json.loads(files[0].read_text())["regions"]["attention"]["ms"])

    def test_never_profiles_under_graph_capture(self):
        p = cp.ChunkProfiler(count=1, skip=0)
        out, text = self._run(p, capturing=True)
        self.assertEqual(("logits", "", 1), (out, text, p.remaining))

    def test_without_stack_the_profiler_call_is_unchanged(self):
        self._run(cp.ChunkProfiler(count=1, skip=0))
        self.assertEqual(mock.call(activities=[torch.profiler.ProfilerActivity.CUDA]),
                         self.profile_mock.call_args)

    def test_stack_adds_cpu_ops_and_the_python_stack(self):
        self._run(cp.ChunkProfiler(count=1, skip=0, stack=True), prof=_StackProf)
        self.assertEqual(mock.call(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA], with_stack=True,
                                   record_shapes=True),
                         self.profile_mock.call_args)

    def test_stack_prints_the_sites_line_after_the_two_lines(self):
        p = cp.ChunkProfiler(count=1, skip=0, stack=True)
        out, text = self._run(p, prof=_StackProf)
        self.assertEqual("logits", out)
        lines = text.strip().splitlines()
        self.assertEqual(3, len(lines))
        self.assertIn("attention 3.0 ms (1)", lines[0])
        self.assertTrue(lines[1].startswith("[TND_V4_CHUNK_PROFILE_JSON] "))
        self.assertTrue(lines[2].startswith("[TND_V4_CHUNK_PROFILE_SITES] "))
        self.assertEqual({"profile": 1,
                          "sites": [{"region": "copy", "site": "tnd/models/deepseek_v4_runner.py:812 _prefill",
                                     "op": "aten::copy_", "calls": 1, "ms": 1.5}],
                          "by_region": {"copy": {"ms": 1.5, "calls": 1}}},
                         json.loads(lines[2].split(" ", 1)[1]))

    def test_stack_writes_the_sites_json_when_a_directory_is_set(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = cp.ChunkProfiler(count=1, skip=0, out_dir=d, stack=True)
            self._run(p, prof=_StackProf)
            files = list(pathlib.Path(d).glob("v4_chunk_profile_sites_*_1.json"))
            self.assertEqual(1, len(files))
            self.assertEqual(1.5, json.loads(files[0].read_text())["by_region"]["copy"]["ms"])

    def test_a_failing_attribution_keeps_the_forward_output(self):
        p = cp.ChunkProfiler(count=1, skip=0, stack=True)
        with mock.patch.object(cp, "summarise_sites", side_effect=RuntimeError("boom")):
            out, text = self._run(p, prof=_StackProf)
        self.assertEqual("logits", out)
        lines = text.strip().splitlines()
        self.assertEqual(3, len(lines))
        self.assertEqual("[TND_V4_CHUNK_PROFILE_SITES] error: RuntimeError: boom", lines[2])


def _to_double(t):
    line = sys._getframe().f_lineno + 1
    t.to(torch.float64)
    return line


def _plus_one(t):
    return t + 1


class CallStacksTest(unittest.TestCase):
    """`call_stacks` on a real CPU profile of the installed torch. Its frames carry
    the line of the call; FunctionEvent.stack does not (empty without
    `_ExperimentalConfig(verbose=True)`, the callee's `def` line with it)."""

    def _profile(self, fn):
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU], with_stack=True) as prof:
            fn()
        return prof

    def test_a_method_call_is_charged_to_its_own_line(self):
        t = torch.ones(4, dtype=torch.float32)
        got = {}
        prof = self._profile(lambda: got.setdefault("line", _to_double(t)))
        copies = [e.id for e in prof.events() if e.name == "aten::copy_"]
        self.assertEqual(1, len(copies))
        stacks = cp.call_stacks(prof.profiler.kineto_results.experimental_event_tree(), set(copies))
        self.assertEqual(set(copies), set(stacks))
        self.assertRegex(stacks[copies[0]][0], rf"test_v4_chunk_profile\.py\({got['line']}\): _to_double$")

    def test_an_operator_is_charged_to_the_def_line_of_its_function(self):
        """`t + 1` makes no Python call the tracer sees."""
        t = torch.ones(4)
        prof = self._profile(lambda: _plus_one(t))
        adds = [e.id for e in prof.events() if e.name == "aten::add"]
        self.assertEqual(1, len(adds))
        stack = cp.call_stacks(prof.profiler.kineto_results.experimental_event_tree())[adds[0]]
        first = _plus_one.__code__.co_firstlineno
        self.assertRegex(stack[0], rf"test_v4_chunk_profile\.py\({first}\): _plus_one$")
        self.assertRegex(stack[1], r"test_v4_chunk_profile\.py\(\d+\): <lambda>$")


# --- the runner hook, on the toy V4 model of tests/test_v4_chunk_prefill_road.py ---
VOCAB = 64
CFG = dict(
    architectures=["DeepseekV4ForCausalLM"],
    compress_ratios=[0, 4, 128, 4, 0], num_hidden_layers=4,
    hidden_size=64, num_attention_heads=4, head_dim=32, qk_rope_head_dim=8,
    q_lora_rank=32, o_lora_rank=8, o_groups=2, sliding_window=8,
    vocab_size=VOCAB, rope_theta=10000, compress_rope_theta=160000,
    rope_scaling={"original_max_position_embeddings": 65536, "factor": 16,
                  "beta_fast": 32, "beta_slow": 1},
    index_n_heads=4, index_head_dim=32, index_topk=2,
    n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
    num_hash_layers=1, n_shared_experts=1, scoring_func="sqrtsoftplus",
    routed_scaling_factor=1.5, swiglu_limit=10.0, hc_mult=4,
    hc_sinkhorn_iters=20, rms_norm_eps=1e-6, hc_eps=1e-6,
    num_nextn_predict_layers=1,
)
BS, N_TOK = 128, 300


class _Cache:
    num_blocks, block_size = 8, BS


def _model():
    torch.manual_seed(0)
    return V4ForCausalLM(types.SimpleNamespace(**CFG), max_seq_len=512, dtype=torch.float32)


def _forward(m, tokens, start):
    n = len(tokens)
    pos = torch.arange(n) + start
    bt = torch.tensor([[1 + i for i in range((N_TOK + BS - 1) // BS)]])
    slots = bt[0][pos // BS] * BS + pos % BS
    with torch.no_grad():
        return m(torch.tensor(tokens), pos, kv_cache=_Cache(), slot_mapping=slots,
                 block_table=bt, query_start_loc=torch.tensor([0, n]), num_prefills=1)


class _Recorder(cp.ChunkProfiler):
    """The real step_info; run() without CUDA."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.steps, self.consulted = [], 0

    def step_info(self, lens, firsts):
        self.consulted += 1
        return super().step_info(lens, firsts)

    def run(self, fn, step):
        self.remaining -= 1
        self.steps.append(step)
        return fn()


TOKENS = [int(t) for t in torch.randint(0, VOCAB, (N_TOK,), generator=torch.Generator().manual_seed(1))]


def _chunked(profiler):
    m = _model()
    with mock.patch.object(runner_mod, "CHUNK_PROFILE", profiler):
        return [_forward(m, TOKENS[lo:hi], lo) for lo, hi in ((0, 100), (100, 200), (200, N_TOK))]


class RunnerHookTest(unittest.TestCase):
    def test_off_never_reads_the_positions(self):
        p = _Recorder(count=0)
        _chunked(p)
        self.assertEqual(0, p.consulted)

    def test_armed_profiles_the_qualifying_chunk_and_keeps_its_logits(self):
        p = _Recorder(count=1, min_start=150, min_rows=50, skip=0)
        got = _chunked(p)
        want = _chunked(_Recorder(count=0))
        self.assertEqual([{"context_rows": [(200, 100)], "prompts": 0, "decode_rows": 0}], p.steps)
        # The sampled row only: since P1b the runner writes each chunk's last row
        # and leaves the others as torch.empty left them.
        for g, w in zip(got, want):
            torch.testing.assert_close(g[-1], w[-1])

    def test_skip_then_profile_then_disarm(self):
        p = _Recorder(count=1, min_start=50, min_rows=50, skip=1)
        _chunked(p)
        self.assertEqual([{"context_rows": [(200, 100)], "prompts": 0, "decode_rows": 0}], p.steps)
        self.assertFalse(p.armed)


class DecodeProfileTest(unittest.TestCase):
    """TND_V4_DECODE_PROFILE: the same instrument on the pure-decode step. TND's ITL
    p50 was 18.0-24.6 ms against 6.7-10.2 ms for vLLM/SGLang on 4xB300 (run
    38433098481); decode had no per-region breakdown."""

    def _from(self, **env):
        keys = [k for k in os.environ if k.startswith("TND_V4_DECODE_PROFILE")]
        with mock.patch.dict(os.environ, {k: "" for k in keys}):
            for k in keys:
                del os.environ[k]
            os.environ.update(env)
            return cp.ChunkProfiler.from_env("TND_V4_DECODE_PROFILE", min_start=8192, min_rows=4, skip=20)

    def test_its_own_env_and_defaults(self):
        p = self._from()
        self.assertFalse(p.armed)
        self.assertEqual(("TND_V4_DECODE_PROFILE", 8192, 4, 20), (p.tag, p.min_start, p.min_rows, p.skip))
        p = self._from(TND_V4_DECODE_PROFILE="2", TND_V4_DECODE_PROFILE_SKIP="0")
        self.assertEqual((2, 0), (p.remaining, p.skip))

    def test_the_chunk_env_does_not_arm_it(self):
        with mock.patch.dict(os.environ, {"TND_V4_CHUNK_PROFILE": "3"}):
            self.assertFalse(self._from().armed)

    def test_its_own_stack_switch(self):
        self.assertFalse(self._from().stack)
        self.assertTrue(self._from(TND_V4_DECODE_PROFILE_STACK="1").stack)
        with mock.patch.dict(os.environ, {"TND_V4_CHUNK_PROFILE_STACK": "1"}):
            self.assertFalse(self._from().stack)

    def test_decode_info_qualifies_on_rows_and_context(self):
        p = cp.ChunkProfiler(count=1, min_start=8192, min_rows=4, skip=1, tag="TND_V4_DECODE_PROFILE")
        self.assertIsNone(p.decode_info(2, 20000))
        self.assertIsNone(p.decode_info(16, 4000))
        self.assertIsNone(p.decode_info(16, 20000))           # skipped
        self.assertEqual({"context_rows": [], "prompts": 0, "decode_rows": 16, "max_seq_len": 20000},
                         p.decode_info(16, 20000))

    def test_the_line_and_json_carry_its_tag(self):
        s = cp.summarise([("_attn_2src_kernel", 1_000_000)], {"_attn_2src_kernel": "attention"})
        step = {"profile": 1, "context_rows": [], "prompts": 0, "decode_rows": 16,
                "max_seq_len": 20000, "wall_ms": 9.0}
        line = cp.format_line(s, step, "TND_V4_DECODE_PROFILE")
        self.assertTrue(line.startswith("[TND_V4_DECODE_PROFILE] profile=1 context_rows= prompts=0 "
                                        "decode_rows=16 max_seq_len=20000 "))
        p = cp.ChunkProfiler(count=1, skip=0, tag="TND_V4_DECODE_PROFILE")
        _out, text = RunTest()._run(p)
        self.assertTrue(text.splitlines()[0].startswith("[TND_V4_DECODE_PROFILE] "))
        self.assertTrue(text.splitlines()[1].startswith("[TND_V4_DECODE_PROFILE_JSON] "))


def _decode(m, token, pos):
    bt = torch.tensor([[1 + i for i in range((N_TOK + 8 + BS - 1) // BS)]])
    slot = bt[0][pos // BS] * BS + pos % BS
    with torch.no_grad():
        return m(torch.tensor([token]), torch.tensor([pos]), kv_cache=_Cache(),
                 slot_mapping=torch.tensor([slot]), block_table=bt,
                 query_start_loc=torch.tensor([0, 1]), num_prefills=0, num_decodes=1,
                 max_seq_len=pos + 1)


class _DecodeRecorder(cp.ChunkProfiler):
    def __init__(self, **kw):
        super().__init__(tag="TND_V4_DECODE_PROFILE", **kw)
        self.steps, self.consulted = [], 0

    def decode_info(self, rows, max_seq_len):
        self.consulted += 1
        return super().decode_info(rows, max_seq_len)

    def run(self, fn, step):
        self.remaining -= 1
        self.steps.append(step)
        return fn()


class DecodeHookTest(unittest.TestCase):
    def _session(self, profiler, would_capture=False):
        m = _model()
        with mock.patch.object(runner_mod, "DECODE_PROFILE", profiler), \
                mock.patch.object(V4ForCausalLM, "_decode_would_capture", return_value=would_capture):
            _forward(m, TOKENS[:200], 0)
            return [_decode(m, TOKENS[200 + i], 200 + i) for i in range(3)]

    def test_off_is_never_consulted(self):
        p = _DecodeRecorder(count=0)
        self._session(p)
        self.assertEqual(0, p.consulted)

    def test_armed_profiles_one_decode_step_and_keeps_its_logits(self):
        p = _DecodeRecorder(count=1, min_start=0, min_rows=1, skip=1)
        got = self._session(p)
        want = self._session(_DecodeRecorder(count=0))
        self.assertEqual([{"context_rows": [], "prompts": 0, "decode_rows": 1, "max_seq_len": 202}], p.steps)
        for g, w in zip(got, want):
            torch.testing.assert_close(g, w)

    def test_a_step_that_would_capture_is_never_profiled(self):
        p = _DecodeRecorder(count=1, min_start=0, min_rows=1, skip=0)
        self._session(p, would_capture=True)
        self.assertEqual((0, []), (p.consulted, p.steps))


class PromptScoreRouteTest(unittest.TestCase):
    """The prompt chunk's indexer score route is chosen at load per context bucket
    (`tnd.dsa_index.choose_prompt_score_routes`): DeepGEMM only where its output has
    the caller's shape, its top-k agrees with TND's up to bf16 ties, and it beats the
    margin. Timings and agreement results are injected; no GPU."""

    def test_choice_needs_shape_agreement_and_speed(self):
        from tnd import dsa_index as di
        ok = {"shape_ok": True, "agree": True, "rows": 8, "rows_differ": 1}
        cells = {1024: dict(ok, native_ms=1.0, dg_ms=0.5),             # faster, agrees
                 4096: dict(ok, native_ms=1.0, dg_ms=0.99),            # inside the margin
                 16384: dict(ok, native_ms=3.0, dg_ms=1.0, agree=False, rows_outside_band=2),
                 65536: {"shape_ok": False, "shape_why": "DeepGEMM returned (8, 65600)"},
                 262144: {"error": "RuntimeError: boom"}}
        table, why = di.choose_prompt_score_routes(cells, 0.97)
        self.assertEqual({1024: True, 4096: False, 16384: False, 65536: False, 262144: False}, table)
        self.assertIn("2 of 8 rows", why[16384])
        self.assertIn("65600", why[65536])
        self.assertTrue(di.prompt_dg_for(3000, table))                 # bucket 1024
        self.assertFalse(di.prompt_dg_for(5000, table))                # bucket 4096
        self.assertFalse(di.prompt_dg_for(512, table))                 # below every bucket
        self.assertFalse(di.prompt_dg_for(3000, {}))                   # nothing measured
        # the grid holds every doubling, so a context sits at most one doubling above the
        # point it reads (1x B200: 4k native, 16k DeepGEMM, and 12-16k contexts read 8k)
        g = di.PROMPT_CAL_CTX
        self.assertEqual(4096, g[0])
        self.assertTrue(all(b == 2 * a for a, b in zip(g, g[1:])))
        self.assertTrue(di.prompt_dg_for(14336 // 4, {1024: False, 2048: True, 4096: True}))
        self.assertEqual("dg", di.prompt_score_override({"TND_V4_PROMPT_SCORE": "dg"}))
        self.assertIsNone(di.prompt_score_override({"TND_V4_PROMPT_SCORE": "yes"}))
        self.assertIsNone(di.prompt_score_override({}))
        # agreement: a swap of two entries one bf16 step apart is a tie; a swap with
        # an entry far above the boundary, or with an invisible entry, is not
        s = torch.tensor([[4.0, 3.0, 2.0, 2.0 - 2.0 ** -8, -float("inf")]])
        a = s.clamp(min=0)
        nat = torch.tensor([[0, 1, 2]])
        self.assertTrue(di.prompt_selection_agrees(nat, torch.tensor([[0, 1, 3]]), s, a, 64)["agree"])
        self.assertFalse(di.prompt_selection_agrees(nat, torch.tensor([[0, 2, 3]]), s, a, 64)["agree"])
        self.assertFalse(di.prompt_selection_agrees(nat, torch.tensor([[0, 1, 4]]), s, a, 64)["agree"])


if __name__ == "__main__":
    unittest.main()


class SiteShapesTest(unittest.TestCase):
    """P6: a record may carry the op's input shapes; two copies of different
    tensors are two rows, and a record without shapes is unchanged."""

    def test_shapes_split_the_rows_and_are_optional(self):
        stack = ["tnd/models/x.py(10): f"]
        recs = [("aten::copy_", stack, [("direct_copy_kernel_cuda", 40.0)], [[8192, 4096], [8192, 4096]]),
                ("aten::copy_", stack, [("direct_copy_kernel_cuda", 2.0)], [[2048, 512], [2048, 512]]),
                ("aten::fill_", stack, [("FillFunctor", 5.0)])]
        s = cp.summarise_sites(recs, {})
        rows = {(r["op"], r.get("shapes")): r["ms"] for r in s["sites"]}
        self.assertAlmostEqual(0.04, rows[("aten::copy_", "8192x4096 | 8192x4096")])
        self.assertAlmostEqual(0.002, rows[("aten::copy_", "2048x512 | 2048x512")])
        self.assertIn(("aten::fill_", None), rows)
        self.assertEqual("8192x4096 | - | 3", cp._shapes_key([[8192, 4096], [], [3]]))
        self.assertEqual("", cp._shapes_key(None))



def test_stack_first_and_trace_from_env(monkeypatch):
    """`_STACK_FIRST` limits the stacks to the first N profiles; `_TRACE` arms the trace
    export with or without stacks (the CUDA-only profiles time the step's GPU gaps)."""
    from tnd.models.deepseek_v4_chunk_profile import ChunkProfiler
    monkeypatch.setenv("TND_V4_CHUNK_PROFILE", "4")
    monkeypatch.setenv("TND_V4_CHUNK_PROFILE_STACK", "1")
    monkeypatch.setenv("TND_V4_CHUNK_PROFILE_STACK_FIRST", "2")
    monkeypatch.setenv("TND_V4_CHUNK_PROFILE_TRACE", "1")
    p = ChunkProfiler.from_env()
    assert (p.remaining, p.stack, p.stack_first, p.trace, p.cpu) == (4, True, 2, True, False)
    monkeypatch.setenv("TND_V4_CHUNK_PROFILE_CPU", "1")
    assert ChunkProfiler.from_env().cpu
    monkeypatch.delenv("TND_V4_CHUNK_PROFILE_STACK_FIRST")
    monkeypatch.delenv("TND_V4_CHUNK_PROFILE_TRACE")
    p = ChunkProfiler.from_env()
    assert (p.stack_first, p.trace) == (0, False)


def test_max_start_keeps_the_probe_chunks_out():
    """`_MAX_START`: a context row past it does not qualify and uses no skip (the
    start-up memory probe walks 55 chunks of 16,384 rows from 16,384 on)."""
    from tnd.models.deepseek_v4_chunk_profile import ChunkProfiler
    p = ChunkProfiler(count=1, min_start=1, min_rows=512, skip=1, max_start=8192)
    assert p.step_info([16384], [311296]) is None and p.skip == 1     # the probe's chunk
    assert p.step_info([600, 2000], [2048, 0]) is None and p.skip == 0  # skipped
    assert p.step_info([2048, 1], [8192, 300]) is not None              # the bound itself


def test_min_segments_keeps_one_chunk_steps_out():
    """`_MIN_SEGMENTS`: a step of one later chunk (the start-up's 2,048-row price
    steps) does not qualify and uses no skip; the q_nc shape (5-7 rows) does."""
    from tnd.models.deepseek_v4_chunk_profile import ChunkProfiler
    p = ChunkProfiler(count=1, min_start=1, min_rows=512, skip=0, max_start=8192, min_segments=5)
    assert p.step_info([2048], [2048]) is None
    assert p.step_info([3000, 2500, 2048, 2200, 600, 1], [0, 0, 0, 0, 1500, 4000]) is not None
