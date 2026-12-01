"""P2 tests: FlashInfer decode/paged-prefill over FP8 KV.

Per the fp8-KV FlashInfer design (P2 of its perf work). Three scopes:

  (a) TestFP8FlashInferDecodeParity — GPU+flashinfer-gated. Same random K/V
      written to an fp16 cache and an fp8 cache (calibrated scale, mirrors
      test_fp8_decode_kernel.py's quantize pattern); compares FlashInfer-fp8
      decode (FlashInferDecodeRunner(kv_dtype=float8_e4m3fn)) against both the
      fp16 reference and the in-tree v1-fp8 kernel (paged_attention_v1 with
      per-layer scale tensors).

  (b) TestFP8FlashInferPrefillParity — GPU+flashinfer-gated. A 2-request
      shared-prefix batch (one prefix block shared by both rows, one "own"
      block per row) through FlashInferPrefillRunner's paged-prefill path,
      fp8 cache vs fp16-equivalent cache.

  (c) TestFP8FlashInferProbeCPUSafe — no GPU required. Injects a stub
      `flashinfer` module into sys.modules to exercise
      FlashInferDecodeRunner/FlashInferPrefillRunner construction without a
      real FlashInfer install or CUDA device. The ctor-time
      inspect.signature capability check on wrapper.run() was REMOVED (it
      false-negatived on **kwargs dispatchers): construction now succeeds
      regardless of whether the stub's run() declares k_scale/v_scale —
      only the fp16/bf16 compute-dtype assert still raises here. Covers
      both FlashInferDecodeRunner and FlashInferPrefillRunner.

      NOTE: this only tests the raw runner constructors raising/succeeding —
      the REAL fp8 capability probe (construct, prepare(), and run_only()
      against a tiny fp8 PagedKVCache, requiring finite output) now lives in
      model_runner_base.py's attach path and needs a loaded model; it is
      exercised on the A100 (plan P0/P2 exit criteria), not re-mocked here.

  (d) TestFP8FlashInferGraphRecapture — GPU+flashinfer-gated. §2.6: a
      captured FI-fp8 decode bakes k_scale/v_scale as plain Python floats
      (unlike the v1 kernel's pointer-stable GPU-tensor-slice scale), so a
      stale graph does NOT pick up a later `update_scales()`; only a fresh
      capture does. Mirrors test_fp8_kv_graph_parity.py's raw
      capture/mutate/replay pattern but drives FlashInferDecodeRunner
      instead of the in-tree v1 kernel, and additionally proves the
      recapture (not just the staleness).

Tolerances mirror test_fp8_decode_kernel.py's plan-spec gate: max_abs < 0.05
vs the fp16 reference. FI-fp8 vs v1-fp8 (decode only — there is no in-tree
paged-prefill kernel to compare (b) against) uses the tighter <0.02 bound
since both read the identical fp8 bytes/scale and should agree to within
FlashInfer's vs. TND's kernel-internal accumulation order only.
"""
import os
import sys
import types
import unittest

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)
python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)


def _gpu_flashinfer_reason():
    """Returns None if the (a)/(b) gates are satisfied, else a skip reason."""
    try:
        import torch
    except ImportError:
        return "torch not available"
    if not torch.cuda.is_available():
        return "CUDA not available"
    if not hasattr(torch, "float8_e4m3fn"):
        return "torch.float8_e4m3fn not available"
    if not hasattr(torch.ops, "tnd_paged") or not hasattr(torch.ops.tnd_paged, "paged_attention_v1"):
        return "tnd_paged.paged_attention_v1 not loaded"
    try:
        from tnd.flashinfer_attention import flashinfer_available
    except ImportError as e:
        return f"tnd.flashinfer_attention import failed: {e}"
    if not flashinfer_available():
        return "flashinfer-python not installed"
    return None


_GPU_SKIP_REASON = _gpu_flashinfer_reason()


@unittest.skipUnless(_GPU_SKIP_REASON is None, _GPU_SKIP_REASON or "")
class TestFP8FlashInferDecodeParity(unittest.TestCase):
    """(a) FI-fp8 decode vs v1-fp8 decode vs fp16 reference."""

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch

    def _run_v1(self, query, key_cache, value_cache, block_table, seq_lens,
                scale, block_size, k_scale=None, v_scale=None):
        """Mirrors test_fp8_decode_kernel.py's `_run_v1` helper exactly."""
        torch = self.torch
        out = torch.empty_like(query)
        if k_scale is None:
            torch.ops.tnd_paged.paged_attention_v1(
                out, query, key_cache, value_cache,
                block_table.to(torch.int32), seq_lens.to(torch.int32),
                float(scale), int(block_size),
            )
        else:
            k_t = torch.tensor([float(k_scale)], device=query.device, dtype=torch.float32)
            v_t = torch.tensor([float(v_scale)], device=query.device, dtype=torch.float32)
            torch.ops.tnd_paged.paged_attention_v1(
                out, query, key_cache, value_cache,
                block_table.to(torch.int32), seq_lens.to(torch.int32),
                float(scale), int(block_size), k_t, v_t,
            )
        torch.cuda.synchronize()
        return out

    def test_fi_fp8_decode_matches_v1_fp8_and_fp16_reference(self):
        torch = self.torch
        from tnd.flashinfer_attention import FlashInferDecodeRunner
        from tnd.kv_cache import PagedKVCache

        device = "cuda"
        num_seqs = 2
        num_kv_heads = 2
        num_qo_heads = 2  # no GQA — simplest case, mirrors test_fp8_decode_kernel.py
        head_size = 64    # (64, 16) is in FLASHINFER_SUPPORTED
        block_size = 16
        num_blocks = 4

        torch.manual_seed(0)
        q = (torch.randn(num_seqs, num_qo_heads, head_size, device=device,
                         dtype=torch.float16) * 0.5)
        k_fp16 = (torch.randn(num_blocks, num_kv_heads, block_size, head_size,
                              device=device, dtype=torch.float16) * 0.5)
        v_fp16 = (torch.randn(num_blocks, num_kv_heads, block_size, head_size,
                              device=device, dtype=torch.float16) * 0.5)

        # Calibrated scale (max -> 448), same convention as reshape_and_cache.
        k_max = float(k_fp16.abs().max().item())
        v_max = float(v_fp16.abs().max().item())
        k_scale = max(k_max, 1e-6) / 448.0
        v_scale = max(v_max, 1e-6) / 448.0
        k_fp8 = (k_fp16.float() / k_scale).to(torch.float8_e4m3fn)
        v_fp8 = (v_fp16.float() / v_scale).to(torch.float8_e4m3fn)

        block_table = torch.arange(num_blocks, device=device, dtype=torch.int32) \
            .unsqueeze(0).expand(num_seqs, -1).contiguous()
        seq_lens = torch.tensor([num_blocks * block_size] * num_seqs,
                                device=device, dtype=torch.int32)
        scale = 1.0 / (head_size ** 0.5)

        # Reference: fp16 cache, in-tree v1 kernel, no scales.
        out_fp16 = self._run_v1(q, k_fp16, v_fp16, block_table, seq_lens,
                                scale, block_size)
        # v1-fp8: fp8 cache, in-tree v1 kernel, calibrated scales.
        out_v1_fp8 = self._run_v1(q, k_fp8, v_fp8, block_table, seq_lens,
                                  scale, block_size, k_scale, v_scale)

        # FI-fp8: PagedKVCache wrapping the SAME fp8 bytes; FlashInferDecodeRunner
        # reads kv_cache.cache[layer,0/1] exactly like model_runner does.
        kv_cache = PagedKVCache(
            num_layers=1, num_kv_heads=num_kv_heads, head_dim=head_size,
            num_blocks=num_blocks, block_size=block_size,
            dtype=torch.float8_e4m3fn, device=device,
        )
        kv_cache.cache[0, 0].copy_(k_fp8)
        kv_cache.cache[0, 1].copy_(v_fp8)
        kv_cache.update_scales([k_scale], [v_scale])

        runner = FlashInferDecodeRunner(
            max_num_seqs=num_seqs, max_blocks_per_seq=num_blocks, page_size=block_size,
            num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads, head_dim=head_size,
            dtype=torch.float16, device=device, enable_cuda_graph=False,
            kv_dtype=torch.float8_e4m3fn,
        )
        runner.prepare(block_table, seq_lens, scale)
        out_fi_fp8 = runner.run_only(q, kv_cache, layer_idx=0)
        torch.cuda.synchronize()

        diff_ref = (out_fp16.float() - out_fi_fp8.float()).abs()
        max_abs_ref = float(diff_ref.max().item())
        diff_v1 = (out_v1_fp8.float() - out_fi_fp8.float()).abs()
        max_abs_v1 = float(diff_v1.max().item())

        print(f"\n[FI-fp8 decode] vs fp16 ref max_abs={max_abs_ref:.4f}; "
              f"vs v1-fp8 max_abs={max_abs_v1:.4f}  k_scale={k_scale:.6f} "
              f"v_scale={v_scale:.6f}")
        self.assertLess(max_abs_ref, 0.05,
                        f"FI-fp8 vs fp16 reference max-abs {max_abs_ref} exceeds plan gate 0.05")
        self.assertLess(max_abs_v1, 0.02,
                        f"FI-fp8 vs v1-fp8 max-abs {max_abs_v1} exceeds gate 0.02")


@unittest.skipUnless(_GPU_SKIP_REASON is None, _GPU_SKIP_REASON or "")
class TestFP8FlashInferPrefillParity(unittest.TestCase):
    """(b) FI-fp8 paged-prefill over a shared-prefix batch vs fp16 equivalent."""

    def test_fi_fp8_paged_prefill_shared_prefix_matches_fp16(self):
        import torch
        from tnd.flashinfer_attention import FlashInferPrefillRunner, build_verify_qo_indptr
        from tnd.kv_cache import PagedKVCache

        device = "cuda"
        num_kv_heads = 2
        num_qo_heads = 2       # no GQA
        head_size = 64         # (64, 16) is in FLASHINFER_SUPPORTED
        block_size = 16
        K = 1                  # K+1 = 2 new query tokens per row
        prefix_len = block_size  # one full shared prefix block
        full_seq_len = prefix_len + (K + 1)  # 18 -> 2 blocks/row
        max_blocks_per_seq = 2

        # block 0 = shared prefix (both rows read it); block 1 = row A's own
        # continuation; block 2 = row B's own continuation.
        num_blocks = 3
        torch.manual_seed(7)
        k_fp16 = (torch.randn(num_blocks, num_kv_heads, block_size, head_size,
                              device=device, dtype=torch.float16) * 0.5)
        v_fp16 = (torch.randn(num_blocks, num_kv_heads, block_size, head_size,
                              device=device, dtype=torch.float16) * 0.5)

        k_max = float(k_fp16.abs().max().item())
        v_max = float(v_fp16.abs().max().item())
        k_scale = max(k_max, 1e-6) / 448.0
        v_scale = max(v_max, 1e-6) / 448.0
        k_fp8 = (k_fp16.float() / k_scale).to(torch.float8_e4m3fn)
        v_fp8 = (v_fp16.float() / v_scale).to(torch.float8_e4m3fn)

        kv_fp16 = PagedKVCache(
            num_layers=1, num_kv_heads=num_kv_heads, head_dim=head_size,
            num_blocks=num_blocks, block_size=block_size,
            dtype=torch.float16, device=device,
        )
        kv_fp16.cache[0, 0].copy_(k_fp16)
        kv_fp16.cache[0, 1].copy_(v_fp16)

        kv_fp8 = PagedKVCache(
            num_layers=1, num_kv_heads=num_kv_heads, head_dim=head_size,
            num_blocks=num_blocks, block_size=block_size,
            dtype=torch.float8_e4m3fn, device=device,
        )
        kv_fp8.cache[0, 0].copy_(k_fp8)
        kv_fp8.cache[0, 1].copy_(v_fp8)
        kv_fp8.update_scales([k_scale], [v_scale])

        # 2 verify rows, K+1=2 query tokens each, packed contiguously.
        torch.manual_seed(11)
        query = (torch.randn(2 * (K + 1), num_qo_heads, head_size, device=device,
                             dtype=torch.float16) * 0.5)

        # Row A -> blocks [0, 1]; row B -> blocks [0, 2]. Shared prefix block 0.
        block_table = torch.tensor([[0, 1], [0, 2]], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([full_seq_len, full_seq_len], dtype=torch.int32, device=device)
        qo_indptr = build_verify_qo_indptr(num_verify=2, K=K, device=device)
        scale = 1.0 / (head_size ** 0.5)

        runner_fp16 = FlashInferPrefillRunner(
            max_num_seqs=2, max_blocks_per_seq=max_blocks_per_seq, page_size=block_size,
            num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads, head_dim=head_size,
            dtype=torch.float16, device=device, enable_cuda_graph=False,
        )
        runner_fp16.prepare(block_table, seq_lens, qo_indptr, scale=scale)
        out_fp16 = runner_fp16.run_only(query, kv_fp16, layer_idx=0)

        runner_fp8 = FlashInferPrefillRunner(
            max_num_seqs=2, max_blocks_per_seq=max_blocks_per_seq, page_size=block_size,
            num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads, head_dim=head_size,
            dtype=torch.float16, device=device, enable_cuda_graph=False,
            kv_dtype=torch.float8_e4m3fn,
        )
        runner_fp8.prepare(block_table, seq_lens, qo_indptr, scale=scale)
        out_fp8 = runner_fp8.run_only(query, kv_fp8, layer_idx=0)
        torch.cuda.synchronize()

        diff = (out_fp16.float() - out_fp8.float()).abs()
        max_abs = float(diff.max().item())
        print(f"\n[FI-fp8 paged-prefill, shared-prefix] max_abs={max_abs:.4f} "
              f"k_scale={k_scale:.6f} v_scale={v_scale:.6f}")
        self.assertLess(max_abs, 0.05,
                        f"FI-fp8 paged-prefill vs fp16 max-abs {max_abs} exceeds plan gate 0.05")


@unittest.skipUnless(_GPU_SKIP_REASON is None, _GPU_SKIP_REASON or "")
class TestFP8FlashInferGraphRecapture(unittest.TestCase):
    """(d) Design §2.6: FI-fp8 decode captured INSIDE a CUDA graph bakes
    per-layer k_scale/v_scale as plain Python floats (FlashInferDecodeRunner.
    run_only reads kv_cache.k_scale_cpu[layer_idx] at call time) — NOT a
    pointer-stable GPU-tensor-slice like the v1 kernel arm's scale. So a
    replay of an already-captured graph does NOT pick up a later
    update_scales(); only a fresh capture (reading the live k_scale_cpu at
    ITS capture time) does. This is the correctness argument for
    CUDAGraphRunner.run()'s versioned recapture: drop + lazily recapture the
    FI bank whenever kv_cache.scales_version has moved past what was baked
    at the last capture.
    """

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        if not hasattr(torch.cuda, "CUDAGraph"):
            raise unittest.SkipTest("torch.cuda.CUDAGraph not available")

    def _capture(self, runner, query, kv_cache, out_buf):
        """Warmup on a side stream + capture run_only() into a fresh graph
        (mirrors cuda_graph.py's _capture_fi warmup/capture discipline)."""
        torch = self.torch
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                out_buf.copy_(runner.run_only(query, kv_cache, layer_idx=0))
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_buf.copy_(runner.run_only(query, kv_cache, layer_idx=0))
        return graph

    def test_recapture_after_update_scales_matches_new_eager_scales(self):
        torch = self.torch
        from tnd.flashinfer_attention import FlashInferDecodeRunner
        from tnd.kv_cache import PagedKVCache

        device = "cuda"
        num_seqs, num_kv_heads, num_qo_heads = 2, 2, 2
        head_size, block_size, num_blocks = 64, 16, 4

        torch.manual_seed(3)
        q = (torch.randn(num_seqs, num_qo_heads, head_size, device=device,
                         dtype=torch.float16) * 0.5)
        # Small magnitudes so a direct fp8 cast (no pre-scaling) is lossy but
        # finite — this test only cares about scale THREADING, not
        # quantization accuracy (that's TestFP8FlashInferDecodeParity above).
        k_fp8 = (torch.randn(num_blocks, num_kv_heads, block_size, head_size,
                             device=device, dtype=torch.float16) * 0.5).to(
            torch.float8_e4m3fn)
        v_fp8 = (torch.randn(num_blocks, num_kv_heads, block_size, head_size,
                             device=device, dtype=torch.float16) * 0.5).to(
            torch.float8_e4m3fn)

        kv_cache = PagedKVCache(
            num_layers=1, num_kv_heads=num_kv_heads, head_dim=head_size,
            num_blocks=num_blocks, block_size=block_size,
            dtype=torch.float8_e4m3fn, device=device,
        )
        kv_cache.cache[0, 0].copy_(k_fp8)
        kv_cache.cache[0, 1].copy_(v_fp8)
        self.assertEqual(kv_cache.scales_version, 0, "fresh cache starts at version 0")

        block_table = (torch.arange(num_blocks, device=device, dtype=torch.int32)
                       .unsqueeze(0).expand(num_seqs, -1).contiguous())
        seq_lens = torch.tensor([num_blocks * block_size] * num_seqs,
                                device=device, dtype=torch.int32)
        scale = 1.0 / (head_size ** 0.5)

        runner = FlashInferDecodeRunner(
            max_num_seqs=num_seqs, max_blocks_per_seq=num_blocks, page_size=block_size,
            num_qo_heads=num_qo_heads, num_kv_heads=num_kv_heads, head_dim=head_size,
            dtype=torch.float16, device=device, enable_cuda_graph=True,
            kv_dtype=torch.float8_e4m3fn,
        )
        graph_out = torch.zeros_like(q)

        # --- Capture at scales_version=0 (default 1.0 scales baked in). ---
        runner.prepare(block_table, seq_lens, scale)
        g_v0 = self._capture(runner, q, kv_cache, graph_out)

        graph_out.zero_()
        g_v0.replay()
        torch.cuda.synchronize()
        out_v0_graph = graph_out.clone()

        runner.prepare(block_table, seq_lens, scale)
        out_v0_eager = runner.run_only(q, kv_cache, layer_idx=0)
        torch.cuda.synchronize()
        self.assertLessEqual(
            (out_v0_graph.float() - out_v0_eager.float()).abs().max().item(), 1e-6,
            "freshly captured FI-fp8 graph must match eager at the scales "
            "baked at capture time",
        )

        # --- Recalibrate: scales double, scales_version increments. ---
        kv_cache.update_scales([2.0], [2.0])
        self.assertEqual(kv_cache.scales_version, 1, "update_scales must increment scales_version")

        runner.prepare(block_table, seq_lens, scale)
        out_v1_eager = runner.run_only(q, kv_cache, layer_idx=0)
        torch.cuda.synchronize()

        # --- Replaying the STALE graph (no recapture) must NOT reflect the
        # new scales — proves the float really is baked at capture, i.e.
        # recapture is necessary. ---
        graph_out.zero_()
        g_v0.replay()
        torch.cuda.synchronize()
        stale_diff = (graph_out.float() - out_v1_eager.float()).abs().max().item()
        self.assertGreater(
            stale_diff, 0.05,
            f"stale FI-fp8 graph unexpectedly matched the new-scale eager "
            f"output (diff={stale_diff:.4g}); the test data does not "
            f"exercise the scale value meaningfully.",
        )

        # --- Recapture: what CUDAGraphRunner.run()'s versioned drop +
        # lazy-recapture produces on the next bucket miss. A fresh capture
        # reads kv_cache.k_scale_cpu at THIS capture time (now doubled). ---
        runner.prepare(block_table, seq_lens, scale)
        g_v1 = self._capture(runner, q, kv_cache, graph_out)

        graph_out.zero_()
        g_v1.replay()
        torch.cuda.synchronize()
        recapture_diff = (graph_out.float() - out_v1_eager.float()).abs().max().item()
        print(f"\n[FI-fp8 graph recapture] stale_diff={stale_diff:.4f} "
              f"recapture_diff={recapture_diff:.6f}")
        self.assertLessEqual(
            recapture_diff, 1e-6,
            f"recaptured FI-fp8 graph diverged from eager at the NEW scales "
            f"(max_abs={recapture_diff}); recapture did not pick up "
            f"update_scales().",
        )


def _make_stub_flashinfer(run_has_scale_kwargs: bool) -> types.ModuleType:
    """Minimal fake `flashinfer` module — just enough surface for
    FlashInferDecodeRunner/FlashInferPrefillRunner's __init__ + ctor-time
    capability probe (inspect.signature on wrapper.run) to run without a real
    FlashInfer install or CUDA device. `run()` itself is never called here —
    only its *signature* is inspected — so the stub body is a stub.
    """
    mod = types.ModuleType("flashinfer")

    if run_has_scale_kwargs:
        def run(self, query, paged_kv_cache, k_scale=1.0, v_scale=1.0, *a, **kw):
            raise NotImplementedError("stub run() is never meant to execute")
    else:
        def run(self, query, paged_kv_cache, *a, **kw):
            raise NotImplementedError("stub run() is never meant to execute")

    class _StubWrapperBase:
        def __init__(self, *a, **kw):
            pass

        def plan(self, *a, **kw):
            pass

    _StubWrapperBase.run = run

    class BatchDecodeWithPagedKVCacheWrapper(_StubWrapperBase):
        pass

    class BatchPrefillWithPagedKVCacheWrapper(_StubWrapperBase):
        pass

    mod.BatchDecodeWithPagedKVCacheWrapper = BatchDecodeWithPagedKVCacheWrapper
    mod.BatchPrefillWithPagedKVCacheWrapper = BatchPrefillWithPagedKVCacheWrapper
    return mod


class TestFP8FlashInferProbeCPUSafe(unittest.TestCase):
    """(c) Runner-construction behavior under fp8 kv_dtype — no GPU needed.

    A stub `flashinfer` module is injected into sys.modules for the duration
    of each test (restored in `finally`), so these run on CPU-only torch
    builds with no real FlashInfer install. Construction only raises for
    flashinfer-absent and the fp16/bf16 compute-dtype assert; a stub run()
    lacking k_scale/v_scale no longer raises here (FIX B removed the
    ctor-time signature probe — see model_runner_base.py for where the real
    fp8 capability probe now lives).
    """

    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch not available")
        cls.torch = torch
        if not hasattr(torch, "float8_e4m3fn"):
            raise unittest.SkipTest("torch.float8_e4m3fn not available")

    def _patched(self, run_has_scale_kwargs):
        """Context manager: flashinfer_available()=True + stub module injected."""
        import contextlib
        import tnd.flashinfer_attention as fi

        @contextlib.contextmanager
        def _cm():
            old_avail = fi._flashinfer_available
            old_mod = sys.modules.get("flashinfer")
            fi._flashinfer_available = True
            sys.modules["flashinfer"] = _make_stub_flashinfer(run_has_scale_kwargs)
            try:
                yield fi
            finally:
                fi._flashinfer_available = old_avail
                if old_mod is not None:
                    sys.modules["flashinfer"] = old_mod
                else:
                    sys.modules.pop("flashinfer", None)

        return _cm()

    def test_flashinfer_not_installed_raises_regardless_of_kv_dtype(self):
        """Pre-existing behavior (unchanged by P2): no flashinfer install ->
        RuntimeError at construction, fp8 or not — the check that gates this
        runs before `import flashinfer`, so no stub is needed here."""
        import tnd.flashinfer_attention as fi
        torch = self.torch
        old_avail = fi._flashinfer_available
        fi._flashinfer_available = False
        try:
            with self.assertRaises(RuntimeError):
                fi.FlashInferDecodeRunner(
                    max_num_seqs=1, max_blocks_per_seq=1, page_size=16,
                    num_qo_heads=2, num_kv_heads=2, head_dim=64,
                    dtype=torch.float16, device="cpu",
                    kv_dtype=torch.float8_e4m3fn,
                )
        finally:
            fi._flashinfer_available = old_avail

    def test_fp8_kv_dtype_requires_fp16_or_bf16_compute_dtype(self):
        torch = self.torch
        with self._patched(run_has_scale_kwargs=True) as fi:
            with self.assertRaises(AssertionError):
                fi.FlashInferDecodeRunner(
                    max_num_seqs=1, max_blocks_per_seq=1, page_size=16,
                    num_qo_heads=2, num_kv_heads=2, head_dim=64,
                    dtype=torch.float32,  # not fp16/bf16 — fa2 fp8-KV constraint
                    device="cpu",
                    kv_dtype=torch.float8_e4m3fn,
                )

    def test_decode_runner_constructs_even_without_scale_kwargs_stub(self):
        """New contract (FIX B): the ctor no longer inspects wrapper.run()'s
        signature, so a stub lacking k_scale/v_scale no longer raises at
        construction — failure (if any) now surfaces at run/probe time
        (see model_runner_base.py's attach-time probe)."""
        torch = self.torch
        with self._patched(run_has_scale_kwargs=False) as fi:
            runner = fi.FlashInferDecodeRunner(
                max_num_seqs=1, max_blocks_per_seq=1, page_size=16,
                num_qo_heads=2, num_kv_heads=2, head_dim=64,
                dtype=torch.float16, device="cpu",
                kv_dtype=torch.float8_e4m3fn,
            )
            self.assertIs(runner._kv_dtype, torch.float8_e4m3fn)

    def test_decode_runner_new_flashinfer_with_scale_kwargs_constructs(self):
        torch = self.torch
        with self._patched(run_has_scale_kwargs=True) as fi:
            runner = fi.FlashInferDecodeRunner(
                max_num_seqs=1, max_blocks_per_seq=1, page_size=16,
                num_qo_heads=2, num_kv_heads=2, head_dim=64,
                dtype=torch.float16, device="cpu",
                kv_dtype=torch.float8_e4m3fn,
            )
            self.assertIs(runner._kv_dtype, torch.float8_e4m3fn)

    def test_prefill_runner_constructs_even_without_scale_kwargs_stub(self):
        """New contract (FIX B): mirrors
        test_decode_runner_constructs_even_without_scale_kwargs_stub for the
        prefill runner."""
        torch = self.torch
        with self._patched(run_has_scale_kwargs=False) as fi:
            runner = fi.FlashInferPrefillRunner(
                max_num_seqs=1, max_blocks_per_seq=1, page_size=16,
                num_qo_heads=2, num_kv_heads=2, head_dim=64,
                dtype=torch.float16, device="cpu",
                kv_dtype=torch.float8_e4m3fn,
            )
            self.assertIs(runner._kv_dtype, torch.float8_e4m3fn)

    def test_prefill_runner_new_flashinfer_with_scale_kwargs_constructs(self):
        torch = self.torch
        with self._patched(run_has_scale_kwargs=True) as fi:
            runner = fi.FlashInferPrefillRunner(
                max_num_seqs=1, max_blocks_per_seq=1, page_size=16,
                num_qo_heads=2, num_kv_heads=2, head_dim=64,
                dtype=torch.float16, device="cpu",
                kv_dtype=torch.float8_e4m3fn,
            )
            self.assertIs(runner._kv_dtype, torch.float8_e4m3fn)

    def test_non_fp8_kv_dtype_unaffected_by_stub(self):
        """kv_dtype=None (the "auto" / non-fp8 path) never probes run()'s
        signature — byte-identical construction whether or not the installed
        flashinfer supports fp8 scale kwargs."""
        torch = self.torch
        with self._patched(run_has_scale_kwargs=False) as fi:
            runner = fi.FlashInferDecodeRunner(
                max_num_seqs=1, max_blocks_per_seq=1, page_size=16,
                num_qo_heads=2, num_kv_heads=2, head_dim=64,
                dtype=torch.float16, device="cpu",
            )
            self.assertIs(runner._kv_dtype, torch.float16)


if __name__ == "__main__":
    unittest.main()
