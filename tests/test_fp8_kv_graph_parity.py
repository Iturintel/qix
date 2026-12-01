"""T-TRT-KV-FP8-GRAPHS graph parity gate.

Proves the new fp8 scale ABI (per-layer device tensor slice) survives CUDA
graph capture: a graph captured BEFORE calibration replays correctly AFTER
calibration writes new scales in-place into the backing tensor. Without the
fix this test would replay the stale 1.0 scales forever (the symptom that
produced 3.94% greedy agreement before PR #214).

Runs the in-tree paged_attention_v1 fp8 path twice on the same query + same
fp8 K/V data, with two scale tensors:
  1. Pre-calibration: scales = [1.0, 1.0]  — captured by the graph
  2. Post-calibration: scales = [k_calib, v_calib] written in-place
After graph replay (with the updated scales) the output MUST match an eager
run using k_calib / v_calib directly, byte-for-byte (same kernel, same
inputs, same scales — just delivered through a different read path).

Skips cleanly when CUDA / fp8 / the tnd_paged op are unavailable.
"""
import os
import sys
import unittest

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)
python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)


class TestFP8KVGraphParity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch not available")
        cls.torch = torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")
        if not hasattr(torch, "float8_e4m3fn"):
            raise unittest.SkipTest("torch.float8_e4m3fn not available")
        # Load the CUDA op library before checking for it — a bare hasattr()
        # is vacuous when nothing else in the process has imported it yet
        # (e.g. running this file standalone). Mirrors
        # tests/test_cascade_attention.py's _has_cascade_op().
        lib = os.environ.get("TND_PAGED_CUDA_LIB")
        if lib and os.path.exists(lib):
            try:
                torch.ops.load_library(lib)
            except Exception:
                pass
        else:
            try:
                import tnd.sampler  # noqa: F401  (loads libtnd_paged_cuda.so)
            except Exception:
                pass
        if not hasattr(torch.ops, "tnd_paged") \
                or not hasattr(torch.ops.tnd_paged, "paged_attention_v1"):
            raise unittest.SkipTest("tnd_paged.paged_attention_v1 not loaded")
        if not hasattr(torch.cuda, "CUDAGraph"):
            raise unittest.SkipTest("torch.cuda.CUDAGraph not available")

    def _run_v1_fp8(self, q, k_cache, v_cache, block_table, seq_lens, scale,
                    block_size, k_scale_t, v_scale_t):
        torch = self.torch
        out = torch.empty_like(q)
        torch.ops.tnd_paged.paged_attention_v1(
            out, q, k_cache, v_cache,
            block_table.to(torch.int32), seq_lens.to(torch.int32),
            float(scale), int(block_size),
            k_scale_t, v_scale_t,
        )
        return out

    def test_graph_replay_picks_up_recalibrated_scales(self):
        torch = self.torch
        device = "cuda"
        num_seqs, num_kv_heads, head_size = 2, 2, 64
        block_size, num_blocks = 16, 4
        num_heads = num_kv_heads  # no GQA

        torch.manual_seed(0)
        q = (torch.randn(num_seqs, num_heads, head_size, device=device,
                         dtype=torch.float16) * 0.5)
        k_fp16 = (torch.randn(num_blocks, num_kv_heads, block_size, head_size,
                              device=device, dtype=torch.float16) * 0.5)
        v_fp16 = (torch.randn(num_blocks, num_kv_heads, block_size, head_size,
                              device=device, dtype=torch.float16) * 0.5)

        # Calibrated scales for these tensors.
        k_calib = max(float(k_fp16.abs().max().item()), 1e-6) / 448.0
        v_calib = max(float(v_fp16.abs().max().item()), 1e-6) / 448.0
        # Bake the fp16 weights into the fp8 cache using the CALIBRATED scale
        # so the store is what production sees.
        k_fp8 = (k_fp16.float() / k_calib).to(torch.float8_e4m3fn)
        v_fp8 = (v_fp16.float() / v_calib).to(torch.float8_e4m3fn)

        block_table = (torch.arange(num_blocks, device=device, dtype=torch.int32)
                       .unsqueeze(0).expand(num_seqs, -1).contiguous())
        seq_lens = torch.tensor([num_blocks * block_size] * num_seqs,
                                device=device, dtype=torch.int32)
        scale = 1.0 / (head_size ** 0.5)

        # The backing scale tensors — length-1 each. Same backing tensor
        # mutated in-place between capture and replay (mimics calibration
        # writing through update_scales after init).
        k_scale_t = torch.tensor([1.0], device=device, dtype=torch.float32)
        v_scale_t = torch.tensor([1.0], device=device, dtype=torch.float32)

        # --- Eager reference with the calibrated scales already written ---
        k_scale_t.fill_(k_calib)
        v_scale_t.fill_(v_calib)
        eager_out = self._run_v1_fp8(q, k_fp8, v_fp8, block_table, seq_lens,
                                     scale, block_size, k_scale_t, v_scale_t)
        torch.cuda.synchronize()

        # --- Capture a graph with STALE scales (1.0) ---
        k_scale_t.fill_(1.0)
        v_scale_t.fill_(1.0)
        graph_out = torch.empty_like(q)
        # Warm up so the cublas/cudnn caches don't fire during capture.
        torch.ops.tnd_paged.paged_attention_v1(
            graph_out, q, k_fp8, v_fp8,
            block_table.to(torch.int32), seq_lens.to(torch.int32),
            float(scale), int(block_size), k_scale_t, v_scale_t,
        )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            torch.ops.tnd_paged.paged_attention_v1(
                graph_out, q, k_fp8, v_fp8,
                block_table.to(torch.int32), seq_lens.to(torch.int32),
                float(scale), int(block_size), k_scale_t, v_scale_t,
            )

        # --- Calibration: write the real scales IN-PLACE ---
        k_scale_t.fill_(k_calib)
        v_scale_t.fill_(v_calib)
        torch.cuda.synchronize()

        # --- Replay the captured graph; expect the new scales to be read ---
        graph_out.zero_()
        g.replay()
        torch.cuda.synchronize()

        # Must match the eager reference bit-for-bit (same inputs, same kernel,
        # same scales — only the source of the scale changed).
        diff = (eager_out.float() - graph_out.float()).abs()
        max_abs = float(diff.max().item())
        print(f"\n[fp8 graph parity] eager vs graph max_abs={max_abs}")
        # Bit-identical expected; allow 0 with a tiny epsilon for any
        # nondeterminism in fp8 dispatch ordering (none expected, but cheap).
        self.assertLessEqual(
            max_abs, 1e-6,
            f"graph replay diverged from eager (max_abs={max_abs}); "
            f"this means the captured kernel did NOT re-read the live scale "
            f"value behind k_scale_t/v_scale_t. T-TRT-KV-FP8-GRAPHS regression."
        )

    def test_graph_with_stale_scales_diverges_from_calibrated(self):
        """Sanity: WITHOUT the fix, replaying a captured graph with whatever
        scales were live at capture would NOT match the calibrated eager run.

        This test runs eager with stale scales (1.0) and asserts the eager
        output differs from the calibrated eager output — i.e. the scale value
        actually changes the kernel output materially. Without this, the parity
        test above would be trivially passing for the wrong reason.
        """
        torch = self.torch
        device = "cuda"
        num_seqs, num_kv_heads, head_size = 2, 2, 64
        block_size, num_blocks = 16, 4
        num_heads = num_kv_heads

        torch.manual_seed(0)
        q = (torch.randn(num_seqs, num_heads, head_size, device=device,
                         dtype=torch.float16) * 0.5)
        k_fp16 = (torch.randn(num_blocks, num_kv_heads, block_size, head_size,
                              device=device, dtype=torch.float16) * 0.5)
        v_fp16 = (torch.randn(num_blocks, num_kv_heads, block_size, head_size,
                              device=device, dtype=torch.float16) * 0.5)

        k_calib = max(float(k_fp16.abs().max().item()), 1e-6) / 448.0
        v_calib = max(float(v_fp16.abs().max().item()), 1e-6) / 448.0
        k_fp8 = (k_fp16.float() / k_calib).to(torch.float8_e4m3fn)
        v_fp8 = (v_fp16.float() / v_calib).to(torch.float8_e4m3fn)

        block_table = (torch.arange(num_blocks, device=device, dtype=torch.int32)
                       .unsqueeze(0).expand(num_seqs, -1).contiguous())
        seq_lens = torch.tensor([num_blocks * block_size] * num_seqs,
                                device=device, dtype=torch.int32)
        scale = 1.0 / (head_size ** 0.5)

        stale_k = torch.tensor([1.0], device=device, dtype=torch.float32)
        stale_v = torch.tensor([1.0], device=device, dtype=torch.float32)
        calib_k = torch.tensor([k_calib], device=device, dtype=torch.float32)
        calib_v = torch.tensor([v_calib], device=device, dtype=torch.float32)

        out_stale = self._run_v1_fp8(q, k_fp8, v_fp8, block_table, seq_lens,
                                     scale, block_size, stale_k, stale_v)
        out_calib = self._run_v1_fp8(q, k_fp8, v_fp8, block_table, seq_lens,
                                     scale, block_size, calib_k, calib_v)
        diff = (out_stale.float() - out_calib.float()).abs().max().item()
        # The fp8 dynamic range is ~[-448, 448]; with a calibrated scale
        # ~max/448 the recovered values are ~the originals (small max_abs).
        # With stale 1.0 scales the dequant multiplies fp8 e4m3 magnitudes by
        # 1.0 (no recovery), so values are very different. Expect substantial
        # divergence — the assertion is just "materially different".
        self.assertGreater(
            diff, 0.05,
            f"stale-vs-calibrated eager diff was only {diff:.4g}; the test "
            f"data does not exercise the scale value meaningfully, so the "
            f"parity assertion in the sibling test is not informative."
        )


if __name__ == "__main__":
    unittest.main()
