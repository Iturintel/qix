"""B1-P4 host tests for the FP8 KV calibration module.

No GPU, no model load — exercises `update_scales` + scale-math invariants
with a synthetic mock LLM.
"""
import sys
import os
import unittest

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)
python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)


class TestPagedKVCacheUpdateScales(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch not available")
        cls.torch = torch

    def test_update_scales_writes_cpu_and_gpu_mirrors(self):
        from tnd.kv_cache import PagedKVCache
        torch = self.torch
        kv = PagedKVCache(num_layers=4, num_kv_heads=2, head_dim=8,
                          num_blocks=4, block_size=4,
                          dtype=torch.float32, device="cpu")
        # Initially all-ones.
        self.assertEqual(kv.k_scale_cpu, [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(kv.v_scale_cpu, [1.0, 1.0, 1.0, 1.0])
        self.assertTrue(torch.all(kv.k_scale == 1.0))

        # Update with new scales.
        new_k = [0.1, 0.2, 0.3, 0.4]
        new_v = [0.05, 0.15, 0.25, 0.35]
        kv.update_scales(new_k, new_v)

        # CPU mirror matches.
        self.assertEqual(kv.k_scale_cpu, new_k)
        self.assertEqual(kv.v_scale_cpu, new_v)
        # GPU tensor matches (sync = float32 exact).
        self.assertTrue(torch.allclose(kv.k_scale, torch.tensor(new_k, dtype=torch.float32)))
        self.assertTrue(torch.allclose(kv.v_scale, torch.tensor(new_v, dtype=torch.float32)))

    def test_update_scales_rejects_wrong_length(self):
        from tnd.kv_cache import PagedKVCache
        kv = PagedKVCache(num_layers=4, num_kv_heads=2, head_dim=8,
                          num_blocks=4, block_size=4,
                          dtype=self.torch.float32, device="cpu")
        with self.assertRaises(ValueError):
            kv.update_scales([0.1, 0.2], [0.3, 0.4])  # length 2 != 4

    def test_update_scales_accepts_torch_tensors(self):
        from tnd.kv_cache import PagedKVCache
        torch = self.torch
        kv = PagedKVCache(num_layers=3, num_kv_heads=2, head_dim=8,
                          num_blocks=4, block_size=4,
                          dtype=torch.float32, device="cpu")
        # Use values that round-trip cleanly through float32: powers of 2 or
        # exact dyadic fractions. fp32 doesn't store 0.6 exactly so a tensor
        # round-trip would fail an EQ check on those.
        kv.update_scales(torch.tensor([0.5, 0.625, 0.75]),
                         torch.tensor([0.875, 1.0, 1.125]))
        self.assertEqual(kv.k_scale_cpu, [0.5, 0.625, 0.75])
        self.assertEqual(kv.v_scale_cpu, [0.875, 1.0, 1.125])


class TestCalibrationMath(unittest.TestCase):
    """Test the scale math without instantiating a model."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch not available")
        cls.torch = torch

    def test_fp8_max_constant(self):
        from tnd.calibrate_kv import FP8_E4M3_MAX
        self.assertEqual(FP8_E4M3_MAX, 448.0)

    def test_calibration_with_mock_model(self):
        """End-to-end calibration using a fake model + fake LLM wrapper.

        The mock model has 2 self_attn-style modules each with k_proj / v_proj
        as `nn.Linear`. `calibrate_kv_scales` should hook them, capture the
        absolute max of each projection's output on the calibration forward,
        and write the resulting scales into kv_cache.
        """
        from tnd.kv_cache import PagedKVCache
        from tnd.calibrate_kv import calibrate_kv_scales, FP8_E4M3_MAX
        torch = self.torch

        class MockAttn(torch.nn.Module):
            def __init__(self, dim, k_gain, v_gain):
                super().__init__()
                self.k_proj = torch.nn.Linear(dim, dim, bias=False)
                self.v_proj = torch.nn.Linear(dim, dim, bias=False)
                # Fix weights to known signal so max is deterministic.
                with torch.no_grad():
                    self.k_proj.weight.zero_(); self.k_proj.weight.fill_diagonal_(k_gain)
                    self.v_proj.weight.zero_(); self.v_proj.weight.fill_diagonal_(v_gain)
            def forward(self, x):
                return self.k_proj(x), self.v_proj(x)

        class MockModel(torch.nn.Module):
            def __init__(self, dim, num_layers):
                super().__init__()
                self.layers = torch.nn.ModuleList([
                    type("Block", (torch.nn.Module,), {})()  # bare nn.Module per layer
                    for _ in range(num_layers)
                ])
                # Build per-layer self_attn modules with progressively larger gain.
                for i, layer in enumerate(self.layers):
                    layer.self_attn = MockAttn(dim, k_gain=1.0 + i, v_gain=2.0 + i)
                    layer.add_module("self_attn", layer.self_attn)
            def forward(self, x):
                # Drive every layer's k_proj/v_proj so the hooks fire.
                for layer in self.layers:
                    _ = layer.self_attn(x)
                return x

        DIM = 4
        NUM_LAYERS = 2
        model = MockModel(DIM, NUM_LAYERS)
        kv = PagedKVCache(num_layers=NUM_LAYERS, num_kv_heads=2, head_dim=DIM,
                          num_blocks=4, block_size=4,
                          dtype=torch.float32, device="cpu")

        class MockRunner:
            def __init__(self, m, c):
                self.model = m
                self.kv_cache = c

        class MockLLM:
            def __init__(self, runner):
                self.model_runner = runner
                self._calibration_input = torch.ones(1, DIM)
            def generate(self, prompts, max_new_tokens=1):
                # Drive the model with a known input so the hooks fire.
                _ = self.model_runner.model(self._calibration_input)

        runner = MockRunner(model, kv)
        llm = MockLLM(runner)

        k_scales, v_scales = calibrate_kv_scales(
            llm, ["p0", "p1"], num_batches=2, verbose=False
        )

        # The fixed diagonal weights mean k_proj(ones)[i] == k_gain, so abs-max
        # per layer is k_gain. Scale = k_gain / 448.
        for i in range(NUM_LAYERS):
            self.assertAlmostEqual(k_scales[i], (1.0 + i) / FP8_E4M3_MAX, places=6)
            self.assertAlmostEqual(v_scales[i], (2.0 + i) / FP8_E4M3_MAX, places=6)
        # And the cache picked them up.
        self.assertAlmostEqual(kv.k_scale_cpu[0], 1.0 / FP8_E4M3_MAX, places=6)
        self.assertAlmostEqual(kv.v_scale_cpu[1], 3.0 / FP8_E4M3_MAX, places=6)

    def test_calibration_with_fused_qkv_mock_model(self):
        """Fused-QKV variant of the mock-model test above: `self_attn` exposes
        only `qkv_proj` (no k_proj/v_proj), mirroring TND's default fused
        `LlamaAttention` (python/tnd/models/llama.py — the path taken unless
        `TND_DISABLE_QKV_FUSION=1`). `calibrate_kv_scales` must discover the
        fused module and slice K / V out of its single fused output.
        """
        from tnd.kv_cache import PagedKVCache
        from tnd.calibrate_kv import calibrate_kv_scales, FP8_E4M3_MAX
        torch = self.torch

        class MockFusedAttn(torch.nn.Module):
            def __init__(self, dim, k_gain, v_gain):
                super().__init__()
                # No GQA (num_heads == num_kv_heads): q_size == kv_size ==
                # dim, so each of the Q/K/V blocks of qkv_proj's weight is a
                # square [dim, dim] slice — reuses the fill_diagonal_ trick
                # from MockAttn above, just on slices of the fused weight.
                self.kv_size = dim
                self.qkv_proj = torch.nn.Linear(dim, 3 * dim, bias=False)
                with torch.no_grad():
                    self.qkv_proj.weight.zero_()
                    # Rows [0:dim) = Q (left zero — irrelevant to K/V calibration).
                    self.qkv_proj.weight[dim:2 * dim, :].fill_diagonal_(k_gain)
                    self.qkv_proj.weight[2 * dim:3 * dim, :].fill_diagonal_(v_gain)

            def forward(self, x):
                return self.qkv_proj(x)

        class MockModel(torch.nn.Module):
            def __init__(self, dim, num_layers):
                super().__init__()
                self.layers = torch.nn.ModuleList([
                    type("Block", (torch.nn.Module,), {})()  # bare nn.Module per layer
                    for _ in range(num_layers)
                ])
                for i, layer in enumerate(self.layers):
                    layer.self_attn = MockFusedAttn(dim, k_gain=1.0 + i, v_gain=2.0 + i)
                    layer.add_module("self_attn", layer.self_attn)

            def forward(self, x):
                for layer in self.layers:
                    _ = layer.self_attn(x)
                return x

        DIM = 4
        NUM_LAYERS = 2
        model = MockModel(DIM, NUM_LAYERS)
        kv = PagedKVCache(num_layers=NUM_LAYERS, num_kv_heads=2, head_dim=DIM,
                          num_blocks=4, block_size=4,
                          dtype=torch.float32, device="cpu")

        class MockRunner:
            def __init__(self, m, c):
                self.model = m
                self.kv_cache = c

        class MockLLM:
            def __init__(self, runner):
                self.model_runner = runner
                self._calibration_input = torch.ones(1, DIM)
            def generate(self, prompts, max_new_tokens=1):
                _ = self.model_runner.model(self._calibration_input)

        runner = MockRunner(model, kv)
        llm = MockLLM(runner)

        k_scales, v_scales = calibrate_kv_scales(
            llm, ["p0", "p1"], num_batches=2, verbose=False
        )

        # Same expected values as test_calibration_with_mock_model: qkv_proj(ones)'s
        # K/V spans are each k_gain / v_gain in every element (by construction), so
        # abs-max per layer is exactly k_gain / v_gain.
        for i in range(NUM_LAYERS):
            self.assertAlmostEqual(k_scales[i], (1.0 + i) / FP8_E4M3_MAX, places=6)
            self.assertAlmostEqual(v_scales[i], (2.0 + i) / FP8_E4M3_MAX, places=6)
        self.assertAlmostEqual(kv.k_scale_cpu[0], 1.0 / FP8_E4M3_MAX, places=6)
        self.assertAlmostEqual(kv.v_scale_cpu[1], 3.0 / FP8_E4M3_MAX, places=6)


if __name__ == "__main__":
    unittest.main()
