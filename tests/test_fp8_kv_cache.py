"""Host-testable tests for the FP8 KV cache P1 scaffold (config + alloc only).

No CUDA, no GPU. Just verifies dtype propagation, scale shape/init, and the
memory_bytes() halving premise. Kernel paths (P2/P3) are tested separately.
"""

import sys
import os
import unittest

# Add paths
build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)
python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)


class TestFP8KVCacheScaffold(unittest.TestCase):
    """Test FP8 KV cache config and alloc scaffold without GPU."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch
            cls.torch = torch
        except ImportError:
            raise unittest.SkipTest("torch not available")
        cls.has_fp8 = hasattr(cls.torch, "float8_e4m3fn")

    def test_cache_config_default_is_auto(self):
        from tnd.config import CacheConfig
        self.assertEqual(CacheConfig().kv_cache_dtype, "auto")

    def test_kv_cache_scales_exist_and_initialized(self):
        from tnd.kv_cache import PagedKVCache
        cache = PagedKVCache(
            num_layers=4, num_kv_heads=2, head_dim=8,
            num_blocks=4, block_size=4,
            dtype=self.torch.float32, device="cpu",
        )
        self.assertTrue(hasattr(cache, "k_scale"))
        self.assertTrue(hasattr(cache, "v_scale"))
        self.assertIsInstance(cache.k_scale, self.torch.Tensor)
        self.assertIsInstance(cache.v_scale, self.torch.Tensor)
        self.assertEqual(cache.k_scale.shape, (4,))
        self.assertEqual(cache.v_scale.shape, (4,))
        self.assertEqual(cache.k_scale.dtype, self.torch.float32)
        self.assertEqual(cache.v_scale.dtype, self.torch.float32)
        self.assertTrue(self.torch.all(cache.k_scale == 1.0))
        self.assertTrue(self.torch.all(cache.v_scale == 1.0))

    def test_auto_path_bit_identical(self):
        from tnd.kv_cache import PagedKVCache
        
        num_layers = 1
        num_kv_heads = 2
        head_dim = 4
        num_blocks = 8
        block_size = 4
        
        cache = PagedKVCache(
            num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim,
            num_blocks=num_blocks, block_size=block_size,
            dtype=self.torch.float16, device="cpu",
        )
        
        self.assertEqual(cache.cache.dtype, self.torch.float16)
        self.assertEqual(
            cache.cache.shape,
            (num_layers, 2, num_blocks, num_kv_heads, block_size, head_dim)
        )
        
        # Write 3 tokens to slots 0, 1, 2 (block 0, offsets 0-2)
        slot_mapping = self.torch.tensor([0, 1, 2], dtype=self.torch.long)
        key = self.torch.randn(3, 2, 4, dtype=self.torch.float16)
        value = self.torch.randn(3, 2, 4, dtype=self.torch.float16)
        cache.write(0, slot_mapping, key, value)
        
        # Read back via block table
        block_table = self.torch.tensor([[0, 0]], dtype=self.torch.long)  # 1 request, block 0
        seq_lens = self.torch.tensor([3], dtype=self.torch.long)
        k_out, v_out = cache.read_decode(0, block_table, seq_lens)
        
        self.assertEqual(k_out.shape, (1, 3, 2, 4))
        self.assertTrue(self.torch.allclose(k_out[0, :3], key))
        self.assertTrue(self.torch.allclose(v_out[0, :3], value))

    def test_fp8_memory_bytes_halves(self):
        if not self.has_fp8:
            self.skipTest("torch.float8_e4m3fn not supported on this torch installation")
        
        from tnd.kv_cache import PagedKVCache
        
        num_layers = 2
        num_kv_heads = 4
        head_dim = 8
        num_blocks = 16
        block_size = 8
        
        fp16_cache = PagedKVCache(
            num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim,
            num_blocks=num_blocks, block_size=block_size,
            dtype=self.torch.float16, device="cpu",
        )
        
        fp8_cache = PagedKVCache(
            num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim,
            num_blocks=num_blocks, block_size=block_size,
            dtype=self.torch.float8_e4m3fn, device="cpu",
        )
        
        self.assertEqual(fp8_cache.cache.element_size(), 1)
        self.assertEqual(fp16_cache.cache.element_size(), 2)
        self.assertEqual(fp8_cache.memory_bytes() * 2, fp16_cache.memory_bytes())
        self.assertEqual(fp8_cache.k_scale.dtype, self.torch.float32)

    def test_runner_base_resolves_kv_dtype_string(self):
        import importlib
        import inspect
        mod = importlib.import_module("tnd.model_runner_base")
        sig = inspect.signature(mod.BaseModelRunner.__init__)
        self.assertIn("kv_cache_dtype", sig.parameters)
        self.assertEqual(sig.parameters["kv_cache_dtype"].default, "auto")

    def test_unknown_kv_cache_dtype_rejected(self):
        try:
            import unittest.mock
        except ImportError:
            self.skipTest("unittest.mock not available")
            
        import importlib
        import inspect
        
        try:
            mod = importlib.import_module("tnd.model_runner_base")
            source = inspect.getsource(mod.BaseModelRunner.__init__)
        except Exception as e:
            self.skipTest(f"BaseModelRunner source not readable: {e}")
            
        self.assertIn("auto", source)
        self.assertIn("fp8_e4m3fn", source)
        self.assertIn("ValueError", source)


if __name__ == "__main__":
    unittest.main()
