"""Integration tests for the Python model runner layer.

Tests the data flow: C++ engine → ModelRunner → C++ engine
without requiring a real model or GPU.
"""

import sys
import os
import unittest

import numpy as np

# Add paths
build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)
python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)


class TestKVCache(unittest.TestCase):
    """Test KV cache without GPU (uses CPU tensors)."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch
            cls.torch = torch
        except ImportError:
            raise unittest.SkipTest("torch not available")

    def test_cache_creation(self):
        from tnd.kv_cache import PagedKVCache

        cache = PagedKVCache(
            num_layers=2, num_kv_heads=4, head_dim=64,
            num_blocks=32, block_size=16,
            dtype=self.torch.float32, device="cpu",
        )
        # Layout: [num_layers, 2, num_blocks, num_kv_heads, block_size, head_dim]
        # Matches `cache_kernels.cu` (key_cache: [num_blocks, num_kv_heads,
        # block_size, head_size]) and the kv_cache.py docstring.
        self.assertEqual(cache.cache.shape, (2, 2, 32, 4, 16, 64))

    def test_cache_write_and_read(self):
        from tnd.kv_cache import PagedKVCache

        cache = PagedKVCache(
            num_layers=1, num_kv_heads=2, head_dim=4,
            num_blocks=8, block_size=4,
            dtype=self.torch.float32, device="cpu",
        )

        # Write 3 tokens to slots 0, 1, 2 (block 0, offsets 0-2)
        slot_mapping = self.torch.tensor([0, 1, 2], dtype=self.torch.long)
        key = self.torch.randn(3, 2, 4)
        value = self.torch.randn(3, 2, 4)
        cache.write(0, slot_mapping, key, value)

        # Read back via block table
        block_table = self.torch.tensor([[0, 0]], dtype=self.torch.long)  # 1 request, block 0
        seq_lens = self.torch.tensor([3], dtype=self.torch.long)
        k_out, v_out = cache.read_decode(0, block_table, seq_lens)

        self.assertEqual(k_out.shape, (1, 3, 2, 4))
        self.assertTrue(self.torch.allclose(k_out[0, :3], key))
        self.assertTrue(self.torch.allclose(v_out[0, :3], value))

    def test_memory_bytes(self):
        from tnd.kv_cache import PagedKVCache

        cache = PagedKVCache(
            num_layers=1, num_kv_heads=1, head_dim=1,
            num_blocks=1, block_size=1,
            dtype=self.torch.float32, device="cpu",
        )
        # 1 * 2 * 1 * 1 * 1 * 1 * 4 bytes = 8 bytes
        self.assertEqual(cache.memory_bytes(), 8)


class TestAttention(unittest.TestCase):
    """Test attention functions on CPU."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch
            cls.torch = torch
        except ImportError:
            raise unittest.SkipTest("torch not available")

    def test_prefill_attention_single_seq(self):
        from tnd.attention import prefill_attention

        # Single sequence, 4 tokens, 2 heads, dim 8
        num_tokens = 4
        num_heads = 2
        head_dim = 8
        q = self.torch.randn(num_tokens, num_heads, head_dim)
        k = self.torch.randn(num_tokens, num_heads, head_dim)
        v = self.torch.randn(num_tokens, num_heads, head_dim)
        query_start_loc = self.torch.tensor([0, 4])

        out = prefill_attention(q, k, v, query_start_loc, num_prefills=1, num_queries_per_kv=1)
        self.assertEqual(out.shape, (4, 2, 8))

    def test_decode_attention(self):
        from tnd.attention import decode_attention
        from tnd.kv_cache import PagedKVCache

        cache = PagedKVCache(
            num_layers=1, num_kv_heads=2, head_dim=4,
            num_blocks=8, block_size=4,
            dtype=self.torch.float32, device="cpu",
        )

        # Pre-fill cache with 3 tokens
        slot_mapping = self.torch.tensor([0, 1, 2], dtype=self.torch.long)
        key = self.torch.randn(3, 2, 4)
        value = self.torch.randn(3, 2, 4)
        cache.write(0, slot_mapping, key, value)

        # Decode: 1 new query token, seq_len=3 (already in cache)
        query = self.torch.randn(1, 2, 4)  # [1 decode, 2 heads, dim 4]
        block_table = self.torch.tensor([[0, 0]], dtype=self.torch.long)
        seq_lens = self.torch.tensor([3], dtype=self.torch.long)

        out = decode_attention(query, cache, layer_idx=0, block_table=block_table,
                               seq_lens=seq_lens, num_queries_per_kv=1)
        self.assertEqual(out.shape, (1, 2, 4))


class TestSampler(unittest.TestCase):
    """Test token sampling."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch
            cls.torch = torch
        except ImportError:
            raise unittest.SkipTest("torch not available")

    def test_greedy_sampling(self):
        from tnd.sampler import Sampler, SamplingParams

        logits = self.torch.tensor([[0.1, 0.2, 0.9, 0.0]])  # batch=1, vocab=4
        params = SamplingParams(temperature=0)
        tokens, finished = Sampler.sample(logits, params)
        self.assertEqual(tokens.item(), 2)  # argmax

    def test_stop_token(self):
        from tnd.sampler import Sampler, SamplingParams

        logits = self.torch.tensor([[0.1, 0.2, 0.9, 0.0]])
        params = SamplingParams(temperature=0, stop_token_ids=[2])
        tokens, finished = Sampler.sample(logits, params)
        self.assertTrue(finished.item())


class TestEngineIntegration(unittest.TestCase):
    """Test the C++ engine ↔ Python model runner data flow.

    Uses a mock model to verify the integration pattern works correctly.
    """

    @classmethod
    def setUpClass(cls):
        try:
            import torch
            cls.torch = torch
        except ImportError:
            raise unittest.SkipTest("torch not available")
        try:
            from tnd import PagedAttentionEngine
            cls.Engine = PagedAttentionEngine
        except ImportError:
            raise unittest.SkipTest("C++ core not built")

    def test_batch_to_torch_conversion(self):
        """Verify C++ batch output converts cleanly to torch tensors."""
        from tnd.config import EngineConfig, CacheConfig

        engine = self.Engine(EngineConfig(
            cache=CacheConfig(num_gpu_blocks=64, block_size=4),
        ))
        engine.add_request(1, [10, 20, 30, 40, 50], max_new_tokens=5)
        batch = engine.step()

        # Convert numpy arrays to torch (what ModelRunner does)
        token_ids = self.torch.from_numpy(np.asarray(batch["token_ids"][:batch["num_tokens"]]))
        slot_mapping = self.torch.from_numpy(np.asarray(batch["slot_mapping"][:batch["num_tokens"]]))
        block_table = self.torch.from_numpy(np.asarray(batch["block_table"][:batch["num_reqs"]]))
        seq_lens = self.torch.from_numpy(np.asarray(batch["seq_lens"][:batch["num_reqs"]]))
        query_start_loc = self.torch.from_numpy(
            np.asarray(batch["query_start_loc"][:batch["num_reqs"] + 1])
        )

        self.assertEqual(token_ids.shape[0], 5)
        self.assertEqual(seq_lens.shape[0], 1)
        self.assertEqual(query_start_loc.shape[0], 2)
        self.assertEqual(batch["num_prefills"], 1)
        self.assertEqual(batch["num_decodes"], 0)

    def test_model_output_feeds_back(self):
        """Verify model output format is accepted by C++ engine."""
        from tnd.config import EngineConfig, CacheConfig

        engine = self.Engine(EngineConfig(
            cache=CacheConfig(num_gpu_blocks=64, block_size=4),
        ))
        engine.add_request(1, [10, 20, 30], max_new_tokens=5)

        # Prefill step
        batch = engine.step()
        self.assertEqual(batch["num_reqs"], 1)

        # Simulate model output (what ModelRunner.forward returns)
        model_output = {
            "req_ids": np.array([1], dtype=np.uint64),
            "tokens": np.array([42], dtype=np.int32),
            "finished": np.array([False], dtype=bool),
        }

        # Decode step — C++ engine accepts the output
        batch2 = engine.step(model_output)
        self.assertEqual(batch2["num_reqs"], 1)
        self.assertEqual(batch2["num_decodes"], 1)
        self.assertEqual(batch2["num_prefills"], 0)

    def test_multi_request_batch(self):
        """Verify multiple requests are batched correctly."""
        from tnd.config import EngineConfig, CacheConfig

        engine = self.Engine(EngineConfig(
            cache=CacheConfig(num_gpu_blocks=128, block_size=4),
        ))
        engine.add_request(1, [10, 20, 30], max_new_tokens=5)
        engine.add_request(2, [40, 50], max_new_tokens=5)

        batch = engine.step()
        self.assertEqual(batch["num_reqs"], 2)
        self.assertEqual(batch["num_tokens"], 5)  # 3 + 2 tokens

    def test_full_loop_with_mock_model(self):
        """Simulate a complete prefill→decode→finish loop."""
        from tnd.config import EngineConfig, CacheConfig

        engine = self.Engine(EngineConfig(
            cache=CacheConfig(num_gpu_blocks=64, block_size=4),
        ))
        engine.add_request(1, [1, 2, 3], max_new_tokens=3)

        # Step 1: Prefill
        batch = engine.step()
        self.assertEqual(batch["num_prefills"], 1)
        req_ids = np.asarray(batch["req_ids"][:batch["num_reqs"]])

        # Steps 2-4: Decode
        for step in range(3):
            model_output = {
                "req_ids": req_ids.astype(np.uint64),
                "tokens": np.array([100 + step], dtype=np.int32),
                "finished": np.array([step == 2], dtype=bool),
            }
            batch = engine.step(model_output)
            if step < 2:
                self.assertEqual(batch["num_decodes"], 1)
            req_ids = np.asarray(batch["req_ids"][:batch["num_reqs"]])

        # Request should be finished
        finished = engine.drain_finished()
        self.assertIn(1, finished)


class TestTokenizer(unittest.TestCase):
    """Test tokenizer wrapper (requires transformers)."""

    @classmethod
    def setUpClass(cls):
        try:
            import transformers  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("transformers not available")

    def test_tokenizer_import(self):
        from tnd.tokenizer import Tokenizer
        self.assertIsNotNone(Tokenizer)


class TestModelRegistry(unittest.TestCase):
    """Test model registry."""

    def test_supported_architectures(self):
        from tnd.models import SUPPORTED_ARCHITECTURES
        self.assertIn("LlamaForCausalLM", SUPPORTED_ARCHITECTURES)
        self.assertIn("MistralForCausalLM", SUPPORTED_ARCHITECTURES)
        self.assertIn("GlmForCausalLM", SUPPORTED_ARCHITECTURES)

    def test_get_model_class(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not available")
        from tnd.models import get_model_class
        cls = get_model_class("LlamaForCausalLM")
        self.assertEqual(cls.__name__, "TndLlamaForCausalLM")

    def test_get_model_class_glm_edge(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not available")
        from tnd.models import get_model_class
        cls = get_model_class("GlmForCausalLM")
        self.assertEqual(cls.__name__, "TndLlamaForCausalLM")

    def test_unsupported_architecture(self):
        from tnd.models import get_model_class
        with self.assertRaises(ValueError):
            get_model_class("NonExistentModel")


if __name__ == '__main__':
    unittest.main()
