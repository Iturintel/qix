"""Regression test for the CUDAGraphBuffers bitmask vocab mismatch (2026-05-25).

The engine sizes its per-step `logit_bitmasks` source buffer using
`tokenizer.vocab_size` (TND's `Tokenizer` wrapper returns `len(tokenizer)`).
CUDAGraphBuffers must allocate the destination bitmask with the SAME vocab,
or `cudaMemcpyAsync` reads past the source and segfaults (found in the
v25.8 regression audit, 2026-05-25).

These tests verify the plumbing that makes both ends agree:
  LLM(__init__) -> ModelRunner(engine_vocab_size=tokenizer.vocab_size)
  ModelRunner -> CUDAGraphRunner(vocab_size=engine_vocab_size)
"""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock

build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
if os.path.isdir(build_dir):
    sys.path.insert(0, build_dir)
python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)


class TestEngineVocabPlumbing(unittest.TestCase):
    """Verify ModelRunner accepts and uses ``engine_vocab_size``."""

    def test_signature_accepts_engine_vocab(self):
        import inspect
        from tnd.model_runner import GenerationModelRunner
        sig = inspect.signature(GenerationModelRunner.__init__)
        self.assertIn("engine_vocab_size", sig.parameters)
        # Default must be None (backward compat: callers without the kwarg
        # fall back to model.config.vocab_size).
        self.assertIs(sig.parameters["engine_vocab_size"].default, None)

    def test_llm_init_passes_tokenizer_vocab_to_runner(self):
        """LLM(...) must pass tokenizer.vocab_size into ModelRunner."""
        from tnd import llm as llm_mod

        seen = {}

        def capture(*args, **kwargs):
            seen.update(kwargs)
            return MagicMock(pooler=None)

        # Stub everything LLM.__init__ touches besides our wiring. Post-split
        # (285cd0f) the LLM holds a GenerationModelRunner; embedding moved to
        # Embedder, so resolve_pooling_config is no longer referenced here.
        with patch.object(llm_mod, "GenerationModelRunner", side_effect=capture), \
             patch.object(llm_mod, "PagedAttentionEngine", MagicMock()), \
             patch.object(llm_mod, "Tokenizer") as MockTok, \
             patch.object(llm_mod, "AutoConfig") as MockAutoConfig, \
             patch.object(llm_mod, "worker_disabled", return_value=True), \
             patch.object(llm_mod, "InferenceWorker", MagicMock()):
            MockAutoConfig.from_pretrained.return_value = MagicMock(
                max_position_embeddings=32768,
            )
            MockTok.return_value = MagicMock(vocab_size=151665, eos_token_id=2)
            llm_mod.LLM(model="dummy-model")

        self.assertEqual(seen.get("engine_vocab_size"), 151665,
                         "LLM must pass tokenizer.vocab_size to ModelRunner")


class TestCUDAGraphRunnerVocabRouting(unittest.TestCase):
    """When ``engine_vocab_size`` is supplied, ModelRunner must hand it to
    CUDAGraphRunner — not the larger ``model.config.vocab_size``."""

    def test_engine_vocab_used_when_supplied(self):
        from tnd.model_runner import GenerationModelRunner

        captured = {}

        def fake_graph_runner(**kwargs):
            captured.update(kwargs)
            return MagicMock(buckets=(1, 2, 4, 8))

        # Stub the heavy init paths: model load, KV cache alloc, FlashInfer.
        # We only care that the vocab_size handed to CUDAGraphRunner matches
        # the supplied engine_vocab_size, not config.vocab_size.
        with patch("tnd.model_runner_base.load_model") as ld, \
             patch("tnd.model_runner_base.PagedKVCache") as kv, \
             patch("tnd.model_runner.CUDAGraphRunner",
                   side_effect=fake_graph_runner), \
             patch("tnd.model_runner._cuda_graph_buffers_available",
                   return_value=True):
            cfg = MagicMock(
                num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=4, hidden_size=64, vocab_size=151936,
                eos_token_id=2,
            )
            model = MagicMock()
            model.parameters.return_value = iter([MagicMock(dtype="float16")])
            ld.return_value = (model, cfg)
            kv_mock = MagicMock()
            kv_mock._flashinfer_runner = None
            # ModelRunner logs ``kv_cache.memory_bytes() / 1GB`` — needs a real
            # number, not a MagicMock, to format with ``:.2f``.
            kv_mock.memory_bytes.return_value = 1024 * 1024 * 1024
            kv.return_value = kv_mock

            GenerationModelRunner(
                model_name_or_path="dummy",
                device="cuda",
                engine_vocab_size=151665,
            )

        self.assertEqual(
            captured.get("vocab_size"), 151665,
            "ModelRunner must pass engine_vocab_size (not config.vocab_size) "
            "to CUDAGraphRunner — otherwise CUDAGraphBuffers allocates a "
            "bigger bitmask than BatchAssembler writes and populate() segfaults.",
        )

    def test_falls_back_to_config_vocab_when_not_supplied(self):
        """Backward compat: if engine_vocab_size is None, use config.vocab_size."""
        from tnd.model_runner import GenerationModelRunner

        captured = {}

        def fake_graph_runner(**kwargs):
            captured.update(kwargs)
            return MagicMock(buckets=(1, 2, 4, 8))

        with patch("tnd.model_runner_base.load_model") as ld, \
             patch("tnd.model_runner_base.PagedKVCache") as kv, \
             patch("tnd.model_runner.CUDAGraphRunner",
                   side_effect=fake_graph_runner), \
             patch("tnd.model_runner._cuda_graph_buffers_available",
                   return_value=True):
            cfg = MagicMock(
                num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=4, hidden_size=64, vocab_size=151936,
                eos_token_id=2,
            )
            model = MagicMock()
            model.parameters.return_value = iter([MagicMock(dtype="float16")])
            ld.return_value = (model, cfg)
            kv_mock = MagicMock()
            kv_mock._flashinfer_runner = None
            # ModelRunner logs ``kv_cache.memory_bytes() / 1GB`` — needs a real
            # number, not a MagicMock, to format with ``:.2f``.
            kv_mock.memory_bytes.return_value = 1024 * 1024 * 1024
            kv.return_value = kv_mock

            GenerationModelRunner(model_name_or_path="dummy", device="cuda")

        self.assertEqual(captured.get("vocab_size"), 151936)


if __name__ == "__main__":
    unittest.main()
