"""`--kv-cache-dtype fp8_e4m3fn`: what the serve gate decides, and what it refuses.

CPU only, two tests (plan-2026-11-15 section 0.2.10):

  * With the FlashInfer fp8 paged-prefill capability present, prefix caching and chunked
    prefill stay ON; with the probe failed they go OFF and the startup line names the
    reason. Before 2026-11-22 an fp8 cache never attached the runner, so a session
    workload silently lost its cache hits.
  * gpt-oss (attention sink) and --ngram-speculative are refused at startup under fp8 KV,
    not on the first request that reaches the kernel.
"""
import logging
import types
import unittest

from tnd.kv_spec import fp8_kv_refusal
from tnd.serve import _resolve_paged_prefill_dependents, fp8_kv_pool_line, fp8_kv_route_line


class Fp8ServeGate(unittest.TestCase):
    def _decide(self, probe_ok: bool):
        # The runner's presence is the capability probe's verdict; the probe is a bool here.
        chunk, prefix, warnings = _resolve_paged_prefill_dependents(
            has_paged_prefill=probe_ok, chunk_budget=1024, explicit_chunk_budget=False,
            prefix_caching=True, explicit_prefix_caching=False)
        note = "" if probe_ok else (
            "the FlashInfer fp8 paged-prefill probe failed (RuntimeError: boom)")
        route = fp8_kv_route_line(
            kv_cache_fp8=True, prefill_runner_attached=probe_ok, note=note,
            chunk_budget=chunk, prefix_caching=prefix)
        return chunk, prefix, warnings, route

    def test_capability_decides_prefix_caching_and_chunked_prefill(self):
        chunk, prefix, warnings, (level, line) = self._decide(True)
        self.assertEqual((chunk, prefix, warnings), (1024, True, []))
        self.assertEqual(level, logging.INFO)
        self.assertIn("prefix caching ON", line)
        self.assertIn("chunked prefill budget 1024", line)

        chunk, prefix, warnings, (level, line) = self._decide(False)
        self.assertEqual((chunk, prefix), (0, False))
        self.assertEqual(len(warnings), 2)          # the chunk and the prefix downgrades
        self.assertEqual(level, logging.WARNING)
        self.assertIn("NOT attached", line)
        self.assertIn("RuntimeError: boom", line)

        # A cache that is not fp8 (including a model that ignores the flag) says nothing,
        # and the pool line reports what the same bytes would hold in the model dtype.
        self.assertIsNone(fp8_kv_route_line(
            kv_cache_fp8=False, prefill_runner_attached=False, note="", chunk_budget=0,
            prefix_caching=False))
        pool = fp8_kv_pool_line(pool_tokens=1_433_504, pool_bytes=1_433_504 * 49_152,
                                kv_itemsize=1, model_itemsize=2, model_dtype="bfloat16")
        self.assertIn("49152 B/token", pool)
        self.assertIn("716752 tokens in bfloat16", pool)

    def test_startup_refuses_gpt_oss_and_ngram_speculative(self):
        for cfg in (types.SimpleNamespace(model_type="gpt_oss", architectures=None),
                    types.SimpleNamespace(model_type="x", architectures=["GptOssForCausalLM"])):
            self.assertIn("gpt-oss", fp8_kv_refusal(cfg))
        dense = types.SimpleNamespace(model_type="qwen3_moe",
                                      architectures=["Qwen3MoeForCausalLM"])
        self.assertIsNone(fp8_kv_refusal(dense))
        self.assertIn("--ngram-speculative", fp8_kv_refusal(dense, ngram_spec_tokens=4))


if __name__ == "__main__":
    unittest.main()
