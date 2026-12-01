"""Auto-config's fp8 KV rule (`serve.auto_kv_cache_dtype`), plan-2026-11-15 section 9.1, F6.

Unset, `--kv-cache-dtype` is now auto-config's choice. It stores the KV cache as fp8 e4m3 only for
Qwen3-MoE on one Hopper GPU, and only when the bf16 pool holds fewer tokens than the row cap times
the expected length: the case where the KV pool, not the row cap, limits resident sequences. Every
other case keeps the model dtype, and either explicit value wins. CPU only: the FlashInfer probe
that runs last on a GPU is a stub here.

Numbers are Qwen3-30B-A3B's (48 layers, 4 KV heads, head size 128: 98,304 B/token in bf16, 49,152
in e4m3) on one H200, from arithmetic, not a run.
"""

import json
import os
import struct
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import tnd.serve as serve

GB = 10**9
BF16_KV = 98_304
H200_CARD = 143_771 * 2**20          # nvidia-smi reports 143,771 MiB on an H200
WEIGHTS = 61 * GB                    # Qwen3-30B-A3B bf16, about 30.5 B parameters


def _qwen3_moe():
    return types.SimpleNamespace(
        model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"], num_hidden_layers=48,
        num_key_value_heads=4, head_dim=128, num_attention_heads=32, hidden_size=2048,
        intermediate_size=6144, vocab_size=151936, max_position_embeddings=40960)


class Fp8KvRuleTest(unittest.TestCase):
    def test_no_architecture_is_listed_until_the_ab_is_measured(self):
        dtype, why = serve.auto_kv_cache_dtype(
            _qwen3_moe(), cc="9.0", pool_tokens=727_000, kv_bytes_per_token=BF16_KV, rows=1024,
            seq_len=1225, probe=lambda: None)
        self.assertEqual(dtype, "auto")
        self.assertIn("not in FP8_KV_AUTO_ARCHITECTURES", why)

    @mock.patch.object(serve, "FP8_KV_AUTO_ARCHITECTURES", ("Qwen3MoeForCausalLM",))
    def test_fp8_only_for_qwen3_moe_on_one_hopper_gpu_whose_pool_binds(self):
        calls = []

        def probe_ok():
            calls.append(1)
            return None

        def rule(hf=None, **kw):
            base = dict(cc="9.0", pool_tokens=727_000, kv_bytes_per_token=BF16_KV, rows=1024,
                        seq_len=1225, probe=probe_ok)
            base.update(kw)
            return serve.auto_kv_cache_dtype(hf or _qwen3_moe(), **base)

        # The pool binds: 1,024 rows x 1,225 tokens = 1,254,400 > 727,000. The probe runs once.
        dtype, why = rule()
        self.assertEqual(dtype, "fp8_e4m3fn")
        self.assertIn("49152 B/token", why)
        self.assertIn("UNMEASURED in TND", why)
        self.assertEqual(len(calls), 1)
        # 64 declared sessions of the operator's 16,000 tokens bind too.
        self.assertEqual(rule(rows=64, seq_len=16_000)[0], "fp8_e4m3fn")

        # Every other case keeps the model dtype, says why, and never runs the GPU probe.
        gpt_oss = types.SimpleNamespace(model_type="gpt_oss", architectures=["GptOssForCausalLM"])
        dense = types.SimpleNamespace(model_type="qwen3", architectures=["Qwen3ForCausalLM"])
        for kw, said in ((dict(rows=64), "already holds 64 rows x 1225 tokens"),
                         (dict(hf=gpt_oss), "does not serve gpt-oss"),
                         (dict(ngram_spec_tokens=4), "--ngram-speculative"),
                         (dict(hf=dense), "not in FP8_KV_AUTO_ARCHITECTURES"),
                         (dict(cc="8.0"), "not Hopper"),
                         (dict(cc="10.0"), "not Hopper"),
                         (dict(ranks=4), "4 ranks"),
                         (dict(pool_tokens=0), "no KV pool estimate")):
            with self.subTest(kw):
                dtype, why = rule(**kw)
                self.assertEqual(dtype, "auto")
                self.assertIn(said, why)
        self.assertEqual(len(calls), 2)

        # A failed probe keeps bf16: fp8 without paged prefill would turn prefix caching off.
        dtype, why = rule(probe=lambda: "RuntimeError: no fp8 prefill module")
        self.assertEqual(dtype, "auto")
        self.assertIn("prefix caching off", why)

    @mock.patch.object(serve, "FP8_KV_AUTO_ARCHITECTURES", ("Qwen3MoeForCausalLM",))
    def test_auto_config_prices_its_choice_and_an_explicit_value_wins(self):
        parser = serve.build_arg_parser()
        self.assertIsNone(parser.parse_args(["--model", "m"]).kv_cache_dtype)
        self.assertEqual(parser.parse_args(["--model", "m", "--kv-cache-dtype", "auto"])
                         .kv_cache_dtype, "auto")

        profile = {"name": "NVIDIA H200", "vram_gb": H200_CARD / 1e9, "bandwidth_gbs": 4800.0,
                   "sms": 132, "cc": "9.0"}
        env = {k: v for k, v in os.environ.items()
               if k not in ("TND_MAX_PREFILL_TOKENS", "TND_AUTOCONFIG_ARGS",
                            "TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE")}

        def run(kv_cache_dtype):
            with TemporaryDirectory() as d, mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(serve, "_device_profile", return_value=profile), \
                    mock.patch.object(serve, "_v41_hf_config", return_value=_qwen3_moe()), \
                    mock.patch.object(serve, "_fp8_paged_prefill_verdict",
                                      return_value=None) as probe:
                header = json.dumps({"model.layers.0.mlp.experts.0.w": {
                    "dtype": "U8", "shape": [WEIGHTS], "data_offsets": [0, WEIGHTS]}}).encode()
                (Path(d) / "model.safetensors").write_bytes(
                    struct.pack("<Q", len(header)) + header)
                args = types.SimpleNamespace(
                    model=d, model_revision=None, expert_parallel_size=1, tensor_parallel_size=1,
                    gpu_memory_utilization=None, max_num_seqs=64, expected_seq_len=0,
                    max_prefill_tokens=None, quantization="skip", trust_remote_code=False,
                    block_size=None, max_blocks_per_seq=None, kv_cache_dtype=kv_cache_dtype)
                with self.assertLogs("tnd.serve", level="INFO") as logs:
                    serve._apply_auto_config(args, explicit_max_num_seqs=False)
                pool = {kv: serve._estimate_pool_tokens(args, WEIGHTS, kv, int(H200_CARD),
                                                        engine_share=True)
                        for kv in (BF16_KV, BF16_KV // 2)}
            weights_line = next(m for m in logs.output if "auto-config: weights" in m)
            return args, logs.output, weights_line, probe.call_count, pool

        # Unset: fp8, and the pool and rows are priced at 49,152 B/token.
        args, out, line, probes, pool = run(None)
        self.assertEqual(args.kv_cache_dtype, "fp8_e4m3fn")
        self.assertTrue(any("auto-config: kv_cache_dtype=fp8_e4m3fn --" in m for m in out))
        self.assertEqual(probes, 1)
        self.assertIn("kv=49152 B/token", line)
        self.assertIn(f"est pool={pool[BF16_KV // 2]} tokens", line)
        self.assertGreater(pool[BF16_KV // 2], 1.99 * pool[BF16_KV])

        # Explicit 'auto' is the bf16 A/B arm: kept, priced at 98,304 B/token, no probe.
        args, out, line, probes, pool = run("auto")
        self.assertEqual(args.kv_cache_dtype, "auto")
        self.assertTrue(any("kv_cache_dtype=auto kept (operator-supplied)" in m for m in out))
        self.assertEqual(probes, 0)
        self.assertIn("kv=98304 B/token", line)
        self.assertIn(f"est pool={pool[BF16_KV]} tokens", line)


if __name__ == "__main__":
    unittest.main()
