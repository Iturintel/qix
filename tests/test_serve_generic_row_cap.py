"""The auto row cap prices a non-V4 model's weights from its checkpoint (plan defect D8).

`--auto-config` sizes `max_num_seqs` from an estimate of the KV pool: card memory, minus
the weights, minus headroom, divided by the KV bytes per token. For a model that is not
V4 the weights came from a dense formula (four square attention matrices and a gated MLP
per layer), and the memory share was a flat 0.85.

For a mixture-of-experts model such as gpt-oss-120b the formula gives 6.5 GB where the
checkpoint holds about 61 GB of 4-bit experts alone. On one 80 GB card that estimate
allowed about 671 rows.

Reading the checkpoint fixed the weights but not the share of the card. With the weights
right, the estimate still kept the share outside `gpu_memory_utilization` free, while the
runner's KV growth maps all of it on one auto-configured GPU. gpt-oss-120b on one H100 (autobench
) logged an estimate of 73,779 tokens at start and then measured a pool of
213,504 (`KV pool after the graph captures`). The cases below pin both fixes with those
numbers. A checkpoint here is a directory holding one safetensors file that has a header and no
data, which is all `_checkpoint_weight_bytes` reads.

`CheckpointQuantParityTest` below is the Python half of the same gpt-oss story: auto-config sized that
pool for a checkpoint the loader then refused (mxfp4).
"""

import json
import os
import re
import struct
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import tnd.serve as serve

ROOT = Path(__file__).resolve().parents[1]
LOADER = ROOT / "python" / "tnd" / "model_loader.py"
CHECKPOINT_CASES = ROOT / "csrc" / "serve_auto" / "checkpoint_quant_cases.json"
PROFILES = ROOT / "csrc" / "serve_auto" / "profiles"

GB = 10**9
CARD = 85 * GB                    # an 80 GB H100 reports about 85e9 bytes
KV_PER_TOKEN = 73_728             # gpt-oss-120b: 2 * 8 kv heads * 64 * 2 bytes * 36 layers
SEQ_LEN = 1225
DENSE_FORMULA_WEIGHTS = int(6.5 * GB)   # what the dense formula gave for gpt-oss-120b
CHECKPOINT_WEIGHTS = 65 * GB            # about 61 GB of 4-bit experts plus the rest
# gpt-oss-120b on one H100, what the runner measured at start.
MEASURED_POOL_TOKENS = 213_504          # 13,344 blocks of 16, `KV pool after the graph captures`
RUN_CARD = 85_080_000_000               # `total_memory` of that H100 (79.2 GiB)
RUN_WEIGHTS = int(60.77 * 2**30)        # `weights 60.77 GiB/GPU (checkpoint headers)`


def _write_header_only_checkpoint(directory: Path, tensor_bytes: dict) -> None:
    """One safetensors file whose header declares `tensor_bytes` and holds no data."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, size in tensor_bytes.items():
        header[name] = {"dtype": "U8", "shape": [size], "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    (directory / "model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob)


def _args(model, **kw):
    base = dict(model=model, model_revision=None, expert_parallel_size=1,
                tensor_parallel_size=1, gpu_memory_utilization=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _rows(args, weights, engine_share=True):
    pool = serve._estimate_pool_tokens(args, weights, KV_PER_TOKEN, CARD,
                                       engine_share=engine_share)
    return pool, serve._sustainable_max_num_seqs(pool, SEQ_LEN)


class GenericRowCapTest(unittest.TestCase):
    def test_a_62_gb_moe_on_an_80_gb_card_gets_a_cap_inside_its_pool(self):
        """The case the change makes true."""
        with TemporaryDirectory() as d:
            _write_header_only_checkpoint(Path(d), {
                "model.layers.0.mlp.experts.gate_up_proj_blocks": 61 * GB,
                "model.embed_tokens.weight": 4 * GB,
            })
            args = _args(d)
            weights, source = serve._generic_pool_weight_bytes(args, DENSE_FORMULA_WEIGHTS)
            self.assertEqual(weights, CHECKPOINT_WEIGHTS)
            self.assertIn("checkpoint headers", source)
            pool, rows = _rows(args, weights)
            # Inside the pool: the rows times the tokens each needs do not exceed it.
            self.assertGreater(rows, 0)
            self.assertLessEqual(rows * SEQ_LEN, pool)
            # Within 10 % of the pool the run measured, and not above it. This line read
            # `assertLess(rows, 100)`, a guess at "a real pool of well under 100 rows" that
            # the measured 213,504 tokens (174 rows at 1,225) contradicts.
            self.assertLessEqual(pool, MEASURED_POOL_TOKENS)
            self.assertGreaterEqual(pool, 0.9 * MEASURED_POOL_TOKENS)

        # The estimate this replaces: the dense formula, a flat 0.85.
        _, old_rows = _rows(_args("nowhere"), DENSE_FORMULA_WEIGHTS, engine_share=False)
        self.assertGreater(old_rows, 600)

    def test_no_checkpoint_on_disk_falls_back_and_says_so(self):
        """The boundary: nothing to read keeps today's estimate."""
        with TemporaryDirectory() as d:
            weights, source = serve._generic_pool_weight_bytes(
                _args(str(Path(d) / "missing")), DENSE_FORMULA_WEIGHTS)
        self.assertEqual(weights, DENSE_FORMULA_WEIGHTS)
        self.assertIn("checkpoint not on disk", source)
        # An empty directory is the same as none.
        with TemporaryDirectory() as d:
            weights, _ = serve._generic_pool_weight_bytes(_args(d), DENSE_FORMULA_WEIGHTS)
        self.assertEqual(weights, DENSE_FORMULA_WEIGHTS)

    def test_weights_that_do_not_fit_give_no_pool_and_no_rows(self):
        """Weights past the card: the estimate is zero and the cap is left alone."""
        pool, rows = _rows(_args("nowhere"), CARD)
        self.assertEqual((pool, rows), (0, 0))

    def test_expert_parallelism_splits_per_expert_tensors_only(self):
        with TemporaryDirectory() as d:
            _write_header_only_checkpoint(Path(d), {
                "model.layers.0.mlp.experts.0.w": 40,
                "model.layers.0.mlp.experts.1.w": 40,
                "model.embed_tokens.weight": 20,
            })
            whole, _ = serve._generic_pool_weight_bytes(_args(d), 1)
            split, _ = serve._generic_pool_weight_bytes(_args(d, expert_parallel_size=4), 1)
        self.assertEqual(whole, 100)
        self.assertEqual(split, 20 + 80 // 4)

    def test_engine_share_replaces_the_flat_085_only_when_asked_and_unset(self):
        flat = serve._estimate_pool_tokens(_args("x"), 20 * GB, KV_PER_TOKEN, CARD)
        share = serve._estimate_pool_tokens(_args("x"), 20 * GB, KV_PER_TOKEN, CARD,
                                            engine_share=True)
        self.assertEqual(flat, int((CARD * 0.85 - 20 * GB - max(2.0e9, 0.06 * CARD))
                                   // KV_PER_TOKEN))   # the V4 branches: unchanged, bit for bit
        self.assertGreater(share, flat)
        # An operator's value wins over both.
        explicit = _args("x", gpu_memory_utilization=0.5)
        headroom = max(2.0e9, serve.ENGINE_SHARE_HEADROOM_FRACTION * CARD)
        self.assertEqual(
            serve._estimate_pool_tokens(explicit, 20 * GB, KV_PER_TOKEN, CARD, engine_share=True),
            int((CARD * 0.5 - 20 * GB - headroom) // KV_PER_TOKEN))

    def test_the_util_share_is_kept_only_where_kv_growth_keeps_it(self):
        """The estimate follows `Grower`'s rule (`kv_growth_keeps_util_share`), the one the
        measured pool ends on. gpt-oss-120b, one H100, nothing set: the whole card less the
        weights and the headroom, 1.6 % under the measured pool. An operator's util or an EP
        world keeps the util share free, as the growth does."""
        from tnd.config import default_gpu_memory_utilization
        util = default_gpu_memory_utilization(RUN_CARD)          # 0.891 on this card
        headroom = max(2.0e9, serve.ENGINE_SHARE_HEADROOM_FRACTION * RUN_CARD)
        whole = int((RUN_CARD - RUN_WEIGHTS - headroom) // KV_PER_TOKEN)
        kept = int((RUN_CARD * util - RUN_WEIGHTS - headroom) // KV_PER_TOKEN)
        got = serve._estimate_pool_tokens(_args("x"), RUN_WEIGHTS, KV_PER_TOKEN, RUN_CARD,
                                          engine_share=True)
        self.assertEqual(got, whole)
        self.assertLess(abs(got - MEASURED_POOL_TOKENS) / MEASURED_POOL_TOKENS, 0.10)
        self.assertLess(kept, 0.4 * MEASURED_POOL_TOKENS, "the old estimate: 73,779 logged")
        for kw, expect in ((dict(gpu_memory_utilization=util), kept),
                           (dict(expert_parallel_size=2), kept)):
            with self.subTest(kw):
                self.assertEqual(serve._estimate_pool_tokens(
                    _args("x", **kw), RUN_WEIGHTS, KV_PER_TOKEN, RUN_CARD, engine_share=True),
                    expect)

    def test_the_v4_calls_do_not_ask_for_the_engine_share(self):
        """Their row caps are measured; they must keep 0.85."""
        import inspect
        v4 = inspect.getsource(serve._apply_auto_config)
        for call in v4.split("_estimate_pool_tokens(")[1:]:
            head = call.split(")", 1)[0]
            if "w_bytes" in head:
                self.assertNotIn("engine_share", head)


class GptOssStartLogTest(unittest.TestCase):
    """Gate 0.2.7 of the Hopper gpt-oss work:
    the start log's estimate is within 10 % of the pool the runner measures. The inputs are
    's: weights 60.77 GiB from the headers, 73,728 B/token, a 79.2 GiB H100
    flags none. The run logged `est pool=73779 tokens` and then measured 213,504."""

    def test_gpt_oss_on_one_h100_logs_an_estimate_within_10_percent_of_the_run(self):
        hf = types.SimpleNamespace(
            num_hidden_layers=36, num_key_value_heads=8, head_dim=64, hidden_size=2880,
            num_attention_heads=64, intermediate_size=2880, vocab_size=201088,
            max_position_embeddings=131072)
        profile = {"name": "NVIDIA H100 80GB HBM3", "vram_gb": RUN_CARD / 1e9,
                   "bandwidth_gbs": 3350.0, "sms": 132, "cc": "9.0"}
        env = {k: v for k, v in os.environ.items()
               if k not in ("TND_MAX_PREFILL_TOKENS", "TND_AUTOCONFIG_ARGS",
                            "TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE")}
        with TemporaryDirectory() as d, mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(serve, "_device_profile", return_value=profile), \
                mock.patch.object(serve, "_v41_hf_config", return_value=hf):
            _write_header_only_checkpoint(Path(d), {"model.embed_tokens.weight": RUN_WEIGHTS})
            args = _args(d, max_num_seqs=64, expected_seq_len=0, max_prefill_tokens=None,
                         quantization="skip", trust_remote_code=False, block_size=None,
                         max_blocks_per_seq=None)
            with self.assertLogs("tnd.serve", level="INFO") as logs:
                serve._apply_auto_config(args, explicit_max_num_seqs=False)
        line = next(m for m in logs.output if "auto-config: weights" in m)
        pool = int(re.search(r"est pool=(\d+) tokens", line).group(1))
        self.assertLessEqual(abs(pool - MEASURED_POOL_TOKENS) / MEASURED_POOL_TOKENS, 0.10)
        self.assertIn("budget share 1.000 of the card", line, "the log names the budget rule")
        self.assertIn("expected_seq_len=1225 (", line)
        self.assertIn("UNMEASURED", line, "no run backs 1,225 for this model")
        self.assertEqual(args.max_num_seqs, pool // 1225)
        # The prompt budget is still the joint rule's: 512 at under 256 rows on this card.
        self.assertEqual(args.max_prefill_tokens, 512)


def _loader_gate():
    """The loader's checkpoint gate, exec'd out of model_loader.py so no model code imports.

    Same slice tests/test_model_loader_checkpoint_quant.py uses. Only a compressed-tensors config
    imports `tnd.quant.compressed_tensors` (torch), as it does in the loader.
    """
    src = LOADER.read_text(encoding="utf-8")
    ns: dict = {}
    exec(src[src.index("_SUPPORTED_CKPT_QUANT_METHODS"):src.index("def load_model(")], ns)
    return ns["_reject_unsupported_checkpoint_quant"]


class CheckpointQuantParityTest(unittest.TestCase):
    """`tnd-serve` refuses an unloadable checkpoint before it starts a replica, by the same rule as
    the loader gate. The C++ planner (csrc/serve_auto/serving_profile.cpp) cannot call Python, so
    both read one table, csrc/serve_auto/checkpoint_quant_cases.json. The gtest
    ServeAutoCheckpoint.AgreesWithTheLoaderOnEveryCase checks the planner against it; this class
    checks the gate against it. A change to what the loader reads fails one of the two until the
    table and the planner change with it."""

    def setUp(self):
        self.reject = _loader_gate()
        self.cases = json.loads(CHECKPOINT_CASES.read_text(encoding="utf-8"))["cases"]

    def test_the_gate_accepts_and_refuses_as_the_shared_table_says(self):
        self.assertGreaterEqual(len(self.cases), 10, "the table was emptied")
        for case in self.cases:
            with self.subTest(case["name"]):
                if case["loadable"]:
                    self.reject(case["config"], "x/y")                       # no raise
                    continue
                with self.assertRaises(RuntimeError) as cm:
                    self.reject(case["config"], "x/y")
                if case["quant"] not in ("", "unknown"):
                    # tnd-serve quotes the same quant_method in its refusal.
                    self.assertIn(f"quant_method='{case['quant']}'", str(cm.exception))

    def test_a_profile_may_only_list_a_quant_method_the_gate_reads(self):
        """`extra_checkpoint_quant` in a serving profile says the model's loader path reads that
        method. Listing one the gate refuses sends the planner back to the late failure."""
        for path in sorted(PROFILES.glob("*.json")):
            for method in json.loads(path.read_text(encoding="utf-8")).get("extra_checkpoint_quant", []):
                with self.subTest(f"{path.name}: {method}"):
                    self.reject({"quantization_config": {"quant_method": method}}, "x/y")  # no raise


if __name__ == "__main__":
    unittest.main()


class LatentAttentionKvPriceTest(unittest.TestCase):
    """A latent-attention (MLA) model's pool is priced per latent, not per K/V head.

    GLM-5.2-FP8 on 8x H200 (run 1790617547, 2026-09-28) logged `kv=1277952 B/token, est
    pool=43735 tokens`, then allocated `78 layers ... latent_dim=576, 26.07 GB` for 311,568
    tokens: 89,856 B/token. The estimate priced 64 K/V heads where the cache holds one latent
    of 512 + 64 values per layer."""

    GLM52 = dict(num_hidden_layers=78, num_attention_heads=64, num_key_value_heads=64,
                 head_dim=64, hidden_size=6144, intermediate_size=12288, vocab_size=154880,
                 kv_lora_rank=512, qk_rope_head_dim=64)

    def _kv_priced(self, **hf):
        seen = []

        def record(args, weight_bytes, kv_bytes_per_token, vram_bytes, **kw):
            seen.append(kv_bytes_per_token)
            return 300_000

        args = types.SimpleNamespace(
            max_num_seqs=None, expected_seq_len=0, max_prefill_tokens=None,
            quantization="skip", model="unused", model_revision=None,
            trust_remote_code=False, gpu_memory_utilization=None, block_size=16,
            kv_cache_dtype="auto", expert_parallel_size=1, tensor_parallel_size=1)
        env = {k: v for k, v in os.environ.items() if k != "TND_MAX_PREFILL_TOKENS"}
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(serve, "_device_profile", return_value={
                 "name": "NVIDIA H200", "vram_gb": 150.1, "bandwidth_gbs": 4800.0,
                 "sms": 132, "cc": "9.0"}), \
             mock.patch.object(serve, "_estimate_pool_tokens", side_effect=record), \
             mock.patch.object(serve, "_v41_hf_config",
                               return_value=types.SimpleNamespace(**hf)):
            serve._apply_auto_config(args, explicit_max_num_seqs=False)
        self.assertTrue(seen, "auto-config never priced the pool")
        return seen[0]

    def test_glm52_is_priced_at_the_latent_the_runner_allocates(self):
        self.assertEqual(self._kv_priced(**self.GLM52), 78 * (512 + 64) * 2)   # 89,856

    def test_a_model_without_a_latent_keeps_the_k_v_price(self):
        dense = {k: v for k, v in self.GLM52.items()
                 if k not in ("kv_lora_rank", "qk_rope_head_dim")}
        self.assertEqual(self._kv_priced(**dense), 2 * 64 * 64 * 2 * 78)       # 1,277,952
