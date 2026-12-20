"""A model that cannot fit stops before the load, with the numbers (audit AC-1, AC-2).

`tnd.serve._apply_auto_config` estimates the KV pool before the runner exists. When the
estimate came out at 0 the generic branch skipped the row cap, the load began, and the run
ended in a CUDA out-of-memory traceback: Qwen3-8B (16.38e9 B of bf16 weights) on one 16 GB
RTX 5080. `_refuse_unless_pool_fits` now raises `SystemExit` when the whole card, after the
weights and the headroom, cannot hold the engine's smallest pool (512 blocks of 16 tokens). A
shortfall that comes only from the budget share (an operator's --gpu-memory-utilization, EP)
warns: the engine raises that pool to the floor and starts. The C++ planner (`tnd-serve`) makes the same
check from config.json; the last test keeps the two sides' numbers in step.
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
from tnd.config import _AUTO_BLOCKS_FLOOR

ROOT = Path(__file__).resolve().parents[1]
PROFILE_H = ROOT / "csrc" / "serve_auto" / "serving_profile.h"

RTX_5080 = 16303 * 2**20            # NVML total of a 16 GB RTX 5080, 17.09e9 B
QWEN3_8B_WEIGHTS = 16_380_000_000    # bf16 checkpoint
QWEN3_8B_KV = 147_456                # 36 layers x 2 x 8 kv heads x 128 x 2 B


def _args(model="Qwen/Qwen3-8B", **kw):
    base = dict(model=model, model_revision=None, expert_parallel_size=1,
                tensor_parallel_size=1, gpu_memory_utilization=None, block_size=None,
                quantization=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _check(args, pool_tokens, src="checkpoint headers"):
    serve._refuse_unless_pool_fits(args, pool_tokens=pool_tokens, weight_bytes=QWEN3_8B_WEIGHTS,
                                   weight_src=src, kv_bytes_per_token=QWEN3_8B_KV,
                                   vram_bytes=RTX_5080, gpu_name="NVIDIA GeForce RTX 5080")


class RefuseUnlessPoolFitsTest(unittest.TestCase):
    def setUp(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE", "TND_AUTOCONFIG_ARGS")}
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_qwen3_8b_on_a_16_gb_card_is_refused_with_the_numbers(self):
        pool = serve._estimate_pool_tokens(_args(), QWEN3_8B_WEIGHTS, QWEN3_8B_KV, RTX_5080,
                                           engine_share=True)
        self.assertEqual(pool, 0)
        with self.assertRaises(SystemExit) as cm:
            _check(_args(), pool)
        msg = str(cm.exception)
        self.assertIn("auto-config: refused -- Qwen/Qwen3-8B does not fit one NVIDIA GeForce RTX 5080",
                      msg)
        self.assertIn("weights 16.38 GB (checkpoint headers)", msg)
        self.assertIn("headroom 2.00 GB", msg)
        self.assertIn(f"at least {_AUTO_BLOCKS_FLOOR} blocks x 16 tokens = 8192 tokens", msg)
        self.assertNotIn("--quantization", msg)

    def test_online_quantization_is_named_as_no_help(self):
        for quant in ("fp8_e4m3fn", "w4a16", "int8_w8a8"):
            with self.subTest(quant), self.assertRaises(SystemExit) as cm:
                _check(_args(quantization=quant), 0)
            self.assertIn(f"--quantization {quant} does not lower this", str(cm.exception))
            self.assertIn("after the full bf16 load", str(cm.exception))

    def test_a_pool_below_the_floor_is_refused_and_one_at_the_floor_is_not(self):
        floor_tokens = _AUTO_BLOCKS_FLOOR * 16
        with self.assertRaises(SystemExit):
            _check(_args(), floor_tokens - 1)
        _check(_args(), floor_tokens)  # returns
        # The floor follows --block-size.
        with self.assertRaises(SystemExit):
            _check(_args(block_size=32), floor_tokens)

    def test_numbers_it_cannot_stand_behind_only_warn(self):
        # The dense formula (checkpoint not on disk) over-counts grouped attention.
        with self.assertLogs("tnd.serve", level="WARNING") as logs:
            _check(_args(), 0, src="dense formula, checkpoint not on disk")
        self.assertIn("Not refused here", "\n".join(logs.output))
        # Tensor parallelism: the count keeps the dense half whole on every rank.
        with self.assertLogs("tnd.serve", level="WARNING"):
            _check(_args(tensor_parallel_size=2), 0)

    def test_a_shortfall_from_the_operators_share_only_warns(self):
        # Qwen2.5-32B (65.5e9 B in the checkpoint headers, 262,144 B/token) on one H100 shared
        # with another process: --gpu-memory-utilization 0.83 leaves 0.83 x 85.08 - 65.5 - 4.34
        # = 0.78e9 B, about 2,975 tokens, below the 8,192-token floor. The whole card leaves
        # more than 15 GB after the weights, so the engine raises the pool to the floor (2.15 GB)
        # and serves, as it did before the fit check. The reviewer's case, 2026-12-16.
        h100, weights, kv = 85_080_000_000, 65_500_000_000, 262_144
        args = _args("Qwen/Qwen2.5-32B", gpu_memory_utilization=0.83)
        pool = serve._estimate_pool_tokens(args, weights, kv, h100, engine_share=True)
        self.assertLess(pool, _AUTO_BLOCKS_FLOOR * 16)
        with self.assertLogs("tnd.serve", level="WARNING") as logs:
            serve._refuse_unless_pool_fits(args, pool_tokens=pool, weight_bytes=weights,
                                           weight_src="checkpoint headers", kv_bytes_per_token=kv,
                                           vram_bytes=h100, gpu_name="NVIDIA H100 80GB HBM3")
        out = "\n".join(logs.output)
        self.assertIn("Not refused", out)
        self.assertIn("--gpu-memory-utilization 0.83 sets the share", out)
        self.assertIn("TND_REQUIRE_KV_POOL=1", out)
        # Expert parallelism keeps the default share (0.891 on 80 GB) free too. 72e9 B of weights
        # leave nothing in that share but 8.74e9 B of the whole card (33,000 tokens): a warning.
        ep = _args("Qwen/Qwen2.5-32B", expert_parallel_size=2)
        pool = serve._estimate_pool_tokens(ep, 72_000_000_000, kv, h100, engine_share=True)
        self.assertEqual(pool, 0)
        with self.assertLogs("tnd.serve", level="WARNING") as logs:
            serve._refuse_unless_pool_fits(ep, pool_tokens=pool, weight_bytes=72_000_000_000,
                                           weight_src="checkpoint headers",
                                           kv_bytes_per_token=kv, vram_bytes=h100,
                                           gpu_name="NVIDIA H100 80GB HBM3")
        self.assertIn("EP 2", "\n".join(logs.output))

    def test_bytes_held_outside_the_pool_count_against_the_whole_card(self):
        # 0.6B-class weights fit the 5080 whole, but a ring or state that eats the rest does not
        # leave the floor pool: refused, and the message names the held bytes.
        with self.assertRaises(SystemExit) as cm:
            serve._refuse_unless_pool_fits(
                _args("x/model"), pool_tokens=0, weight_bytes=1_200_000_000,
                weight_src="checkpoint headers", kv_bytes_per_token=QWEN3_8B_KV,
                vram_bytes=RTX_5080, gpu_name="NVIDIA GeForce RTX 5080",
                held_back_bytes=13_500_000_000)
        self.assertIn("held outside the pool 13.50 GB", str(cm.exception))
        self.assertIn("the whole card 17.09 GB", str(cm.exception))


def _write_header_only_checkpoint(directory: Path, tensor_bytes: dict) -> None:
    """One safetensors file whose header declares `tensor_bytes` and holds no data."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, size in tensor_bytes.items():
        header[name] = {"dtype": "U8", "shape": [size], "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    (directory / "model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob)


class ApplyAutoConfigRefusesTest(unittest.TestCase):
    """The whole generic branch: Qwen3-8B's checkpoint on a 5080 stops in `_apply_auto_config`,
    before `max_num_seqs` is touched and before any weight is loaded."""

    def _run(self, card_bytes, weights):
        hf = types.SimpleNamespace(
            num_hidden_layers=36, num_key_value_heads=8, head_dim=128, hidden_size=4096,
            num_attention_heads=32, intermediate_size=12288, vocab_size=151936,
            max_position_embeddings=40960, architectures=["Qwen3ForCausalLM"],
            model_type="qwen3")
        profile = {"name": "NVIDIA GeForce RTX 5080", "vram_gb": card_bytes / 1e9,
                   "bandwidth_gbs": 960.0, "sms": 84, "cc": "12.0"}
        env = {k: v for k, v in os.environ.items()
               if k not in ("TND_MAX_PREFILL_TOKENS", "TND_AUTOCONFIG_ARGS",
                            "TND_EP_WORLD_SIZE", "TND_TP_WORLD_SIZE")}
        with TemporaryDirectory() as d, mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(serve, "_device_profile", return_value=profile), \
                mock.patch.object(serve, "_v41_hf_config", return_value=hf):
            _write_header_only_checkpoint(Path(d), {"model.embed_tokens.weight": weights})
            args = _args(d, max_num_seqs=64, expected_seq_len=0, max_prefill_tokens=None,
                         quantization="skip", trust_remote_code=False, max_blocks_per_seq=None,
                         kv_cache_dtype="auto")
            serve._apply_auto_config(args, explicit_max_num_seqs=False)
            return args

    def test_qwen3_8b_on_a_5080_stops_before_the_load(self):
        with self.assertRaises(SystemExit) as cm:
            self._run(RTX_5080, QWEN3_8B_WEIGHTS)
        self.assertIn("does not fit one NVIDIA GeForce RTX 5080", str(cm.exception))

    def test_the_same_model_on_a_32_gb_card_starts(self):
        args = self._run(32607 * 2**20, QWEN3_8B_WEIGHTS)
        self.assertGreater(args.max_num_seqs, 0)


class LauncherParityTest(unittest.TestCase):
    """`tnd-serve` refuses from config.json with copies of the same numbers
    (`csrc/serve_auto/serving_profile.h`, `kFit*`). A change to one side fails here."""

    def test_the_cpp_fit_constants_match_the_engine(self):
        src = PROFILE_H.read_text(encoding="utf-8")

        def const(name):
            m = re.search(rf"constexpr \w+ {name} = ([0-9.]+)(?:ull)?;", src)
            self.assertIsNotNone(m, name)
            return float(m.group(1))

        import inspect
        floor = re.search(r"headroom = max\(([0-9.e]+), frac \* vram_bytes\)",
                          inspect.getsource(serve._estimate_pool_tokens))
        self.assertIsNotNone(floor, "the headroom rule in serve._estimate_pool_tokens moved")
        self.assertEqual(const("kFitHeadroomFloorBytes"), float(floor.group(1)))
        self.assertEqual(const("kFitHeadroomFraction"), serve.ENGINE_SHARE_HEADROOM_FRACTION)
        self.assertEqual(const("kFitMinKvBlocks"), _AUTO_BLOCKS_FLOOR)
        from tnd.config import CacheConfig
        self.assertEqual(const("kFitBlockTokens"), CacheConfig().block_size)


if __name__ == "__main__":
    unittest.main()
