"""Hybrid (linear + full attention) row sizing in `tnd.serve`: rows, linear state, state checkpoint
planes and the KV pool are priced together, and the rows stop at the decode saturation.

Qwen3.6-35B-A3B on 1x H200 (zero flags): the start-up estimate reserved linear state for 536
rows, 32.45 GiB at 61.9 MiB each, and the state checkpoint planes took another 4.20 GiB (70
planes). At most 93 rows ever ran. The decode step on that card costs a + c * rows with a = 15.20
ms and c = 0.4633 ms, so rows past 295 add cost and almost no throughput. The cases below call
`_hybrid_rows_planes_pool` directly on CPU with the byte counts of those runs. The weights of the
FP8 checkpoint (about 35 GiB) are an assumption: no run measured them here.

    PYTHONPATH=python python3 -m pytest tests/test_hybrid_row_sizing.py -q
"""
from __future__ import annotations

import os
import re
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch  # noqa: E402

import tnd.serve as serve  # noqa: E402
from tnd.kv_spec import plane_bytes  # noqa: E402
from tnd.models.qwen3_x_moe import (TndQwen3XMoeForCausalLM,  # noqa: E402
                                    derive_state_checkpoint_planes,
                                    linear_state_bytes_per_request, linear_state_store_rows,
                                    state_checkpoint_plane_bytes)

GIB = 1024 ** 3
KV_PER_TOKEN = 20_480          # 10 full-attention layers x 2 (K, V) x 2 KV heads x 256 x 2 B
ROW_CEILING = 1_024            # `_AUTO_MAX_NUM_SEQS_PROVISIONAL`
SEQ_CAP = 262_144              # per-sequence cap, tokens (the checkpoint's context)
OLD_H200_ROWS = 536            # the 1x H200 run's `max_num_seqs`

Q36 = types.SimpleNamespace(
    model_type="qwen3_5_moe_text", num_hidden_layers=40,
    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
    hidden_size=2048, vocab_size=248320, num_attention_heads=16, num_key_value_heads=2,
    head_dim=256, linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128,
    linear_num_key_heads=16, linear_num_value_heads=32, num_experts=256, num_experts_per_tok=8,
    moe_intermediate_size=512, shared_expert_intermediate_size=512)
STATE_PER_ROW = linear_state_bytes_per_request(Q36)       # 64,880,760 B
PLANE_BYTES = state_checkpoint_plane_bytes(Q36)           # 32,931,840 B (bf16 recurrent state)

#: torch `total_memory` of each card: the H100 and H200 the repo's tests use, the B200 of the
#: V4 prefill-budget test and the B300 of the V4 W6 test.
CARDS = {"h100": 85_017_000_000, "h200": 150_100_000_000,
         "b200": 191_500_000_000, "b300": 287_400_000_000}
WEIGHTS = {"bf16": int(65.39 * GIB), "fp8": 35 * GIB}      # fp8: an assumption, see the header


def _args(**kw):
    base = dict(gpu_memory_utilization=None, expert_parallel_size=1, tensor_parallel_size=1,
                expected_seq_len=0)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _pricing(args, vram, weights):
    return lambda held: serve._estimate_pool_tokens(
        args, weights + held, KV_PER_TOKEN, vram, engine_share=True)


def _expected_len(args, vram, weights):
    """The tokens per row `_apply_auto_config` hands the rule: the pool priced with no state,
    divided over the row ceiling."""
    pool = serve._estimate_pool_tokens(args, weights, KV_PER_TOKEN, vram, engine_share=True)
    return serve._boot_expected_seq_len(args, pool, ROW_CEILING, SEQ_CAP)[0]


def _plan(family, weights, *, checkpoints=True, explicit=None, **args_kw):
    args = _args(**args_kw)
    vram = CARDS[family]
    return serve._hybrid_rows_planes_pool(
        pool_tokens_for=_pricing(args, vram, weights), free_after_weights=vram - weights,
        state_per_row=STATE_PER_ROW, plane_bytes=PLANE_BYTES, kv_per_token=KV_PER_TOKEN,
        exp_len=_expected_len(args, vram, weights), row_ceiling=ROW_CEILING, gpu_family=family,
        explicit_rows=explicit, checkpoints_on=checkpoints)


def _old_rule(family, weights):
    """The rule this one replaced (serve.py at 65046652a): rows from the pool priced without
    the state, state held back for them, no planes. Returns ``(rows, state bytes, pool)``."""
    args, vram = _args(), CARDS[family]
    pool = serve._estimate_pool_tokens(args, weights, KV_PER_TOKEN, vram, engine_share=True)
    exp_len = serve._boot_expected_seq_len(args, pool, ROW_CEILING, SEQ_CAP)[0]
    per_row = exp_len + -(-STATE_PER_ROW // KV_PER_TOKEN)
    rows = max(1, min(ROW_CEILING, pool // per_row))
    state = linear_state_store_rows(rows) * STATE_PER_ROW
    return rows, state, serve._estimate_pool_tokens(args, weights + state, KV_PER_TOKEN, vram,
                                                    engine_share=True)


def _budget_bytes(family, weights):
    """What the card holds for state, planes and KV: the share, minus weights and headroom."""
    vram = CARDS[family]
    return vram - weights - max(2.0e9, serve.ENGINE_SHARE_HEADROOM_FRACTION * vram)


class HybridRowSizing(unittest.TestCase):

    def test_the_plane_the_estimate_prices_is_the_plane_the_model_allocates(self):
        # Qwen3.6-35B-A3B: 30 linear layers x (conv 8,192 x 3 x 2 B + recurrent 32 x 128 x 128 x 2 B:
        # the saved state is bf16, where the live state is fp32).
        self.assertEqual(PLANE_BYTES, 30 * (8192 * 3 * 2 + 32 * 128 * 128 * 2))
        cfg = dict(
            model_type="qwen3_5_moe_text", vocab_size=128, hidden_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4,
            linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
            linear_num_value_heads=4, moe_intermediate_size=32, shared_expert_intermediate_size=32,
            num_experts=8, num_experts_per_tok=2, rms_norm_eps=1e-6, max_position_embeddings=4096,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            rope_parameters=dict(rope_type="default", rope_theta=10_000_000.0,
                                 partial_rotary_factor=0.25))
        config = types.SimpleNamespace(**cfg)
        model = TndQwen3XMoeForCausalLM(config)
        for dtype, width in ((torch.bfloat16, 2), (torch.float32, 4)):
            self.assertEqual(plane_bytes(model.state_checkpoint_spec(dtype), 1),
                             state_checkpoint_plane_bytes(config, width))
        with self.assertRaises(ValueError):
            state_checkpoint_plane_bytes(config, 1)

    def test_rows_planes_and_pool_across_cards_checkpoints_and_flags(self):
        """Scenario table: 2 checkpoints x 4 cards x 2 weights, then the H200 against the old rule,
        the operator's count, and a card the weights fill."""
        sat = int(0.9 * 15.20 / (0.1 * 0.4633))
        self.assertEqual(sat, 295)
        # Zero flags: rows <= 295 (the H200 price), state + planes + pool x KV inside the budget,
        # no plane with checkpoints off, no reason that names a run.
        for wname, weights in WEIGHTS.items():
            for family in CARDS:
                for checkpoints in (True, False):
                    p = _plan(family, weights, checkpoints=checkpoints)
                    with self.subTest(f"{wname} {family} checkpoints={checkpoints}"):
                        self.assertGreaterEqual(p.rows, 1)
                        self.assertLessEqual(p.rows, sat)
                        self.assertGreaterEqual(p.pool_tokens, 0)
                        self.assertLessEqual(
                            p.state_bytes + p.planes * PLANE_BYTES + p.pool_tokens * KV_PER_TOKEN,
                            _budget_bytes(family, weights))
                        self.assertEqual(p.state_bytes,
                                         linear_state_store_rows(p.rows) * STATE_PER_ROW)
                        self.assertEqual(p.planes > 0, checkpoints)
                        if p.binding != "memory fit":      # the rows fit the pool they were priced for
                            self.assertGreaterEqual(
                                p.pool_tokens,
                                p.rows * _expected_len(_args(), CARDS[family], weights))
                        self.assertIsNone(re.search(r"\b20\d{12}\b", p.reason), p.reason)
                        self.assertIn(p.binding, p.reason)
                        self.assertIn("knee is UNMEASURED", p.reason)
                        if family == "h200":
                            self.assertNotIn("UNMEASURED on", p.reason)
                        else:
                            self.assertIn(f"UNMEASURED on {family}: the 1x H200 decode price",
                                          p.reason)
        # 1x H200 BF16: the old rule reserved state for about the 536 rows of the measured run.
        old_rows, old_state, old_pool = _old_rule("h200", WEIGHTS["bf16"])
        self.assertAlmostEqual(old_rows, OLD_H200_ROWS, delta=10)
        self.assertAlmostEqual(old_state / GIB, 32.45, delta=0.5)
        for checkpoints in (True, False):
            p = _plan("h200", WEIGHTS["bf16"], checkpoints=checkpoints)
            self.assertEqual((p.rows, p.binding), (295, "decode saturation"))
            self.assertLess(p.rows, OLD_H200_ROWS)
            self.assertLess(p.state_bytes, old_state)
            self.assertGreater(p.pool_tokens, old_pool)     # with the planes held back too
        # One H100 80 GB holds fewer rows than the saturation: memory binds, planes included.
        h100 = _plan("h100", WEIGHTS["bf16"])
        self.assertEqual(h100.binding, "memory fit")
        self.assertLessEqual(h100.rows, _old_rule("h100", WEIGHTS["bf16"])[0])
        # An explicit --max-num-seqs keeps its count, priced at that count, even above the saturation.
        for family in ("h200", "h100"):
            p = _plan(family, WEIGHTS["bf16"], explicit=64)
            self.assertEqual((p.rows, p.binding), (64, "operator"))
            self.assertIn("operator-supplied", p.reason)
            self.assertEqual(p.state_bytes, linear_state_store_rows(64) * STATE_PER_ROW)
            free = CARDS[family] - WEIGHTS["bf16"] - p.state_bytes
            self.assertEqual(p.planes, derive_state_checkpoint_planes(
                64, PLANE_BYTES, free, KV_PER_TOKEN)[0])
        self.assertEqual(_plan("h200", WEIGHTS["bf16"], explicit=400).rows, 400)
        # The weights alone exceed an operator's 0.5 share of an 80 GB card: the floor, and the
        # pool is priced at 0 tokens, never below.
        starved = _plan("h100", WEIGHTS["bf16"], gpu_memory_utilization=0.5)
        self.assertEqual((starved.rows, starved.pool_tokens, starved.binding), (1, 0, "memory fit"))
        self.assertIn("the floor", starved.reason)
        self.assertEqual(_plan("h100", WEIGHTS["bf16"], explicit=1_024).pool_tokens, 0)

    def test_the_plane_count_is_the_sessions_that_fit_beside_their_planes(self):
        """ (1x H200, BF16): 56.67 GiB free after the 295-slot state, a session
        of 21,654 tokens x 20,480 B of KV + one plane. That run held fp32 planes of 61.4 MiB
        (484.3 MiB a session): 119 sessions + 1 prompt row = 120 planes, where the old rule
        (10 % of the free memory) gave 94. The plane is now bf16, 31.4 MiB, so a session is
        454.3 MiB and the same memory holds 127 sessions + 1 prompt row = 128 planes."""
        free = int(56.67 * GIB)
        planes, why = derive_state_checkpoint_planes(295, PLANE_BYTES, free, KV_PER_TOKEN)
        self.assertEqual(planes, 128)
        self.assertIn("the 2026-12-16 run", why)
        self.assertIn("UNMEASURED", why)
        self.assertIn("a planned shared pool", why)
        # the planes never exceed what fits, and none fits in less than one plane
        self.assertEqual(derive_state_checkpoint_planes(295, PLANE_BYTES, PLANE_BYTES, KV_PER_TOKEN)[0], 1)
        self.assertEqual(derive_state_checkpoint_planes(295, PLANE_BYTES, PLANE_BYTES - 1, KV_PER_TOKEN)[0], 0)
        self.assertEqual(derive_state_checkpoint_planes(295, PLANE_BYTES, -5, KV_PER_TOKEN)[0], 0)
        # a CPU run reads no memory: two per slot
        self.assertEqual(derive_state_checkpoint_planes(4, PLANE_BYTES, None, KV_PER_TOKEN)[0], 8)
        # the start-up estimate asks the same rule as the runner: the planes it holds back are
        # the planes the runner allocates from the memory free after the state
        p = _plan("h200", WEIGHTS["bf16"])
        free = CARDS["h200"] - WEIGHTS["bf16"] - p.state_bytes
        self.assertEqual(p.planes, derive_state_checkpoint_planes(
            max(p.rows, 2), PLANE_BYTES, free, KV_PER_TOKEN)[0])
        self.assertGreater(p.planes, 94)


class HybridRowSizingInAutoConfig(unittest.TestCase):
    """The branch of `_apply_auto_config` that calls the rule, on a mocked 1x H200."""

    def _run(self, **args_kw):
        args = types.SimpleNamespace(
            max_num_seqs=None, expected_seq_len=0, max_prefill_tokens=None, quantization="skip",
            model="unused", model_revision=None, trust_remote_code=False,
            gpu_memory_utilization=None, block_size=16, kv_cache_dtype="auto",
            expert_parallel_size=1, tensor_parallel_size=1, max_num_batched_tokens=8192)
        for k, v in args_kw.items():
            setattr(args, k, v)
        env = {k: v for k, v in os.environ.items()
               if k not in ("TND_MAX_PREFILL_TOKENS", "TND_SERVE_GPU_FAMILY",
                            "TND_QWEN36_STATE_CHECKPOINTS", "TND_AUTOCONFIG_ARGS")}
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(serve, "_device_profile", return_value={
                 "name": "NVIDIA H200", "vram_gb": CARDS["h200"] / 1e9, "bandwidth_gbs": 4800.0,
                 "sms": 132, "cc": "9.0"}), \
             mock.patch.object(serve, "_generic_pool_weight_bytes",
                               return_value=(WEIGHTS["bf16"], "test")), \
             mock.patch.object(serve, "_v41_hf_config", return_value=Q36), \
             self.assertLogs(serve.logger, level="INFO") as logs:
            serve._apply_auto_config(args, explicit_max_num_seqs=bool(args_kw.get("max_num_seqs")))
        return args, "\n".join(logs.output)

    def test_zero_flags_cap_the_rows_and_an_explicit_count_survives(self):
        args, log = self._run()
        self.assertEqual(args.max_num_seqs, 295)
        self.assertIn("rows bound by decode saturation", log)
        self.assertIn("checkpoint planes", log)
        args, log = self._run(max_num_seqs=64)
        self.assertEqual(args.max_num_seqs, 64)
        self.assertIn("operator-supplied --max-num-seqs 64", log)


if __name__ == "__main__":
    unittest.main()
