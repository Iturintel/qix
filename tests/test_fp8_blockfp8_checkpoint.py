"""The tiny block-FP8 fixture builder.

WHY THIS TOOL AND THESE TESTS EXIST
-----------------------------------
The sglang wedge's block-FP8 route only activates on a checkpoint that ARRIVES
quantized, and every checkpoint in that layout named anywhere in this repo is a
400-700 GiB frontier MoE. So "does the wedge engage?" cost eight GPUs and a
704 GiB download -- ~$580 on 2026-08-18, to find a one-line packaging bug.
`tools/make_blockfp8_checkpoint.py` makes the same question cost about a dollar.

Most of these assertions are torch-free source/behaviour checks so they run on CPU
CI. The two that need real tensors are gated, matching how
`tests/test_fp8_blockfp8_linear.py` splits its own suite.

Run:
    python3 -m unittest tests.test_make_blockfp8_checkpoint -v
"""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "make_blockfp8_checkpoint.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("_mk_blockfp8", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # torch is imported lazily inside main()
    return mod


mk = _load_tool()


class ConversionRuleTest(unittest.TestCase):
    """Which weights become fp8 -- and it must not drift from the loader's rule.

    The rule is shared with `tests/test_fp8_moe_gemm.py::_is_convertible_linear`,
    which mirrors what real GLM-5.x / DeepSeek-V3 FP8 checkpoints do. A fixture
    that converted a different set would be testing a layout no engine ships.
    """

    CONVERT = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    ]
    KEEP = [
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.layers.0.input_layernorm.weight",
        "model.norm.weight",
        "model.layers.3.mlp.gate.weight",            # the MoE ROUTER
        "model.layers.0.self_attn.indexer.k_norm.weight",
        "model.layers.0.self_attn.q_proj.bias",      # not a .weight
    ]

    def test_the_linears_convert(self):
        for key in self.CONVERT:
            with self.subTest(key=key):
                self.assertTrue(mk._is_convertible_linear(key))

    def test_everything_else_stays_in_the_model_dtype(self):
        for key in self.KEEP:
            with self.subTest(key=key):
                self.assertFalse(mk._is_convertible_linear(key))

    def test_the_router_gate_is_never_quantized(self):
        """Quantizing a router changes WHICH expert is selected, not just how
        precisely it computes -- a different class of error from a lossy GEMM."""
        self.assertFalse(
            mk._is_convertible_linear("model.layers.3.mlp.gate.weight"))


class ServedWidthTest(unittest.TestCase):
    """The width the wedge gates on is the width the ENGINE builds, not the file's.

    This is the bug the first draft of the tool shipped with. TinyLlama stores
    `gate_proj` and `up_proj` separately at [5632, 2048]; sglang builds them as one
    `MergedColumnParallelLinear` named `gate_up_proj` at [11264, 2048], and
    `_PROJ_NAMES` matches the FUSED name. Reporting 5632 made the tool warn that
    nothing would engage, when in fact 11264 clears the default 8192 floor.
    """

    class _T:
        def __init__(self, shape):
            self.shape = shape

    def _sd(self, **shapes):
        return {k: self._T(v) for k, v in shapes.items()}

    def test_split_gate_and_up_are_reported_fused(self):
        sd = self._sd(**{
            "model.layers.0.mlp.gate_proj.weight": (5632, 2048),
            "model.layers.0.mlp.up_proj.weight": (5632, 2048),
        })
        self.assertEqual(mk._served_widths(sd)["gate_up_proj"], 11264)

    def test_an_already_fused_checkpoint_is_not_doubled(self):
        """GLM-style checkpoints ship `gate_up_proj` already merged. Applying the
        fusion arithmetic twice would overstate the width by 2x."""
        sd = self._sd(**{
            "model.layers.0.mlp.gate_up_proj.weight": (11264, 2048)})
        self.assertEqual(mk._served_widths(sd)["gate_up_proj"], 11264)

    def test_down_proj_is_not_fused(self):
        sd = self._sd(**{"model.layers.0.mlp.down_proj.weight": (2048, 5632)})
        self.assertEqual(mk._served_widths(sd)["down_proj"], 5632)

    def test_only_PROJ_NAMES_roles_are_reported(self):
        """Attention projections are never wrapped, so counting them would
        misreport whether the wedge engages."""
        sd = self._sd(**{
            "model.layers.0.self_attn.q_proj.weight": (2048, 2048),
            "model.layers.0.mlp.down_proj.weight": (2048, 5632)})
        self.assertEqual(set(mk._served_widths(sd)), {"down_proj"})

    def test_tinyllama_clears_the_default_width_floor(self):
        """The reason TinyLlama is the default fixture: engagement needs no env
        override, so a passing run cannot be explained by a relaxed threshold."""
        sd = self._sd(**{
            "model.layers.0.mlp.gate_proj.weight": (5632, 2048),
            "model.layers.0.mlp.up_proj.weight": (5632, 2048)})
        self.assertGreaterEqual(mk._served_widths(sd)["gate_up_proj"], 8192)


class ToolContractTest(unittest.TestCase):
    """Properties of the tool itself, asserted against its source."""

    @classmethod
    def setUpClass(cls):
        cls.src = TOOL.read_text(encoding="utf-8")

    def test_the_block_size_is_the_kernel_grid(self):
        """128 is not a tunable: it is the grid `blockfp8_linear` indexes and the
        only value the wedge's predicate accepts."""
        self.assertEqual(mk.BLOCK, 128)
        self.assertIn('"weight_block_size": [BLOCK, BLOCK]', self.src)

    def test_the_config_declares_the_layout_the_wedge_matches(self):
        for field in ('"quant_method": "fp8"', '"fmt": "e4m3"'):
            self.assertIn(field, self.src)

    def test_off_grid_dims_are_refused_before_anything_is_written(self):
        """A partial output directory looks complete. The per-tensor quantizer
        aborts loudly, which is right for one tensor and wrong for a checkpoint."""
        i = self.src.index("off_grid = [")
        j = self.src.index("os.makedirs(args.out")
        self.assertLess(i, j)

    def test_dry_run_needs_no_weights(self):
        """A --dry-run that downloads 2 GiB is not a dry run. It answers both of
        its questions from config.json alone."""
        body = self.src.split("if args.dry_run:", 1)[1].split("return 0", 1)[0]
        self.assertIn("_config_only", body)
        self.assertNotIn("_load_state_dict", body)

    def test_it_says_what_the_fixture_is_not(self):
        """Block-FP8 of a 1.1B model loses accuracy. Anyone reading a number off
        this fixture must see that it is a wiring artifact."""
        self.assertIn("engagement only, never a throughput", self.src)

    def test_it_reuses_the_shipped_quantizer(self):
        """`quantize_expert_tensor` already produces this exact layout. A second
        implementation would be a second thing to keep in step with the kernels."""
        self.assertIn(
            "from tnd.kernels.fp8_moe_quant import quantize_expert_tensor",
            self.src)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
    "torch + safetensors required")
class RoundTripTest(unittest.TestCase):
    """Quantize -> dequantize must reproduce the original weight.

    Cheap and CPU-only: the point of the fixture is that its correctness does not
    need a GPU.
    """

    def test_a_block_quantized_weight_dequantizes_to_itself(self):
        import torch
        import sys
        sys.path.append(str(REPO / "python"))
        try:
            from tnd.kernels.fp8_moe_quant import quantize_expert_tensor
        except Exception as exc:            # triton absent on some hosts
            self.skipTest(f"tnd.kernels unavailable: {exc}")
        torch.manual_seed(0)
        w = torch.randn(256, 512) * 0.05
        payload, scale, _ = quantize_expert_tensor(w)
        self.assertIs(payload.dtype, torch.float8_e4m3fn)
        self.assertIs(scale.dtype, torch.float32)
        self.assertEqual(tuple(scale.shape), (256 // 128, 512 // 128))
        deq = payload.to(torch.float32) * (
            scale.repeat_interleave(128, 0).repeat_interleave(128, 1))
        cos = torch.nn.functional.cosine_similarity(
            deq.flatten(), w.flatten(), dim=0).item()
        self.assertGreater(cos, 0.999, f"cos={cos}")


if __name__ == "__main__":
    unittest.main()
