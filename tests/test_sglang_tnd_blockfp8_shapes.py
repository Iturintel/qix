"""Do the models this arm exists for actually clear the width threshold?

THIS IS THE TEST THAT WOULD HAVE SAVED AN 8xB200 NODE. `sglang_accel_fp8` was
dispatchable on a block-FP8 checkpoint, would boot, would report no error --
and would wrap ZERO projection modules, because `_shape_eligible`'s 8192 floor
is wider than GLM-5.x's entire projection set. `apply_patch` logs a warning and
returns 0; nothing raises; the engagement gate then voids the arm after the GPU
time is spent.

Pure integer arithmetic against dimensions read from the published
`config.json` files, so it needs no GPU, no torch, no sglang and no network.
The dimensions are asserted directly rather than by importing
`sglang_tnd.patch`, which needs torch and cannot import on a CPU CI host --
gating this behind that import would mean it never runs. `PredicateWiringTest`
covers the other half: that the shipped code and launch line use the floor
these numbers require.

Run:
    python3 -m unittest tests.test_sglang_tnd_blockfp8_shapes -v
"""

from __future__ import annotations

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PATCH = REPO / "integrations" / "sglang-tnd" / "sglang_tnd" / "patch.py"
NODE = REPO / "scripts" / "bench-node.sh"

# Published dimensions. GLM-5.1/5.1-FP8 read from
# https://huggingface.co/zai-org/GLM-5.1-FP8/resolve/main/config.json on
# 2026-08-17; GLM-5.2 differs in moe_intermediate_size, which is exactly the
# kind of drift a hardcoded single model would hide.
MODELS = {
    "GLM-5.1": {
        "hidden_size": 6144,
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "first_k_dense_replace": 3,
        "num_hidden_layers": 78,
    },
    "GLM-5.2": {
        "hidden_size": 5120,
        "intermediate_size": 12288,
        "moe_intermediate_size": 1536,
        "first_k_dense_replace": 3,
        "num_hidden_layers": 92,
    },
}

TP = 8


def _projection_widths(cfg, tp=TP):
    """`{name: max(N, K)}` for every module `_PROJ_NAMES` would match.

    SGLang shards a ColumnParallel `gate_up_proj` on N and a RowParallel
    `down_proj` on K, so the LOCAL shape is what the predicate sees -- using the
    unsharded shape would make a TP=8 cell look eligible when it is not.
    """
    h = cfg["hidden_size"]
    dense_i = cfg["intermediate_size"] // tp
    moe_i = cfg["moe_intermediate_size"] // tp
    return {
        # Layers < first_k_dense_replace carry a conventional dense MLP.
        "mlp.gate_up_proj": max(2 * dense_i, h),
        "mlp.down_proj": max(h, dense_i),
        # Every later layer's shared expert. The 256 ROUTED experts are a 3-D
        # stacked tensor and go to the MoE seam, not here.
        "mlp.shared_experts.gate_up_proj": max(2 * moe_i, h),
        "mlp.shared_experts.down_proj": max(h, moe_i),
    }


class WidthThresholdTest(unittest.TestCase):
    """The arithmetic, stated so the failure cannot be silent again."""

    def test_8192_rejects_every_glm5_projection(self):
        """THE DEFECT. Both GLM-5.x checkpoints are 5120/6144 wide, so an 8192
        floor excludes the entire family by construction -- not by tuning."""
        for model, cfg in MODELS.items():
            for name, width in _projection_widths(cfg).items():
                with self.subTest(model=model, module=name):
                    self.assertLess(
                        width, 8192,
                        f"{model} {name} is {width} wide; if this ever reaches "
                        f"8192 the premise of this test changed")

    def test_4096_admits_the_gate_up_projections(self):
        """The floor the accelerated arm ships. It must admit the projections
        the placement table actually arms (`gate_up_proj` family); the
        down-projections are left on stock by the cap-90 row regardless."""
        for model, cfg in MODELS.items():
            widths = _projection_widths(cfg)
            for name in ("mlp.gate_up_proj",
                         "mlp.shared_experts.gate_up_proj"):
                with self.subTest(model=model, module=name):
                    self.assertGreaterEqual(widths[name], 4096)

    def test_the_width_is_the_hidden_size_not_the_intermediate(self):
        """WHY 8192 was the wrong floor for this family, in one assertion.

        At TP=8 the sharded intermediate dim is small (1536/8=192 on GLM-5.2's
        shared expert), so `max(N, K)` is decided by the UNSHARDED hidden size.
        A floor above any hidden size the family ships can never be met, no
        matter how large the model is overall -- which is how a 1T-parameter
        MoE came to have zero eligible projections."""
        for model, cfg in MODELS.items():
            with self.subTest(model=model):
                w = _projection_widths(cfg)["mlp.shared_experts.gate_up_proj"]
                self.assertEqual(w, cfg["hidden_size"])

    def test_most_layers_are_moe_so_the_dense_seam_is_a_minority(self):
        """Scale-setting, and it shapes how the result must be read: only the
        first `first_k_dense_replace` layers have a conventional MLP, so the
        dense wedge can never be the headline on this model. The MoE seam is."""
        for model, cfg in MODELS.items():
            with self.subTest(model=model):
                dense = cfg["first_k_dense_replace"]
                self.assertLess(dense / cfg["num_hidden_layers"], 0.05)


class PredicateWiringTest(unittest.TestCase):
    """The two routes that consume a checkpoint in place use the new floor."""

    @classmethod
    def setUpClass(cls):
        cls.src = PATCH.read_text(encoding="utf-8")

    def test_the_blockfp8_route_uses_its_own_predicate(self):
        block = self.src.split("def _wrap_linear_blockfp8", 1)[1]
        block = block.split("def _wrap_linear_nvfp4", 1)[0]
        self.assertIn("_blockfp8_shape_eligible(n, k)", block)

    def test_the_nvfp4_route_uses_it_too(self):
        block = self.src.split("def _wrap_linear_nvfp4", 1)[1]
        block = block.split("def _wrap_linear_int8", 1)[0]
        self.assertIn("_blockfp8_shape_eligible(n, k)", block)

    def test_the_quantize_at_load_routes_keep_the_ORIGINAL_floor(self):
        """The 8192 was derived for a GEMM that pays for a quantize and a
        dequant. Moving those routes would silently re-shape every published
        A100/H100 cell, so they must still call `_shape_eligible`."""
        for route in ("_wrap_linear_int8", "_wrap_linear_fp8"):
            with self.subTest(route=route):
                block = self.src.split(f"def {route}", 1)[1].split("\ndef ", 1)[0]
                self.assertIn("_shape_eligible(n, k)", block)
                self.assertNotIn("_blockfp8_shape_eligible(n, k)", block)

    def test_the_new_floor_defaults_to_the_old_one(self):
        """Nothing may move until a dispatch asks. The default is the existing
        constant, not a literal, so the two cannot drift apart."""
        self.assertIn(
            '_BLOCKFP8_MIN_DIM = _env_int("TND_SGLANG_BLOCKFP8_MIN_DIM", '
            '_QUANT_MIN_DIM)', self.src)

    def test_the_accel_arm_sets_the_floor_it_needs(self):
        """A predicate nobody sets is a predicate that changes nothing. The
        `sglang_accel_fp8` launch line must export a value that admits 6144,
        and it must stay overridable so a sweep can move it."""
        node = NODE.read_text(encoding="utf-8")
        line = next(l for l in node.splitlines()
                    if "TND_SGLANG_FP8_WEIGHTS=1" in l and "exec" in l)
        self.assertIn("TND_SGLANG_BLOCKFP8_MIN_DIM", line)
        self.assertIn("${TND_SGLANG_BLOCKFP8_MIN_DIM:-", line)
        floor = int(line.split("TND_SGLANG_BLOCKFP8_MIN_DIM:-", 1)[1]
                    .split("}", 1)[0])
        for cfg in MODELS.values():
            self.assertLessEqual(floor,
                                 _projection_widths(cfg)["mlp.gate_up_proj"])

    def test_the_int8_arm_does_not_get_the_floor(self):
        """`sglang_accel` is the INT8 arm and its route is unchanged; giving it
        the knob would imply a behaviour change it did not get."""
        node = NODE.read_text(encoding="utf-8")
        int8_line = next(
            l for l in node.splitlines()
            if "TND_SGLANG_ACCEL=1 &&" in l and "TND_SGLANG_FP8_WEIGHTS" not in l)
        self.assertNotIn("TND_SGLANG_BLOCKFP8_MIN_DIM", int8_line)


if __name__ == "__main__":
    unittest.main()
