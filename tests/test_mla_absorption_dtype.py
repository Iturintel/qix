"""MLA absorbs `kv_b_proj` instead of multiplying by it, so it needs real floats.

WHAT HAPPENED (8xB300, GLM-5.2-FP8, TP=8, 2026-08-26). With the dense FP8
resident path on, every request died in the MLA prefill:

    File "tnd/models/deepseek.py", line 913, in forward
      k_nope = torch.einsum("tl,hpl->thp", kv_c_n_p, self.W_UK_T)
    RuntimeError: expected scalar type BFloat16 but found Float8_e4m3fn

Torch names neither the tensor, nor the layer, nor the cause. Localising it cost
a model load per guess -- and a load of this checkpoint is minutes of an eight-
GPU node.

THE SHAPE OF THE BUG. Every dense linear in this model is a GEMM, and the
block-FP8 kernel consumes the checkpoint's e4m3 payload directly -- that is the
whole point of the resident path, and it is why the weights can stay half-width.
`kv_b_proj` is the ONE exception: MLA never multiplies by it. It splits the
weight into `W_UK_T`/`W_UV` and contracts those with the latent
(`process_weights_after_loading`), so there is no kernel in the path and a
resident payload reaches `torch.einsum` raw.

WHERE THE RULE HAS TO LIVE. The loader already excludes this key
(`model_loader._DENSE_FP8_EXCLUDED_SUFFIXES`). That is a NAME match, in a
different file, from the code whose requirement it encodes -- rename the module,
add another absorbed projection, or load through a second path and the exclusion
silently stops applying while the requirement is unchanged. So the guard belongs
at the absorption itself, and the loader exclusion drops to what it should have
been: an optimisation that avoids allocating a payload nobody can use.

DEQUANTIZE, NEVER CAST. `.to(bfloat16)` on an e4m3 payload drops the per-block
inverse scale. It produces a tensor of the right shape and dtype holding wrong
numbers -- a server that starts, serves, and reports a benchmark figure. The
crash it replaces is strictly better, so a payload with no usable scale grid
raises instead.

These tests are CPU-only: a stub module with the two buffers, no checkpoint and
no GPU.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_BUILD = os.environ.get("TND_BUILD_DIR", os.path.join(_REPO, "build"))
if os.path.isdir(_BUILD):
    sys.path.insert(0, _BUILD)
sys.path.insert(0, os.path.join(_REPO, "python"))

import torch  # noqa: E402


def _absorb(kv_b_proj):
    """Call the real method with a stub owner -- no config, no model tree."""
    from tnd.models.deepseek import DeepSeekMLA

    class _Stub:
        pass

    s = _Stub()
    s.kv_b_proj = kv_b_proj
    return DeepSeekMLA._absorbable_kv_b_weight(s)


class _FakeLinear:
    def __init__(self, weight, scale=None):
        self.weight = weight
        if scale is not None:
            self.weight_scale_inv = scale


_HAS_FP8 = hasattr(torch, "float8_e4m3fn")


class FloatWeightPassesThroughTest(unittest.TestCase):

    def test_bf16_is_returned_unchanged_and_uncopied(self):
        """The default path must stay free: same tensor object, no dequant."""
        w = torch.randn(320, 512, dtype=torch.bfloat16)
        out = _absorb(_FakeLinear(w))
        self.assertIs(w, out)

    def test_fp16_and_fp32_are_also_accepted(self):
        for dt in (torch.float16, torch.float32):
            w = torch.randn(320, 512, dtype=dt)
            self.assertIs(w, _absorb(_FakeLinear(w)))


@unittest.skipUnless(_HAS_FP8, "torch has no float8_e4m3fn")
class ResidentPayloadIsDequantizedTest(unittest.TestCase):

    @staticmethod
    def _bundle(n=256, k=512, br=128, bc=128):
        ref = torch.randn(n, k, dtype=torch.float32) * 0.05
        payload = ref.to(torch.float8_e4m3fn)
        scale = torch.rand(n // br, k // bc, dtype=torch.float32) + 0.5
        return payload, scale

    def test_the_result_matches_the_loader_s_own_dequantizer(self):
        """Same arithmetic as the dequantize path, so the resident and
        non-resident loads of this weight cannot disagree."""
        from tnd.model_loader import _dequant_fp8_block
        payload, scale = self._bundle()
        got = _absorb(_FakeLinear(payload, scale))
        want = _dequant_fp8_block(payload, scale, 128, 128, torch.bfloat16)
        self.assertEqual(torch.bfloat16, got.dtype)
        self.assertTrue(torch.equal(want, got))

    def test_a_plain_cast_would_have_been_wrong(self):
        """Pins the reason this dequantizes: the scale is not decoration.

        If a future edit 'simplifies' this to `.to(bfloat16)`, the numbers move
        -- silently, and only in the FP8-resident configuration.
        """
        payload, scale = self._bundle()
        scale.fill_(3.0)                       # far from 1.0, so a cast diverges
        got = _absorb(_FakeLinear(payload, scale))
        cast = payload.to(torch.bfloat16)
        self.assertFalse(torch.equal(cast, got))

    def test_an_edge_tile_is_covered(self):
        """Rows that do not fill the last tile still dequantize -- GLM's local
        shard widths are not all multiples of the block."""
        from tnd.kernels.fp8_linear_module import FP8_BLOCK
        from tnd.model_loader import _dequant_fp8_block
        n, k = 2 * FP8_BLOCK + 7, 2 * FP8_BLOCK
        payload = (torch.randn(n, k) * 0.05).to(torch.float8_e4m3fn)
        scale = torch.rand(3, 2, dtype=torch.float32) + 0.5
        got = _absorb(_FakeLinear(payload, scale))
        want = _dequant_fp8_block(payload, scale, FP8_BLOCK, FP8_BLOCK,
                                  torch.bfloat16)
        self.assertTrue(torch.equal(want, got))


@unittest.skipUnless(_HAS_FP8, "torch has no float8_e4m3fn")
class RefusesRatherThanGuessesTest(unittest.TestCase):

    def test_a_payload_with_no_scale_raises_and_names_the_weight(self):
        payload = torch.randn(256, 512).to(torch.float8_e4m3fn)
        with self.assertRaises(RuntimeError) as cm:
            _absorb(_FakeLinear(payload))
        msg = str(cm.exception)
        self.assertIn("kv_b_proj", msg)
        self.assertIn("weight_scale_inv", msg)

    def test_a_scale_grid_that_is_not_the_kernel_s_block_size_raises(self):
        """THE ONE I GOT WRONG FIRST. Deriving the tile size from the two shapes
        looks safe and is not: ceil(256/5)=52 and ceil(256/52)=5, so a 5-row
        grid round-trips through the derivation and dequantizes 256 rows on
        52-row tiles. Validate against the block size the kernel is compiled
        with instead of inferring one."""
        payload = torch.randn(256, 512).to(torch.float8_e4m3fn)
        bad = torch.rand(5, 8, dtype=torch.float32)
        self.assertEqual(5, -(-256 // -(-256 // 5)))   # the round-trip does hold
        with self.assertRaises(RuntimeError) as cm:
            _absorb(_FakeLinear(payload, bad))
        self.assertIn("scale grid", str(cm.exception))

    def test_the_error_is_raised_not_swallowed_into_a_cast(self):
        """The failure mode being prevented is a server that starts and serves
        wrong numbers, so these paths must never fall back to `.to()`."""
        payload = torch.randn(256, 512).to(torch.float8_e4m3fn)
        for mod in (_FakeLinear(payload),
                    _FakeLinear(payload, torch.rand(5, 8))):
            with self.assertRaises(RuntimeError):
                _absorb(mod)


class LoaderExclusionStillHoldsTest(unittest.TestCase):
    """The absorption guard makes the loader exclusion an optimisation, not the
    thing correctness rests on -- but the optimisation is still worth keeping,
    because it avoids allocating an e4m3 copy nothing can consume."""

    def test_kv_b_proj_is_still_kept_off_the_resident_path(self):
        os.environ["TND_DENSE_FP8_RESIDENT"] = "1"
        try:
            from tnd.model_loader import (
                _Fp8BlockQuant, _dense_fp8_resident_active,
            )
            fp8q = _Fp8BlockQuant(block_size=(128, 128),
                                  modules_to_not_convert=[])
            k = "model.layers.3.self_attn.kv_b_proj.weight"
            self.assertFalse(_dense_fp8_resident_active(fp8q, None, k))
        finally:
            os.environ.pop("TND_DENSE_FP8_RESIDENT", None)

    def test_the_other_mla_projections_are_still_resident(self):
        """The exclusion must be one weight, not a blanket opt-out of the
        feature -- q_b_proj/kv_a_proj/o_proj are real GEMMs and stay resident."""
        os.environ["TND_DENSE_FP8_RESIDENT"] = "1"
        try:
            from tnd.model_loader import (
                _Fp8BlockQuant, _dense_fp8_resident_active,
            )
            fp8q = _Fp8BlockQuant(block_size=(128, 128),
                                  modules_to_not_convert=[])
            for name in ("q_b_proj", "kv_a_proj_with_mqa", "o_proj"):
                k = f"model.layers.3.self_attn.{name}.weight"
                self.assertTrue(_dense_fp8_resident_active(fp8q, None, k), k)
        finally:
            os.environ.pop("TND_DENSE_FP8_RESIDENT", None)


if __name__ == "__main__":
    unittest.main()
