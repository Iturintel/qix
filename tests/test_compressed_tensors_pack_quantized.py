"""compressed-tensors ``pack-quantized`` int4 is read bit-exactly.

The reader in ``tnd.quant.compressed_tensors`` takes a shortcut the upstream
packer does not: because 4 divides 32, every element lies wholly inside one
int32 and the general "split elements across word boundaries" path collapses to
``word = j // 8, shift = 4 * (j % 8)``. That shortcut is correct only for
``num_bits == 4``, and nothing in the checkpoint announces when it stops being.

So these tests do not check the reader against itself. ``_reference_pack`` below
is a literal transcription of ``pack_to_int32`` from
``vllm-project/compressed-tensors``
(``src/compressed_tensors/compressors/pack_quantized/helpers.py``, read
2026-09-23), scatter-adds and all. The reader is asserted bit-exact against
that, on the real Kimi expert geometry.

The encoding trap has its own test. compressed-tensors stores ``q + 8`` and
TND's W4A16 kernels store ``q & 0xF``; both are "a nibble", both load, and only
one is right. ``test_biased_and_twos_complement_disagree`` asserts the two
readings genuinely differ, so a future refactor cannot quietly make
``to_tnd_nibbles`` a no-op and still pass.

Torch on CPU only.
"""
from __future__ import annotations

import math
import os
import sys
import unittest

import torch

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

from tnd.quant.compressed_tensors import (  # noqa: E402
    NIBBLE_BIAS_XOR,
    PackQuantizedConfig,
    dequantize_group_symmetric,
    logical_width,
    parse_pack_quantized_config,
    to_tnd_nibbles,
    unpack_int4_from_int32,
)


def _reference_pack(value: torch.Tensor, num_bits: int, packed_dim: int = 1):
    """Literal transcription of upstream ``pack_to_int32``. Do not optimise."""
    if value.dtype is not torch.int8:
        raise ValueError("Tensor must be quantized to torch.int8 before packing")

    offset = 1 << (num_bits - 1)
    value = value.to(torch.int32) + offset
    device = value.device

    if packed_dim == 0:
        value = value.transpose(0, 1)

    rows, cols = value.shape
    packed_cols = math.ceil(cols * num_bits / 32)

    padded_cols = math.ceil(cols / 32) * 32
    if padded_cols > cols:
        value = torch.nn.functional.pad(value, (0, padded_cols - cols))

    num_groups = padded_cols // 32
    rows_g = rows * num_groups
    value_g = value.reshape(rows_g, 32)
    output_g = torch.zeros(rows_g, num_bits, dtype=torch.int32, device=device)

    elem_i = torch.arange(32, device=device, dtype=torch.int32)
    bit_starts = elem_i * num_bits
    word_idx = (bit_starts // 32).long()
    bit_offset = bit_starts % 32

    output_g.scatter_add_(
        1,
        word_idx.unsqueeze(0).expand(rows_g, -1),
        value_g << bit_offset.unsqueeze(0),
    )

    ov = bit_offset + num_bits - 32
    ov_mask = ov > 0
    if ov_mask.any():
        ov_vals = value_g[:, ov_mask] >> (num_bits - ov[ov_mask]).unsqueeze(0)
        output_g.scatter_add_(
            1,
            (word_idx[ov_mask] + 1).unsqueeze(0).expand(rows_g, -1),
            ov_vals,
        )

    output = output_g.view(rows, num_groups * num_bits)[:, :packed_cols]
    if packed_dim == 0:
        output = output.transpose(0, 1)
    return output


def _rand_q(rows: int, cols: int, seed: int = 0) -> torch.Tensor:
    """Signed int4 values in [-8, 7], the full representable range."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-8, 8, (rows, cols), generator=g, dtype=torch.int8)


# The real quantization_config from moonshotai/Kimi-K2.7-Code, text_config
# branch, read 2026-09-23.
_KIMI_QUANT = {
    "config_groups": {
        "group_0": {
            "input_activations": None,
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "actorder": None,
                "block_structure": None,
                "dynamic": False,
                "group_size": 32,
                "num_bits": 4,
                "observer": "minmax",
                "observer_kwargs": {},
                "strategy": "group",
                "symmetric": True,
                "type": "int",
            },
        }
    },
    "format": "pack-quantized",
    "ignore": [
        "re:.*self_attn.*",
        "re:.*shared_experts.*",
        r"re:.*mlp\.(gate|up|gate_up|down)_proj.*",
        "re:.*lm_head.*",
        "re:.*vision_tower.*",
        "re:.*mm_projector.*",
    ],
    "kv_cache_scheme": None,
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
}


class TestUnpackMatchesUpstream(unittest.TestCase):
    """Bit-exact against the reference packer, on the shapes Kimi ships."""

    def test_gate_proj_geometry(self):
        # layers.N.mlp.experts.M.gate_proj: logical [2048, 7168] -> packed
        # [2048, 896]. Trimmed in the row dim to keep the test quick; the row
        # count is not what the packing depends on.
        q = _rand_q(64, 7168, seed=1)
        packed = _reference_pack(q, 4, packed_dim=1)
        self.assertEqual(tuple(packed.shape), (64, 896))
        self.assertIs(packed.dtype, torch.int32)

        got = unpack_int4_from_int32(packed, width=7168, packed_dim=1)
        self.assertTrue(torch.equal(got, q))

    def test_down_proj_geometry(self):
        # layers.N.mlp.experts.M.down_proj: logical [7168, 2048] -> [7168, 256]
        q = _rand_q(64, 2048, seed=2)
        packed = _reference_pack(q, 4, packed_dim=1)
        self.assertEqual(tuple(packed.shape), (64, 256))

        got = unpack_int4_from_int32(packed, width=2048, packed_dim=1)
        self.assertTrue(torch.equal(got, q))

    def test_extremes_survive(self):
        """-8 and 7 are the ends of the range and the ones sign bugs eat."""
        q = torch.tensor([[-8, 7, -8, 7, 0, -1, 1, -8] * 4], dtype=torch.int8)
        packed = _reference_pack(q, 4, packed_dim=1)
        got = unpack_int4_from_int32(packed, width=q.shape[1], packed_dim=1)
        self.assertTrue(torch.equal(got, q))

    def test_packed_dim_zero(self):
        q = _rand_q(256, 32, seed=3)
        packed = _reference_pack(q, 4, packed_dim=0)
        self.assertEqual(tuple(packed.shape), (32, 32))
        got = unpack_int4_from_int32(packed, width=256, packed_dim=0)
        self.assertTrue(torch.equal(got, q))

    def test_stacked_experts_batch_dim(self):
        """The residency stack unpacks [E, N, K/8] in one call."""
        per = [_rand_q(8, 64, seed=10 + i) for i in range(5)]
        packed = torch.stack([_reference_pack(x, 4, 1) for x in per])
        got = unpack_int4_from_int32(packed, width=64, packed_dim=1)
        self.assertTrue(torch.equal(got, torch.stack(per)))

    def test_rejects_non_int32(self):
        with self.assertRaisesRegex(ValueError, "int32"):
            unpack_int4_from_int32(
                torch.zeros(4, 4, dtype=torch.int16), width=32
            )

    def test_rejects_width_past_capacity(self):
        packed = torch.zeros(4, 8, dtype=torch.int32)  # holds 64 values
        with self.assertRaisesRegex(ValueError, "outside"):
            unpack_int4_from_int32(packed, width=65)


class TestNibbleEncoding(unittest.TestCase):
    """The biased/two's-complement distinction is real and is preserved."""

    def test_biased_and_twos_complement_disagree(self):
        """If these ever agree, ``to_tnd_nibbles`` has become a no-op."""
        q = _rand_q(4, 128, seed=4)
        packed = _reference_pack(q, 4, packed_dim=1)

        as_biased = unpack_int4_from_int32(packed, 128, biased=True)
        as_twos = unpack_int4_from_int32(packed, 128, biased=False)
        self.assertFalse(torch.equal(as_biased, as_twos))
        self.assertTrue(torch.equal(as_biased, q))

    def test_transcode_round_trips(self):
        """TND-encoded words read back as the same values under biased=False."""
        q = _rand_q(4, 128, seed=5)
        packed = _reference_pack(q, 4, packed_dim=1)

        tnd = to_tnd_nibbles(packed)
        self.assertTrue(torch.equal(unpack_int4_from_int32(tnd, 128, biased=False), q))
        # Involution: applying it twice is the identity.
        self.assertTrue(torch.equal(to_tnd_nibbles(tnd), packed))

    def test_transcode_matches_kernel_encoding(self):
        """``q & 0xF`` is what csrc/quant/w4a16_gemm.cu:143 writes."""
        q = _rand_q(2, 32, seed=6)
        tnd = to_tnd_nibbles(_reference_pack(q, 4, packed_dim=1))
        for row in range(q.shape[0]):
            for j in range(q.shape[1]):
                word = int(tnd[row, j // 8].item()) & 0xFFFFFFFF
                nib = (word >> (4 * (j % 8))) & 0xF
                self.assertEqual(nib, int(q[row, j].item()) & 0xF)

    def test_xor_constant_is_every_nibbles_high_bit(self):
        self.assertEqual(NIBBLE_BIAS_XOR, 0x88888888)

    def test_transcode_rejects_non_int32(self):
        with self.assertRaisesRegex(ValueError, "int32"):
            to_tnd_nibbles(torch.zeros(2, 2, dtype=torch.int64))


class TestLogicalWidth(unittest.TestCase):
    """``weight_shape`` is preferred; the scale product is the fallback."""

    def test_prefers_weight_shape(self):
        packed = torch.zeros(2048, 896, dtype=torch.int32)
        scale = torch.zeros(2048, 224, dtype=torch.bfloat16)
        ws = torch.tensor([2048, 7168], dtype=torch.int32)
        self.assertEqual(logical_width(packed, scale, 32, ws), 7168)

    def test_falls_back_to_scale_product(self):
        packed = torch.zeros(2048, 896, dtype=torch.int32)
        scale = torch.zeros(2048, 224, dtype=torch.bfloat16)
        self.assertEqual(logical_width(packed, scale, 32, None), 7168)

    def test_ragged_width_is_not_rounded_up(self):
        """A width that is not a whole number of groups must not over-read.

        The scale product says 64; weight_shape says 50. Trusting the product
        would read 14 values of padding as weights.
        """
        packed = torch.zeros(4, 8, dtype=torch.int32)
        scale = torch.zeros(4, 2, dtype=torch.bfloat16)
        ws = torch.tensor([4, 50], dtype=torch.int32)
        self.assertEqual(logical_width(packed, scale, 32, ws), 50)
        self.assertEqual(logical_width(packed, scale, 32, None), 64)

    def test_rejects_weight_shape_past_payload(self):
        packed = torch.zeros(4, 8, dtype=torch.int32)  # 64 values
        scale = torch.zeros(4, 4, dtype=torch.bfloat16)
        ws = torch.tensor([4, 100], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "only holds"):
            logical_width(packed, scale, 32, ws)

    def test_rejects_weight_shape_past_scale_grid(self):
        packed = torch.zeros(4, 16, dtype=torch.int32)  # 128 values
        scale = torch.zeros(4, 2, dtype=torch.bfloat16)  # covers 64
        ws = torch.tensor([4, 128], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "scale grid"):
            logical_width(packed, scale, 32, ws)


class TestDequantize(unittest.TestCase):
    def test_group_scale_applies_per_group(self):
        q = torch.tensor([[1, 2, 3, 4]], dtype=torch.int8)
        scale = torch.tensor([[10.0, 100.0]], dtype=torch.float32)
        got = dequantize_group_symmetric(q, scale, group_size=2, dtype=torch.float32)
        self.assertTrue(torch.equal(got, torch.tensor([[10.0, 20.0, 300.0, 400.0]])))

    def test_ragged_tail_group(self):
        q = torch.tensor([[1, 1, 1]], dtype=torch.int8)
        scale = torch.tensor([[2.0, 5.0]], dtype=torch.float32)
        got = dequantize_group_symmetric(q, scale, group_size=2, dtype=torch.float32)
        self.assertTrue(torch.equal(got, torch.tensor([[2.0, 2.0, 5.0]])))

    def test_round_trip_through_pack(self):
        """pack -> unpack -> dequantize reproduces the quantized values."""
        q = _rand_q(8, 256, seed=7)
        scale = torch.rand(8, 8, dtype=torch.float32) + 0.5
        packed = _reference_pack(q, 4, packed_dim=1)
        back = unpack_int4_from_int32(packed, 256)
        got = dequantize_group_symmetric(back, scale, 32, dtype=torch.float32)
        want = q.to(torch.float32) * scale.repeat_interleave(32, dim=-1)
        self.assertTrue(torch.allclose(got, want))

    def test_rejects_short_scale_grid(self):
        q = torch.zeros(2, 64, dtype=torch.int8)
        scale = torch.zeros(2, 1, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "covers"):
            dequantize_group_symmetric(q, scale, group_size=32)


class TestConfigParsing(unittest.TestCase):
    def test_accepts_the_real_kimi_config(self):
        cfg = parse_pack_quantized_config(_KIMI_QUANT)
        self.assertIsInstance(cfg, PackQuantizedConfig)
        self.assertEqual(cfg.num_bits, 4)
        self.assertEqual(cfg.group_size, 32)
        self.assertTrue(cfg.symmetric)
        self.assertEqual(cfg.strategy, "group")
        self.assertEqual(cfg.pack_factor, 8)
        self.assertIn("re:.*self_attn.*", cfg.ignore)

    def test_ignore_list_is_carried(self):
        """Without it the loader hunts for scales beside unquantized weights."""
        cfg = parse_pack_quantized_config(_KIMI_QUANT)
        self.assertEqual(len(cfg.ignore), 6)

    def _variant(self, **weight_overrides):
        import copy

        q = copy.deepcopy(_KIMI_QUANT)
        q["config_groups"]["group_0"]["weights"].update(weight_overrides)
        return q

    def test_rejects_asymmetric(self):
        """Asymmetric adds a packed zero-point this reader does not unpack."""
        self.assertIsNone(
            parse_pack_quantized_config(self._variant(symmetric=False))
        )

    def test_rejects_non_group_strategy(self):
        self.assertIsNone(
            parse_pack_quantized_config(self._variant(strategy="channel"))
        )

    def test_rejects_other_bit_widths(self):
        for bits in (2, 3, 8):
            with self.subTest(bits=bits):
                self.assertIsNone(
                    parse_pack_quantized_config(self._variant(num_bits=bits))
                )

    def test_rejects_group_size_not_a_whole_word(self):
        self.assertIsNone(
            parse_pack_quantized_config(self._variant(group_size=12))
        )

    def test_rejects_other_formats(self):
        import copy

        q = copy.deepcopy(_KIMI_QUANT)
        q["format"] = "int-quantized"
        self.assertIsNone(parse_pack_quantized_config(q))

    def test_rejects_other_quant_methods(self):
        import copy

        for method in ("fp8", "awq", "gptq", "modelopt"):
            with self.subTest(method=method):
                q = copy.deepcopy(_KIMI_QUANT)
                q["quant_method"] = method
                self.assertIsNone(parse_pack_quantized_config(q))

    def test_none_config_is_not_mine(self):
        self.assertIsNone(parse_pack_quantized_config(None))

    def test_accepts_object_style_config(self):
        """Some checkpoints hand this over as a PretrainedConfig sub-object."""
        import types

        weights = types.SimpleNamespace(
            num_bits=4, group_size=32, symmetric=True, strategy="group"
        )
        spec = types.SimpleNamespace(weights=weights)
        obj = types.SimpleNamespace(
            quant_method="compressed-tensors",
            format="pack-quantized",
            config_groups={"group_0": spec},
            ignore=["re:.*self_attn.*"],
        )
        cfg = parse_pack_quantized_config(obj)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.group_size, 32)


if __name__ == "__main__":
    unittest.main()
