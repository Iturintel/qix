"""compressed-tensors pack-quantized W4A16 expert-GEMM arm.

The bundle is what a compressed-tensors ``pack-quantized`` checkpoint ships,
transcoded once at load to TND nibble order: ``[E, N, K/8]`` int32 holding
eight TWO'S-COMPLEMENT int4 values per word along K, low nibble first, plus one
scale per ``group_size`` K-elements. ``WEIGHT_INT4`` decodes it in-register, so
the expert weight stream is 4.5 bits/element at group 32 against bf16's 16.

Not an optimization: Kimi-K2.7-Code's routed experts are 1.0147 T parameters,
472 GiB packed and 1.89 TiB dequantized, against 1.13 TiB on 8xH200 and 1.44
TiB on 8xB200. In-register decode is the only way the model is resident.

CPU-runnable: the host launch gates, and the encoding trap (a biased stack read
as two's complement must NOT agree). GPU-gated: the kernel against
``w4a16_moe_reference``, the readable-torch oracle which is itself checked
against a dense bf16 MoE in ``tests/test_int4_expert_residency.py`` — so a green
kernel here means agreement with something independently validated, not the
kernel agreeing with itself.

    python -m unittest tests.test_w4a16_moe_gemm -v
"""
from __future__ import annotations

import math
import os
import sys
import unittest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

GROUP = 32


def _capabilities() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import tnd.kernels.fused_moe_triton  # noqa: F401
        return True, ""
    except Exception as e:
        return False, f"setup error: {e}"


_HAVE_STACK, _WHY = _capabilities()


def _cuda() -> bool:
    if not _HAVE_STACK:
        return False
    import torch
    return torch.cuda.is_available()


def _pack(value, num_bits: int = 4):
    """Literal transcription of upstream ``pack_to_int32``, packed_dim=1."""
    import torch

    value = value.to(torch.int32) + (1 << (num_bits - 1))
    rows, cols = value.shape
    packed_cols = math.ceil(cols * num_bits / 32)
    num_groups = math.ceil(cols / 32)
    value_g = value.reshape(rows * num_groups, 32)
    out_g = torch.zeros(rows * num_groups, num_bits, dtype=torch.int32)
    elem_i = torch.arange(32, dtype=torch.int32)
    word_idx = (elem_i * num_bits // 32).long()
    bit_off = (elem_i * num_bits) % 32
    out_g.scatter_add_(
        1, word_idx.unsqueeze(0).expand(rows * num_groups, -1),
        value_g << bit_off.unsqueeze(0),
    )
    return out_g.view(rows, num_groups * num_bits)[:, :packed_cols]


def _bundle(E=4, I=64, K=128, seed=0):
    """A packed expert bundle in TND nibble order, plus its signed truth."""
    import torch
    from tnd.quant.compressed_tensors import to_tnd_nibbles

    g = torch.Generator().manual_seed(seed)
    q1 = torch.randint(-8, 8, (E, 2 * I, K), generator=g, dtype=torch.int8)
    q2 = torch.randint(-8, 8, (E, K, I), generator=g, dtype=torch.int8)
    s1 = (torch.rand(E, 2 * I, K // GROUP, generator=g) * 0.05 + 0.01)
    s2 = (torch.rand(E, K, I // GROUP, generator=g) * 0.05 + 0.01)
    p1 = torch.stack([to_tnd_nibbles(_pack(q1[e])) for e in range(E)])
    p2 = torch.stack([to_tnd_nibbles(_pack(q2[e])) for e in range(E)])
    return q1, q2, s1, s2, p1, p2


@unittest.skipUnless(_HAVE_STACK, _WHY)
class TestLaunchGates(unittest.TestCase):
    """Host-side refusals. No GPU needed — these run everywhere."""

    def setUp(self):
        import torch
        self.torch = torch
        self.B = torch.zeros(2, 8, 4, dtype=torch.int32)      # K = 32
        self.S = torch.zeros(2, 8, 1, dtype=torch.bfloat16)   # K/32 = 1

    def _assert_int4(self, **over):
        from tnd.kernels.fused_moe_triton import assert_int4_launch

        cfg = {"BLOCK_SIZE_K": GROUP}
        cfg.update(over.pop("config", {}))
        return assert_int4_launch(
            cfg, over.pop("B", self.B), over.pop("scale", self.S),
            over.pop("group_size", GROUP),
        )

    def test_accepts_a_well_formed_bundle(self):
        self._assert_int4()

    def test_rejects_block_k_that_is_not_the_group(self):
        """A tile spanning two groups makes the [BN] scale vector wrong."""
        with self.assertRaisesRegex(RuntimeError, "BLOCK_SIZE_K must equal"):
            self._assert_int4(config={"BLOCK_SIZE_K": 64})

    def test_rejects_non_int32_payload(self):
        with self.assertRaisesRegex(RuntimeError, "int32"):
            self._assert_int4(B=self.B.to(self.torch.uint8))

    def test_rejects_scale_grid_of_the_wrong_shape(self):
        with self.assertRaisesRegex(RuntimeError, "scale must be"):
            self._assert_int4(scale=self.torch.zeros(2, 8, 2))

    def test_rejects_group_that_splits_a_word(self):
        with self.assertRaisesRegex(RuntimeError, "multiple of the"):
            self._assert_int4(group_size=12, config={"BLOCK_SIZE_K": 12})


@unittest.skipUnless(_HAVE_STACK, _WHY)
class TestEncodingTrap(unittest.TestCase):
    """The kernel reads two's complement. A biased stack must not agree.

    CPU-only and cheap, but it is the failure this whole format is one bit
    away from: both encodings load, both produce fluent output, one is wrong
    everywhere.
    """

    def test_biased_and_twos_complement_differ(self):
        import torch
        from tnd.quant.compressed_tensors import unpack_int4_from_int32

        q = torch.randint(-8, 8, (4, 64), dtype=torch.int8)
        biased = _pack(q)
        as_twos = unpack_int4_from_int32(biased, 64, biased=False)
        self.assertFalse(torch.equal(as_twos, q))

    def test_transcoded_stack_reads_back_exactly(self):
        import torch
        from tnd.quant.compressed_tensors import (
            to_tnd_nibbles, unpack_int4_from_int32,
        )

        q = torch.randint(-8, 8, (4, 64), dtype=torch.int8)
        tnd = to_tnd_nibbles(_pack(q))
        self.assertTrue(
            torch.equal(unpack_int4_from_int32(tnd, 64, biased=False), q)
        )


@unittest.skipUnless(_cuda(), "CUDA required")
class TestKernelParity(unittest.TestCase):
    """The arm against the CPU oracle. This is the assertion that matters."""

    def _run(self, T=7, E=4, I=64, K=128, top_k=2, seed=1):
        import torch
        from tnd.kernels.fused_moe_triton import fused_experts_w4a16
        from tnd.kernels.int4_moe_quant import w4a16_moe_reference

        q1, q2, s1, s2, p1, p2 = _bundle(E, I, K, seed)
        g = torch.Generator().manual_seed(seed + 100)
        x = (torch.rand(T, K, generator=g) - 0.5).to(torch.bfloat16)
        ids = torch.randint(0, E, (T, top_k), generator=g, dtype=torch.int32)
        w = torch.rand(T, top_k, generator=g).to(torch.float32)

        want = w4a16_moe_reference(
            x.to(torch.float32), p1, s1.to(torch.bfloat16),
            p2, s2.to(torch.bfloat16), w, ids, GROUP,
        )
        dev = "cuda"
        got = fused_experts_w4a16(
            x.to(dev), p1.to(dev), s1.to(torch.bfloat16).to(dev),
            p2.to(dev), s2.to(torch.bfloat16).to(dev),
            w.to(dev), ids.to(dev), group_size=GROUP,
        )
        return got.float().cpu(), want.float()

    def test_matches_the_cpu_oracle(self):
        import torch

        got, want = self._run()
        denom = want.abs().max().clamp_min(1e-6)
        rel = (got - want).abs().max() / denom
        self.assertLess(
            float(rel), 2e-2,
            f"max relative error {float(rel):.4g}\ngot  {got[0][:6]}\n"
            f"want {want[0][:6]}",
        )

    def test_matches_across_shapes(self):
        for T, I, K, top_k in ((1, 64, 128, 1), (16, 32, 64, 2), (5, 64, 256, 4)):
            with self.subTest(T=T, I=I, K=K, top_k=top_k):
                got, want = self._run(T=T, I=I, K=K, top_k=top_k, seed=T + I)
                denom = want.abs().max().clamp_min(1e-6)
                rel = (got - want).abs().max() / denom
                self.assertLess(float(rel), 2e-2, f"rel {float(rel):.4g}")

    def test_a_biased_stack_is_visibly_wrong(self):
        """Feeding the untranscoded encoding must NOT pass the parity bar.

        Without this, a kernel that silently ignored the sign convention
        would still look green on random data that happened to be symmetric.
        """
        import torch
        from tnd.kernels.fused_moe_triton import fused_experts_w4a16
        from tnd.kernels.int4_moe_quant import w4a16_moe_reference
        from tnd.quant.compressed_tensors import to_tnd_nibbles

        q1, q2, s1, s2, p1, p2 = _bundle(seed=9)
        E = p1.shape[0]
        # undo the transcode: hand the kernel biased nibbles
        b1 = torch.stack([to_tnd_nibbles(p1[e]) for e in range(E)])
        b2 = torch.stack([to_tnd_nibbles(p2[e]) for e in range(E)])

        g = torch.Generator().manual_seed(9)
        x = (torch.rand(7, 128, generator=g) - 0.5).to(torch.bfloat16)
        ids = torch.randint(0, E, (7, 2), generator=g, dtype=torch.int32)
        w = torch.rand(7, 2, generator=g).to(torch.float32)

        want = w4a16_moe_reference(
            x.to(torch.float32), p1, s1.to(torch.bfloat16),
            p2, s2.to(torch.bfloat16), w, ids, GROUP,
        )
        wrong = fused_experts_w4a16(
            x.cuda(), b1.cuda(), s1.to(torch.bfloat16).cuda(),
            b2.cuda(), s2.to(torch.bfloat16).cuda(),
            w.cuda(), ids.cuda(), group_size=GROUP,
        ).float().cpu()
        denom = want.abs().max().clamp_min(1e-6)
        rel = (wrong - want).abs().max() / denom
        self.assertGreater(
            float(rel), 1e-1,
            "a biased-encoding stack produced the same answer as a "
            "two's-complement one; the decode is not reading the sign bit",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
