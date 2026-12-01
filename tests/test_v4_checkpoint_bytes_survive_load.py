"""Quantised payloads must be REINTERPRETED into their buffers, not converted.

THE BUG, and it zeroed every routed expert in DeepSeek-V4. `V4StackedExperts.assign`
moved the checkpoint's scale grid with

    s[expert, lo:hi] = scale

and the checkpoint's grid is `F8_E8M0` -- a FLOAT8 dtype. Assigning float8 into
a uint8 buffer runs a float->int VALUE conversion, so 2**-127 became 0 and every
exponent byte in the grid became 0. `e8m0_to_scale` maps byte 0 to zero, so all
256 routed experts contributed exactly nothing on every MoE layer and only the
shared expert did any work. Measured on a B300 (2026-09-08): 36 of 36 checked
grids wrong, 262,144 bytes differing in each, and the model said
" the capital of the France? The capital of the France?".

The packed weights escaped because they are `I8` and int8 -> uint8 is modular,
hence bit-preserving. That asymmetry is why it hid: `_packed` compared
byte-identical against the checkpoint while `_scale` differed in every byte.

WHY EVERY EARLIER TEST MISSED IT, which is the lesson worth keeping:

  * The stacked-vs-per-expert oracle read from the buffer `assign()` had
    filled, so both sides saw the same zeroed scales and agreed to 0.0000.
  * The full-geometry E=256 run on an H200 built its scales with
    `randint(120, 132)` as uint8 -- synthetic data never triggers a dtype
    conversion, so the bug was unreachable.
  * The load guard counted slices as assigned. They were. Nothing checked they
    were assigned CORRECTLY.

A path can only be validated against GROUND TRUTH -- the checkpoint bytes -- not
against another path that shares the same defect.
"""
from __future__ import annotations

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "python"))

import torch                                                            # noqa: E402

from tnd.models.deepseek_v4_quant import e8m0_to_scale                  # noqa: E402
from tnd.models.deepseek_v4_stacked_experts import V4StackedExperts     # noqa: E402

DIM = INTER = 64
BLOCK = 32


def _layer(n_experts=2):
    return V4StackedExperts(n_experts, DIM, INTER, dtype=torch.float32)


def _float8_scale(rows, cols, first=120):
    """A scale grid in the checkpoint's dtype, with known bytes."""
    raw = torch.arange(first, first + rows * cols,
                       dtype=torch.int32).remainder(255).to(torch.uint8)
    raw = raw.view(rows, cols)
    for dt in ("float8_e8m0fnu", "float8_e4m3fn", "int8"):
        if hasattr(torch, dt):
            return raw.view(getattr(torch, dt)), raw
    raise unittest.SkipTest("no 1-byte non-uint8 dtype available")


class ScaleBytesSurviveTest(unittest.TestCase):

    def test_a_float8_scale_grid_keeps_its_bytes(self):
        """THE REGRESSION. Value conversion turned every byte into 0."""
        se = _layer()
        packed = torch.randint(0, 256, (INTER, DIM // 2), dtype=torch.uint8)
        f8, raw = _float8_scale(INTER, DIM // BLOCK)
        se.assign(0, "w1", packed, f8)
        got = se.w13_scale[0, :INTER]
        self.assertTrue(torch.equal(got, raw),
                        f"scale bytes were rewritten: {got[0][:4].tolist()} "
                        f"vs checkpoint {raw[0][:4].tolist()}")

    def test_what_value_conversion_would_have_stored(self):
        """Pins the failure itself, so the test cannot pass for a wrong reason.
        If this ever stops differing, the source dtype is no longer float and
        the test above has become vacuous."""
        f8, raw = _float8_scale(INTER, DIM // BLOCK)
        converted = torch.zeros(INTER, DIM // BLOCK, dtype=torch.uint8)
        converted[:] = f8                              # the old code path
        self.assertFalse(torch.equal(converted, raw),
                         "a value conversion should NOT preserve these bytes")
        self.assertEqual(0, int(converted[0][0]),
                         "the old path stored 0 where the checkpoint had a "
                         "real exponent")

    def test_zeroed_scale_bytes_mean_a_dead_expert(self):
        """Why the consequence was total rather than approximate: byte 0 is the
        zero encoding, so a zeroed grid multiplies the expert by nothing."""
        self.assertEqual(0.0, float(e8m0_to_scale(torch.tensor([0],
                                                               dtype=torch.uint8))[0]))
        self.assertGreater(float(e8m0_to_scale(torch.tensor([120],
                                                            dtype=torch.uint8))[0]), 0.0)

    def test_int8_packed_weights_also_keep_their_bytes(self):
        """These already worked -- int8 -> uint8 is modular -- so this guards
        against a fix that breaks the half that was fine."""
        se = _layer()
        raw = torch.randint(0, 256, (INTER, DIM // 2), dtype=torch.uint8)
        se.assign(0, "w1", raw.view(torch.int8),
                  torch.zeros(INTER, DIM // BLOCK, dtype=torch.uint8))
        self.assertTrue(torch.equal(se.w13_packed[0, :INTER], raw))

    def test_a_uint8_grid_is_unchanged(self):
        """The synthetic case every earlier test used. It must keep working, and
        it must not be the only case covered."""
        se = _layer()
        sc = torch.randint(120, 132, (INTER, DIM // BLOCK), dtype=torch.uint8)
        se.assign(0, "w1", torch.zeros(INTER, DIM // 2, dtype=torch.uint8), sc)
        self.assertTrue(torch.equal(se.w13_scale[0, :INTER], sc))

    def test_every_row_range_reinterprets(self):
        """w1, w3 and w2 land in different slices; the fix must cover all three."""
        se = _layer()
        for which, rows, cols in (("w1", INTER, DIM), ("w3", INTER, DIM),
                                  ("w2", DIM, INTER)):
            f8, raw = _float8_scale(rows, cols // BLOCK, first=7)
            se.assign(1, which, torch.zeros(rows, cols // 2, dtype=torch.uint8), f8)
            buf, lo, hi = se.rows_for(which)
            got = getattr(se, f"{buf}_scale")[1, lo:hi]
            self.assertTrue(torch.equal(got, raw), f"{which} scale rewritten")


class ShapeAndWidthRefusalsTest(unittest.TestCase):

    def test_a_mis_shaped_scale_grid_is_refused_and_names_the_expert(self):
        """The old check validated `packed` only, so a wrong grid broadcast or
        threw from torch without saying which expert."""
        se = _layer()
        with self.assertRaises(ValueError) as cm:
            se.assign(0, "w1", torch.zeros(INTER, DIM // 2, dtype=torch.uint8),
                      torch.zeros(INTER, 999, dtype=torch.uint8))
        msg = str(cm.exception)
        self.assertIn("scale", msg)
        self.assertIn("expert 0", msg)

    def test_a_mis_shaped_packed_tensor_is_still_refused(self):
        se = _layer()
        with self.assertRaises(ValueError) as cm:
            se.assign(0, "w1", torch.zeros(INTER, 999, dtype=torch.uint8),
                      torch.zeros(INTER, DIM // BLOCK, dtype=torch.uint8))
        self.assertIn("packed", str(cm.exception))

    def test_a_wider_dtype_is_refused_rather_than_reinterpreted(self):
        """`.view()` across element sizes would change the shape or throw
        obscurely. A float32 grid is a real mistake, not a byte pattern."""
        se = _layer()
        with self.assertRaises(ValueError) as cm:
            se.assign(0, "w1", torch.zeros(INTER, DIM // 2, dtype=torch.uint8),
                      torch.zeros(INTER, DIM // BLOCK, dtype=torch.float32))
        self.assertIn("reinterpret", str(cm.exception))


class BothStoragePathsAgreeWithTheCheckpointTest(unittest.TestCase):
    """The per-expert path had this right all along, which is the shape of the
    bug: two storage forms fed by different code, only one correct."""

    def test_the_per_expert_path_uses_a_bit_reinterpretation(self):
        src = open(os.path.join(os.path.dirname(_HERE), "python", "tnd",
                                "models", "deepseek_v4_weights.py")).read()
        self.assertIn("src.view(dst.dtype)", src)

    def test_the_stacked_path_does_too(self):
        src = open(os.path.join(os.path.dirname(_HERE), "python", "tnd", "models",
                                "deepseek_v4_stacked_experts.py")).read()
        body = "\n".join(l for l in src.splitlines()
                         if not l.lstrip().startswith("#"))
        self.assertIn("src.view(dst.dtype)", body)
        self.assertNotIn("s[expert, lo:hi] = scale", body,
                         "the value-converting assignment is back")


if __name__ == "__main__":
    unittest.main(verbosity=2)
