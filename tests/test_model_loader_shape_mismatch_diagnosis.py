"""Diagnostic contract for the loader's fail-closed shape-mismatch error.

REGRESSION CONTEXT (2026-07-30)
The message used to assert a single fixed cause: a load-then-shard ordering
race where ``shard_tensor`` sliced the checkpoint while ``shard_for_tp`` only
resized parameters AFTER load. That race was real, and it was FIXED on
2026-07-29 — ``load_model`` now calls ``shard_for_tp`` before ``_load_weights``.

The stale text then actively misdirected the next investigation: DeepSeek-V2-Lite
@ TP=2 raised this error on ``embed_tokens.weight`` while the log line directly
above it read "sharding model geometry ... BEFORE weight load". The real cause
was a COVERAGE gap — ``shard_for_tp`` sharded ``lm_head`` but not
``embed_tokens``, while the loader sliced both.

A fail-closed error is a debugging instrument; one that names a cause that
cannot occur is worse than one that names none. These tests pin that the
message DIAGNOSES from the observed shapes instead of asserting, and that the
dead cause never returns.
"""

import os
import sys
import unittest

python_dir = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, python_dir)

try:
    from tnd.config import TpShard
    from tnd.model_loader import _diagnose_shape_mismatch

    _AVAILABLE = True
except ImportError:  # pragma: no cover - torch-less CI image
    _AVAILABLE = False


def _tp(world, rank=0):
    """Minimal TpShard; only ``world`` drives the diagnosis."""
    return TpShard(
        world=world, rank=rank, hidden_size=2048, head_dim=128,
        num_heads=16 // world, num_kv_heads=max(1, 16 // world),
        intermediate_size=8192 // world, vocab_size=102400 // world,
        vocab_padded=102400, vocab_unpadded=102400,
    )


@unittest.skipUnless(_AVAILABLE, "tnd.model_loader unavailable")
class ShapeMismatchDiagnosisTest(unittest.TestCase):

    # The exact DeepSeek-V2-Lite @ TP=2 failure this was written against.
    DEEPSEEK_PARAM = (102400, 2048)   # unsharded parameter
    DEEPSEEK_WEIGHT = (51200, 2048)   # sharded checkpoint slice

    def test_loader_sharded_model_did_not_blames_shard_for_tp(self):
        """param == weight x world  =>  the MODEL failed to shard."""
        msg = _diagnose_shape_mismatch(
            "embed_tokens.weight", self.DEEPSEEK_PARAM, self.DEEPSEEK_WEIGHT, _tp(2),
        )
        self.assertIn("LOADER sharded", msg)
        self.assertIn("MODEL did not", msg)
        self.assertIn("shard_for_tp", msg)
        self.assertIn("embed_tokens.weight", msg)
        # Must not point at the loader's rule tables — that is the other case.
        self.assertNotIn("_TP_VOCAB_SUFFIXES", msg)

    def test_loader_sharded_case_warns_about_the_consumer(self):
        """Sharding a parameter without updating its reader is silent corruption.

        This is the lesson from the same bug: resizing ``embed_tokens`` alone
        would have turned a loud crash into out-of-bounds reads / aliased rows.
        """
        msg = _diagnose_shape_mismatch(
            "embed_tokens.weight", self.DEEPSEEK_PARAM, self.DEEPSEEK_WEIGHT, _tp(2),
        )
        self.assertIn("forward()", msg)
        self.assertIn("out of", msg)

    def test_model_sharded_loader_did_not_blames_the_rule_tables(self):
        """weight == param x world  =>  the LOADER failed to slice."""
        msg = _diagnose_shape_mismatch(
            "lm_head.weight", (51200, 2048), (102400, 2048), _tp(2),
        )
        self.assertIn("MODEL sharded", msg)
        self.assertIn("LOADER did not", msg)
        self.assertIn("_TP_VOCAB_SUFFIXES", msg)
        self.assertNotIn("LOADER sharded", msg)

    def test_non_world_factor_is_not_called_a_coverage_gap(self):
        """A ratio unrelated to world must not be blamed on TP sharding."""
        msg = _diagnose_shape_mismatch(
            "o_proj.weight", (6144, 16384), (6144, 5000), _tp(8),
        )
        self.assertIn("NOT a loader-vs-shard_for_tp coverage gap", msg)
        self.assertIn("geometry", msg)

    def test_multi_dim_difference_is_geometry_not_sharding(self):
        """TP slices exactly one axis; two differing axes cannot be a shard."""
        msg = _diagnose_shape_mismatch("w", (128, 256), (64, 128), _tp(2))
        self.assertIn("NOT a loader-vs-shard_for_tp coverage gap", msg)

    def test_rank_difference_is_geometry(self):
        """Differing ndim is never a TP shard."""
        msg = _diagnose_shape_mismatch("w", (128, 256), (128,), _tp(2))
        self.assertIn("NOT a loader-vs-shard_for_tp coverage gap", msg)

    def test_single_gpu_says_it_is_not_a_sharding_problem(self):
        """world=1 and tp=None must not mention TP coverage at all."""
        for tp in (None, _tp(1)):
            with self.subTest(tp=tp):
                msg = _diagnose_shape_mismatch("w", (100, 8), (50, 8), tp)
                self.assertIn("TP is not active", msg)
                self.assertNotIn("shard_for_tp", msg)

    def test_dead_ordering_cause_is_never_asserted(self):
        """The fixed race must not be named as the cause in ANY branch.

        Guards the specific failure mode this change exists to remove: an error
        message confidently describing a bug that was fixed in 2026-07-29.
        """
        cases = [
            ("embed_tokens.weight", self.DEEPSEEK_PARAM, self.DEEPSEEK_WEIGHT, _tp(2)),
            ("lm_head.weight", (51200, 2048), (102400, 2048), _tp(2)),
            ("o_proj.weight", (6144, 16384), (6144, 5000), _tp(8)),
            ("w", (100, 8), (50, 8), None),
        ]
        for key, p, w, tp in cases:
            with self.subTest(key=key, world=(tp.world if tp else 1)):
                msg = _diagnose_shape_mismatch(key, p, w, tp)
                lowered = msg.lower()
                for dead in (
                    "load-then-shard",
                    "only resizes the parameters after",
                    "after load",
                    "ordering bug",
                ):
                    self.assertNotIn(
                        dead, lowered,
                        f"message still asserts the fixed ordering race: {msg!r}",
                    )

    def test_diagnosis_is_actionable_prose(self):
        """Every branch must name a concrete next step, not just describe."""
        cases = [
            ("embed_tokens.weight", self.DEEPSEEK_PARAM, self.DEEPSEEK_WEIGHT, _tp(2)),
            ("lm_head.weight", (51200, 2048), (102400, 2048), _tp(2)),
            ("o_proj.weight", (6144, 16384), (6144, 5000), _tp(8)),
            ("w", (100, 8), (50, 8), None),
        ]
        for key, p, w, tp in cases:
            with self.subTest(key=key):
                msg = _diagnose_shape_mismatch(key, p, w, tp)
                self.assertGreater(len(msg), 80, "diagnosis too terse to act on")
                self.assertTrue(
                    any(v in msg for v in ("Fix", "Add", "Check")),
                    f"no actionable verb in: {msg!r}",
                )


if __name__ == "__main__":
    unittest.main()
