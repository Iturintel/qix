"""Unit gate: PrefillCUDAGraphRunner.run() bails to eager on inputs the
captured graph cannot serve, instead of copy-overflowing.

Regression for the live "106 vs 58" crash: with prefix caching + LPM
scheduling (both default-ON), the L1-C overlap path produced a single
prefill row whose query buffer (uncached suffix, len 58) was SHORTER than
its full context (seq_len 106). The captured graph copies ``token_ids[:seq_len]``
into a ``seq_len``-sized dest — numpy clamps the source to its real length
(58), so ``i32_tok[:106].copy_(src_58)`` raised RuntimeError on the second
and later prompts (first prompt is a cold-cache full prefill and succeeded).

``run()``'s bucket pick + the cached-prefix guard precede ALL CUDA buffer
access, so this exercises the real guard on CPU (no GPU, no capture). The
runner is built via ``__new__`` to skip the GPU-only ``__init__``.

Host-only-with-torch (CPU tensors); skipped where torch is absent
(darwin is AST/import-only per project workflow).
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

python_dir = os.path.join(os.path.dirname(__file__), "..", "python")
sys.path.insert(0, python_dir)
_here = os.path.dirname(__file__)
for _cand in (os.environ.get("TND_BUILD_DIR"), "build_t28", "build"):
    if not _cand:
        continue
    _p = os.path.join(_here, "..", _cand)
    if os.path.isdir(_p):
        sys.path.insert(0, _p)
        break


class TestPrefillGraphRunGuard(unittest.TestCase):
    """run() returns None (→ eager fallback) on unserviceable inputs."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401  (run() is @torch.inference_mode())
        except ImportError:
            raise unittest.SkipTest("torch not available")
        from tnd.prefill_cuda_graph import PrefillCUDAGraphRunner

        # Bypass the GPU-only __init__: we only drive the pure-Python head of
        # run() (bucket pick + shape guard), which touches no CUDA buffers.
        runner = PrefillCUDAGraphRunner.__new__(PrefillCUDAGraphRunner)
        runner._buckets = [128, 256]  # captured buckets, sorted ascending
        cls.runner = runner

    def _arrays(self, query_tokens: int):
        """Per-token query buffers of length ``query_tokens`` (the SUFFIX)."""
        tok = np.zeros(query_tokens, dtype=np.int32)
        pos = np.arange(query_tokens, dtype=np.int32)
        slot = np.arange(query_tokens, dtype=np.int32)
        bt = np.zeros((1, 8), dtype=np.int32)
        return tok, pos, slot, bt

    def test_cached_prefix_returns_none(self):
        """query_tokens (58) < context seq_len (106) → None, no crash.

        This is the exact live failure shape. Pre-fix, run() would reach
        ``i32_tok[:106].copy_(src_58)`` and raise; the guard must short it.
        """
        tok, pos, slot, bt = self._arrays(query_tokens=58)
        out = self.runner.run(
            token_ids_cpu=tok,
            positions_cpu=pos,
            slot_mapping_cpu=slot,
            block_table_cpu=bt,
            seq_len=106,
        )
        self.assertIsNone(out)

    def test_bucket_overflow_returns_none(self):
        """seq_len beyond the largest bucket → None (pre-existing path)."""
        tok, pos, slot, bt = self._arrays(query_tokens=300)
        out = self.runner.run(
            token_ids_cpu=tok,
            positions_cpu=pos,
            slot_mapping_cpu=slot,
            block_table_cpu=bt,
            seq_len=300,  # > max bucket 256
        )
        self.assertIsNone(out)

    def test_fresh_full_prefill_passes_guard(self):
        """query_tokens == seq_len <= max bucket: guard must NOT bail.

        We can't replay the graph without a GPU, so assert the failure is the
        CUDA-side access that comes AFTER the guard — proving the guard let a
        legitimate fresh full prefill through rather than returning None.
        """
        tok, pos, slot, bt = self._arrays(query_tokens=100)
        with self.assertRaises((AttributeError, RuntimeError, TypeError)):
            # _i32_token_ids etc. are unset on the __new__'d instance, so the
            # first post-guard buffer access raises AttributeError. A None here
            # would mean the guard wrongly rejected a serviceable request.
            self.runner.run(
                token_ids_cpu=tok,
                positions_cpu=pos,
                slot_mapping_cpu=slot,
                block_table_cpu=bt,
                seq_len=100,  # == query_tokens, <= bucket 128
            )


if __name__ == "__main__":
    unittest.main()
