"""MLA paged prefill — the routing decision and the gate it unblocks.

The kernel itself needs a GPU and FlashInfer; those arms are gated below. What
is checked unconditionally is the part that decides WHICH arm runs, because
getting that wrong is silent: the materialized-SDPA arms attend only the
current step's tokens, so a row with a cached prefix comes back with a
plausible-looking wrong answer rather than an error.
"""
import os
import unittest

try:
    import torch
    _HAVE_TORCH = True
except ImportError:  # pragma: no cover
    _HAVE_TORCH = False

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

def _torch_is_intact() -> bool:
    """Is torch in this process still usable?

    Several modules in this suite install a stub `torch` into `sys.modules` to
    import a wedge without the real library. When one of them does not put the
    whole `torch.*` module graph back, real torch is left spliced to the stub
    and the next `torch.tensor()` dies inside torch's own C layer with
    `storage_module && PyModule_Check(storage_module) INTERNAL ASSERT FAILED`.

    That is process damage done before this module ran, not a defect in what is
    under test here, so detect it and skip rather than report a failure that
    points at the wrong code. Running this file on its own always exercises the
    real assertions.
    """
    try:
        import torch
        torch.tensor([0], dtype=torch.int32)
        return True
    except Exception:  # noqa: BLE001
        return False



_TORCH_OK_MSG = (
    "torch was corrupted by an earlier test's sys.modules stubbing; "
    "run this file alone"
)


@unittest.skipUnless(_HAVE_TORCH, "torch not installed")
class TestPagedPrefillPredicate(unittest.TestCase):
    """mla_prefill_needs_paged_kv: does any row carry unbrought context?"""

    def setUp(self):
        if not _torch_is_intact():
            self.skipTest(_TORCH_OK_MSG)
        from tnd.flashinfer_attention import mla_prefill_needs_paged_kv
        self.needs = mla_prefill_needs_paged_kv

    def test_cold_prefill_needs_nothing(self):
        # Every row brought all of its own KV: seq_len == q_len.
        seq_lens = torch.tensor([8, 16, 4], dtype=torch.int32)
        qsl = torch.tensor([0, 8, 24, 28], dtype=torch.int32)
        self.assertFalse(self.needs(seq_lens, qsl))

    def test_one_cached_row_is_enough(self):
        # Row 1 was fast-forwarded: 64 paged tokens, only 16 of them new.
        seq_lens = torch.tensor([8, 64, 4], dtype=torch.int32)
        qsl = torch.tensor([0, 8, 24, 28], dtype=torch.int32)
        self.assertTrue(self.needs(seq_lens, qsl))

    def test_all_rows_cached(self):
        seq_lens = torch.tensor([100, 200], dtype=torch.int32)
        qsl = torch.tensor([0, 1, 2], dtype=torch.int32)
        self.assertTrue(self.needs(seq_lens, qsl))

    def test_empty_is_false_not_a_crash(self):
        self.assertFalse(
            self.needs(torch.tensor([], dtype=torch.int32),
                       torch.tensor([0], dtype=torch.int32))
        )


@unittest.skipUnless(_HAVE_TORCH, "torch not installed")
class TestQoIndptr(unittest.TestCase):
    """mla_qo_indptr rebases the assembler's absolute offsets onto zero."""

    def setUp(self):
        if not _torch_is_intact():
            self.skipTest(_TORCH_OK_MSG)

    def test_rebases_to_zero(self):
        from tnd.flashinfer_attention import mla_qo_indptr
        # Prefill rows start at token 12 of the batch (12 decode rows ahead).
        qsl = torch.tensor([12, 20, 36, 40], dtype=torch.int32)
        got = mla_qo_indptr(qsl)
        self.assertEqual(got.tolist(), [0, 8, 24, 28])
        self.assertEqual(got.dtype, torch.int32)

    def test_already_zero_based_is_unchanged(self):
        from tnd.flashinfer_attention import mla_qo_indptr
        qsl = torch.tensor([0, 5, 9], dtype=torch.int32)
        self.assertEqual(mla_qo_indptr(qsl).tolist(), [0, 5, 9])

    def test_query_lengths_are_recoverable(self):
        # What FlashInfer actually consumes is the diff; check it round-trips.
        from tnd.flashinfer_attention import mla_qo_indptr
        qsl = torch.tensor([100, 101, 102, 130], dtype=torch.int32)
        qo = mla_qo_indptr(qsl)
        self.assertEqual((qo[1:] - qo[:-1]).tolist(), [1, 1, 28])


class TestPagedPrefillMode(unittest.TestCase):
    """The env knob refuses to guess at an unrecognised value."""

    def setUp(self):
        self._saved = os.environ.get("TND_MLA_PAGED_PREFILL")

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("TND_MLA_PAGED_PREFILL", None)
        else:
            os.environ["TND_MLA_PAGED_PREFILL"] = self._saved

    def _mode(self):
        from tnd.config import mla_paged_prefill_mode
        return mla_paged_prefill_mode()

    def test_default_is_auto(self):
        os.environ.pop("TND_MLA_PAGED_PREFILL", None)
        self.assertEqual(self._mode(), "auto")

    def test_explicit_values(self):
        for v in ("auto", "always", "never", "ALWAYS", " never "):
            os.environ["TND_MLA_PAGED_PREFILL"] = v
            self.assertEqual(self._mode(), v.strip().lower())

    def test_garbage_warns_and_falls_back_to_auto(self):
        os.environ["TND_MLA_PAGED_PREFILL"] = "yes-please"
        import warnings as _w
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            self.assertEqual(self._mode(), "auto")
        self.assertTrue(any("TND_MLA_PAGED_PREFILL" in str(c.message)
                            for c in caught))


class TestPrefixCachingGate(unittest.TestCase):
    """_resolve_paged_prefill_dependents: what happens with and without a
    paged-prefill route. This is the gate that had prefix caching switched off
    for every DeepSeek-family model."""

    def _resolve(self, **kw):
        from tnd.serve import _resolve_paged_prefill_dependents
        base = dict(
            has_paged_prefill=False, chunk_budget=0,
            explicit_chunk_budget=False, prefix_caching=True,
            explicit_prefix_caching=False,
        )
        base.update(kw)
        return _resolve_paged_prefill_dependents(**base)

    def test_without_a_paged_route_prefix_caching_is_disabled(self):
        _chunk, caching, warns = self._resolve(has_paged_prefill=False)
        self.assertFalse(caching)
        self.assertTrue(any("Prefix caching DISABLED" in w for w in warns))

    def test_with_a_paged_route_prefix_caching_survives(self):
        chunk, caching, warns = self._resolve(
            has_paged_prefill=True, chunk_budget=512,
        )
        self.assertTrue(caching)
        self.assertEqual(chunk, 512)
        self.assertEqual(warns, [])

    def test_explicit_request_without_a_route_refuses_to_start(self):
        with self.assertRaises(SystemExit):
            self._resolve(has_paged_prefill=False, prefix_caching=True,
                          explicit_prefix_caching=True)


# The kernel-level parity gate for this path lives in
# tests/test_deepseek_mla_parity.py (TestDeepSeekMLAParity.test_paged_prefill_*),
# where the MLA layer / cache / runner fixture already exists. It needs a CUDA
# host with FlashInfer MLA; this file stays GPU-free on purpose.


if __name__ == "__main__":
    unittest.main()


class TestLpmSchedulingFlag(unittest.TestCase):
    """--lpm-scheduling must refuse the one combination that cannot work."""

    def test_parser_exposes_both_forms_defaulting_to_none(self):
        from tnd.serve import build_arg_parser
        p = build_arg_parser()
        base = ["--model", "stub/model"]
        self.assertIsNone(p.parse_args(base).lpm_scheduling)
        self.assertTrue(p.parse_args(base + ["--lpm-scheduling"]).lpm_scheduling)
        self.assertFalse(
            p.parse_args(base + ["--no-lpm-scheduling"]).lpm_scheduling)

    def test_the_two_forms_are_mutually_exclusive(self):
        from tnd.serve import build_arg_parser
        p = build_arg_parser()
        with self.assertRaises(SystemExit):
            p.parse_args(["--model", "stub/model",
                          "--lpm-scheduling", "--no-lpm-scheduling"])
