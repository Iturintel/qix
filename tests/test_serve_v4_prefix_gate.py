#!/usr/bin/env python3
"""DeepSeek-V4 prefix-caching gate in ``tnd.serve`` — default ON since 2026-09-11.

The gate was born OPT-IN (default OFF) because the COW hazard was open:
``V4PagedCompressor.close_straddling_entry`` reset the SHARED prefix block's
accumulator ring after carrying from it, so the first suffix request consumed
the carried state every other sharer needed. That hazard is closed (same day,
PR #766):
  * the straddle carry is NON-DESTRUCTIVE — the shared ring is never reset;
  * ``seed_prefill`` seeds per-block, so a block's ring slot for the entry
    opened at that block's end is a pure function of that block's own tokens
    (content-addressed) and a suffix at an interior cut carries real state;
  * a carry from a block whose ring was never seeded refuses loudly
    (``_assert_carried_state``) instead of merging into an empty accumulator;
  * the scheduler fast-forward stays block-aligned, so no row starts interior
    to a shared block.
Proven by ``tests/test_v4_prefix_cow.py`` (T1-T6) and the scheduler C++ tests.

Pins:
  * the env helper defaults ON and only the documented values (0/false/False)
    disable it,
  * ``TND_V4_PREFIX_CACHE=0`` downgrades a default request with a warning,
  * an explicit ``--prefix-caching`` under ``=0`` raises ``SystemExit``,
  * a non-V4 model (``v4_prefix_cache=None``) is untouched by the gate.
"""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "python"))

from tnd.serve import (
    _mtp_prefix_caching,
    _V4_PREFIX_CACHE_ENV,
    _resolve_paged_prefill_dependents,
    _v4_prefix_cache_opt_in,
)


def _without_v4_prefix_cache_env():
    env = {k: v for k, v in os.environ.items() if k != _V4_PREFIX_CACHE_ENV}
    return mock.patch.dict(os.environ, env, clear=True)


class V4PrefixCacheOptOutTest(unittest.TestCase):
    def test_default_is_on(self):
        with _without_v4_prefix_cache_env():
            self.assertTrue(_v4_prefix_cache_opt_in())

    def test_env_zero_opts_out(self):
        with mock.patch.dict(os.environ, {_V4_PREFIX_CACHE_ENV: "0"}):
            self.assertFalse(_v4_prefix_cache_opt_in())

    def test_unrecognised_values_stay_on(self):
        with mock.patch.dict(os.environ, {_V4_PREFIX_CACHE_ENV: "yes"}):
            self.assertTrue(_v4_prefix_cache_opt_in())


class V4PrefixCacheGateTest(unittest.TestCase):
    def _resolve(self, **kw):
        base = dict(
            has_paged_prefill=True, chunk_budget=0,
            explicit_chunk_budget=False, prefix_caching=True,
            explicit_prefix_caching=False, v4_prefix_cache=False,
        )
        base.update(kw)
        return _resolve_paged_prefill_dependents(**base)

    def test_opt_out_downgrades_the_default_request_with_a_warning(self):
        _chunk, caching, warns = self._resolve()
        self.assertFalse(caching)
        self.assertTrue(any("TND_V4_PREFIX_CACHE=0" in w for w in warns))

    def test_explicit_request_under_opt_out_refuses_to_start(self):
        with self.assertRaises(SystemExit) as ctx:
            self._resolve(explicit_prefix_caching=True)
        self.assertIn("TND_V4_PREFIX_CACHE=0", str(ctx.exception))

    def test_non_v4_model_is_untouched(self):
        _chunk, caching, warns = self._resolve(v4_prefix_cache=None)
        self.assertTrue(caching)
        self.assertEqual(warns, [])


if __name__ == "__main__":
    unittest.main()


class MtpForcesPrefixCachingOffTest(unittest.TestCase):
    """`--mtp-speculative` and prefix caching cannot coexist yet: the MTP
    state is keyed by a sequence's first block id, which a shared cached
    prefix block would alias. The default request is downgraded; an explicit
    request is refused; a server without MTP is untouched."""

    def test_default_request_is_downgraded(self):
        self.assertFalse(_mtp_prefix_caching(True, True, explicit_prefix_caching=False))

    def test_explicit_request_is_refused(self):
        with self.assertRaises(SystemExit):
            _mtp_prefix_caching(True, True, explicit_prefix_caching=True)

    def test_without_mtp_the_bit_passes_through(self):
        self.assertTrue(_mtp_prefix_caching(False, True, explicit_prefix_caching=False))
        self.assertTrue(_mtp_prefix_caching(False, True, explicit_prefix_caching=True))

    def test_already_off_stays_off(self):
        self.assertFalse(_mtp_prefix_caching(True, False, explicit_prefix_caching=True))

