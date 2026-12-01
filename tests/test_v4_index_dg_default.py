"""The DeepGEMM decode-score route for DeepSeek-V4 has no flag (CPU).

`tnd.kernels.v4_index_dg` replaces the selecting decode step's indexer score with
DeepGEMM's `fp8_fp4_paged_mqa_logits` over MXFP4 pages. Until plan-2026-11-17 S2
those pages were a copy beside the bf16 keys, priced 0.7-3.5 % of a block, so the
route was opt-in (``TND_V4_INDEX_DG=1``). Now the pages exist only when the model's
cache stores the keys in MXFP4 (``TND_KV_STORAGE=model``), where they are the only
copy: the flag is gone, and no sizer prices a copy beside native keys.

Run: ``python -m pytest tests/test_v4_index_dg_default.py -q``
"""
from __future__ import annotations

import json
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

from tnd.kernels import v4_index_dg as dg  # noqa: E402

_FLASH = os.path.join(_HERE, "fixtures", "deepseek_v4_flash", "config.json")


class TheRouteFollowsTheKeysFormat(unittest.TestCase):

    def test_there_is_no_flag(self):
        self.assertFalse(hasattr(dg, "_flag_on"))
        with mock.patch.dict(os.environ, {"TND_V4_INDEX_DG": "1"}):
            self.assertNotIn("opt-in", dg.route_reason(0, 64, 128, 32))

    def test_no_sizer_prices_a_copy_beside_native_keys(self):
        from tnd.models.deepseek_v4_runner import v4_cache_spec_from_config
        with open(_FLASH) as fh:
            cfg = types.SimpleNamespace(**json.load(fh))
        with mock.patch("tnd.kernels.v4_index_dg.route_possible", return_value=True):
            for storage in ("native", "model"):
                spec = v4_cache_spec_from_config(cfg, 128, storage=storage)
                self.assertIsNone(spec.lane("index_keys_mx4"), storage)
        self.assertEqual(v4_cache_spec_from_config(cfg, 128, storage="model")
                         .lane("index_keys").format, "mxfp4")


if __name__ == "__main__":
    unittest.main()
