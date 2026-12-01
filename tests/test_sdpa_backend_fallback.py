"""Regression test for EMBEDDING_OVERVIEW §11.1 — v32 SDPA cuDNN fallback.

Older torch builds (e.g. 2.6 + cuDNN 9.19 on sapir-dev) raise
``CUDNN_STATUS_NOT_INITIALIZED`` at the first ``CUDNN_ATTENTION`` SDPA
call. The fix in ``tnd.models.bert._run_sdpa`` catches the RuntimeError,
blacklists the failing backend in ``_SDPA_BACKEND_CTX_CACHE``, and
retries the same call with PyTorch's default dispatch. Subsequent calls
skip the context entirely.

These tests reproduce the failure scenario via mocks — no GPU, no cuDNN
required; the SDPA call itself is patched to raise when the context is
active and succeed otherwise.
"""

import os
import sys
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch

python_dir = os.path.join(os.path.dirname(__file__), '..', 'python')
sys.path.insert(0, python_dir)


class TestSdpaBackendFallback(unittest.TestCase):
    def setUp(self):
        from tnd.models import bert as bert_mod
        self.bert_mod = bert_mod
        self._saved_cache = dict(bert_mod._SDPA_BACKEND_CTX_CACHE)
        bert_mod._SDPA_BACKEND_CTX_CACHE.clear()
        self._saved_backend = bert_mod._SDPA_BACKEND

    def tearDown(self):
        self.bert_mod._SDPA_BACKEND_CTX_CACHE.clear()
        self.bert_mod._SDPA_BACKEND_CTX_CACHE.update(self._saved_cache)
        self.bert_mod._SDPA_BACKEND = self._saved_backend

    def _shapes(self):
        q = torch.randn(1, 4, 256, 16)
        k = torch.randn(1, 4, 256, 16)
        v = torch.randn(1, 4, 256, 16)
        mask = torch.zeros(1, 1, 256, 256)
        return q, k, v, mask

    def test_cudnn_failure_falls_back_and_blacklists(self):
        """First call: ctx active → RuntimeError; fallback succeeds outside ctx;
        backend marked None in the cache so future calls skip it."""
        bert_mod = self.bert_mod
        bert_mod._SDPA_BACKEND = "cudnn"

        in_ctx = {"active": False}

        @contextmanager
        def fake_ctx():
            in_ctx["active"] = True
            try:
                yield
            finally:
                in_ctx["active"] = False

        sdpa_calls = []

        def fake_sdpa(q, k, v, attn_mask=None, is_causal=False):
            sdpa_calls.append(in_ctx["active"])
            if in_ctx["active"]:
                raise RuntimeError("cuDNN error: CUDNN_STATUS_NOT_INITIALIZED")
            return torch.zeros_like(q)

        with patch.object(
            bert_mod, "_sdpa_backend_context", side_effect=lambda seq: fake_ctx,
        ), patch.object(
            bert_mod.F, "scaled_dot_product_attention", side_effect=fake_sdpa,
        ):
            q, k, v, mask = self._shapes()
            out = bert_mod._run_sdpa(q, k, v, mask, seq=256)

        self.assertIsInstance(out, torch.Tensor)
        # Exactly two SDPA calls: one inside the failing ctx, one outside.
        self.assertEqual(sdpa_calls, [True, False])
        self.assertIsNone(bert_mod._SDPA_BACKEND_CTX_CACHE.get("cudnn"))

    def test_blacklisted_backend_skips_context_on_subsequent_calls(self):
        """Once blacklisted, _run_sdpa goes straight to default dispatch."""
        bert_mod = self.bert_mod
        bert_mod._SDPA_BACKEND = "cudnn"
        bert_mod._SDPA_BACKEND_CTX_CACHE["cudnn"] = None  # pre-blacklist

        sdpa_calls = []

        def fake_sdpa(q, k, v, attn_mask=None, is_causal=False):
            sdpa_calls.append(True)
            return torch.zeros_like(q)

        with patch.object(
            bert_mod.F, "scaled_dot_product_attention", side_effect=fake_sdpa,
        ):
            q, k, v, mask = self._shapes()
            bert_mod._run_sdpa(q, k, v, mask, seq=256)
            bert_mod._run_sdpa(q, k, v, mask, seq=256)

        # Two _run_sdpa calls, no ctx attempts → exactly two F.sdpa calls.
        self.assertEqual(len(sdpa_calls), 2)

    def test_fallback_oom_surfaces_underlying_error(self):
        """If the default-dispatch retry also raises (e.g. real OOM), the
        underlying RuntimeError must propagate — the fallback must not
        swallow genuine errors."""
        bert_mod = self.bert_mod
        bert_mod._SDPA_BACKEND = "cudnn"

        in_ctx = {"active": False}

        @contextmanager
        def fake_ctx():
            in_ctx["active"] = True
            try:
                yield
            finally:
                in_ctx["active"] = False

        def fake_sdpa(q, k, v, attn_mask=None, is_causal=False):
            if in_ctx["active"]:
                raise RuntimeError("cuDNN error: CUDNN_STATUS_NOT_INITIALIZED")
            raise RuntimeError("CUDA out of memory")

        with patch.object(
            bert_mod, "_sdpa_backend_context", side_effect=lambda seq: fake_ctx,
        ), patch.object(
            bert_mod.F, "scaled_dot_product_attention", side_effect=fake_sdpa,
        ):
            q, k, v, mask = self._shapes()
            with self.assertRaises(RuntimeError) as cm:
                bert_mod._run_sdpa(q, k, v, mask, seq=256)
            self.assertIn("out of memory", str(cm.exception))

    def test_default_backend_bypasses_helper(self):
        """When TND_SDPA_BACKEND=default the resolver returns None and
        _run_sdpa goes straight to F.sdpa without any ctx attempt."""
        bert_mod = self.bert_mod
        bert_mod._SDPA_BACKEND = "default"

        sdpa_calls = []

        def fake_sdpa(q, k, v, attn_mask=None, is_causal=False):
            sdpa_calls.append(True)
            return torch.zeros_like(q)

        with patch.object(
            bert_mod.F, "scaled_dot_product_attention", side_effect=fake_sdpa,
        ):
            q, k, v, mask = self._shapes()
            bert_mod._run_sdpa(q, k, v, mask, seq=256)

        self.assertEqual(len(sdpa_calls), 1)
        # Cache untouched (no name was resolved for default).
        self.assertNotIn("default", bert_mod._SDPA_BACKEND_CTX_CACHE)


if __name__ == "__main__":
    unittest.main()
