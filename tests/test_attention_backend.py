"""AttentionBackend ABC + factory — CPU-only structural test (plan item #10).

Proves, with no GPU and no model weights:
  * ``AttentionBackend`` ABC exposes the expected static surface
    (``get_name``, ``is_mla``, ``get_kv_cache_shape``) and the ``prepare`` /
    ``write_kv`` / ``forward_decode`` / ``forward_prefill`` instance methods.
  * ``StandardAttentionBackend.is_mla()`` is ``False`` and
    ``MLAAttentionBackend.is_mla()`` is ``True``.
  * ``get_attention_backend(hf_config, kv_cache)`` selects ``Standard`` for a
    config with ``kv_lora_rank == 0`` and ``MLA`` for ``kv_lora_rank == 512``.
  * ``get_kv_cache_shape`` returns the standard
    ``(num_blocks, num_kv_heads, block_size, head_size)`` tuple.

``attention_backend`` is an import-leaf (imports only ``config`` + stdlib
``abc`` + ``torch``); the MLA backend / deepseek model are lazy-imported inside
the factory only when ``kv_lora_rank > 0``. This test therefore exercises the
Standard branch without dragging in any CUDA/FlashInfer/model dependency.

Runs under either runner (stdlib unittest; pytest collects TestCase classes):

    python -m unittest tests.test_attention_backend -v
    pytest tests/test_attention_backend.py -v

The module import itself is gated on ``torch`` being importable so the file
still collects/skips cleanly on a torch-less host (e.g. darwin editing box).
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)


def _import_backend() -> tuple[bool, str, object]:
    """Import ``tnd.attention_backend``. Returns (ok, reason, module)."""
    try:
        import torch  # noqa: F401
    except Exception as e:  # pragma: no cover - torch-less host
        return False, f"torch not importable: {e}", None
    try:
        import tnd.attention_backend as ab
        return True, "", ab
    except Exception as e:
        return False, f"tnd.attention_backend import failed: {e}", None


_OK, _SKIP_REASON, _AB = _import_backend()


def _make_stub_hf_config(kv_lora_rank: int):
    """A minimal stand-in for a HuggingFace ``PretrainedConfig``.

    The factory only reads ``getattr(hf_config, "kv_lora_rank", 0)``; any object
    that answers that attribute works. ``SimpleNamespace`` keeps the test free
    of ``transformers``.
    """
    return types.SimpleNamespace(
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        num_attention_heads=16,
        hidden_size=2048,
    )


class _StubStandardKVCache:
    """Stand-in for ``PagedKVCache`` for the Standard-selection path.

    Carries no ``_mla_runner`` so the factory's ``getattr(kv_cache,
    "_mla_runner", None)`` is ``None`` — and it should never be consulted on the
    Standard branch anyway (``kv_lora_rank == 0``).
    """

    num_kv_heads = 4
    block_size = 16


class _StubMLAKVCache:
    """Stand-in for ``MLAPagedKVCache`` for the MLA-selection path.

    Mirrors the binding contract: the MLA cache exposes ``_mla_runner`` (the
    live runner handle the factory passes into ``MLAAttentionBackend``). The
    runner itself can be an opaque sentinel for this CPU structural test.
    """

    def __init__(self, runner):
        self._mla_runner = runner
        self._flashinfer_runner = None
        self._flashinfer_prefill_runner = None
        self._attn_backend = None


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestAttentionBackendSurface(unittest.TestCase):
    """ABC surface + static metadata."""

    def test_abc_static_surface(self):
        AttentionBackend = _AB.AttentionBackend
        # Static capability methods exist.
        self.assertTrue(hasattr(AttentionBackend, "get_name"))
        self.assertTrue(hasattr(AttentionBackend, "is_mla"))
        self.assertTrue(hasattr(AttentionBackend, "get_kv_cache_shape"))
        # is_mla default is False on the base contract.
        self.assertFalse(AttentionBackend.is_mla())

    def test_instance_method_surface(self):
        """prepare / write_kv / forward_decode / forward_prefill are defined."""
        for name in ("prepare", "write_kv", "forward_decode", "forward_prefill"):
            self.assertTrue(
                hasattr(_AB.AttentionBackend, name),
                f"AttentionBackend missing instance method {name!r}",
            )

    def test_abc_is_abstract(self):
        """AttentionBackend cannot be instantiated directly (it is an ABC)."""
        from abc import ABC
        self.assertTrue(issubclass(_AB.AttentionBackend, ABC))


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestStandardAttentionBackend(unittest.TestCase):
    """StandardAttentionBackend: is_mla False + kv-cache shape."""

    def test_is_mla_false(self):
        std = _AB.StandardAttentionBackend()
        self.assertFalse(std.is_mla())

    def test_get_kv_cache_shape(self):
        """Standard shape is (num_blocks, num_kv_heads, block_size, head_size)."""
        shape = _AB.StandardAttentionBackend.get_kv_cache_shape(
            num_blocks=128, block_size=16, num_kv_heads=4, head_size=128,
        )
        self.assertEqual(tuple(shape), (128, 4, 16, 128))

    def test_get_name_is_str(self):
        name = _AB.StandardAttentionBackend.get_name()
        self.assertIsInstance(name, str)
        self.assertTrue(len(name) > 0)


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestMLAAttentionBackend(unittest.TestCase):
    """MLAAttentionBackend: is_mla True."""

    def test_is_mla_true(self):
        runner = object()  # opaque — never invoked on the CPU structural path
        mla = _AB.MLAAttentionBackend(runner)
        self.assertTrue(mla.is_mla())

    def test_holds_runner(self):
        runner = object()
        mla = _AB.MLAAttentionBackend(runner)
        # The backend must retain the runner it was constructed with so
        # forward_decode/prepare can delegate to it.
        self.assertIs(
            getattr(mla, "runner", getattr(mla, "_runner", None)),
            runner,
            "MLAAttentionBackend did not retain its runner handle under "
            "`runner` or `_runner`",
        )


@unittest.skipUnless(_OK, _SKIP_REASON)
class TestGetAttentionBackendFactory(unittest.TestCase):
    """get_attention_backend(hf_config, kv_cache) selection logic."""

    def test_standard_for_zero_kv_lora_rank(self):
        cfg = _make_stub_hf_config(kv_lora_rank=0)
        kv = _StubStandardKVCache()
        backend = _AB.get_attention_backend(cfg, kv)
        self.assertIsInstance(backend, _AB.StandardAttentionBackend)
        self.assertFalse(backend.is_mla())

    def test_mla_for_positive_kv_lora_rank(self):
        cfg = _make_stub_hf_config(kv_lora_rank=512)
        sentinel_runner = object()
        kv = _StubMLAKVCache(sentinel_runner)
        backend = _AB.get_attention_backend(cfg, kv)
        self.assertIsInstance(backend, _AB.MLAAttentionBackend)
        self.assertTrue(backend.is_mla())
        # Factory passes the cache's _mla_runner into the backend.
        self.assertIs(
            getattr(backend, "runner", getattr(backend, "_runner", None)),
            sentinel_runner,
        )

    def test_missing_kv_lora_rank_attr_defaults_standard(self):
        """A config object with no kv_lora_rank attribute -> Standard
        (factory uses getattr default 0)."""
        cfg = types.SimpleNamespace(num_attention_heads=16, hidden_size=2048)
        kv = _StubStandardKVCache()
        backend = _AB.get_attention_backend(cfg, kv)
        self.assertIsInstance(backend, _AB.StandardAttentionBackend)


if __name__ == "__main__":
    unittest.main(verbosity=2)
