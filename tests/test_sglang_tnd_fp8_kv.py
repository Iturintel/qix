"""The fused FP8 KV-cache store wedge (`sglang_tnd/kv.py`).

Stub-driven, CPU-only, in the exact shape of `test_sglang_tnd_moe.py`: torch is
replaced by a marked stub (tests/_module_stub_hygiene.py), and every tensor the
gates read is a `_FakeTensor` exposing exactly the attribute surface kv.py's
probes touch. The real functions run unmodified: nothing in kv.py is
monkeypatched except the module-level `_FP8_KV_ENABLED` latch, which the module
reads from the environment at import and which the tests flip the way the
launcher would set the env var.

Not covered here (needs a real GPU): that the fused kernel writes the right
bytes. That is the C-side microbench's job; this file pins the ROUTING
contract -- refuse by name, engage once, latch on failure, never re-wrap.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _module_stub_hygiene import refresh_pristine, stub_module  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
KV_PY = REPO / "integrations" / "sglang-tnd" / "sglang_tnd" / "kv.py"

# kv.py imports cleanly with no torch at all (its `torch` import is lazy,
# resolved from sys.modules at call time), so loading it here stubs nothing.
# The torch stub is installed per test, when the gates actually run.
_STUBBED_MODULES = ("torch",)
_PRISTINE_MODULES = {k: sys.modules.get(k) for k in _STUBBED_MODULES}


def tearDownModule():
    """Put `sys.modules` back -- see test_sglang_tnd_moe.py for why."""
    for name, original in _PRISTINE_MODULES.items():
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original


def _load_kv():
    """Import kv.py fresh under its own module name."""
    for name in _STUBBED_MODULES:
        sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location("_sgl_kv_probe", KV_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


KV = _load_kv()


class _DTYPES:
    """Singleton dtype classes for the torch stub.

    kv.py compares dtypes by identity against `torch.<name>` and reads them
    back for the refusal messages with `{dtype!r}`, so each needs to BE one
    object and NAME itself. A string sentinel fails the first: `pool.dtype is
    'fp8_e4m3fn'` reads "not a tensor dtype" to the gate for a reason that has
    nothing to do with the case under test. A class object does both jobs.
    """

    float16 = type("float16", (), {})
    bfloat16 = type("bfloat16", (), {})
    float32 = type("float32", (), {})
    float8_e4m3fn = type("fp8_e4m3fn", (), {})
    uint8 = type("uint8", (), {})
    int32 = type("int32", (), {})
    int64 = type("int64", (), {})


def _install_torch_stub():
    """A marked torch stub carrying the dtype singletons the gates compare."""
    refresh_pristine(_PRISTINE_MODULES, _STUBBED_MODULES)
    torch = stub_module("torch")
    for name in ("float16", "bfloat16", "float32", "float8_e4m3fn",
                 "uint8", "int32", "int64"):
        setattr(torch, name, getattr(_DTYPES, name))
    torch.ops = types.SimpleNamespace()
    sys.modules["torch"] = torch
    return torch


class _FlakyOp:
    """The stubbed `tnd_paged.reshape_and_cache`: records calls, can be made
    to raise so the latch path is reachable on a CPU host."""

    def __init__(self):
        self.calls = []
        self.fail = False

    def __call__(self, *args):
        self.calls.append(args)
        if self.fail:
            raise RuntimeError("kernel rejected")


class _FakeTensor:
    """The attribute surface kv.py's probes read -- nothing more.

    `is_cuda=True` is deliberate: the CUDA-ness clauses are part of the
    contract under test (the kernel dereferences the scale on the device), and
    the existing stub-driven files satisfy device clauses the same way instead
    of requiring a GPU. No real torch is involved: each dtype is a singleton
    class on the torch stub, compared by identity exactly as a real dtype
    object would be, and `.to()` is the identity the int64->int32 slot cast
    degenerates to on a CPU host.
    """

    def __init__(self, shape, dtype):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.is_cuda = True

    def is_contiguous(self):
        return True

    def numel(self):
        n = 1
        for s in self.shape:
            n *= s
        return n

    def stride(self):
        # The (head, dim) pair contiguous -- what `_store_refusal` insists on
        # for the [num_tokens, head_num, head_dim] store operands.
        if len(self.shape) == 3:
            rows, heads, dim = self.shape
            return (heads * dim, dim, 1)
        return (1,) * len(self.shape)

    def data_ptr(self):
        # Stable per instance: the wrap-time pointer cache compares against
        # this exact object later, so identity is exactly the guarantee needed.
        return id(self)

    def view(self, *args):
        return self

    def to(self, dtype):
        return self


class MHATokenToKVPool:
    """The pool class name kv.py serves, with exactly the attributes
    `_pool_plan` reads and a `set_kv_buffer` signature introspectable in
    sglang v0.5.17's shape. `loc` (not `loc_info`) is present because the
    seam resolves the FIRST of those two names it finds, and a store that
    passed both would be read through the wrong one."""

    def __init__(self, dtype=None, page_size=16, rows=64,
                 head_dim=128, layers=2, start_layer=0):
        self.dtype = dtype if dtype is not None else _DTYPES.float8_e4m3fn
        self.store_dtype = self.dtype
        self.page_size = page_size
        self.start_layer = start_layer
        self.head_num = 1
        self.head_dim = head_dim
        self.k_buffer = [
            _FakeTensor((rows, 1, head_dim), self.dtype) for _ in range(layers)
        ]
        self.v_buffer = [
            _FakeTensor((rows, 1, head_dim), self.dtype) for _ in range(layers)
        ]

    def set_kv_buffer(self, layer, loc, cache_k, cache_v, k_scale=None,
                      v_scale=None, layer_id_override=None, dcp_kv_mask=None):
        return "stock-store"


def _store_payload(layer_id=0, tokens=4, **overrides):
    """A per-call payload that passes every `_store_refusal` clause."""
    payload = {
        "layer": types.SimpleNamespace(layer_id=layer_id),
        "loc": _FakeTensor((tokens,), _DTYPES.int64),
        "cache_k": _FakeTensor((tokens, 1, 128), _DTYPES.bfloat16),
        "cache_v": _FakeTensor((tokens, 1, 128), _DTYPES.bfloat16),
        "k_scale": _FakeTensor((1,), _DTYPES.float32),
        "v_scale": _FakeTensor((1,), _DTYPES.float32),
    }
    payload.update(**overrides)
    return payload


class KvWedgeTestBase(unittest.TestCase):
    """Flag ON, op armed, latches fresh -- the state an engaged run starts in."""

    def setUp(self):
        self.kv = KV
        self.kv.reset_state_for_tests()
        self.kv._FP8_KV_ENABLED = True
        self.torch = _install_torch_stub()
        self.op = _FlakyOp()
        self.torch.ops = types.SimpleNamespace(
            tnd_paged=types.SimpleNamespace(reshape_and_cache=self.op))

    def tearDown(self):
        self.kv.reset_state_for_tests()
        self.kv._FP8_KV_ENABLED = False

    def _store(self, pool, payload=None, **overrides):
        if payload is None:
            payload = _store_payload(**overrides)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            result = pool.set_kv_buffer(**payload)
        return result, buf.getvalue()


class RefusalTest(KvWedgeTestBase):
    """Every static refusal names the knob that would change it."""

    def test_flag_off_refuses_and_names_the_flag(self):
        self.kv._FP8_KV_ENABLED = False
        pool = MHATokenToKVPool()
        ok, reason = self.kv.kv_eligible(pool)
        self.assertFalse(ok)
        self.assertIn("TND_SGLANG_FP8_KV", reason,
                      "the operator must be told the wedge is opt-in, by flag name")

    def test_bf16_cache_dtype_refuses_and_names_the_dtype(self):
        pool = MHATokenToKVPool(dtype=_DTYPES.bfloat16)
        ok, reason = self.kv.kv_eligible(pool)
        self.assertFalse(ok)
        self.assertIn("bfloat16", reason,
                      "the refusal must name the dtype it found, not a generic no")
        self.assertIn("fp8_e4m3", reason)

    def test_missing_scale_refuses_and_names_the_scale(self):
        pool = MHATokenToKVPool()
        for scale_name in ("k_scale", "v_scale"):
            payload = _store_payload(**{scale_name: None})
            ok, reason = self.kv.kv_eligible(pool, **payload)
            self.assertFalse(ok, f"a missing {scale_name} must refuse")
            self.assertIn(scale_name, reason,
                          "the refusal must name the scale that was missing")

    def test_well_formed_fp8_pool_is_eligible(self):
        pool = MHATokenToKVPool()
        ok, reason = self.kv.kv_eligible(pool)
        self.assertTrue(ok, f"a servable fp8 pool must be eligible: {reason}")
        self.assertIn("wrapped", reason)


class WrapRoutingTest(KvWedgeTestBase):
    """The store seam: 7 positional args, one marker, one latch, no re-wrap."""

    def test_wrap_routes_store_through_the_op_and_emits_marker_once(self):
        pool = MHATokenToKVPool()
        wrapped, reason = self.kv.wrap_kv_pool(pool)
        self.assertTrue(wrapped, reason)

        payload = _store_payload()
        result, out = self._store(pool, payload=payload)
        # The fused store replaces sglang's return value: the wrapper's success
        # path returns None (the attention backend reads nothing from it).
        self.assertIsNone(result)
        self.assertIn(self.kv.ENGAGE_MARKER, out,
                      "a store that really ran must earn the greppable marker")
        # cache_k, cache_v, k_view, v_view, slots, k_scale, v_scale
        self.assertEqual(len(self.op.calls), 1)
        self.assertEqual(len(self.op.calls[0]), 7)
        args = self.op.calls[0]
        self.assertIs(args[0], payload["cache_k"])
        self.assertIs(args[1], payload["cache_v"])
        self.assertIs(args[2], pool.k_buffer[0])
        self.assertIs(args[3], pool.v_buffer[0])
        self.assertIs(args[4], payload["loc"],
                      "the int64->int32 slot cast degenerates to identity here")
        self.assertIs(args[5], payload["k_scale"])
        self.assertIs(args[6], payload["v_scale"])

        _, out2 = self._store(pool)
        self.assertNotIn(self.kv.ENGAGE_MARKER, out2,
                         "the engagement marker is once per process, not per store")
        self.assertEqual(len(self.op.calls), 2)

    def test_op_failure_latches_to_stock_store(self):
        pool = MHATokenToKVPool()
        wrapped, reason = self.kv.wrap_kv_pool(pool)
        self.assertTrue(wrapped, reason)
        self.op.fail = True

        result, out = self._store(pool)
        self.assertEqual(result, "stock-store",
                         "the failing store must be re-done by sglang's own path")
        self.assertIn(self.kv.LATCH_MARKER, out)
        self.assertTrue(self.kv.kv_counters()["kv_latched"])
        self.assertFalse(self.kv.kv_counters()["kv_engaged"],
                         "a failed store must never be reportable as engaged")

        self.op.fail = False
        result2, out2 = self._store(pool)
        self.assertEqual(result2, "stock-store",
                         "latched means the stock store serves from here on")
        self.assertNotIn(self.kv.LATCH_MARKER, out2,
                         "the latch marker is emitted once, on the failure itself")
        self.assertEqual(len(self.op.calls), 1,
                         "a latched wedge must not reach the kernel again; the "
                         "only op call is the failing one that caused the latch")

    def test_rewrap_is_a_noop(self):
        pool = MHATokenToKVPool()
        wrapped, _ = self.kv.wrap_kv_pool(pool)
        self.assertTrue(wrapped)
        store_after_first = pool.set_kv_buffer

        wrapped2, reason2 = self.kv.wrap_kv_pool(pool)
        self.assertFalse(wrapped2)
        self.assertIn("already", reason2)
        self.assertIs(pool.set_kv_buffer, store_after_first,
                      "re-wrapping must not nest a second closure over the first")

    def test_reset_state_for_tests_clears_engaged_and_latched(self):
        pool = MHATokenToKVPool()
        wrapped, _ = self.kv.wrap_kv_pool(pool)
        self.assertTrue(wrapped)
        self._store(pool)  # engages
        self.assertTrue(self.kv.kv_counters()["kv_engaged"])

        self.op.fail = True
        self._store(pool)  # engaged store then fails -> latches
        self.assertTrue(self.kv.kv_counters()["kv_latched"])

        self.kv.reset_state_for_tests()
        counters = self.kv.kv_counters()
        self.assertFalse(counters["kv_engaged"])
        self.assertFalse(counters["kv_latched"])


if __name__ == "__main__":
    unittest.main()