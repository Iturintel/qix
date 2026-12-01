"""The fused MoE aligner against the vendored 4-stage aligner.

``python/tnd/kernels/fused_moe_triton.py`` aligns routed slots into
``BLOCK_SIZE_M`` blocks with ``_moe_align_fused`` (one kernel, or none for a
small M) up to ``_align_fused_max_slots`` routed slots, and with the vendored
stages (run-time numel) above that size and under ``TND_MOE_ALIGN_LEGACY=1``
(constexpr numel). Both drivers (``moe_align_block_size`` and the
sentinel-tolerant ``moe_align_block_size_padded``) are run both ways on the
same random ``topk_ids``:

* sorted path: ``sorted_ids``, ``num_post`` and ``expert_ids[:num_post // bm]``
  must be bit-equal between fused and legacy;
* naive small-M path (base driver, ``numel * (numel - top_k) < 2E``): the
  layout differs by design, so both outputs go through one contract check:
  every routed slot sits exactly once in a block whose expert is its own, every
  other row up to ``len(sorted_ids)`` holds the sentinel ``numel``.

* size dispatch: token counts around the fused limit. E=16 top-4 (both drivers):
  below, at and above; E=128 top-8, the Qwen3 shape (base driver): at and above.
  The fused arm must run exactly when ``numel <= limit`` and the outputs must be
  bit-equal to the legacy constexpr stages on both sides of it;
* the limit rule itself and the ``TND_MOE_ALIGN_FUSED_MAX_SLOTS`` override
  (no kernel, no device).

Runs on a CPU under ``TRITON_INTERPRET=1`` (the kernel-preflight container) or
on a CUDA device. Skips when Triton is not importable.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

try:
    import torch
    import triton  # noqa: F401
    import tnd.kernels.fused_moe_triton as fmt
    _DEVICE = ("cuda" if torch.cuda.is_available()
               else "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else None)
    _WHY = "" if _DEVICE else "no CUDA device and TRITON_INTERPRET != 1"
except Exception as exc:  # noqa: BLE001
    fmt, _DEVICE, _WHY = None, None, f"triton stack unavailable: {exc}"


def _interpreter_scalar_index_shim():
    """Triton 3.4's interpreter stores every scalar as a 1-element array and
    indexes it with ``int(array)``, which NumPy 2 refuses. Any ``range`` whose
    bound is a runtime int or a loaded scalar (both aligners have one) then
    raises. Re-patch ``__index__`` to read the one element. Interpreter only."""
    try:
        import triton.runtime.interpreter as interp
    except Exception:  # noqa: BLE001
        return
    orig = getattr(interp, "_patch_lang_tensor", None)
    if orig is None or getattr(orig, "_tnd_shim", False):
        return

    def patched(tensor):
        orig(tensor)
        tensor.__index__ = lambda self: int(self.handle.data.reshape(-1)[0])

    patched._tnd_shim = True
    interp._patch_lang_tensor = patched


if _DEVICE == "cpu":
    _interpreter_scalar_index_shim()


def _contract(ids, sorted_ids, expert_ids, num_post, bm, num_experts):
    """Every slot with an id in [0, E) once, in a block of its own expert;
    every other row the sentinel numel."""
    flat = ids.reshape(-1).cpu().tolist()
    numel = len(flat)
    s = sorted_ids.cpu().tolist()
    n = int(num_post[0])
    assert n % bm == 0 and n <= len(s), (n, len(s))
    seen = []
    for row, v in enumerate(s):
        if row >= n or v == numel:
            assert v == numel, f"row {row} past num_post holds {v}"
            continue
        assert 0 <= v < numel, f"row {row} holds {v}"
        assert int(expert_ids[row // bm]) == flat[v], f"slot {v} in a block of another expert"
        seen.append(v)
    want = [i for i, e in enumerate(flat) if 0 <= e < num_experts]
    assert sorted(seen) == want, "slots missing or duplicated"


@unittest.skipUnless(_DEVICE, _WHY)
class FusedVsLegacyAlignTest(unittest.TestCase):
    # (num_experts, top_k, block size, token counts): M <= 4 covers the naive
    # threshold on both sides, the larger M cover several scatter tiles.
    CASES = (
        (128, 8, 16, (1, 2, 3, 4, 32)),
        (16, 4, 16, (1, 2, 5, 300)),
        (8, 2, 64, (1, 3, 40)),
    )

    def _run(self, driver, ids, bm, num_experts, legacy):
        old = fmt._MOE_ALIGN_LEGACY
        fmt._MOE_ALIGN_LEGACY = legacy
        try:
            return driver(ids, bm, num_experts)
        finally:
            fmt._MOE_ALIGN_LEGACY = old

    def _compare(self, driver, ids, bm, num_experts, naive):
        ctx = f"{driver.__name__} E={num_experts} bm={bm} shape={tuple(ids.shape)}"
        new = self._run(driver, ids, bm, num_experts, legacy=False)
        old = self._run(driver, ids, bm, num_experts, legacy=True)
        for name, out in (("fused", new), ("legacy", old)):
            _contract(ids, *out, bm, num_experts)
            self.assertEqual(out[0].shape, old[0].shape, f"{ctx} {name}: sorted_ids shape")
        if naive:
            self.assertEqual(int(new[2][0]), ids.numel() * bm, ctx)
            return
        n = int(old[2][0])
        self.assertTrue(torch.equal(new[2].cpu(), old[2].cpu()), f"{ctx}: num_post")
        self.assertTrue(torch.equal(new[0].cpu(), old[0].cpu()), f"{ctx}: sorted_ids")
        self.assertTrue(torch.equal(new[1][: n // bm].cpu(), old[1][: n // bm].cpu()),
                        f"{ctx}: expert_ids")

    def test_fused_matches_legacy(self):
        gen = torch.Generator().manual_seed(20261122)
        for num_experts, top_k, bm, tokens in self.CASES:
            for m in tokens:
                # top-k picks distinct experts per token, as a router does.
                ids = torch.stack([torch.randperm(num_experts, generator=gen)[:top_k]
                                   for _ in range(m)]).to(torch.int32).to(_DEVICE)
                numel = ids.numel()
                naive = fmt._naive_block_assignment_ok(
                    numel, top_k, bm, num_experts, numel + num_experts * (bm - 1))
                self._compare(fmt.moe_align_block_size, ids, bm, num_experts, naive)
                # Sentinel case: a quarter of the slots carry E (EP padding /
                # drop arm); the padded driver never takes the naive path.
                pad = ids.reshape(-1).clone()
                pad[torch.rand(pad.shape, generator=gen).to(_DEVICE) < 0.25] = num_experts
                self._compare(fmt.moe_align_block_size_padded, pad, bm, num_experts, False)

    # (num_experts, top_k, block size, token counts relative to the limit, drivers).
    # E=128 top-8 is the Qwen3-30B-A3B shape; the interpreter runs the 4-stage path
    # at E x E steps, so it gets two sizes (at, above) on the base driver only.
    # E=16 has one 1,024-slot tile as its whole fused range: three sizes, both drivers.
    DISPATCH = (
        (128, 8, 16, (0, 1), ("moe_align_block_size",)),
        (16, 4, 16, (-1, 0, 1), ("moe_align_block_size", "moe_align_block_size_padded")),
    )

    def test_size_dispatch_matches_legacy_around_the_limit(self):
        gen = torch.Generator().manual_seed(20261123)
        real = fmt._moe_align_fused
        calls = []

        def spy(*args, **kwargs):
            calls.append(args[0].numel())
            return real(*args, **kwargs)

        fmt._moe_align_fused = spy
        try:
            for num_experts, top_k, bm, steps, names in self.DISPATCH:
                limit = fmt._align_fused_max_slots(num_experts, None)
                self.assertEqual(limit % top_k, 0, "the cases step in whole tokens")
                for m in (limit // top_k + d for d in steps):
                    ids = torch.stack([torch.randperm(num_experts, generator=gen)[:top_k]
                                       for _ in range(m)]).to(torch.int32).to(_DEVICE)
                    pad = ids.reshape(-1).clone()
                    pad[torch.rand(pad.shape, generator=gen).to(_DEVICE) < 0.25] = num_experts
                    for name in names:
                        driver = getattr(fmt, name)
                        arg = pad if name.endswith("_padded") else ids
                        calls.clear()
                        self._compare(driver, arg, bm, num_experts, False)
                        self.assertEqual(
                            len(calls), 1 if ids.numel() <= limit else 0,
                            f"{driver.__name__} E={num_experts} numel={ids.numel()} "
                            f"limit={limit}: fused arm calls")
        finally:
            fmt._moe_align_fused = real


@unittest.skipUnless(fmt is not None, _WHY)
class SizeDispatchRuleTest(unittest.TestCase):
    """The limit and its override, with no kernel launched."""

    def test_limit_rule_override_and_env(self):
        # Derived: max(1, E // 16) tiles of 16,384 // E_POW2 slots.
        for num_experts, limit in ((128, 1024), (16, 1024), (256, 1024), (8, 2048), (60, 768)):
            self.assertEqual(fmt._align_fused_max_slots(num_experts, None), limit, num_experts)
        self.assertEqual(fmt._align_fused_max_slots(128, 64), 64)
        old = fmt._MOE_ALIGN_LEGACY, fmt._MOE_ALIGN_FUSED_MAX_SLOTS
        try:
            fmt._MOE_ALIGN_LEGACY, fmt._MOE_ALIGN_FUSED_MAX_SLOTS = False, None
            self.assertTrue(fmt._use_fused_aligner(1024, 128))
            self.assertFalse(fmt._use_fused_aligner(1025, 128))
            self.assertTrue(fmt._align_runtime_numel())     # the large arm never compiles per numel
            fmt._MOE_ALIGN_FUSED_MAX_SLOTS = 64
            self.assertTrue(fmt._use_fused_aligner(64, 128))
            self.assertFalse(fmt._use_fused_aligner(65, 128))
            fmt._MOE_ALIGN_FUSED_MAX_SLOTS = 0
            self.assertFalse(fmt._use_fused_aligner(1, 128))
            fmt._MOE_ALIGN_LEGACY, fmt._MOE_ALIGN_FUSED_MAX_SLOTS = True, None
            self.assertFalse(fmt._use_fused_aligner(1, 128))
            self.assertEqual(fmt._align_runtime_numel(), fmt._MOE_ALIGN_RUNTIME_NUMEL)
        finally:
            fmt._MOE_ALIGN_LEGACY, fmt._MOE_ALIGN_FUSED_MAX_SLOTS = old
        env = "TND_MOE_ALIGN_FUSED_MAX_SLOTS"
        for raw, want in ((None, None), ("", None), (" 4096 ", 4096), ("0", 0)):
            with mock.patch.dict(os.environ):
                os.environ.pop(env, None)
                if raw is not None:
                    os.environ[env] = raw
                self.assertEqual(fmt._moe_align_fused_max_slots_from_env(), want, repr(raw))
        for raw in ("-1", "1.5", "many", "1_000", "\u00b2"):
            with mock.patch.dict(os.environ, {env: raw}), self.assertRaisesRegex(ValueError, env):
                fmt._moe_align_fused_max_slots_from_env()


if __name__ == "__main__":
    unittest.main()
