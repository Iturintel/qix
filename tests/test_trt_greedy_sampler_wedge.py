"""Host-only tests for the trt_accel fused-greedy sampler wedge.

Exercises tools/trtllm/tnd_greedy_sampler.py WITHOUT a GPU and WITHOUT the real
tensorrt_llm wheel (neither is on the host/CI). The TRT-LLM module tree and the
tnd_paged CUDA op are faked; the torch-dependent math case skips cleanly if
torch is absent.
"""

import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "tools", "trtllm"))

import tnd_greedy_sampler as tgs  # noqa: E402


def _build_fake_trtllm(return_factory):
    """Inject a fake tensorrt_llm module tree; return (mods, util, caller, TorchSampler).

    ``return_factory(TorchSampler)`` produces whatever the fake
    ``instantiate_sampler`` returns (a plain TorchSampler, a subclass, etc.).
    ``caller`` simulates ``py_executor_creator`` doing
    ``from ._util import instantiate_sampler`` (a name-import binding the
    original), so the sys.modules rebind sweep can be verified.
    """
    sampler_mod = types.ModuleType("tensorrt_llm._torch.pyexecutor.sampler")

    class TorchSampler:
        @staticmethod
        def _fast_greedy_sample_kernel(logits, new_tokens, dest, beam, d2t):
            return None

    sampler_mod.TorchSampler = TorchSampler

    def orig(*a, **k):
        return return_factory(TorchSampler)

    util_mod = types.ModuleType("tensorrt_llm._torch.pyexecutor._util")
    util_mod.instantiate_sampler = orig

    caller_mod = types.ModuleType("fake_py_executor_creator")
    caller_mod.instantiate_sampler = orig  # name-import of the original

    root = types.ModuleType("tensorrt_llm")
    torch_pkg = types.ModuleType("tensorrt_llm._torch")
    pyx = types.ModuleType("tensorrt_llm._torch.pyexecutor")
    root._torch = torch_pkg
    torch_pkg.pyexecutor = pyx
    pyx._util = util_mod
    pyx.sampler = sampler_mod

    mods = {
        "tensorrt_llm": root,
        "tensorrt_llm._torch": torch_pkg,
        "tensorrt_llm._torch.pyexecutor": pyx,
        "tensorrt_llm._torch.pyexecutor._util": util_mod,
        "tensorrt_llm._torch.pyexecutor.sampler": sampler_mod,
        "fake_py_executor_creator": caller_mod,
    }
    return mods, util_mod, caller_mod, TorchSampler


class InstallContractTest(unittest.TestCase):
    def setUp(self):
        tgs._installed = False

    def tearDown(self):
        tgs._installed = False

    def test_noop_without_env(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(tgs.ENABLE_ENV, None)
            self.assertFalse(tgs.install())
            self.assertFalse(tgs.install())  # idempotent

    def test_loud_fail_when_op_missing(self):
        with mock.patch.dict(os.environ, {tgs.ENABLE_ENV: "1"}), \
             mock.patch.object(tgs, "op_available", lambda: False):
            with self.assertRaises(RuntimeError) as cm:
                tgs.install()
            self.assertIn(tgs.ENABLE_ENV, str(cm.exception))

    def test_patches_util_and_rebinds_caller_and_wedges_torchsampler(self):
        mods, util_mod, caller_mod, _TS = _build_fake_trtllm(lambda TS: TS())
        orig = util_mod.instantiate_sampler
        with mock.patch.dict(os.environ, {tgs.ENABLE_ENV: "1"}), \
             mock.patch.object(tgs, "op_available", lambda: True), \
             mock.patch.dict(sys.modules, mods):
            self.assertTrue(tgs.install())
            wrapper = util_mod.instantiate_sampler
            self.assertTrue(hasattr(wrapper, "__tnd_wraps__"))
            self.assertIsNot(wrapper, orig)
            # sys.modules sweep rebound the name-import caller to the SAME wrapper
            self.assertIs(caller_mod.instantiate_sampler, wrapper)
            inst = wrapper()  # returns a plain TorchSampler -> must be wedged
            self.assertEqual(
                type(inst._fast_greedy_sample_kernel).__name__, "FusedGreedyDraw"
            )

    def test_leaves_non_torchsampler_untouched(self):
        def factory(TS):
            class Sub(TS):
                pass
            return Sub()

        mods, util_mod, _caller, _TS = _build_fake_trtllm(factory)
        with mock.patch.dict(os.environ, {tgs.ENABLE_ENV: "1"}), \
             mock.patch.object(tgs, "op_available", lambda: True), \
             mock.patch.dict(sys.modules, mods):
            self.assertTrue(tgs.install())
            inst = util_mod.instantiate_sampler()  # a subclass instance
            self.assertNotEqual(
                type(inst._fast_greedy_sample_kernel).__name__, "FusedGreedyDraw"
            )
            self.assertNotIn("_tnd_fused_greedy", vars(inst))


class FusedGreedyDrawTest(unittest.TestCase):
    def test_reproduces_stock_greedy_placement(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not available on host")

        captured = {}

        def fake_op(logits, bitmasks, eos, next_tokens, finished):
            captured["bitmasks"] = bitmasks.clone()
            captured["eos"] = eos.clone()
            next_tokens.copy_(logits.argmax(dim=-1))
            finished.zero_()

        ns = types.SimpleNamespace(fused_greedy_sample=fake_op)
        had = hasattr(torch.ops, "tnd_paged")
        old = getattr(torch.ops, "tnd_paged", None)
        try:
            torch.ops.tnd_paged = ns
        except Exception:
            self.skipTest("cannot patch torch.ops")
        try:
            B, V = 3, 10
            torch.manual_seed(0)
            logits = torch.randn(B, V)
            max_tokens, max_seq, beam = 1, 5, 1
            new_tokens = torch.full((max_tokens, max_seq, beam), -1, dtype=torch.int64)
            seq_slots = [2, 0, 4]
            dest = torch.tensor(seq_slots, dtype=torch.int64)  # step-major: step 0 -> slot
            expected = logits.argmax(dim=-1)

            draw = tgs.FusedGreedyDraw()
            draw(logits, new_tokens, dest, beam, None)
            for i, s in enumerate(seq_slots):
                self.assertEqual(int(new_tokens[0, s, 0]), int(expected[i]))

            # all-allow bitmask: shape [B, ceil(V/32)], every word == -1
            self.assertEqual(tuple(captured["bitmasks"].shape), (B, (V + 31) // 32))
            self.assertTrue(bool((captured["bitmasks"] == -1).all()))

            # d2t (Eagle3) branch: adds a constant to the selected token id
            new_tokens.fill_(-1)
            d2t = torch.full((V,), 100, dtype=torch.int64)
            draw(logits, new_tokens, dest, beam, d2t)
            for i, s in enumerate(seq_slots):
                self.assertEqual(int(new_tokens[0, s, 0]), int(expected[i]) + 100)
        finally:
            if had:
                torch.ops.tnd_paged = old
            else:
                try:
                    delattr(torch.ops, "tnd_paged")
                except Exception:
                    pass


if __name__ == "__main__":
    unittest.main()
