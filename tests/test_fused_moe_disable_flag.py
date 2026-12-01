"""`TND_DISABLE_FUSED_MOE` was documented and never wired.

It appeared EXACTLY ONCE in the tree -- in a docstring reading "env
``TND_DISABLE_FUSED_MOE`` may be wired later" -- while `self._use_fused = True`
was hardcoded. Setting it was a silent no-op.

WHY THAT MATTERED. On 2026-09-01 an illegal memory access inside
`invoke_fused_moe_kernel` (reached via `fused_experts_fp8`) had to be isolated on
GLM-5.2-FP8 at long context. The only way to tell "the fault is in the fused
kernel" from "the fault is upstream and the trace is pointing at a passenger" is
to take the fused path out. Had the investigation trusted the documented flag,
"still fails with the flag set" would have read as evidence the kernel was
INNOCENT -- the exact opposite of the truth, which is that removing the fused
path removes every CUDA fault.

A flag promised in a docstring and absent from the code is worse than no flag:
it is a diagnostic that lies.

CPU/meta-device only. No GPU, no checkpoint, no kernel launch.
"""
from __future__ import annotations

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_BUILD = os.environ.get("TND_BUILD_DIR", os.path.join(_REPO, "build"))
if os.path.isdir(_BUILD):
    sys.path.insert(0, _BUILD)
sys.path.insert(0, os.path.join(_REPO, "python"))

import torch  # noqa: E402


def _cfg():
    return types.SimpleNamespace(
        hidden_size=6144, intermediate_size=12288, moe_intermediate_size=2048,
        n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2,
        hidden_act="silu", rms_norm_eps=1e-6, routed_scaling_factor=1.0,
        n_group=1, topk_group=1, norm_topk_prob=True, first_k_dense_replace=0)


class _Env:
    """Set/restore one env var without leaking into sibling tests."""
    def __init__(self, **kw):
        self.kw, self.old = kw, {}
    def __enter__(self):
        for k, v in self.kw.items():
            self.old[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    def __exit__(self, *a):
        for k, v in self.old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def _moe():
    from tnd.models.deepseek import DeepseekMoE
    with torch.device("meta"):
        return DeepseekMoE(_cfg())


class TheFlagIsActuallyReadTest(unittest.TestCase):

    def test_default_keeps_the_fused_path(self):
        """Absent the var, behaviour is byte-identical to before it was wired."""
        with _Env(TND_DISABLE_FUSED_MOE=None):
            self.assertTrue(_moe()._use_fused)

    def test_zero_keeps_the_fused_path(self):
        with _Env(TND_DISABLE_FUSED_MOE="0"):
            self.assertTrue(_moe()._use_fused)

    def test_one_disables_it(self):
        """THE REGRESSION. Before wiring, this returned True."""
        with _Env(TND_DISABLE_FUSED_MOE="1"):
            self.assertFalse(_moe()._use_fused,
                             "the flag is documented; it must be read")

    def test_true_spellings_disable_it(self):
        for v in ("true", "True"):
            with _Env(TND_DISABLE_FUSED_MOE=v):
                self.assertFalse(_moe()._use_fused, f"value {v!r}")

    def test_an_unrelated_value_does_not_disable_it(self):
        """Fail-safe: only the documented spellings turn the fast path off, so a
        stray value cannot silently halve throughput."""
        for v in ("0", "no", "off", ""):
            with _Env(TND_DISABLE_FUSED_MOE=v):
                self.assertTrue(_moe()._use_fused, f"value {v!r}")


class TheDocstringNoLongerPromisesFutureWorkTest(unittest.TestCase):

    def test_the_docstring_no_longer_says_the_flag_is_unwired(self):
        """The class docstring said the env var "may be wired later". It is
        wired now, and leaving that sentence would tell the next reader the flag
        does not work.

        Matched on the ORIGINAL sentence, not the bare phrase: the code comment
        at the assignment quotes "may be wired later" deliberately, to record why
        the flag exists. Banning the words outright would forbid documenting the
        history -- so this asserts the PROMISE is gone, not the quotation.
        """
        src = open(os.path.join(_REPO, "python", "tnd", "models", "deepseek.py")).read()
        self.assertNotIn("``TND_DISABLE_FUSED_MOE`` may be wired later", src)

    def test_the_flag_appears_in_code_not_only_in_prose(self):
        """The original defect in one assertion: the name existed ONLY in a
        docstring. Require at least one os.environ read."""
        src = open(os.path.join(_REPO, "python", "tnd", "models", "deepseek.py")).read()
        self.assertIn('os.environ.get("TND_DISABLE_FUSED_MOE"', src)


if __name__ == "__main__":
    unittest.main()
