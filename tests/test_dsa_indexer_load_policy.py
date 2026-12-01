"""An indexer that ATTENTION SELECTS WITH cannot be gated on an opt-in env var.

THE DEFECT. `model_loader.py` had one setting for two different situations:

    if hasattr(model, "_load_dsa_indexer") and os.environ.get("TND_ENABLE_DSA") == "1":
        model._load_dsa_indexer(shard)

For GLM-5.2 (`glm_moe_dsa`) that is correct. Its DSA indexer is unimplemented in
TND, attention runs full over the MLA cache, and the checkpoint's indexer tensors
are a deliberate skip -- loading them is opt-in and skipping them changes nothing.

For DeepSeek-V4 it is wrong. CSA attends only the compressed blocks the lightning
indexer selects, on every layer whose `compress_ratios` entry is 4 -- 30 of
V4-Pro's 61 layers. With `TND_ENABLE_DSA` unset the weights never load,
`indexer_w`/`indexer_b` stay None, and attention selects against uninitialised
state: fluent nonsense, no error. That is precisely the failure class
`models/deepseek_v4.py` was written to prevent, reintroduced one layer down.

THE FIX reads the policy from the CONFIG, not the environment:

    required -- attention selects with it. Load unconditionally, and FAIL if the
                checkpoint yielded none, the way `shard_tensor` refuses a shape
                mismatch instead of leaving a random parameter behind.
    optional -- tensors exist, attention ignores them. Keep the opt-in.

Both loaders also now RETURN A COUNT. They returned None, so a caller that needs
the indexer could not tell "loaded" from "not in this shard" -- and on a sharded
checkpoint the second is the normal case for all but one shard.

Static + unit; no GPU, no checkpoint.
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


def _v4(ratios=None, topk=1024, arch="DeepseekV4ForCausalLM"):
    """V4-Pro's real shape: 61 layers, ratios alternating 4/128 with a 0."""
    if ratios is None:
        ratios = [128, 128] + [4, 128] * 29 + [0]
    return types.SimpleNamespace(
        model_type="deepseek_v4", architectures=[arch],
        index_topk=topk, compress_ratios=ratios)


def _glm():
    """GLM-5.2: indexer tensors present, attention ignores them."""
    return types.SimpleNamespace(
        model_type="glm_moe_dsa", architectures=["GlmMoeDsaForCausalLM"])


class PolicyTest(unittest.TestCase):

    def test_v4_that_selects_is_required(self):
        from tnd.model_loader import _dsa_indexer_policy
        self.assertEqual("required", _dsa_indexer_policy(_v4()))

    def test_glm_stays_optional(self):
        """THE REGRESSION RISK. GLM-5.2 must behave exactly as before."""
        from tnd.model_loader import _dsa_indexer_policy
        self.assertEqual("optional", _dsa_indexer_policy(_glm()))

    def test_v4_without_index_topk_is_not_required(self):
        """Same discipline as the capability gate: a field matters only when the
        checkpoint asks for the feature."""
        from tnd.model_loader import _dsa_indexer_policy
        self.assertEqual("optional", _dsa_indexer_policy(_v4(topk=None)))

    def test_v4_with_no_ratio_4_layer_is_not_required(self):
        """index_topk alone is not selection: CSA lives on ratio-4 layers. A
        config that is all-HCA (128) selects nothing."""
        from tnd.model_loader import _dsa_indexer_policy
        self.assertEqual("optional", _dsa_indexer_policy(_v4(ratios=[128] * 61)))

    def test_an_unknown_architecture_is_optional_not_required(self):
        """Fail-safe direction: a new model must not become unloadable because
        this policy guessed 'required'."""
        from tnd.model_loader import _dsa_indexer_policy
        self.assertEqual("optional", _dsa_indexer_policy(
            types.SimpleNamespace(model_type="llama", architectures=["LlamaForCausalLM"])))


class RequiredFailsClosedTest(unittest.TestCase):

    def test_zero_loaded_raises_for_a_selecting_architecture(self):
        from tnd.model_loader import _assert_dsa_indexer_loaded
        with self.assertRaises(RuntimeError) as cm:
            _assert_dsa_indexer_loaded(object(), _v4(), 0)
        msg = str(cm.exception)
        self.assertIn("indexer", msg)
        self.assertIn("uninitialised", msg)

    def test_the_error_says_why_the_env_var_is_not_consulted(self):
        """The next reader's first instinct will be "just set TND_ENABLE_DSA".
        The message has to close that door, because doing so is the defect."""
        from tnd.model_loader import _assert_dsa_indexer_loaded
        with self.assertRaises(RuntimeError) as cm:
            _assert_dsa_indexer_loaded(object(), _v4(), 0)
        self.assertIn("TND_ENABLE_DSA", str(cm.exception))

    def test_a_nonzero_count_passes(self):
        from tnd.model_loader import _assert_dsa_indexer_loaded
        _assert_dsa_indexer_loaded(object(), _v4(), 122)      # 61 layers x 2

    def test_zero_loaded_is_fine_when_optional(self):
        """GLM-5.2 with the opt-in unset loads nothing and must NOT raise."""
        from tnd.model_loader import _assert_dsa_indexer_loaded
        _assert_dsa_indexer_loaded(object(), _glm(), 0)


class TheOptInStillGatesTheOptionalCaseTest(unittest.TestCase):

    class _Model:
        def __init__(self):
            self.calls = 0
        def _load_dsa_indexer(self, weights, prefix="model."):
            self.calls += 1
            return 2

    def test_optional_skips_without_the_env_var(self):
        from tnd.model_loader import _load_dsa_indexer_for
        m = self._Model()
        old = os.environ.pop("TND_ENABLE_DSA", None)
        try:
            self.assertEqual(0, _load_dsa_indexer_for(m, {}, _glm(), "x"))
            self.assertEqual(0, m.calls, "must not even call the loader")
        finally:
            if old is not None:
                os.environ["TND_ENABLE_DSA"] = old

    def test_optional_loads_with_the_env_var(self):
        from tnd.model_loader import _load_dsa_indexer_for
        m = self._Model()
        os.environ["TND_ENABLE_DSA"] = "1"
        try:
            self.assertEqual(2, _load_dsa_indexer_for(m, {}, _glm(), "x"))
        finally:
            os.environ.pop("TND_ENABLE_DSA", None)

    def test_required_loads_WITHOUT_the_env_var(self):
        """THE FIX, in one assertion. This returned 0 before."""
        from tnd.model_loader import _load_dsa_indexer_for
        m = self._Model()
        old = os.environ.pop("TND_ENABLE_DSA", None)
        try:
            self.assertEqual(2, _load_dsa_indexer_for(m, {}, _v4(), "x"))
            self.assertEqual(1, m.calls)
        finally:
            if old is not None:
                os.environ["TND_ENABLE_DSA"] = old

    def test_a_model_without_the_hook_is_skipped(self):
        from tnd.model_loader import _load_dsa_indexer_for
        self.assertEqual(0, _load_dsa_indexer_for(object(), {}, _v4(), "x"))


class LoadersReportACountTest(unittest.TestCase):
    """Returning None is what made 'required' unverifiable."""

    def test_the_per_layer_loader_returns_a_count(self):
        import torch
        from tnd.models.deepseek import DeepSeekMLA
        class _S:
            indexer_w = indexer_b = None
        s = _S()
        w = {"p.indexer.weight": torch.zeros(4, 4), "p.indexer.bias": torch.zeros(4)}
        if not torch.cuda.is_available():
            self.skipTest("loader moves tensors to cuda")
        self.assertEqual(2, DeepSeekMLA._load_dsa_indexer(s, w, prefix="p."))

    def test_the_signature_is_annotated_int_not_none(self):
        """Static twin of the above, so the contract is checked without a GPU."""
        src = open(os.path.join(_REPO, "python", "tnd", "models", "deepseek.py")).read()
        self.assertIn("def _load_dsa_indexer(self, weights: dict[str, torch.Tensor], "
                      "prefix: str = \"\") -> int:", src)
        self.assertNotIn("prefix: str = \"model.\",\n    ) -> None:", src)


def _code_without_docstrings(path: str) -> str:
    """Source with every docstring removed.

    Necessary, not fastidious: `_dsa_indexer_policy`'s docstring QUOTES the
    defective line verbatim so the next reader knows what was wrong. A plain
    substring search finds that quotation and reports the defect as still
    present -- the test would fail on a correct file, and pass on a file that
    merely deleted the explanation.
    """
    import ast
    tree = ast.parse(open(path).read())
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            d = ast.get_docstring(node, clean=False)
            if d:
                docs.add(d)
    src = open(path).read()
    for d in docs:
        src = src.replace(d, "")
    return src


class TheOldPatternIsGoneTest(unittest.TestCase):

    LOADER = os.path.join(_REPO, "python", "tnd", "model_loader.py")

    def test_no_load_site_gates_the_indexer_on_the_env_var_directly(self):
        """The defect's exact shape: the env check and the loader call in one
        condition. That is what made a mandatory indexer optional."""
        code = _code_without_docstrings(self.LOADER)
        offenders = [l.strip() for l in code.split("\n")
                     if "TND_ENABLE_DSA" in l and "_load_dsa_indexer" in l]
        self.assertEqual([], offenders,
                         "the env var must not gate the loader call directly; "
                         "policy decides, and it reads the config")

    def test_every_load_path_asserts(self):
        """THREE paths: sharded safetensors, single-file safetensors, and
        `_load_via_hf`. The third was missed on the first pass of this fix --
        one exempt path is a silently-wrong model, so the count is pinned."""
        code = _code_without_docstrings(self.LOADER)
        calls = [l for l in code.split("\n")
                 if "_assert_dsa_indexer_loaded(" in l and not l.lstrip().startswith("def ")]
        self.assertEqual(3, len(calls),
                         f"expected 3 call sites (sharded, single-file, hf), got {calls}")


if __name__ == "__main__":
    unittest.main()
