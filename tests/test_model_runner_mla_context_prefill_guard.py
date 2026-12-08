"""The chunk-safety guard stands down when MLA's paged prefill arm is planned.

`_forward_impl` refuses a prefill row with cached context (kv_len > q_len) when
the FlashInfer paged-prefill runner is not active, because the fallback arms
attend only the step's own tokens. For MLA models (DeepSeek-V2/V3, GLM-5.2) the
same step plans the MLA prefill wrapper exactly when such a row exists, and the
DeepSeek layer then takes its paged arm, which reads the latent cache. The guard
did not look at that plan, so GLM-5.2-FP8 with chunked prefill raised
"chunked/context prefill rows require the FlashInfer paged-prefill backend"
(benchmark harness run 1790216208, 2026-09-24) although its attention was correct.
"""
import ast
import pathlib
import types
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


def context_prefill_is_attended(model, kv_cache):
    # Imported per call so a missing helper fails the test instead of skipping it.
    from tnd.model_runner import context_prefill_is_attended as helper
    return helper(model, kv_cache)


def _cache(plan_valid):
    if plan_valid is None:
        return types.SimpleNamespace()
    runner = types.SimpleNamespace(prefill_plan_valid=lambda: plan_valid)
    return types.SimpleNamespace(_mla_runner=runner)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class ContextPrefillIsAttendedTest(unittest.TestCase):
    def test_a_planned_mla_prefill_attends_context_rows(self):
        self.assertTrue(context_prefill_is_attended(object(), _cache(True)))

    def test_an_unplanned_mla_prefill_does_not(self):
        self.assertFalse(context_prefill_is_attended(object(), _cache(False)))

    def test_no_mla_runner_does_not(self):
        self.assertFalse(context_prefill_is_attended(object(), _cache(None)))

    def test_a_model_that_attends_its_own_context_rows_still_does(self):
        model = types.SimpleNamespace(handles_context_prefill=True)
        self.assertTrue(context_prefill_is_attended(model, _cache(None)))


class TheGuardAsksTheHelperTest(unittest.TestCase):
    """The raise in `_forward_impl` sits under a condition that calls
    `context_prefill_is_attended(self.model, self.kv_cache)`."""

    def test_the_raising_branch_is_gated_by_the_helper(self):
        src = (REPO / "python" / "tnd" / "model_runner.py").read_text()
        tree = ast.parse(src)
        gated = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            raises = any(
                isinstance(n, ast.Raise) and "chunked/context prefill rows" in ast.unparse(n)
                for n in ast.walk(node))
            calls = any(
                isinstance(n, ast.Call) and getattr(n.func, "id", None) == "context_prefill_is_attended"
                for n in ast.walk(node.test))
            gated = gated or (raises and calls)
        self.assertTrue(gated, "the chunk-safety raise is not gated by context_prefill_is_attended")


if __name__ == "__main__":
    unittest.main()
