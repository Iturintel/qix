"""Qwen3.6 (head_dim 256, page 16) gets the FlashInfer paged-prefill runner.

`model_runner_base` attaches the runner only when `(head_dim, block_size)` is in
`FLASHINFER_SUPPORTED`. Without it `serve` drops chunked prefill to UNCHUNKED and the
mixed-route pricer refuses chunked rows. CPU only: no CUDA, no FlashInfer.
"""
import importlib
import os
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def _supported():
    with mock.patch.dict(os.environ, {"TND_DISABLE_FLASHINFER": "0"}):
        import tnd.flashinfer_attention as fa
        return importlib.reload(fa).FLASHINFER_SUPPORTED


def test_qwen36_head_config_selects_the_paged_prefill_runner():
    supported = _supported()
    assert (256, 16) in supported
    # The two shapes served before stay served.
    assert {(128, 16), (64, 16)} <= supported


def test_unsupported_shapes_stay_refused_and_serve_keeps_the_chunk_budget_only_with_a_runner():
    from tnd.serve import _resolve_paged_prefill_dependents as resolve
    supported = _supported()
    for shape in [(192, 16), (96, 16), (256, 32), (512, 16)]:
        assert shape not in supported

    kw = dict(chunk_budget=512, explicit_chunk_budget=False,
              prefix_caching=True, explicit_prefix_caching=False)
    budget, prefix, warns = resolve(has_paged_prefill=(256, 16) in supported, **kw)
    assert (budget, prefix, warns) == (512, True, [])
    budget, prefix, warns = resolve(has_paged_prefill=(192, 16) in supported, **kw)
    assert budget == 0 and prefix is False
    assert any("UNCHUNKED" in w for w in warns)
