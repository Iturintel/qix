"""MLA latent-KV sizing dtype — the fp8 fallback must precede the AUTO sizer.

Regression cover for the GLM-5.2-FP8 boot OOM observed on the shipped deb
(run-35269358627): under ``kv_cache_dtype='fp8_e4m3fn'``
``BaseModelRunner.__init__`` priced the KV pool at 1 B/elem (fp8) and then
built ``MLAPagedKVCache`` in ``model_dtype`` (2 B/elem) — an exact 2x
over-allocation that died in ``kv_cache.py``'s ``torch.zeros``. The
fp8 -> ``model_dtype`` fallback for ``kv_lora_rank > 0`` is now decided BEFORE
``_resolve_num_gpu_blocks``, so the sizer prices the pool with the dtype the
latent cache really allocates. The GQA arm must be untouched: fp8 KV there is
real (1 B/elem storage) and keeps its fp8 sizing.

CPU-only, no weights, no CUDA: ``load_model`` is stubbed to a one-parameter
bf16 module and the block sizer is stubbed to a 4-block pool, so each case
allocates a few hundred KiB of host memory. Torch-requiring -> system
``python3``.

Run: ``python3 -m pytest tests/test_mla_kv_sizing_dtype.py -v``
"""
from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace

import pytest

_HERE = os.path.dirname(__file__)
_PYTHON_DIR = os.path.join(_HERE, "..", "python")
_BUILD_DIR = os.environ.get("TND_BUILD_DIR", os.path.join(_HERE, "..", "build"))
sys.path.insert(0, _PYTHON_DIR)
if os.path.isdir(_BUILD_DIR):
    sys.path.insert(0, _BUILD_DIR)

torch = pytest.importorskip("torch")

if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip(
        "kv_cache_dtype='fp8_e4m3fn' requires torch with float8_e4m3fn",
        allow_module_level=True,
    )

from tnd import model_runner_base  # noqa: E402
from tnd.model_runner_base import BaseModelRunner  # noqa: E402

# Substring of the runner's fallback warning — the hoisted block's log line.
_FALLBACK = "not supported for MLA latent"


class _StubModel:
    """Stand-in for a loaded HF model.

    ``parameters()`` is the only surface ``__init__`` touches before the cache
    build (``model_dtype = next(self.model.parameters()).dtype``). Deliberately
    carries no ``tp`` attribute (the rank-local TP sizing shim stays off) and no
    ``kv_bytes_per_block`` (the model does not own its arenas, so the dtype
    formula — the thing under test — is what drives the sizer).
    """

    def __init__(self, dtype):
        self._p = torch.zeros(1, dtype=dtype)

    def parameters(self):
        yield self._p


def _cfg(kv_lora_rank: int):
    """DeepSeek/GLM-shaped config; ``kv_lora_rank=0`` is the GQA control.

    No ``compress_ratios`` and no ``_name_or_path``, so ``v4_ratios_sliced``
    returns None and the V4 arm never fires.
    """
    return SimpleNamespace(
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=64,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        hidden_size=256,
    )


@pytest.fixture
def runner_rig(monkeypatch, caplog):
    """Stub the loader + the block sizer; hand back a builder and the capture.

    ``sized`` records one entry per ``_resolve_num_gpu_blocks`` call:
    ``(dtype, fallback_already_logged)``. The second field is what proves the
    HOIST rather than just the resolved value — the warning (and therefore the
    dtype decision) must already have happened when the sizer runs.
    """
    monkeypatch.delenv("TND_TP_WORLD_SIZE", raising=False)
    monkeypatch.delenv("TND_TP_RANK", raising=False)

    sized: list = []

    def _resolve(self, **kwargs):
        warned = any(_FALLBACK in r.getMessage() for r in caplog.records)
        sized.append((kwargs["dtype"], warned))
        return 4  # tiny pool: the caches below are host-side toys

    monkeypatch.setattr(BaseModelRunner, "_resolve_num_gpu_blocks", _resolve)

    def build(config):
        monkeypatch.setattr(
            model_runner_base, "load_model",
            lambda *a, **kw: (_StubModel(torch.bfloat16), config),
        )
        with caplog.at_level(logging.WARNING, logger="tnd.model_runner_base"):
            return BaseModelRunner(
                "stub/model",
                device="cpu",
                block_size=16,
                kv_cache_dtype="fp8_e4m3fn",
            )

    return build, sized


def test_mla_latent_pool_is_priced_at_model_dtype(runner_rig, caplog):
    """kv_lora_rank>0 + fp8 request: sizer and cache must agree on bf16."""
    build, sized = runner_rig
    runner = build(_cfg(kv_lora_rank=512))

    assert len(sized) == 1
    dtype, warned_before_sizing = sized[0]
    # Pre-fix this captured torch.float8_e4m3fn (1 B/elem) while the cache
    # below allocated bf16 (2 B/elem) — the 2x over-allocation.
    assert dtype is torch.bfloat16
    assert warned_before_sizing, (
        "the fp8 -> model_dtype fallback must be decided BEFORE "
        "_resolve_num_gpu_blocks, else the latent pool is priced at 1 B/elem"
    )

    # What was allocated matches what was priced.
    assert runner.kv_cache.cache.dtype is torch.bfloat16
    assert runner.kv_cache.latent_dim == 512 + 64
    assert runner.num_gpu_blocks == 4

    fallback = [r for r in caplog.records if _FALLBACK in r.getMessage()]
    assert len(fallback) == 1
    assert "torch.bfloat16" in fallback[0].getMessage()


def test_gqa_fp8_sizing_and_allocation_stay_fp8(runner_rig, caplog):
    """The control: no latent head means fp8 KV is real — 1 B/elem both ways.

    Guards against an over-broad hoist that would silently double every GQA
    fp8 pool's per-block price and halve its capacity.
    """
    build, sized = runner_rig
    runner = build(_cfg(kv_lora_rank=0))

    assert len(sized) == 1
    dtype, _ = sized[0]
    assert dtype is torch.float8_e4m3fn
    assert runner.kv_cache.cache.dtype is torch.float8_e4m3fn
    assert not [r for r in caplog.records if _FALLBACK in r.getMessage()]
