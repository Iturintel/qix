from __future__ import annotations

import importlib
import os
import pathlib
import sys
import types

import pytest


_INTEGRATION_ROOT = (
    pathlib.Path(__file__).resolve().parents[1] / "integrations" / "vllm-tnd-decoder"
)
_MISSING = object()


@pytest.fixture
def decoder_modules(monkeypatch):
    module_names = (
        "torch",
        "torch.nn",
        "vllm",
        "vllm._C",
        "vllm._custom_ops",
        "vllm.model_executor",
        "vllm.model_executor.models",
        "vllm.model_executor.models.qwen2",
        "vllm_tnd_decoder",
        "vllm_tnd_decoder._ops",
        "vllm_tnd_decoder.model",
    )
    saved = {name: sys.modules.get(name, _MISSING) for name in module_names}

    torch_mod = types.ModuleType("torch")
    torch_mod.float16 = "float16"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.int8 = "int8"
    torch_mod.int32 = "int32"
    torch_mod.uint8 = "uint8"
    torch_mod.float32 = "float32"
    torch_mod.float8_e4m3fn = "float8_e4m3fn"
    torch_mod.float8_e5m2 = "float8_e5m2"
    torch_mod.ops = types.SimpleNamespace()
    torch_mod.library = types.SimpleNamespace(register_fake=None)
    torch_mod.cuda = types.SimpleNamespace(get_device_capability=lambda: (8, 0))
    torch_mod.is_tensor = lambda obj: False
    sys.modules["torch"] = torch_mod

    torch_nn = types.ModuleType("torch.nn")
    torch_nn.Module = type("Module", (), {})
    torch_nn.Linear = type("Linear", (), {})
    sys.modules["torch.nn"] = torch_nn
    torch_mod.nn = torch_nn

    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    model_executor = types.ModuleType("vllm.model_executor")
    model_executor.__path__ = []
    models = types.ModuleType("vllm.model_executor.models")
    models.__path__ = []
    qwen2 = types.ModuleType("vllm.model_executor.models.qwen2")

    class Qwen2ForCausalLM:
        pass

    qwen2.Qwen2ForCausalLM = Qwen2ForCausalLM
    sys.modules["vllm"] = vllm
    sys.modules["vllm.model_executor"] = model_executor
    sys.modules["vllm.model_executor.models"] = models
    sys.modules["vllm.model_executor.models.qwen2"] = qwen2
    # Ensure these are absent unless a test explicitly injects them.
    sys.modules.pop("vllm._C", None)
    sys.modules.pop("vllm._custom_ops", None)
    for name in (
        "vllm_tnd_decoder",
        "vllm_tnd_decoder._ops",
        "vllm_tnd_decoder.model",
    ):
        sys.modules.pop(name, None)

    monkeypatch.syspath_prepend(str(_INTEGRATION_ROOT))
    try:
        ops_module = importlib.import_module("vllm_tnd_decoder._ops")
        model_module = importlib.import_module("vllm_tnd_decoder.model")
        yield ops_module, model_module
    finally:
        for name, previous in saved.items():
            if previous is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


class TestQuantShapeEligible:
    def test_small_n_k_is_ineligible(self, monkeypatch, decoder_modules):
        _, model_module = decoder_modules
        monkeypatch.setattr(model_module, "_QUANT_ALWAYS", False)
        monkeypatch.setattr(model_module, "_QUANT_MIN_DIM", 8192)
        assert model_module._quant_shape_eligible(100, 100) is False

    def test_n_at_threshold_is_eligible(self, monkeypatch, decoder_modules):
        _, model_module = decoder_modules
        monkeypatch.setattr(model_module, "_QUANT_ALWAYS", False)
        monkeypatch.setattr(model_module, "_QUANT_MIN_DIM", 8192)
        assert model_module._quant_shape_eligible(8192, 100) is True

    def test_k_above_threshold_is_eligible(self, monkeypatch, decoder_modules):
        _, model_module = decoder_modules
        monkeypatch.setattr(model_module, "_QUANT_ALWAYS", False)
        monkeypatch.setattr(model_module, "_QUANT_MIN_DIM", 8192)
        assert model_module._quant_shape_eligible(100, 9000) is True

    def test_quant_always_overrides_threshold(self, monkeypatch, decoder_modules):
        _, model_module = decoder_modules
        monkeypatch.setattr(model_module, "_QUANT_ALWAYS", True)
        monkeypatch.setattr(model_module, "_QUANT_MIN_DIM", 8192)
        assert model_module._quant_shape_eligible(1, 1) is True


class TestQuantMEligible:
    def test_small_m_is_ineligible(self, monkeypatch, decoder_modules):
        _, model_module = decoder_modules
        monkeypatch.setattr(model_module, "_QUANT_ALWAYS", False)
        monkeypatch.setattr(model_module, "_QUANT_MIN_M", 512)
        assert model_module._quant_m_eligible(1) is False

    def test_m_at_threshold_is_eligible(self, monkeypatch, decoder_modules):
        _, model_module = decoder_modules
        monkeypatch.setattr(model_module, "_QUANT_ALWAYS", False)
        monkeypatch.setattr(model_module, "_QUANT_MIN_M", 512)
        assert model_module._quant_m_eligible(512) is True

    def test_m_above_threshold_is_eligible(self, monkeypatch, decoder_modules):
        _, model_module = decoder_modules
        monkeypatch.setattr(model_module, "_QUANT_ALWAYS", False)
        monkeypatch.setattr(model_module, "_QUANT_MIN_M", 512)
        assert model_module._quant_m_eligible(1000) is True

    def test_quant_always_overrides_m_threshold(self, monkeypatch, decoder_modules):
        _, model_module = decoder_modules
        monkeypatch.setattr(model_module, "_QUANT_ALWAYS", True)
        monkeypatch.setattr(model_module, "_QUANT_MIN_M", 512)
        assert model_module._quant_m_eligible(1) is True


class TestResolveVllmOps:
    def test_prefers_custom_ops(self, monkeypatch, decoder_modules):
        custom_ops = types.ModuleType("vllm._custom_ops")
        custom_ops.ops = types.SimpleNamespace(cutlass_scaled_mm="custom_scaled_mm")
        c_ops = types.ModuleType("vllm._C")
        c_ops.ops = types.SimpleNamespace(cutlass_scaled_mm="c_scaled_mm")
        sys.modules["vllm._custom_ops"] = custom_ops
        sys.modules["vllm._C"] = c_ops

        _, model_module = decoder_modules
        resolved = model_module._resolve_vllm_ops()
        assert resolved is custom_ops.ops
        assert resolved.cutlass_scaled_mm == "custom_scaled_mm"

    def test_falls_back_to_c_ops(self, monkeypatch, decoder_modules):
        c_ops = types.ModuleType("vllm._C")
        c_ops.ops = types.SimpleNamespace(cutlass_scaled_mm="c_scaled_mm")
        sys.modules["vllm._C"] = c_ops
        sys.modules.pop("vllm._custom_ops", None)

        _, model_module = decoder_modules
        resolved = model_module._resolve_vllm_ops()
        assert resolved is c_ops.ops
        assert resolved.cutlass_scaled_mm == "c_scaled_mm"

    def test_returns_c_module_when_no_ops_attr(self, monkeypatch, decoder_modules):
        c_mod = types.ModuleType("vllm._C")
        c_mod.cutlass_scaled_mm = "c_mod_scaled_mm"
        sys.modules["vllm._C"] = c_mod
        sys.modules.pop("vllm._custom_ops", None)

        _, model_module = decoder_modules
        resolved = model_module._resolve_vllm_ops()
        assert resolved is c_mod
        assert resolved.cutlass_scaled_mm == "c_mod_scaled_mm"

    def test_returns_none_when_ops_unavailable(self, monkeypatch, decoder_modules):
        sys.modules.pop("vllm._custom_ops", None)
        sys.modules.pop("vllm._C", None)

        _, model_module = decoder_modules
        assert model_module._resolve_vllm_ops() is None

    def test_returns_none_for_failed_import(self, monkeypatch, decoder_modules):
        def _always_fail(*_args, **_kwargs):
            raise ImportError("simulated missing compiled extension")

        monkeypatch.setattr(importlib, "import_module", _always_fail)
        _, model_module = decoder_modules
        assert model_module._resolve_vllm_ops() is None
