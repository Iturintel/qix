from __future__ import annotations

import importlib
import pathlib
import sys
import types

import pytest
import torch


_INTEGRATION_ROOT = (
    pathlib.Path(__file__).resolve().parents[1] / "integrations" / "vllm-tnd-decoder"
)
_MISSING = object()


@pytest.fixture
def decoder_modules(monkeypatch):
    module_names = (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.models",
        "vllm.model_executor.models.qwen2",
        "vllm_tnd_decoder",
        "vllm_tnd_decoder._ops",
        "vllm_tnd_decoder.model",
    )
    saved = {name: sys.modules.get(name, _MISSING) for name in module_names}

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


class _TensorMetadata:
    def __init__(self, *, dtype, shape, is_cuda=True, device="cuda:0", tag=""):
        self.dtype = dtype
        self.shape = shape
        self.is_cuda = is_cuda
        self.device = device
        self.tag = tag


class _Weight:
    def __init__(self, data):
        self.data = data


class _Projection(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = _Weight(weight)
        self.bias = None
        self.stock_calls = []

    def forward(self, x, *args, **kwargs):
        self.stock_calls.append((x, args, kwargs))
        return "stock"


class _Input:
    def __init__(self, *, dtype=torch.float16, shape=(1, 128), is_cuda=True):
        self.dtype = dtype
        self.shape = shape
        self.is_cuda = is_cuda
        self._numel = 1
        for d in shape:
            self._numel *= d

    def numel(self):
        return self._numel


def _engine(model_module):
    engine = object.__new__(model_module.TndInt8Qwen2ForCausalLM)
    engine._n_w4a16_marlin = 0
    engine._n_int8 = 0
    engine._n_stock = 0
    return engine


def _install_torch(monkeypatch, decoder_modules, tnd_ops, capability=(8, 0)):
    ops_module, model_module = decoder_modules
    fake_torch = types.SimpleNamespace(
        float16=torch.float16,
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        cuda=types.SimpleNamespace(
            # int8_w8a8_beneficial() checks is_available() BEFORE
            # get_device_capability() and returns True early when there is no
            # device ("leave the decision to the op probes"). Without this the
            # stub raised AttributeError; with it stubbed False the SM90 gate
            # under test would be short-circuited and never evaluated. Every
            # test here models a live CUDA device, so: True.
            is_available=lambda: True,
            get_device_capability=lambda _device: capability,
        ),
        ops=types.SimpleNamespace(tnd_paged=tnd_ops),
    )
    monkeypatch.setattr(ops_module, "torch", fake_torch)
    monkeypatch.setattr(model_module, "torch", fake_torch)
    return model_module


def test_fp16_eligible_weight_selects_marlin_and_decode_calls_op(
    monkeypatch, decoder_modules
):
    calls = []
    # register_buffer requires real tensors, so the mocked quantize returns them.
    packed = torch.zeros((256, 16), dtype=torch.int32)
    scales = torch.zeros((256, 1), dtype=torch.float16)

    def quantize(weight, group_size):
        calls.append(("quantize", group_size))
        return packed, scales

    def marlin(x, w_packed, scales_arg, weight_fp16, bias, group_size):
        # New op signature carries the original fp16 weight so the C++ op can
        # route M>1 to stock fp16 at::linear (no Python M-branch).
        calls.append(("marlin", weight_fp16, bias, group_size))
        return "marlin_out"

    tnd_ops = types.SimpleNamespace(
        w4a16_quantize=quantize,
        marlin_w4a16_linear=marlin,
    )
    model_module = _install_torch(monkeypatch, decoder_modules, tnd_ops)
    # Marlin is OPT-IN since the sm_90 substitution fix: `--accel` must never
    # arm it, so a test of the MARLIN path has to ask for it explicitly.
    monkeypatch.setattr(model_module, "_MARLIN_ENABLED", True)
    weight = _TensorMetadata(dtype=torch.float16, shape=(256, 128))
    projection = _Projection(weight)
    engine = _engine(model_module)

    assert decoder_modules[0].marlin_w4a16_eligible(weight) is True
    assert engine._tnd_wrap(projection) is True
    assert engine._n_w4a16_marlin == 1

    decode = _Input(shape=(1, 128))
    # vLLM parallel Linear contract: forward returns (output, output_bias).
    result = projection.forward(decode)
    assert result == ("marlin_out", None)
    assert calls[-1][0] == "marlin"
    assert calls[-1][1] is projection.weight   # weight_fp16 == the module's fp16 weight
    assert calls[-1][2] is None                # bias
    assert calls[-1][3] == 128                 # group_size
    assert projection.stock_calls == []


def test_load_time_eligibility_rejects_device_dtype_and_alignment(
    monkeypatch, decoder_modules
):
    tnd_ops = types.SimpleNamespace(
        w4a16_quantize=lambda *_args: None,
        marlin_w4a16_linear=lambda *_args: None,
    )
    _install_torch(monkeypatch, decoder_modules, tnd_ops)
    eligible = decoder_modules[0].marlin_w4a16_eligible

    assert eligible(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128), is_cuda=False)
    ) is False
    assert eligible(
        _TensorMetadata(dtype=torch.float16, shape=(256, 192))
    ) is False

    _install_torch(monkeypatch, decoder_modules, tnd_ops, capability=(7, 5))
    assert eligible(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128))
    ) is False


def test_bf16_weight_never_selects_marlin(monkeypatch, decoder_modules):
    def unexpected(*_args, **_kwargs):
        raise AssertionError("bf16 must not enter Marlin preparation or execution")

    tnd_ops = types.SimpleNamespace(
        w4a16_quantize=unexpected,
        marlin_w4a16_linear=unexpected,
    )
    model_module = _install_torch(monkeypatch, decoder_modules, tnd_ops)
    weight = _TensorMetadata(dtype=torch.bfloat16, shape=(256, 128))
    projection = _Projection(weight)
    engine = _engine(model_module)

    assert decoder_modules[0].marlin_w4a16_eligible(weight) is False
    assert engine._tnd_wrap(projection) is False
    assert engine._n_w4a16_marlin == 0
    assert projection.forward(_Input(dtype=torch.bfloat16)) == "stock"


def test_prefill_large_m_calls_op_with_fp16_weight_for_cxx_routing(
    monkeypatch, decoder_modules
):
    # M-routing moved entirely into the C++ op (M==1 -> decode_m1; M>1 -> stock
    # fp16 at::linear via weight_fp16). Python no longer branches on the
    # symbolic M (that would specialize the fullgraph capture), so the op is
    # ALWAYS invoked when eligible and MUST receive the original fp16 weight.
    marlin_calls = []
    packed = torch.zeros((256, 16), dtype=torch.int32)
    scales = torch.zeros((256, 1), dtype=torch.float16)

    def marlin(x, w_packed, scales_arg, weight_fp16, bias, group_size):
        marlin_calls.append((weight_fp16, bias, group_size))
        return "marlin_out"

    tnd_ops = types.SimpleNamespace(
        w4a16_quantize=lambda _weight, _group_size: (packed, scales),
        marlin_w4a16_linear=marlin,
    )
    model_module = _install_torch(monkeypatch, decoder_modules, tnd_ops)
    projection = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128))
    )
    # Marlin is OPT-IN since the sm_90 substitution fix: `--accel` must never
    # arm it, so a test of the MARLIN path has to ask for it explicitly.
    monkeypatch.setattr(model_module, "_MARLIN_ENABLED", True)
    engine = _engine(model_module)
    assert engine._tnd_wrap(projection) is True

    prefill = _Input(shape=(2, 65, 128))
    result = projection.forward(prefill, "sentinel", mode="prefill")
    # Op invoked (C++ routes M>1 to stock internally); Python does NOT fall back.
    # vLLM parallel Linear contract: (output, output_bias).
    assert result == ("marlin_out", None)
    assert len(marlin_calls) == 1
    assert marlin_calls[0][0] is projection.weight   # fp16 weight passed for routing
    assert projection.stock_calls == []


def test_missing_marlin_op_resolves_to_int8_then_stock(
    monkeypatch, decoder_modules
):
    # Bypass shape-aware routing gates so INT8 is always invoked regardless
    # of the mock's small shape. The test validates the fallback chain, not
    # the routing policy. Patch the module-level flag directly since it was
    # already read at import time.
    _, model_module = decoder_modules
    monkeypatch.setattr(model_module, "_QUANT_ALWAYS", True)
    int8_calls = []
    int8_ops = types.SimpleNamespace(
        int8_quantize_rows=lambda weight: (
            _TensorMetadata(dtype=torch.int8, shape=weight.shape),
            _TensorMetadata(dtype=torch.float32, shape=(weight.shape[0],)),
        ),
        int8_w8a8_linear=lambda *args: int8_calls.append(args) or "int8",
    )
    model_module = _install_torch(monkeypatch, decoder_modules, int8_ops)
    projection = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128))
    )
    engine = _engine(model_module)

    assert engine._tnd_wrap(projection) is True
    assert engine._n_w4a16_marlin == 0
    assert engine._n_int8 == 1
    assert projection.forward(_Input()) == ("int8", None)
    assert len(int8_calls) == 1

    empty_ops = types.SimpleNamespace()
    model_module = _install_torch(monkeypatch, decoder_modules, empty_ops)
    stock_projection = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128))
    )
    stock_engine = _engine(model_module)
    stock_engine.named_modules = lambda: (("model.mlp.down_proj", stock_projection),)

    assert stock_engine._tnd_rebind_linears() == 0
    assert stock_engine._n_stock == 1
    assert stock_projection.forward(_Input()) == "stock"


def _int8_only_ops():
    return types.SimpleNamespace(
        int8_quantize_rows=lambda weight: (
            _TensorMetadata(dtype=torch.int8, shape=weight.shape),
            _TensorMetadata(dtype=torch.float32, shape=(weight.shape[0],)),
        ),
        int8_w8a8_linear=lambda *args: "int8",
    )


def test_sm90_plus_declines_int8_wedge_and_env_override_restores_it(
    monkeypatch, decoder_modules
):
    """The SM90+ arch gate in `_ops.int8_w8a8_beneficial`, on the shipped path.

    b7245283 made the wedge decline itself on Hopper/Blackwell, where it loses
    to cuBLAS fp16 (-2.4% / -5.1% gen tok/s, +3.1% / +16.6% W/tok, runs
    30893681087 / 30890799909). The sglang mirror of that gate is covered by
    test_sglang_tnd_abi.py (`_refuses((9, 0))` plus its override); this vLLM
    one had NO test — and it is the path `debian/rules` actually ships. Its
    only contact with the suite was breaking
    test_missing_marlin_op_resolves_to_int8_then_stock on a `torch.cuda` stub
    that predated it.

    Note this is an ARCH gate, not an availability gate: the ops below are
    present and callable in both halves. Only the reported capability differs.
    """
    _, model_module = decoder_modules
    monkeypatch.setattr(model_module, "_QUANT_ALWAYS", True)
    monkeypatch.delenv("TND_VLLM_INT8_SM90PLUS", raising=False)

    # Hopper: op present, wedge declined, module left on stock fp16.
    model_module = _install_torch(
        monkeypatch, decoder_modules, _int8_only_ops(), capability=(9, 0)
    )
    hopper = _engine(model_module)
    projection = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128))
    )
    assert hopper._tnd_wrap(projection) is False
    assert hopper._n_int8 == 0
    assert projection.forward(_Input()) == "stock"

    # Same card, TND_VLLM_INT8_SM90PLUS=1: the wedge comes back.
    monkeypatch.setenv("TND_VLLM_INT8_SM90PLUS", "1")
    model_module = _install_torch(
        monkeypatch, decoder_modules, _int8_only_ops(), capability=(9, 0)
    )
    overridden = _engine(model_module)
    override_projection = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128))
    )
    assert overridden._tnd_wrap(override_projection) is True
    assert overridden._n_int8 == 1


def test_sm89_and_below_keep_the_int8_wedge(monkeypatch, decoder_modules):
    """The other side of the gate: Ada and Ampere still take the wedge.

    Pins the boundary at 90 so a future edit cannot widen the refusal into the
    cards where the wedge was measured to win.
    """
    _, model_module = decoder_modules
    monkeypatch.setattr(model_module, "_QUANT_ALWAYS", True)
    monkeypatch.delenv("TND_VLLM_INT8_SM90PLUS", raising=False)

    for capability in ((8, 0), (8, 9)):
        model_module = _install_torch(
            monkeypatch, decoder_modules, _int8_only_ops(), capability=capability
        )
        engine = _engine(model_module)
        projection = _Projection(
            _TensorMetadata(dtype=torch.float16, shape=(256, 128))
        )
        assert engine._tnd_wrap(projection) is True, capability
        assert engine._n_int8 == 1, capability


def test_rebind_counters_include_ineligible_and_wrap_failure_stock(
    monkeypatch, decoder_modules
):
    packed = torch.zeros((256, 16), dtype=torch.int32)

    def quantize(weight, _group_size):
        if weight.tag == "fail":
            raise RuntimeError("quantization failed")
        return packed, torch.zeros((256, 1), dtype=torch.float16)

    tnd_ops = types.SimpleNamespace(
        w4a16_quantize=quantize,
        marlin_w4a16_linear=lambda *_args: "marlin",
    )
    model_module = _install_torch(monkeypatch, decoder_modules, tnd_ops)
    accelerated = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128), tag="ok")
    )
    # Marlin is OPT-IN since the sm_90 substitution fix: `--accel` must never
    # arm it, so a test of the MARLIN path has to ask for it explicitly.
    monkeypatch.setattr(model_module, "_MARLIN_ENABLED", True)
    ineligible = _Projection(
        _TensorMetadata(dtype=torch.bfloat16, shape=(256, 128), tag="bf16")
    )
    wrap_failure = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128), tag="fail")
    )
    ignored = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128), tag="ignored")
    )
    engine = _engine(model_module)
    engine.named_modules = lambda: (
        ("layers.0.mlp.gate_up_proj", accelerated),
        ("layers.0.mlp.down_proj", ineligible),
        ("layers.1.mlp.down_proj", wrap_failure),
        ("layers.1.self_attn.q_proj", ignored),
    )

    assert engine._tnd_rebind_linears() == 1
    assert engine._n_w4a16_marlin == 1
    assert engine._n_int8 == 0
    assert engine._n_stock == 2


class _Fp8TensorMetadata(_TensorMetadata):
    """_TensorMetadata plus the view ops _tnd_quantize_fp8_weight exercises:
    ``.t()`` for the column-major CUTLASS operand and ``.reshape`` for the
    [1, N] scale view."""

    def t(self):
        return _Fp8TensorMetadata(
            dtype=self.dtype, shape=(self.shape[1], self.shape[0])
        )

    def reshape(self, *dims):
        shape = tuple(self.shape[0] if d == -1 else d for d in dims)
        return _Fp8TensorMetadata(dtype=self.dtype, shape=shape)


def _fp8_only_ops():
    return types.SimpleNamespace(
        fp8_quantize_rows=lambda weight: (
            _Fp8TensorMetadata(dtype=torch.float8_e4m3fn, shape=weight.shape),
            _Fp8TensorMetadata(dtype=torch.float32, shape=(weight.shape[0],)),
        ),
        fp8_w8a8_linear=lambda *args: "fp8",
    )


def test_sm90_placement_table_arms_fp8_on_gate_up_and_stock_on_down(
    monkeypatch, decoder_modules
):
    """The sm_90 placement rows: FP8 on gate_up_proj, STOCK on down_proj.

    The (90, ...) cells encode the measured Hopper placements: gate_up_proj
    (and dense_h_to_4h) take FP8, while down_proj (and dense_4h_to_h) stay on
    stock (a measured 0.72-1.02x loss), so `_tnd_wrap` must refuse to arm ANY
    kernel for them even when FP8 is requested and the fp8 ops are present.
    """
    _, model_module = decoder_modules
    monkeypatch.setattr(model_module, "_QUANT_ALWAYS", True)
    monkeypatch.setattr(model_module, "_FP8_WEIGHTS", True)
    monkeypatch.delenv("TND_VLLM_INT8_SM90PLUS", raising=False)

    model_module = _install_torch(
        monkeypatch, decoder_modules, _fp8_only_ops(), capability=(9, 0)
    )
    engine = _engine(model_module)
    engine._n_fp8 = 0  # _engine predates the FP8 counter

    gate_up = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128))
    )
    assert engine._tnd_wrap(gate_up, "gate_up_proj") is True
    assert engine._n_fp8 == 1

    down = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128))
    )
    assert engine._tnd_wrap(down, "down_proj") is False
    assert engine._n_fp8 == 1
    assert engine._n_int8 == 0
    assert down.forward(_Input()) == "stock"


def test_sm90_int8_sm90plus_override_bypasses_placement_table(
    monkeypatch, decoder_modules
):
    """TND_VLLM_INT8_SM90PLUS=1 returns "int8" for EVERY role, bypassing the
    placement table entirely -- even the sm_90 "stock" cell on down_proj."""
    _, model_module = decoder_modules
    monkeypatch.setattr(model_module, "_QUANT_ALWAYS", True)
    monkeypatch.setenv("TND_VLLM_INT8_SM90PLUS", "1")

    model_module = _install_torch(
        monkeypatch, decoder_modules, _int8_only_ops(), capability=(9, 0)
    )
    engine = _engine(model_module)
    down = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128))
    )
    assert engine._tnd_wrap(down, "down_proj") is True
    assert engine._n_int8 == 1


def test_sm80_placement_table_arms_int8_on_all_roles(
    monkeypatch, decoder_modules
):
    """The sm_80 placement rows are all "int8": the table must reproduce
    today's behavior on Ampere exactly -- no Ampere cell moves."""
    _, model_module = decoder_modules
    monkeypatch.setattr(model_module, "_QUANT_ALWAYS", True)
    monkeypatch.delenv("TND_VLLM_INT8_SM90PLUS", raising=False)

    model_module = _install_torch(
        monkeypatch, decoder_modules, _int8_only_ops(), capability=(8, 0)
    )
    engine = _engine(model_module)
    for role in ("gate_up_proj", "down_proj", "dense_h_to_4h", "dense_4h_to_h"):
        projection = _Projection(
            _TensorMetadata(dtype=torch.float16, shape=(256, 128))
        )
        assert engine._tnd_wrap(projection, role) is True, role
    assert engine._n_int8 == 4


def test_unknown_capability_falls_back_to_legacy_int8(
    monkeypatch, decoder_modules
):
    """gpu_cap_floor() == 0 (CUDA unavailable / capability unknown) selects
    the legacy behavior: `_placement_for_role` returns "int8" for any role,
    so the gpu_cap=None path reproduces today's behavior exactly."""
    ops_module, model_module = decoder_modules
    monkeypatch.setattr(model_module, "_QUANT_ALWAYS", True)
    monkeypatch.delenv("TND_VLLM_INT8_SM90PLUS", raising=False)

    model_module = _install_torch(
        monkeypatch, decoder_modules, _int8_only_ops(), capability=(8, 0)
    )
    # gpu_cap_floor() returns 0 when torch.cuda.is_available() is False.
    # ops_module.torch and model_module.torch are the same stub object.
    monkeypatch.setattr(ops_module.torch.cuda, "is_available", lambda: False)

    engine = _engine(model_module)
    projection = _Projection(
        _TensorMetadata(dtype=torch.float16, shape=(256, 128))
    )
    assert engine._tnd_wrap(projection, "down_proj") is True
    assert engine._n_int8 == 1

