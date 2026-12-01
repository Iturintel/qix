"""End-to-end verification for the ScaledGelu custom TensorRT plugin.

Builds a dummy TensorRT engine containing a single ScaledGelu plugin node
(y = gelu(scale * x)), runs a forward pass, and asserts the output against a
torch reference. Two execution paths are exercised:

  1. ``_tnd_trt_plugins.TrtPluginRunner`` on raw device pointers from torch CUDA
     tensors  -- the packaging / boundary layer (Option A).
  2. The ``tensorrt`` Python execution context directly  -- cross-check.

Requires a GPU box with ``tensorrt`` + ``torch`` installed; skips cleanly on any
host without them (the no-GPU dev / CI hosts included).

Build the plugin library first, e.g.::

    cmake -DTND_BUILD_TRT_PLUGINS=ON -DTND_HAS_CUDA=ON .. \\
        && make tnd_trt_plugins _tnd_trt_plugins
"""
import ctypes
import os
import sys
from pathlib import Path

import pytest

trt = pytest.importorskip("tensorrt")
torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

REPO_ROOT = Path(__file__).resolve().parents[2]
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


def _find_plugin_lib():
    env = os.environ.get("TND_TRT_PLUGINS_LIB")
    if env and Path(env).exists():
        return Path(env)
    for c in (
        REPO_ROOT / "build" / "plugins" / "libtnd_trt_plugins.so",
        REPO_ROOT / "build" / "libtnd_trt_plugins.so",
        Path("/usr/lib/x86_64-linux-gnu/libtnd_trt_plugins.so"),
        Path("/usr/lib/libtnd_trt_plugins.so"),
    ):
        if c.exists():
            return c
    return None


_PLUGIN_LIB = _find_plugin_lib()
if _PLUGIN_LIB is None:
    pytest.skip(
        "libtnd_trt_plugins.so not built (configure with -DTND_BUILD_TRT_PLUGINS=ON)",
        allow_module_level=True,
    )

# Load the plugin library into the process BEFORE touching the registry so the
# ScaledGelu creator self-registers (REGISTER_TENSORRT_PLUGIN static init) into
# the same process-global registry the tensorrt module reads.
ctypes.CDLL(str(_PLUGIN_LIB), mode=ctypes.RTLD_GLOBAL)
trt.init_libnvinfer_plugins(TRT_LOGGER, "")

# Optional pybind runner module. The tensorrt-direct tests run regardless; the
# runner test skips if the module is unavailable.
for _p in (REPO_ROOT / "build" / "plugins", REPO_ROOT / "build"):
    if _p.is_dir():
        sys.path.insert(0, str(_p))
try:
    import _tnd_trt_plugins as runner_mod
except Exception:  # noqa: BLE001
    runner_mod = None


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")


def _gelu_reference(x, scale):
    # Exact GELU: 0.5 * v * (1 + erf(v / sqrt(2))), with v = scale * x.
    v = scale * x
    return 0.5 * v * (1.0 + torch.erf(v / (2.0 ** 0.5)))


def _get_creator():
    creator = trt.get_plugin_registry().get_plugin_creator("ScaledGelu", "1", "")
    assert creator is not None, "ScaledGelu creator not registered"
    return creator


def _build_engine(scale, shape, torch_dtype):
    creator = _get_creator()
    field = trt.PluginField(
        "scale", np.array([scale], dtype=np.float32), trt.PluginFieldType.FLOAT32
    )
    pfc = trt.PluginFieldCollection([field])
    plugin = creator.create_plugin("scaled_gelu", pfc)
    assert plugin is not None

    builder = trt.Builder(TRT_LOGGER)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    if torch_dtype == torch.float16:
        trt_dtype = trt.float16
    elif torch_dtype == torch.bfloat16:
        trt_dtype = trt.bfloat16
    else:
        trt_dtype = trt.float32
    inp = network.add_input("x", trt_dtype, trt.Dims(list(shape)))
    layer = network.add_plugin_v2([inp], plugin)
    out = layer.get_output(0)
    out.name = "y"
    network.mark_output(out)

    config = builder.create_builder_config()
    if torch_dtype == torch.float16:
        config.set_flag(trt.BuilderFlag.FP16)
    elif torch_dtype == torch.bfloat16:
        config.set_flag(trt.BuilderFlag.BF16)
    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None, "engine build failed"
    return bytes(serialized)


def _run_via_trt(engine_bytes, x, shape):
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    ctx = engine.create_execution_context()
    y = torch.empty_like(x)
    ctx.set_input_shape("x", tuple(shape))
    ctx.set_tensor_address("x", x.data_ptr())
    ctx.set_tensor_address("y", y.data_ptr())
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return y


@pytest.mark.skipif(runner_mod is None, reason="_tnd_trt_plugins module not built")
def test_runner_path_fp32():
    _require_cuda()
    scale, shape = 2.0, (4, 16)
    engine = _build_engine(scale, shape, torch.float32)
    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    runner = runner_mod.TrtPluginRunner()
    runner.load_engine_bytes(engine)
    runner.run(
        x.data_ptr(),
        y.data_ptr(),
        list(x.shape),
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.synchronize()
    ref = _gelu_reference(x, scale)
    assert torch.allclose(y, ref, rtol=1e-4, atol=1e-4)


def test_tensorrt_direct_fp32():
    _require_cuda()
    scale, shape = 2.0, (4, 16)
    engine = _build_engine(scale, shape, torch.float32)
    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    y = _run_via_trt(engine, x, shape)
    ref = _gelu_reference(x, scale)
    assert torch.allclose(y, ref, rtol=1e-4, atol=1e-4)


def test_fp16_path():
    _require_cuda()
    scale, shape = 1.5, (8, 32)
    engine = _build_engine(scale, shape, torch.float16)
    x = torch.randn(shape, device="cuda", dtype=torch.float16)
    y = _run_via_trt(engine, x, shape)
    ref = _gelu_reference(x.float(), scale)
    assert torch.allclose(y.float(), ref, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(
    not hasattr(trt, "bfloat16"), reason="TensorRT build lacks bfloat16 support"
)
def test_bf16_path():
    _require_cuda()
    scale, shape = 1.5, (8, 32)
    engine = _build_engine(scale, shape, torch.bfloat16)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    y = _run_via_trt(engine, x, shape)
    ref = _gelu_reference(x.float(), scale)
    # bf16 carries ~8 mantissa bits, so tolerances are looser than fp16.
    assert torch.allclose(y.float(), ref, rtol=3e-2, atol=2e-2)

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
