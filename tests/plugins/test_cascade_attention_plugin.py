"""End-to-end parity for the CascadeAttention custom TensorRT plugin.

Builds a dummy TensorRT engine wrapping the CascadeAttention plugin (7 inputs,
1 output — schema in ``plugins/cascade_attention_plugin.h``), runs it against
random paged K/V state on a GPU, and asserts the output matches the eager
reference op ``torch.ops.tnd_paged.paged_attention_cascade`` (already shipped
in ``libtnd_paged_cuda.so``; the plugin re-uses the same underlying kernel
family compiled independently into ``libtnd_trt_plugins.so``).

Requires a GPU box with ``tensorrt`` + ``torch`` + the built plugin lib +
``libtnd_paged_cuda.so`` available. Skips cleanly otherwise (no-GPU dev / CI).

Build both libs first::

    cmake -DTND_BUILD_TRT_PLUGINS=ON -DTND_HAS_CUDA=ON -DTND_FORCE_CUDA=ON .. \\
        && make tnd_trt_plugins _paged_core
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
        "libtnd_trt_plugins.so not built "
        "(configure with -DTND_BUILD_TRT_PLUGINS=ON)",
        allow_module_level=True,
    )

# Load the plugin lib so REGISTER_TENSORRT_PLUGIN(CascadeAttentionCreator)
# runs its static init and lands in the same process-global registry the
# tensorrt module reads.
ctypes.CDLL(str(_PLUGIN_LIB), mode=ctypes.RTLD_GLOBAL)
trt.init_libnvinfer_plugins(TRT_LOGGER, "")

# Try to load the tnd Python package (which registers the eager reference op).
# The parity test needs `torch.ops.tnd_paged.paged_attention_cascade`.
for _p in (REPO_ROOT / "build", REPO_ROOT / "build" / "tnd"):
    if _p.is_dir():
        sys.path.insert(0, str(_p))
try:
    import tnd  # noqa: F401 — imports libtnd_paged_cuda + registers ops
except Exception:  # noqa: BLE001
    tnd = None


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")


def _require_reference_op():
    if tnd is None:
        pytest.skip("tnd package not importable — build _paged_core first")
    if not hasattr(torch.ops.tnd_paged, "paged_attention_cascade"):
        pytest.skip("torch.ops.tnd_paged.paged_attention_cascade not registered")


def _get_creator():
    creator = trt.get_plugin_registry().get_plugin_creator(
        "CascadeAttention", "1", "")
    assert creator is not None, "CascadeAttention creator not registered"
    return creator


def _build_engine(
    max_cascade_blocks,
    scale,
    q_shape,          # [num_seqs, num_heads, head_size]
    kv_shape,         # [num_blocks, num_kv_heads, block_size, head_size]
    bt_shape,         # [num_seqs, max_blocks_per_seq]
    common_bt_shape,  # [>= max_cascade_blocks]
    torch_dtype,
):
    creator = _get_creator()
    pfc = trt.PluginFieldCollection([
        trt.PluginField(
            "max_cascade_blocks",
            np.array([max_cascade_blocks], dtype=np.int32),
            trt.PluginFieldType.INT32),
        trt.PluginField(
            "block_size",
            np.array([kv_shape[2]], dtype=np.int32),
            trt.PluginFieldType.INT32),
        trt.PluginField(
            "partition_size",
            np.array([512], dtype=np.int32),
            trt.PluginFieldType.INT32),
        trt.PluginField(
            "scale", np.array([scale], dtype=np.float32),
            trt.PluginFieldType.FLOAT32),
    ])
    plugin = creator.create_plugin("cascade_attention", pfc)
    assert plugin is not None

    if torch_dtype == torch.float16:
        trt_dtype = trt.float16
    elif torch_dtype == torch.bfloat16:
        trt_dtype = trt.bfloat16
    else:
        trt_dtype = trt.float32

    builder = trt.Builder(TRT_LOGGER)
    # Strongly-typed pins declared tensor types so TRT can't free-select fp32
    # for the plugin and reinterpret fp16 K/V (which produced garbage);
    # this matches how TRT-LLM builds engines.
    flags = (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) | (1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    network = builder.create_network(flags)
    q = network.add_input("query", trt_dtype, trt.Dims(list(q_shape)))
    kc = network.add_input("key_cache", trt_dtype, trt.Dims(list(kv_shape)))
    vc = network.add_input("value_cache", trt_dtype, trt.Dims(list(kv_shape)))
    bt = network.add_input("block_tables", trt.int32, trt.Dims(list(bt_shape)))
    sl = network.add_input("seq_lens", trt.int32, trt.Dims([q_shape[0]]))
    cbt = network.add_input(
        "common_block_table", trt.int32, trt.Dims(list(common_bt_shape)))
    ncb = network.add_input(
        "num_cascade_blocks_dev", trt.int32, trt.Dims([1]))
    layer = network.add_plugin_v2([q, kc, vc, bt, sl, cbt, ncb], plugin)
    out = layer.get_output(0)
    out.name = "out"
    network.mark_output(out)

    config = builder.create_builder_config()
    serialized = builder.build_serialized_network(network, config)
    assert serialized is not None, "engine build failed"
    return bytes(serialized)


def _run_via_trt(engine_bytes, tensors):
    """tensors = {name: torch.Tensor}. Returns the output tensor."""
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    ctx = engine.create_execution_context()
    q = tensors["query"]
    out = torch.empty_like(q)
    for name, t in tensors.items():
        ctx.set_input_shape(name, tuple(t.shape))
        ctx.set_tensor_address(name, t.data_ptr())
    ctx.set_tensor_address("out", out.data_ptr())
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return out


def _make_random_paged_state(
    num_seqs, num_heads, num_kv_heads, head_size, block_size,
    num_blocks, max_blocks_per_seq, num_cascade_blocks, tail_blocks,
    device, dtype,
):
    torch.manual_seed(0)
    q = torch.randn(num_seqs, num_heads, head_size, device=device, dtype=dtype)
    k = torch.randn(
        num_blocks, num_kv_heads, block_size, head_size,
        device=device, dtype=dtype)
    v = torch.randn(
        num_blocks, num_kv_heads, block_size, head_size,
        device=device, dtype=dtype)

    # Common prefix blocks — the same physical block ids for every seq
    # in the leading `num_cascade_blocks` slots.
    common_bt = torch.arange(
        1, num_cascade_blocks + 1, device=device, dtype=torch.int32)
    total_blocks = num_cascade_blocks + tail_blocks

    bt = torch.zeros(
        num_seqs, max_blocks_per_seq, device=device, dtype=torch.int32)
    bt[:, :num_cascade_blocks] = common_bt.unsqueeze(0).expand(num_seqs, -1)
    # Give each seq its own private tail blocks (different physical blocks).
    for s in range(num_seqs):
        tail_start = num_cascade_blocks + s * tail_blocks + 100
        bt[s, num_cascade_blocks:num_cascade_blocks + tail_blocks] = torch.arange(
            tail_start, tail_start + tail_blocks,
            device=device, dtype=torch.int32)
    seq_lens = torch.full(
        (num_seqs,), total_blocks * block_size,
        device=device, dtype=torch.int32)
    return q, k, v, bt, seq_lens, common_bt


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("head_size", [64, 128])
def test_plugin_matches_eager_cascade_op(dtype, head_size):
    """The plugin's output equals the shipped eager op within fp tolerance."""
    _require_cuda()
    _require_reference_op()

    num_seqs = 4
    num_heads = 2
    num_kv_heads = 2  # MHA to keep the reference math simple
    block_size = 16
    num_cascade_blocks = 4
    tail_blocks = 2
    max_blocks_per_seq = 32
    max_cascade_blocks = max_blocks_per_seq  # engine grid sized to the max
    num_blocks = 512
    scale = 1.0 / (head_size ** 0.5)

    device = torch.device("cuda")
    q, k, v, bt, sl, common_bt = _make_random_paged_state(
        num_seqs=num_seqs, num_heads=num_heads, num_kv_heads=num_kv_heads,
        head_size=head_size, block_size=block_size, num_blocks=num_blocks,
        max_blocks_per_seq=max_blocks_per_seq,
        num_cascade_blocks=num_cascade_blocks, tail_blocks=tail_blocks,
        device=device, dtype=dtype,
    )

    # Reference — the eager op we already ship (parity anchor).
    ref = torch.empty_like(q)
    torch.ops.tnd_paged.paged_attention_cascade(
        ref, q, k, v, bt, sl, common_bt, int(num_cascade_blocks),
        float(scale), int(block_size))
    torch.cuda.synchronize()

    # Plugin — device scalar carries num_cascade_blocks.
    ncb_dev = torch.tensor(
        [num_cascade_blocks], dtype=torch.int32, device=device)
    # common_block_table sized to max_cascade_blocks (rest = zeros; unused
    # because the kernel reads only [0, num_cascade_blocks)).
    common_bt_padded = torch.zeros(
        max_cascade_blocks, dtype=torch.int32, device=device)
    common_bt_padded[:num_cascade_blocks] = common_bt

    engine = _build_engine(
        max_cascade_blocks=max_cascade_blocks, scale=float(scale),
        q_shape=list(q.shape), kv_shape=list(k.shape), bt_shape=list(bt.shape),
        common_bt_shape=[max_cascade_blocks], torch_dtype=dtype,
    )
    got = _run_via_trt(engine, {
        "query": q, "key_cache": k, "value_cache": v,
        "block_tables": bt, "seq_lens": sl,
        "common_block_table": common_bt_padded,
        "num_cascade_blocks_dev": ncb_dev,
    })

    if dtype == torch.float16:
        rtol, atol = 2e-2, 2e-2
    else:
        rtol, atol = 1e-4, 1e-4
    assert torch.allclose(got, ref, rtol=rtol, atol=atol), (
        f"cascade plugin != eager op: max_abs={(got-ref).abs().max().item():.3e}")


def test_plugin_creator_registered():
    """Loading the plugin lib should surface the CascadeAttention creator."""
    creator = trt.get_plugin_registry().get_plugin_creator(
        "CascadeAttention", "1", "")
    assert creator is not None
    fields = creator.field_names
    names = {f.name for f in fields}
    assert {"max_cascade_blocks", "block_size", "partition_size", "scale"} <= names


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
