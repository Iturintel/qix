"""The V4 arena kernels compile one variant whatever the KV pool's size (CPU).

4x B300, DeepSeek-V4-Flash, EP4 (autobench agent-ep-vs-b300, run 20261123123343): rank 1's
first eager mid-sequence chunk (16,384 rows at position 16,384) spent 51 s compiling three
`_compressor_feed_kernel` variants. The node's Triton cache holds their files, written
13:22:09-13:23:00 UTC. Ranks 0, 2 and 3 waited in that chunk's MoE exchange, and the
convoy's 30 s round deadline aborted the group before rank 1 reported.

Two parts of Triton's compile key differed from every variant start-up had compiled:

* ``base_e``, the layer offset into the ratio-4 entries arena (layer row x the arena's
  layer stride). Triton types an untyped int argument by its value: i32 up to 2**31 - 1,
  i64 above. The load-time context walk's pool (2,126 blocks) kept every offset below
  2**31. The served pool (169,559 blocks) passes it from layer row 1.
* the segment starts' dtype: int32 on the eager chunk (`feed_segments`), int64 on the
  captured chunk (its 0-d start).

The arena kernels now type every layer offset ``tl.int64``, and the segment starts and
lengths are int64 on every road. The kernels are read from source here, not compiled, so
the test runs where Triton is absent.
"""
from __future__ import annotations

import ast
import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "..", "python"))

torch = pytest.importorskip("torch")

from tnd.kernels import v4_compress_prefill as cp  # noqa: E402

_KERNELS = os.path.join(_HERE, "..", "python", "tnd", "kernels")

# Every Triton kernel that takes a layer offset into a KV arena, and those parameters.
_ARENA_OFFSETS = {
    "v4_compress_prefill.py": {
        "_compressor_prefill_kernel": {"base_m", "base_e", "base_x"},
        "_compressor_feed_kernel": {"base_m", "base_e", "base_x"},
    },
    "v4_decode_fused.py": {
        "_compressor_step_kernel": {"base_m", "base_e", "base_s", "base_x"},
        "_norm_rope_write_kernel": {"pool_base", "sc_base", "rope_base"},
    },
}

# The run's pools and V4-Flash's ratio-4 entries arena: [21 layers, blocks, 32 entries, 512].
_WALK_BLOCKS, _SERVED_BLOCKS = 2_126, 169_559
_R4_LAYERS, _EPB, _WIDTH = 21, 32, 512
_I32_MAX = 2**31 - 1


def _untyped_triton_type(v: int) -> str:
    """The type Triton gives an int argument with no annotation
    (`triton.runtime.jit` specialize_impl): i32 when it fits, else i64."""
    return "i32" if -(2**31) <= v <= _I32_MAX else "i64"


def _layer_offsets(blocks: int) -> list:
    """``base_e`` for every layer row, computed as `compressor_feed` computes it:
    ``int(layer_row) * ent.stride(0)`` on the arena (a meta tensor: no memory)."""
    ent = torch.empty((_R4_LAYERS, blocks, _EPB, _WIDTH), dtype=torch.bfloat16, device="meta")
    return [int(row) * ent.stride(0) for row in range(_R4_LAYERS)]


def _jit_kernels(path: str) -> dict:
    """``{kernel name: {param: annotation source}}`` of every ``@triton.jit`` function."""
    tree = ast.parse(open(path).read())
    out = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if not any("triton.jit" in ast.unparse(d) for d in node.decorator_list):
            continue
        args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        out[node.name] = {a.arg: ast.unparse(a.annotation) if a.annotation else "" for a in args}
    return out


def test_every_arena_offset_is_typed_int64():
    """The case the change makes true: each kernel's layer offsets carry ``tl.int64``, so
    Triton gives them one type on any pool. Any other kernel in these files whose int
    parameter is named like an offset (``base_*``, ``*_base``) must be typed too."""
    for fname, kernels in _ARENA_OFFSETS.items():
        found = _jit_kernels(os.path.join(_KERNELS, fname))
        for kernel, params in kernels.items():
            assert kernel in found, f"{fname}: {kernel} not found (renamed? update this test)"
            for p in params:
                assert found[kernel].get(p) == "tl.int64", (
                    f"{fname}:{kernel}({p}) is typed {found[kernel].get(p)!r}, not tl.int64")
        for kernel, params in found.items():
            if not kernel.endswith("_kernel"):
                continue          # helpers take their argument types from the calling kernel
            for p, ann in params.items():
                offset = (p.startswith("base_") or p.endswith("_base")) and not p.endswith("_ptr")
                if offset:
                    assert ann == "tl.int64", f"{fname}:{kernel}({p}) is an untyped arena offset"


def test_served_pool_offsets_leave_int32_where_the_walk_pool_offsets_do_not():
    """The CPU reproduction of the 2026-11-23 trap. The walk's pool keeps every layer
    offset in int32; the served pool's passes it from layer row 1. Untyped, the same
    argument gets two Triton types, so the start-up compile never served the step."""
    walk, served = _layer_offsets(_WALK_BLOCKS), _layer_offsets(_SERVED_BLOCKS)
    assert walk[0] == served[0] == 0          # layer row 0: offset 0 on any pool
    assert max(walk) <= _I32_MAX
    assert served[1] > _I32_MAX               # 169,559 x 32 x 512 = 2,778,054,656
    assert {_untyped_triton_type(o) for o in walk} == {"i32"}
    assert {_untyped_triton_type(o) for o in served} == {"i32", "i64"}


def test_segment_starts_and_lengths_are_int64_on_every_road():
    """Eager chunk (host start), captured chunk (0-d device start and length) and an
    int32 caller (boundary) all reach the kernel as int64. An int64 input is passed
    through without a copy, so a captured chunk gains no cast."""
    row = torch.zeros(4, dtype=torch.long)
    eager = cp.feed_segments(16_384, 16_384, row)
    assert [t.dtype for t in eager] == [torch.int64, torch.int64]
    assert [int(t) for t in eager] == [16_384, 16_384]

    p_dev = torch.full((), 16_384, dtype=torch.long)
    n_dev = torch.full((), 2_000, dtype=torch.long)
    captured = cp.feed_segments(0, 2_048, row, p_dev, n_dev)
    assert [t.dtype for t in captured] == [torch.int64, torch.int64]

    bt, st, ln = cp._segment_args(row, captured[0], captured[1])
    assert st.data_ptr() == p_dev.data_ptr() and ln.data_ptr() == n_dev.data_ptr()
    assert bt.shape == (1, 4)

    _, st32, ln32 = cp._segment_args(row, torch.tensor([128], dtype=torch.int32),
                                     torch.tensor([7], dtype=torch.int32))
    assert (st32.dtype, ln32.dtype) == (cp.SEGMENT_DTYPE, cp.SEGMENT_DTYPE)
    assert (int(st32), int(ln32)) == (128, 7)
