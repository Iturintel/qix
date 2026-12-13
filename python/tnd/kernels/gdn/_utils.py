# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Vendored by TND from fla-org/flash-linear-attention at commit
# fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5: the flags and decorators of fla/utils/hardware.py,
# fla/utils/env.py and fla/utils/decorators.py that the forward kernels in this package use.
# Modified: launch configs (configs.py) read the facts of the tensor's own device, and the
# interpreter (TRITON_INTERPRET=1) counts as "no NVIDIA GPU", so no inline PTX is emitted under it.

"""Device and Triton-version facts for the vendored Gated DeltaNet kernels."""

from __future__ import annotations

import contextlib
import functools
import os
from collections.abc import Callable
from typing import Any

import torch
import triton


def _version_tuple(text: str) -> tuple[int, ...]:
    parts = []
    for piece in text.split('+')[0].split('.')[:3]:
        digits = ''.join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


TRITON_VERSION = _version_tuple(triton.__version__)
TRITON_ABOVE_3_6_0 = TRITON_VERSION >= (3, 6, 0)
TRITON_ABOVE_3_8_0 = TRITON_VERSION >= (3, 8, 0)

# The interpreter runs every kernel in numpy on the host. It has no inline PTX and no GPU.
INTERPRET = os.environ.get('TRITON_INTERPRET', '0') == '1'
IS_NVIDIA = (not INTERPRET) and torch.cuda.is_available() and torch.version.cuda is not None


@functools.cache
def device_capability(index: int | None = None) -> tuple[int, int]:
    """``(major, minor)`` of CUDA device ``index`` (current device when None); ``(0, 0)`` off NVIDIA."""
    if not IS_NVIDIA:
        return (0, 0)
    if index is None:
        index = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(index)
    return (int(major), int(minor))


@functools.cache
def max_shared_mem(index: int | None = None) -> int:
    """Opt-in shared memory per block in bytes; 0 off NVIDIA."""
    if not IS_NVIDIA:
        return 0
    if index is None:
        index = torch.cuda.current_device()
    try:
        return int(triton.runtime.driver.active.utils.get_device_properties(index)['max_shared_mem'])
    except Exception:
        props = torch.cuda.get_device_properties(index)
        return int(getattr(props, 'shared_memory_per_block_optin', 0))


def _first_index() -> int | None:
    return 0 if IS_NVIDIA else None


# Module-level flags of the GPU this process starts on. The kernels read them at import time, as
# upstream does. A process that drives two GPU families at once is not a case TND runs.
_CAP = device_capability(_first_index()) if IS_NVIDIA else (0, 0)
IS_NVIDIA_HOPPER = IS_NVIDIA and _CAP[0] == 9
IS_NVIDIA_BLACKWELL = IS_NVIDIA and _CAP[0] in (10, 12)
IS_TF32_SUPPORTED = IS_NVIDIA and _CAP[0] >= 8

# Shared-memory classes from fla/utils/hardware.py `Backend`.
SMEM_ADA = 101376      # RTX 4090, L4, sm_120
SMEM_AMPERE = 166912   # A100
SMEM_HOPPER = 232448   # H100


def custom_device_ctx(index: int | None):
    if index is None or not torch.cuda.is_available():
        return contextlib.nullcontext()
    try:
        return torch.cuda.device(index)
    except (AttributeError, AssertionError, RuntimeError):
        return contextlib.nullcontext()


def input_guard(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Make every tensor argument contiguous and launch on the first tensor's device."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        args = tuple(a.contiguous() if isinstance(a, torch.Tensor) else a for a in args)
        kwargs = {k: (v.contiguous() if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
        tensor = next((a for a in args if isinstance(a, torch.Tensor)), None)
        if tensor is None:
            tensor = next((v for v in kwargs.values() if isinstance(v, torch.Tensor)), None)
        ctx = custom_device_ctx(tensor.device.index) if tensor is not None and tensor.is_cuda else contextlib.nullcontext()
        with ctx:
            return fn(*args, **kwargs)

    return wrapper


def assert_inference_only(*tensors: torch.Tensor | None) -> None:
    """Reject autograd-enabled inputs on the in-place buffer paths."""
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        raise NotImplementedError(
            "`out=` and `inplace_final_state=True` are inference-only; run under `torch.no_grad()`."
        )
