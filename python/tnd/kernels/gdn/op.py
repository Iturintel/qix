# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Vendored by TND from fla-org/flash-linear-attention at commit
# fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5, file fla/ops/utils/op.py. Kept: the device
# functions the forward kernels call (exp, exp2, unflatten_program_id). Dropped: the
# FLA_USE_FAST_OPS switch, safe_dot, gather, logaddexp and the TMA descriptor shim.

import triton
import triton.language as tl


@triton.jit
def unflatten_program_id(X: tl.constexpr, Y: tl.constexpr = None):
    """Recover int64 x-fastest 2D/3D indices without using CUDA's limited y/z grid dimensions."""
    pid = tl.program_id(0).to(tl.int64)
    if Y is None:
        return pid % X, pid // X
    else:
        return pid % X, (pid // X) % Y, pid // (X * Y)


@triton.jit
def exp(x): return tl.exp(x.to(tl.float32))


@triton.jit
def exp2(x): return tl.math.exp2(x.to(tl.float32))
