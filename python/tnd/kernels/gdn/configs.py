"""Fixed launch configurations for the vendored Gated DeltaNet kernels.

Why this file exists. Upstream wraps seven of these kernels in `triton.autotune` or its own
`fla_cache_autotune`. An autotuner benchmarks every candidate config the first time it sees a new
key. If that first call happens while a CUDA graph is being captured, the benchmark launches are
recorded into the graph, or the capture fails. TND captures decode graphs today and prefill buckets
from L2/L3 on. So no kernel here autotunes: each launch takes one config, chosen below from the GPU
family and the head sizes. The choice is a pure function of values that are fixed for the life of a
process (device, head dims), so capture and replay always launch the same compiled kernel.

Every config below is one that upstream's own candidate list holds for that GPU class, at commit
fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5. None is measured by TND. Each is UNMEASURED: the values to
measure, per GPU family (sm_90, sm_100/103, sm_120), are listed in `README.md` section "Values to
measure". A measured best replaces the value here, with the run named in the comment.
"""

from __future__ import annotations

import functools

import torch

from tnd.kernels.gdn._utils import (
    IS_NVIDIA,
    SMEM_ADA,
    SMEM_AMPERE,
    SMEM_HOPPER,
    TRITON_ABOVE_3_8_0,
    device_capability,
    max_shared_mem,
)


def _index(device: torch.device | None) -> int | None:
    if device is None or device.type != 'cuda':
        return None
    return device.index if device.index is not None else torch.cuda.current_device()


@functools.cache
def _facts(index: int | None) -> tuple[int, int]:
    """``(capability major, opt-in shared memory bytes)``.

    Off NVIDIA (CPU tensors, the interpreter) this returns Hopper-class facts, so the interpreter
    tests run the same branch of each kernel that an H100 runs.
    """
    if not IS_NVIDIA or index is None:
        return (9, SMEM_HOPPER)
    return (device_capability(index)[0], max_shared_mem(index))


def l2norm(device, D: int) -> dict:
    """`l2norm_fwd_kernel` (D <= 512): rows per program and warps.

    Upstream candidates: BT in {8, 16, 32, 64, 128} x num_warps in {1, 2, 4, 8, 16}.
    UNMEASURED: BT=16, num_warps=4.
    """
    del device, D
    return {'BT': 16, 'num_warps': 4}


def l2norm_row(device, D: int) -> dict:
    """`l2norm_fwd_kernel_row` (D > 512). Upstream candidates: num_warps in {1..32}. UNMEASURED: 8."""
    del device, D
    return {'num_warps': 8}


def cumsum_scalar(device) -> dict:
    """`chunk_local_cumsum_scalar_kernel` and `chunk_gate_cumsum_fwd_scalar_kernel`.

    One program holds one 64-token chunk of one head. Upstream candidates: num_warps in {1, 2, 4, 8}.
    UNMEASURED: num_warps=1.
    """
    del device
    return {'num_warps': 1}


def intra_sub_chunk(device) -> dict:
    """`chunk_gated_delta_rule_fwd_kernel_intra_sub_chunk`.

    Upstream candidates: BK in {32, 64} x num_stages in {2, 3}, always num_warps=1.
    UNMEASURED: BK=64, num_stages=2.
    """
    del device
    return {'BK': 64, 'num_warps': 1, 'num_stages': 2}


def inter_solve(device, K: int, V: int) -> dict:
    """`chunk_gated_delta_rule_fwd_kernel_inter_solve`.

    Upstream candidates: (BK, BV) in {(64, 64), (128, 64), (64, 128)} with Ampere-class shared memory,
    else {(32, 32), (64, 64)}; num_warps in {2, 4}; num_stages in {2, 3}.
    UNMEASURED: (64, 64), 4 warps, 2 stages with >= Ampere shared memory; (32, 32), 2 warps, 2 stages below.
    """
    _, smem = _facts(_index(device))
    if smem >= SMEM_AMPERE:
        cfg = {'BK': 64, 'BV': 64, 'num_warps': 4, 'num_stages': 2}
    else:
        cfg = {'BK': 32, 'BV': 32, 'num_warps': 2, 'num_stages': 2}
    del K, V
    return cfg


def fwd_h(device, K: int, V: int) -> dict:
    """`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`: the state recurrence across chunks.

    Upstream candidates: BV in {16, 32, 64} (Ada+ shared memory) or {16, 32}; num_stages in
    {2, 3, 4} (Ampere+) or {2, 1}; num_warps in {2, 4, 8}. On Blackwell with Triton < 3.8 upstream
    allows only num_warps=2: a `tl.dot` recurrence race (fla #945, triton #10590). TND ships
    Triton 3.4.0, so that rule applies to every sm_100/sm_103/sm_120 run.
    UNMEASURED: BV=32, num_stages=2, num_warps=4 (2 on Blackwell with Triton < 3.8).
    """
    major, _ = _facts(_index(device))
    blackwell = major in (10, 12)
    num_warps = 2 if (blackwell and not TRITON_ABOVE_3_8_0) else 4
    del K, V
    return {'BV': 32, 'num_warps': num_warps, 'num_stages': 2}


def fwd_o(device, K: int, V: int) -> dict:
    """`chunk_fwd_kernel_o`: the output of each chunk from q, k, the new values and the state.

    Upstream candidates (NVIDIA): (BK, BV, warps, stages) in {(128, 128, 8, 3) when no Blackwell
    8-warp race, (64, 64, 4, 3), (32, 32, 2, 3)}.
    UNMEASURED: (64, 64, 4, 3) with >= Ada shared memory; (32, 32, 2, 3) below.
    """
    _, smem = _facts(_index(device))
    del K, V
    if smem >= SMEM_ADA:
        return {'BK': 64, 'BV': 64, 'num_warps': 4, 'num_stages': 3}
    return {'BK': 32, 'BV': 32, 'num_warps': 2, 'num_stages': 3}


def fused_recurrent(device, K: int, V: int, state_v_first: bool, has_gk: bool, has_gv: bool) -> dict:
    """`fused_recurrent_gated_delta_rule_fwd_kernel`. Upstream does not autotune this kernel; its
    BV rule is kept as written: BV=16 on Hopper with a [K, V] state and no gk/gv, else 8; num_warps=1,
    num_stages=3. Upstream measured BV=16 faster on H100/H200 decode shapes; TND has not."""
    import triton

    major, _ = _facts(_index(device))
    if has_gv:
        BV = triton.next_power_of_2(V)
    elif major == 9 and not has_gk and not state_v_first:
        BV = min(16, triton.next_power_of_2(V))
    else:
        BV = min(8, triton.next_power_of_2(V))
    del K
    return {'BV': BV, 'num_warps': 1, 'num_stages': 3}
