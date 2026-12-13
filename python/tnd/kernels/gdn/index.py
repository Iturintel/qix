# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors
#
# Vendored by TND from fla-org/flash-linear-attention at commit
# fd2b6e4b8888727b9b75a5bf68cdcdd8703711f5, file fla/ops/utils/index.py. Kept: the chunk-index
# builders the forward kernels read. Dropped: position/sequence/token-id helpers, split helpers
# and upstream's `tensor_cache` (an identity-keyed memo of the last call). Without it each call
# rebuilds the index; a caller that runs several layers on one `cu_seqlens` builds it once and
# passes `chunk_indices` in.

import torch
import torch.nn.functional as F
import triton


def prepare_lens(cu_seqlens: torch.LongTensor) -> torch.LongTensor:
    return torch.diff(cu_seqlens)


def _segmented_arange(counts: torch.LongTensor) -> tuple[torch.LongTensor, torch.LongTensor]:
    """Expand per-segment counts into flat per-slot index tensors.

    Given segment sizes ``counts = [c0, c1, ...]``, return two 1-D tensors of
    length ``counts.sum()`` that together label every slot with its segment and
    its position within that segment.

    Example -- ``counts = [2, 3]`` (segment 0 spans 2 slots, segment 1 spans 3)::

        seg_id    = [0, 0, 1, 1, 1]   # which segment each slot belongs to
        intra_idx = [0, 1, 0, 1, 2]   # running index within that segment

    With CUDA ``counts``, ``repeat_interleave`` reads ``counts.sum()`` on the
    host (one device sync). Pass host-side counts to avoid it.
    """
    seg_id = torch.repeat_interleave(
        torch.arange(counts.numel(), device=counts.device, dtype=counts.dtype),
        counts,
    )
    seg_start = F.pad(counts.cumsum(0), (1, 0))[:-1]
    intra_idx = torch.arange(seg_id.shape[0], device=counts.device, dtype=counts.dtype) - seg_start[seg_id]
    return seg_id, intra_idx


def prepare_chunk_indices(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    cu_seqlens_cpu: torch.LongTensor | None = None,
) -> torch.LongTensor:
    """``[NT, 2]`` table of (sequence id, chunk id within the sequence), one row per chunk."""
    src = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
    chunk_counts = (prepare_lens(src) + (chunk_size - 1)).div(chunk_size, rounding_mode='floor')
    seg_id, intra_chunk_idx = _segmented_arange(chunk_counts)
    return torch.stack([seg_id, intra_chunk_idx], 1).to(cu_seqlens)


def prepare_chunk_offsets(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
) -> torch.LongTensor:
    """``[N + 1]`` exclusive prefix sum of the chunk count of each sequence."""
    return F.pad(triton.cdiv(prepare_lens(cu_seqlens), chunk_size), (1, 0), value=0).cumsum(-1)


def prepare_chunk_indices_static(
    cu_seqlens: torch.LongTensor,
    chunk_size: int,
    nt_max: int,
) -> tuple[torch.LongTensor, torch.LongTensor]:
    """Device-side, fixed-shape chunk-index construction for graph capture.

    Builds ``chunk_indices`` of shape ``[nt_max, 2]`` and ``chunk_offsets`` of shape
    ``[N_max + 1]`` with on-device ops, so their construction can be recorded in a
    platform graph. ``cu_seqlens`` must be padded with zero-length tail sequences up to
    ``N_max + 1`` entries. Rows beyond the real chunk count carry the sentinel
    ``i_n = -1``; kernels must return immediately on a negative segment id.
    Not cached: the construction runs (and is recorded) on every call.

    Returns both tensors with the same dtype as ``cu_seqlens``.
    """
    lens = cu_seqlens[1:] - cu_seqlens[:-1]
    chunks = (lens + (chunk_size - 1)).div(chunk_size, rounding_mode='floor')
    chunk_offsets = F.pad(chunks.cumsum(0), (1, 0))
    slots = torch.arange(nt_max, device=cu_seqlens.device, dtype=chunk_offsets.dtype)
    i_n = torch.searchsorted(chunk_offsets, slots, right=True) - 1
    i_t = slots - chunk_offsets[i_n]
    valid = slots < chunk_offsets[-1]
    i_n = torch.where(valid, i_n, torch.full_like(i_n, -1))
    i_t = torch.where(valid, i_t, torch.zeros_like(i_t))
    return torch.stack([i_n, i_t], 1).to(cu_seqlens), chunk_offsets.to(cu_seqlens)
