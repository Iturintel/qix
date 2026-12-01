"""Bounds-check the indices a forward will gather with, on the host.

AN OUT-OF-RANGE INDEX IS UNRECOVERABLE ONCE IT REACHES THE GPU. Torch's gather
asserts on the DEVICE:

    IndexKernelUtils.cu:16: vectorized_gather_kernel: block: [477,0,0],
    thread: [22,0,0] Assertion `ind >= 0 && ind < ind_dim_size` failed.

printed once per offending thread — thousands of identical lines naming no
request, no row and no value — and the CUDA context is poisoned, so every
in-flight request dies with it and the process cannot continue. Runs
31900202711 and 31907445843 both ended there (`completed=0/256`), with the
Python traceback pointing at whichever `.cpu()` happened to sync first rather
than at the kernel that failed.

Checking on the host costs a few numpy passes over arrays that are already
materialised — microseconds against a forward measured in milliseconds — and
turns that into one line naming the array, the offending value, the bound and
the batch. The raise happens BEFORE any kernel launches, so the CUDA context
stays clean and the shutdown is orderly.

This is a BACKSTOP, not the fix. The ServeLoop refuses over-long requests at
admission (`csrc/server/serve_loop.cpp`, `prompt_too_long`) and the benchmark
harness fits the workload to the model's window
(`scripts/providers/model_context.py`). If this ever fires, one of those two let
something through — and now the log says which index and how far out.

Torch-free by construction: numpy only, so it is importable and testable on a
machine with no GPU and no torch.
"""

from __future__ import annotations

import os

import numpy as np


class BatchIndexError(RuntimeError):
    """An index in the assembled batch would have gathered out of bounds."""


def _fail(name: str, value: int, bound: str, num_reqs: int, num_tokens: int,
          extra: str = "") -> None:
    raise BatchIndexError(
        f"batch index out of range before the forward: {name}={value} is "
        f"outside {bound}. This would have asserted inside a CUDA gather and "
        f"killed the whole server, so the batch is refused here instead. "
        f"num_reqs={num_reqs} num_tokens={num_tokens}{extra}"
    )


def _block_past_pool(block_table: np.ndarray, num_gpu_blocks: int, trash_block):
    """The block-table entry to report as out of range, or None when every entry
    is in the pool or is the model's trash block id (``trash_block``, None when
    the model declares none).

    The trash block is the pool's block count (`KVCache.trash_block`,
    `V4ForCausalLM._trash_block`), one id past the pool. Then "every entry past
    the pool is the trash id" is "the largest entry is at most the trash id":
    one pass over the table, as without a trash block. The assembler leaves the
    trash id in a row's unused columns for later steps, so this runs on every
    step. A trash id elsewhere (a growable pool) takes the slower exact check."""
    hi = int(block_table.max())
    if hi < num_gpu_blocks:
        return None
    if trash_block is None:
        return hi
    trash = int(trash_block)
    if trash == num_gpu_blocks:
        return hi if hi > trash else None
    past = block_table[block_table >= num_gpu_blocks]
    past = past[past != trash]
    return int(past.max()) if past.size else None


def validate_batch_indices(
    batch: dict,
    *,
    vocab_size: int = 0,
    max_position: int = 0,
    num_gpu_blocks: int = 0,
    trash_block: int | None = None,
) -> None:
    """Raise ``BatchIndexError`` if any index in ``batch`` is out of range.

    Each bound is checked only when it is known (a zero means "no bound
    available"), so a caller that cannot supply one still gets the others.
    Set ``TND_SKIP_INDEX_VALIDATION=1`` to disable the whole check.
    """
    if os.environ.get("TND_SKIP_INDEX_VALIDATION") == "1":
        return

    num_tokens = int(batch.get("num_tokens", 0) or 0)
    num_reqs = int(batch.get("num_reqs", 0) or 0)
    if num_tokens <= 0 or num_reqs <= 0:
        return

    # Token ids index the embedding matrix.
    token_ids = np.asarray(batch["token_ids"][:num_tokens])
    if token_ids.size:
        lo, hi = int(token_ids.min()), int(token_ids.max())
        if lo < 0:
            _fail("token_id", lo, f"[0, {vocab_size})", num_reqs, num_tokens,
                  f" (at token {int(np.argmin(token_ids))})")
        if vocab_size and hi >= vocab_size:
            _fail("token_id", hi, f"[0, {vocab_size})", num_reqs, num_tokens,
                  f" (at token {int(np.argmax(token_ids))})")

    # Positions index the rotary cos/sin cache, which is built for the model's
    # TRAINED window. A sequence longer than that lands exactly here.
    positions = np.asarray(batch["positions"][:num_tokens])
    if max_position and positions.size:
        hi = int(positions.max())
        if hi >= max_position:
            _fail("position", hi, f"[0, {max_position})", num_reqs, num_tokens,
                  " — a sequence longer than the model's trained context "
                  "window reached the forward")
        lo = int(positions.min())
        if lo < 0:
            _fail("position", lo, f"[0, {max_position})", num_reqs, num_tokens)

    # Block-table entries index the KV pool. The trash block (one past the
    # pool, held by every arena) is the one id past it that may appear: the
    # assembler writes it after an async verify row's block list
    #.
    block_table = np.asarray(batch["block_table"][:num_reqs])
    if num_gpu_blocks and block_table.size:
        hi = _block_past_pool(block_table, num_gpu_blocks, trash_block)
        if hi is not None:
            _fail("block_table entry", hi, f"[0, {num_gpu_blocks})",
                  num_reqs, num_tokens)
