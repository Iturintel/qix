"""Adapter presenting V4LayerStack under the ModelRunner forward contract.

ModelRunner drives every model with one flat, vLLM-style batch:

    forward(token_ids, positions, kv_cache, slot_mapping, block_table,
            seq_lens, query_start_loc, num_decodes, num_prefills, max_seq_len)
      -> logits [num_tokens, vocab]

    token_ids        [T]        every sequence concatenated
    positions        [T]        absolute position of each token
    query_start_loc  [S+1]      CSR offsets into token_ids
    block_table      [S, ...]   paged block ids per sequence
    DECODES COME FIRST: sequences [0, num_decodes) are one-token steps, the
    rest are prefills. (`block_table[:num_decodes]` in model_runner.)

WHAT THIS ADAPTER DOES NOT DO, stated plainly because it is the honest limit.

V4's attention does not read a uniform paged block table. It attends an explicit
index list over a per-layer buffer of window ring + compressed entries, and the
compressor carries rolling state between tokens. When handed a `V4PagedKVCache`, this adapter stores the COMPRESSED entries in
BlockManager's blocks -- addressed through the sequence's row of `block_table` --
so the KV that grows with sequence length is block-managed. The window ring stays
a per-sequence tensor: it is fixed at 128 entries per layer (6.0 MiB/seq, 1.5 GiB
at max_num_seqs=256), so paging it buys nothing and costs an indirection per step.
Given any other cache, or none, it falls back to per-sequence tensors.

`slot_mapping` is still unused: V4 computes its own slots from the block table,
because a compressed entry covers `ratio` tokens and does not correspond to the
one-slot-per-token mapping the runner builds.

The consequences are real and worth naming rather than discovering later:

  * V4's KV lives outside BlockManager, so the block accounting, eviction and
    prefix-cache reuse that the C++ core provides do not apply to it. Memory for
    V4 KV is not admission-controlled.
  * A sequence's state is keyed on its first block id and reset when its
    position is 0. If the block manager reuses a block id for a different
    sequence WITHOUT restarting at position 0, the state would be stale. The
    reset-on-zero rule is what makes reuse safe, and it holds because every new
    sequence starts at position 0.

Closing those means storing V4's window and compressed entries in the paged pools
from 2c and building the index list from the block table -- the seam this file
deliberately does not yet cross.

PREFILL ON THE PAGED PATH RUNS IN ONE FORWARD per prompt: `_forward_paged`
routes every multi-token sequence through `stack.prefill_paged`, proven equal
to the token loop it replaced (tests/test_v4_prefill_paged.py — logits,
generated tokens and the compressed entry pools; v73: 6.4 → 137 tok/s). The
token-by-token loop survives only on the legacy NON-paged path below, where it
remains the oracle the batched paths are gated against.
"""
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn

import contextlib
import os
import time
from collections import Counter
from typing import NamedTuple

logger = logging.getLogger(__name__)

from tnd._ep_ledger import LEDGER as _LEDGER
from tnd.step_profile import STEP_PROFILE, merged_step_shape
from tnd.graph_family import EAGER
from tnd.graph_fit import GRAPH_HITS, LOCKSTEP_REFUSALS
from tnd.graph_pool import (capture as graph_capture, group_of, renew_shared_pool, shared_pool,
                            stable_stream)
from tnd.models import deepseek_v4_env as _v4_env
from tnd.models.deepseek_v4_chunk_profile import CHUNK_PROFILE, DECODE_PROFILE
from tnd.models.deepseek_v4_attention import _to_device
from tnd.models.deepseek_v4_mega import prompt_side

__all__ = ["V4ForCausalLM", "bucket_size"]

# Batch-size buckets for CUDA-graph capture. A graph is captured per bucket,
# so decode batches are padded UP to the next bucket; the wasted rows attend
# nothing and cost a bounded amount of compute.
BATCH_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)


def bucket_size(n: int) -> int:
    """Round ``n`` up to the next capture bucket.

    Past the largest bucket the batch runs uncaptured -- a graph that big
    would cost more memory than the launch overhead it saves.
    """
    for b in BATCH_BUCKETS:
        if n <= b:
            return b
    return n


def _is_v4_paged(cache) -> bool:
    """True for a V4PagedKVCache. Duck-typed on the two methods this needs, so
    a cache of the wrong family falls back rather than raising deep inside a
    gather."""
    return (cache is not None
            and hasattr(cache, "entry_slots")
            and hasattr(cache, "flat_pool")
            and hasattr(cache, "layer_slot"))


_PREFILL_BATCH_TOKENS = int(os.environ.get("TND_V4_PREFILL_BATCH_TOKENS", "8192"))
_PREFILL_PAD_TOKENS = int(os.environ.get("TND_V4_PREFILL_PAD_TOKENS", "512"))

# TND_V4_SPEC_PROFILE=1 (default off): an MTP step (`_forward_paged` with rows of two
# positions, `_verify_only_step`) waits for the device before and after its prompt
# forward and its verify forward. Then
# `v4_spec_prompt` and `v4_spec_verify` record GPU time, not host enqueue time.
# The syncs slow every MTP step, so a headline run never sets it. It needs
# TND_STEP_PROFILE=1 and is ignored otherwise.
_SPEC_PROFILE_SYNC = os.environ.get("TND_V4_SPEC_PROFILE", "0") == "1"


def _spec_mark() -> float:
    """One MTP step profile mark: STEP_PROFILE's clock, after a device
    sync when TND_V4_SPEC_PROFILE=1. Called only when TND_STEP_PROFILE=1."""
    if _SPEC_PROFILE_SYNC and torch.cuda.is_available():
        torch.cuda.synchronize()
    return STEP_PROFILE.now()


def _record_split_step(t0: float, t1: float, rows: tuple, ms: tuple) -> None:
    """`_record_spec_step` for the decode half of a mixed step the model runner
    split over two streams (`_forward_overlap`): its
    prompts run in the other half, whose forward records them as
    `v4_prefill_graph` / `v4_prefill`, so this step is `v4_spec_step_split`
    (rows = verify request rows; ``rows[1]`` counts the 1-token rows beside
    them). MTP trace line kind "SS" (see `_trace_spec_step`)."""
    n_verify, n_other = rows
    STEP_PROFILE.record("v4_spec_step_split", n_verify, (t1 - t0) * 1e3)
    if STEP_PROFILE.trace_path:
        _trace_spec_step(t0, t1, "SS", n_verify, n_other, ms)


def _record_spec_step(t0: float, t1: float, rows: tuple, ms: tuple) -> None:
    """Record one MTP step by kind. ``rows`` is (verify request
    rows, prompt token rows); ``ms`` is (prompt forward, verify forward).

    A step with no prompt rows is `v4_spec_step_verify_only` (rows = verify
    request rows). A step with prompt rows is `v4_spec_step_mixed` (rows =
    prompt token rows), and its verify forward is also recorded as
    `v4_spec_verify_mixed`. A split step's decode half is `_record_split_step`.
    With TND_STEP_TRACE set, each step also adds one MTP trace line, kind "SV"
    or "SM" (see `_trace_spec_step`)."""
    n_verify, n_prompt = rows
    ms_step = (t1 - t0) * 1e3
    if n_prompt:
        STEP_PROFILE.record("v4_spec_step_mixed", n_prompt, ms_step)
        STEP_PROFILE.record("v4_spec_verify_mixed", n_verify, ms[1])
    else:
        STEP_PROFILE.record("v4_spec_step_verify_only", n_verify, ms_step)
    if STEP_PROFILE.trace_path:
        _trace_spec_step(t0, t1, "SM" if n_prompt else "SV", n_verify, n_prompt, ms)


def _record_verify_step(t0: float, t_v: float, n_verify: int, n_prompt: int,
                        split: bool) -> None:
    """One MTP step's records: `v4_spec_prompt` (``n_prompt`` token rows, when
    any), `v4_spec_verify` (``n_verify`` rows, from ``t_v``) and the step's kind."""
    t1 = _spec_mark()
    ms = ((t_v - t0) * 1e3 if n_prompt else 0.0, (t1 - t_v) * 1e3)
    if n_prompt:
        STEP_PROFILE.record("v4_spec_prompt", n_prompt, ms[0])
    STEP_PROFILE.record("v4_spec_verify", n_verify, ms[1])
    (_record_split_step if split else _record_spec_step)(t0, t1, (n_verify, n_prompt), ms)


def _trace_spec_step(t0: float, t1: float, kind: str, n_verify: int,
                     n_other: int, ms: tuple) -> None:
    """One MTP step's line in the TND_STEP_TRACE file
    (`StepProfile.trace_mtp_step`, columns `_TRACE_MTP_COLUMNS`). ``n_other``
    is the token rows of the requests that are not verify rows; ``ms`` is
    (their forward, the verify forward); ``t1 - t0`` is the whole call."""
    STEP_PROFILE.trace_mtp_step(t0, kind, n_verify, n_other,
                                float(ms[0]), float(ms[1]), (t1 - t0) * 1e3)


# ---- the runner's host rows (`V4ForCausalLM._host_rows`) ---------------------
#
# The model runner hands the model host (numpy) copies of the step's row offsets
# and positions: ``(query_start_loc [n_rows + 1], positions [n_tokens])``, for
# the WHOLE step, in batch order. `_forward_paged` reads its rows' first
# positions from them instead of from the device. `_forward_paged` always runs
# the whole step, MTP rows of two positions included, so the host rows it reads
# are always the whole step's. (Until 2026-11-30 an MTP step ran its rows that
# did not verify as a sub-batch and sliced the host rows to match; until
# 2026-11-12 it did not slice them, and a prompt admitted while other requests
# verified took another row's position as its start.)


def host_rows_for(host, qsl, n_tokens: int):
    """``host`` when it describes the rows a forward was given (``qsl``,
    ``n_tokens``), None when there are none. Raises when it describes other
    rows: indexing one batch's positions with another batch's offsets reads
    the wrong rows' positions and prefills at the wrong place, silently."""
    if host is None:
        return None
    if host[1].shape[0] != n_tokens or not np.array_equal(host[0], np.asarray(qsl)):
        raise ValueError(
            f"host rows describe another batch: {host[0].shape[0] - 1} rows, "
            f"{host[1].shape[0]} tokens, offsets {host[0].tolist()[:8]}; the "
            f"forward got {len(qsl) - 1} rows, {n_tokens} tokens, offsets "
            f"{[int(v) for v in qsl][:8]}. The forward must be given the whole "
            f"step the host rows describe.")
    return host


def _prefill_groups(rows, cap: int = _PREFILL_BATCH_TOKENS,
                    pad: int = _PREFILL_PAD_TOKENS):
    """Split the step's prompts ``[(row, length), ...]`` into groups that go
    through ONE padded `prefill_paged` call each.

    THE RULE COMES FROM A MEASUREMENT, not from a ratio, and the measurement
    moved. On 2026-09-09 (B300, `bench_v4_prefill_batch.py`) a prefill cost
    ~150 ms per call plus ~7.2 ms per token, so a pad token cost as much as a
    real one and the break-even was ~21 pads; the default was 16. On
    2026-09-14 (ladder v93, `bench_v4_prefill_profile.py`, HEAD) a call costs
    ~200 ms fixed plus 0.22-0.34 ms per token: 128 tokens 240 ms, 512 tokens
    314 ms, 2,048 tokens 700 ms. A pad token is now ~600-900x cheaper than a
    call, so a ragged 23-prompt wave (60-300 tokens) that the 16-pad rule cut
    into ~10 calls (2.3-2.8 s) should go through one or two. Default 512 pads:
    every 60-300-token prompt of a wave joins one group; a 2,048-token prompt
    still gets its own call rather than dragging short ones to 2,048.

    Longest first; a prompt joins the current group only while it needs at
    most ``pad`` pad tokens (``TND_V4_PREFILL_PAD_TOKENS``, default 512) and
    the padded tensor stays within ``cap`` tokens
    (``TND_V4_PREFILL_BATCH_TOKENS``, default 8,192 -- activation memory
    scales with it). Returns lists of rows, longest group first.
    """
    order = sorted(rows, key=lambda t: -t[1])
    groups, cur = [], []
    for i, n in order:
        if cur:
            S = cur[0][1]                           # longest = first in group
            if S - n > pad or (len(cur) + 1) * S > cap:
                groups.append([r for r, _ in cur])
                cur = []
        cur.append((i, n))
    if cur:
        groups.append([r for r, _ in cur])
    return groups



# ---- prefill CUDA graphs ----
#
# A served prefill call pays ~82 ms of HOST time before its ~40 ms of kernels
# (2026-09-17 step profile: `v4_prefill` intercept 82.2 ms; ~2,900 launches per
# call). Captured once per (prompt-count bucket, padded-length bucket) and
# replayed, the host cost is one graph launch. DEFAULT ON since 2026-09-24, on
# the full matrix (CLAUDE.md): bench_server steady 563 -> 713 and pressure
# 561 -> 729 gen tok/s, long_context and bench_stress in the same review,
# streaming without prefix caching +29 % / -3 % / +1 % at c32 / c64 / c128,
# GSM8K-200 195/200. `TND_V4_PREFILL_GRAPHS=0` restores the eager prefill.

def prefill_graphs_on() -> bool:
    return os.environ.get("TND_V4_PREFILL_GRAPHS", "1") == "1"


# ONE FORWARD FOR EVERY CONTEXT ROW OF A STEP (V4 context prefill,
# step 3): a context row (first position > 0: a prefix-cache suffix, chunk 2+, a
# preempt replay) used to cost one forward each, and under EP lockstep each one
# also cost a dummy forward on every rank that had fewer. The C++ serve loop
# reads the same variable to count the context rows as ONE forward in the convoy
# agreement (`csrc/server/ep_row_shape.h`), so both sides MUST see one value --
# they do, being one process. OFF until the benchmark matrix decides.
def context_batch_on() -> bool:
    return os.environ.get("TND_V4_CONTEXT_BATCH", "0") == "1"


# ONE RAGGED FORWARD PER STEP (P6, the V4 ragged forward): a step whose
# rows would take two forwards or more on the per-kind route (`ragged_step_wanted`)
# runs ONE `V4LayerStack.prefill_ragged` instead. DEFAULT ON since 2026-10-13: with
# the fused feed, c64 prompt tok/s 6,095 -> 7,976 on a B300 (P4 alone: 7,589). It needs the segment feed (`TND_V4_FEED_FUSED=1`): without it every arena
# of every layer would run the feed's torch twin one segment at a time.
_RAGGED_WARNED: set = set()


def ragged_off_by() -> str | None:
    """The variable that switches the ragged forward off, as ``NAME='value'``, or None when
    it is on. The one reading `ragged_on` and the EP start-up agreement share
    (`GenerationModelRunner._agree_ep_start`), so they cannot drift."""
    v = os.environ.get("TND_V4_RAGGED", "1")
    if v != "1":
        return f"TND_V4_RAGGED={v!r}"
    from tnd.kernels.v4_compress_prefill import feed_fused_on
    if not feed_fused_on():
        return f"TND_V4_FEED_FUSED={os.environ.get('TND_V4_FEED_FUSED')!r}"
    return None


def ragged_on() -> bool:
    """``TND_V4_RAGGED=1`` with ``TND_V4_FEED_FUSED=1`` (`ragged_off_by`). With the first
    flag alone the route stays per kind and one warning says why."""
    why = ragged_off_by()
    if why is None:
        return True
    if why.startswith("TND_V4_RAGGED"):
        return False
    if "feed" not in _RAGGED_WARNED:
        _RAGGED_WARNED.add("feed")
        logger.warning("TND_V4_RAGGED=1 is ignored: the ragged forward feeds every segment's "
                       "compressor in one launch and needs TND_V4_FEED_FUSED=1. Steps keep "
                       "one forward per kind of row.")
    return False


def _verify_spec_k(qsl, n_seqs: int, verify_rows) -> list:
    """Each row's draft count (``spec_k``) for a step whose verify rows are
    ``verify_rows``. A verify row is one confirmed token and K drafts; the V4
    verify path supports K = 1 only, so a verify row of any other length raises,
    as `_check_verify_row_lengths` does."""
    spec_k = [0] * n_seqs
    for i in verify_rows:
        n = int(qsl[i + 1]) - int(qsl[i])
        if n != 2:
            raise ValueError(
                f"verify row {i} has {n} tokens; the MTP verify step is two rows per "
                f"sequence (K=1). query_start_loc={[int(v) for v in qsl]}, verify "
                f"rows={verify_rows}")
        spec_k[i] = n - 1
    return spec_k


def _check_verify_row_lengths(qsl, verify_rows) -> None:
    """Raise unless every decode row of two positions of a step (`V4ForCausalLM.forward`)
    has two tokens: the emitted one and K = 1 draft."""
    for i in verify_rows:
        if int(qsl[i + 1]) - int(qsl[i]) != 2:
            raise ValueError(
                f"verify row {i} has {int(qsl[i + 1]) - int(qsl[i])} tokens; the MTP "
                f"verify step is two rows per sequence (K=1). query_start_loc="
                f"{[int(v) for v in qsl]}, verify rows={verify_rows} -- a row that "
                f"is not a K+1 decode step was flagged as verify (a stale "
                f"is_spec_verify mask on a reused batch dict, or a prefill chunk "
                f"of length K+1)")


def _moved_rows(moved, rows) -> np.ndarray:
    """`V4ForCausalLM.bind_request_slots`: which of the bound ``rows`` the device
    moves by the shift carry (bool), all False when ``moved`` is None."""
    if moved is None:
        return np.zeros(len(rows), bool)
    return np.asarray(moved).astype(bool).reshape(-1)[rows]


def _moved_last_col(p, ln, bs: int, cols: int) -> np.ndarray:
    """The last block column a moved row can write: ``p + ln - 1`` plus its
    K = ``ln - 1`` drafts. A list that fills the table row has no column past it
    (the fix-up sends an overrun to the trash block), so the column is capped."""
    return np.minimum((p + 2 * ln - 2) // bs, cols - 1)


def _rollback_operand(values, dtype, dev: torch.device) -> torch.Tensor:
    """``values`` (host ints, a numpy array, or a tensor) as a ``dtype`` tensor
    on ``dev``, with no wait on the stream: a host value goes through
    `_to_device` (pinned, ``non_blocking=True`` on CUDA); a tensor already on
    ``dev`` is only cast there."""
    if isinstance(values, torch.Tensor) and values.device == dev:
        return values.to(dtype)
    host = values.cpu() if isinstance(values, torch.Tensor) else np.asarray(values)
    return _to_device(torch.as_tensor(host, dtype=dtype), dev)


def _host_mask(spec_verify_mask, host=None):
    """The verify mask as a host list (None stays None).

    ``host``: the model runner's host copy of the same mask
    (`V4ForCausalLM._host_verify_mask`). With it the device tensor is not read:
    `.tolist()` on a CUDA tensor is a device-to-host copy plus a stream sync, on
    every verify step (2026-11-20 Nsight capture). Its length is checked against
    the tensor's shape, which is host metadata."""
    if spec_verify_mask is None:
        return None
    if host is not None:
        if len(host) != len(spec_verify_mask):
            raise ValueError(f"the host verify mask has {len(host)} rows and the forward's "
                             f"mask {len(spec_verify_mask)}: it describes another batch")
        return [bool(v) for v in host]
    return (spec_verify_mask.tolist() if torch.is_tensor(spec_verify_mask)
            else list(spec_verify_mask))


class _SpecCarry(NamedTuple):
    """An async verify step's shift carry, as `_decode_pairs` takes it
    (the async MTP reserve-for-accept fix-up). ``write``: write
    `_spec_shift` after the forward (every async verify step). ``rows``: None, or
    ``[B]`` int64 0 / 1 on the device, 1 for a verify row behind a verify frame,
    which `_shift_from_carry` moves before the forward."""
    write: bool
    rows: torch.Tensor | None


def _carry_flags(host, verify_rows):
    """The host flags of a step's verify rows: ``host`` is the runner's carry
    (`V4ForCausalLM._spec_carry`, ``(write, row_shift_from_carry)``), ``verify_rows``
    step rows or a slice. Returns int64 numpy, 1 for a row the device may move by
    one, or None when there is no carry or no verify row is flagged. Host data only:
    `spec_carry_host` hands the assembler's numpy array over before the forward."""
    if host is None or host[1] is None:
        return None
    sel = verify_rows if isinstance(verify_rows, slice) else list(verify_rows)
    f = np.asarray(host[1])[sel].astype(np.int64)
    return f if f.any() else None


class _Rows(NamedTuple):
    """The token rows of one forward: ``ids``, ``positions``, ``slots`` ``[T]``;
    ``bt`` the sequences' block-table rows; ``keys`` the sequences' draft-store
    and shadow rows (`_spec_key`), when known."""
    ids: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    bt: torch.Tensor
    keys: torch.Tensor | None = None

    def pick(self, rows: torch.Tensor, seqs: torch.Tensor, groups: int = 1) -> "_Rows":
        """Token rows ``rows`` and sequences ``seqs`` (device indices); the block-table
        rows repeated per row group, as `_decode_paged` takes them."""
        return _Rows(self.ids[rows], self.positions[rows], self.slots[rows],
                     self.bt.index_select(0, seqs).repeat(groups, 1),
                     self.keys.index_select(0, seqs))


def _unmasked_rows(block_table, spec_slots, region, mask):
    """``(block rows, slots or None)`` of the rows ``[lo, hi) = region`` that
    ``mask`` (host list or None) does not flag. With nothing flagged in the
    region the result is a slice of each: no copy and no gather."""
    lo, hi = region
    if mask is None or not any(mask[lo:hi]):
        idx = slice(lo, hi)
    else:
        # pinned, non-blocking (`_host_ints`; pre-develop's no-pageable-copy rule)
        idx = _host_ints([i for i in range(lo, hi) if not mask[i]], block_table.device)
    return block_table[idx], None if spec_slots is None else spec_slots[idx]


def _segment_kind(n_tokens: int, spec_k: int) -> str:
    """``verify`` (the row carries drafts), ``plain`` (a 1-token row) or ``seeded``
    (a prompt or a later chunk: several tokens, no drafts)."""
    if spec_k > 0:
        return "verify"
    return "plain" if n_tokens == 1 else "seeded"


class _SpecSegments:
    """The segments of a speculating model's ragged step, by kind (host lists of
    segment indices, in segment order; phase G):

    * ``plain``: 1-token rows, a padded row's live row included (`_forward_ragged`
      leaves its dead position out). The per-kind road runs a 1-token row as
      `_decode_paged(groups=1)`.
    * ``verify``: rows with drafts (``spec_k > 0``). The per-kind road runs them as the
      verify step (`_decode_pairs`).
    * ``decode``: both, the decode region. Their compressor feed keeps the shadow
      rule (`RaggedDecodeRegion`).
    * ``seeded``: prompts and later chunks (several tokens, no drafts). The MTP
      block seeds each one's first draft (`_spec_seed`).

    ``spec_slots``: the rows' draft-store slots as the caller passed them.
    ``orig``: None, or per flat row of the step its row in the caller's full result
    (`out_rows`)."""

    def __init__(self, segs, spec_k, spec_slots=None, orig=None):
        self.segs, self.spec_slots, self.orig = segs, spec_slots, orig
        self.k = max(spec_k, default=0)
        by = {"verify": [], "plain": [], "seeded": []}
        for i, (lo, hi, _p) in enumerate(segs):
            by[_segment_kind(hi - lo, spec_k[i])].append(i)
        self.verify, self.plain, self.seeded = by["verify"], by["plain"], by["seeded"]
        self.decode = sorted(self.plain + self.verify)

    def group_rows(self, idx, groups: int) -> list:
        """The flat rows of segments ``idx``, group-major: token 0 of each, then
        token 1 of each, ... (`_decode_paged`'s verify layout)."""
        return [self.segs[i][0] + g for g in range(groups) for i in idx]

    def last_rows(self, idx, short: bool) -> list:
        """Where segments ``idx`` put their sampled row (each one's last token) in the
        step's logits: segment i at row i of the short result (`sampled_rows_only`),
        else at its last flat row -- `_out_last` per segment."""
        return [i if short else self.segs[i][1] - 1 for i in idx]

    def out_rows(self, flat) -> list:
        """The rows of the full ``[T, vocab]`` result that the step's flat rows
        ``flat`` write: the same rows, or through ``orig`` when the ragged forward
        left rows out (a padded row's dead position, `_forward_ragged`)."""
        return list(flat) if self.orig is None else [self.orig[f] for f in flat]


def _without_rows(arrays, qsl, dead):
    """``(arrays, qsl, orig)`` of a step with the flat rows ``dead`` left out (a padded
    row's dead second position, `V4ForCausalLM._forward_ragged`). ``arrays``: the
    per-row tensors ``[T]``, each cut by one ``index_select`` on a host list;
    ``qsl``: the host row offsets after the cut; ``orig``: per row left, its row in
    the step as given. Host ints in, no device read. A sequence must keep a row."""
    qsl = np.asarray([int(v) for v in qsl], np.int64)
    gone = np.unique(np.asarray([int(r) for r in dead], np.int64))
    keep = np.ones(int(qsl[-1]), bool)
    keep[gone] = False
    orig = np.flatnonzero(keep)
    new = qsl - np.searchsorted(gone, qsl)          # each offset less the dead rows before it
    empty = np.flatnonzero(new[1:] == new[:-1])
    if empty.size:
        i = int(empty[0])
        raise ValueError(f"dead rows {gone.tolist()} leave sequence {i} (rows "
                         f"{int(qsl[i])}..{int(qsl[i + 1]) - 1}) without a row")
    idx = _host_ints(orig, arrays[0].device)
    return tuple(a.index_select(0, idx) for a in arrays), new.tolist(), orig.tolist()


class _MtpPart(NamedTuple):
    """One kind of row's share of a ragged step's ONE MTP pass (`_mtp_one_pass`).

    ``kind``: ``plain``, ``verify`` or ``seeded`` (`_SpecSegments`). ``flat``: host
    list, the step's flat rows the MTP block runs on, in this part's order (a verify
    part group-major, as `_decode_paged` lays it out). ``segs``: host list, each of
    those rows' segment, whose block-table row it reads. ``next_ids`` ``[len(flat)]``:
    the token after each row (the head's argmax for a decode row; the segment's next
    token for a prompt or chunk row, the head's argmax at its last row). ``keep``
    ``[k]``: device index into this part's rows, the rows whose draft is used. ``keys``
    ``[k]``: their draft-store keys. ``groups``: 1 stores the draft and clears the
    reject flag (`_store_drafts`, as `_spec_seed` does); 2 stores the draft only (the
    accept decision set the flag)."""
    kind: str
    flat: list
    segs: list
    next_ids: torch.Tensor
    keep: torch.Tensor
    keys: torch.Tensor
    groups: int


def ragged_step_wanted(n_prompts: int, n_context: int, n_decode: int) -> bool:
    """Would the per-kind route run this step as two forwards or more? Fresh prompts
    count as one (they share padded groups and may replay a prefill graph), each
    context row as one, the decode rows as one. A step of one kind -- prompts only,
    one context row only, decode rows only -- keeps its route and its graphs."""
    return (1 if n_prompts else 0) + n_context + (1 if n_decode else 0) >= 2


def ragged_regardless(ragged: bool, merged: bool, eager_prompts: bool, n_cut: int,
                      n_context: int, n_prompts: int, n_decode: int) -> bool:
    """Does `_forward_paged` take the ragged forward whatever the later-chunk rows'
    key coverage (`_ChunkGraphSet.covered`) says? Coverage only decides whether a
    row with a cut joins ``ctx_cuts``; the step goes ragged when it is ragged-capable
    and wanted and, besides, merged or not all-graph. It is not all-graph whatever
    the bits say when a prompt runs eagerly or a later-chunk row has no cut
    (``n_cut < n_context``). Then the device read is skipped."""
    if not (ragged and ragged_step_wanted(n_prompts, n_context, n_decode)):
        return False
    return merged or eager_prompts or n_cut < n_context


def merged_step_wanted(prefill_tokens: int) -> bool:
    """Does a step of decode rows plus ``prefill_tokens`` prefill tokens run as ONE
    ragged forward (`V4ForCausalLM.merges_mixed_step`) instead of the two-stream
    split? Yes from `_PF_GRAPH_MAX_TOKENS` (4,096) prefill tokens: from there an
    eager prefill forward is GPU-bound (its ~82 ms of host launches hide under
    the kernels, measured 2026-09-24), so one eager forward costs what its kernels
    cost, and the decode rows add their attention only. Below it the eager
    forward is host-bound and the split keeps its graphs: a captured prefill
    beside the decode graph.

    ``TND_V4_MERGED_STEP_FROM`` moves the line: ``off`` never merges, so every
    mixed step takes the split when the split is on (``TND_OVERLAP_MODE``)."""
    return int(prefill_tokens) >= merged_step_from_tokens()


def merged_step_from_tokens() -> int:
    """The prefill-token count from which a mixed step runs merged
    (`merged_step_wanted`). ``TND_V4_MERGED_STEP_FROM``: an integer, or ``off``
    (never merge); unset: `_PF_GRAPH_MAX_TOKENS`. Read per call."""
    raw = os.environ.get("TND_V4_MERGED_STEP_FROM", "").strip().lower()
    if raw in ("off", "never", "0"):
        return 1 << 62
    return int(raw) if raw else _PF_GRAPH_MAX_TOKENS


def lockstep_ragged_wanted(plan) -> bool:
    """Does every rank run this convoy step as ONE ragged forward (P6 under EP)?

    The per-kind lockstep route (`V4ForCausalLM._forward_paged_lockstep`) runs
    ``multi_rows`` multi-token forwards plus one 1-token forward on every rank. Each
    MoE layer of each forward waits for every peer's exchange, so the step costs
    the SUM over forwards of the slowest rank's time, not the slowest rank's sum:
    a rank with a 5.7k chunk and a 2.5k prompt next to a rank with one 8,192-row
    chunk pays t(8,192) + t(2,500), and every rank pays one more pass of every
    layer for the decode rows. One ragged forward per rank (`prefill_ragged`, all
    real rows) makes it the slowest rank's one forward.

    A pure function of the convoy's agreement and the environment, so every rank
    answers alike. The step must be open: the group prefills and the per-kind
    route would run two forwards or more (`ragged_step_wanted` at the group
    level). Then the ROUTE rank 0's coordinator priced for it decides (convoy wire
    v7, ``plan.route``, `csrc/distributed/lockstep_route.h`): ragged or per-kind,
    whichever its measured price says is cheaper. On 4x B300 (q_mt4, 2026-11-23)
    steps with 9-16 context rows per rank at 2.5k-11k tokens ran per-kind for
    1.19-1.85 s; ragged steps with more rows took 234-374 ms
    (V4 EP follow-up route measurement). With no price attached
    (``plan.route`` 0: `TND_V4_LOCKSTEP_ROUTE=static`, or a server without the
    setter) the token rule: T_group past `lockstep_ragged_max_step_tokens`."""
    from tnd._ep_runner import LOCKSTEP_ROUTE_PER_KIND, LOCKSTEP_ROUTE_RAGGED
    if not (plan is not None and plan.has_prefill and ragged_on()
            and plan.multi_rows + (1 if plan.has_single else 0) >= 2):
        return False
    route = int(getattr(plan, "route", 0) or 0)
    if route == LOCKSTEP_ROUTE_RAGGED:
        return True
    if route == LOCKSTEP_ROUTE_PER_KIND:
        return False
    return int(plan.tokens) > lockstep_ragged_max_step_tokens()


def lockstep_route_mode(env=None) -> str:
    """``TND_V4_LOCKSTEP_ROUTE``: ``auto`` (default: rank 0 prices each convoy step's
    route from its timed steps, `lockstep_ragged_wanted`) or ``static`` (no price: the
    token rule of `lockstep_ragged_max_step_tokens`, the behaviour before 2026-11-23;
    the arm `tnd_ep4_static_route` of the A/B). Anything else reads as ``auto``."""
    v = str((os.environ if env is None else env).get("TND_V4_LOCKSTEP_ROUTE", "auto"))
    return "static" if v.strip().lower() == "static" else "auto"


def lockstep_ragged_max_step_tokens() -> int:
    """Above this many tokens in a convoy step, every rank runs ONE ragged forward.

    ``TND_V4_LOCKSTEP_RAGGED_MAX_STEP_TOKENS`` when set; otherwise
    `prefill_graph_max_step_tokens`, which is what this gate read directly until
    2026-11-08 — so unset, behaviour is unchanged.

    Why it is now its own number. `prefill_graph_max_step_tokens` answers "is a
    prefill graph worth it on ONE rank?" — below ~4,096 tokens an eager prefill
    forward is host-bound, so the per-kind route's graphs hide real host time
    (measured 2026-09-24). This gate asks a different question: "does ONE exchange
    beat N graph replays across the GROUP?" A barrier's cost scales with the rank
    count; a graph's saving does not, so the two answers need not agree, and on a
    4-rank node they probably do not.

    Why the two must be settable apart. They shared a reader, so lowering the
    threshold to fire the ragged route ALSO disabled the prefill-graph fall-back
    (`prefill_graph_plan`'s cap, below). Any A/B of the ragged route then moved two
    things at once and could not say which one paid. Splitting them makes that
    measurement clean; it is the whole point of this function.

    The default is deliberately the old value, not a guess at a better one: the
    convoy's cost model wants the measured barrier cost and the rank count, and
    neither is measured yet (V4 long-session decode work, phase 3). Deriving it is the next
    step; this is the first step's clean knob.

    The graph cap (`graph_cap_on`, `TND_V4_GRAPH_MAX_ROWS`) does not move it: it reads
    the budget before the cap, so an EP run that turns the cap on changes which graphs
    are captured and nothing about how many exchanges a step makes
    (V4 EP coverage, row 5)."""
    raw = os.environ.get("TND_V4_LOCKSTEP_RAGGED_MAX_STEP_TOKENS")
    if raw is not None:
        return int(raw)
    raw = os.environ.get("TND_V4_PREFILL_GRAPH_MAX_STEP_TOKENS")
    if raw is not None:
        return int(raw)
    return max(_PF_GRAPH_MAX_TOKENS, _uncapped_prefill_graph_budget())


def lockstep_chunk_refusal(cg, rows: int) -> str:
    """Why a chunk bank's `bucket_for` refused a convoy chunk of ``rows`` rows:
    ``size_not_captured`` when no captured size can hold a chunk of that length,
    ``start_refused`` when one can and the start or the padded end was refused.

    A `_ChunkGraphSet` replays a chunk only at a size EQUAL to its length
    (`_ChunkGraphSet.bucket_for`); a single `_ChunkGraphs` also takes a shorter
    chunk when it pads. Host ints only."""
    rows = int(rows)
    by_rows = getattr(cg, "_by_rows", None)
    if by_rows is not None:
        return "start_refused" if rows in by_rows else "size_not_captured"
    size = int(getattr(cg, "rows", 0) or 0)
    fits = rows == size or (0 < rows < size and bool(getattr(cg, "padded", False)))
    return "start_refused" if fits else "size_not_captured"


def prefill_graph_follows_budget() -> bool:
    """``TND_V4_PREFILL_GRAPH_FOLLOW_BUDGET`` (default on): the ``(B, S)`` prefill
    graph family sizes itself from the per-step prefill budget, the way
    `chunk_graph_rows` already does -- the S ladder runs up to the budget, a
    single-row shape is admitted up to the budget, and the step-token gate and the
    pool reserve follow the largest shape.

    OFF restores the constants of 2026-09-24 exactly: an S ladder ending at 2,048,
    a 4,096-token gate and a flat 8 GiB reserve. Those were chosen when the V4
    prefill budget WAS 2,048; v111 raised the default budget to 8,192 on
    2026-10-14 and moved the chunk family with it but not this one, so a
    full-budget first chunk had no shape to replay and was recorded eager with
    reason ``long_prompt`` -- 241 of 306 of them at c64 on one
    benchmark run (the V4 prefill graph follows the budget)."""
    return os.environ.get("TND_V4_PREFILL_GRAPH_FOLLOW_BUDGET", "1") == "1"


def graph_cap_on() -> bool:
    """Whether the graph families cap their sizes at `deepseek_v4_env.graph_max_rows`.

    One GPU (no expert or tensor parallelism): always, at 2,048 rows unless
    ``TND_V4_GRAPH_MAX_ROWS`` says otherwise. Under EP or TP only when the operator set
    ``TND_V4_GRAPH_MAX_ROWS``: every rank replays in lockstep (EP) or runs a slice of
    the work (TP), and the 2026-11-22 census that found a graph past 2,048 rows saves
    at most 3 % measured one GPU. The switch is the arm a multi-GPU run measures the
    cap with (V4 EP coverage, row 5). Every rank of a group gets the
    same environment from its launcher, so every rank captures the same set; the
    convoy's pad grid (`ep_pad_grid`) and its ragged gate
    (`lockstep_ragged_max_step_tokens`) do not move with it."""
    from tnd.config import ep_world_size, tp_world_size
    if ep_world_size() <= 1 and tp_world_size() <= 1:
        return True
    return _v4_env.graph_max_rows_set()


def prefill_graph_budget() -> int:
    """The per-step prefill budget the graph family sizes itself from, in tokens:
    ``TND_MAX_PREFILL_TOKENS`` as `chunk_graph_rows` reads it, 2,048 when unset,
    capped at `deepseek_v4_env.graph_max_rows` where `graph_cap_on` (one GPU; 2,048
    rows: past it a graph saves at most 3 %, V4 cold-TTFT work). 1 when the
    family does not follow the budget, so every ``max(..., budget)`` below is a no-op."""
    budget = _uncapped_prefill_graph_budget()
    return _v4_env.graph_rows_for(budget) if graph_cap_on() and budget > 1 else budget


def _uncapped_prefill_graph_budget() -> int:
    """`prefill_graph_budget` before the graph cap: ``TND_MAX_PREFILL_TOKENS`` (2,048
    when unset), or 1 when the family does not follow the budget."""
    if not prefill_graph_follows_budget():
        return 1
    return int(os.environ.get("TND_MAX_PREFILL_TOKENS", "0") or 0) or 2048


_PF_GRAPH_S_LADDER = (128, 192, 256, 384, 512, 768, 1024, 1536, 2048)
"""The S ladder of 2026-09-24, alternating x1.5 and x1.33. `prefill_graph_s_buckets`
continues it to the prefill budget."""


def prefill_graph_s_buckets(budget: int | None = None) -> tuple[int, ...]:
    """The ``S`` buckets a prefill graph is captured for, ascending.

    `_PF_GRAPH_S_LADDER` continued at its own x1.5 / x1.33 alternation up to
    ``budget`` (`prefill_graph_budget`): 3,072, 4,096, 6,144, 8,192 ... A budget at
    or under the ladder's top leaves it unchanged, so a deployment that never
    raised `TND_MAX_PREFILL_TOKENS` captures exactly what it captured before.
    ``TND_V4_PREFILL_GRAPH_S_BUCKETS`` (a comma list) overrides the whole thing.
    Read per call so a test can set the env."""
    raw = os.environ.get("TND_V4_PREFILL_GRAPH_S_BUCKETS")
    if raw is not None:
        return tuple(sorted({int(v) for v in raw.split(",") if v.strip()}))
    out = list(_PF_GRAPH_S_LADDER)
    cap = prefill_graph_budget() if budget is None else int(budget)
    # x1.5 then x1.33 alternately, as the ladder does: 2048 -> 3072 -> 4096 -> ...
    while out[-1] < cap:
        out.append(out[-1] * 3 // 2 if len(out) % 2 else out[-1] * 4 // 3)
    return tuple(s for s in out if s <= max(cap, _PF_GRAPH_S_LADDER[-1]))


_PF_GRAPH_B_BUCKETS = tuple(int(v) for v in os.environ.get(
    "TND_V4_PREFILL_GRAPH_B_BUCKETS", "1,2,4,8,16,32").split(","))
# The largest padded batch one graph runs (activation memory and capture time
# scale with it); groups above it take the eager path.
_PF_GRAPH_MAX_TOKENS = int(os.environ.get("TND_V4_PREFILL_GRAPH_MAX_TOKENS", "4096"))
# The DP's price of ONE replay, in padded-token units. MEASURED 2026-09-24 on a
# B300 (model only, graphs on): 128 / 512 / 2,048 tokens = 34.6 / 57.2 / 148.0 ms,
# i.e. ~27 ms of kernel floor + ~0.06 ms per padded token -> the floor is worth
# ~450 tokens. (The first guess, 256, split groups too eagerly.)
_PF_GRAPH_FLOOR_TOKENS = int(os.environ.get("TND_V4_PREFILL_GRAPH_FLOOR_TOKENS", "448"))
# Above this many padded tokens in one step the eager call is GPU-bound already
# (its ~82 ms of host time is hidden under the kernels), so a graph can only add
# padding: the 23-prompt wave (3,754 real tokens; 5,248 padded across four
# replays) ran 358.7 ms eager and 381.5 ms as graphs. One graph's cap (4,096) is
# the boundary the measurement supports; the step falls back to eager above it.
def prefill_graph_max_step_tokens() -> int:
    """Above this many padded tokens in one step the plan falls back to eager.

    ``TND_V4_PREFILL_GRAPH_MAX_STEP_TOKENS`` when set; otherwise the larger of the
    2026-09-24 constant (4,096) and the prefill budget. The constant was measured
    when the budget WAS 2,048, so no prompt could reach it; left fixed at a budget
    of 8,192 it reads "never graph a full-budget chunk" and no shape added by
    `prefill_graph_s_buckets` is ever reachable. `_PF_GRAPH_MAX_EXTRA_PAD_TOKENS`
    is deliberately NOT scaled: it is expressed against the eager grouping rather
    than an absolute size, so it stays the same guard at any budget."""
    raw = os.environ.get("TND_V4_PREFILL_GRAPH_MAX_STEP_TOKENS")
    if raw is not None:
        return int(raw)
    return max(_PF_GRAPH_MAX_TOKENS, prefill_graph_budget())


# How many MORE padded tokens than the eager grouping a graph plan may carry.
# MEASURED 2026-09-24 (streaming client, prefix caching off, 59-token prompts):
# c32 913 -> 1,182 gen tok/s with the graphs (+29 %) but c128 2,184 -> 1,956
# (-10 %). At c128 a mixed step brings ~20 fresh prompts; eager pads them to 59
# (1,180 tokens) and hides its ~82 ms of host time under the decode graph, the
# buckets pad each to 128 (>= 2,048 tokens) and the extra GPU work outweighs
# the host time saved. 768 tokens ~ 46 ms at 0.06 ms/token, just under the
# saving; a plan that pads more than this past eager runs eager.
_PF_GRAPH_MAX_EXTRA_PAD_TOKENS = int(os.environ.get("TND_V4_PREFILL_GRAPH_MAX_EXTRA_PAD_TOKENS", "768"))


def _reserve_verdict(peak: int, reserve: int) -> str:
    """The first chunk's log verdict. The peak counts from inside the model's
    forward, so it leaves out the step's [rows, vocab] logits buffer, which the
    runner's startup measurement includes. No reserve: the pool was not sized by
    measurement (an explicit block count), or this is the measurement itself."""
    if reserve <= 0:
        return "no measured reserve"
    return "PEAK EXCEEDS THE MEASURED RESERVE" if peak > reserve else "reserve holds"


# What the KV auto-sizer holds back for the graph pool (`graph_reserve_bytes`),
# GiB. MEASURED 2026-09-24 (B300, `pf_capmem2.py`): with one capture stream the
# pool is 3.02 GiB for all 34 buckets (the largest, 4,096 padded tokens, takes
# 2.98 GiB and every later capture reuses it); the two eager warmups per bucket
# need the same working set again in the general allocator before
# `empty_cache()` returns it. 8 GiB covers both with room for FlashInfer's JIT.
_PF_GRAPH_RESERVE_GB = float(os.environ.get("TND_V4_PREFILL_GRAPH_RESERVE_GB", "8"))
# Pool bytes the 2026-09-24 measurement found for the largest shape then, 4,096
# padded tokens: 2.98 GiB. `prefill_graph_reserve_gb` scales from this pair, so a
# bigger largest shape reserves proportionally more.
_PF_GRAPH_POOL_GB_AT_4096 = 2.98


def prefill_graph_reserve_gb() -> float:
    """GiB the KV auto-sizer holds back for the prefill-graph pool.

    ``TND_V4_PREFILL_GRAPH_RESERVE_GB`` when set. Otherwise the flat 8 GiB of
    2026-09-24 OR twice the pool the largest captured shape implies, whichever is
    larger -- the factor of two is the measurement's own finding that "the two
    eager warmups per bucket need the same working set again in the general
    allocator before `empty_cache()` returns it". At a 2,048 or 4,096 budget the
    largest shape is still 4,096 padded tokens and the result is the old 8 GiB, so
    nothing a deployment already runs reserves less than before."""
    raw = os.environ.get("TND_V4_PREFILL_GRAPH_RESERVE_GB")
    if raw is not None:
        return float(raw)
    shapes = graph_shapes()
    top = max((b * s_ for b, s_ in shapes), default=_PF_GRAPH_MAX_TOKENS)
    return max(_PF_GRAPH_RESERVE_GB, 2.0 * _PF_GRAPH_POOL_GB_AT_4096 * top / 4096.0)


def chunk_graphs_on() -> bool:
    """Captured chunk 2+ (`_ChunkGraphs`, the V4 chunk graphs).
    Default on. The default lives in `deepseek_v4_env.chunk_graphs_on`, which
    ``tnd.serve`` reads too, so the two cannot disagree about an unset
    `TND_V4_CHUNK_GRAPHS`."""
    return _v4_env.chunk_graphs_on()


def chunk_graph_rows(block_size: int | None = None) -> tuple[int, ...]:
    """The chunk sizes (rows) chunk graphs are captured for, largest first.

    Derived (graphs-match-work step 4) when ``block_size`` is given and
    `TND_V4_CHUNK_GRAPH_ROWS` is unset: every power-of-two multiple of the block
    size up to the per-step prefill budget the server published
    (``TND_MAX_PREFILL_TOKENS``; 2,048 when none), so any chunk can be cut into
    recorded sizes with at most one padded piece (`_ChunkGraphSet.cover`). On one
    GPU the budget is capped at `deepseek_v4_env.graph_max_rows` (2,048 rows; a
    larger chunk runs eager): block 128, budget 16,384 gives 2,048 ... 128, five
    sizes. With EP or TP (`graph_cap_on` False), budget 8,192: 8,192 ... 128.

    `TND_V4_CHUNK_GRAPH_ROWS` (a comma list) overrides; ``tnd.serve`` sets
    ``"8192,4096,2048"`` when it picks the prefill budget itself
    (V4 automatic prefill budget, L1). Without ``block_size`` the
    old default ``"2048"`` stands. Duplicates and values <= 0 drop out, so the
    result can be empty. Read per call so a test can set the env."""
    raw = os.environ.get("TND_V4_CHUNK_GRAPH_ROWS")
    if raw is None and block_size:
        budget = int(os.environ.get("TND_MAX_PREFILL_TOKENS", "0") or 0) or 2048
        if graph_cap_on():
            # sizes past `graph_max_rows` run eager: there a graph saves <= 3 % and
            # its pool is KV the server never gets (V4 cold-TTFT work)
            budget = _v4_env.graph_rows_for(budget)
        out, r = [], int(block_size)
        while r <= budget:
            out.append(r)
            r *= 2
        return tuple(sorted(out, reverse=True))
    rows = {int(v) for v in (raw or "2048").split(",") if v.strip()}
    return tuple(sorted((r for r in rows if r > 0), reverse=True))


# Doubling context buckets up to DeepSeek-V4's 1,048,576-token maximum, the chunk
# twin of `_SELECT_CTX_DEFAULT`. `chunk_ctx_buckets_for` keeps the ones the server's
# block table reaches and adds the reach itself, so the ladder follows the configured
# context instead of a fixed list: the old default stopped at 65,536, and on a 200k
# session every chunk 2+ past it ran on the eager chunk road with reason
# `past_context_bucket` (the chunk-graph context now follows the context).
_CHUNK_CTX_DEFAULT = tuple(4096 << i for i in range(9))


def chunk_graph_ctx() -> tuple[int, ...]:
    """The candidate context buckets (tokens) a chunk graph is captured for,
    ascending: `TND_V4_CHUNK_GRAPH_CTX` when set and non-empty, else
    `_CHUNK_CTX_DEFAULT`. `chunk_ctx_buckets_for` clips the list to what the
    server can reach. A chunk replays only when it ends inside a captured
    bucket. Read per call so a test can set the env."""
    raw = os.environ.get("TND_V4_CHUNK_GRAPH_CTX")
    if not raw or not raw.strip():
        return _CHUNK_CTX_DEFAULT
    return tuple(sorted(int(v) for v in raw.split(",") if v.strip()))


def chunk_ctx_env_set() -> bool:
    """True when the operator named the context buckets (`TND_V4_CHUNK_GRAPH_CTX`
    set and non-empty): the list is then taken as is, no reach bucket added."""
    raw = os.environ.get("TND_V4_CHUNK_GRAPH_CTX")
    return bool(raw and raw.strip())


def chunk_ctx_buckets_for(cols: int, block_size: int, rope_len: int, rows: int,
                          buckets=None, env_set: bool | None = None) -> tuple[int, ...]:
    """The context buckets one chunk-graph size captures, ascending.

    Two bounds. The block table's ``cols x block_size`` bounds a BUCKET: the
    entry gather indexes the block row, so a wider bucket cannot be captured.
    The RoPE tables' length bounds a chunk's END (`bucket_for` refuses an end
    past them; the capture warms at the last start they cover), so a bucket may
    be wider than the tables, and buckets past the first one at or above the
    tables are never replayed.

    Kept: every bucket of ``buckets`` (default `chunk_graph_ctx`) that is a
    block multiple, holds two chunks of ``rows`` and is at most the block
    table's reach; of those, none past the first at or above the RoPE length.
    When the operator did not name the list (``env_set``, default
    `chunk_ctx_env_set`) the list is cut at ``cap = min(reach, RoPE length
    rounded down to a block)`` and ``cap`` itself is added when it sits above
    the last rung, so a chunk ending anywhere the server can reach has a
    bucket no wider than needed (a 200,000-token server: 4,096 ... 131,072 and
    200,064). A 32,768-token table gives exactly what the fixed list gave:
    4,096 ... 32,768."""
    bs = int(block_size)
    if bs <= 0 or int(cols) <= 0:
        return ()
    rope = int(rope_len) if rope_len else 1 << 62
    reach = int(cols) * bs
    floor = 2 * int(rows)
    if buckets is None:
        buckets = chunk_graph_ctx()
    kept = sorted({int(c) for c in buckets if c % bs == 0 and floor <= c <= reach})
    if env_set is None:
        env_set = chunk_ctx_env_set()
    if env_set:
        first = next((c for c in kept if c >= rope), None)
        return tuple(c for c in kept if first is None or c <= first)
    cap = min(reach, rope - rope % bs)
    kept = [c for c in kept if c <= cap]
    if cap % bs == 0 and cap >= floor and (not kept or kept[-1] < cap):
        kept.append(cap)
    return tuple(kept)


#: The read paths of each V4 lane kind (`tnd.kv_spec.LaneSpec.readers`). A lane is
#: stored compactly by default only when every path has an in-place reader of the
#: format (`tnd.kv_spec.register_lane_reader`) and is measured safe
#: (`tnd.kv_spec.MEASURED_SAFE`).
#:
#: - indexer keys: the gathered score (`V4PagedCompressor.keys_for_ids` ->
#:   `v4_index_score.index_score_gathered`, decode and ragged steps) and the prompt
#:   paths' one-kernel gather (`_PackedFlat.__getitem__` -> `mx4_gather`).
#: - entries: the split attention kernel's page tile (`V4PagedCompressor.page_table`)
#:   and the chunk prompt's workspace gather (`v4_flashmla_prefill.gather_workspace`
#:   ``t2_page``), both in place on CUDA. Off CUDA the torch readers unpack
#:   (`_PackedEntries.__getitem__`, `_PackedFlat`, counted in `UNPACKS`).
#: - window: the window reads, which unpack (`V4PagedWindow`, `count_unpack("window")`).
V4_LANE_READERS = {
    "index_keys": ("index_score", "index_gather"),
    "entries": ("sparse_attn_page", "entries_gather"),
    "window": ("window_read",),
}


def v4_fi_decode_allowed(env=None) -> bool:
    """``TND_V4_FI_DECODE=0`` keeps `sparse_attn_2src` on every decode row count: the
    off arm of an A/B against FlashInfer's sparse MLA decode
    (`tnd.kernels.v4_fi_sparse_decode`). Unset or any other value: the load-time
    timing decides per row count, on SM100/SM103 only (`V4ForCausalLM._calibrate_attn`).
    V4.1's twin is ``TND_V41_FI_DECODE`` (`deepseek_v41_paged._fi_decode_allowed`)."""
    env = os.environ if env is None else env
    return env.get("TND_V4_FI_DECODE", "1") != "0"


def v4_window_declared(*, has_mtp: bool = False) -> tuple[str, str]:
    """``(format, reason)`` the model declares for its window: the reference rounds
    the window rows like the entries (`act_quant(kv[..., :-rd], 64)`), FlashMLA's
    FP8 page. An MTP block declares none (plan-2026-10-17 §8.1, B200 gate not run)."""
    from tnd.kv_spec import FP8_PAGE, NATIVE
    if has_mtp:
        return NATIVE, ("MTP block built: the fp8 window stands down "
                        "(B200 gate not run)")
    return FP8_PAGE, ""


def v4_window_format(*, has_mtp: bool = False, decided: dict | None = None) -> tuple[str, str]:
    """``(format, reason)`` of V4's window lane as the arena is allocated.

    The declared FP8 page under ``TND_KV_STORAGE=model`` or when the load-time
    decision (``decided``, `tnd.kv_spec.decide_lane_storage`) chose it; else
    `tnd.kv_spec.NATIVE` (the model dtype), or `tnd.kv_spec.FP8_SPLIT` under
    ``TND_V4_WINDOW_FP8=1``: one byte per non-rope value, one E8M0 exponent per
    `FP8_WINDOW_BLOCK` of them, and the rotated tail still bf16 (583 bytes a row
    against 1,024 on V4-Flash). An MTP block keeps the window bf16."""
    from tnd.kv_spec import FP8_SPLIT, NATIVE, stored_format
    from tnd.models.deepseek_v4_paged_window import window_fp8_enabled
    dfmt, dwhy = v4_window_declared(has_mtp=has_mtp)
    if dfmt == NATIVE:
        return NATIVE, dwhy                 # MTP: bf16 (and no split fp8 either)
    fmt, why = stored_format("window", dfmt, decided=decided)
    if fmt != NATIVE:
        return fmt, why
    if window_fp8_enabled() and not has_mtp:
        return FP8_SPLIT, "TND_V4_WINDOW_FP8=1"
    return NATIVE, why


def v4_window_row_bytes(head_dim: int, rope_dim: int, *, has_mtp: bool = False) -> int:
    """Bytes ONE window slot costs, in the layout the arena is allocated with
    (`v4_window_format`). The auto-sizer divides the KV budget by this, so getting
    it wrong either wastes blocks or overcommits the card."""
    from tnd.kv_spec import format_entry_bytes
    fmt, _ = v4_window_format(has_mtp=has_mtp)
    return int(format_entry_bytes(fmt, head_dim, dtype=V4_KV_DTYPE, rope=rope_dim))


#: The dtype V4's native lanes are priced in: bf16, what V4 serves and what its
#: reference stores. A float32 toy model's forward allocates float32 arenas; the
#: pricing was 2 bytes a value before plan-2026-11-17 too (``entry_bytes = 2``).
V4_KV_DTYPE = torch.bfloat16


def v4_kv_bytes_per_block(block_size: int, *, n_window_rows: int, window_row_bytes: int,
                          head_dim: int, ratio_counts: dict, index_head_dims: dict,
                          hca_state_in_blocks: bool = False, index_mx4: bool = False,
                          rope_dim: int = 0) -> int:
    """Bytes ONE block of context costs across V4's arenas, from the cache spec
    (`tnd.kv_spec.v4_cache_spec`) of those arguments: the window pool, the
    per-ratio compressor accumulators (m, l, acc) and entries, and the indexer's
    arena, in the dtypes they are allocated with.

    ``window_row_bytes`` names the window's format by its size: ``2 * head_dim``
    is the native bf16 row, anything else must be the split fp8 row of
    ``rope_dim`` rotated values (`v4_window_row_bytes`). The other arguments are
    those of `v4_cache_spec`. `V4ForCausalLM.kv_cache_spec` and
    `v4_cache_spec_from_config` build the same spec directly."""
    from tnd.kv_spec import FP8_SPLIT, NATIVE, format_entry_bytes, v4_cache_spec
    fmt = NATIVE
    if n_window_rows and window_row_bytes != head_dim * 2:
        fmt = FP8_SPLIT
        rd = rope_dim or next((r for r in range(head_dim) if int(format_entry_bytes(
            FP8_SPLIT, head_dim, dtype=V4_KV_DTYPE, rope=r)) == window_row_bytes), None)
        if rd is None:
            raise ValueError(f"window rows of {window_row_bytes} B name no window format at "
                             f"head_dim {head_dim}")
        rope_dim = rd
    spec = v4_cache_spec(n_window_rows=n_window_rows, head_dim=head_dim, rope_dim=rope_dim,
                         ratio_counts=ratio_counts, index_head_dims=index_head_dims,
                         dtype=V4_KV_DTYPE, window_format=fmt,
                         hca_state_in_blocks=hca_state_in_blocks, index_mx4_copy=index_mx4)
    return spec.bytes_per_block(block_size)


def v4_cache_spec_from_config(config, block_size: int, *, request_slots: bool = True,
                              storage: str | None = None, predict: bool = False,
                              device=None):
    """DeepSeek-V4's cache spec from the HF config alone (no model built), or None
    for a config that is not DeepSeek-V4. Mirrors `V4ForCausalLM.kv_cache_spec`:
    `compress_ratios` sliced to the decoder layers, an indexer on every ratio-4
    (CSA) layer, the MTP block's window row only under ``TND_V4_MTP=1``, the
    window in planes under ``TND_V4_WINDOW_PLANES=1``, and the CSA compressor
    state on those planes when `state_planes_engaged` says so (W6).

    ``request_slots``: the server declared its request slots, so the HCA softmax
    state is per request (`V4PagedCompressor`, ``ring_slots``), outside the block
    pool. Every server does (`GenerationModelRunner._declare_slot_space`); a
    model built without slots (a rig) keeps it per block.

    ``predict``: under ``TND_KV_STORAGE=auto``, the formats the load-time decision
    will choose (`tnd.kv_spec.decide_lane_storage` with ``assume_exact``: checks
    (a), (c), (d) on ``device``, default the current CUDA device; (b) needs values
    and is assumed to pass). Auto-config's pool estimate uses it, so it prices the
    lanes the engine builds. Without it a candidate lane is native (the probe
    pool's layout).

    The MXFP4 indexer-key COPY beside native keys is never priced: since
    plan-2026-11-17 S2 the DeepGEMM route reads the keys only when they are
    stored in MXFP4, so the model and this function agree exactly."""
    from collections import Counter

    from tnd.kv_cache import v4_ratios_sliced
    from tnd.kv_spec import decide_lane_storage, kv_storage_mode, v4_cache_spec
    from tnd.models.deepseek_v4 import v4_field

    ratios = v4_ratios_sliced(config)
    head_dim = int(v4_field(config, "head_dim", 0) or 0)
    if not ratios or head_dim <= 0:
        return None
    rope_dim = int(v4_field(config, "qk_rope_head_dim", 0) or 0)
    mtp = 1 if os.environ.get("TND_V4_MTP") == "1" else 0
    counts = dict(sorted(Counter(ratios).items()))
    idx_dim = int(v4_field(config, "index_head_dim", 0) or 0)
    from tnd.models.deepseek_v4_paged_window import state_planes_engaged, window_planes_requested
    wfmt, wreason = v4_window_format(has_mtp=bool(mtp))
    has_idx = bool(4 in counts and idx_dim)
    ifmt, ireason = v4_index_format(storage=storage, head_sharded=False)
    efmt, ereason = v4_entries_format(storage=storage)
    planes_on = window_planes_requested()
    spec = v4_cache_spec(
        n_window_rows=len(ratios) + mtp, head_dim=head_dim, rope_dim=rope_dim,
        ratio_counts=counts, index_head_dims={4: idx_dim} if has_idx else {},
        dtype=V4_KV_DTYPE, window_format=wfmt, window_reason=wreason,
        window_space="planes" if planes_on else "blocks",
        state_space="planes" if state_planes_engaged(planes_on)[0] else "blocks",
        hca_state_in_blocks=not request_slots, index_format=ifmt, index_reason=ireason,
        index_mx4_copy=False, entries_format=efmt, entries_reason=ereason,
        declared=v4_lane_declarations(has_mtp=bool(mtp)), readers=V4_LANE_READERS)
    if predict and (storage or kv_storage_mode()) == "auto":
        if device is None and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        spec, _ = decide_lane_storage(
            spec, None, device or "cpu", assume_exact=True, block_size=block_size,
        )
    return spec


def v4_index_declared(*, head_sharded: bool = False) -> tuple[str, str]:
    """``(format, reason)`` the model declares for its indexer keys. The model
    rounds every key to MXFP4 (`V4Indexer.finish_entry`:
    ``fp4_act_quant(rotate_activation(k))``), so it declares `tnd.kv_spec.MXFP4`,
    except in the two cases plan-2026-11-17 §1 rule 3 names: tensor parallelism
    without data-parallel attention, and a head-sharded indexer."""
    from tnd.kv_spec import MXFP4, NATIVE
    from tnd.config import tp_dp_attention, tp_world_size
    if tp_world_size() > 1 and not tp_dp_attention():
        return NATIVE, "tensor parallelism without data-parallel attention"
    if head_sharded:
        return NATIVE, "head-sharded indexer"
    return MXFP4, ""


def v4_lane_declarations(*, has_mtp: bool = False, head_sharded: bool = False) -> dict:
    """``{kind: format}`` V4 declares (`tnd.kv_spec.LaneSpec.declared`)."""
    from tnd.kv_spec import FP8_PAGE
    return {"index_keys": v4_index_declared(head_sharded=head_sharded)[0],
            "entries": FP8_PAGE,
            "window": v4_window_declared(has_mtp=has_mtp)[0]}


def v4_index_format(*, storage: str | None = None, head_sharded: bool = False,
                    decided: dict | None = None) -> tuple[str, str]:
    """``(format, reason)`` of V4's indexer-key lane as allocated: the declared
    MXFP4 (`v4_index_declared`) under ``TND_KV_STORAGE=model`` or when the load-time
    decision chose it (``decided``); native, with the reason, otherwise
    (`tnd.kv_spec.stored_format`)."""
    from tnd.kv_spec import NATIVE, stored_format
    dfmt, why = v4_index_declared(head_sharded=head_sharded)
    if dfmt == NATIVE:
        return NATIVE, why
    return stored_format("index_keys", dfmt, storage=storage, decided=decided)


def v4_entries_format(*, storage: str | None = None,
                      decided: dict | None = None) -> tuple[str, str]:
    """``(format, reason)`` of V4's compressed-entry lanes. The reference rounds
    every finished entry's non-rope dims to fp8 e4m3 with a UE8M0 scale per 64
    (``act_quant(kv[..., :-rd], 64)``) and keeps the 64 RoPE dims bf16: FlashMLA's
    V4 page (`tnd.kv_spec.FP8_PAGE`). The model applies that rounding to every entry
    whatever the lane is stored in (`V4ForCausalLM._compressors`), so a native lane
    holds values on the page's grid. Native, with the reason, unless
    ``TND_KV_STORAGE=model`` or the load-time decision chose it."""
    from tnd.kv_spec import FP8_PAGE, stored_format
    return stored_format("entries", FP8_PAGE, storage=storage, decided=decided)


def v4_kv_bytes_per_block_from_config(config, block_size: int, *, device=None) -> int | None:
    """Bytes one block costs from the HF config alone (`v4_cache_spec_from_config`,
    a server: request slots declared), or None for a config that is not V4. The
    lanes are priced in the formats the load-time decision will choose
    (``predict=True``): auto-config's pool estimate must match the pool the engine
    builds (with MXFP4 keys on V4-Flash: 14 % more tokens than native pricing)."""
    spec = v4_cache_spec_from_config(config, block_size, predict=True, device=device)
    return None if spec is None else spec.bytes_per_block(block_size)


def v4_request_ring_bytes_from_config(config, slots: int) -> int:
    """Bytes of the per-request HCA accumulators (`V4PagedCompressor`,
    ``ring_slots``) for ``slots`` request slots, from the HF config alone: two
    banks of fp32 (m, l, acc) per plain-window layer and slot, plus the trash
    slot -- the spec's lanes in the ``requests`` index space. A fixed store
    outside the block pool; 0 for a config that is not DeepSeek-V4."""
    spec = v4_cache_spec_from_config(config, 128)
    if spec is None:
        return 0
    per_slot = sum(2 * ln.layers * ln.layer_block_bytes(128)
                   for ln in spec.lanes if ln.space == "requests")
    return int(per_slot * (int(slots) + 1))


def chunk_graph_shape() -> tuple[int, tuple[int, ...]]:
    """``(chunk rows, context buckets)``: a chunk is replayed only when it is
    exactly that many rows and ends inside a bucket. ``rows`` is the largest
    size in `chunk_graph_rows` (the only size when the env names one, 2,048 by
    default); the capture reads the whole list. Raises ValueError when
    `TND_V4_CHUNK_GRAPH_ROWS` names no positive size."""
    rows = chunk_graph_rows()
    if not rows:
        raise ValueError("TND_V4_CHUNK_GRAPH_ROWS=%r names no positive row count"
                         % os.environ.get("TND_V4_CHUNK_GRAPH_ROWS"))
    return rows[0], chunk_graph_ctx()


def select_graphs_on() -> bool:
    """Captured SELECTING decode steps (`_SelectGraphs`,
    docs/plans/2026-09-28-deepseek-v4-flash-70m-tpm-b200-b300.md Step 1).
    DEFAULT ON since 2026-10-13: decode per token at 8k-60k context 113-121 ms
    -> 17.3 ms on a B300, c64 wall 206.9 -> 138.6 s; every benchmark
    contract already set it. `TND_V4_SELECT_GRAPHS=0` runs those steps eagerly."""
    return os.environ.get("TND_V4_SELECT_GRAPHS", "1") == "1"


# Doubling context buckets up to DeepSeek-V4's 1,048,576-token maximum. Capture keeps only the
# ones the server's block table can reach (`select_graph_keys` stops at the first bucket that
# holds max_blocks_per_seq * block_size), so the ladder follows the configured context instead
# of a fixed list: the old default stopped at 65,536, and a 200k-token multi-turn session then
# decoded every step eagerly (ITL p50 37.4 ms vs vLLM+MegaMoE 8.3 ms, 4 sessions, 1x B300,
# 2026-11-05).
_SELECT_CTX_DEFAULT = tuple(8192 << i for i in range(8))


def select_ctx_buckets() -> tuple[int, ...]:
    """The context buckets (tokens) a selecting graph is captured for,
    ascending. Past the largest one a step runs eagerly. Empty when the
    family is off. Read per call so a test can set the env."""
    if not select_graphs_on():
        return ()
    raw = os.environ.get("TND_V4_SELECT_GRAPH_CTX")
    if not raw:
        return _SELECT_CTX_DEFAULT
    return tuple(sorted(int(v) for v in raw.split(",") if v.strip()))


def _host_ints(values, dev) -> torch.Tensor:
    """Host ints as an int64 tensor on ``dev``, copied without stalling the host.

    ``torch.tensor(list, device=cuda)`` copies from pageable memory, and CUDA runs
    a pageable host-to-device copy only after the stream has drained: the host
    stops queuing until every kernel queued before it has run. In a step that
    queues a prompt chunk and then builds a row index, that is the whole chunk.
    nsys on a B300, one 16,384-row chunk at 98,304 context: a plain mixed step
    waited 83.9 ms behind a 200-byte copy
    (an nsys trace of an MTP chunk probe, 2026-11-16). `_to_device` goes through pinned memory as a non-blocking copy."""
    from tnd.models.deepseek_v4_attention import _to_device
    return _to_device(torch.tensor(values, dtype=torch.long), dev)


def _dg_num_sms():
    """DeepGEMM's SM count (a kernel parameter of every DeepGEMM warm-up), or None."""
    try:
        import deep_gemm
        return int(deep_gemm.get_num_sms())
    except Exception:  # noqa: BLE001 -- no DeepGEMM
        return None


def _warm_code(*mods) -> list:
    """The code key of a DeepGEMM warm-up's startup-cache entry: the warm-up itself (this
    module), the modules whose kernels it calls, and the cache's warm-set rule."""
    return [__file__, "tnd.startup_cache", *mods]


def _row_runs(rows) -> list:
    """``[1, 2, 3, 7, 8]`` -> ``[[1, 3], [7, 8]]``: a row list as inclusive runs (a short key)."""
    out = []
    for r in rows:
        if out and r == out[-1][1] + 1:
            out[-1][1] = r
        else:
            out.append([r, r])
    return out


def _cached_prices(model, name: str, inputs: dict, measure) -> list:
    """``[(rows, ms)]`` eager price points of a graph family, from the startup cache when this
    server's key has them (`tnd.startup_cache.measured`), else measured and written. The key
    holds the whole ``tnd`` package, every set ``TND_*`` flag but the per-run ones, the model's
    config and the family's shape. Not cached under EP or TP: there the eager forward exchanges
    with the peers, and a rank that skips it would leave them waiting."""
    from tnd import startup_cache as sc
    from tnd.config import ep_world_size, tp_world_size
    if ep_world_size() > 1 or tp_world_size() > 1:
        return measure()
    dev = model.stack.lm_head.weight.device
    full = dict(inputs, model=type(model).__name__,
                config=sc.config_digest(getattr(model, "_config", None)),
                max_seq_len=int(getattr(model, "max_seq_len", 0) or 0),
                rope_seq_len=int(getattr(model, "rope_seq_len", 0) or 0))
    return sc.measured(name, full, measure, code=sc.tnd_package_files(),
                       env_names=sc.server_env_names(),
                       encode=lambda pts: [[int(n), float(ms)] for n, ms in pts],
                       decode=lambda js: [(int(n), float(ms)) for n, ms in js], device=dev,
                       describe=", ".join(f"{k}={v}" for k, v in inputs.items()
                                          if k in ("rows", "C", "kmax", "sizes")))


def _agree_warm_set(exchange, dev):
    """The ``agree`` of `tnd.startup_cache.warmed_rows` under expert parallelism: True only
    when every rank hit with the same warm set (CRC-32 of its rows), so every rank makes the
    same collective calls. ``exchange`` None (one rank): always True."""
    import json
    import zlib

    def agree(hit, rows):
        if exchange is None:
            return True
        from tnd._ep_load_agree import _rows
        crc = zlib.crc32(json.dumps(rows or []).encode()) & 0x7FFFFFFF
        got = _rows(exchange, [1 if hit else 0, crc], dev)
        return all(r[0] for r in got) and len({r[1] for r in got}) == 1
    return agree


def _check_sample_rows(sample_indices, want: int) -> None:
    """`V4ForCausalLM.forward(sample_indices=...)` builds its compact result from the
    request layout alone: one row per request, two per MTP verify request. A runner
    that asks for any other row count gets an error, not logits for the wrong rows.
    Reads the tensor's shape only (no device read)."""
    if sample_indices is not None and int(sample_indices.shape[0]) != want:
        raise ValueError(
            f"V4ForCausalLM returns one logit row per request (two per MTP verify "
            f"request), {want} for this step; the runner asked for "
            f"{int(sample_indices.shape[0])} rows")


def _pick_decode_rows(logits, B: int, nv: int, short: bool):
    """The sampled rows of B two-position decode rows, interleaved ``[2B, V]``: the
    first ``B - nv`` padded (their first row), the last ``nv`` verify rows (``short``:
    their second row; compact: both). With no padded row, views."""
    p = B - nv
    v = logits.view(B, 2, -1)
    if short:
        return v[:, 1] if p == 0 else torch.cat([v[:p, 0], v[p:, 1]])
    return logits if p == 0 else torch.cat([v[:p, 0], logits[2 * p:]])


def _out_last(qsl, i: int, compact: bool) -> int:
    """Where request ``i``'s sampled row lands in a step's logits: row ``i`` of the
    compact result, else its last flat row ``qsl[i+1] - 1``."""
    return i if compact else int(qsl[i + 1]) - 1


def _bucket_up(v: int, buckets) -> int | None:
    """The smallest bucket >= v, or None when v exceeds every bucket."""
    for b in buckets:
        if b >= v:
            return b
    return None


def graph_shapes(s_buckets=None, b_buckets=_PF_GRAPH_B_BUCKETS,
                 max_tokens: int = _PF_GRAPH_MAX_TOKENS,
                 budget: int | None = None) -> list[tuple[int, int]]:
    """Every ``(B, S)`` a prefill graph is captured for, largest padded batch
    first (the pool grows once).

    A shape is admitted when its padded batch fits ``max_tokens``, OR when it is
    SINGLE-ROW and no longer than the prefill budget. The second rule is what lets
    a full-budget first chunk replay: that chunk is one prompt that took the whole
    step's budget, so the shape it needs is ``(1, budget)``. Raising ``max_tokens``
    to the budget instead would also admit ``(4, 2048)``, ``(2, 4096)`` and the
    rest -- nine more shapes at budget 8,192 against four, each up to the same
    padded size, for batches the measurement never asked for.
    """
    if s_buckets is None:
        s_buckets = prefill_graph_s_buckets(budget)
    single = prefill_graph_budget() if budget is None else int(budget)
    shapes = [(b, s_) for s_ in s_buckets for b in b_buckets
              if b * s_ <= max_tokens or (b == 1 and s_ <= single)]
    shapes.sort(key=lambda t: (-t[0] * t[1], -t[1]))
    return shapes


def plan_graph_groups(rows, shapes, floor: int = _PF_GRAPH_FLOOR_TOKENS,
                      max_step_tokens: int | None = None,
                      max_extra_pad: int | None = None):
    """Split a step's prompts ``[(row, length), ...]`` into graph replays.

    Returns ``(groups, eager)``: ``groups`` is a list of ``(rows, B, S)`` --
    the rows to run in ONE replay of the graph captured for ``(B, S)`` -- and
    ``eager`` the rows no graph fits (longer than the largest ``S``). Every row
    is returned as ``eager`` when the plan's padded tokens exceed
    ``max_step_tokens`` (default `prefill_graph_max_step_tokens`: the step is
    GPU-bound in either form) or exceed what the eager grouping
    (`_prefill_groups`) would pad by more than ``max_extra_pad`` tokens
    (default `_PF_GRAPH_MAX_EXTRA_PAD_TOKENS`: the padding costs more GPU time
    than the host time a graph saves).

    Longest first; groups are consecutive runs of that order, chosen by a
    dynamic programme minimising the sum over groups of ``floor + B * S``
    (the padded work of a replay plus its fixed price, both in tokens). A pad
    token inside a graph is real GPU work, so five 300-token prompts as one
    ``(8, 384)`` replay (1,572 pads) lose to ``(4, 384) + (1, 384)`` (420); the
    DP finds that split. Pure Python over at most a few dozen prompts.
    """
    shape_set = set(shapes)
    s_buckets = sorted({s_ for _, s_ in shapes})
    b_buckets = sorted({b for b, _ in shapes})
    order = sorted(rows, key=lambda t: -t[1])
    eager = [r for r, n in order if n < 1 or _bucket_up(n, s_buckets) is None]
    order = [(r, n) for r, n in order if not (n < 1 or _bucket_up(n, s_buckets) is None)]
    n = len(order)
    if n == 0:
        return [], eager
    INF = float("inf")
    best = [INF] * (n + 1)
    cut = [-1] * (n + 1)
    best[0] = 0.0
    for i in range(1, n + 1):
        for j in range(i - 1, -1, -1):          # group = order[j:i]; its longest is order[j]
            S = _bucket_up(order[j][1], s_buckets)
            B = _bucket_up(i - j, b_buckets)
            if B is None or (B, S) not in shape_set:
                break                             # more rows only widens B: no fit further back
            c = best[j] + floor + B * S
            if c < best[i]:
                best[i], cut[i] = c, j
    if best[n] == INF:                            # unreachable while every single prompt fits a shape
        return [], eager + [r for r, _ in order]
    groups = []
    i = n
    while i > 0:
        j = cut[i]
        seg = order[j:i]
        groups.append(([r for r, _ in seg], _bucket_up(i - j, b_buckets),
                       _bucket_up(seg[0][1], s_buckets)))
        i = j
    groups.reverse()
    cap = prefill_graph_max_step_tokens() if max_step_tokens is None else max_step_tokens
    extra_cap = _PF_GRAPH_MAX_EXTRA_PAD_TOKENS if max_extra_pad is None else max_extra_pad
    plan_tokens = sum(B * S for _, B, S in groups)
    by_row = dict(order)
    eager_tokens = sum(len(g) * max(by_row[r] for r in g) for g in _prefill_groups(order))
    if plan_tokens > cap or plan_tokens - eager_tokens > extra_cap:
        return [], eager + [r for r, _ in order]
    return groups, eager


# ---- the graphs under the EP convoy -------------------------------------------
#
# On a convoy step every rank runs the group-agreed forwards with every MoE
# dispatch padded to one row count, so each call's M = rows * top_k matches
# across ranks (LOCKSTEP-M). A graph bakes that row count in (`V4MoE._ep_pad_rows`
# is a Python int at capture), so a replayable step pads to a value from a
# small grid -- T_pad = the smallest grid value >= T_group -- and the graphs are
# keyed (S, T_pad). THE PAD RULE IS A PURE FUNCTION OF GROUP-AGREED AND STATIC
# DATA (T_group, the S grid, the dispatcher's bound, the flag), never of whether
# THIS rank's capture succeeded: a rank whose capture failed pads to the same
# T_pad and runs its forwards eagerly, and the group's M sequence still matches.

def ep_pad_grid(bound: int, s_buckets=None) -> list:
    """The row counts a convoy step's dispatches may be padded to: the S grid,
    continued past its top in the same 1.5x / 1.33x alternation (2048, 3072, 4096,
    6144, 8192, ...) up to the dispatcher's ``bound`` (its ``max_tokens()``), plus
    the bound itself so every T_group the scheduler can emit has a target. The
    continuation keeps the pad overhead below 1.5x on steps wider than the S
    grid; without it a 2,100-token step would pad to the bound."""
    s_buckets = prefill_graph_s_buckets() if s_buckets is None else s_buckets
    bound = int(bound)
    grid = sorted({int(v) for v in s_buckets if int(v) <= bound})
    if grid:
        prev, cur = (grid[-2], grid[-1]) if len(grid) > 1 else (None, grid[-1])
        while True:
            nxt = cur * 4 // 3 if (prev is not None and cur == prev * 3 // 2) else cur * 3 // 2
            nxt -= nxt % 64                          # keep the grid on a kernel-friendly stride
            if nxt <= cur or nxt > bound:
                break
            grid.append(nxt)
            prev, cur = cur, nxt
    return sorted(set(grid) | {bound})


def ep_pad_target(tokens: int, bound: int, s_buckets=None) -> int:
    """T_pad for a convoy step with ``T_group = tokens``: the smallest grid value
    >= tokens. Past the bound it is ``tokens`` itself -- the C++ capacity check
    then refuses the dispatch loudly, exactly as before."""
    return _bucket_up(int(tokens), ep_pad_grid(bound, s_buckets)) or int(tokens)


def lockstep_graph_shapes(bound: int, s_buckets=None) -> list:
    """Every ``(1, S, T_pad)`` graph the convoy family captures: one row per
    forward (the convoy agreed a row count, not a grouping), ``S`` from the grid,
    ``T_pad`` from `ep_pad_grid`, ``S <= T_pad``. Largest first."""
    s_buckets = prefill_graph_s_buckets() if s_buckets is None else s_buckets
    shapes = [(1, int(s_), t) for t in ep_pad_grid(bound, s_buckets)
              for s_ in s_buckets if int(s_) <= t]
    shapes.sort(key=lambda x: (-x[2], -x[1]))
    return shapes


@contextlib.contextmanager
def _pad_rows(model, pad):
    """Set ``_ep_pad_rows = pad`` on every EP MoE for the duration (a capture's
    warmups and recording), restoring None after.

    With MTP under expert parallelism the MTP block's FFN exchanges too
    (`V4ForCausalLM._ep_mtp_moe`). It pads to ``W_mtp = _decode_pad(pad)``, as the
    MTP convoy step pads it (`_lockstep_mtp_step`), so a verify graph captured at
    ``pad = 2 Bb`` holds the same two widths an eager verify forward at
    ``T_group = 2 Bb`` uses (E4 of). Without an
    exchanging MTP FFN (MTP off, one GPU) nothing changes."""
    moes = list(model._ep_moes()) if pad is not None else []
    mtp_of = getattr(model, "_ep_mtp_moe", None)
    mtp = mtp_of() if (pad is not None and moes and callable(mtp_of)) else None
    for m in moes:
        m._ep_pad_rows = pad
    if mtp is not None:
        mtp._ep_pad_rows = model._decode_pad(pad)
    try:
        yield
    finally:
        for m in moes:
            m._ep_pad_rows = None
        if mtp is not None:
            mtp._ep_pad_rows = None


def fi_warm_shapes(buckets, top_k: int, spec_active: bool, ep_world: int,
                   max_tokens: int, ep_attached: bool | None = None,
                   bounded: bool = True) -> list[tuple[int, int]]:
    """Every `(rows, top_k)` shape FlashInfer's fused MoE meets inside a captured
    decode step, sorted. Pure, so the shape rule is testable without a GPU.

    Non-EP: `bucket` tokens, `top_k` slots each; with speculative decoding the
    two-row verify step doubles the tokens. With an EP dispatcher attached
    (``ep_attached``; default: ``ep_world > 1``) `V4MoE._forward_ep` feeds the
    kernel the dispatched packet with ONE expert per row, and the packet is
    ``world * M`` rows where ``M = T * top_k`` (`ep_dispatcher.cpp:289,334` --
    `c_step = T * top_k`, the view is ``[N * c_step, hidden]``), so the EP shapes
    are ``(ep_world * tokens * top_k, 1)``. Until 2026-09-27 this warmed
    ``ep_world * tokens`` -- top_k times too few rows -- and nothing at all at
    world 1, so the real packet shape was first met INSIDE the decode capture,
    where FlashInfer's first-call path copies an unpinned host tensor:
    ``Cannot copy between CPU and CUDA tensors during CUDA graph capture``, the
    first bucket's capture failed, and every later bucket cascaded on the
    poisoned pool (8xH200 EP8 on 2026-09-25, 1xB300 EP1 on 2026-09-27).

    ``bounded``: refuse a packet wider than ``max_tokens``
    (`TND_V4_MOE_FI_MAX_TOKENS`) at init. That bound is the opt-in stateful
    wrapper's ``max_num_tokens`` (`TND_V4_MOE_FI_WRAPPER=1`); the default
    functional entry records its allocations in the capture's pool and has no
    workspace to exceed, so the caller passes ``bounded`` only for the wrapper.
    """
    base = {int(b) for b in buckets}
    tokens = set(base)
    if spec_active:
        tokens |= {2 * t for t in tokens}
    shapes = {(t, int(top_k)) for t in tokens}
    ep = (int(ep_world) > 1) if ep_attached is None else bool(ep_attached)
    if ep:
        ep_rows = {int(ep_world) * t * int(top_k) for t in tokens}
        if bounded:
            too_wide = sorted(r for r in ep_rows if r > int(max_tokens))
            if too_wide:
                t = too_wide[0] // (int(ep_world) * int(top_k))
                # Under MTP a verify step runs two rows per sequence, so the packet of a
                # bucket b is the packet of 2b tokens (pairs; MTP under EP, E3b of
                #). Name that cause when it is the one.
                why = (f"bucket {t // 2} doubled by MTP's verify rows (two rows per "
                       f"sequence) = {t} tokens"
                       if spec_active and t not in base else f"bucket {t}")
                raise ValueError(
                    f"EP packet of {too_wide[0]} rows (ep_world={ep_world} x {why} x "
                    f"top_k={top_k}) exceeds TND_V4_MOE_FI_MAX_TOKENS={max_tokens}; raise it "
                    f"or shrink the largest decode bucket")
        shapes |= {(r, 1) for r in ep_rows}
    return sorted(shapes)


def _even_layer_indices(total: int, limit: int) -> list[int]:
    """Pick up to ``limit`` evenly spaced, endpoint-inclusive indices from ``range(total)``."""
    total, limit = int(total), int(limit)
    if total <= 0 or limit <= 0:
        return []
    if total <= limit:
        return list(range(total))
    if limit == 1:
        return [0]
    return [round(i * (total - 1) / (limit - 1)) for i in range(limit)]


def _sample_layers_even(chunks: list[torch.Tensor], max_entries: int, *,
                        empty_width: int, dtype, device) -> torch.Tensor:
    """Select up to ``max_entries`` rows evenly across non-empty per-layer tensors.

    Avoids early-layer bias where flattening ``[layers, nb, P, W]`` and slicing
    ``[:max_entries]`` samples only layer 0. When ``len(chunks) > max_entries``,
    picks endpoint-inclusive layer indices (including both first and last active
    layer). Sparse layers yield all their rows and their unused quota is
    redistributed evenly to the remaining layers."""
    limit = int(max_entries)
    if limit <= 0 or not chunks:
        return torch.zeros((0, int(empty_width)), dtype=dtype, device=device)
    if len(chunks) > limit:
        picks = _even_layer_indices(len(chunks), limit)
        return torch.cat([chunks[i][:1] for i in picks], dim=0)
    order = sorted(range(len(chunks)), key=lambda i: int(chunks[i].shape[0]))
    take = [0] * len(chunks)
    rem = limit
    for pos, idx in enumerate(order):
        left = len(order) - pos
        share = max(1, rem // left) if rem >= left else (1 if rem > 0 else 0)
        n = min(int(chunks[idx].shape[0]), share)
        take[idx] = n
        rem -= n
    return torch.cat([c[:n] for c, n in zip(chunks, take) if n > 0], dim=0)


def packed_lane_rows(entries, max_entries: int = 4096):
    """Nonzero entry rows of a lane stored in a compact format, read back through
    the lane's own ``load``, sampled evenly across all layers.

    `_PackedEntries` (`tnd.models.deepseek_v4_paged_compressor`) is not a tensor: it
    carries no ``reshape``, so `V4ForCausalLM.kv_lane_samples` cannot flatten it the
    way it flattens a native arena. It is indexed as ``entries[layer, blocks,
    offsets]`` and unpacks on read.

    Returns ``[N, width]`` with ``N <= max_entries``, empty before any write.
    """
    lane = entries.lane
    dev = lane.data.device
    limit = int(max_entries)
    if limit <= 0:
        return torch.zeros((0, int(lane.width)), dtype=lane.dtype, device=dev)
    epb = max(int(lane.entries_per_block), 1)
    n_layers = int(lane.layers)
    # Read at most 4x the rows asked for from the block prefix, so a sparsely
    # written arena still yields a sample without walking every block.
    want_blocks = max(1, -(-limit // epb)) * 4
    nb = min(int(lane.num_blocks), want_blocks)
    b = torch.arange(nb, device=dev).repeat_interleave(epb)
    e = torch.arange(epb, device=dev).repeat(nb)
    layer_ids = _even_layer_indices(n_layers, limit)
    chunks = []
    for layer in layer_ids:
        x = entries[layer, b, e]
        x = x[(x != 0).any(-1)]
        if x.shape[0]:
            chunks.append(x)
    return _sample_layers_even(chunks, limit, empty_width=int(lane.width),
                               dtype=lane.dtype, device=dev)



class V4ForCausalLM(nn.Module):
    """`V4LayerStack` behind ModelRunner's forward contract."""

    # CUDA GRAPH, on a measurement this time. #759 set `supports_cuda_graph =
    # True` on static shapes alone and every capture failed on the real model
    # (v80: 558 failures in one run, batch-1 step 507 vs 187 ms). Shapes are
    # necessary, not sufficient; capture also needs NO device->host read and
    # NO unpinned host->device copy inside the captured region. Both have been
    # removed from the pure-decode path (`_decode_paged`):
    #   * row indices come from `torch.arange` on the device, not from
    #     `torch.tensor(list)`;
    #   * `plan` / `plan_window` run graph_safe (bounds checks are clamps, no
    #     `int(x.max())`), the window width is always window_size;
    #   * the per-expert MoE loop reads `bincount().tolist()` every layer, so
    #     capture requires the STACKED experts -- hence the property.
    # A graph is captured with dummy rows (block_table 0, slot -1); those rows
    # are redirected to a trash block so the warmup never touches live state.
    #
    # The captured step cannot SELECT: the indexer's gather is dynamic (every
    # entry, to choose 512). A CSA layer holds (pos + 1) // ratio entries, so
    # selection starts at the first position with index_topk + 1 of them --
    # a context of (index_topk + 1) * ratio tokens, 2,052 on V4-Flash. (The
    # window does not enter: it coexists with the entries, it does not consume
    # them.) Steps whose longest context is at least that run eager;
    # `cuda_graph_ok(max_seq_len)` tells the runner from a host int it has.
    # The runner's chunk-safety guard (model_runner.py, "chunked/context
    # prefill rows require the FlashInfer paged-prefill backend") protects
    # models whose prefill attention is prefix-blind. V4 owns its attention and
    # routes a context row (kv_len > q_len) through its own token loop -- see
    # `_forward_paged` -- so the guard must let it through.
    handles_context_prefill = True
    # The prefill layer loops fire the serve loop's early collect after a few
    # layers (tnd/step_hooks.py, V4LayerStack._prefill_layers_*)
    fires_early_collect = True
    # Counts its own eager and replayed forwards in `tnd.graph_fit.GRAPH_HITS`
    # (`_decode_rows`, `_forward_paged`); the model runner counts only its own
    # decode-graph replays for this model.
    records_graph_hits = True
    # The model runner hands the step's host row offsets and positions
    # (`_host_rows`, numpy) before each eager forward, so `forward` and
    # `_forward_paged` never read them back from the device. None: read them.
    # The same for the verify mask (`_host_verify_mask`, read by `_host_mask`).
    takes_host_rows = True
    _host_rows = None
    _host_verify_mask = None
    # The async verify step's shift carry as the runner hands it
    # (`spec_carry_host`, model_runner.py): ``(write, row_shift_from_carry)``,
    # or None on every other step (the async MTP
    # reserve-for-accept fix-up). Read by `_pairs_into` and `_verify_only_step` (`_verify_carry`).
    _spec_carry = None
    # A pure-decode step's block table may come with only the columns up to each row's
    # last block current (`model_runner.narrow_bt_on`): every decode reader here takes a
    # row's columns from its position (window plan, selected entries) or masks the lanes
    # past its count (planned entries, the indexer's `n_vis`, `v4_index_dg`'s `blk < n_blk`),
    # so a stale column is read only under a mask, as the block manager's own rows allow.
    narrow_block_table_ok = True
    # SAMPLED ROWS ONLY (V4 cold-TTFT work, change 2). The model runner sets
    # `sampled_rows_only` (`tnd.model_runner.select_sampled_logits`): the one-GPU forward then
    # returns ``[n_seqs, vocab]``, each sequence's last row in batch order, instead of
    # ``[T, vocab]`` of which it wrote one row per sequence. On V4-Flash the full buffer
    # of a 16,512-row step is 16,512 x 129,280 bf16 = 3.97 GiB, every byte of it in the
    # prompt-step transient the KV pool gives up. A caller that does not set it (tests,
    # benchmarks) gets the full layout. Under MTP every step takes the short result: a
    # verify request's row is its last (the draft row), the row the batch assembler
    # names in ``sample_indices`` (`_pairs_into`, `_ragged_spec_rows`). The accept
    # decision never reads the result: it comes from `take_spec_accept`.
    supports_sampled_rows = True
    sampled_rows_only = False

    # No prefill graphs until `capture_prefill_graphs` builds them (`__init__`
    # sets None as well). The class default keeps a runner that was built
    # without `__init__` on the eager prefill instead of raising AttributeError.
    _pf_graphs = None
    # Chunk 2+ graphs (`_ChunkGraphSet`, `TND_V4_CHUNK_GRAPHS`): the same rule.
    # `_forward_paged` reads it on every step, so a runner built without
    # `__init__` (the EP lockstep tests) must find None, not AttributeError.
    _chunk_graphs = None
    # This model's decode graphs (`_SelectGraphs`): the non-selecting lane, plus the
    # selecting lanes with `TND_V4_SELECT_GRAPHS=1`. Built by
    # `prepare_for_graph_capture`; every key captured at load
    # (`capture_select_graphs`), a key missed there on first use.
    _select_graphs = None
    # TND_V4_FFN=mega on one GPU: the selecting graphs the PREFILL side of a mixed step
    # replays for its 1-token rows, captured with Mega MoE buffer P (`_make_select_graphs_p`)
    _select_graphs_p = None
    _mega_ctx = None
    _mega_decode_rows = 0
    # The pinned host copy of the indexer lane's `select_faults`, queued behind
    # every selecting replay (`_queue_select_faults`); None until the first.
    _select_faults_host = None
    # An async verify step's slot (0 or 1), handed over by the runner like
    # `_spec_carry` (`SPEC_ASYNC_SLOT`), else None. Its selecting replays queue
    # their copy into `_select_faults_slots[slot]`, which the runner's collect
    # of that slot checks (`check_async_select_faults`, plan-2026-11-15 A5).
    _select_faults_slot = None
    _select_faults_slots = None
    # Pinned host copies of plane-addressed compressors' `state_faults`, queued behind
    # every replay/step (`_queue_state_faults`) and checked without sync in `check_deferred`,
    # `_check_select_faults`, and `check_async_select_faults`. Non-verify calls pull from
    # a small reusable `(host, event)` pool so dual-stream overlap and pipelined async steps
    # never race on one buffer or starve behind a later step's event.
    _state_faults_free = None
    _state_faults_inflight = None
    _state_faults_slots = None
    _state_faults_slot_evs = None
    _state_faults_slot_pending = None
    # THE GRAPH PLAN of the current step (`tnd.graph_family.StepPlan`), set by the
    # model runner before each forward; None without a planner. The decode rows
    # (`_decode_rows`) and the later-chunk rows (`_forward_paged`) execute it.
    _step_plan = None

    # SPECULATIVE DECODING WITH THE MTP HEAD. Built with the MTP block
    # (`TND_V4_MTP=1`, `tnd.serve --mtp-speculative`) the model drafts for
    # itself: every step ends with the MTP block over its rows, and the draft
    # for each sequence's next step waits on the device (`_spec_draft`, indexed
    # by the request's slot, `_spec_key`). The verify step is `_decode_pairs`:
    # two rows per sequence -- the emitted token and the draft -- in ONE
    # forward of the stack, row group 0 restoring the compressor accumulators
    # when `_spec_reject[slot]` is set (the shadow rows of
    # `V4PagedCompressor.alloc_shadow`). The flag means "this slot's next row
    # restores from the shadow": set by a rejected draft (`_verify_accept`)
    # and by an accepted draft the host did not commit (`mark_spec_rollback`;
    # on the async serve loop only for a request that keeps running on that
    # slot, `ServeLoop::mark_surviving_cuts_`, so early collect cannot mark a
    # slot's new owner after its seed);
    # cleared for a newly admitted row (`_clear_admitted_reject`). The runner's spec
    # callers see the usual contract: `is_spec_verify` in, logits out, plus
    # `take_spec_accept()` for the accept decision the step made on the device
    # (M1a) and `take_spec_drafts()` for the drafts it verified.
    @property
    def handles_spec_verify(self) -> bool:
        return self.stack.mtp is not None

    @property
    def spec_active(self) -> bool:
        return self.stack.mtp is not None

    # THE STEP'S STRUCTURAL ANSWERS ARE MEMOISED. `graph_ctx_limit`, `_indexed_ratio` and
    # `supports_cuda_graph` walk the 43 layers through nn.Module attribute lookups, and a
    # decode step asked them 9 times (`select_kmax_for` read the limit once per context
    # bucket): ~0.4 ms of host time a step before the graph launch, with the GPU idle (1x B200
    # census host profile, V4 decode-step gap row H2). Each answer is kept per
    # layer list (`_structure_key`); `supports_cuda_graph` keeps only True, which loading the
    # stacked experts can still turn on.
    def _structure_key(self):
        blocks = self.stack.blocks
        return id(blocks), len(blocks), id(self.stack.mtp)

    def _memo(self, name: str, compute):
        key = self._structure_key()
        got = self.__dict__.get(name)
        if got is not None and got[0] == key:
            return got[1]
        val = compute()
        self.__dict__[name] = (key, val)
        return val

    @property
    def supports_cuda_graph(self) -> bool:
        key = self._structure_key()
        got = self.__dict__.get("_supports_graph_memo")
        if got is not None and got == key:
            return True
        blocks = list(self.stack.blocks) + ([self.stack.mtp] if self.stack.mtp is not None else [])
        ok = all(getattr(b.ffn, "stacked", False) for b in blocks)
        if ok:
            self.__dict__["_supports_graph_memo"] = key
        return ok

    @property
    def graph_ctx_limit(self) -> int:
        """Longest context (tokens, = position + 1) a captured decode step may
        serve: up to it every CSA layer holds <= index_topk entries, so no
        selection happens. Entries at position p: (p + 1) // ratio; the
        (index_topk + 1)-th appears at context (index_topk + 1) * ratio, so the
        limit is one token short of that. Memoised per layer list."""
        def compute():
            lim = None
            for b in self.stack.blocks:
                idx = getattr(b.attn, "indexer", None)
                if idx is not None:
                    c = (idx.index_topk + 1) * b.attn.compress_ratio - 1
                    lim = c if lim is None else min(lim, c)
            return lim if lim is not None else 1 << 30
        return self._memo("_ctx_limit_memo", compute)

    def cuda_graph_ok(self, max_seq_len: int) -> bool:
        """May THIS decode step run as a captured graph? Host-side, no sync.

        This answers for the model runner's own decode graphs, which never
        select. A step past the limit still replays a graph when its context
        fits a selecting bucket (`select_kmax_for`), but that graph belongs to
        this model (`_SelectGraphs`), so the runner's contract is unchanged.

        Slot-keyed MTP does not refuse these graphs. They take the request
        slots as an input: `CUDAGraphRunner._capture_spec_kwargs` records every
        dummy row with the trash slot, and `_populate_spec_slots` writes each
        real row's slot before a replay. 18be8392 refused them here when they
        had no slot input."""
        return self.plain_graph_ctx_ok(max_seq_len)

    def plain_graph_ctx_ok(self, max_seq_len: int) -> bool:
        """Does a NON-selecting captured graph cover a step of this context?
        Host-side, no sync. `cuda_graph_ok` (the runner's decode graphs) and
        this model's own verify graphs (`_VerifyGraphs`) both ask this."""
        return self.supports_cuda_graph and int(max_seq_len) <= self.graph_ctx_limit

    def _verify_graph_kmax(self, max_seq_len: int):
        """``(replay, kmax)`` for a verify step whose rows fit a captured bucket.
        Under the limit the non-selecting verify graph replays (``kmax`` None).
        Past it, a selecting bucket must hold the context. The verify graph takes
        ``spec_slots``, like the runner's decode graphs."""
        if self.plain_graph_ctx_ok(max_seq_len):
            return True, None
        kmax = self.select_kmax_for(max_seq_len)
        return (kmax is not None and self._comps is not None and "index" in self._comps), kmax

    def _decode_graph_kmax(self, max_seq_len: int):
        """``(replay, kmax)``: the `_SelectGraphs` lane for a step of 1-token decode
        rows whose longest context is ``max_seq_len``. Host-side, no sync.

        ``0 < max_seq_len <= graph_ctx_limit``: the non-selecting lane (``kmax``
        None). ``max_seq_len`` 0 means the caller gave no bound (`warm_decode_eager`,
        the 1-token rows beside MTP rows in `_forward_paged`): no lane, the step runs
        eagerly. A missing key would otherwise be captured on first use
        (`_SelectGraphs.run`). With MTP on and pad mode (`mtp_skips_load_decode_graphs`:
        one GPU, or EP with peers) the non-selecting lane is never captured
        at load, and a 1-token row under the limit runs eagerly instead of
        capturing one mid-serving. Past the limit: the selecting lane
        `select_kmax_for` gives, which needs the indexer's lane bound."""
        n = int(max_seq_len)
        if n > 0 and self.plain_graph_ctx_ok(n):
            # MTP off reads one attribute here; the layer walk runs only with MTP on
            if self.spec_active and self.mtp_skips_load_decode_graphs():
                return False, None
            return True, None
        kmax = self.select_kmax_for(n)
        return (kmax is not None and self._comps is not None and "index" in self._comps), kmax

    def select_kmax_for(self, max_seq_len: int) -> int | None:
        """The indexer lane's static width for a captured SELECTING step, or
        None when the step must stay eager. Host-side, no sync.

        The step's context goes to the smallest bucket of `select_ctx_buckets()`
        that holds it; the lane then gathers ``bucket // ratio`` entries, which
        is every entry a sequence of that context can have (entries at
        position p: (p + 1) // ratio). None under the limit (nothing to
        select), past the largest bucket, or when the model cannot capture."""
        n = int(max_seq_len)
        limit = self.graph_ctx_limit
        if not self.supports_cuda_graph or n <= limit:
            return None
        ratio = self._indexed_ratio()
        buckets = select_ctx_buckets()
        for b in buckets:
            if b > limit and b >= n:
                return b // ratio
        if buckets and not getattr(self, "_select_past_logged", False):
            # Said once per process: a step past the largest bucket decodes
            # eagerly, and the throughput it gets is the eager step's.
            self._select_past_logged = True
            logger.info("V4 decode context %d is past the largest selecting-graph bucket %d; "
                        "such steps run eagerly (TND_V4_SELECT_GRAPH_CTX)", n, buckets[-1])
        return None

    def warm_kernel_variants(self, device, *, block_size: int, max_blocks_per_seq: int,
                             max_rows: int, max_tokens: int) -> str:
        """Compile, before the server is ready, the Triton variants a served step can launch
        that no load-time step reaches (`tnd.kernels.v4_variant_warm`: the top-k, index-table
        and argmax buckets, the ragged step's selecting decode score, the FP8 de-rotation's
        tiles, the mHC pairs' forms). Its geometry is this model's indexer, layers and mHC
        parameters and the runner's pool. Returns the summary line."""
        from tnd.kernels import v4_variant_warm as vw
        blocks = list(self.stack.blocks)
        idx = next((b.attn.indexer for b in blocks
                    if getattr(b.attn, "indexer", None) is not None), None)
        if idx is None:
            return "kernel variant warm: not run (no layer has a lightning indexer)"
        ratios = [int(getattr(b.attn, "compress_ratio", 0) or 0) for b in blocks]
        a, b0 = blocks[0].attn, blocks[0]
        # the first layer's mHC parameters: the kernels' constexprs (the Sinkhorn count, the
        # epsilons) and dtypes are every layer's
        from tnd.kernels.v4_mhc_fused import mhc_tiled_on, nsplit_for
        hc_mult = int(b0.hc_mult)
        hc_dim = int(b0.hc_attn_fn.shape[1]) // hc_mult
        hc = {"fn": b0.hc_attn_fn, "scale": b0.hc_attn_scale, "base": b0.hc_attn_base,
              "norm_weight": b0.attn_norm_weight, "hc_mult": hc_mult,
              "iters": int(b0.hc_sinkhorn_iters), "norm_eps": float(b0.norm_eps),
              "hc_eps": float(b0.hc_eps)}
        g = vw.Geometry(heads=int(idx.n_heads), dim=int(idx.head_dim), topk=int(idx.index_topk),
                        ratio=self._indexed_ratio(), max_ratio=max(ratios),
                        block_size=int(block_size),
                        max_ctx=int(max_blocks_per_seq) * int(block_size),
                        window=int(a.window_size), attn_heads=int(a.n_heads),
                        head_dim=int(a.head_dim), rope_dim=int(a.rope_head_dim),
                        hc_dim=hc_dim,
                        hc_tiled=mhc_tiled_on() and hc_dim // nsplit_for(hc_dim) >= 16,
                        vocab=int(self.vocab_size),
                        max_rows=max(int(max_rows), 1), max_tokens=max(int(max_tokens), 1))
        bt_dtype = self._bt_like[1] if self._bt_like is not None else torch.int64
        return vw.run(g, device, bt_dtype=bt_dtype, hc=hc)

    def _indexed_ratio(self) -> int:
        """The compression ratio of the layers with a lightning indexer (4 on
        V4-Flash). The indexer lane is planned at this ratio. Memoised per layer list."""
        def compute():
            rs = {int(b.attn.compress_ratio) for b in self.stack.blocks
                  if getattr(b.attn, "indexer", None) is not None}
            if len(rs) != 1:
                raise ValueError(f"indexed layers must share one compression ratio, got {sorted(rs)}")
            return rs.pop()
        return self._memo("_ratio_memo", compute)

    def __init__(self, config, *, max_seq_len: int | None = None,
                 decode_state_seq_len: int = 4096, dtype=None,
                 packed_experts: bool = True):
        super().__init__()
        from tnd.models.deepseek_v4 import v4_field, build_v4_stack
        # THE ROPE TABLES MUST COVER THE MODEL'S CONTEXT, NOT A ROUND NUMBER.
        #
        # This defaulted to 4096, so `freqs_cis` was built for 4096 positions
        # while V4-Flash declares max_position_embeddings = 1,048,576 (YaRN,
        # 65536 x 16). Any prompt past 4096 died on a reshape:
        #
        #   RuntimeError: shape '[1, 8192, 1, 32]' is invalid for input of
        #                 size 131072          (= 4096 x 32)
        #
        # which is a hard ceiling on the whole point of this architecture. The
        # tables are cheap: 1M positions is 256 MiB per table, 0.2% of a B300.
        #
        # `decode_state_seq_len` is DELIBERATELY SEPARATE. It bounds the
        # stateful path's per-sequence compressed buffer, which is sized
        # `max_seq_len // ratio` -- at 1M and ratio 4 that is 5.6 GiB PER
        # SEQUENCE. The paged path never allocates it, so the two limits have
        # nothing to do with each other and must not share a knob.
        if max_seq_len is None:
            max_seq_len = int(v4_field(config, "max_position_embeddings", 4096))
        self._config = config
        self.stack = build_v4_stack(config, max_seq_len=max_seq_len, dtype=dtype,
                                    packed_experts=packed_experts)
        self.rope_seq_len = max_seq_len
        # What V4DecodeState is sized from -- see the note above.
        self.max_seq_len = min(decode_state_seq_len, max_seq_len)
        self.vocab_size = self.stack.lm_head.out_features
        # seq handle -> V4DecodeState (legacy, non-serving path only)
        self._states: dict[int, object] = {}
        self._win = None
        self._comps: dict = {}
        # The prefill graphs (`capture_prefill_graphs`), and the block-table
        # width/dtype seen by the last forward -- what their static buffers
        # are shaped like.
        self._pf_graphs = None
        self._chunk_graphs = None                  # `_ChunkGraphSet`, TND_V4_CHUNK_GRAPHS
        self._bt_like = None
        # Keep the standard FlashInfer dispatch away from this model, the same
        # fail-loud contract MLAPagedKVCache uses.
        self._flashinfer_runner = None
        self._flashinfer_prefill_runner = None
        self._mla_runner = None
        # The EP convoy's agreement for the next forward (tnd._ep_runner),
        # set by the runner every step; None off the convoy.
        self._ep_plan = None
        # WINDOW PLANES (TND_V4_WINDOW_PLANES=1, default off; plan-2026-11-03-
        # v4-flash-window-planes). `tnd.serve` publishes the counts before the
        # model is built, so the KV sizer's first `kv_bytes_per_block` already
        # leaves the window out.
        from tnd.models.deepseek_v4_paged_window import window_planes_from_env
        self._pending_planes = None
        self.window_planes = self.window_stage_planes = 0
        # W6 (V4 state at resume points): the CSA compressor state
        # on the window planes. Decided with the planes (`set_window_planes`).
        self.state_planes, self._state_planes_why = False, "window planes off"
        planes, stages = window_planes_from_env()
        if planes:
            self.set_window_planes(planes, stages)

    # ---- window planes --------------------------------------------------------
    @property
    def uses_window_planes(self) -> bool:
        """True when the window lives in planes. The model runner then binds the
        engine's plane table once per step (`bind_window_planes`)."""
        return self.window_planes > 0

    def set_window_planes(self, planes: int, stage_planes: int) -> None:
        """Keep the window in ``planes`` C++-managed planes plus ``stage_planes``
        model-managed stages. Before the store exists only: the store's size and
        every captured graph depend on it."""
        if self._win is not None:
            raise RuntimeError("window planes must be set before the window store is built")
        if planes < 0 or stage_planes < 0 or (planes and not stage_planes):
            raise ValueError(f"window planes: planes={planes}, stage_planes={stage_planes}")
        self.window_planes, self.window_stage_planes = int(planes), int(stage_planes)
        # W6: decided once, here, with the store's size. `kv_cache_spec`,
        # `_plane_store_bytes` and `_compressors` all read `state_planes`, so the
        # spec the pool is sized from and the arenas `_window` builds agree.
        from tnd.models.deepseek_v4_paged_window import state_planes_engaged
        self.state_planes, self._state_planes_why = state_planes_engaged(self.window_planes > 0)
        # The model-owned reserve the formula-sized pool holds back
        # (`model_runner_base`). Declared only while a plane store is configured:
        # without planes V4 holds no reserve of its own
        # (`tests/test_v4_prefill_reserve.py`).
        if self.window_planes:
            self.prefill_reserve_bytes = self._plane_reserve_bytes
        else:
            self.__dict__.pop("prefill_reserve_bytes", None)

    def _plane_store_bytes(self) -> int:
        """The window plane store, plus the compressor state on the planes under W6
        (the spec's ``planes`` lanes with ``ratio == 0``)."""
        from tnd.models.deepseek_v4_paged_window import plane_pool_bytes
        head_dim = self.stack.blocks[0].attn.head_dim
        rows = len(self.stack.blocks) + self.stack.n_mtp_layers
        bs = int(self.stack.blocks[0].attn.window_size)
        spec = self.kv_cache_spec(bs)
        return plane_pool_bytes(self.window_planes, self.window_stage_planes, bs, rows,
                                self._window_row_bytes(head_dim), lane=spec.lane("window"),
                                state_lanes=[ln for ln in spec.lanes
                                             if ln.space == "planes" and ln.ratio == 0])

    def _plane_reserve_bytes(self, max_num_batched_tokens: int) -> int:
        """Bytes this model allocates outside the block pool: the plane store,
        held back before the pool is sized. Exposed as ``prefill_reserve_bytes``
        by `set_window_planes`."""
        return self._plane_store_bytes() if self.window_planes else 0

    def bind_window_planes(self, block_table, plane_table, slot_mapping=None,
                           max_seq_len: int = 0) -> None:
        """Hand one step's plane table to the window store, before any forward
        or graph replay of that step (`GenerationModelRunner._bind_window_planes`).

        Host arrays are trimmed to the columns the step can reach
        (``max_seq_len``) and copied once; tensors are used as they are. A
        ``plane_table`` of None (a probe or warm-up step) leaves every block
        without a plane. Called before the store exists, the bind is kept and
        applied when `_window` builds it.
        """
        if not self.window_planes:
            raise ValueError("window planes: bind_window_planes on a model built without them")
        if self._win is None:
            self._pending_planes = (block_table, plane_table, slot_mapping, max_seq_len)
            self._plane_bind_key = None
            return
        if plane_table is not None and not torch.is_tensor(plane_table):
            import numpy as np
            # pinned + non-blocking: a pageable copy waits for the stream to drain
            from tnd.models.deepseek_v4_attention import _to_device
            dev = self._win.b2p.device
            bs = self._win.block_size
            cols = -(-int(max_seq_len) // bs) if int(max_seq_len) > 0 else None

            def trim(a):
                a = np.asarray(a)
                return a[:, :cols] if (cols is not None and a.ndim == 2) else a
            bt_h, pt_h = trim(block_table), trim(plane_table)
            sm_h = None if slot_mapping is None else np.asarray(slot_mapping).reshape(-1)
            # THE SAME MAP AS THE LAST BIND: skip it. `bind_planes` writes a map that
            # is a function of the trimmed block and plane tables and of the BLOCK
            # each token writes (slot // block_size, -1 for a dummy), nothing else;
            # this is its only writer. A decode row changes block once every
            # block_size tokens, so most decode steps would rebuild the same map:
            # ~40 small kernels and three copies, ~0.2 ms of device time a step on a
            # 4-row V4-Flash step (V4 B200 host-cost measurement).
            blk_h = None if sm_h is None else np.where(sm_h >= 0, sm_h // bs, -1)
            key = self._plane_bind_key
            if (key is not None and key[0] is self._win and key[1].shape == bt_h.shape
                    and key[2].shape == pt_h.shape and np.array_equal(key[1], bt_h)
                    and np.array_equal(key[2], pt_h)
                    and (key[3] is None) == (blk_h is None)
                    and (blk_h is None or (key[3].shape == blk_h.shape
                                           and np.array_equal(key[3], blk_h)))):
                self.plane_binds_skipped += 1
                return

            def up(a):
                return _to_device(torch.from_numpy(np.ascontiguousarray(a)), dev)
            # NO STAGE NEEDED: when every block a token writes has a plane in this
            # step's tables, `bind_planes`' stage pass (~20 small kernels: a scan,
            # gathers, two scatters) assigns nothing. A decode row's block always has
            # one (the C++ hold rule plans the block being written), so a decode step
            # that enters a new block binds without it (§4 of the plan).
            if blk_h is not None and self._win.stage_planes:
                sink = int(self._win.b2p.numel()) - 1
                planed = bt_h[(pt_h >= 0) & (bt_h >= 0) & (bt_h < sink)]
                live = blk_h[blk_h >= 0]
                if live.size == 0 or bool(np.isin(live, planed).all()):
                    sm_h = None
                    self.plane_stage_skips += 1
            self._win.bind_planes(up(bt_h), up(pt_h), None if sm_h is None else up(sm_h))
            self._plane_bind_key = (self._win, np.array(bt_h, copy=True), np.array(pt_h, copy=True),
                                    None if blk_h is None else blk_h.copy())
            return
        self._plane_bind_key = None         # another writer of the map: no memo
        self._win.bind_planes(block_table, plane_table, slot_mapping)

    #: The last host-array bind of `bind_window_planes`: (store, block table, plane
    #: table, the block each token writes). None after any other bind.
    _plane_bind_key = None
    #: Binds `bind_window_planes` skipped because the map would not change.
    plane_binds_skipped = 0
    #: Binds that ran without the stage pass: every written block had a plane.
    plane_stage_skips = 0

    #: A `bind_request_slots` that arrived before the arenas existed, applied
    #: when `_window` builds them.
    _pending_slots = None
    #: The last `bind_request_slots` binding: (the compressors' `ring_of` tensors,
    #: blocks, rings). Binds of the same blocks to the same rings with no slot to
    #: reset are skipped; `ring_binds_skipped` counts them.
    _ring_bind_key = None
    ring_binds_skipped = 0

    def bind_request_slots(self, block_table, req_slots, starts, lens,
                           moved=None) -> None:
        """Bind one step's rows to their request slots, before any forward or
        graph replay of that step (`GenerationModelRunner._bind_request_slots`).

        The HCA compressor keeps its open accumulator per request
        (`V4PagedCompressor`, ``ring_slots``) and finds it through the block
        being written. This points every block a row's tokens of this step
        fall in at the row's slot. A row that starts on a block boundary has
        no HCA entry open (the ratio divides the block size), so its slot is
        emptied there; every admission starts on one, which makes that the
        reset of a new request too. A block a request writes belongs to that
        request alone (the scheduler attaches a cached block only before the
        cut), so no two rows of a step bind the same block.

        A MOVED row (``moved[i]``: an async verify row behind a verify frame,
        `row_shift_from_carry`) is built at the lower bound ``p`` and the
        device moves it by the shift carry, up to its K = ``lens[i] - 1``
        drafts. So its bind covers ``[p, p + lens + K)``: the scheduler
        reserved those positions for the request. Its slot is not emptied at
        ``p``: whether the device start is a window start depends on the carry,
        and the compressor step empties the entry on a window's first token
        itself (``first`` in `V4PagedCompressor.plan`, ``_pool_update`` in the
        fused `_compressor_step_kernel`). Emptying it at ``p`` would erase the
        entry the frame opened at ``p`` when the frame kept its draft.

        Host arrays, one entry per row: ``block_table`` ``[n, cols]``,
        ``req_slots`` (the engine's request slot, -1 for a pad row),
        ``starts`` (the row's first position), ``lens`` (its tokens this
        step) and ``moved`` (bool, or None for a step that moves no row).
        """
        if self._win is None:
            self._pending_slots = (block_table, req_slots, starts, lens, moved)
            return
        comps = [c for r, c in self._comps.items()
                 if r != "index" and c.ring_of is not None]
        if not comps:
            return
        import numpy as np
        idx = np.asarray(req_slots).astype(np.int64).reshape(-1)
        rows = np.nonzero(idx >= 0)[0]
        n = rows.size
        if n == 0:
            return
        bt = np.asarray(block_table)
        bs = int(comps[0].block_size)
        idx = idx[rows]
        if int(idx.max()) >= int(self._spec_slot_space):
            raise ValueError(
                f"bind_request_slots: request slot {int(idx.max())} is outside the "
                f"slot space of {int(self._spec_slot_space)}; the scheduler's "
                f"max_num_seqs must not exceed the runner's max batch size")
        p = np.asarray(starts).astype(np.int64).reshape(-1)[rows]
        ln = np.maximum(np.asarray(lens).astype(np.int64).reshape(-1)[rows], 1)
        first, last_col = p // bs, (p + ln - 1) // bs
        if int(last_col.max()) >= bt.shape[1]:
            raise IndexError(
                f"bind_request_slots: a row reaches block column {int(last_col.max())} "
                f"but the block table has {bt.shape[1]}")
        mv = _moved_rows(moved, rows)
        last_col = np.where(mv, _moved_last_col(p, ln, bs, bt.shape[1]), last_col)
        # Bank 0 of the slot holds the accumulator; bank 1 is the batched
        # feed's read copy (`compressor_feed`).
        ring = 2 * idx
        fresh = ring[(p % bs == 0) & ~mv]
        # every block of every row's range, with the row's ring address
        cols = [bt[r, f:l + 1] for r, f, l in zip(rows, first, last_col)]
        parts = {
            "blocks": np.concatenate(cols),
            "rings": np.repeat(ring, [c.size for c in cols]),
            "fresh": np.concatenate([fresh, fresh ^ 1]),
        }
        # THE SAME BINDING AS THE LAST ONE, NOTHING TO RESET: skip it. `ring_bind`
        # is the only writer of `ring_of` and writes the same values again; a decode
        # row stays in one block for block_size steps (V4 B200 host-cost measurement).
        key = self._ring_bind_key
        if (parts["fresh"].size == 0 and key is not None
                and len(key[0]) == len(comps) and all(a is c.ring_of for a, c in zip(key[0], comps))
                and key[1].shape == parts["blocks"].shape
                and np.array_equal(key[1], parts["blocks"]) and np.array_equal(key[2], parts["rings"])):
            self.ring_binds_skipped += 1
            return
        self._ring_bind_key = (tuple(c.ring_of for c in comps), parts["blocks"].copy(),
                               parts["rings"].copy())
        from tnd.models.deepseek_v4_attention import _to_device
        # one pinned, non-blocking upload: a pageable copy waits for the stream
        flat = _to_device(torch.from_numpy(np.ascontiguousarray(
            np.concatenate([a.astype(np.int64) for a in parts.values()]))),
            comps[0].ring_of.device)
        t, lo = {}, 0
        for name, a in parts.items():
            t[name] = flat[lo:lo + a.size]
            lo += a.size
        for c in comps:
            c.ring_bind(t["blocks"], t["rings"])
            if t["fresh"].numel():
                c.ring_reset(t["fresh"])

    def _take_plane_table(self, window_plane_table, block_table, slot_mapping) -> None:
        """`forward`'s keyword: bind it when given. A forward with none (the
        halves of the model runner's overlap split, a graph capture) keeps the
        map its step was bound with."""
        if window_plane_table is None:
            return
        if not self.window_planes:
            raise ValueError("window planes: a plane table came to a model built without "
                             "them (TND_V4_WINDOW_PLANES is off)")
        self._plane_bind_key = None         # another writer of the map: no memo
        self._win.bind_planes(block_table, window_plane_table, slot_mapping)

    # ---- tensor parallelism (python/tnd/_tp_runner.py) ----------------------
    _tp_group = None

    @property
    def tp_shard(self):
        """The `V4TpShard` the stack was built with, or None at world 1."""
        return getattr(self.stack, "tp", None)

    def attach_tp_group(self, group) -> None:
        """Attach this process's ``TpGroup`` so the two collectives per layer
        fire: after every attention's output projection (`V4Attention._o_out`)
        and after every MoE's expert sum (`V4MoE.forward`). The runner calls
        this once after load and before any CUDA-graph capture, so the
        collectives are inside the graphs. Idempotent; never called == the
        single-GPU model, byte-identical. The stack was built at this rank's
        dims from the same env (`tnd.config.v4_tp_shard`), so a group whose
        geometry disagrees is refused rather than run as a partial shard."""
        from tnd._tp_ops import all_gather_rows, all_reduce_sum, reduce_scatter_sum
        tp = self.tp_shard
        gw = group.world_size() if callable(getattr(group, "world_size", None)) \
            else getattr(group, "world_size", 1)
        gr = group.rank() if callable(getattr(group, "rank", None)) \
            else getattr(group, "rank", 0)
        want = (tp.world, tp.rank) if tp is not None else (1, 0)
        if (int(gw), int(gr)) != want:
            raise RuntimeError(
                f"V4 attach_tp_group: the group is world={gw} rank={gr} but the "
                f"stack was built for world={want[0]} rank={want[1]} "
                "(TND_TP_WORLD_SIZE / TND_TP_RANK at construction)")
        self._tp_group = group
        # Sequence parallelism (step T2 of the V4 TP sequence-parallel work):
        # the per-token work on this rank's rows. On by default under TP;
        # TND_V4_TP_SP=0 restores the all-reduce form for an A/B.
        sp_on = int(gw) > 1 and os.environ.get("TND_V4_TP_SP", "1") == "1"
        dpa = bool(tp is not None and tp.dp_attention)
        self.stack.attach_tp_group(group, all_reduce_sum,
                                   reduce_scatter_sum=reduce_scatter_sum,
                                   all_gather_rows=all_gather_rows,
                                   sequence_parallel=sp_on, dp_attention=dpa)
        if dpa:
            logger.info("V4 TP=%d data-parallel attention (TND_V4_TP_DPA=1): every head on "
                        "every rank, each rank attends its own rows; the experts stay "
                        "sharded%s", gw,
                        "" if sp_on else " (TND_V4_TP_SP=0: every rank runs every row)")
        if sp_on:
            logger.info("V4 TP=%d sequence parallelism: the mHC mixing and the norms run on "
                        "this rank's rows; reduce-scatter + all-gather around each "
                        "attention and MoE (TND_V4_TP_SP=0 to disable)", gw)

    # ---- EP lockstep (python/tnd/_ep_runner.py) ----------------------------

    def set_ep_lockstep(self, plan) -> None:
        """The convoy's per-step agreement for the next forward, or None."""
        self._ep_plan = plan

    def lockstep_route_static_tokens(self):
        """The token rule rank 0's lockstep route price falls back to before it has
        measured both routes (`lockstep_ragged_max_step_tokens`), or None when the
        price must not be attached: no MoE layer exchanges with a peer (one GPU, EP
        world 1), the ragged forward is off (`ragged_on`), MTP is active (EP refuses
        it), or ``TND_V4_LOCKSTEP_ROUTE=static``. The serve loop attaches it once,
        before serving (`tnd.serve`, `Server.set_lockstep_route`); every rank then
        follows ``plan.route`` in `lockstep_ragged_wanted`.

        A rank answers None only where every rank does: each reads its own env, which
        the launcher gives every rank alike, and the same model."""
        if lockstep_route_mode() == "static" or self.spec_active or not ragged_on():
            return None
        if not self._ep_moes():
            return None
        return int(lockstep_ragged_max_step_tokens())

    def _ep_moes(self) -> list:
        """MoE layers that exchange tokens with peer ranks, in forward order.

        Every EP decision in this runner keys off this list: the lockstep
        forward, the pad targets, the EP graph families, the decode shortcut's
        refusal. They exist so that ranks issue the same dispatches; a layer
        with no peer issues none. At EP world 1 the dispatcher is attached but
        `V4MoE._forward_ep` runs the experts in place, so the layer is not
        listed and the step takes the plain path: grouped prompts, chunk
        graphs, the last-row head, the decode graph sized to the batch. On a
        B300 the lockstep path cost 72 ms of a 416 ms mixed step at world 1
        (2026-10-13). The loopback rigs force the exchange
        (``_ep_force_exchange``) and stay listed."""
        return [blk.ffn for blk in self.stack.blocks
                if callable(getattr(blk.ffn, "ep_exchanges", None)) and blk.ffn.ep_exchanges()]

    def _ep_mtp_moe(self):
        """The MTP block's FFN when it exchanges tokens with peer ranks, else None.

        Under expert parallelism the MTP block's 256 experts are split across the
        ranks like a main layer's (design S), so each
        MTP pass is one more exchange. It is not in `_ep_moes`: the main layers pad
        to T_group, the MTP FFN to ``W_mtp`` (`_decode_pad`), and every caller of
        `_ep_moes` keeps its meaning. The MTP convoy step (`_lockstep_mtp_step`), the
        idle rank's dummy and the exchange ledger's plan (`ep_exchange_plan`) name it
        here."""
        mtp = getattr(self.stack, "mtp", None)
        ffn = getattr(mtp, "ffn", None)
        if callable(getattr(ffn, "ep_exchanges", None)) and ffn.ep_exchanges():
            return ffn
        return None

    def _mtp_convoy_on(self) -> bool:
        """Does this model run MTP convoy steps (`_lockstep_mtp_step`)? Only when MTP is
        loaded AND pad mode is on for it: every decode row a pair (a verify row, or a
        row without a draft padded to two positions), so every rank's step is one
        forward with one MTP pass. Pad mode is the model's own predicate,
        `mtp_skips_load_decode_graphs` (serve.py turns the assembler's pad mode on by it;
        under EP its inputs are agreed at load, `GenerationModelRunner._agree_ep_start`). Since
        the last E3b piece of the predicate holds under
        expert parallelism with peers, so this is True there. False with MTP on only
        with a TP group (refused by serve) or at EP world 1 (no convoy step runs there):
        `_forward_paged_lockstep` and `ep_exchange_plan` then refuse, as before E3b."""
        return bool(self.spec_active and self.mtp_skips_load_decode_graphs())

    def _refuse_mtp_decode_round(self, T: int) -> None:
        """Raise when this is a convoy step where no rank prefills, with MTP loaded, under
        expert parallelism with peers, and the step holds rows (``T > 0``).

        With pad mode every decode row is a pair and every pair is prefill-class, so every
        convoy round with a real row has ``has_prefill`` set, and a round with no real row
        anywhere is idle (``T_group`` 0, the C++ loop runs nothing). This round is not
        reachable. If it were, `forward`'s decode-only shortcut would run it at this rank's
        own width, and the exchange ledger has no plan for it (`ep_exchange_plan`
        refuses). The agreement is the group's, so every rank meets this check in the
        same step, the shortcut or `_lockstep_mtp_step`, and stops before any exchange."""
        plan = self._ep_plan
        if (plan is None or plan.has_prefill or int(T) <= 0 or not self.spec_active
                or not self._ep_moes()):
            return
        raise RuntimeError(
            f"EP lockstep: a convoy step of {int(T)} tokens where no rank prefills, with "
            "MTP: under pad mode every round with a real row is prefill-class, so the "
            "convoy and this rank disagree on the round (is pad mode on on every rank?)")

    def _decode_pad(self, T_pad: int) -> int:
        """The pad target of the 1-token forward of a convoy step that prefills.

        Every rank must make the same dispatches in that forward. Its real rows
        are the step's 1-token rows: at most `max_num_seqs` per rank, the
        scheduler's per-step sequence budget. The model runner gives the model
        that number through `set_spec_slot_space` before any forward
        (`model_runner.py`). Under EP with peers the bound is the group's smallest
        (`set_ep_pad_bound`, agreed at load by `GenerationModelRunner._agree_ep_start`),
        so it is the same on every rank even when the ranks' own slot spaces differ;
        the slot space itself (arrays, the slot check, Mega MoE's decode buffer) keeps
        the rank's own value. The MTP convoy step pads the MTP FFN's exchange to it too
        (``W_mtp``, `_lockstep_mtp_step`). The forward pads
        to min(T_pad, max_num_seqs) instead of the prefill-sized T_pad: on the
        SWE-bench contract each dispatch then carries 128 x top_k rows per peer
        instead of 2,176 x top_k. 0 (never told) keeps T_pad, as before."""
        bound = int(self._ep_pad_bound or self._spec_slot_space or 0)
        return min(int(T_pad), bound) if bound > 0 else int(T_pad)

    #: The group's smallest request-slot count, the bound of every exchange pad
    #: `_decode_pad` gives (`set_ep_pad_bound`); 0 until agreed (no EP peers: the rank's
    #: own `_spec_slot_space` is the bound, as before).
    _ep_pad_bound: int = 0

    def set_ep_pad_bound(self, n: int) -> None:
        """The EP group's smallest pre-load ``max_num_seqs``, agreed at load
        (`GenerationModelRunner._agree_ep_start`), as the bound `_decode_pad` applies to an
        exchange pad: ``W_mtp`` and the per-kind convoy route's 1-token forward. Only the
        pad reads it. With the MTP block built, real rows never exceed it: the server caps
        the engine's agreed ``max_num_seqs`` at it (`tnd.serve.cap_ep_max_num_seqs`), since
        ``--max-num-seqs auto`` with no decode graph captured can come out above it."""
        self._ep_pad_bound = int(n or 0)

    def _lockstep_pads(self, plan, moes) -> tuple:
        """``(T_pad, single_pad)`` of a convoy step on the per-kind lockstep route:
        the rows every multi-token forward's exchange is padded to, and the rows of
        the 1-token forward. Both are group-identical: pure functions of T_group,
        the dispatcher's static bound, the env and `max_num_seqs`. One function, so
        the forward and the exchange ledger's plan cannot disagree."""
        d = getattr(moes[0], "_ep_dispatcher", None)
        if prefill_graphs_on() and hasattr(d, "max_tokens"):
            T_pad = ep_pad_target(plan.tokens, int(d.max_tokens()))
        else:
            T_pad = int(plan.tokens)
        return T_pad, self._decode_pad(T_pad)

    def ep_exchange_plan(self, plan, batch: dict):
        """The exchanges of this convoy step, for the exchange ledger
        (`tnd._ep_ledger`): ``(units, [(forwards, pad_rows)])``, or None when they
        cannot be known exactly. ``units``: the exchanging MoE layers in forward
        order (`_ep_moes`). The path is the one `forward` takes for this step:

        * the group prefills, ragged route (`lockstep_ragged_wanted`): one
          forward at T_group;
        * the group prefills, per-kind route (`_forward_paged_lockstep`):
          ``multi_rows`` forwards at T_pad (real rows, context bands, dummies: the
          count is the group's), then the 1-token forward at `_decode_pad` when any
          rank has a 1-token row;
        * no rank prefills and every row is one token (the pure-decode road,
          `_decode_step`, or the model runner's decode graph): one forward of
          T_group rows;
        * no rank prefills but this batch is not pure decode: the per-kind route
          with no multi-token forward, so the 1-token forward alone.

        Under MTP with pad mode on (`_mtp_convoy_on`) a step where the group
        prefills is the MTP convoy step (`_lockstep_mtp_step`): ONE forward, whose
        units are the main layers at T_group and then the MTP block's FFN at
        ``W_mtp = _decode_pad(T_group)`` (`_ep_mtp_moe`), one pad per unit. Every
        rank makes those, a pairs-only rank, a rank with a prompt row and an idle
        rank alike. Refused under MTP otherwise: with pad mode off the MTP block's
        exchanges are not in the convoy's agreement (`_forward_paged_lockstep`
        refuses that step too), and a step where no rank prefills never reaches the
        MTP convoy step (under pad mode every round with a real row is
        prefill-class)."""
        moes = self._ep_moes()
        T = int(plan.tokens)
        if not moes:
            return (), [(1, T)]
        if self.spec_active:
            if not self._mtp_convoy_on():
                _LEDGER.refuse("DeepSeek-V4 MTP under EP: its exchanges are not in the plan")
                return None
            if not plan.has_prefill:
                _LEDGER.refuse("DeepSeek-V4 MTP under EP: a convoy step where no rank "
                               "prefills is not an MTP convoy step")
                return None
            mtp = self._ep_mtp_moe()
            if mtp is None:
                return moes, [(1, T)]
            return [*moes, mtp], [(1, (T,) * len(moes) + (self._decode_pad(T),))]
        if lockstep_ragged_wanted(plan):
            return moes, [(1, T)]
        nt = int(batch.get("num_tokens", 0) or 0)
        pure_decode = (not plan.has_prefill and int(batch.get("num_prefills", 0) or 0) == 0
                       and int(batch.get("num_decodes", 0) or 0) == nt and nt > 0)
        if pure_decode:
            return moes, [(1, T)]
        T_pad, single_pad = self._lockstep_pads(plan, moes)
        return moes, [(int(plan.multi_rows), T_pad), (1 if plan.has_single else 0, single_pad)]

    def _lockstep_single_graph(self, token_ids, B: int, pad: int, max_seq_len: int,
                               block_table):
        """``(Bb, kmax)`` of a selecting decode graph that may replay the 1-token
        forward of a prefill-bearing convoy step, or None (that forward runs
        eagerly, at the same dispatch size).

        Every rank's 1-token forward dispatches ``pad * top_k`` rows
        (`_decode_pad`). A replay dispatches ``Bb * top_k``, so it is allowed
        only when ``Bb == pad`` -- an exact batch bucket, which ``pad`` is when it
        equals `max_num_seqs` (the largest bucket) -- and the key was captured at
        load on every rank (`capture_select_graphs`). The lane width comes from
        ``max_seq_len``, the runner's bound on the batch's longest sequence: the
        selecting bucket that holds it, or the narrowest one when every row is
        under `graph_ctx_limit` (a selecting step over a row with fewer than
        `index_topk` entries keeps all of them, so it equals the eager step).
        MTP keeps this forward eager.

        Each refusal names its condition (`_lockstep_refused`). On 4xB300 every
        prefill-bearing step ran this forward eagerly (350 of 350, run
        38382576701) while a CPU replay of the same step replays; the log line
        says which input differs in serving."""
        g = self._select_graphs
        why = None
        if g is None:
            why = "no selecting-graph bank"
        elif self.spec_active:
            why = "MTP is active"
        elif not g.can_replay(token_ids):
            why = "not a replayable CUDA batch"
        elif self._comps is None or "index" not in self._comps:
            why = "no indexer lane"
        if why is not None:
            return self._lockstep_refused(why, B, pad, max_seq_len, block_table)
        n = int(max_seq_len)
        if n <= 0:
            return self._lockstep_refused("max_seq_len not given", B, pad, n, block_table)
        if B > pad:
            return self._lockstep_refused("more 1-token rows than the pad", B, pad, n, block_table)
        if pad not in g.buckets:
            return self._lockstep_refused("the pad is not a batch bucket", B, pad, n, block_table)
        kmax = self.select_kmax_for(n)
        if kmax is None and n <= self.graph_ctx_limit:
            widths = [b // self._indexed_ratio() for b in select_ctx_buckets()
                      if b > self.graph_ctx_limit]
            kmax = widths[0] if widths else None
        if kmax is None:
            return self._lockstep_refused("no lane width for this context", B, pad, n, block_table)
        key = g.key(pad, kmax, block_table)
        if not g.has(key):
            return self._lockstep_refused("key not captured at load", B, pad, n, block_table, key)
        LOCKSTEP_REFUSALS.hit()
        return pad, kmax

    def _lockstep_refused(self, why: str, B: int, pad: int, max_seq_len: int,
                          block_table, key=None):
        """Count a refusal of `_lockstep_single_graph` and log its first
        occurrence per reason, with the values that decided it. Returns None.

        Host-side only: the shape and dtype of the block table, never its
        contents, so no device read."""
        counts = self._lockstep_refusals
        if counts is None:
            counts = self._lockstep_refusals = {}
        counts[why] = counts.get(why, 0) + 1
        LOCKSTEP_REFUSALS.record(why)
        if counts[why] == 1:
            g = self._select_graphs
            have = (sorted((k for k in g._graphs if k[0] == pad), key=g.key_order)
                    if g is not None else [])
            logger.info(
                "V4 lockstep 1-token forward runs eagerly: %s (B=%d, pad=%d, slot space=%d, "
                "max_seq_len=%d, block table %s %s, key=%s; keys captured at this pad: %s; "
                "EP pad bound %d)",
                why, int(B), int(pad), int(self._spec_slot_space or 0), int(max_seq_len),
                tuple(block_table.shape), block_table.dtype, key, have,
                int(self._ep_pad_bound or 0))
        return None

    def _forward_paged_lockstep(self, moes, token_ids, positions, slot_mapping,
                                block_table, qsl, n_seqs, dev, dtype, max_seq_len: int = 0,
                                compact: bool = False, spec_slots=None, pairs=(), nv: int = 0,
                                full: bool = False):
        """`_forward_paged` under the EP convoy: the same dispatches on every rank.

        `_forward_paged` runs one forward per prompt GROUP, one per context
        row and one for the decodes, so its dispatch count and every call's M
        depend on this rank's own requests. Here every rank runs the
        group-agreed shape (`tnd._ep_runner.schedule`): one forward per real
        multi-token row -- prompts are not batched, the group agreed a row
        count, not a grouping -- then attention-free dummy forwards up to
        `group_multi_rows`, then one forward for the 1-token rows when any rank
        has them. Every multi-token forward's dispatch is padded to one row
        count (`V4MoE._ep_pad_rows`) so all of them carry the same M: T_group,
        or -- with the prefill graphs on -- T_group rounded up to the pad grid
        (`ep_pad_target`), so that a fresh prompt row can replay its
        ``(1, S, T_pad)`` graph (`lockstep_graph_shapes`) instead of the eager
        call. Context rows (``start_pos > 0``), rows longer than the grid, and
        any rank whose bank is missing the key run eagerly at the same M. With
        ``TND_V4_CONTEXT_BATCH=1`` the context rows run as ONE forward
        (`_context_rows_once`) and the convoy counts them once. The 1-token
        forward comes last on every rank and pads to `_decode_pad`, not T_pad;
        it replays a selecting decode graph when `_lockstep_single_graph` finds
        one at exactly that pad.

        The output is ``[n_seqs, vocab]`` (row i = sequence i's last row, pad
        rows zero, as on one GPU) when ``compact`` (`forward(sample_indices=...)`)
        is given or the model runner set `sampled_rows_only`. Before 2026-11-23
        this path kept ``[T_group, vocab]`` on every rank, the 3.97 GiB of a
        16,512-row step the one-GPU path had dropped, and the startup probe (which
        runs off the convoy) did not see it (V4 EP coverage, row
        1). Every road heads the sampled row alone. The head runs after every MoE
        layer, so the result's shape differs between ranks while the dispatches
        do not; each rank samples its own rows.

        UNDER MTP the step is the MTP convoy step (`_lockstep_mtp_step`): one forward
        per rank, chosen by the rank's rows, with one MTP exchange. Only with pad mode
        on (`_mtp_convoy_on`); with it off this raises, as it did before E3b.
        ``spec_slots``, ``pairs``, ``nv`` and ``full`` are `_forward_paged`'s, for that
        step; the per-kind and ragged roads below never see MTP.
        """
        from tnd._ep_runner import schedule
        self._check_select_faults()
        plan = self._ep_plan
        if self.spec_active and not self._mtp_convoy_on():
            # A guard for an inconsistent start: under EP with peers the pad-mode
            # predicate holds whenever MTP is loaded, except with a TP group beside it
            # (which tnd.serve refuses), so a correctly started server never gets here.
            raise RuntimeError(
                "EP lockstep does not cover MTP drafting with pad mode off: without "
                "it the MTP block adds dispatches to some forwards and not others. The "
                "model's pad-mode predicate (mtp_skips_load_decode_graphs) is False here "
                "although MTP is loaded and the MoE layers exchange; a TP group is "
                "attached, or the model was built outside tnd-serve.")
        T = int(token_ids.shape[0])
        if T != plan.tokens:
            raise RuntimeError(
                f"EP lockstep: the batch carries {T} tokens but the convoy "
                f"padded this step to {plan.tokens}")
        if self.spec_active:
            return self._lockstep_mtp_step(moes, token_ids, positions, slot_mapping,
                                           block_table, qsl, n_seqs, dev, dtype, max_seq_len,
                                           compact=compact, spec_slots=spec_slots,
                                           pairs=pairs, nv=nv, full=full)
        if lockstep_ragged_wanted(plan):
            return self._lockstep_ragged(moes, token_ids, positions, slot_mapping,
                                         block_table, qsl, n_seqs, dev, dtype, max_seq_len,
                                         compact=compact)
        lens = [int(qsl[i + 1]) - int(qsl[i]) for i in range(n_seqs)]
        first = [0] * n_seqs
        multi_idx = [i for i in range(n_seqs) if lens[i] > 1]
        if multi_idx:
            got = self._first_positions(positions, qsl, multi_idx)
            for i, p in zip(multi_idx, got):
                first[i] = int(p)
        plan_rows = schedule(lens, first, plan, merge_context=context_batch_on())

        win = self._win
        # `compact` (`forward(sample_indices=...)`) or `sampled_rows_only`: one row per
        # sequence, batch order (`orow`)
        compact = bool(compact) or bool(getattr(self, "sampled_rows_only", False))
        out = torch.empty(n_seqs if compact else T, self.vocab_size, device=dev, dtype=dtype)

        def orow(i: int) -> int:
            return i if compact else int(qsl[i + 1]) - 1
        # THE STEP'S PAD TARGET, identical on every rank by construction: a pure
        # function of T_group (agreed), the S grid and the dispatcher's bound
        # (static, the same on every rank) and the flag (env). With the prefill
        # graphs on, T_group is rounded up to the grid so a captured (S, T_pad)
        # graph can replay a row; off, or with a dispatcher that publishes no
        # bound, the target is T_group exactly as before. Whether THIS rank then
        # replays or runs eagerly changes neither the dispatch count nor M.
        T_pad, single_pad = self._lockstep_pads(plan, moes)
        pfg = getattr(self, "_pf_graphs", None)
        pfg_ok = bool(pfg is not None and pfg.lockstep_s
                      and block_table.shape[1] == pfg.cols and block_table.dtype == pfg.bt_dtype)
        _prof = STEP_PROFILE.enabled
        for m in moes:
            m._ep_pad_rows = T_pad
        try:
            for i, p in plan_rows.multi:
                lo, hi = int(qsl[i]), int(qsl[i + 1])
                S = _bucket_up(hi - lo, pfg.lockstep_s) if (pfg_ok and p == 0) else None
                if S is not None and pfg.has((1, S, T_pad)):
                    # one graph launch for this row: the same dispatches at the
                    # same M as the eager call it replaces
                    _t = STEP_PROFILE.now() if _prof else 0.0
                    lg = pfg.run(self, 1, S, token_ids[lo:hi].view(1, -1),
                                 slot_mapping[lo:hi].view(1, -1), block_table[i:i + 1],
                                 torch.full((1,), hi - lo, dtype=torch.long, device=dev), pad=T_pad)
                    if not compact:
                        out[lo:hi - 1].zero_()      # unread positions, never NaN
                    out[orow(i)] = lg[0].to(out.dtype)
                    if _prof:
                        STEP_PROFILE.record("v4_prefill_graph", hi - lo,
                                            (STEP_PROFILE.now() - _t) * 1e3)
                    GRAPH_HITS.record("first_chunk", True, hi - lo)
                    continue
                if p > 0:
                    self._lockstep_context_row(i, p, token_ids, slot_mapping, block_table,
                                               qsl, out, T_pad, out_row=orow(i))
                    continue
                # a fresh row that runs eagerly under the convoy, and why
                GRAPH_HITS.record("first_chunk", False, hi - lo,
                                  "no_bank" if not pfg_ok
                                  else "long_prompt" if S is None else "pad_not_captured")
                _t = STEP_PROFILE.now() if _prof else 0.0
                if compact:
                    # the head on the last row only, as the one-GPU path does
                    logits = self.stack.prefill_paged(
                        token_ids[lo:hi].view(1, -1), win, block_table[i],
                        slot_mapping[lo:hi], comps=self._comps, lengths=[hi - lo],
                        last_only=True)
                    out[i] = logits[0].to(out.dtype)
                else:
                    logits = self.stack.prefill_paged(
                        token_ids[lo:hi].view(1, -1), win, block_table[i],
                        slot_mapping[lo:hi], comps=self._comps)
                    out[lo:hi] = logits[0].to(out.dtype)
                if _prof:
                    # a fresh row no (1, S, T_pad) graph holds (S > 2,048 on the
                    # SWE-bench contract): invisible in the profile until 2026-10-15
                    STEP_PROFILE.record("v4_lockstep_prefill_eager", hi - lo,
                                        (STEP_PROFILE.now() - _t) * 1e3)
            for band in plan_rows.context:
                # one forward per band of context rows, counted once each by
                # the convoy (`schedule(merge_context=True)`), at the same M. A
                # band of ONE row takes the per-row road, as on the plain path:
                # the batched route (`prefill_context_paged`) runs its rows
                # through `decode_step_paged`, the one-query-per-token road,
                # and a lone chunk 2+ belongs on the prefill road and its graph.
                band = list(band)
                if len(band) == 1:
                    self._lockstep_context_row(band[0][0], band[0][1], token_ids,
                                               slot_mapping, block_table, qsl, out, T_pad,
                                               out_row=orow(band[0][0]))
                    continue
                self._context_rows_once(band, token_ids,
                                        slot_mapping, block_table, qsl, out,
                                        out_rows=[i for i, _ in band] if compact else None)
            for _ in range(plan_rows.dummy_multi):
                _t = STEP_PROFILE.now() if _prof else 0.0
                for m in moes:
                    m.ep_dummy_dispatch()
                if _prof:
                    # a forward this rank owes a peer's extra multi-token row
                    STEP_PROFILE.record("v4_lockstep_dummy", 0,
                                        (STEP_PROFILE.now() - _t) * 1e3)
            # THE 1-TOKEN FORWARD, LAST ON EVERY RANK, AT ITS OWN PAD TARGET
            # (`_decode_pad`): real here, a dummy on a rank with no 1-token row.
            if plan_rows.single_forward != "none":
                for m in moes:
                    m._ep_pad_rows = single_pad
            if plan_rows.single_forward == "dummy":
                for m in moes:
                    m.ep_dummy_dispatch()
            elif plan_rows.single_forward == "real":
                rows = plan_rows.singles
                from tnd.models.deepseek_v4_attention import _to_device
                flat = _to_device(torch.tensor([int(qsl[i]) for i in rows]), dev)
                rows_t = _to_device(torch.tensor(rows), dev)
                ids_s, pos_s, sl_s = token_ids[flat], positions[flat], slot_mapping[flat]
                bt_s = block_table[rows_t]
                _t = STEP_PROFILE.now() if _prof else 0.0
                key = self._lockstep_single_graph(ids_s, len(rows), single_pad,
                                                  max_seq_len, bt_s)
                if key is not None:
                    # one graph launch at Bb == single_pad: the dispatches of
                    # the eager call it replaces, captured at load on every rank
                    Bb, kmax = key
                    got = self._select_graphs.run(self, len(rows), kmax, ids_s, pos_s,
                                                  sl_s, bt_s, Bb=Bb)
                else:
                    got = self._decode_paged(ids_s, pos_s, sl_s, bt_s, max_seq_len=0)
                out[rows_t if compact else flat] = got.to(out.dtype)
                if _prof:
                    STEP_PROFILE.record("v4_lockstep_decode_graph" if key is not None
                                        else "v4_lockstep_decode_eager", len(rows),
                                        (STEP_PROFILE.now() - _t) * 1e3)
        finally:
            for m in moes:
                m._ep_pad_rows = None
        # Skipped pad rows: their outputs are dropped at fan-out, but the
        # sampler still reads them, and uninitialized logits can be NaN.
        for i in plan_rows.skipped:
            if compact:
                out[i].zero_()
            else:
                out[int(qsl[i]):int(qsl[i + 1])].zero_()
        return out

    def _lockstep_ragged(self, moes, token_ids, positions, slot_mapping, block_table,
                         qsl, n_seqs, dev, dtype, max_seq_len: int = 0,
                         compact: bool = False):
        """A convoy step as ONE forward on every rank (`lockstep_ragged_wanted`):
        every dispatch at ``T_group`` rows, 43 of them per rank, whatever the rank holds.

        * real multi-token rows: one `prefill_ragged` over every real row, the
          decode rows included (`_forward_ragged`);
        * only 1-token rows: one eager `_decode_paged` (a selecting graph
          dispatches at its batch bucket, not at T_group);
        * no real row: one dummy forward (`V4MoE.ep_dummy_dispatch`).

        The assembler appends the convoy's pad rows after the real ones
        (`batch_assembler.cpp`, ``fill_pad_row``), so the real tokens are the
        prefix ``[0, Tr)`` and the pads' outputs are zeroed for the sampler.
        ``compact`` (`forward(sample_indices=...)`) or `sampled_rows_only`: the
        output is ``[n_seqs, vocab]`` (row i = sequence i, pads zero), not
        ``[T_group, vocab]`` (`_forward_paged_lockstep`)."""
        plan = self._ep_plan
        T = int(token_ids.shape[0])
        n_real = n_seqs - len(plan.pad_rows)
        if any(i in plan.pad_rows for i in range(n_real)):
            raise RuntimeError("EP lockstep: a convoy pad row sits before a real row; "
                               "the one-forward step needs the real rows first")
        Tr = int(qsl[n_real])
        compact = bool(compact) or bool(getattr(self, "sampled_rows_only", False))
        out = torch.empty(n_seqs if compact else T, self.vocab_size, device=dev, dtype=dtype)
        _prof = STEP_PROFILE.enabled
        _t = STEP_PROFILE.now() if _prof else 0.0
        phase = None
        for m in moes:
            m._ep_pad_rows = T
        try:
            if Tr == 0:
                for m in moes:
                    m.ep_dummy_dispatch()
                phase = "v4_lockstep_ragged_dummy"
            elif Tr == n_real:                       # every real row is one token
                out[:Tr] = self._decode_paged(token_ids[:Tr], positions[:Tr],
                                              slot_mapping[:Tr], block_table[:n_real],
                                              max_seq_len).to(out.dtype)
                phase = "v4_lockstep_ragged_decode"
            else:
                firsts = self._first_positions(positions, qsl, range(n_real))
                GRAPH_HITS.record("mixed", False, Tr, "lockstep_ragged")
                # the step's shape (context bin, fill) and its device time,
                # read on a later step: no sync (`merged_step_shape`)
                _shape = _tok = None
                if _prof:
                    _shape = merged_step_shape(
                        [(int(qsl[i]), int(qsl[i + 1]), int(firsts[i]))
                         for i in range(n_real)], T)
                    _tok = STEP_PROFILE.device.start("v4_merged_gpu", Tr, _shape["ctx"])
                    _tm = STEP_PROFILE.now()
                # records v4_ragged / v4_forward itself
                self._forward_ragged(token_ids[:Tr], positions[:Tr], slot_mapping[:Tr],
                                     block_table[:n_real], qsl, n_real, firsts, out, dev,
                                     compact=compact)
                if _shape is not None:
                    STEP_PROFILE.device.stop(_tok)
                    _ms = (STEP_PROFILE.now() - _tm) * 1e3
                    STEP_PROFILE.record_kinded("v4_merged", Tr, _ms, _shape["ctx"])
                    STEP_PROFILE.record(f"v4_merged_{_shape['fill']}", Tr, _ms)
                    STEP_PROFILE.record("v4_merged_segments",
                                        _shape["prompt_segments"], _ms)
        finally:
            for m in moes:
                m._ep_pad_rows = None
        # every real 1-token row is its own sequence, so `out[:Tr]` above is right in
        # both layouts; past the real rows (pads) the sampler reads zeros
        out[n_real if compact else Tr:].zero_()
        if _prof and phase is not None:
            STEP_PROFILE.record(phase, n_real, (STEP_PROFILE.now() - _t) * 1e3)
        return out

    def _first_positions(self, positions, qsl, rows) -> list:
        """The first position of each step row in ``rows``, from the model runner's
        host rows when it handed them over (`takes_host_rows`, `host_rows_for`), else
        one device read (`.tolist()`), as `_forward_paged` reads them. Under the async
        serve loop a device read waits for the previous step's kernels."""
        idx = [int(qsl[i]) for i in rows]
        host = host_rows_for(self._host_rows, qsl, int(positions.shape[0]))
        if host is not None:
            return [int(p) for p in np.asarray(host[1])[idx]]
        return [int(p) for p in positions[idx].tolist()]

    def _lockstep_mtp_step(self, moes, token_ids, positions, slot_mapping, block_table,
                           qsl, n_seqs, dev, dtype, max_seq_len: int = 0,
                           compact: bool = False, spec_slots=None, pairs=(), nv: int = 0,
                           full: bool = False):
        """THE MTP CONVOY STEP (E3b of): ONE forward per
        rank, chosen by the kinds of this rank's real rows, never by their token count.
        Reached from `_forward_paged_lockstep` only with pad mode on (`_mtp_convoy_on`),
        after its checks; ``T == plan.tokens`` there.

        Pad mode makes every decode row a PAIR: a verify row (``spec_k = 1``) or a
        padded row (one token and a dead second position). ``pairs`` are the step rows
        of two positions, padded rows first, the last ``nv`` verify (`forward`). Every
        other real row is a prompt or chunk row, a one-token admission included (a
        request admitted with one token is labelled prefill and is not padded).

        * no real row: the dummy. Each main layer's `ep_dummy_dispatch` at T_group,
          then the MTP FFN's at ``W_mtp``. Also on a round where every peer replays a
          verify graph (E4): the replay makes the same 44 exchanges at the same two
          widths, so the idle rank needs no graph of its own.
        * only pairs: the verify forward (`_pairs_into` -> `_decode_pairs`) at the
          group's width (``ep_tokens = T_group``). It replays the verify graph of
          ``T_group / 2`` rows when this rank holds that key (E4, the EP replay rule of
          `_decode_pairs`), else it runs eagerly; it never captures. The async shift
          carry runs as on one GPU.
        * any prompt or chunk row, one-token admissions included: one
          `_forward_ragged` over every real row, its verify rows passed as ``spec``,
          its padded rows' dead positions as ``dead``. A one-token admission is a
          1-token segment of it (a ``plain`` segment, as on one GPU), not a separate
          1-token forward.

        Every main layer's exchange pads to T_group (``_ep_pad_rows``); the MTP FFN's
        to ``W_mtp = _decode_pad(T_group)``, ``min(T_group, max_num_seqs)``: a pass
        keeps one row per real sequence, at most ``max_num_seqs`` and at most
        ``T_r <= T_group`` (`_ep_mtp_moe`). So every rank makes the main exchanges at
        T_group, in layer order, then exactly one MTP exchange at ``W_mtp``, which is
        what `ep_exchange_plan` gives the ledger. Under Mega MoE both pads choose the
        buffer (`MegaLayer._pad`), so every rank picks the same one.

        The convoy's pad rows (prompt-shaped, slot -1, after every real row) are left
        out of every forward, and their outputs are zeros. The sampled rows are the
        one-GPU roads': ``[n_seqs, vocab]`` with row i sequence i's sampled row (a
        padded row's LIVE row, a verify row's draft row) in the short layout
        (`sampled_rows_only`, not ``full``); else ``[T_group, vocab]`` by flat row, a
        padded row's logits at its live row ``qsl[i]``, a verify row's at both. First
        positions come from the runner's host rows (`_first_positions`)."""
        plan = self._ep_plan
        T = int(token_ids.shape[0])
        self._refuse_mtp_decode_round(T)
        n_real = n_seqs - len(plan.pad_rows)
        if any(i in plan.pad_rows for i in range(n_real)):
            raise RuntimeError("EP lockstep: a convoy pad row sits before a real row; "
                               "the one-forward step needs the real rows first")
        pairs = list(pairs)
        if any(i >= n_real for i in pairs):
            raise RuntimeError(f"EP lockstep: rows {pairs} of two positions reach past the "
                               f"{n_real} real rows; a convoy pad row is never a pair")
        # The ragged forward is the only one-forward road of a step with a prompt row. Under
        # EP the ranks agree it at load and a server with it off stops there, on every rank
        # (`GenerationModelRunner._agree_ep_start`, `tnd.config.mtp_under_ep_refusal`), so
        # this raise is reached only by a caller past both (a test, a hand-built model);
        # with the flag agreed, every rank raises here, before any exchange.
        if not ragged_on():
            raise RuntimeError(
                "EP lockstep: the MTP convoy step needs the ragged forward, and "
                f"TND_V4_RAGGED={os.environ.get('TND_V4_RAGGED', '1')!r} / "
                f"TND_V4_FEED_FUSED={os.environ.get('TND_V4_FEED_FUSED', '1')!r} turn it "
                "off; no other road keeps every rank at one MTP exchange per step")
        Tr = int(qsl[n_real])
        short = not full and (bool(compact) or bool(self.sampled_rows_only))
        out = torch.empty(n_seqs if short else T, self.vocab_size, device=dev, dtype=dtype)
        mtp = self._ep_mtp_moe()
        units = [*moes, mtp] if mtp is not None else list(moes)
        for m in moes:
            m._ep_pad_rows = T
        if mtp is not None:
            mtp._ep_pad_rows = self._decode_pad(T)
        qr = [int(qsl[i]) for i in range(n_real + 1)]
        slots_r = None if spec_slots is None else spec_slots[:n_real]
        step = (token_ids[:Tr], positions[:Tr], slot_mapping[:Tr], block_table[:n_real])
        _prof = STEP_PROFILE.enabled
        _t = STEP_PROFILE.now() if _prof else 0.0
        try:
            if n_real == 0:
                for m in units:
                    m.ep_dummy_dispatch()
                if _prof:
                    STEP_PROFILE.record("v4_lockstep_mtp_dummy", 0,
                                        (STEP_PROFILE.now() - _t) * 1e3)
            elif len(pairs) == n_real:
                self._pairs_into(out, step, qr, pairs, nv, max_seq_len, slots_r, short,
                                 _spec_mark() if _prof else None, ep_tokens=T)
            else:
                verify, padded = pairs[len(pairs) - nv:], pairs[:len(pairs) - nv]
                firsts = self._first_positions(positions, qsl, range(n_real))
                spec_k = _verify_spec_k(qr, n_real, verify) if verify else None
                # counted as "mixed" like `_lockstep_ragged`'s step, also for a rank of
                # prompt rows only or one-token admissions only
                GRAPH_HITS.record("mixed", False, Tr, "lockstep_ragged")
                self._forward_ragged(*step, qr, n_real, firsts, out, dev,
                                     spec=(slots_r, spec_k), compact=short,
                                     dead=[qr[i] + 1 for i in padded])
                if pairs:
                    self._last_verify_graph = self._last_decode_graph = False
        finally:
            for m in units:
                m._ep_pad_rows = None
        # past the real rows (the convoy's pads) the sampler reads zeros
        out[n_real if short else Tr:].zero_()
        return out

    # ---- per-sequence state -------------------------------------------------

    def _state_for(self, handle: int, fresh: bool, device, dtype,
                   paged_cache=None, block_ids=None):
        from tnd.models.deepseek_v4_decode import V4DecodeState
        if fresh or handle not in self._states:
            self._states[handle] = V4DecodeState(
                self.stack, batch=1, max_seq_len=self.max_seq_len,
                device=device, dtype=dtype, paged_cache=paged_cache,
                block_ids=block_ids)
        return self._states[handle]

    def release(self, handle: int) -> None:
        """Drop a finished sequence's caches. ModelRunner has no hook for this
        yet, so state is also reclaimed by the reset-on-position-0 rule."""
        self._states.pop(int(handle), None)

    def reset(self) -> None:
        self._states.clear()

    # ---- stateless serving path ---------------------------------------------

    #: `_calibrate_kernels` has run.
    _kernels_calibrated: bool = False

    def _calibrate_kernels(self) -> None:
        """The load-time timings that pick a kernel (mHC tiled vs row, FlashInfer vs
        `sparse_attn_2src`, and with ``TND_V4_FP8_GEMM=auto`` the dense FP8 GEMM per
        weight shape and row count), once, outside any capture. Two callers, whichever runs
        first: `prepare_for_graph_capture` (before any graph records the choice) and
        the first CUDA forward (`_window`). The second one covers eager serving, a
        graph runner that failed to start, and `TND_DISABLE_GRAPH_WARMUP=1`, which
        otherwise never measured and so kept the slower kernels."""
        if self._kernels_calibrated or (torch.cuda.is_available()
                                        and torch.cuda.is_current_stream_capturing()):
            return
        self._kernels_calibrated = True
        self._setup_pdl()
        self._setup_mega_ffn()
        self._calibrate_mhc()
        self._calibrate_mhc_cuda()
        self._calibrate_mhc_dg()
        self._calibrate_mhc_small()
        self._calibrate_attn()
        self._calibrate_flashmla_prefill()
        self._calibrate_decode_kernels()
        self._calibrate_prompt_score()
        self._calibrate_dense()
        self._warm_wo_a()
        self._warm_dense_dg()

    def _setup_pdl(self) -> None:
        """``TND_PDL=1`` (`tnd.kernels.pdl`): DeepGEMM launches with programmatic dependent
        launch from here on, before any graph records a launch. TND's own opted-in Triton
        kernels read the same switch at each launch. Off: nothing changes."""
        dev = self.stack.lm_head.weight.device
        if dev.type != "cuda":
            return
        from tnd.kernels import pdl
        on = pdl.pdl_on(dev)
        dg = pdl.configure_deepgemm(dev)
        if on:
            logger.info("V4: programmatic dependent launch on (TND_PDL=1); DeepGEMM get_pdl=%s", dg)

    def _warm_wo_a(self) -> None:
        """With ``TND_V4_WO_A=deepgemm``: build every layer's `wo_a` scale layout and run
        `V4Attention._o_proj_fp8` once at every row count 1 .. ``TND_V4_WO_A_WARM_ROWS``
        (default 8,192, V4's prefill budget per step), before any capture.

        DeepGEMM compiles a kernel the first time a process meets a new config, and
        it picks the config from the row count: a config met first inside a served
        step stalls that step for 2.1-2.6 s (the dense GEMMs, 1xB200,
        V4 end-to-end DeepGEMM measurement, 2026-10-25). Sampling a
        few sizes is not enough -- a full sweep found configs a 26-point sample had
        missed -- so every size is called. Compiled kernels stay in the on-disk JIT
        cache, so the cost is paid once per host; the sweep itself is a few seconds.
        A failure is logged and left to the first eager call of each size."""
        attns = [m for m in self.modules()
                 if getattr(m, "wo_a_fp8", False) and m.wo_a.weight.is_cuda]
        if not attns:
            return
        import time
        # every row count one forward can bring: the prefill budget plus the decode rows that
        # ride in the same step (Mega MoE's prefill-side buffer is sized the same way)
        rows = self._warm_rows()
        t0 = time.perf_counter()
        try:
            from tnd import startup_cache as sc
            for a in attns:
                a._wo_a_dg_scale()
            a = attns[0]
            dev = a.wo_a.weight.device
            o = torch.zeros(rows, a.n_heads, a.head_dim, dtype=torch.bfloat16, device=dev)
            pos = torch.zeros(rows, dtype=torch.long, device=dev)
            freqs = self.stack.freqs_for(0)
            # one call per kernel config, not per row count, once the startup cache holds the
            # warm set (`tnd.startup_cache.warmed_rows`)
            got = sc.warmed_rows(
                "v4_wo_a_warm", {"rows": rows, "n_heads": int(a.n_heads),
                                 "head_dim": int(a.head_dim), "groups": int(a.n_groups),
                                 "o_lora_rank": int(a.o_lora_rank),
                                 "wo_a": list(a.wo_a.weight.shape),
                                 "rope_head_dim": int(a.rope_head_dim),
                                 "sms": _dg_num_sms()},
                range(1, rows + 1), lambda m: a._o_proj_fp8(o[:m], freqs, pos[:m]),
                code=_warm_code("tnd.models.deepseek_v4_attention", "tnd.kernels.v4_decode_fused"),
                device=dev, sync=lambda: torch.cuda.synchronize(dev), describe="fp8_einsum")
        except Exception as e:  # noqa: BLE001 -- each size compiles on its first eager call
            logger.warning("V4 wo_a FP8: warm-up failed (%s); a size met first in a served "
                           "step compiles there", e)
            return
        logger.info("V4 wo_a FP8 (DeepGEMM fp8_einsum): %d layers' scales built, rows 1..%d "
                    "warmed with %d calls in %.1f s", len(attns), rows, got["called"],
                    time.perf_counter() - t0)

    def _warm_rows(self) -> int:
        """Every row count one forward can bring: the prefill budget plus the decode rows
        that ride in the same step (Mega MoE's prefill-side buffer is sized the same way).
        The decode rows are the runner's top bucket (`prepare_for_graph_capture` records it
        in `_mega_decode_rows` before the warm-ups run), which auto-config may lift above
        128 (`tnd.cuda_graph.decode_graph_top_bucket`)."""
        return int(os.environ.get("TND_V4_WO_A_WARM_ROWS", "0") or 0) or (
            self._mega_ctx.P.max_tokens if self._mega_ctx is not None
            else max(int(os.environ.get("TND_V4_PREFILL_BATCH_TOKENS", "8192")),
                     int(os.environ.get("TND_MAX_PREFILL_TOKENS", "0") or 0))
            + max(BATCH_BUCKETS[-1], int(getattr(self, "_mega_decode_rows", 0) or 0)))

    @staticmethod
    def dense_dg_layers(modules, cuda_only: bool = True) -> list:
        """One `Fp8BlockLinear` per distinct ``[N, K]`` of ``modules`` that can take
        DeepGEMM's ``fp8_fp4_gemm_nt`` (``gemm`` deepgemm or auto, block 128): the
        layers themselves and the joint ones built from them, which are not
        submodules -- an attention's ``wq_a | wkv`` (`V4Attention._in_proj`) and an
        MLP's ``w1 | w3`` (``_w13``). Builds the joint layers first, as the first
        eager call would."""
        from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
        cand = []
        for m in modules:
            if isinstance(m, Fp8BlockLinear):
                cand.append(m)
            if callable(getattr(m, "_in_proj", None)) and hasattr(m, "wq_a") and hasattr(m, "wkv"):
                w = m._in_proj()
                if isinstance(w, tuple) and isinstance(w[0], Fp8BlockLinear):
                    cand.append(w[0])
            if callable(getattr(m, "_w13", None)) and hasattr(m, "w1") and hasattr(m, "w3"):
                w = m._w13()
                if isinstance(w, Fp8BlockLinear):
                    cand.append(w)
        seen, out = set(), []
        for m in cand:
            key = tuple(int(v) for v in m.weight.shape)
            if (key not in seen and m.block == 128 and m.gemm in ("deepgemm", "auto")
                    and (m.weight.is_cuda or not cuda_only)):
                seen.add(key)
                out.append(m)
        return out

    def _warm_dense_dg(self) -> None:
        """Run every dense FP8 layer shape that can take DeepGEMM at every row count
        1 .. `_warm_rows` where its route is DeepGEMM, before any capture and before
        serving (``TND_V4_DENSE_DG_WARM=0`` skips it).

        DeepGEMM picks a kernel config from the row count and compiles it the first
        time a process meets it. Measured on one B200:
        a config of the joint ``wq_a | wkv`` GEMM ([1536, 4096]) compiled inside a
        served mixed step (2 prompts + 30 decode rows, 4,553-5,509 tokens) and held
        every stream for 2.2-2.25 s, once per server start, a different config each
        start. `_warm_wo_a` does the same for ``wo_a``. Compiled kernels stay in
        the on-disk JIT cache, so a host pays the compiles once; the sweep itself
        takes seconds. A failure is logged and left to the first eager call."""
        if os.environ.get("TND_V4_DENSE_DG_WARM", "1") == "0" or not torch.cuda.is_available():
            return
        import time
        t0 = time.perf_counter()
        try:
            layers = self.dense_dg_layers(list(self.modules()))
            if not layers:
                return
            from tnd import startup_cache as sc
            from tnd.kernels.deepgemm_ops import fp8_block_linear_dg
            rows = self._warm_rows()
            dev = layers[0].weight.device
            kmax = max(int(m.weight.shape[1]) for m in layers)
            x = torch.zeros(rows, kmax, dtype=torch.bfloat16, device=dev)
            calls = swept = 0
            code = _warm_code("tnd.kernels.deepgemm_ops", "tnd.kernels.v4_fp8_linear",
                              "tnd.models.deepseek_v4_fp8_linear", "tnd.kernels.v4_dense_select")
            for lay in layers:
                N, K = lay.weight.shape
                xs = x[:, :K]
                dg_rows = [m for m in range(1, rows + 1) if lay.route(m, dev) == "deepgemm"]
                if not dg_rows:
                    continue
                scale = lay.dg_scale()

                def call(m, xs=xs, lay=lay, scale=scale):
                    fp8_block_linear_dg(xs[:m], lay.weight_fp8, scale, out_dtype=torch.bfloat16)
                # every row count whose route is DeepGEMM on a miss; one per kernel config on a
                # hit (`tnd.startup_cache.warmed_rows`)
                got = sc.warmed_rows(
                    "v4_dense_dg_warm", {"N": int(N), "K": int(K), "rows": _row_runs(dg_rows),
                                         "sms": _dg_num_sms()},
                    dg_rows, call, code=code, device=dev, describe=f"[{int(N)}, {int(K)}]")
                calls += got["called"]
                swept += len(dg_rows)
            torch.cuda.synchronize(dev)
        except Exception as e:  # noqa: BLE001 -- each size compiles on its first eager call
            logger.warning("V4 dense FP8 GEMM: DeepGEMM warm-up failed (%s); a size met first "
                           "in a served step compiles there", e)
            return
        logger.info("V4 dense FP8 GEMM (DeepGEMM fp8_fp4_gemm_nt): %d shapes %s, %d calls for "
                    "%d DeepGEMM row counts over rows 1..%d, warmed in %.1f s", len(layers),
                    [tuple(int(v) for v in m.weight.shape) for m in layers], calls, swept, rows,
                    time.perf_counter() - t0)

    def _mega_decode_bound(self) -> int:
        """The rows of the largest forward Mega MoE's decode-side buffer D serves: the top
        decode bucket (`prepare_for_graph_capture`), the per-step sequence budget the runner
        gave (`set_spec_slot_space`: a convoy step's 1-token forward pads to at most it), and
        128; ``TND_V4_MEGA_DECODE_ROWS`` replaces it. Doubled with MTP (2 rows per sequence)."""
        env_dec = int(os.environ.get("TND_V4_MEGA_DECODE_ROWS", "0") or 0)
        dec = env_dec or max([self._mega_decode_rows, int(getattr(self, "_spec_slot_space", 0) or 0),
                              BATCH_BUCKETS[-1]])
        if self.spec_active:
            dec *= 2                       # the MTP verify step: 2 rows per sequence
        return int(dec)

    def _setup_mega_ffn(self) -> None:
        """With ``TND_V4_FFN=mega``: make Mega MoE's buffers (`deepseek_v4_mega.MegaFFNContext`)
        and compile and warm the chain at every row count a forward can bring, before any
        capture. Two buffers, decode side D and prefill side P. On one GPU the two sides of a
        mixed step run on two streams. Under expert parallelism both are on an NCCL group:
        P sized to the dispatcher's per-rank bound, D to the decode rows (`_mega_decode_bound`,
        the group's largest), and each forward takes the one its group-agreed rows fit
        (`MegaFFNContext.buffer_for`); ``TND_V4_MEGA_EP_DECODE_BUFFER=0`` keeps one buffer.

        Like `_warm_wo_a`, every row count is called once: DeepGEMM compiles a kernel the
        first time it meets a config, and a config met first inside a served step stalls
        it for seconds. Unlike `_warm_wo_a` a failure raises: with the routed experts
        converted there is no other path to fall back to. Under EP every rank runs the
        same sequence, so the warm-up calls meet in the collective."""
        from tnd.models.deepseek_v4_mega import MegaFFNContext, ep_group, layers_of
        layers = layers_of(self.stack)
        if not layers or self._mega_ctx is not None:
            return
        import time
        moe0 = self.stack.blocks[0].ffn
        world, rank = int(moe0.ep_world), int(moe0.ep_rank)
        dev = layers[0].gate_w.device
        t0 = time.perf_counter()
        if world > 1:
            d = moe0._ep_dispatcher
            if d is None or not hasattr(d, "max_tokens"):
                raise RuntimeError("TND_V4_FFN=mega under TND_EP_WORLD_SIZE>1 needs the EP "
                                   "dispatcher attached (its max_tokens sizes Mega MoE's buffer)")
            rows = int(d.max_tokens())
            # D's bound and the switch must be the group's: each buffer is one rendezvous, and
            # a forward's buffer is chosen from its rows against this bound on every rank
            from tnd import _ep_load_agree as _la
            from tnd.models.deepseek_v4_mega import ep_decode_buffer_on
            ex = _la.load_exchange(d)
            dec = self._mega_decode_bound()
            if ex is not None:
                _la.agree_setting(ex, "TND_V4_MEGA_EP_DECODE_BUFFER",
                                  1 if ep_decode_buffer_on() else 0, dev)
                dec = -_la.agree_min(ex, -dec, dev)
            ctx = MegaFFNContext(self, layers, world, rank, min(dec, rows), rows,
                                 group=ep_group(world, rank))
        else:
            dec = self._mega_decode_bound()
            # a step's prefill group plus the 1-token rows that ride in the same forward
            # (the 2026-10-29 probe saw 8,192 + ~30 rows), so it is one call, not two slices
            pre = max(int(os.environ.get("TND_V4_PREFILL_BATCH_TOKENS", "8192")),
                      int(os.environ.get("TND_MAX_PREFILL_TOKENS", "0") or 0)) + dec
            ctx = MegaFFNContext(self, layers, 1, 0, dec, pre)
        self._mega_ctx = ctx
        # warm-up: every row count on layer 0, decode side then prefill side. Under EP the
        # decode side serves forwards of at most `ctx.decode_rows` rows, so it is warmed that far.
        warm = int(os.environ.get("TND_V4_MEGA_WARM_ROWS", "0") or 0) or ctx.P.max_tokens
        d_top = ctx.decode_rows if (world > 1 and ctx.P is not ctx.D) else ctx.D.max_tokens
        sides = [("decode", ctx.D, d_top)] + ([("prefill", ctx.P, ctx.P.max_tokens)]
                                              if ctx.P is not ctx.D else [])
        blk0 = self.stack.blocks[0]
        D, HC = layers[0].dim, int(blk0.hc_mult)
        # `bf16_mega_gate` compiles one kernel per routing kind and row-count config: V4-Flash's
        # layers 0-2 route by hash (`fix_routing_mask`), the rest by score + bias. Warming
        # layer 0 alone left the bias kind to compile inside served steps (1x B300, PR 901
        # as-is, 2026-11-04: 16 gate kernels compiled during the c16 and c64 contract cells).
        other = next((l for l in layers if l.hash != layers[0].hash), None)
        # One call per kernel config, not per row count, once the startup cache holds the warm
        # set (`tnd.startup_cache.warmed_rows`): a miss sweeps
        # every row count with DeepGEMM's config printing on and records which row counts brought
        # a new config of mega_mhc, the gate or Mega MoE.
        from tnd import startup_cache as sc
        from tnd.kernels.v4_mhc_fused import _state_of, dg_sms_for
        agree = None
        if world > 1:
            from tnd._ep_load_agree import load_exchange
            agree = _agree_warm_set(load_exchange(moe0._ep_dispatcher), dev)
        n = swept = 0
        for path, buf, cap in sides:
            top = min(cap, warm)
            x = torch.zeros(top, D, dtype=torch.bfloat16, device=dev)
            stream = torch.zeros(top, HC, D, dtype=torch.bfloat16, device=dev)
            post = torch.ones(top, HC, dtype=torch.float32, device=dev)
            comb = torch.full((top, HC, HC), 1.0 / HC, dtype=torch.float32, device=dev)
            ids = torch.zeros(top, dtype=torch.int64, device=dev)

            def call(t, path=path, x=x, stream=stream, post=post, comb=comb, ids=ids, buf=buf):
                with ctx.using(buf):        # this side's buffer, whatever `t` is
                    layers[0].step(x[:t], stream[:t], post[:t], comb[:t], ids[:t], path=path)
                if other is not None:
                    other._gate(x[:t], ids[:t], buf.sym.topk_idx[:t], buf.sym.topk_weights[:t])
                # mega_mhc's SM count is a kernel parameter DeepGEMM does not print
                return [("TndMegaMhcSms", str(dg_sms_for(D, t)))]
            got = sc.warmed_rows(
                "v4_mega_warm", {"side": path, "rows": top, "buffer_rows": int(buf.max_tokens),
                                 "world": world, "rank": rank, "D": int(D), "HC": HC,
                                 "inter": int(ctx.inter), "experts": int(ctx.n_experts),
                                 "topk": int(ctx.topk), "hash_and_bias": other is not None,
                                 "sms": _dg_num_sms(), "mhc_state": _state_of(int(D))},
                range(1, top + 1), call,
                code=_warm_code("tnd.models.deepseek_v4_mega", "tnd.kernels.v4_mhc_fused"),
                device=dev, agree=agree, describe=f"{path} side")
            n += got["called"]
            swept += top
        torch.cuda.synchronize(dev)
        # Every bare `torch.cuda.graph(...)` (the model runner's decode graphs, the verify
        # graphs) captures on PyTorch's one default capture stream; the V4 graph families
        # capture on their own streams after eager warm-ups there. Prime the default one.
        cs = torch.cuda.graph.default_capture_stream
        if cs is None:
            cs = torch.cuda.graph.default_capture_stream = torch.cuda.Stream()
        ctx.prime_stream(cs, layers[0])
        logger.info("V4 mega FFN: buffers made and the chain warmed at %d of %d row counts in "
                    "%.1f s", n, swept, time.perf_counter() - t0)

    def _make_select_graphs_p(self, buckets):
        """The P-bound selecting family (one GPU, ``TND_V4_FFN=mega``): batch buckets 1, 2,
        4, 8 that the main family also has. None when Mega MoE has one buffer or is off."""
        ctx = self._mega_ctx
        if ctx is None or not ctx.split:
            return None
        small = [b for b in (1, 2, 4, 8) if b in {int(x) for x in buckets}]
        return _p_select_graphs(small) if small else None

    # the overlap split's decode stream while this model runs the prefill half
    # (`model_runner._forward_overlap`), else None
    _decode_join = None

    def _replay_alone(self) -> None:
        """Before a captured replay on the overlap split's prefill side: wait for the
        decode half's stream, where a decode graph of this model may be replaying. TND assumes one
        captured graph at a time (`v4_fi_sparse_decode._buffers`: every captured
        call shares one workspace set; `model_runner` STREAM CHOICE). A GPU-side
        wait: the host keeps enqueueing."""
        if self._decode_join is not None:
            torch.cuda.current_stream().wait_stream(self._decode_join)

    def _decode_rows_prefill_side(self, token_ids, positions, slot_mapping, block_table,
                                  max_seq_len: int, spec_slots=None):
        """`_decode_rows` for the PREFILL side of a mixed step under ``TND_V4_FFN=mega`` on
        one GPU. The decode side's graphs hold Mega MoE buffer D and may be replaying on the
        main stream right now, so these rows replay the P-bound family (`_select_graphs_p`)
        or run eagerly, both on buffer P. ``pside_1tok`` in `GRAPH_HITS` counts them (0 of
        183 prefill-side forwards had such rows on the SWE-bench workload, plan §7a)."""
        B = int(token_ids.shape[0])
        graphs = self._select_graphs_p
        with self._mega_ctx.prefill_side():
            if (graphs is not None and graphs.can_replay(token_ids)
                    and self._comps is not None and "index" in self._comps):
                kmax = self.select_kmax_for(max_seq_len)
                Bb = graphs.bucket_for(B)
                if kmax is not None and Bb is not None:
                    GRAPH_HITS.record("pside_1tok", True, B)
                    self._last_decode_graph = True
                    self._replay_alone()
                    return graphs.run(self, B, kmax, token_ids, positions,
                                      slot_mapping, block_table, spec_slots)
            GRAPH_HITS.record("pside_1tok", False, B,
                              "no_p_family" if graphs is None else "eager")
            self._last_decode_graph = False
            return self._decode_paged(token_ids, positions, slot_mapping,
                                      block_table, max_seq_len, spec_slots=spec_slots)

    def _calibrate_dense(self) -> None:
        """With ``TND_V4_FP8_GEMM=auto``: time every route that can run each distinct
        dense FP8 weight shape, cold, at the decode buckets and prefill sizes, and
        keep the fastest per size (`v4_dense_select`); build both scale layouts on
        every such layer before any graph records a route. Other values: nothing to do.
        A failure leaves each layer to calibrate itself on its first eager call."""
        from tnd.models.deepseek_v4_fp8_linear import Fp8BlockLinear
        if not any(isinstance(m, Fp8BlockLinear) and m.gemm == "auto" and m.weight.is_cuda
                   for m in self.stack.modules()):
            return
        from tnd.kernels import v4_dense_select as sel
        try:
            n = sel.calibrate_modules(self.stack)
        except Exception as e:  # noqa: BLE001 -- layers calibrate lazily instead
            logger.warning("V4 dense FP8 GEMM: per-size calibration failed (%s); each layer "
                           "calibrates on its first eager call", e)
            return
        logger.info("V4 dense FP8 GEMM: %d weight shapes calibrated per size", n)

    def _calibrate_mhc(self) -> None:
        """Measure where the tiled mHC pair beats the row kernels on this GPU
        (`v4_mhc_fused.calibrate_tiled`) before any graph records the choice."""
        blk = self.stack.blocks[0] if len(self.stack.blocks) else None
        fn = getattr(blk, "hc_ffn_fn", None)
        if fn is None or not fn.is_cuda:
            return
        from tnd.kernels import v4_mhc_fused as M
        if not M.mhc_tiled_on():
            return
        try:
            with torch.inference_mode():
                t = M.calibrate_tiled(fn, blk.hc_ffn_scale, blk.hc_ffn_base, blk.hc_mult,
                                      blk.hc_sinkhorn_iters, blk.norm_eps, blk.hc_eps,
                                      blk.ffn_norm_weight)
        except Exception as e:  # noqa: BLE001 -- the fixed switch stays
            logger.warning("V4 mHC: tiled-vs-row calibration failed (%s); tiled from %d rows",
                           e, M.TILED_MIN_ROWS)
            return
        D = fn.shape[1] // blk.hc_mult
        frm = M._TILED_FROM.get(D)
        logger.info("V4 mHC kernels, ms per step row/tiled by rows: %s -> tiled from %s rows",
                    ", ".join(f"{b}:{r:.3f}/{q:.3f}" for b, (r, q) in sorted(t.items())),
                    "never" if frm is None or frm >= (1 << 62) else frm)
        # F2 of finishing V4 TP: the tile by measurement. Only when
        # the tiled pair is in use and no env flag pins the tile. Since
        # the mHC tile-margin change: V4.1's form (V4.1 parity
        # step C1): the reduce tile swept too, and a measured tile replaces the fixed one
        # only when 10 % faster (`_pick_tile`). On 2026-11-02 develop's plain argmin
        # picked the post_only tile per rank by a coin toss (16x4 / 32x4 / 16x8 /
        # 32x8 on one server's four ranks), and two V4-Flash servers of one build
        # served different greedy text. TND_V4_MHC_TILE_SWEEP=0 keeps that form:
        # the grids at K 64, the fastest tile outright, no reduce sweep.
        if (frm is not None and frm < (1 << 62)
                and not os.environ.get("TND_V4_MHC_BLOCK_M") and not os.environ.get("TND_V4_MHC_WARPS")):
            sweep = os.environ.get("TND_V4_MHC_TILE_SWEEP", "1") == "1"
            try:
                with torch.inference_mode():
                    tiles = M.calibrate_tile(fn, blk.hc_ffn_scale, blk.hc_ffn_base, blk.hc_mult,
                                             blk.hc_sinkhorn_iters, blk.norm_eps, blk.hc_eps,
                                             blk.ffn_norm_weight,
                                             **({} if sweep else dict(reduce_tiles=(), margin=0.0)))
            except Exception as e:  # noqa: BLE001 -- the fixed tile stays
                logger.warning("V4 mHC: tile calibration failed (%s); BLOCK_M=%d warps=%d stay",
                               e, M.BLOCK_M, M.TILED_WARPS)
                return
            for form, res in tiles.items():
                if form == "reduce":
                    best = M._REDUCE_CHOICE.get(D)
                    if best is not None:
                        logger.info("V4 mHC reduce tile: BLOCK_R=%d BLOCK_DR=%d (%s ms at %s rows; the fixed %dx%d: %s)",
                                    best[0], best[1], "/".join(f"{v:.3f}" for v in res[best]),
                                    "/".join(str(r) for r in M.TILE_CALIBRATE_ROWS), M.BLOCK_R, M.BLOCK_DR,
                                    "/".join(f"{v:.3f}" for v in res[(M.BLOCK_R, min(M.BLOCK_DR, D))])
                                    if (M.BLOCK_R, min(M.BLOCK_DR, D)) in res else "n/a")
                    continue
                best = M._TILE_CHOICE.get((D, form))
                if best is None:
                    continue
                fixed = (M.BLOCK_M, M.TILED_WARPS, min(M.BLOCK_K, D // M.nsplit_for(D)))
                base = res.get(fixed)
                logger.info("V4 mHC tile [%s]: BLOCK_M=%d warps=%d BLOCK_K=%d (%s ms at %s rows; the fixed %dx%dx%d: %s)",
                            form, best[0], best[1], best[2],
                            "/".join(f"{v:.3f}" for v in res[best]),
                            "/".join(str(r) for r in M.TILE_CALIBRATE_ROWS),
                            *fixed, "/".join(f"{v:.3f}" for v in base) if base else "n/a")

    def _calibrate_mhc_cuda(self) -> None:
        """Measure where the CUDA mHC step (`v4_mhc_fused.calibrate_cuda`) beats the Triton
        kernels on this GPU, after their own switch and tile are set, before any graph
        records the choice."""
        blk = self.stack.blocks[0] if len(self.stack.blocks) else None
        fn = getattr(blk, "hc_ffn_fn", None)
        if fn is None or not fn.is_cuda:
            return
        from tnd.kernels import v4_mhc_fused as M
        try:
            with torch.inference_mode():
                t = M.calibrate_cuda(fn, blk.hc_ffn_scale, blk.hc_ffn_base, blk.hc_mult,
                                     blk.hc_sinkhorn_iters, blk.norm_eps, blk.hc_eps,
                                     blk.ffn_norm_weight)
        except Exception as e:  # noqa: BLE001 -- the Triton kernels stay
            M._CUDA_FROM.clear()
            logger.warning("V4 mHC: CUDA step calibration failed (%s); the Triton kernels stay", e)
            return
        if not t:
            logger.info("V4 mHC CUDA step: not eligible (op %s, hc_fn %s, dot %s)",
                        "present" if M.cuda_step_op() is not None else "absent", fn.dtype, M.mhc_dot())
            return
        D = fn.shape[1] // blk.hc_mult
        frm = M._CUDA_FROM.get(D)
        logger.info("V4 mHC CUDA step, ms per step (post+pre + pre-only) triton/cuda by rows: %s -> CUDA from %s rows",
                    ", ".join(f"{b}:{a:.3f}/{c:.3f}" for b, (a, c) in sorted(t.items())),
                    "never" if frm is None or frm >= (1 << 62) else frm)

    def _calibrate_mhc_dg(self) -> None:
        """Measure up to which row count DeepGEMM's `mega_mhc` beats the mHC step's other
        routes (`v4_mhc_fused.calibrate_dg`), after their own choices are set, before any graph
        records the choice; then prime PyTorch's default capture stream for it (the model
        runner's bare `torch.cuda.graph` captures there). Off under tensor parallelism (TP keeps
        its routes). With the mega FFN chain on, this covers the attention half; the FFN half
        runs `mega_mhc` inside the chain."""
        blk = self.stack.blocks[0] if len(self.stack.blocks) else None
        fn = getattr(blk, "hc_ffn_fn", None)
        if fn is None or not fn.is_cuda or getattr(self.stack, "tp", None) is not None:
            return
        from tnd.kernels import v4_mhc_fused as M
        args = (fn, blk.hc_ffn_scale, blk.hc_ffn_base, blk.hc_mult, blk.hc_sinkhorn_iters,
                blk.norm_eps, blk.hc_eps, blk.ffn_norm_weight)
        try:
            with torch.inference_mode():
                t = M.calibrate_dg(*args)
                upto = M._DG_UPTO.get(fn.shape[1] // blk.hc_mult, 0) if t else 0
                if upto:
                    # mega_mhc compiles a kernel per row-count config: every size it serves, now
                    D, hc = fn.shape[1] // blk.hc_mult, blk.hc_mult
                    xw = torch.zeros(upto, D, dtype=torch.bfloat16, device=fn.device)
                    sw = torch.zeros(upto, hc, D, dtype=torch.bfloat16, device=fn.device)
                    pw = torch.ones(upto, hc, dtype=torch.float32, device=fn.device)
                    cw = torch.full((upto, hc, hc), 1.0 / hc, dtype=torch.float32, device=fn.device)
                    for b in range(1, upto + 1):
                        if M.dg_takes(D, b):   # only the sizes the dispatch sends to it
                            M._hc_step_dg(xw[:b], sw[:b], pw[:b], cw[:b], *args[:3], *args[4:])
                    torch.cuda.synchronize(fn.device)
                    cs = torch.cuda.graph.default_capture_stream
                    if cs is None:
                        cs = torch.cuda.graph.default_capture_stream = torch.cuda.Stream()
                    M.prime_dg_stream(cs, *args)
        except Exception as e:  # noqa: BLE001 -- the other routes stay
            M.clear_dg()
            logger.warning("V4 mHC: DeepGEMM mega_mhc calibration failed (%s); the other routes stay", e)
            return
        if not t:
            logger.info("V4 mHC DeepGEMM step: not available here")
            return
        D = fn.shape[1] // blk.hc_mult
        on = [r for r, w in M._DG_TABLE.get(D, ()) if w]
        logger.info("V4 mHC DeepGEMM step (mega_mhc), ms per post+pre step tnd/dg by rows: %s -> "
                    "mega_mhc at the calibrated sizes %s (a batch takes the choice of the "
                    "smallest calibrated size at or above it)",
                    ", ".join(f"{b}:{a:.3f}/{c:.3f}" for b, (a, c) in sorted(t.items())),
                    ",".join(map(str, on)) or "none")

    def _calibrate_mhc_small(self) -> None:
        """Measure where the small-row mHC pair (`v4_mhc_fused.calibrate_small`) beats the route
        the step takes without it (`mega_mhc` where `calibrate_dg` chose it), per size up to 64
        rows, before any graph records the choice. Off under tensor parallelism, as `mega_mhc`.
        Covers the attention half; the FFN half inside the mega chain keeps `mega_mhc`, which
        writes Mega MoE's FP8 input."""
        blk = self.stack.blocks[0] if len(self.stack.blocks) else None
        fn = getattr(blk, "hc_ffn_fn", None)
        if fn is None or not fn.is_cuda or getattr(self.stack, "tp", None) is not None:
            return
        from tnd.kernels import v4_mhc_fused as M
        args = (fn, blk.hc_ffn_scale, blk.hc_ffn_base, blk.hc_mult, blk.hc_sinkhorn_iters,
                blk.norm_eps, blk.hc_eps, blk.ffn_norm_weight)
        try:
            with torch.inference_mode():
                t = M.calibrate_small(*args)
        except Exception as e:  # noqa: BLE001 -- the other routes stay
            M._SMALL_TABLE.clear()
            logger.warning("V4 mHC: small-row pair calibration failed (%s); the other routes stay", e)
            return
        if not t:
            logger.info("V4 mHC small-row pair: not eligible (op %s, hc_fn %s, dot %s)",
                        "present" if M.small_step_op() is not None else "absent", fn.dtype, M.mhc_dot())
            return
        D = fn.shape[1] // blk.hc_mult
        on = [r for r, w in M._SMALL_TABLE.get(D, ()) if w]
        logger.info("V4 mHC small-row pair, ms per post+pre step route/small by rows: %s -> the pair at "
                    "the calibrated sizes %s (PDL %s)",
                    ", ".join(f"{b}:{a:.4f}/{c:.4f}" for b, (a, c) in sorted(t.items())),
                    ",".join(map(str, on)) or "none", M._pdl(fn.device))

    def _calibrate_attn(self) -> None:
        """Measure up to how many rows FlashInfer's sparse MLA decode beats
        `sparse_attn_2src` on this GPU (`v4_fi_sparse_decode.calibrate`) before any
        graph records the choice. Not measured (no SM100/SM103, no such FlashInfer
        kernel, ``TND_V4_FI_DECODE=0``, a failure): the decode step keeps
        `sparse_attn_2src`."""
        attn = getattr(self.stack.blocks[0], "attn", None) if len(self.stack.blocks) else None
        sink = getattr(attn, "attn_sink", None)
        if sink is None or not sink.is_cuda:
            return
        if not v4_fi_decode_allowed():
            logger.info("V4 decode attention: sparse_attn_2src on every row count "
                        "(TND_V4_FI_DECODE=0)")
            return
        from tnd.kernels import v4_fi_sparse_decode as fi_dec
        q = torch.empty(1, 1, attn.n_heads, attn.head_dim, dtype=torch.bfloat16,
                        device=sink.device)
        if not fi_dec.supported(q, None, attn.window_size):
            return
        try:
            with torch.inference_mode():
                t = fi_dec.calibrate(attn.n_heads, sink.device)
        except Exception as e:  # noqa: BLE001 -- sparse_attn_2src stays
            logger.warning("V4 attention: FlashInfer sparse decode calibration failed (%s); "
                           "decode keeps sparse_attn_2src", e)
            return
        logger.info("V4 decode attention, us per call sparse_attn_2src/FlashInfer by rows: %s "
                    "-> FlashInfer up to %s rows", ", ".join(
                        f"{b}:{a:.1f}/{f:.1f}" for b, (a, f) in sorted(t.items())),
                    fi_dec._FI_MAX_ROWS.get(attn.n_heads, 0))
        if self._entries_use_fp8_page():
            self._calibrate_attn_fp8_page()

    def _entries_use_fp8_page(self) -> bool:
        """Whether this model stores (or is configured to store) compressed entries in FP8 pages."""
        decided = getattr(self, "_kv_lane_formats", None)
        if v4_entries_format(decided=decided)[0] == "fp8_page":
            return True
        if self._comps:
            for c in self._comps.values():
                p = getattr(c, "packed", None)
                if p is not None and getattr(p, "format", None) == "fp8_page":
                    return True
        return False

    def _calibrate_attn_fp8_page(self) -> None:
        """Measure up to how many rows FlashInfer's selected-entry FP8-page decode
        bridge (`decode_fp8_page`) beats `sparse_attn_2src(t2_page=...)` on this GPU,
        and reserve the captured scratch buffer for the winning size."""
        attn = getattr(self.stack.blocks[0], "attn", None) if len(self.stack.blocks) else None
        sink = getattr(attn, "attn_sink", None)
        if sink is None or not sink.is_cuda or not v4_fi_decode_allowed():
            return
        from tnd.kernels import v4_fi_sparse_decode as fi_dec
        q = torch.empty(1, 1, attn.n_heads, attn.head_dim, dtype=torch.bfloat16,
                        device=sink.device)
        if not fi_dec.supported(q, None, attn.window_size):
            return
        if not fi_dec.fi_decode_fp8_page_allowed():
            logger.info("V4 FP8-page decode attention: sparse_attn_2src on every row count "
                        "(%s=0)", fi_dec.FI_DECODE_FP8_PAGE_ENV)
            return
        idx = next((b.attn.indexer for b in self.stack.blocks
                    if getattr(b.attn, "indexer", None) is not None), None)
        topk = int(idx.index_topk) if idx is not None else 512
        rope = int(getattr(attn, "rope_head_dim", 64) or 64)
        P = None
        if self._comps:
            c4 = self._comps.get(4)
            if c4 is not None and getattr(c4, "entries_per_block", None):
                P = int(c4.entries_per_block)
            else:
                for c in self._comps.values():
                    if getattr(c, "entries_per_block", None):
                        P = int(c.entries_per_block)
                        break
        if P is None:
            csa_r = next((int(b.attn.compress_ratio) for b in self.stack.blocks
                          if getattr(b.attn, "compress_ratio", 0) and getattr(b.attn, "indexer", None) is not None), 4)
            ws = int(getattr(attn, "window_size", 128) or 128)
            P = max(1, ws // max(csa_r, 1))
        try:
            with torch.inference_mode():
                tp = fi_dec.calibrate_fp8_page(attn.n_heads, sink.device, topk=topk, P=P, rope=rope)
        except Exception as e:  # noqa: BLE001 -- sparse_attn_2src stays
            logger.warning("V4 attention: FlashInfer FP8-page decode calibration failed (%s); "
                           "FP8-page decode keeps sparse_attn_2src", e)
            return
        logger.info("V4 FP8-page decode attention, us per call sparse_attn_2src/FlashInfer by rows: "
                    "%s -> FlashInfer up to %s rows", ", ".join(
                        f"{b}:{a:.1f}/{f:.1f}" for b, (a, f) in sorted(tp.items())),
                    fi_dec._FI_PAGE_MAX_ROWS.get(attn.n_heads, 0))

    def _calibrate_flashmla_prefill(self) -> None:
        """Decide, before any graph records it, whether the prefill roads run FlashMLA's
        SM100 sparse prefill or `sparse_attn_2src` on this GPU: `v4_flashmla_prefill.enabled`
        on a one-row query of this rank's head count runs the start-up probe (FlashMLA must
        launch, match the Triton kernel and be faster) and logs the one
        ``V4 FlashMLA sparse prefill: on|off (...)`` line. No CUDA attention: nothing."""
        attn = getattr(self.stack.blocks[0], "attn", None) if len(self.stack.blocks) else None
        sink = getattr(attn, "attn_sink", None)
        if sink is None or not sink.is_cuda:
            return
        from tnd.kernels import v4_flashmla_prefill as fm
        q = torch.zeros(1, int(attn.n_heads), int(attn.head_dim), dtype=torch.bfloat16,
                        device=sink.device)
        try:
            fm.enabled(q)
        except Exception as e:  # noqa: BLE001 -- the first prefill decides instead
            logger.warning("V4 FlashMLA sparse prefill: start-up decision failed (%s: %s); "
                           "the first prefill decides", type(e).__name__, e)

    def _calibrate_decode_kernels(self) -> None:
        """Choose, per row count, between the warp-per-head CUDA kernels and the Triton kernels of
        the attention's per-head ops -- the q path's RMS + RoPE, the o path's de-rotation (bf16 and
        FP8 for wo_a) and the indexer's query with its head weights -- measured on this GPU before
        any graph records a choice (`tnd.kernels.route_table`).
        Both sides give the same bits. Not measured (no op in the build, another geometry, a
        failure): each call takes the fallback bound of `heads_kernel` / `index_query_kernel`."""
        attn = getattr(self.stack.blocks[0], "attn", None) if len(self.stack.blocks) else None
        sink = getattr(attn, "attn_sink", None)
        if sink is None or not sink.is_cuda:
            return
        from tnd.kernels import route_table as rt
        from tnd.kernels import v4_decode_fused as vdf
        from tnd.kernels import v4_index_prefill as vip
        dev = sink.device
        try:
            got = vdf.calibrate_heads(attn.n_heads, attn.head_dim, attn.rope_head_dim, dev,
                                      eps=attn.eps)
            idx = next((b.attn.indexer for b in self.stack.blocks
                        if getattr(b.attn, "indexer", None) is not None), None)
            if idx is not None:
                from tnd.models.deepseek_v4_compressor import FP4_BLOCK
                got.update(vip.calibrate_index_query(idx.n_heads, idx.head_dim, idx.rope_head_dim,
                                                     FP4_BLOCK, dev, hw_scale=idx.head_scale))
        except Exception as e:  # noqa: BLE001 -- the fallback bounds serve
            logger.warning("V4 decode kernels: CUDA/Triton calibration failed (%s: %s); each call "
                           "takes the fallback bound", type(e).__name__, e)
            return
        for op in got:
            logger.info("V4 decode kernel %s, route by rows (us per call): %s", op, rt.describe(op))

    def _calibrate_prompt_score(self) -> None:
        """Choose the prompt chunk's indexer score route per context bucket
        (`tnd.dsa_index.calibrate_prompt_score`), before any graph records it: TND's
        kernel, or DeepGEMM's MXFP4 MQA logits where it is measured faster on this GPU
        AND its top-k agrees with TND's up to bf16 rounding ties. TND's kernel
        everywhere when DeepGEMM cannot run here (not sm_100/103, no DeepGEMM, another
        indexer shape), under tensor parallelism (that road never takes DeepGEMM), or
        when the probe fails. ``TND_V4_PROMPT_SCORE=dg|native`` overrides the table
        for an A/B and is logged as an override."""
        from tnd import dsa_index as di
        csa = [b.attn for b in self.stack.blocks
               if b.attn.compress_ratio and b.attn.indexer is not None]
        dev = self.stack.lm_head.weight.device
        if not csa or dev.type != "cuda":
            return
        di.set_prompt_score_table({})
        raw = os.environ.get(di.PROMPT_SCORE_ENV, "").strip()
        ov = di.prompt_score_override()
        if raw and ov is None:
            logger.warning("%s=%r is neither dg nor native: ignored, the load-time timing "
                           "decides", di.PROMPT_SCORE_ENV, raw)
        if ov is not None:
            logger.info("auto-config: prompt score = %s on every bucket -- override %s=%s "
                        "(no load-time timing)", ov, di.PROMPT_SCORE_ENV, raw)
            return
        from tnd.config import tp_world_size
        from tnd.kernels import v4_index_dg_prompt as dgp
        idx, ratio = csa[0].indexer, int(csa[0].compress_ratio)
        index = dev.index if dev.index is not None else torch.cuda.current_device()
        if getattr(idx, "head_sharded", False) or tp_world_size() > 1:
            why = "tensor parallelism: the prompt score is reduced or row-split, a road DeepGEMM does not take"
        else:
            why = dgp._route_reason(index, int(idx.n_heads), int(idx.head_dim))
        if why:
            logger.info("auto-config: prompt score = native per bucket {} -- %s", why)
            return
        rows = self._mega_ctx.P.max_tokens if self._mega_ctx is not None else _PREFILL_BATCH_TOKENS
        t0 = time.perf_counter()
        try:
            table, cells, reasons = di.calibrate_prompt_score(
                index, int(idx.n_heads), int(idx.head_dim), int(idx.index_topk), ratio,
                rows_budget=int(rows), max_ctx=int(getattr(self, "rope_seq_len", self.max_seq_len)))
        except Exception as e:  # noqa: BLE001 -- a failed probe keeps TND's kernel
            di.set_prompt_score_table({})
            torch.cuda.empty_cache()
            logger.warning("auto-config: prompt score = native per bucket {} -- load-time timing "
                           "raised %s: %s", type(e).__name__, e)
            return
        wins = set(table.values())
        route = "dg" if wins == {True} else "native" if wins <= {False} else "mixed"

        def cell(e):
            c = cells[e]
            times = (f"{c['native_ms']:.3f}/{c['dg_ms']:.3f} ms native/dg, "
                     if "dg_ms" in c else "")
            rows_d = (f"{c['rows_differ']}/{c['rows']} rows differ, "
                      if "rows_differ" in c else "")
            return (f"{e * ratio}: {'dg' if table[e] else 'native'} "
                    f"({times}{rows_d}{reasons[e]})")
        logger.info("auto-config: prompt score = %s per bucket {%s} -- load-time timing "
                    "(%.1f s)", route, "; ".join(cell(e) for e in sorted(cells)),
                    time.perf_counter() - t0)

    def prepare_for_graph_capture(self, buckets) -> None:
        """Called by the runner before it captures the decode graphs. With
        `TND_V4_MOE_KERNEL=fi`, run FlashInfer's fused MoE once per shape it will
        meet inside a capture, so its JIT and autotune never happen there (one
        layer's weights suffice: the compiled kernel and the tuning cache are per
        shape). The shapes are `fi_warm_shapes`: under expert parallelism the
        kernel sees the DISPATCHED PACKET -- `world * bucket` rows, one expert
        per row -- not `bucket` rows of `top_k`, and warming only the latter
        left the EP shape to JIT inside capture on 2026-09-21.

        With `TND_V4_MOE_KERNEL=trtllm`, run FlashInfer's autotuner over the
        trtllm MoE instead (`trtllm_autotune`), once per top_k the captures will
        use (`top_k`, plus 1 for the EP packet), with the tactics kept on disk
        between starts."""
        from tnd.models.deepseek_v4_stacked_experts import _FI_MAX_TOKENS, moe_kernel_name
        self._mega_decode_rows = max([int(b) for b in buckets] + [self._mega_decode_rows])
        self._calibrate_kernels()
        if self.spec_active and os.environ.get("TND_V4_VERIFY_GRAPH", "1") == "1":
            # The verify step's graphs. Captured at load once the decode warmup
            # has bound the arenas (`capture_verify_graphs`, M1c).
            self._verify_graphs = _VerifyGraphs(sorted({int(x) for x in buckets}))
        if self.supports_cuda_graph:
            # This model's own decode graphs, on the runner's batch buckets: the
            # non-selecting lane (contexts up to the limit) always, and with
            # `TND_V4_SELECT_GRAPHS` on one selecting lane per context bucket past
            # the limit. All captured at load (`capture_select_graphs`), except when
            # `mtp_skips_load_decode_graphs` holds (MTP on, no TP group; one GPU or EP
            # with peers): none at load (one GPU: a key on first use).
            self._select_graphs = _SelectGraphs(buckets)
            logger.info("V4 decode graphs on: batch buckets %s, the non-selecting lane, "
                        "selecting context buckets %s", self._select_graphs.buckets,
                        list(select_ctx_buckets()) or "none (TND_V4_SELECT_GRAPHS=0)")
        if select_graphs_on() and self.supports_cuda_graph:
            self._select_graphs_p = self._make_select_graphs_p(buckets)
        kernel = moe_kernel_name()
        if self._warm_sm12x_if_chosen(buckets, kernel):
            return
        if kernel not in ("fi", "trtllm"):
            return
        # TND_V4_FFN=mega frees the converted layers' TRT-LLM experts. Since M1d the MTP
        # block converts with the main layers, so with Mega MoE on no layer keeps them and
        # this finds none and returns (CPU only, not run on a GPU, branch not on develop)
        mtp = getattr(self.stack, "mtp", None)
        moe = next((getattr(b, "ffn", None)
                    for b in list(self.stack.blocks) + ([mtp] if mtp is not None else [])
                    if getattr(getattr(b, "ffn", None), "experts_stacked", None) is not None
                    and getattr(b.ffn, "_mega", None) is None), None)
        se = getattr(moe, "experts_stacked", None)
        if kernel == "trtllm":
            if se is None or not getattr(se, "trtllm_layout", False):
                return
            from tnd.models.deepseek_v4 import v4_field
            from tnd.models.deepseek_v4_stacked_experts import _TRTLLM_TUNE_MAX, trtllm_autotune
            top_k = int(v4_field(self._config, "num_experts_per_tok", 6) or 6)
            ep_attached = getattr(moe, "_ep_dispatcher", None) is not None
            ep_world = int(getattr(moe, "ep_world", 1)) if ep_attached else 1
            # The same shape rule as fi: under EP the kernel sees the packet, one
            # expert per row, so top_k 1 needs its own tactics.
            shapes = fi_warm_shapes(buckets, top_k, self.spec_active, ep_world, _FI_MAX_TOKENS,
                                    ep_attached=ep_attached, bounded=False)
            tp_local = ((int(moe.n_routed_experts), int(moe.ep_expert_offset))
                        if getattr(moe, "_tp_experts", False) else None)
            rep = trtllm_autotune(se, sorted({k for _, k in shapes}), local=tp_local)
            logger.info("V4 trtllm MoE autotune before capture: %d token buckets (1..%d) x top_k %s "
                        "in %.1f s; tactics file %s (%s)", rep["buckets"], _TRTLLM_TUNE_MAX,
                        rep["top_ks"], rep["seconds"], rep["cache"],
                        "reused" if rep["reused"] else "new")
            return
        if se is None or not getattr(se, "w13_interleave64", False):
            return
        from tnd.models.deepseek_v4 import v4_field
        top_k = int(v4_field(self._config, "num_experts_per_tok", 6) or 6)
        ep_attached = getattr(moe, "_ep_dispatcher", None) is not None
        ep_world = int(getattr(moe, "ep_world", 1)) if ep_attached else 1
        bounded = os.environ.get("TND_V4_MOE_FI_WRAPPER", "0") == "1"
        shapes = fi_warm_shapes(buckets, top_k, self.spec_active, ep_world, _FI_MAX_TOKENS,
                                ep_attached=ep_attached, bounded=bounded)
        logger.info("V4 fused-MoE warm shapes before capture (ep_world=%d, dispatcher=%s): %s",
                    ep_world, ep_attached, shapes)
        # Timed per shape: on the 2026-10-09 B300 benchmark node this loop was
        # 12 of the server's 27 start-up minutes and the log could not say
        # which shape, nor whether it was compile (disk-cacheable) or tuning.
        t_all = time.perf_counter()
        slow = []
        tp_kw = ({"num_experts": int(moe.n_routed_experts), "offset": int(moe.ep_expert_offset)}
                 if getattr(moe, "_tp_experts", False) else {})
        for rows, k in shapes:
            t0 = time.perf_counter()
            se.warm_fi_shape(rows, k, **tp_kw)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if dt >= 2.0:
                slow.append(f"({rows}, {k}) {dt:.1f}s")
        logger.info("V4 fused-MoE warm: %d shapes in %.1f s%s", len(shapes),
                    time.perf_counter() - t_all,
                    ("; shapes over 2 s: " + ", ".join(slow)) if slow else "")

    def _warm_sm12x_if_chosen(self, buckets, kernel: str) -> bool:
        """`_warm_fi_sm12x` when the experts' route is `fi-sm12x`, and only then; True when it ran."""
        if kernel != "fi-sm12x":
            return False
        self._warm_fi_sm12x(buckets)
        return True

    def _warm_fi_sm12x(self, buckets) -> None:
        """Before any capture, for FlashInfer's sm_120 expert GEMM (`fi-sm12x`): every
        layer's scale grids go to the kernel's layout (`_fi_sm12x_scales`, refused inside a
        capture), then one layer runs each decode shape eagerly so the CuTe DSL compiles
        every tile those shapes pick (`select_tile` keys on rows per expert) here and not
        inside a capture. The shapes are `fi_warm_shapes`' (the same rule as `fi`)."""
        from tnd.models.deepseek_v4 import v4_field
        mtp = getattr(self.stack, "mtp", None)
        stacks = [getattr(getattr(b, "ffn", None), "experts_stacked", None)
                  for b in list(self.stack.blocks) + ([mtp] if mtp is not None else [])]
        stacks = [se for se in stacks if se is not None and se.w13_packed.is_cuda]
        if not stacks:
            return
        for se in stacks:
            se._fi_sm12x_scales()
        moe = next(b.ffn for b in list(self.stack.blocks) + ([mtp] if mtp is not None else [])
                   if getattr(getattr(b, "ffn", None), "experts_stacked", None) is stacks[0])
        top_k = int(v4_field(self._config, "num_experts_per_tok", 6) or 6)
        ep_attached = getattr(moe, "_ep_dispatcher", None) is not None
        ep_world = int(getattr(moe, "ep_world", 1)) if ep_attached else 1
        from tnd.models.deepseek_v4_stacked_experts import _FI_MAX_TOKENS
        shapes = fi_warm_shapes(buckets, top_k, self.spec_active, ep_world, _FI_MAX_TOKENS,
                                ep_attached=ep_attached, bounded=False)
        se = stacks[0]
        t0 = time.perf_counter()
        for rows, k in shapes:
            x = torch.zeros(rows, se.dim, dtype=torch.bfloat16, device=se.w13_packed.device)
            ids = (torch.arange(rows * k, device=x.device) % se.n_experts).view(rows, k)
            wts = torch.full((rows, k), 1.0 / k, device=x.device)
            se.forward(x, ids.to(torch.int32), wts)
        torch.cuda.synchronize()
        logger.info("V4 fi-sm12x warm before capture: %d layers' scales in FlashInfer's layout; "
                    "%d shapes %s in %.1f s", len(stacks), len(shapes), shapes,
                    time.perf_counter() - t0)

    def unbind_kv_cache(self) -> None:
        """Forget the arenas and graphs bound to the runner's current KV cache, so
        the next forward binds the next one. The model runner measures its
        memory on a probe pool first and calls this before it builds the sized
        pool (`GenerationModelRunner._measure_memory`). The kernel choices and
        the MoE warm-up stay: they do not depend on the cache."""
        self._win = None
        self._comps = {}
        self._plane_bind_key = self._ring_bind_key = None     # they hold the old arenas
        self._trash_block = None
        self._bt_like = None
        self._pf_graphs = None
        self._chunk_graphs = None
        if self._select_graphs is not None:
            self._select_graphs = _SelectGraphs(self._select_graphs.buckets)
        if getattr(self, "_select_graphs_p", None) is not None:
            self._select_graphs_p = _p_select_graphs(self._select_graphs_p.buckets)
        if getattr(self, "_verify_graphs", None) is not None:
            self._verify_graphs = _VerifyGraphs(self._verify_graphs.buckets)
        self._select_faults_host = self._select_faults_slots = None
        self._state_faults_free = self._state_faults_inflight = None
        self._state_faults_slots = self._state_faults_slot_evs = None
        self._state_faults_slot_pending = None
        self._spec_draft = self._spec_reject = self._spec_last_drafts = None
        self._spec_shift = None
        self._spec_last_accept = None
        # the first real chunk logs its peak against the measured reserve
        self._chunk_peak_logged = self._ragged_peak_logged = False

    def prefill_graph_shapes(self):
        """The graphs THIS process captures: ``(shapes, lockstep_shapes, cap, note)``.

        Without an EP dispatcher: the ``(B, S)`` grid up to `_PF_GRAPH_MAX_TOKENS`
        (4,096 padded tokens), no lockstep family. With one: the ``(B, S)`` arm is
        never reached (every EP step is a convoy step, `_forward_paged_lockstep`),
        so the process captures the convoy family instead -- `lockstep_graph_shapes`
        bounded by the dispatcher's ``max_tokens()``, the scheduler's proven
        per-step bound the dispatcher was sized from (the graph capture containment rule:
        one token bound, derived once; a warmup wider than it trips the C++
        ``TORCH_CHECK(M <= capacity_)``). ``note`` says which family and why.
        """
        cap = _PF_GRAPH_MAX_TOKENS
        moes = self._ep_moes()
        if moes:
            d = moes[0]._ep_dispatcher
            bound = int(d.max_tokens()) if hasattr(d, "max_tokens") else cap
            ls = lockstep_graph_shapes(bound)
            world = int(d.world_size()) if hasattr(d, "world_size") else -1
            note = (f"V4 prefill graphs under the EP convoy (world {world}): {len(ls)} "
                    f"(1, S, T_pad) graphs, T_pad from {ep_pad_grid(bound)} -- the dispatcher's "
                    f"max_tokens {bound} bounds both (default (B, S) cap {cap}); the (B, S) "
                    f"family is not captured (every EP step is a convoy step)")
            return [], ls, bound, note
        return graph_shapes(max_tokens=cap), [], cap, None

    def capture_prefill_graphs(self, host=None) -> None:
        """Capture the padded-prefill CUDA graphs (`TND_V4_PREFILL_GRAPHS`, default
        on), one per `graph_shapes` bucket, largest first. Called by the model runner
        right after the decode graphs are captured -- the decode warmup has bound
        the arenas by then -- so no capture ever runs inside a request. A no-op
        with a log line when the flag is off or the route is not the fused CUDA
        bf16 one. Under MTP speculation the prefill graphs and the chunk graphs
        carry the MTP block and return the first draft (`_PrefillGraphs._run`,
        `_ChunkGraphs._run`).

        ``host``: the graph planner (`tnd.graph_family.PlannerHost`, not started).
        The chunk family's sizes then record through it, one context bucket per
        planner family (`capture_chunk_graph_set`)."""
        if not prefill_graphs_on():
            return
        from tnd.kernels.v4_decode_fused import prefill_fused_on
        w = self.stack.lm_head.weight
        why = None
        if not w.is_cuda or w.dtype != torch.bfloat16:
            why = "the fused prefill route needs CUDA bf16 weights"
        elif not prefill_fused_on():
            why = "TND_V4_FUSED_PREFILL=0"
        elif not self.supports_cuda_graph:
            why = "the MoE path is not graph-safe (per-expert experts)"
        elif self._win is None or not self._comps or getattr(self, "_trash_block", None) is None:
            why = "the arenas are not bound yet (no forward has run)"
        elif self._bt_like is None:
            why = "no forward with a block table has run yet"
        elif self.spec_active and self._ep_moes():
            # E3b of, §2.4 row 33: under EP every
            # prompt-bearing MTP step is one eager ragged forward (`_lockstep_mtp_step`), so
            # no prefill or chunk graph would replay, and each recording would hold the MTP
            # FFN's exchange at the recording's own width, not at W_mtp.
            why = ("MTP under expert parallelism: every prompt-bearing convoy step is one "
                   "eager ragged forward (the MTP convoy step), so no prefill or chunk graph "
                   "would replay")
        if why is not None:
            logger.warning("V4 prefill graphs NOT captured: %s; prefill runs eager", why)
            return
        cols, bt_dtype = self._bt_like
        shapes, lockstep_shapes, cap, note = self.prefill_graph_shapes()
        if note:
            logger.info(note)                       # said once, at load (D4)
        if not shapes and not lockstep_shapes:
            logger.warning("V4 prefill graphs NOT captured: no bucket fits the %d-token "
                           "cap; prefill runs eager", cap)
            return
        graphs = _PrefillGraphs(shapes, cols, bt_dtype, lockstep_shapes=lockstep_shapes)
        graphs.capture_all(self)
        self._pf_graphs = graphs
        if chunk_graphs_on():
            self._capture_chunk_graphs(cols, bt_dtype, host)

    def _capture_chunk_graphs(self, cols: int, bt_dtype, host=None) -> None:
        """One `_ChunkGraphs` per size in TND_V4_CHUNK_GRAPH_ROWS, largest first;
        a size whose capture runs out of memory is dropped and the smaller ones
        still capture (`capture_chunk_graph_set`). `tnd.serve` reads the captured
        sizes back as the prefill budget. ``host``: the graph planner, as in
        `capture_prefill_graphs`.

        Under MTP the recordings carry the MTP block and return the chunk's draft
        (`_ChunkGraphs._run`; MTP chunk graphs, C1)."""
        window = max((getattr(b.attn, "window_size", 0) or 0) for b in self.stack.blocks)
        pads_for = None
        moes = self._ep_moes()
        if moes:
            # Under the convoy a chunk forward exchanges at the step's T_pad,
            # which is predictable only on the pad grid (`ep_pad_target`,
            # prefill graphs on and a dispatcher that publishes its bound).
            # A size keeps the grid values that hold its rows.
            d = moes[0]._ep_dispatcher
            bound = int(d.max_tokens()) if hasattr(d, "max_tokens") else 0
            grid = tuple(ep_pad_grid(bound)) if (bound and prefill_graphs_on()) else ()

            def pads_for(rows, grid=grid):
                return tuple(t for t in grid if t >= rows)
        bs = int(self._win.block_size)
        sizes = chunk_graph_rows(bs if not moes else None)
        # The context ladder follows the block table (and the RoPE tables):
        # the rungs the server can reach plus the reach itself, so a chunk
        # ending anywhere in the table has a bucket
        # (the chunk-graph context follows the context).
        rope = min(self.stack._rope_plain.shape[0], self.stack._rope_compressed.shape[0])
        buckets = chunk_ctx_buckets_for(cols, bs, rope, min(sizes) if sizes else 1)
        if buckets and max(buckets) < cols * bs:
            logger.info("V4 chunk graphs: context buckets %s stop at %d of the block "
                        "table's %d tokens (TND_V4_CHUNK_GRAPH_CTX names the list, or the "
                        "RoPE tables hold %d positions); chunks ending past %d run eager "
                        "(past_context_bucket)", buckets, max(buckets), cols * bs, rope,
                        max(buckets))
        cs = capture_chunk_graph_set(self, sizes, buckets, cols, bt_dtype, bs,
                                     window=window, pads_for=pads_for, host=host)
        if cs is not None:
            self._chunk_graphs = cs
            if not moes:
                cs.measure(self)                # logs the load-time prices

    def merges_mixed_step(self, batch: dict) -> bool:
        """Asked by the model runner before it splits a step of decode rows and
        prefill rows over two streams (`ModelRunner._forward_overlap`). True: the
        step comes here whole and `_forward_paged` runs it as ONE ragged forward
        (`_forward_ragged`), the decode rows riding the prefill rows' kernels.

        Why: a decode row adds almost nothing to a prefill forward's GPU time
        (V4 step parity Phase 0a: a 2,048-row chunk took ~149 ms
        for 0 to 16 decode rows), while the split runs a second 43-layer forward
        for the decode rows, so every dense GEMM, router and MoE launch runs
        twice and each MoE layer reads its experts twice.

        Under MTP the rule is the same. Its decode rows have two positions each,
        so the prefill part is the step's tokens past the decode region's
        (`num_decode_tokens`), not past one token per decode row.

        Refused (the split stays): expert parallelism (the convoy plans its own
        forwards), no ragged forward (`ragged_on`), and a prefill part too small to
        keep the GPU busy (`merged_step_wanted`)."""
        if self._ep_plan is not None or self._ep_moes():
            return False
        nt, nd = int(batch.get("num_tokens", 0)), int(batch.get("num_decodes", 0))
        if int(batch.get("num_spec_rows", 0) or 0):
            nd = int(batch.get("num_decode_tokens", nd))
        return ragged_on() and merged_step_wanted(nt - nd)

    def mixed_route_free(self, batch: dict) -> bool:
        """May the runner's chooser (`tnd.mixed_route`) send this mixed step either way?
        No under expert parallelism: the convoy plans its own forwards.

        Under MTP yes, as with MTP off. The load-time price builds its decode rows as
        MTP pairs when this model serves pairs (`mtp_skips_load_decode_graphs`, the
        assembler's pad mode), so it times the decode half a served step runs."""
        return not (self._ep_plan is not None or self._ep_moes())

    def verify_capture_missing(self, rows: int, max_seq_len: int):
        """The `_VerifyGraphs` key a step of ``rows`` MTP pairs at ``max_seq_len`` would
        capture on first use (`_VerifyGraphs.run`), or None when it replays a graph captured
        at load or runs eagerly. Host-side. The load-time mixed-route price asks it: a dummy
        step must not capture a graph the KV pool was not sized for."""
        g = getattr(self, "_verify_graphs", None)
        bb = g.bucket_for(int(rows)) if g is not None else None
        if bb is None:
            return None
        replay, kmax = self._verify_graph_kmax(int(max_seq_len))
        key = (int(bb), None if kmax is None else int(kmax))
        return key if replay and key not in g._graphs else None

    def register_graph_families(self, host) -> None:
        """Register this model's graph families with the C++ graph planner
        (`tnd.graph_family.PlannerHost`): one per decode lane width, the
        non-selecting lane included (`_SelectGraphs.register`), one per chunk context bucket
        (`_ChunkGraphSet.register`) and, under MTP, one per verify lane width
        (`_VerifyGraphs.register`). The model keeps only its shapes, captures
        and replays; the planner decides which recordings each step replays, and
        when to record a new size or drop one. Under EP the families register too
        (their captures agreed across ranks, `graph_family.capture_at_load`), but
        `_decode_step` keeps its EP rule (`_ep_replay_ok`) and records nothing
        while serving.
        The (B, S) prompt graphs stay outside the planner until phase 2b.

        A family the load-time captures already registered (``host`` passed to
        `capture_select_graphs` / `capture_prefill_graphs`, `graph_family.capture_at_load`)
        is not registered twice. Under EP with MTP the verify families register too
        (E4 of), unpriced; serving replays them by the EP
        replay rule, not by a plan."""
        g = self._select_graphs
        if g is not None and g._graphs and not g.lanes:
            g.register(self, host)
        cs = self._chunk_graphs
        if cs is not None and hasattr(cs, "register") and not getattr(cs, "families", None):
            cs.register(self, host)
        # One family per verify lane width (the C++ graph planner).
        # It fails closed on its own: a raise here leaves the verify steps on the
        # smallest-bucket rule and the planner still starts for the families above
        # (2026-11-22: one raise here turned the planner off for every family).
        # Under EP (E4 of) the keys were captured on every
        # rank in one agreed order and a key lost on any rank was dropped on all
        # (`_VerifyGraphs.capture_agreed`), so every rank registers the same families.
        # They are bookkeeping there: rank 0's convoy plan has no verify part
        # (`GraphPlanner::convoy_plan`), and `_decode_pairs` replays by the EP rule
        # (`_ep_verify_key`), never by a plan. No price was measured under EP, so the
        # recordings are unpriced.
        vg = getattr(self, "_verify_graphs", None)
        if vg is not None and vg._graphs and not vg.families:
            try:
                vg.register(self, host)
            except Exception as e:  # noqa: BLE001 -- see the comment above
                logger.warning("graph planner: the V4 verify families failed to register "
                               "(%s: %s); verify steps keep the smallest-bucket rule",
                               type(e).__name__, e)

    def mtp_skips_load_decode_graphs(self) -> bool:
        """Does this model serve MTP PAIRS, every decode row two positions? MTP is on, no
        TP group is attached, and either no MoE layer has an EP dispatcher attached or the
        layers exchange with peer ranks (`_ep_moes`, EP world above 1).

        When it holds, pad mode is on (serve.py, llm.py: the C++ assembler pads a decode
        row without a draft to two positions), and this model's own decode graphs
        (`capture_select_graphs`, both the non-selecting lane and the selecting lanes) are
        not captured at load: under MTP with pad mode no 1-token decode row is left to
        replay them.

        * One GPU: a 1-token row past `graph_ctx_limit` (none in pad mode) would capture
          its selecting key on first use.
        * Expert parallelism with peers (E3b of): every
          decode row is a pair, so every round with a real row is an MTP convoy step
          (`_lockstep_mtp_step`). No selecting key is captured on first use there either:
          `_decode_rows` replays one under EP only with MTP off (`_ep_replay_ok`), and a
          pair never captures under EP (`_decode_pairs` replays only keys captured at
          load, by the EP replay rule of E4, else runs eagerly).
        * EP world 1 (a dispatcher attached, no peer: `_ep_moes` is empty): False, as
          before E3b. The convoy is not attached there by default, the step takes the
          one-GPU paths, and the decode family captures at load as with MTP off.
        * A TP group: False (TP refuses speculation, `tnd.serve`).

        The runner attaches the dispatcher (`maybe_attach_ep_dispatcher`) and the TP group
        (`attach_tp_group`) before any graph capture, so the answer is final by then."""
        if not self.spec_active or getattr(self, "_tp_group", None) is not None:
            return False
        if not any(getattr(getattr(b, "ffn", None), "_ep_dispatcher", None) is not None
                   for b in self.stack.blocks):
            return True
        return bool(self._ep_moes())

    def plain_decode_graphs_skip(self) -> str | None:
        """Why the model runner records none of its own decode graphs (`CUDAGraphRunner`,
        one per batch bucket) for this model, or None when it records them.

        Whenever this model can capture (`supports_cuda_graph`) it records its own:
        `_SelectGraphs` holds a non-selecting lane (contexts up to `graph_ctx_limit`) on
        the same batch buckets, captured by `capture_select_graphs`. A decode step reaches
        it through the eager forward (`_decode_rows`). Those graphs hold the forward
        only, so the model runner samples outside them. When the model cannot capture,
        the model runner builds no graph runner, so nothing is recorded either way.

        With MTP on and pad mode (`mtp_skips_load_decode_graphs`) the
        non-selecting lane is not captured at load either. The model runner runs one eager
        forward instead (`warm_decode_eager`): it binds the arenas that
        `capture_prefill_graphs`, `capture_select_graphs` and `capture_verify_graphs` need."""
        if not self.supports_cuda_graph:
            return None
        if self.mtp_skips_load_decode_graphs():
            return ("DeepSeek-V4 records its own decode graphs (the non-selecting lane of "
                    "its decode family); with MTP on and pad mode (no TP group; one GPU or "
                    "EP with peers) it does not capture them, and a 1-token row runs "
                    "eagerly (0 of 88,186 "
                    "decode-only steps "
                    "held a 1-token row on K = 1 traffic, 1x B300, 2026-11-27, "
                    "results/vast_b300_2026-11-27_agent_sessions_c30_mtp)")
        return ("DeepSeek-V4 records its own decode graphs (the non-selecting lane of its "
                "decode family, captured at load by capture_select_graphs); the sampler "
                "runs outside them")

    def decode_lane_families(self, cols: int, block_size: int) -> int:
        """How many selecting lane widths `select_graph_keys` captures at load for a block
        table of ``cols`` blocks: each captures every decode batch bucket. The model runner
        prices an added bucket at ``1 + this`` graphs (`tnd.cuda_graph.decode_graph_buckets`,
        which uses it only in its reason line, under the EP convoy); the ``1`` is the
        non-selecting lane, which takes the place of the runner's own decode graphs. 0 when
        the selecting family is off, the model cannot capture, or
        `mtp_skips_load_decode_graphs` holds: there `capture_select_graphs` captures nothing
        at load (one GPU: a key on first use; EP with peers, MTP: none at all). Host
        arithmetic only."""
        if not (select_graphs_on() and self.supports_cuda_graph):
            return 0
        if self.mtp_skips_load_decode_graphs():
            return 0
        max_ctx = int(cols) * int(block_size)
        n = 0
        for b in select_ctx_buckets():
            if b <= self.graph_ctx_limit:
                continue
            n += 1
            if b >= max_ctx:
                break
        return n

    def captured_decode_buckets(self) -> list:
        """The batch buckets each lane width of this model's decode family captured, one
        sorted list per lane width, the non-selecting lane first (`capture_select_graphs`);
        [] before the captures or without the family. The serve path intersects them with
        the model runner's own decode buckets (none for this model) for the EP convoy's
        bucket list (`tnd.cuda_graph.convoy_bucket_export`)."""
        g = self._select_graphs
        if g is None or not g._graphs:
            return []
        per_lane: dict = {}
        for key in g._graphs:
            per_lane.setdefault(key[1], set()).add(int(key[0]))
        return [sorted(per_lane[k]) for k in sorted(per_lane, key=_lane_rank)]

    def plain_decode_buckets(self) -> list:
        """The batch buckets the non-selecting lane holds now, ascending: the decode
        graphs that serve contexts up to `graph_ctx_limit`, in place of the model
        runner's own. [] before the captures, without the family, or when none
        captured. Host only."""
        g = self._select_graphs
        if g is None:
            return []
        return sorted({int(k[0]) for k in g._graphs if k[1] is None})

    def plain_decode_pad_prices(self) -> dict:
        """``{batch bucket: ms}``: the all-dummy-row replay price of each non-selecting
        lane graph measured at load (`_SelectGraphs.measure`, or the planner's load
        capture), the counterpart of `CUDAGraphRunner.measure_replay_costs`. {} when
        none was measured."""
        g = self._select_graphs
        if g is None:
            return {}
        out: dict = {}
        for w, pts in g.points.items():
            if w[0] is None:
                out.update({int(b): float(ms) for b, ms in pts.get("pad", {}).items()})
        return out

    def select_graph_keys(self, cols: int, block_size: int) -> list:
        """The ``(batch bucket, lane width)`` pairs a decode step can need when its
        block table has ``cols`` blocks of ``block_size`` tokens, largest first.

        First the non-selecting lane (``None``, contexts up to `graph_ctx_limit`)
        at every batch bucket, then for each batch bucket the selecting lane
        widths, widest first. The non-selecting lane comes first because it
        replaces the model runner's decode graphs, which were recorded first: the
        most-used decode lane gets the room first. The selecting widths come from the context buckets past `graph_ctx_limit`
        (`select_kmax_for` picks the smallest bucket >= the context), up to the
        first bucket that holds ``cols * block_size`` tokens: a wider one is
        unreachable. None of them with `TND_V4_SELECT_GRAPHS=0`. Pure arithmetic
        over static values, so every EP rank computes the same list in the same
        order."""
        g = self._select_graphs
        if g is None:
            return []
        widths = sorted(self._select_lane_widths(cols, block_size), reverse=True)
        bbs = sorted(g.buckets, reverse=True)
        return [(Bb, None) for Bb in bbs] + [(Bb, w) for Bb in bbs for w in widths]

    def _select_lane_widths(self, cols: int, block_size: int) -> list:
        """The indexer lane widths a selecting step can need with a block table of
        ``cols`` blocks of ``block_size`` tokens, ascending: one per context
        bucket past `graph_ctx_limit`, up to the first bucket that holds the
        whole table. Empty when selecting graphs are off."""
        ratio = self._indexed_ratio()
        max_ctx = int(cols) * int(block_size)
        widths = []
        for b in select_ctx_buckets():
            if b <= self.graph_ctx_limit:
                continue
            widths.append(b // ratio)
            if b >= max_ctx:
                break
        return widths

    def verify_graph_keys(self, cols: int, block_size: int) -> list:
        """The ``(batch bucket, lane width)`` keys an MTP verify step can need,
        largest bucket first (the pool grows once). Width None is the
        non-selecting step; an int width the selecting step past
        `graph_ctx_limit`, with the widths `select_graph_keys` uses. A bucket
        counts sequences B; its graph runs 2B token rows. The buckets are the
        decode graph runner's, which always include ``max_num_seqs``
        (`CUDAGraphRunner.__init__`), so every B the scheduler can run has one."""
        g = getattr(self, "_verify_graphs", None)
        if g is None:
            return []
        widths = [None]
        if self._select_graphs is not None:
            widths += sorted(self._select_lane_widths(cols, block_size), reverse=True)
        return [(Bb, w) for Bb in sorted(g.buckets, reverse=True) for w in widths]

    def _ep_load_exchange(self):
        """The EP dispatcher's byte all-to-all for load-time agreements
        (`tnd._ep_load_agree.load_exchange`), or None without a peer."""
        from tnd._ep_load_agree import load_exchange
        moes = self._ep_moes()
        return load_exchange(getattr(moes[0], "_ep_dispatcher", None)) if moes else None

    def _agreed_verify_keys(self, cols: int, block_size: int, exchange) -> list:
        """`verify_graph_keys`, made the same list in the same order on every EP rank:
        the buckets every rank holds (`agree_buckets`), and the selecting lane widths
        every rank reaches (the shortest list: each rank's widths are a prefix of one
        ladder, `_select_lane_widths`, cut where its block table ends). Without
        ``exchange`` (no peer) this rank's own list. Two small collectives."""
        g = self._verify_graphs
        mine = self.verify_graph_keys(cols, block_size)
        if exchange is None or g is None:
            return mine
        from tnd import _ep_load_agree as la
        dev = self.stack.lm_head.weight.device
        buckets = la.agree_buckets(exchange, sorted({int(b) for b in g.buckets}), dev)
        widths = sorted({int(w) for _, w in mine if w is not None})
        n = la.agree_min(exchange, len(widths), dev)
        lanes = [None] + sorted(widths[:n], reverse=True)
        return [(Bb, w) for Bb in sorted(buckets, reverse=True) for w in lanes]

    def captured_verify_widths(self) -> list:
        """The convoy widths (``2 Bb`` tokens) the verify graphs captured, one sorted list
        per lane width (`_VerifyGraphs.token_widths`); [] without them. Under expert
        parallelism with MTP the serve path hands them to the convoy as its bucket list
        (`tnd.serve.export_convoy_buckets`), so ``T_group`` rounds to a width every rank
        can replay at ``T_group / 2`` rows."""
        g = getattr(self, "_verify_graphs", None)
        return g.token_widths() if g is not None and g._graphs else []

    def _arenas_bound(self) -> bool:
        """Have the window, the compressors and the trash block been bound to the
        KV cache (the first forward does it, `_window`)?"""
        bound = (getattr(self, "_win", None), getattr(self, "_comps", None),
                 getattr(self, "_trash_block", None))
        return all(v is not None for v in bound) and bool(bound[1])

    def _verify_capture_refusal(self) -> str | None:
        """Why the MTP verify graphs cannot be captured at load, or None. Expert
        parallelism is no reason since E4 of the keys are
        captured on every rank in one agreed order, with the MTP exchange inside
        (`capture_verify_graphs`). The reasons left read this rank's own state; under EP
        `capture_verify_graphs` agrees them, so every rank captures or none does."""
        if not self._arenas_bound():
            return "the arenas are not bound yet (no forward has run)"
        if getattr(self, "_bt_like", None) is None:
            return "no forward with a block table has run yet"
        if getattr(self, "_spec_draft", None) is None:
            return "the draft store is not allocated yet"
        return None

    def capture_verify_graphs(self, host=None) -> None:
        """Capture every MTP verify graph now, at load (M1c), and, when the graph
        planner will take them (``host``, `tnd.graph_family.PlannerHost`), measure
        each key's replay prices right after the captures (`_VerifyGraphs.measure`).
        The model runner holds `torch.inference_mode()` around this call
        (`capture_model_owned_graphs`), which the price replays need: they copy into
        the static buffers the captures made under it. `register_graph_families`
        later hands the stored prices to the planner and replays nothing, the
        decode lanes' pattern (`_SelectGraphs.measure` / `register`). The startup
        memory probe calls this without a host, so it captures and does not price.

        Called by the model runner after `capture_select_graphs`
        (`_MODEL_OWNED_GRAPHS`). Captured on first use instead, each key stalls
        the served step that meets it for two eager warm-ups and the capture,
        and its memory lands after the KV pool is sized. Captured here, the
        startup memory probe (`GenerationModelRunner._measure_memory`) runs
        this on the probe pool too, so the graphs' memory is in the reserve the
        pool is sized against. The lazy capture in `_VerifyGraphs.run` stays as
        a safety net. Without MTP there is no `_VerifyGraphs` and this returns.

        Under expert parallelism with peers and MTP on, the first agreement runs even on a
        rank without `_VerifyGraphs` (``TND_V4_VERIFY_GRAPH=0`` on that rank alone): that
        rank answers "cannot capture", so every rank captures or none does, and no rank
        waits in the agreement for a peer that returned. A failure that leaves the agreed
        sequence part-way stops the start (`tnd._ep_load_agree.LoadSequenceBroken`,
        `_VerifyGraphs.capture_agreed`)."""
        g = getattr(self, "_verify_graphs", None)
        mtp_on = g is not None or bool(getattr(self, "spec_active", False))
        ep = bool(self._ep_moes()) if mtp_on else False
        if g is None and not ep:
            return
        exchange = self._ep_load_exchange() if ep else None
        if g is None and exchange is None:
            return
        if exchange is None:
            self._capture_verify_graphs_local(g, host)
            return
        from tnd import _ep_load_agree as la
        try:
            self._capture_verify_graphs_agreed(g, exchange)
        except la.LoadSequenceBroken:
            raise
        except Exception as e:
            # This rank leaves the agreed sequence here; its peers would pair their next
            # collective with something else. Stop the start (`capture_model_owned_graphs`).
            raise la.LoadSequenceBroken(
                "V4 verify graphs under expert parallelism: this rank left the load-time "
                f"agreement part-way ({type(e).__name__}: {e})"[:400]) from e

    def _capture_verify_graphs_agreed(self, g, exchange) -> None:
        """`capture_verify_graphs` under expert parallelism with peers. E4 of
        one agreed refusal, one agreed key list, then each
        key agreed (`_VerifyGraphs.capture_agreed`), no price replays (a timed replay is a
        collective whose retry count differs between ranks,
        `_LaneFamily.capture_at_load`). The startup memory probe runs this too (no host),
        so the graphs' memory is in the reserve the pool is sized against, as on one GPU.
        ``g`` None (this rank has no verify graphs): it refuses at the first agreement."""
        from tnd import _ep_load_agree as la
        why = ("TND_V4_VERIFY_GRAPH is off on this rank" if g is None
               else self._verify_capture_refusal())
        # Every rank must capture or none: a capture's warm-ups exchange.
        dev = self.stack.lm_head.weight.device
        if not la.agree_all_ok(exchange, why is None, dev) and why is None:
            why = "a peer rank cannot capture them (its reason is in its own log)"
        if why is not None:
            logger.warning("[TND-MTP-GRAPH] V4 verify graphs NOT captured at load: %s; under "
                           "expert parallelism every verify step runs eagerly", why)
            return
        cols, bt_dtype = self._bt_like
        like = torch.empty((1, cols), dtype=bt_dtype, device=dev)
        keys = self._agreed_verify_keys(cols, self._win.block_size, exchange)
        g.capture_agreed(self, keys, like, exchange)

    def _capture_verify_graphs_local(self, g, host) -> None:
        """`capture_verify_graphs` with no peer to agree with: one GPU, or an EP rig of one
        rank (loopback tests). Unchanged from before E4's fixes."""
        why = self._verify_capture_refusal()
        if why is not None:
            logger.warning("[TND-MTP-GRAPH] V4 verify graphs NOT captured at load: %s; %s", why,
                           "under expert parallelism every verify step runs eagerly"
                           if self._ep_moes() else "each key is captured on first use")
            return
        cols, bt_dtype = self._bt_like
        like = torch.empty((1, cols), dtype=bt_dtype, device=self.stack.lm_head.weight.device)
        if self._ep_moes():
            # an EP rig with no peer to agree with (loopback tests): one rank, one order,
            # no price replays
            keys = self._agreed_verify_keys(cols, self._win.block_size, None)
            g.capture_all(self, keys, like)
            return
        keys = self.verify_graph_keys(cols, self._win.block_size)
        g.capture_all(self, keys, like)
        if host is not None:
            g.measure(self)
            if like.is_cuda:
                # the price runs' inputs and outputs are freed; their segments are
                # returned so the KV grower sees the memory the captures left
                torch.cuda.empty_cache()

    def capture_select_graphs(self, host=None) -> None:
        """Capture every key of this model's decode family now, at load: the
        non-selecting lane (``None``: contexts up to `graph_ctx_limit`, in place of
        the model runner's own decode graphs) and each selecting lane width.

        ``host``: the graph planner (`tnd.graph_family.PlannerHost`, not started).
        Each lane width is then a planner family whose batch buckets record one by
        one through it (`_SelectGraphs.capture_all`, `graph_family.capture_at_load`):
        the planner refuses the buckets that do not fit the room and hands out the
        one that saves the most first; a bucket that fails costs that bucket only.

        Called by the model runner right after `capture_prefill_graphs`. Under
        expert parallelism a capture inside a step would hang: its two eager
        warm-ups each enter the all-to-all while the other ranks run their own
        step (the model runner refuses lazy sampling-graph capture under EP for
        the same reason, `cuda_graph.py`). So every rank captures every key of
        `select_graph_keys` here, in the same order, and its warm-ups meet the
        other ranks' in the collective. `_decode_step` then replays only these
        keys under EP (`_ep_replay_ok`). On one GPU a key captured on first use
        stalls the whole server for its warm-ups and capture (at least 13 times
        in a c64 contract cell, 2026-10-13), so one GPU captures here too and the
        lazy capture in `_SelectGraphs.run` stays only as a safety net.

        With MTP on and pad mode (`mtp_skips_load_decode_graphs`: no TP group; no EP
        dispatcher, or one that exchanges with peers) this captures nothing. Under MTP a
        decode row that holds a draft runs the verify step (`_VerifyGraphs`, which
        has its own selecting keys), so this family serves only 1-token rows (none in
        pad mode), and on K = 1 traffic 0 of 88,186 decode-only steps held one (four dummy-model
        runs). Its load capture cost 56 graphs, 23.4 s in the serving pass plus
        23.1 s and 11.4 s of prices in the startup memory probe, and 0.42 GiB
        (V4-Flash, 1x B300, 2026-11-27,
        `results/vast_b300_2026-11-27_agent_sessions_c30_mtp`). The family object
        stays: such a row past `graph_ctx_limit` captures its key on first use
        (`_SelectGraphs.run`), or runs `_decode_paged` eagerly when the graph
        planner's plan for the step names no lane of this family (`_decode_rows`).
        The non-selecting lane is not used there: a 1-token row under the limit
        runs eagerly (`_decode_graph_kmax`). `verify_graph_keys` still lists every
        selecting lane width: it asks whether the family exists, not what it
        captured."""
        g = self._select_graphs
        if g is None:
            return
        ep = bool(self._ep_moes())
        if self.mtp_skips_load_decode_graphs():
            # a warning under EP, as the refusal it replaces (a decode step there is a pair:
            # it replays a verify graph captured at load, E4, or runs eagerly)
            (logger.warning if ep else logger.info)(
                        "V4 decode graphs not captured at load: MTP is on, so only "
                        "1-token rows use them (0 of 88,186 decode-only steps on K = 1 traffic; "
                        "the load capture cost 56 graphs, 23.4 s and 0.42 GiB on 1x B300, "
                        "2026-11-27, results/vast_b300_2026-11-27_agent_sessions_c30_mtp); %s",
                        "under expert parallelism none is captured on first use either: no "
                        "1-token decode row exists in pad mode, and _ep_replay_ok refuses "
                        "a replay under MTP" if ep else "a key is captured on first use")
            return
        why = None
        if self.spec_active and ep:
            # MTP under EP without pad mode: a TP group beside it, which serve refuses
            why = ("MTP speculation is on without pad mode (a TP group is attached), so its "
                   "dispatches are outside the convoy's agreement")
        elif self._win is None or getattr(self, "_trash_block", None) is None:
            why = "the arenas are not bound yet (no forward has run)"
        elif self._bt_like is None:
            why = "no forward with a block table has run yet"
        if why is not None:
            if ep:
                logger.warning("V4 decode graphs NOT captured under EP: %s; every decode step "
                               "runs eager", why)
            else:
                logger.warning("V4 decode graphs NOT captured at load: %s; each key "
                               "is captured on first use", why)
            return
        cols, bt_dtype = self._bt_like
        if self._comps is not None and "index" in self._comps:
            keys = self.select_graph_keys(cols, self._win.block_size)
        else:
            # No indexed layer: nothing ever selects, so only the non-selecting lane,
            # which needs no indexer. The selecting lanes are refused.
            keys = [(Bb, None) for Bb in sorted(g.buckets, reverse=True)]
            logger.info("V4 selecting decode graphs NOT captured at load: the model has no "
                        "layer with a lightning indexer; the non-selecting lane is captured")
        # With TND_V4_WIDE_TOPK on (the default since 2026-11-10), lanes wider than
        # TOPK_FLAT_MAX_KC (past 64k tokens) take FlashInfer's top_k when it runs here; that is
        # decided by one eager call, which a capture cannot make. With the switch off
        # (TND_V4_WIDE_TOPK=0) this block does nothing and does not probe.
        from tnd.dsa_index import wide_topk_on
        from tnd.kernels.v4_index_score import TOPK_FLAT_MAX_KC, wide_topk_available
        if wide_topk_on() and any(w is not None and w > TOPK_FLAT_MAX_KC for _, w in keys):
            logger.info("V4 wide decode top-k (lanes > %d): %s", TOPK_FLAT_MAX_KC,
                        "FlashInfer top_k" if wide_topk_available() else "torch topk + sort")
        like = torch.empty((1, cols), dtype=bt_dtype, device=self.stack.lm_head.weight.device)
        if host is not None:
            # prices and eager seeds per recording, through the planner
            g.capture_all(self, keys, like, host=host)
            return
        g.capture_all(self, keys, like)
        # No prices when the forward holds a collective (an EP exchange or a TP group):
        # a price replay enters it, and `time_replays(gpu=True)` retries a try the host
        # outran, so ranks replay different counts and stop meeting in the collective.
        # The same rule as `_LaneFamily.capture_at_load` and the runner's own pricing.
        collective = ep or getattr(self, "_tp_group", None) is not None
        if not collective and like.is_cuda:
            # Prices for the best-fit split (`_decode_rows`); a failure leaves the
            # padded single replay.
            try:
                g.measure(self, like)
            except Exception as e:  # noqa: BLE001
                g.points.clear()
                g.replays = 0
                logger.warning("V4 decode graphs: replay prices not measured (%s); "
                               "the graph planner replays the smallest bucket that holds a "
                               "batch", e)

    def _window_row_bytes(self, head_dim: int) -> int:
        """Bytes ONE window slot costs, in the layout the arena is allocated with.

        bf16: `2 * head_dim`. fp8 (`TND_V4_WINDOW_FP8=1`): one byte per non-rope
        lane, one E8M0 exponent per `FP8_WINDOW_BLOCK` of them, and the rotated
        tail still bf16 -- 583 bytes against 1,024 on V4-Flash. The auto-sizer
        divides the KV budget by this, so getting it wrong either wastes blocks
        or overcommits the card.
        """
        return v4_window_row_bytes(head_dim, self._window_rope_dim(),
                                   has_mtp=bool(self.stack.n_mtp_layers))

    def _window_rope_dim(self) -> int:
        """The rotated tail width the fp8 window leaves unquantised, as the
        reference does (`act_quant(kv[..., :-rd], 64)`)."""
        return int(getattr(self.stack.blocks[0].attn, "rope_head_dim", 0) or 0)

    def kv_cache_spec(self, block_size: int, *, storage: str | None = None, **_unused):
        """DeepSeek-V4's cache spec (`tnd.kv_spec.v4_cache_spec`): the lanes it
        stores and their formats, from the built stack.

        The generic dense spec (43 layers x K and V x 512) does not describe V4.
        `BaseModelRunner` sizes the block pool from this spec, then
        `build_v4_kv_cache` allocates the ENTRY and INDEXER lanes (plus one spare
        trash block) and `_window` allocates the window and the softmax state,
        binding the compressors onto the cache's lanes (`_compressors(kv_cache=)`).
        Together they allocate exactly ``bytes_per_block`` a block, once.

        The native lanes are priced in `V4_KV_DTYPE` (bf16). The window is in
        planes (no bytes in the block pool) when window planes are on. The HCA
        softmax state is per request once the server declared its slots
        (`set_spec_slot_space`). ``storage``: `tnd.kv_spec.kv_storage_mode`, the
        env when None; decides the indexer keys' format (`v4_index_format`).
        Called with keyword arguments of the generic signature
        (`tnd.kv_spec.declared_spec`), which V4 does not need."""
        from tnd.kv_spec import MXFP4, v4_cache_spec
        head_dim = self.stack.blocks[0].attn.head_dim
        index_head_dims = {}
        head_sharded = False
        for b in self.stack.blocks:
            if b.attn.compress_ratio and b.attn.indexer is not None:
                index_head_dims.setdefault(b.attn.compress_ratio, b.attn.indexer.head_dim)
                head_sharded = head_sharded or bool(getattr(b.attn.indexer, "head_sharded", False))
        decided = getattr(self, "_kv_lane_formats", None)
        has_mtp = bool(self.stack.n_mtp_layers)
        wfmt, wreason = v4_window_format(has_mtp=has_mtp, decided=decided)
        ifmt, ireason = v4_index_format(storage=storage, head_sharded=head_sharded,
                                        decided=decided)
        efmt, ereason = v4_entries_format(storage=storage, decided=decided)
        if ifmt == MXFP4 and index_head_dims:
            # the keys ARE the DeepGEMM route's pages: measure, once, which steps
            # it wins (`index_mx4_on` fills each CSA layer's `index_dg_table`)
            self.index_mx4_on(block_size)
        return v4_cache_spec(
            n_window_rows=len(self.stack.blocks) + self.stack.n_mtp_layers,
            head_dim=head_dim, rope_dim=self._window_rope_dim(),
            ratio_counts=self.stack.ratio_counts, index_head_dims=index_head_dims,
            dtype=V4_KV_DTYPE, window_format=wfmt, window_reason=wreason,
            window_space="planes" if self.window_planes else "blocks",
            state_space="planes" if getattr(self, "state_planes", False) else "blocks",
            hca_state_in_blocks=not self._spec_slot_space,
            index_format=ifmt, index_reason=ireason, index_mx4_copy=False,
            entries_format=efmt, entries_reason=ereason,
            declared=v4_lane_declarations(has_mtp=has_mtp, head_sharded=head_sharded),
            readers=V4_LANE_READERS)

    def set_kv_lane_formats(self, formats: dict) -> None:
        """Take the load-time decision of each lane kind's format
        (``{kind: (format, reason)}``, `tnd.kv_spec.decided_formats`). Call before
        the arenas of the served pool are built: `kv_cache_spec`, `_window` and the
        cache builder then follow it. Under ``TND_KV_STORAGE=auto`` a model that
        never received a decision keeps every candidate lane native."""
        self._kv_lane_formats = dict(formats)
        # If `_calibrate_kernels` already ran during the native load-time probe
        # forward and the decision moved entries to FP8 pages, calibrate the
        # FlashInfer FP8-page decode bridge now before any graph capture.
        if self._kernels_calibrated and self._entries_use_fp8_page():
            from tnd.kernels import v4_fi_sparse_decode as fi_dec
            attn = getattr(self.stack.blocks[0], "attn", None) if len(self.stack.blocks) else None
            if attn is None or attn.n_heads not in fi_dec._FI_PAGE_MAX_ROWS:
                self._calibrate_attn_fp8_page()

    def host_tier_spec(self, kv_cache=None):
        """Declarative `tnd.kv_host_tier.HostTierSpec` for DeepSeek-V4."""
        from tnd.kv_host_tier import v4_host_tier_spec
        return v4_host_tier_spec(kv_cache, self)

    def kv_lane_samples(self, max_entries: int = 4096) -> dict:
        """``{lane: (values [N, W], rope)}``: entries the model's own writers stored,
        for `tnd.kv_storage.detect_format` (the load-time probe,
        `GenerationModelRunner._decide_kv_lanes`). Up to ``max_entries`` nonzero
        rows per lane, sampled evenly across all layers (a host read: load time
        only). Empty before the first forward built the arenas."""
        out = {}
        if self._win is None or not self._comps:
            return out
        rope = self._window_rope_dim()
        limit = int(max_entries)

        def rows(t, layers_first=True):
            # a lane stored in a compact format is a `_PackedEntries`, not a
            # tensor: it has no `reshape` and must be read through its own `load`
            if not hasattr(t, "reshape"):
                return packed_lane_rows(t, limit)
            if limit <= 0:
                return t.reshape(-1, t.shape[-1])[:0]
            if layers_first and t.ndim >= 3 and t.shape[0] > 1:
                chunks = []
                for li in range(int(t.shape[0])):
                    xl = t[li].reshape(-1, t.shape[-1])
                    keep = (xl != 0).any(-1)
                    if bool(keep.any()):
                        chunks.append(xl[keep])
                return _sample_layers_even(chunks, limit, empty_width=int(t.shape[-1]),
                                           dtype=t.dtype, device=t.device)
            x = t.reshape(-1, t.shape[-1])
            keep = (x != 0).any(-1)
            return x[keep][:limit]

        def packed_rows(lane):
            # a lane stored compactly: written pages sampled evenly across layers
            n_layers = int(lane.layers)
            if limit <= 0 or n_layers <= 0:
                return torch.zeros((0, int(lane.width)), dtype=lane.dtype,
                                   device=lane.data.device)
            P = max(1, int(lane.entries_per_block))
            layer_ids = _even_layer_indices(n_layers, limit)
            per_layer = max(1, -(-limit // max(1, len(layer_ids))))
            max_blocks = max(1, -(-per_layer // P))
            chunks = []
            for li in layer_ids:
                pages = lane.data[li]
                blocks = (pages != 0).any(-1).nonzero().flatten()[:max_blocks]
                if blocks.numel() == 0:
                    continue
                b = blocks.repeat_interleave(P)
                e = torch.arange(P, device=pages.device).repeat(blocks.numel())
                vals = lane.load(li, b, e)
                vals = vals[(vals != 0).any(-1)]
                if vals.shape[0]:
                    chunks.append(vals)
            return _sample_layers_even(chunks, limit, empty_width=int(lane.width),
                                       dtype=lane.dtype, device=lane.data.device)

        win = self._win
        if getattr(win, "page", None) is not None:
            out["window"] = (packed_rows(win.page), rope)
        elif not getattr(win, "fp8", False):
            out["window"] = (rows(win.pool), rope)
        for k, c in self._comps.items():
            name = "index_keys" if k == "index" else f"entries_r{k}"
            if getattr(c, "packed", None) is not None:
                out[name] = (packed_rows(c.packed), 0 if k == "index" else rope)
            elif getattr(c, "entries", None) is not None:
                out[name] = (rows(c.entries), 0 if k == "index" else rope)
        return {k: v for k, v in out.items() if v[0].shape[0]}     # a lane nothing wrote yet

    def kv_bytes_per_block(self, block_size: int) -> int:
        """Bytes ONE block of context costs across V4's arenas:
        ``kv_cache_spec(block_size).bytes_per_block(block_size)``."""
        return self.kv_cache_spec(block_size).bytes_per_block(block_size)

    def index_mx4_on(self, block_size: int) -> bool:
        """Whether the selecting decode step scores on DeepGEMM over MXFP4 copies of
        the indexer keys (`tnd.kernels.v4_index_dg.route_reason`): decided once per
        block size, at load, from the GPU (sm_100 family), DeepGEMM's presence and a
        probe, and the indexer's shape. The KV sizer (`kv_bytes_per_block`), the cache
        builder (`build_v4_kv_cache(index_mx4=)`) and `_compressors` all ask here, so
        they agree. Off with a head-sharded indexer (its score is all-reduced before
        the top-k). Since plan-2026-11-17 S2 the route runs only over keys stored in
        MXFP4 (`kv_cache_spec` calls this when the indexer lane is MXFP4); no copy
        beside native keys is allocated by the server."""
        memo = self.__dict__.setdefault("_index_mx4_memo", {})
        if block_size not in memo:
            csa = [b.attn for b in self.stack.blocks
                   if b.attn.compress_ratio == 4 and b.attn.indexer is not None]
            idx = csa[0].indexer if csa else None
            dev = self.stack.lm_head.weight.device
            table = {}
            from tnd.config import tp_dp_attention, tp_world_size
            from tnd.models.deepseek_v4_attention import dg_index_static_ok
            # TP without data-parallel attention: every rank selects for every row, so
            # the ranks must pick the same ids, and each rank would time its own table
            split_rows = tp_world_size() > 1 and not tp_dp_attention()
            if (idx is not None and not idx.head_sharded and dev.type == "cuda" and not split_rows
                    and dg_index_static_ok(torch.empty(0, device=dev, dtype=torch.bfloat16))):
                from tnd.kernels import v4_index_dg as dgm
                index = dev.index if dev.index is not None else torch.cuda.current_device()
                epb = int(block_size) // 4
                if not dgm.route_reason(index, idx.n_heads, idx.head_dim, epb):
                    # measured at load: which (rows, context) cells DeepGEMM wins
                    try:
                        # against the reader of the keys' stored format: since S2 the
                        # route runs only over MXFP4 keys, which the other route reads
                        # in place (the packed-lane read)
                        table = dgm.calibrate(index, idx.n_heads, idx.head_dim, epb,
                                              idx.index_topk, len(csa), keys_format="mxfp4")
                    except Exception as e:  # noqa: BLE001 -- a failed calibration turns the route off
                        logger.warning("V4 indexer: DeepGEMM decode score off: calibration raised "
                                       "%s: %s", type(e).__name__, e)
                        torch.cuda.empty_cache()
                        table = {}
            for a in csa:
                a.index_dg_table = table      # `V4Attention` reads it per selecting step
            # the pool is paid only when a cell a step can reach wins: rows up to the
            # padded batch bucket, context up to the block table (`index_dg_limits`,
            # set by the runner before it sizes the pool; unset = every cell)
            rows_max, ctx_max = getattr(self, "index_dg_limits", None) or (1 << 30, 1 << 40)
            memo[block_size] = any(v for (r, c), v in table.items()
                                   if r <= rows_max and c <= ctx_max)
        return memo[block_size]

    def _window(self, kv_cache, device, dtype):
        """The paged window arena, sized from the runner's own cache.

        V4 owns the storage but takes NUM_BLOCKS and BLOCK_SIZE from the
        runner's cache, so block ids mean the same thing on both sides and the
        C++ block manager remains the allocator and the authority on lifetime.
        """
        from tnd.models.deepseek_v4_paged_window import V4PagedWindow

        if not self._kernels_calibrated and torch.device(device).type == "cuda":
            self._calibrate_kernels()
        if self._win is not None:
            return self._win
        nb = getattr(kv_cache, "num_blocks", None)
        bs = getattr(kv_cache, "block_size", None)
        if nb is None or bs is None:
            raise RuntimeError(
                "the runner's kv_cache exposes no num_blocks/block_size, so V4 "
                "cannot address its window with the same slot arithmetic")
        head_dim = self.stack.blocks[0].attn.head_dim
        # ONE TRASH BLOCK past the runner's ids. The CUDA-graph runner warms up
        # and captures with dummy rows (block_table 0, slot_mapping -1); the
        # window write already has a bin for slot -1, but the compressors would
        # feed block 0 -- a live block for whoever owns it. Rows whose slot is
        # -1 are redirected to block `nb`, which nothing reads.
        self._trash_block = nb
        from tnd.models.deepseek_v4_paged_window import window_fp8_enabled
        # THE FP8 WINDOW STANDS DOWN UNDER MTP. With a quantised arena the three
        # spec-vs-serial losslessness tests diverge (`tests/test_v4_mtp_spec.py`
        # passes in bf16, fails in fp8) and the interaction is not yet explained.
        # Falling back to bf16 keeps the server correct and says so once; the
        # alternative, serving a wrong answer quickly, is worse, and refusing to
        # start would take down a flag combination an operator may set by habit.
        win_fp8 = window_fp8_enabled()
        if win_fp8 and self.stack.n_mtp_layers:
            logger.warning(
                "TND_V4_WINDOW_FP8=1 is IGNORED because MTP speculative decoding "
                "is built (num_nextn_predict_layers > 0): spec-vs-serial "
                "losslessness fails under the quantised window and the cause is "
                "not understood yet. The window stays bf16 -- drop the MTP block "
                "to get the fp8 arena's %s", "extra KV headroom")
            win_fp8 = False
        # A growable pool (`kv_cache.space`): `nb` is its capacity, so the trash
        # block sits past every id the engine can hand out, however far the pool
        # grows (the growable KV pool).
        space = getattr(kv_cache, "space", None)
        if self.window_planes:
            # A plane is one block of window rows, and the C++ hold rule reads at
            # most the block before a row's start: both need block_size == window.
            windows = {int(b.attn.window_size) for b in self.stack.blocks}
            if windows != {int(bs)}:
                raise ValueError(
                    f"TND_V4_WINDOW_PLANES=1 needs block_size equal to the sliding window; "
                    f"block_size is {bs}, the window {sorted(windows)}")
        from tnd.kv_spec import FP8_PAGE
        win_page = v4_window_format(has_mtp=bool(self.stack.n_mtp_layers),
                                    decided=getattr(self, "_kv_lane_formats", None))[0] == FP8_PAGE
        self._win = V4PagedWindow(len(self.stack.blocks) + self.stack.n_mtp_layers,
                                  nb + 1, bs, head_dim, device=device, dtype=dtype,
                                  fp8=win_fp8 and not win_page,
                                  rope_dim=self._window_rope_dim(),
                                  space=space, planes=self.window_planes,
                                  stage_planes=self.window_stage_planes, page=win_page)
        if self.window_planes:
            logger.info("DeepSeek-V4 window planes: %d planes + %d stages, %.2f GiB "
                        "(the window is out of the block pool)", self.window_planes,
                        self.window_stage_planes, self._win.nbytes() / 1024**3)
            if self._pending_planes is not None:
                pending, self._pending_planes = self._pending_planes, None
                self.bind_window_planes(*pending)
        # THE ENTRY ARENAS ARE THE CACHE'S. A V4 paged cache (`build_v4_kv_cache`)
        # already owns the per-ratio entry pools and the indexer pool, sized by
        # the budget; the compressors bind onto them (`_compressors(kv_cache=)`)
        # instead of allocating a parallel arena nothing else reads. The cache
        # carries the trash block as its spare block, so the pool has `nb + 1`
        # blocks and block `nb` is the one this runner discards into. A cache of
        # another family (or a stub with just num_blocks/block_size) keeps the
        # self-allocated arenas, one trash block included.
        paged = _is_v4_paged(kv_cache)
        if paged:
            spare = int(getattr(kv_cache, "spare_blocks", 0) or 0)
            if spare < 1:
                raise ValueError(
                    "the V4 paged cache has no spare block, so the runner has "
                    "nowhere to discard pad and dummy rows; build it with "
                    "build_v4_kv_cache (spare_blocks=1) or pass spare_blocks=1 "
                    "to V4PagedKVCache")
            n_alloc = nb + spare
        else:
            n_alloc = nb + 1
        self._comps = self._compressors(n_alloc, bs, head_dim, device, dtype,
                                        kv_cache=kv_cache if paged else None)
        for c in self._comps.values():
            c.trash_block = nb          # the extra block: batched prefill writes discard into it
        if self.window_planes:
            # W6 (V4 state at resume points): where the CSA state lives
            on = [c for c in self._comps.values() if c.plane_of is not None]
            if on:
                logger.info("DeepSeek-V4 compressor state: on the window planes, %d arenas, "
                            "%.2f GiB outside the block pool", len(on),
                            sum(3 * c.m.numel() * c.m.element_size() for c in on) / 1024**3)
            else:
                logger.info("DeepSeek-V4 compressor state: per block (%s)",
                            getattr(self, "_state_planes_why", "not decided"))
        if self._pending_slots is not None:
            pending, self._pending_slots = self._pending_slots, None
            self.bind_request_slots(*pending)
        if self.spec_active:
            # Per-sequence speculative state, indexed by the sequence's FIRST
            # block id (unique among live sequences; prefix caching is off for
            # V4). The trash block's slot absorbs the graph runner's dummies.
            for c in self._comps.values():
                # Same slot space the drafts use, plus the trash slot: the
                # rollback accumulators are keyed by `_spec_key` too, so a
                # shadow sized by the block pool would be both wasteful and
                # indexed by something it no longer matches.
                c.alloc_shadow(self._spec_slot_space + 1
                               if self._spec_slot_space else None)
            # KEYED BY THE SEQUENCE'S SLOT, NOT ITS FIRST BLOCK.
            #
            # The first block id is unique only while no two live sequences share
            # a block, which is exactly what prefix caching breaks: two requests
            # with a common prompt prefix share that block, so one sequence's
            # draft and reject flag overwrite the other's. That is why MTP forced
            # prefix caching off. The C++ scheduler gives every running request
            # that drafts a slot below max_num_seqs, held while it runs and
            # never shared with another running request (`SchedulerCore::
            # take_spec_slot_`); `spec_slots` carries it in. Sized by that slot
            # space, not the block pool, which is also far smaller. (Not the
            # engine's request index: waiting requests hold indices too, so
            # those grow past max_num_seqs.)
            #
            # Without slots (an older caller) the arrays stay block-keyed and
            # `spec_slots_available` is False, so the server keeps refusing the
            # combination rather than silently aliasing.
            # ONE EXTRA SLOT AT THE END is the trash slot: the graph replays
            # with dummy rows whose block table already points at the trash
            # block, and their draft/reject writes have to land somewhere nobody
            # reads. Same device as the decode graph's trash block, same reason.
            if self._spec_slot_space:
                n_slot = int(self._spec_slot_space) + 1
                self._spec_trash_slot = int(self._spec_slot_space)
            else:
                n_slot = nb + 1
                self._spec_trash_slot = nb
            self._spec_draft = torch.zeros(n_slot, dtype=torch.long, device=device)
            self._spec_reject = torch.zeros(n_slot, dtype=torch.uint8, device=device)
            # THE SHIFT CARRY (async serve loop only): per slot, the drafts the
            # slot's last async verify step accepted (`_write_shift_carry`); the
            # next row behind that frame moves by it (`_shift_from_carry`).
            self._spec_shift = torch.zeros(n_slot, dtype=torch.int32, device=device)
            self._spec_last_drafts = None
            self._spec_last_accept = None
        return self._win

    #: Size of the per-request slot space (the engine's `max_num_seqs`), set by
    #: the model runner before the arenas are built. 0 = the caller never told
    #: us, so the speculative state stays keyed by first block id and prefix
    #: caching must remain off.
    _spec_slot_space: int = 0
    #: The per-slot draft and reject flag (`_window` builds them with the
    #: arenas). None until then, so a call before any forward is a no-op.
    _spec_draft = None
    _spec_reject = None
    _spec_shift = None
    #: `_lockstep_refused`: refusals of the prefill-bearing step's 1-token
    #: graph, counted per reason; None until the first.
    _lockstep_refusals: dict | None = None

    #: The slot a dummy graph row carries, one past the real space, so its
    #: draft/reject writes land where nothing reads. `_window` sets the real
    #: value once the arenas exist; this default is what a graph family's
    #: buffer allocation sees before any forward has run.
    _spec_trash_slot: int = 0

    @property
    def spec_slots_available(self) -> bool:
        """True when the speculative state is keyed per REQUEST.

        The server reads this to decide whether MTP and prefix caching may run
        together: block-keyed state aliases the moment two sequences share a
        prefix block.
        """
        return bool(self._spec_slot_space)

    def set_spec_slot_space(self, n: int) -> None:
        """Tell the model how many request slots the engine has. The trash slot
        is the one past them, known from here on, so a graph buffer allocated
        before the first forward already holds it."""
        self._spec_slot_space = int(n or 0)
        if self._spec_slot_space:
            self._spec_trash_slot = self._spec_slot_space

    def _spec_key(self, block_rows, spec_slots=None):
        """Per-sequence index into the speculative state.

        `spec_slots` is the request's slot from the C++ scheduler: held while the
        request runs and never shared between two running requests -- which is
        precisely what the first block id stops being once prefix caching lets
        two prompts share a block. The first block id is the key only for a
        model with no slot space (the CPU tests' block-keyed models).
        """
        if self._spec_slot_space:
            if spec_slots is not None:
                return spec_slots.to(torch.long)
            # Under MTP a forward without slots is an error (perf/mtp 648a0c0f):
            # every caller passes them, dummy rows the trash slot (`_trash_slots`,
            # cuda_graph.py `_capture_spec_kwargs`).
            self._need_spec_slots(spec_slots)
            # Not speculating, slot-sized state, no slots (18be8392 on
            # pre-develop): the first block id is no index into the slot-sized
            # arrays (a capture's dummy rows carry the trash block, the pool's
            # size), so such rows key the trash slot, where nothing reads.
            return torch.full_like(block_rows[:, 0], self._spec_trash_slot, dtype=torch.long)
        return block_rows[:, 0]

    def _need_spec_slots(self, spec_slots) -> None:
        """Raise when the speculative state is keyed by slot and a forward came
        without slots. Falling back to block ids indexed the slot-sized arrays
        out of range (a device-side assert that poisons the CUDA context). The
        trash row is no fallback either: every row sent there would read the
        draft, reject flag and compressor shadow another row wrote, which gives
        wrong tokens and no error. Host-side check; no device sync."""
        if spec_slots is not None:
            return
        if self._spec_slot_space and self.spec_active:
            raise ValueError(
                "DeepSeek-V4 MTP keys its draft state by request slot, and this "
                "forward has no spec_slots; pass each row's slot (the trash slot "
                f"{self._spec_trash_slot} for a dummy row)")

    def _trash_slots(self, n: int, device):
        """``spec_slots`` for ``n`` dummy rows: all the trash slot, or None for a
        model whose speculative state is not keyed by slot."""
        if not (self._spec_slot_space and self.spec_active):
            return None
        return torch.full((n,), self._spec_trash_slot, dtype=torch.int32, device=device)

    def take_spec_drafts(self):
        """The drafts the last verify step checked, one per verify row in row
        order (host int32), or None when the last step verified nothing."""
        d = getattr(self, "_spec_last_drafts", None)
        self._spec_last_drafts = None
        return None if d is None else d.to(torch.int32).cpu().numpy()

    def take_spec_accept(self):
        """The accept decision of the last verify step, made on the device (M1a):
        ``(accepted [Bv] int32, emitted [Bv, K+1] int32)``, one row per verify row
        in row order, still on the device; or None when the last step verified
        nothing. ``accepted`` is 1 + the drafts accepted (1 or 2 at K = 1);
        ``emitted[:, :accepted]`` are the tokens the step yields, each the main
        model's argmax at its position. No EOS or length cut: the callers apply
        those. Clears the drafts `take_spec_drafts` would return too."""
        acc = getattr(self, "_spec_last_accept", None)
        self._spec_last_accept = self._spec_last_drafts = None
        return acc

    def _keep_verify_tail(self, B: int, nv: int) -> None:
        """Keep the accept decision and drafts of the last ``nv`` of ``B`` decode rows,
        the verify rows (the assembler puts padded rows first), as views."""
        if nv == B:
            return
        if nv == 0:
            self._spec_last_accept = self._spec_last_drafts = None
            return
        acc, emit = self._spec_last_accept
        self._spec_last_accept = (acc[B - nv:], emit[B - nv:])
        self._spec_last_drafts = self._spec_last_drafts[B - nv:]

    def _compressors(self, nb: int, bs: int, head_dim: int, device, dtype,
                     kv_cache=None):
        """One compressor per distinct ratio, sharing the window's block ids.

        WITHOUT THESE a compressing layer is exact only up to `window_size`
        (128), and 41 of V4-Flash's 43 layers compress. That is what made the
        server answer fluently and wrongly: the compressed half of the context
        was simply not there.

        The accumulators are fp32 -- the reference comments "compression need
        fp32" and a softmax over 8 slots in bf16 moves the pooled entry, which
        every later layer then reads. The finished ENTRIES take the cache dtype,
        because that is what attention consumes.

        `kmax_comp` pads the per-step entry gather to a STATIC shape so CUDA
        graphs can capture the decode step; see V4PagedCompressor.kmax_comp.

        THE ENTRY ARENAS. When ``kv_cache`` is a V4 paged cache its pools ARE
        the compressors' entry arenas: ratio r binds ``entries=kv_cache.pools[r]``
        -- ONE arena, allocated and budgeted by the cache -- instead of the
        compressor self-allocating a parallel tensor nothing else reads (the
        double allocation: ~1.7 GiB on V4-Flash at 2,049 blocks). The
        compressor's shape check raises on any geometry mismatch between the
        cache and the stack. ``nb`` is the POOL's block count (the allocator's
        plus the cache's spare trash block). No cache: self-allocation, for
        standalone rigs.

        THE INDEXER ARENA. Every CSA (ratio-4, indexed) compressor owns ONE
        lightning-indexer lane -- a second compressor at index_head_dim, same
        block/entry addressing, dynamic gather -- into which the write path
        persists one Hadamard-rotated, fp4-rounded key per closed entry, so
        decode can select past `index_topk` (2,052 tokens on V4-Flash) over the
        whole closed history instead of attending the first 512 entries. A
        cache that owns the budgeted indexer pool lends it to the lane
        (``indexer_entries=kv_cache.index_pool``, eager, allocated before any
        forward); otherwise the lane allocates its own tensor here. The stack
        reaches it as ``comps["index"]`` -- an ALIAS of ``comps[4].indexer_lane``,
        the same object, so the per-block key coverage the read guard consults
        (`indexer_coverage`) is the coverage the write path records.
        """
        from tnd.kernels.v4_compress import is_overlap_ratio
        from tnd.kv_spec import FP8_PAGE
        from tnd.models.deepseek_v4 import v4_field
        from tnd.models.deepseek_v4_paged_compressor import V4PagedCompressor
        kmax = int(v4_field(self._config, "index_topk", 512) or 512)
        paged = _is_v4_paged(kv_cache)
        index_pool = getattr(kv_cache, "index_pool", None) if paged else None
        space = getattr(kv_cache, "space", None) if paged else None
        indexed = {}
        for b in self.stack.blocks:
            idx = getattr(b.attn, "indexer", None)
            if idx is not None:
                indexed[b.attn.compress_ratio] = idx
        # THE INDEXER KEYS' FORMAT (plan-2026-11-17 S2): the cache's, when it is a V4
        # paged cache (built from the spec); else this model's own spec. MXFP4: the
        # lane's storage is the cache's MXFP4 pages and nothing else.
        index_fmt = getattr(kv_cache, "index_format", None) if paged else None
        ent_fmt = getattr(kv_cache, "entries_format", None) if paged else None
        if index_fmt is None or ent_fmt is None:
            spec = self.kv_cache_spec(bs)
            lane_spec = spec.lane("index_keys")
            index_fmt = lane_spec.format if lane_spec is not None else "native"
            ent_spec = next((ln for ln in spec.lanes if ln.name.startswith("entries_r")), None)
            ent_fmt = ent_spec.format if ent_spec is not None else "native"
        rope = self._window_rope_dim()
        if ent_fmt != "native" or v4_lane_declarations()["entries"] == FP8_PAGE:
            # THE MODEL'S ROUNDING (plan-2026-11-17 S2, lane 2; 70M plan §9 W5): the
            # reference rounds every finished entry's non-rope dims to fp8 e4m3 with a
            # UE8M0 scale per 64 (``act_quant(kv[..., :-rd], 64)``), and V4 declares that
            # format for the lane (`v4_lane_declarations`). So the compressors apply that
            # rounding (`V4Compressor._round_entry`) whatever the lane is stored in: a
            # native bf16 lane holds exactly the values an FP8 page would hold, the
            # load-time probe finds them on the grid (check (b) of
            # `tnd.kv_spec.decide_lane_storage`), and the fresh prompt attends the same
            # values the cache holds. Before 2026-11-22 this ran only for an FP8-page
            # lane (or under TND_V4_KV_FP8=1), so the probe pool's native entries were
            # off the grid and (b) failed on every run.
            for b in self.stack.blocks:
                c = getattr(b.attn, "compressor", None)
                if c is not None and not c.rotate:
                    c.kv_fp8 = True
        comps = {}
        for r, n in self.stack.ratio_counts.items():
            if not r:
                continue
            pool = kv_cache.pools[r] if paged else None
            kv_lane = None
            if paged and ent_fmt == "fp8_page":
                from tnd.kv_storage import Fp8PageLane
                kv_lane = Fp8PageLane(f"entries_r{r}", n, nb, bs // r, head_dim, rope=rope,
                                      dtype=dtype, device=pool.device, data=pool)
                pool = None
            lane_entries = None
            if r in indexed and paged and index_fmt == "mxfp4":
                from tnd.kv_storage import Mxfp4Lane
                lane_entries = Mxfp4Lane("index_keys", n, nb, bs // r, indexed[r].head_dim,
                                         dtype=dtype if pool is None else pool.dtype,
                                         device=kv_cache.index_mx4_pool.device,
                                         data=kv_cache.index_mx4_pool)
            elif r in indexed and index_pool is not None:
                want = indexed[r].head_dim
                exp = (n, nb, bs // r, want)
                if tuple(index_pool.shape) != exp:
                    raise ValueError(
                        f"the cache's indexer pool is {tuple(index_pool.shape)}, "
                        f"expected {exp} for {n} CSA layers over {nb} blocks at "
                        f"index_head_dim={want}; the cache was built for a "
                        f"different model or block geometry")
                lane_entries = index_pool
            # HCA accumulators per request when the caller declared its
            # request slots (the model runner always does), plus the trash slot.
            ring_slots = (self._spec_slot_space + 1
                          if self._spec_slot_space and not is_overlap_ratio(r) else None)
            # W6: the CSA ring (and its indexer lane's) on the window planes, through
            # the store's block -> plane map (`V4PagedWindow.b2p`).
            on_planes = (getattr(self, "state_planes", False) and is_overlap_ratio(r)
                         and self._win is not None and self._win.b2p is not None)
            try:
                comps[r] = V4PagedCompressor(
                    n, nb, bs, r, head_dim, device=device, dtype=torch.float32,
                    entries=pool,
                    entry_dtype=pool.dtype if pool is not None else dtype,
                    kmax_comp=kmax, indexer_entries=lane_entries, space=space,
                    ring_slots=ring_slots, indexer_format=index_fmt, packed=kv_lane,
                    entry_format="native" if paged else ent_fmt, rope_dim=rope,
                    plane_of=self._win.b2p if on_planes else None,
                    plane_rows=(self.window_planes + self.window_stage_planes
                                if on_planes else 0))
            except ValueError as e:
                # Refuse rather than serve without compressed attention. The
                # alternative -- skip the compressor and attend the window only
                # -- is the defect this exists to fix: fluent, confident, wrong.
                raise ValueError(
                    f"{e} The runner's cache uses block_size={bs}; V4 needs a "
                    f"multiple of {max(k for k in self.stack.ratio_counts if k)}"
                    f" (TND's default 16 is too small). Set the engine's "
                    f"block_size to 128 or 256.") from None
            if r in indexed:
                comps["index"] = comps[r].require_indexer_lane(indexed[r].head_dim)
                mx = getattr(kv_cache, "index_mx4_pool", None) if paged else None
                if mx is not None and comps["index"].packed is None:
                    # the DeepGEMM decode score's MXFP4 key copies (`index_mx4_on`)
                    exp = (n, nb, (bs // r) * (indexed[r].head_dim // 2 + indexed[r].head_dim // 32))
                    if tuple(mx.shape) != exp:
                        raise ValueError(f"the cache's MXFP4 indexer pool is {tuple(mx.shape)}, "
                                         f"expected {exp}")
                    comps["index"].mx4 = mx
        return comps

    def _decode_paged(self, token_ids, positions, slot_mapping, block_table,
                      max_seq_len: int, groups: int = 1, spec_slots=None,
                      select_kmax: int | None = None):
        """One decode token per sequence, capturable: no host reads, no unpinned
        copies, static shapes. Rows with ``slot_mapping < 0`` are the graph
        runner's dummies and are steered to the trash block.

        ``groups == 2``: the verify step's rows, group-major (`_decode_pairs`).
        With the MTP block present every call also runs it over the rows and
        leaves each sequence's next draft in `_spec_draft`.

        ``select_kmax``: run the SELECTING step in its graph-safe form, the
        indexer lane gathered at this static width (`select_kmax_for`). This
        is the region `_SelectGraphs` captures; called eagerly it computes the
        same thing, which is how the CPU tests check it.
        """
        live = slot_mapping >= 0
        bt = torch.where(live.unsqueeze(1), block_table,
                         torch.full_like(block_table, self._trash_block))
        # WHO DECIDES WHETHER TO SELECT. Past the graph limit a CSA layer must
        # select. Four cases, none of them a device read:
        #   select_kmax    -> graph_safe AND selecting: the lane is gathered at a
        #                     static width (a `_SelectGraphs` capture or replay,
        #                     or its eager twin);
        #   capturing      -> graph_safe, no selection (a capture without
        #                     select_kmax records the non-selecting lane, which
        #                     serves only steps under the limit);
        #   max_seq_len>0  -> the runner's host int says whether any row needs it;
        #   max_seq_len==0 -> unknown caller: decide from the plan's own count
        #                     (a host read, eager) rather than risk attending a
        #                     truncated history silently.
        capturing = token_ids.is_cuda and torch.cuda.is_current_stream_capturing()
        if select_kmax is not None:
            select, graph_safe = True, True
        elif capturing:
            select, graph_safe = False, True
        elif int(max_seq_len) > 0:
            select = int(max_seq_len) > self.graph_ctx_limit
            graph_safe = not select
        else:
            select, graph_safe = None, False
        from tnd.models.deepseek_v4_stacked_experts import decode_step_route
        spec = None
        T = token_ids.shape[0]
        Bg = T // groups
        if self.spec_active:
            # The key: the engine's per-request slot when we were given one,
            # else the legacy first-block id (which aliases under prefix caching).
            b0 = self._spec_key(bt, spec_slots)
            spec = (b0[:Bg], self._spec_reject[b0[:Bg]])
        with decode_step_route():          # the MoE route of a decode step never depends on eager vs captured
            out = self.stack.decode_step_paged(
                token_ids.view(-1, 1), self._win, bt, positions, slot_mapping,
                comps=self._comps, select=select, graph_safe=graph_safe,
                groups=groups, spec=spec, return_stream=self.spec_active,
                select_kmax=select_kmax)
            if not self.spec_active:
                return out[:, -1].to(self.stack.lm_head.weight.dtype)
            return self._draft_after_stack(
                out, _Rows(token_ids, positions, slot_mapping, bt, b0[:Bg]), groups, graph_safe)

    def _draft_after_stack(self, stream, rows: _Rows, groups: int, graph_safe: bool):
        """A speculating decode step after the stack: the head, the accept decision
        (``groups == 2``, `_verify_accept`), the MTP block, the draft store. Returns
        the logits ``[T, V]``. ``stream`` ``[T, 1, hc, d]``; ``rows`` group-major
        (`_decode_paged`), its ``keys`` ``[T / groups]`` the sequences' keys. The
        decode step (`_decode_paged`) ends here; the ragged MTP step (`_ragged_spec_rows`)
        starts its tail with `_head_accept` and ends in `_mtp_one_pass`. No host read;
        fixed shapes."""
        logits, a, keep = self._head_accept(stream, rows, groups)
        # THE MTP BLOCK: (stream at p, token emitted for p+1) -> the draft for
        # p+2. Its window KV is written for every row; its attention, FFN and
        # head run on the `keep` rows of a verify step (M1b), every row of a
        # plain step. Its window plan is built here with the step's
        # graph-safety, like the stack's.
        win = self._win
        W = self.stack.mtp.attn.window_size
        ws, wv = win.plan_window(rows.bt, rows.positions, W, graph_safe=graph_safe)
        win_plan = (ws, wv, torch.where(wv, ws, torch.full_like(ws, -1)).to(torch.int32))
        dl = self.stack.mtp.decode_rows(
            stream, a, embed=self.stack.embed, lm_head=self.stack.lm_head,
            freqs_cis=self.stack.mtp_freqs(), window=win, block_table=rows.bt,
            positions=rows.positions, slots=rows.slots, win_plan=win_plan,
            keep=keep)                                     # [T, V], or [Bg, V] with keep
        drafts = dl.float().argmax(-1)                     # [T], or [Bg] with keep
        self._store_drafts(rows.keys, drafts, groups)
        return logits

    def _head_accept(self, stream, rows: _Rows, groups: int):
        """The head and the accept decision of a speculating decode step:
        ``(logits [T, V] in the head's dtype, a [T] the emitted tokens, keep)``,
        ``keep`` as `_verify_accept` returns it (None for ``groups == 1``). The decode
        step (`_draft_after_stack`) and the ragged step's tail (`_decode_region_tail`)
        both start here. No host read; fixed shapes."""
        logits = self.stack._head(stream)                              # [T, 1, V]
        a = logits[:, -1].float().argmax(-1)                           # [T] the emitted tokens
        keep = self._verify_accept(a, rows.ids, groups, rows.keys, rows.slots)
        return logits[:, -1].to(self.stack.lm_head.weight.dtype), a, keep

    def _verify_accept(self, a, token_ids, groups: int, b0g, slots):
        """THE ACCEPT DECISION, on the device (M1a). ``groups == 2``: rows
        [n @ p+1 | d @ p+2], group-major; ``a`` [2Bg] the main model's argmax per
        row. Accept iff the token at p+1 equals the draft it was fed. Stores the
        reject flag (the next step's group 0 restores the accumulators the p+2
        row overwrote), the drafts checked, and ``(accepted [Bg], emitted [Bg,
        groups])`` for `take_spec_accept`. Returns the row each sequence's next
        draft comes from (M1b): p+2 on an accept, p+1 on a reject (whose token is
        right either way). ``groups == 1``: no decision, None (every row drafts).
        ``slots`` group-major: a row whose p+2 slot is -1 (a padded row, a graph
        dummy) has no draft, is never accepted and leaves its reject flag clear.
        No host read; fixed shapes."""
        if groups == 1:
            return None
        Bg = b0g.shape[0]
        d_cur = token_ids.view(-1)[Bg:]
        has = slots.view(-1)[Bg:] >= 0
        acc = (a[:Bg] == d_cur) & has
        self._spec_reject[b0g] = (has & ~acc).to(torch.uint8)
        self._spec_last_drafts = d_cur
        self._spec_last_accept = (1 + acc.to(torch.int32),
                                  a.view(groups, Bg).t().to(torch.int32).contiguous())
        seq = torch.arange(Bg, device=a.device)
        return torch.where(acc, seq + Bg, seq)

    def _store_drafts(self, b0g, drafts, groups: int) -> None:
        """Each sequence's next draft into `_spec_draft` (one per sequence: the
        kept rows of a verify step, every row of a plain step). A plain step also
        clears the reject flag: nothing speculative touched its arenas."""
        self._spec_draft[b0g] = drafts
        if groups == 1:
            # `index_fill_`, not `x[idx] = 0`: the latter wraps the 0 as a CPU
            # scalar tensor and copies it in, which a graph capture refuses
            # ("Cannot copy between CPU and CUDA tensors ... unless pinned").
            self._spec_reject.index_fill_(0, b0g, 0)

    def _decode_step(self, token_ids, positions, slot_mapping, block_table,
                     max_seq_len: int, spec_slots=None, groups: int = 1, carry=None,
                     eager: bool = False, ep_tokens: int = 0):
        """The decode step this model runs itself, after the select-fault check
        (`_check_select_faults`).

        ``groups == 1``: one-token rows, the pure-decode step the model runner
        hands this model eagerly (the model runner records no decode graph of its
        own for this model, `plain_decode_graphs_skip`). When its batch fits a
        decode bucket it replays a `_SelectGraphs` graph: the non-selecting lane
        up to `graph_ctx_limit`, a selecting lane past it when the context fits a
        selecting bucket (`_decode_graph_kmax`). Otherwise it runs `_decode_paged`
        eagerly. Under expert parallelism the replay has two more conditions
        (`_ep_replay_ok`).

        ``groups == 2`` (MTP): verify rows of two positions each, from a
        decode-only step (`_verify_only_step`) or the rows of two positions of a
        step with other rows (`_forward_paged` -> `_pairs_into`). `_decode_rows` hands them to
        `_decode_pairs`: the plan's `_VerifyGraphs` recording
        (`_verify_as_planned`), else the smallest verify bucket that holds them,
        else `_verify_rows` eagerly; ``carry`` is the async loop's shift carry;
        ``eager`` keeps it to `_verify_rows` (`_decode_pairs`); ``ep_tokens``: the
        convoy's ``T_group`` under expert parallelism (`_decode_pairs`' EP replay rule).
        Returns the logits ``[2B, vocab]`` interleaved per row.
        """
        self._check_select_faults()
        out = self._decode_rows(token_ids, positions, slot_mapping, block_table,
                                max_seq_len, spec_slots=spec_slots, groups=groups,
                                carry=carry, eager=eager, ep_tokens=ep_tokens)
        replayed = (getattr(self, "_last_decode_graph", False)
                    or (groups == 2 and getattr(self, "_last_verify_graph", False)))
        if self.state_planes and not replayed:
            self._queue_state_faults()
        return out

    def _decode_rows(self, token_ids, positions, slot_mapping, block_table,
                     max_seq_len: int, spec_slots=None, groups: int = 1, carry=None,
                     eager: bool = False, ep_tokens: int = 0):
        """Route B decode rows: replay a captured graph, or run `_decode_paged`
        eagerly. Shared by the decode step (`_decode_step`) and the decode rows
        of a step that also prefills (`_forward_paged`).

        ``groups == 1``: B one-token rows, ``token_ids`` ``[B]``; the
        `_SelectGraphs` route below. ``groups == 2`` (MTP, K = 1): B rows of two
        positions each, the emitted token and its draft, ``token_ids`` ``[2B]``
        interleaved per row, ``block_table`` ``[B]``; the verify route
        (`_decode_pairs`, `_VerifyGraphs`). ``carry``: the async loop's shift
        carry of those rows (`_SpecCarry`), None otherwise.

        THE PLAN (`tnd.graph_family`, the C++ graph planner): when the step's plan
        names one of this model's lane-width families for these B rows, its route
        is executed as handed -- the cover's pieces, the one padded bucket, or the
        eager step -- between the two events that time it. No choice is made
        here. Without a plan (no planner, a convoy step, or B differs from the
        rows the plan was made for) the step replays the smallest bucket that
        holds B at the lane `_decode_graph_kmax` gives (the non-selecting lane
        up to `graph_ctx_limit`, a selecting width past it), or runs eagerly.

        ``max_seq_len`` is the runner's host int: the longest sequence of the
        batch, prefill rows included, so it bounds every row here; 0 (a caller
        with no bound: the 1-token rows `_forward_paged` runs beside MTP rows of
        two positions, the eager warm-up `warm_decode_eager`) gives no lane, and
        the eager step reads the plan's own count from the device.
        """
        if groups == 2:
            return self._decode_pairs(token_ids, positions, slot_mapping, block_table,
                                      max_seq_len, spec_slots, carry, eager=eager,
                                      ep_tokens=ep_tokens)
        if (self._mega_ctx is not None and self._mega_ctx.split
                and getattr(self, "_concurrent_decode", False)):
            # the prefill side of a mixed step: off the decode side's buffer D
            return self._decode_rows_prefill_side(token_ids, positions, slot_mapping,
                                                  block_table, max_seq_len, spec_slots)
        graphs = self._select_graphs
        B = int(token_ids.shape[0])
        indexed = self._comps is not None and "index" in self._comps
        # The prefill half of an overlap-split step (`_concurrent_decode`: the decode
        # half replays beside it) never replays the non-selecting lane: the decode half
        # may replay the same key on the other stream, and `_replay_alone` orders the
        # two only with pool sharing on and decode first. Those rows run eagerly.
        pside = bool(getattr(self, "_concurrent_decode", False))
        if graphs is not None and graphs.can_replay(token_ids):
            # On the prefill side of the overlap split (1-token prefill rows) a replay
            # waits for the decode half first, as the prefill and chunk replays do: the
            # selecting graphs share one graph pool with the decode graphs
            # (`tnd.graph_pool`), and before this wait a prefill-side replay of a
            # selecting key could run beside the decode half's replay of the same key.
            # Off the prefill side `_decode_join` is None and this does nothing. Only
            # with sharing on (the default; `TND_GRAPH_POOL_SHARE=0` turns it off).
            if group_of("select") is not None:
                self._replay_alone()
            plan = self._step_plan
            lane = (graphs.lanes.get(plan.decode_fam)
                    if plan is not None and plan.decode_n == B and not self._ep_moes() else None)
            if lane is not None and (indexed if lane.kmax is not None else not pside):
                clean = not bool(getattr(self, "_concurrent_prefill", False))
                pieces = plan.decode_pieces()
                plan.begin_decode()
                if not pieces:
                    GRAPH_HITS.record("decode", False, B,
                                      "explore" if plan.flags & 2 else "priced_eager")
                    self._last_decode_graph = False
                    out = self._decode_paged(token_ids, positions, slot_mapping, block_table,
                                             max_seq_len, spec_slots=spec_slots)
                else:
                    GRAPH_HITS.record("decode", True, B)
                    self._last_decode_graph = True
                    cover = tuple(lane.slots[s] for s in pieces)
                    if len(cover) == 1:
                        out = graphs.run(self, B, lane.kmax, token_ids, positions,
                                         slot_mapping, block_table, spec_slots, Bb=cover[0])
                    else:
                        out = self._decode_split(graphs, cover, lane.kmax, token_ids, positions,
                                                 slot_mapping, block_table, spec_slots)
                plan.end_decode(clean=clean)
                return out
            if plan is None or plan.decode_n != B or self._ep_moes():
                ok, kmax = self._decode_graph_kmax(max_seq_len)
                ok = ok and not (pside and kmax is None)
                # skips keys that failed at load
                Bb = graphs.bucket_for(B, kmax, block_table) if ok else None
                if (Bb is not None
                        and (not self._ep_moes()
                             or self._ep_replay_ok(graphs, B, Bb, kmax, block_table))):
                    GRAPH_HITS.record("decode", True, B)
                    self._last_decode_graph = True
                    # this Bb: `run`'s own default does not skip a key that failed at load
                    return graphs.run(self, B, kmax, token_ids, positions,
                                      slot_mapping, block_table, spec_slots, Bb=Bb)
        GRAPH_HITS.record("decode", False, B)
        self._last_decode_graph = False
        return self._decode_paged(token_ids, positions, slot_mapping,
                                  block_table, max_seq_len, spec_slots=spec_slots)

    def _decode_split(self, graphs, cover, kmax: int, token_ids, positions, slot_mapping,
                      block_table, spec_slots=None):
        """B decode rows as one replay per bucket of ``cover`` (largest first), rows
        in order; the last replay pads. A decode step's rows belong to different
        requests and nothing in the step mixes them, so the concatenated logits are
        the single replay's."""
        # Several replays in one step: forwards the exchange ledger's plan does
        # not hold (none run under EP today, `_ep_moes` keeps the plan off).
        _LEDGER.forget("a decode step ran as several graph pieces")
        outs, lo, B = [], 0, int(token_ids.shape[0])
        for Bb in cover:
            hi = min(B, lo + int(Bb))
            if hi <= lo:
                break
            outs.append(graphs.run(self, hi - lo, kmax, token_ids[lo:hi], positions[lo:hi],
                                   slot_mapping[lo:hi], block_table[lo:hi],
                                   None if spec_slots is None else spec_slots[lo:hi], Bb=Bb))
            lo = hi
        return torch.cat(outs)

    def _decode_would_capture(self, token_ids, max_seq_len: int, block_table) -> bool:
        """Would `_decode_step` capture a `_SelectGraphs` graph for this step? The
        same route test as `_decode_step` (`_decode_graph_kmax`), with `has(key)`
        false. Off expert parallelism the family captures lazily, on first use of
        a key."""
        graphs = self._select_graphs
        if graphs is None or not graphs.can_replay(token_ids):
            return False
        ok, kmax = self._decode_graph_kmax(max_seq_len)
        if not ok:
            return False
        Bb = graphs.bucket_for(int(token_ids.shape[0]), kmax, block_table)
        return Bb is not None and not graphs.has(graphs.key(Bb, kmax, block_table))

    def _ep_replay_ok(self, graphs, B: int, Bb: int, kmax: int, block_table) -> bool:
        """May a `_SelectGraphs` graph (any lane, the non-selecting one included)
        replay this decode step under expert parallelism?

        Every rank must make the same dispatches this step: one per MoE layer
        with M = T_group * top_k (LOCKSTEP-M, `csrc/distributed/ep_dispatcher.h`).
        Whether a peer replays or runs eagerly, its dispatches carry its batch's
        row count, and the convoy has
        padded every rank's batch to T_group. Three conditions keep a replay
        inside that rule:

        * ``Bb == B``. A replay pads its batch to its bucket, so it dispatches
          ``Bb * top_k``. On decode-only steps the convoy rounds T_group up to a
          graph bucket (`csrc/distributed/convoy_coordinator.h`), so this holds
          there; past the largest bucket it does not, and the step runs eagerly.
        * The key was captured at load (`capture_select_graphs`). A capture runs
          two eager warm-ups, each entering the all-to-all; inside a step the
          other ranks would not join them.
        * MTP is off. The MTP block's dispatches are not part of the convoy's
          agreement (`_forward_paged_lockstep` refuses MTP for the same reason).
        """
        return (Bb == B and not self.spec_active
                and graphs.has(graphs.key(Bb, kmax, block_table)))

    def _check_select_faults(self) -> None:
        """Raise if an earlier captured selecting step counted a fault
        (`V4PagedCompressor.note_select_faults`) or a plane-addressed compressor
        counted a state fault (`_check_state_faults`). Reads a pinned host copy the
        replay queued behind itself; the model runner reads each step's tokens
        back before the next step, so the copy has landed. No device sync.
        Both selecting families queue into the same buffer: `_SelectGraphs`
        (plain decode) and `_VerifyGraphs` (the MTP verify step).

        An async verify step (`_select_faults_slot` set) reads nothing here:
        the step before it may still run, with its copy into the buffer in
        flight. Its runner checks each step's own buffer at that step's collect
        (`check_async_select_faults`)."""
        if self._select_faults_slot is not None:
            return
        self._raise_on_select_faults(self._select_faults_host)
        self._check_state_faults()

    def check_async_select_faults(self, slot: int) -> None:
        """`_check_select_faults` for the async step collected from ``slot``:
        its replays queued their copy into ``_select_faults_slots[slot]`` before
        the step's event, and no later launch writes that buffer before this
        collect returns (a slot is reused only after its collect). No device
        sync. Nothing to read before the first async selecting replay."""
        bufs = self._select_faults_slots
        if bufs is not None:
            self._raise_on_select_faults(bufs[slot])
        self._check_async_state_faults(slot)

    def _raise_on_select_faults(self, host) -> None:
        """Raise on the counters of a landed pinned copy ``host`` (or None)."""
        if host is None:
            return
        unkeyed, overflow = (int(v) for v in host.tolist())
        if unkeyed or overflow:
            # Refuse once per fault, like the eager step: clear both counters
            # so the steps after this one are judged on their own state.
            self._comps["index"].select_faults.zero_()
            host.zero_()
        if unkeyed:
            raise NotImplementedError(
                f"a captured selecting decode step scored {unkeyed} closed blocks "
                f"with no persisted indexer keys (a history written without the "
                f"indexer write path); the eager step refuses the same state")
        if overflow:
            raise RuntimeError(
                f"a captured selecting decode step had {overflow} rows with more "
                f"compressed entries than its context bucket holds; the host "
                f"chose the bucket from max_seq_len, so max_seq_len was wrong")

    def _state_faults_tensors(self) -> list:
        """Device `state_faults` scalar counters on every plane-addressed compressor
        (including any lazily attached indexer lane), deduplicated by tensor identity."""
        if not self._comps:
            return []
        seen: set[int] = set()
        out = []
        for c in self._comps.values():
            for comp in (c, getattr(c, "indexer_lane", None)):
                t = getattr(comp, "state_faults", None)
                if t is not None and id(t) not in seen:
                    seen.add(id(t))
                    out.append(t)
        return out

    def _zero_state_faults(self) -> None:
        """Clear every plane-addressed compressor's `state_faults` counter and its
        pinned host copies (waiting only for any still-in-flight non-slot copy on
        this teardown/error path so no pinned buffer is reused mid-DMA)."""
        for t in self._state_faults_tensors():
            t.zero_()
        if self._state_faults_inflight:
            free = self._state_faults_free
            if free is None:
                free = self._state_faults_free = []
            for host, ev in self._state_faults_inflight:
                if ev is not None:
                    ev.synchronize()
                host.zero_()
                free.append((host, ev))
            self._state_faults_inflight.clear()
        if self._state_faults_free:
            for host, _ev in self._state_faults_free:
                host.zero_()
        if self._state_faults_slots is not None:
            for h in self._state_faults_slots:
                h.zero_()
        if self._state_faults_slot_pending is not None:
            self._state_faults_slot_pending[:] = [False, False]

    def _state_faults_dest(self, on_cuda: bool):
        """``(host_buf, cuda_event_or_None, slot_or_None)`` for `_queue_state_faults`."""
        slot = self._select_faults_slot
        if slot is None:
            if self._state_faults_free is None:
                self._state_faults_free = []
            if self._state_faults_inflight is None:
                self._state_faults_inflight = []
            if self._state_faults_free:
                host, ev = self._state_faults_free.pop()
                if on_cuda and ev is None:
                    ev = torch.cuda.Event()
                elif not on_cuda:
                    ev = None
            else:
                # Allocate outside inference_mode so later host.zero_() in
                # check_deferred() / _zero_state_faults() never fails when the
                # first _queue_state_faults() runs inside torch.inference_mode().
                with torch.inference_mode(False):
                    host = torch.zeros((), dtype=torch.int64, pin_memory=on_cuda)
                ev = torch.cuda.Event() if on_cuda else None
            return host, ev, None
        if self._state_faults_slots is None:
            with torch.inference_mode(False):
                self._state_faults_slots = [torch.zeros((), dtype=torch.int64, pin_memory=on_cuda)
                                            for _ in range(2)]
        if self._state_faults_slot_pending is None:
            self._state_faults_slot_pending = [False, False]
        if on_cuda and self._state_faults_slot_evs is None:
            self._state_faults_slot_evs = [torch.cuda.Event() for _ in range(2)]
        return (self._state_faults_slots[slot],
                (self._state_faults_slot_evs[slot] if on_cuda else None),
                slot)

    def _queue_state_faults(self) -> None:
        """Queue a non-blocking copy of plane-addressed compressors' ``state_faults``
        into a pooled pinned host buffer behind the step's GPU work. No device sync;
        zero steady-state per-step host allocation; safe under dual-stream overlap
        and pipelined async steps."""
        ts = self._state_faults_tensors()
        if not ts:
            return
        on_cuda = bool(ts[0].is_cuda)
        if on_cuda and torch.cuda.is_current_stream_capturing():
            return
        total = ts[0]
        for t in ts[1:]:
            total = total + t
        dest, ev, slot = self._state_faults_dest(on_cuda)
        dest.copy_(total, non_blocking=on_cuda)
        if ev is not None:
            ev.record()
        if slot is None:
            self._state_faults_inflight.append((dest, ev))
        else:
            self._state_faults_slot_pending[slot] = True

    def _raise_on_state_faults(self, host, ev=None, *, wait: bool = False) -> bool:
        """Check one landed host state-fault buffer without syncing unless ``wait``.
        Returns True once checked; raises RuntimeError if any state fault occurred."""
        if host is None:
            return True
        if ev is not None:
            if wait:
                ev.synchronize()
            elif not ev.query():
                return False
        n = int(host)
        if n > 0:
            self._zero_state_faults()
            raise RuntimeError(
                f"a step read compressor state from {n} block(s) with no window plane; "
                f"open accumulators live on the window planes and every live carry "
                f"source must hold a plane")
        return True

    def _check_state_faults(self, *, wait: bool = False) -> None:
        """Raise RuntimeError if any plane-addressed compressor counted a state fault.
        Reads every landed pinned host copy without syncing on CUDA (keeping still-in-flight
        copies queued for the next check); on CPU also checks the counters directly."""
        if self._select_faults_slot is None and self._state_faults_inflight:
            still = []
            free = self._state_faults_free
            if free is None:
                free = self._state_faults_free = []
            max_fault = 0
            for host, ev in self._state_faults_inflight:
                if ev is not None:
                    if wait:
                        ev.synchronize()
                    elif not ev.query():
                        still.append((host, ev))
                        continue
                n = int(host)
                if n > max_fault:
                    max_fault = n
                host.zero_()
                free.append((host, ev))
            self._state_faults_inflight[:] = still
            if max_fault > 0:
                self._zero_state_faults()
                raise RuntimeError(
                    f"a step read compressor state from {max_fault} block(s) with no window plane; "
                    f"open accumulators live on the window planes and every live carry "
                    f"source must hold a plane")
        ts = self._state_faults_tensors()
        if ts and not ts[0].is_cuda:
            n = sum(int(t) for t in ts)
            if n > 0:
                self._zero_state_faults()
                raise RuntimeError(
                    f"a step read compressor state from {n} block(s) with no window plane; "
                    f"open accumulators live on the window planes and every live carry "
                    f"source must hold a plane")

    def _check_async_state_faults(self, slot: int) -> None:
        """`_check_state_faults` for the async step collected from ``slot``."""
        if (self._state_faults_slots is not None
                and self._state_faults_slot_pending is not None
                and self._state_faults_slot_pending[slot]):
            ev = None if self._state_faults_slot_evs is None else self._state_faults_slot_evs[slot]
            if self._raise_on_state_faults(self._state_faults_slots[slot], ev, wait=False):
                self._state_faults_slot_pending[slot] = False

    def check_deferred(self) -> None:
        """The key-coverage refusals (`deepseek_v4_attention.refuse_later`) and plane
        compressor state-fault checks (`_check_state_faults`), raised here from the
        model runner's collect once the step's GPU work is done. No wait."""
        from tnd.models.deepseek_v4_attention import check_deferred_refusals
        check_deferred_refusals()
        self._check_state_faults()

    def _queue_select_faults(self) -> None:
        """Queue a copy of the indexer lane's fault counters into a pinned host
        buffer, behind a selecting graph's replay on the same stream. Read by
        `_check_select_faults` at the start of the next step; on an async verify
        step, into the step's slot buffer, read by `check_async_select_faults`."""
        self._select_faults_dest().copy_(self._comps["index"].select_faults,
                                         non_blocking=True)

    def _select_faults_dest(self):
        """The pinned buffer this step's select-fault copy goes to: the step's
        async slot buffer on an async verify step, else `_select_faults_host`."""
        slot = self._select_faults_slot
        # Pinned only when the counters live on a GPU, as `_state_faults_dest`
        # does: a CPU lane needs no pinned buffer, and pinning needs a driver.
        pin = self._comps["index"].select_faults.is_cuda
        if slot is None:
            if self._select_faults_host is None:
                with torch.inference_mode(False):
                    self._select_faults_host = torch.zeros(2, dtype=torch.int64, pin_memory=pin)
            return self._select_faults_host
        if self._select_faults_slots is None:
            with torch.inference_mode(False):
                self._select_faults_slots = [torch.zeros(2, dtype=torch.int64, pin_memory=pin)
                                             for _ in range(2)]
        return self._select_faults_slots[slot]

    def _verify_rows(self, ids0, pos_g, sl_g, bt1, max_seq_len: int, slots=None,
                     select_kmax: int | None = None):
        """The verify step on group-major inputs -- the region a CUDA graph
        captures. ``ids0`` ``[B]`` the emitted tokens (group 0), ``pos_g`` /
        ``sl_g`` ``[2B]`` group-major, ``bt1`` ``[B, cols]`` with dummies
        already steered to the trash block. Returns ``(logits [2B, vocab]
        group-major, drafts [B], accepted [B] int32, emitted [B, 2] int32)``:
        the last two are the accept decision (`_verify_accept`, M1a). No host
        read. ``select_kmax``: the graph-safe SELECTING form (see
        `_decode_paged`), for a verify step past `graph_ctx_limit`."""
        k = self._spec_key(bt1, slots)
        d = self._spec_draft[k]
        ids_g = torch.cat([ids0, d])                                   # group-major [2B]
        logits = self._decode_paged(ids_g, pos_g, sl_g, bt1.repeat(2, 1), max_seq_len,
                                    groups=2, select_kmax=select_kmax,
                                    spec_slots=None if slots is None else slots.repeat(2))
        accepted, emitted = self._spec_last_accept
        return logits, d, accepted, emitted

    def _decode_pairs(self, token_ids, positions, slot_mapping, block_table,
                      max_seq_len: int, spec_slots=None, carry=None, eager: bool = False,
                      ep_tokens: int = 0):
        """`_decode_rows` for rows of two positions (``groups == 2``): the
        speculative VERIFY step for B sequences. ``token_ids`` ``[2B]``
        interleaved per sequence (the emitted token at p+1, then a placeholder
        for the draft at p+2), ``positions`` / ``slot_mapping`` ``[2B]`` the
        same way, ``block_table`` ``[B]``. The draft comes from `_spec_draft`,
        not from the caller. Returns logits ``[2B, vocab]`` in the caller's
        interleaved order, so its per-position argmax slicing is unchanged.
        Called only from `_decode_rows`; the select-fault check is the
        caller's (`_decode_step`).

        Lossless by construction: the emitted tokens are the main model's own
        argmax at each position (`verify_greedy`), the draft only decides
        whether the step yields one token or two.

        With the graph planner's plan for these rows it replays the recording
        the plan names, timed (`_verify_as_planned`). Without one it replays a
        captured graph (`_VerifyGraphs`) when the step fits one and
        B is within the buckets: either every CSA layer is under
        `graph_ctx_limit` (the non-selecting graph), or the context fits a
        selecting bucket (`select_kmax_for`; `TND_V4_SELECT_GRAPHS=1`).
        ``max_seq_len`` covers the draft row (p + 2), so the bucket holds it.

        ``carry`` (`_SpecCarry`, async serve loop only; None on the sync loop):
        before the forward, the rows it names move by their slot's shift carry
        (`_shift_from_carry`); after it, the step writes its own carry
        (`_write_shift_carry`). The captured graph is the same either way: the
        fix-up changes the values of its inputs, not the graph.

        ``eager``: no plan, no replay and no capture, `_verify_rows` alone.

        THE EP REPLAY RULE (E4 of). Under expert
        parallelism with peers (`_ep_moes`) a replay must make the exchanges every
        peer makes: the 43 main ones at ``T_group`` and the MTP one at
        ``_decode_pad(T_group)``. ``bucket_for(B)`` gives each rank its own bucket, so
        it is never used there, nor the plan, nor a capture on first use (its warm-ups
        would exchange on one rank alone). Only the MTP convoy step knows ``T_group``
        and passes it as ``ep_tokens``; the step then replays the key of
        ``T_group / 2`` rows that `_ep_verify_key` names, or runs `_verify_rows`
        eagerly with the same pads (`_lockstep_mtp_step` set them). Both make the same
        exchanges, so ranks may differ in which one they run. Every other caller under
        EP (the decode-only shortcut of `forward` off the convoy: the startup probe, a
        step with no agreement) passes no ``ep_tokens`` and runs eagerly.
        """
        ep = bool(self._ep_moes())
        asked_eager = bool(eager)
        eager = asked_eager or ep
        B = block_table.shape[0]
        ids = token_ids.view(B, 2)
        pos = positions.view(B, 2)
        sl = slot_mapping.view(B, 2)
        live = sl[:, 0] >= 0
        bt1 = torch.where(live.unsqueeze(1), block_table,
                          torch.full_like(block_table, self._trash_block))
        pos_g, sl_g = self._carry_in(carry, (pos.t().reshape(-1), sl.t().reshape(-1)),
                                     bt1, spec_slots)
        if ep:
            logits, d, accepted, emitted = self._verify_ep(
                B, ids[:, 0], pos_g, sl_g, bt1, spec_slots, max_seq_len,
                0 if asked_eager else int(ep_tokens or 0), token_ids)
            self._carry_out(carry, bt1, spec_slots, accepted)
            self._spec_last_drafts = d
            self._spec_last_accept = (accepted, emitted)
            return logits.view(2, B, -1).transpose(0, 1).reshape(2 * B, -1)
        graphs = None if eager else getattr(self, "_verify_graphs", None)
        can = graphs is not None and graphs.can_replay(token_ids)
        out = (self._verify_as_planned(graphs, B, ids[:, 0], pos_g, sl_g, bt1, spec_slots,
                                       max_seq_len)
               if can else None)
        if out is not None:
            logits, d, accepted, emitted = out
        else:
            # THE PRESENT RULE (no plan, or the plan names no recording of this
            # model for these rows): the smallest bucket that holds B, else eager
            replay = can and graphs.bucket_for(B) is not None
            kmax = None
            if replay:
                replay, kmax = self._verify_graph_kmax(max_seq_len)
            self._last_verify_graph = bool(replay)
            if replay:
                logits, d, accepted, emitted = graphs.run(self, B, ids[:, 0], pos_g, sl_g, bt1,
                                                          spec_slots, kmax=kmax)
            else:
                logits, d, accepted, emitted = self._verify_rows(ids[:, 0], pos_g, sl_g, bt1,
                                                                 max_seq_len, spec_slots)
        self._carry_out(carry, bt1, spec_slots, accepted)
        self._spec_last_drafts = d
        self._spec_last_accept = (accepted, emitted)
        return logits.view(2, B, -1).transpose(0, 1).reshape(2 * B, -1)

    def _ep_verify_key(self, B: int, max_seq_len: int, T: int, ids):
        """``((Bb, kmax), None)``: the verify graph a rank of ``B`` pairs replays in a
        convoy step of ``T`` tokens (``T_group``); or ``(None, why)`` when it runs eagerly.
        Host ints only, no device read.

        ``Bb`` is ``T / 2`` whatever ``B`` is, so every replaying rank dispatches ``T``
        rows on the main layers. The key replays only when its capture baked the pads
        the eager forward would use now: ``T`` on the main layers and ``_decode_pad(T)``
        on the MTP FFN (`_VerifyGraphs.ep_pads_at`). The exchange-pad bound can drop
        after the captures (`tnd.serve.tighten_ep_pad_bound`), and that is the same on
        every rank, so a stale key runs eagerly on every rank that holds it.
        The lane width is this rank's own (`_verify_graph_kmax`); a rank whose context
        needs another lane, or whose key failed, runs eagerly with the same exchanges."""
        g = getattr(self, "_verify_graphs", None)
        T = int(T)
        if T <= 0:
            return None, "no_group_width"
        if g is None or not g._graphs:
            return None, "no_recording"
        if not g.can_replay(ids):
            return None, "not_replayable"
        if T % 2:
            return None, "odd_width"
        Bb = T // 2
        if Bb < int(B):
            return None, "rows_past_width"
        ok, kmax = self._verify_graph_kmax(max_seq_len)
        if not ok:
            return None, "past_context_bucket"
        key = (Bb, None if kmax is None else int(kmax))
        if key not in g._graphs:
            return None, "no_recording"
        mtp = self._ep_mtp_moe()
        if g.ep_pads_at.get(key) != (T, self._decode_pad(T) if mtp is not None else None):
            return None, "pad_changed"
        return key, None

    def _verify_ep(self, B: int, ids0, pos_g, sl_g, bt1, spec_slots, max_seq_len: int,
                   T: int, ids):
        """The verify forward of ``B`` pairs under expert parallelism: the replay of the
        key `_ep_verify_key` names (``T / 2`` rows, the rows past ``B`` dummies), else
        `_verify_rows` eagerly. Counted as ``ep_verify`` in ``[TND_GRAPH_HITS]``, with
        the reason when eager."""
        key, why = self._ep_verify_key(B, max_seq_len, T, ids)
        self._last_verify_graph = key is not None
        if key is None:
            GRAPH_HITS.record("ep_verify", False, B, why)
            return self._verify_rows(ids0, pos_g, sl_g, bt1, max_seq_len, spec_slots)
        GRAPH_HITS.record("ep_verify", True, B)
        return self._verify_graphs.run(self, B, ids0, pos_g, sl_g, bt1, spec_slots,
                                       kmax=key[1], Bb=key[0])

    def _verify_as_planned(self, graphs, B: int, ids0, pos_g, sl_g, bt1, spec_slots,
                           max_seq_len: int):
        """THE PLAN (`tnd.graph_family`, the C++ graph planner):
        when the step's plan names one of this model's verify families for these
        B rows, replay the one recording it names, between the two events that
        time it. ``None`` when there is no such plan, it names no single
        recording (no recording holds B; a split, which this cut does not run),
        or its lane width is not the one the present rule takes for this context
        (a width with no captured key, or a context bucket that is not a
        multiple of the indexer ratio): its ring slot is released and the caller
        takes the present rule.

        A verify family has no eager price, so a plan never routes a verify
        step eager (§11.3 question 1)."""
        plan = getattr(self, "_step_plan", None)
        if plan is None or plan.verify_n != B:
            return None
        fam = graphs.families.get(plan.verify_fam)
        if fam is None:
            return None
        pieces = plan.verify_pieces()
        ok, kmax = self._verify_graph_kmax(max_seq_len)
        if (len(pieces) != 1 or pieces[0] not in fam.slots or not ok
                or fam.kmax != (None if kmax is None else int(kmax))):
            plan.end_verify(route=None)
            return None
        plan.begin_verify()
        try:
            out = graphs.run(self, B, ids0, pos_g, sl_g, bt1, spec_slots, kmax=fam.kmax,
                             Bb=fam.slots[pieces[0]])
        except BaseException:
            plan.end_verify(route=None)         # no slot left claimed by a raise
            raise
        # beside the two-stream split's prefill half: a sample for the route log only
        plan.end_verify(clean=not getattr(self, "_concurrent_prefill", False))
        self._last_verify_graph = True
        return out

    def _carry_in(self, carry, pos_sl, bt1, spec_slots):
        """``(pos_g, sl_g)``, moved by the fix-up when ``carry`` names rows
        (`_shift_from_carry`); as given otherwise (every sync step)."""
        if carry is None or carry.rows is None:
            return pos_sl
        return self._shift_from_carry(pos_sl[0], pos_sl[1], bt1, spec_slots, carry.rows)

    def _carry_out(self, carry, bt1, spec_slots, accepted) -> None:
        """The carry write of an async verify step (`_write_shift_carry`); nothing on
        a step without a carry (every sync step)."""
        if carry is None or not carry.write:
            return
        self._write_shift_carry(bt1, spec_slots, accepted)

    def _shift_from_carry(self, pos_g, sl_g, bt1, spec_slots, rows):
        """THE FIX-UP (the async MTP reserve-for-accept fix-up). A verify
        row scheduled behind a verify frame was built on the host at the lower
        bound c + 1, before that frame's accept decision existed. Its slot's
        shift carry (`_spec_shift`, written by the frame's own step) holds the
        drafts the frame accepted, 0 or 1 at K = 1. Each row with ``rows[r] == 1``
        moves both its positions by that carry, and its two KV slots are rebuilt
        from its block-table row, ``bt1[r, p // bs] * bs + p % bs``: what the
        batch assembler writes for a row built at the true start. Every other row
        keeps its host positions and slots.

        ``pos_g`` / ``sl_g`` ``[2B]`` group-major; ``rows`` ``[B]`` int64 0 / 1 on
        the device. Device ops on the current stream, no host read, so it runs
        behind the previous step and never waits for it.

        A position past the table (column >= its width) goes to the trash
        block, like a one-block overrun of the list (§4.3): the gather reads a
        clamped column so it stays in bounds, and the result is replaced. The
        scheduler's capacity cap keeps a flagged row inside its table, so this
        only turns a defect into a write nobody reads, instead of a write over
        the row's own last block."""
        B = bt1.shape[0]
        k = self._spec_key(bt1, spec_slots)
        shift = (self._spec_shift[k].to(pos_g.dtype) * rows).repeat(2)
        pos_g = pos_g + shift
        bs, width = int(self._win.block_size), int(bt1.shape[1])
        col_g = pos_g // bs
        col = col_g.clamp(0, width - 1).view(2, B).t()
        blk = torch.gather(bt1.long(), 1, col).t().reshape(-1)
        blk = blk.masked_fill(col_g >= width, int(self._trash_block))
        fixed = (blk * bs + pos_g % bs).to(sl_g.dtype)
        return pos_g, torch.where(rows.repeat(2).bool(), fixed, sl_g)

    def _write_shift_carry(self, bt1, spec_slots, accepted) -> None:
        """THE CARRY WRITE (§5): ``_spec_shift[slot] = accepted - 1`` for every
        verify row of this step, read by the row of the same request that the
        async loop already scheduled behind it. Eager, after the replay or the
        eager forward, from the step's own ``accepted`` buffer; no host read."""
        k = self._spec_key(bt1, spec_slots)
        self._spec_shift.index_copy_(0, k, (accepted - 1).to(self._spec_shift.dtype))

    def _verify_carry(self, verify_rows, dev):
        """The runner's host carry (`_spec_carry`) for the step's verify rows, as
        `_decode_pairs` takes it: None on a step without one (every sync step).
        ``rows`` is a device tensor only when some verify row is flagged; one
        pinned non-blocking copy (`_to_device`), so no wait on the stream.
        ``verify_rows``: step rows, or a slice (a step whose rows all verify,
        `_verify_only_step`)."""
        host = self._spec_carry
        if host is None:
            return None
        f = _carry_flags(host, verify_rows)
        rows = None if f is None else _to_device(torch.from_numpy(f), dev)
        return _SpecCarry(bool(host[0]), rows)

    def _forward_paged(self, token_ids, positions, slot_mapping, block_table,
                       qsl, n_seqs, dev, dtype, spec_slots=None, max_seq_len: int = 0,
                       compact: bool = False, pairs=(), nv: int = 0, full: bool = False):
        # `compact` (`forward(sample_indices=...)`): the result is [n_seqs, vocab],
        # request i's sampled row at row i, and every road heads that row alone;
        # off, [T, vocab] with each request's sampled row at its flat row.
        # `pairs` (MTP): the rows of two positions, the last `nv` verify; they run
        # last (`_pairs_into`). `full`: [T, vocab] whatever `compact` says.
        # Callers pass `token_ids.device`; tests pass "cpu". The chunk-peak log
        # below reads `dev.type`, so take both forms. `max_seq_len`: the runner's
        # host int, the longest sequence of the batch (0 = not given); both the
        # decode rows below (`_decode_rows`) and the EP lockstep path read it to
        # pick a selecting graph's lane width.
        dev = torch.device(dev)
        # TND_STEP_PROFILE sub-phases (see python/tnd/step_profile.py): these
        # are HOST enqueue walls — kernels launched inside may still be
        # running at the mark. bridge_step in model_runner.py is the synced
        # end-to-end wall; the difference between the two is the runner's
        # prep + sampler + materialization cost, which is where v71's
        # unattributed ~40 ms/seq must live if these slopes stay near v72's
        # 5.9 ms/seq model marginal.
        if self._ep_plan is not None:
            moes = self._ep_moes()
            if moes:
                return self._forward_paged_lockstep(
                    moes, token_ids, positions, slot_mapping, block_table,
                    qsl, n_seqs, dev, dtype, max_seq_len=max_seq_len, compact=compact,
                    spec_slots=spec_slots, pairs=pairs, nv=nv, full=full)
        _prof = STEP_PROFILE.enabled
        _t_in = (_spec_mark() if pairs else STEP_PROFILE.now()) if _prof else 0.0
        _ms_pf = 0.0
        win = self._win
        # `sampled_rows_only` or `compact` (the caller's `sample_indices`): one row per
        # sequence (its last), batch order, with or without MTP; `orow(i)` is where
        # sequence i's logits go either way. Under MTP every road below still seeds
        # each prompt's and chunk's first draft. (The EP lockstep call above takes
        # the arguments as given; under MTP it runs the MTP convoy step,
        # `_lockstep_mtp_step`, with pad mode on, and refuses MTP otherwise.)
        compact = not full and (bool(compact) or bool(self.sampled_rows_only))
        out = torch.empty(n_seqs if compact else token_ids.shape[0], self.vocab_size,
                          device=dev, dtype=dtype)

        def orow(i: int) -> int:
            return i if compact else int(qsl[i + 1]) - 1

        # ONE FORWARD PER STEP, ACROSS SEQUENCES -- not one per token.
        #
        # This used to be a nested loop running a full 43-layer forward for
        # every (sequence, token) pair. At the measured 270 ms/step that is 8.6
        # seconds and 3.7 tok/s for 32 concurrent sequences, against a target of
        # 250,000 tok/s. No kernel closes a 67,500x gap; the batch dimension
        # does.
        #
        # Three kinds of row, three calls at most:
        #   * PROMPTS (multi-token, first position 0): ONE `prefill_paged` for
        #     all of them, padded to the longest (`lengths` tells the stack
        #     where each real prompt ends). Before 2026-09-09 this was one call
        #     per prompt: a step with 16 new ~100-token prompts cost 10.0 s and
        #     every decode in the step waited behind it (ITL p99 5.4 s against
        #     a p50 of 338 ms at c32). Prefill work is per TOKEN (~7.2 ms
        #     each on a B300) with only ~150 ms per call, so a prompt joins a
        #     batch only when it costs a few pad tokens (`_prefill_groups`);
        #     padding a 60-token prompt to 300 costs more than the call saves.
        #   * CONTEXT rows (multi-token, first position > 0): the output replay
        #     after a preempt/resume, or chunk 2+ of a chunked prefill. One
        #     `prefill_paged(start_pos=...)` each -- a prefill that starts
        #     mid-sequence, reading the arenas the earlier steps left. Until
        #     2026-09-09 these ran one full step per token (~11 s for a
        #     64-token replay) and before that they killed the server.
        #   * DECODES (one token): one `decode_step_paged` for the whole batch.
        #
        # With TND_V4_RAGGED=1 a step that would make two of these calls or more
        # makes ONE instead (`ragged_step_wanted`, `_forward_ragged`).
        lens = [int(qsl[i + 1]) - int(qsl[i]) for i in range(n_seqs)]
        # CONVOY PAD ROWS. Under EP the assembler can append inert rows (no
        # request, slot -1, block-table row of zeros) so this rank reaches the
        # group's T. When no layer exchanges (EP world 1, `_ep_moes`) the step
        # comes here, and a prefill-shaped pad must not run: slot -1 keeps the
        # window clean, but the compressor feed is addressed by block table and
        # would write block 0, which a live sequence may own. On a step that
        # prefills, pads are left out of every call and their logits zeroed for
        # the sampler, as the lockstep path does (`_ep_runner.schedule`).
        # Decode-only steps keep them, as 1-token rows of the decode graph.
        plan = self._ep_plan
        skip = plan.pad_rows if (plan is not None and plan.has_prefill) else frozenset()
        # MTP's rows of two positions are decode rows, not multi-token rows: no prompt
        # planning and no chunk-graph plan for them. The rule below counts them as
        # decode rows. On the per-kind road `_pairs_into` runs them last; in the
        # ragged forward a verify row is a segment of two rows and a padded row one of
        # one row (`_forward_ragged`, `_ragged_spec_rows`).
        pset = set(pairs)
        multi = [i for i in range(n_seqs) if lens[i] > 1 and i not in skip and i not in pset]
        prompts, context_rows = [], []
        # TND_V4_RAGGED: the ragged forward needs every row's first position, the
        # decode rows' included, so the same host read takes them all. A step that
        # holds a PADDED row (`nv < len(pairs)`: two positions, no draft, the second
        # dead at position 0 and slot -1) takes it too: the forward leaves the dead
        # position out and runs the padded row as a 1-token decode segment
        # (`_forward_ragged`), so one GPU and expert parallelism share one road
        # (E2).
        ragged = bool(multi) and min(lens) > 0 and ragged_on() and not skip
        if multi:
            # Which rows start at 0: from the runner's host positions when it gave
            # them (`takes_host_rows`), else one device read for the whole batch.
            host = host_rows_for(self._host_rows, qsl, token_ids.shape[0])
            pos = host[1] if host is not None else positions
            if ragged:
                firsts = [int(p) for p in pos[[int(qsl[i]) for i in range(n_seqs)]].tolist()]
                first = [firsts[i] for i in multi]
            else:
                first = [int(p) for p in pos[[int(qsl[i]) for i in multi]].tolist()]
            prompts = [i for i, p in zip(multi, first) if p == 0]
            context_rows = [(i, p) for i, p in zip(multi, first) if p != 0]
        # GRAPH_HITS (tnd.graph_fit): a MIXED step carries decode rows (1-token rows
        # and MTP rows of two positions) and multi-token rows; it counts as a graph
        # only when every forward of it replayed one.
        n_dec = sum(1 for i in range(n_seqs) if (lens[i] == 1 or i in pset) and i not in skip)
        mixed = bool(multi) and n_dec > 0

        # THE GRAPH PLAN (the C++ graph planner, `tnd.graph_family`). The planner
        # planned every later-chunk row (first position > 0) onto chunk-graph
        # pieces -- recorded sizes at one context bucket, the last piece padded --
        # and weighed the step: a row whose route is eager runs eagerly, and when
        # the pieces of all rows cost more than the step's eager road (one ragged
        # forward of every multi-token row) every row's route is eager. Prompts
        # (first position 0) still group into the (B, S) prefill graphs here
        # (`plan_graph_groups`; phase 2b moves the grouping and the cut of a long
        # prompt to C++); a prompt longer than every prefill graph runs eagerly.
        # What stays here are the gates the planner cannot see: the indexer keys
        # of the blocks before a chunk (`covered`) and the first context row's
        # transient-peak check. Without a plan a chunk replays only an exact size.
        pfg = self._pf_graphs
        cg = self._chunk_graphs
        plan = self._step_plan
        rplans = plan.rows() if (plan is not None and multi and cg is not None) else {}
        # Under MTP the prefill and chunk graphs carry the MTP block and return
        # the draft, which is stored after the replay (`_replay_prefill`,
        # `_replay_context_row`).
        pf_ok = (pfg is not None
                 and block_table.shape[1] == pfg.cols and block_table.dtype == pfg.bt_dtype)
        groups, ctx_cuts = [], {}
        eager_prompts = list(prompts)
        # WHY a multi-token row stays eager, for GRAPH_HITS (one reason per row).
        why: dict = {}
        if not pf_ok:
            why.update({i: "no_recording" for i in prompts})
        if pf_ok and prompts:
            s_max = max((s_ for _, s_ in pfg.shapes), default=0)
            short = [i for i in prompts if lens[i] <= s_max]
            groups, eager_prompts = (plan_graph_groups([(i, lens[i]) for i in short], pfg.shapes)
                                     if short else ([], []))
            why.update({i: "group_cap" for i in eager_prompts})
            for i in prompts:
                if lens[i] > s_max:
                    eager_prompts.append(i)
                    why[i] = "long_prompt"
        # The FIRST context row this process runs measures its transient peak
        # eagerly (below): one line that says whether the prefill reserve holds.
        peak_pending = dev.type == "cuda" and not getattr(self, "_chunk_peak_logged", False)
        cut_rows = []           # (row, start, pieces): a cut exists; coverage not read yet
        for j, (i, p) in enumerate(context_rows):
            if cg is None:
                why[i] = "no_recording"
                continue
            if peak_pending and j == 0:
                why[i] = "reserve_check"
                continue
            if plan is not None:
                r = rplans.get((p, lens[i]))
                if r is None or r.kind != 1:
                    why[i] = _no_cut_reason(cg, p, lens[i])
                    continue
                if r.route == EAGER:
                    why[i] = "explore" if plan.flags & 4 else "priced_eager"
                    continue
                pieces = cg.plan_pieces(r.fam, r.pieces(), p, lens[i])
            else:
                pieces = _chunk_cut(cg, p, lens[i])
            if pieces is None:
                why[i] = _no_cut_reason(cg, p, lens[i])
            else:
                cut_rows.append((i, p, pieces))
        # THE ROUTE BEFORE THE COVERAGE READ. `covered` reads the indexer lane's
        # coverage bits back from the device -- a sync. A step that runs ragged
        # whatever the bits say (merged, an eager prompt, a later chunk with no cut)
        # never reads them (V4 prompt-launch analysis: every served q_nc
        # prompt step synced here, 1.4 ms into its launch).
        merged = mixed and merged_step_wanted(sum(lens[i] for i in multi))
        if not ragged_regardless(ragged, merged, bool(eager_prompts), len(cut_rows),
                                 len(context_rows), len(prompts), n_seqs - len(multi)):
            for i, p, pieces in cut_rows:
                if not cg.covered(self, block_table[i], p):
                    why[i] = "unkeyed_history"
                else:
                    ctx_cuts[i] = pieces
        all_graph = not eager_prompts and len(ctx_cuts) == len(context_rows)
        # read by the model runner's overlap path, which counts its MIXED steps
        self._last_prefill_graph = bool(multi) and all_graph
        # THE TIMED PART: a step with one later-chunk row and nothing else is a
        # clean sample of its chunk family (the planner claimed its ring slot)
        timed = plan is not None and plan.prefill_ring >= 0
        if timed:
            plan.begin_prefill()

        # A MERGED step (`merges_mixed_step`: the runner sent decode and prefill rows
        # whole) runs ragged even when every prefill row could replay a graph: the
        # per-kind route would then run the decode rows as a second forward after it.
        if (ragged and (merged or not all_graph)
                and ragged_step_wanted(len(prompts), len(context_rows), n_seqs - len(multi))):
            for i in prompts:
                GRAPH_HITS.record("first_chunk", False, lens[i], why.get(i, "step_ragged"))
            for i, _ in context_rows:
                GRAPH_HITS.record("later_chunk", False, lens[i], why.get(i, "step_ragged"))
            if mixed:
                GRAPH_HITS.record("mixed", False, sum(lens), "merged" if merged else "row_eager")
            # under MTP the verify rows are segments of two rows with one draft each
            # (`_ragged_spec_rows`); no verify graph replays in this step. A padded
            # row (the pairs before the last `nv`) has no draft: its dead second
            # position is left out and it runs as a 1-token decode segment.
            verify, padded = pairs[len(pairs) - nv:], pairs[:len(pairs) - nv]
            spec_k = _verify_spec_k(qsl, n_seqs, verify) if verify else None
            res = self._forward_ragged(token_ids, positions, slot_mapping, block_table, qsl,
                                       n_seqs, firsts, out, dev, spec=(spec_slots, spec_k),
                                       compact=compact, dead=[int(qsl[i]) + 1 for i in padded])
            if pairs:
                self._last_verify_graph = self._last_decode_graph = False
            if timed:
                plan.end_prefill(route=EAGER)
            return res

        # PREFILL GRAPHS (plan-2026-09-24): prompts that fit a captured (B, S)
        # bucket replay it -- one graph launch instead of ~2,900 kernel launches
        # of host time. Under MTP the replay also returns each prompt's first
        # draft, stored by `_replay_prefill`. The eager call below remains the
        # reference and the fallback (a block table wider than the captured
        # buffers, prompts past the largest bucket that no cut covers).
        for rows, Bb, Sb in groups:
            for i in rows:
                GRAPH_HITS.record("first_chunk", True, lens[i])
            _t_pf = STEP_PROFILE.now() if _prof else 0.0
            ids, slots = _pack_prompts(token_ids, slot_mapping, qsl, rows)
            rows_t = _host_ints(rows, dev)
            lens_t = _host_ints([lens[i] for i in rows], dev)
            self._replay_alone()
            logits = self._replay_prefill(pfg, (Bb, Sb), (ids, slots, lens_t, rows_t),
                                          (block_table, spec_slots))            # [B, vocab]
            last = _host_ints([orow(i) for i in rows], dev)
            out[last] = logits.to(out.dtype)
            if _prof:
                _ms = (STEP_PROFILE.now() - _t_pf) * 1e3
                _ms_pf += _ms
                STEP_PROFILE.record("v4_prefill_graph", sum(lens[i] for i in rows), _ms)

        for group in _prefill_groups([(i, lens[i]) for i in eager_prompts]):
            for i in group:
                GRAPH_HITS.record("first_chunk", False, lens[i], why.get(i, "unattributed"))
            _t_pf = STEP_PROFILE.now() if _prof else 0.0
            if len(group) == 1 and compact:
                # the head on the last row only (`last_only`): a 16,384-row prompt's
                # full head is [16384, 129280] bf16, 3.95 GiB of transient. Under MTP
                # the MTP block runs over the prompt and seeds its first draft here
                # too. Before 2026-11-23 this road passed no `with_mtp`, so it would
                # have written no MTP window K/V and left the slot's previous draft in
                # `_spec_draft` -- latent, unreachable while `compact` was forced off
                # under MTP.
                i = group[0]
                lo, hi = int(qsl[i]), int(qsl[i + 1])
                logits = self.stack.prefill_paged(
                    token_ids[lo:hi].view(1, -1), win, block_table[i],
                    slot_mapping[lo:hi], comps=self._comps, lengths=[hi - lo],
                    with_mtp=self.spec_active, last_only=True)
                if self.spec_active:
                    logits, draft = logits
                    self._spec_seed(block_table[i:i + 1], draft,
                                    None if spec_slots is None else spec_slots[i:i + 1])
                out[i] = logits[0].to(out.dtype)
            elif len(group) == 1:
                i = group[0]
                lo, hi = int(qsl[i]), int(qsl[i + 1])
                logits = self.stack.prefill_paged(
                    token_ids[lo:hi].view(1, -1), win, block_table[i],
                    slot_mapping[lo:hi], comps=self._comps, with_mtp=self.spec_active,
                    last_only=compact)
                if self.spec_active:
                    logits, draft = logits
                    self._spec_seed(block_table[i:i + 1], draft,
                                    None if spec_slots is None else spec_slots[i:i + 1])
                if compact:
                    out[i] = logits[0].to(out.dtype)
                else:
                    out[lo:hi] = logits[0].to(out.dtype)
            else:
                # pad slots are -1, the arena's trash bin (prefill_paged masks
                # pads by `lengths` too)
                ids, slots = _pack_prompts(token_ids, slot_mapping, qsl, group)
                rows_t = _host_ints(group, dev)
                logits = self.stack.prefill_paged(
                    ids, win, block_table[rows_t], slots, comps=self._comps,
                    lengths=[lens[i] for i in group], with_mtp=self.spec_active,
                    last_only=compact)
                if self.spec_active:
                    # `(logits, draft [B])` with or without `last_only`
                    logits, draft = logits
                    self._spec_seed(block_table[rows_t], draft,
                                    None if spec_slots is None else spec_slots[rows_t])
                if compact:
                    out[rows_t] = logits.to(out.dtype)                  # [B, vocab]
                else:
                    for b, i in enumerate(group):
                        lo, hi = int(qsl[i]), int(qsl[i + 1])
                        out[lo:hi] = logits[b, :hi - lo].to(out.dtype)
            if _prof:
                _ms = (STEP_PROFILE.now() - _t_pf) * 1e3
                _ms_pf += _ms
                # rows = prompt tokens: prefill cost scales with length,
                # not with the number of sequences.
                STEP_PROFILE.record("v4_prefill", sum(lens[i] for i in group), _ms)

        # CAPTURED CONTEXT ROWS: each one's pieces, one replay each, in order; only
        # the last row's logits (the only row a chunk can sample from).
        for i, p in context_rows:
            pieces = ctx_cuts.get(i)
            if pieces is None:
                continue
            _t_pf = STEP_PROFILE.now() if _prof else 0.0
            lo, hi = int(qsl[i]), int(qsl[i + 1])
            self._replay_alone()
            logits = self._replay_context_row(cg, (i, p, pieces), (token_ids, slot_mapping, qsl),
                                              (block_table, spec_slots))
            out[orow(i)] = logits.to(out.dtype)
            GRAPH_HITS.record("later_chunk", True, hi - lo)
            if _prof:
                _ms = (STEP_PROFILE.now() - _t_pf) * 1e3
                _ms_pf += _ms
                STEP_PROFILE.record("v4_prefill_chunk_graph", hi - lo, _ms)
        context_rows = [(i, p) for i, p in context_rows if i not in ctx_cuts]

        if len(context_rows) > 1 and context_batch_on() and not self.spec_active:
            # The context rows of the step in one forward per band
            # (`context_bands`, `prefill_context_paged`) instead of one each
            # below; a band of one row keeps the per-row call.
            from tnd._ep_runner import context_bands
            rest = []
            for band in context_bands([(i, p, lens[i]) for i, p in context_rows]):
                if len(band) == 1:
                    rest.extend(band)
                    continue
                _t_pf = STEP_PROFILE.now() if _prof else 0.0
                for i, _ in band:
                    GRAPH_HITS.record("later_chunk", False, lens[i], why.get(i, "unattributed"))
                self._context_rows_once(band, token_ids, slot_mapping,
                                        block_table, qsl, out,
                                        out_rows=[orow(i) for i, _ in band] if compact else None)
                if _prof:
                    _ms = (STEP_PROFILE.now() - _t_pf) * 1e3
                    _ms_pf += _ms
                    STEP_PROFILE.record("v4_prefill_chunk",
                                        sum(lens[i] for i, _ in band), _ms)
            context_rows = rest

        for i, p in context_rows:
            lo, hi = int(qsl[i]), int(qsl[i + 1])
            _t_pf = STEP_PROFILE.now() if _prof else 0.0
            # The FIRST chunk this process runs measures its transient peak
            # against the reserve the model runner measured at startup
            # (`_prefill_reserve`): one line in the server log that says whether
            # the reserve holds (two syncs, once per process).
            _peak = dev.type == "cuda" and not getattr(self, "_chunk_peak_logged", False)
            if _peak:
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
                _base = torch.cuda.memory_allocated(dev)
            # The head runs on the last row only (`last_only`), with or without
            # MTP: the runner samples a chunk's last row and nothing reads the
            # others (`sample_indices[row] = end - 1`, csrc/core/batch_assembler.cpp;
            # under MTP the draft comes from the same row's argmax, and only
            # verify rows are read per position). On V4-Flash the full head of a
            # 2,048-row chunk writes [2048, 129280] logits, 0.53 GB in bf16. The
            # rows before hi - 1 stay unwritten, as the captured chunks above
            # leave them. `orow(i)` is the row's place in `out` (row i when
            # `compact`, its flat last row otherwise).
            GRAPH_HITS.record("later_chunk", False, hi - lo, why.get(i, "unattributed"))
            logits = self.stack.prefill_paged(
                token_ids[lo:hi].view(1, -1), win, block_table[i],
                slot_mapping[lo:hi], comps=self._comps, start_pos=p,
                with_mtp=self.spec_active, last_only=True)
            if _peak:
                torch.cuda.synchronize(dev)
                self._chunk_peak_logged = True
                peak = torch.cuda.max_memory_allocated(dev) - _base
                reserve = getattr(self, "_prefill_reserve", 0)
                (logger.warning if 0 < reserve < peak else logger.info)(
                    "V4 first mid-sequence chunk: %d rows at context %d, transient "
                    "peak %.2f GiB, prefill reserve %.2f GiB (%s)", hi - lo, p,
                    peak / 2**30, reserve / 2**30, _reserve_verdict(peak, reserve))
            if self.spec_active:
                logits, draft = logits
                self._spec_seed(block_table[i:i + 1], draft,
                                None if spec_slots is None else spec_slots[i:i + 1])
            out[orow(i)] = logits[0].to(out.dtype)
            if _prof:
                _ms = (STEP_PROFILE.now() - _t_pf) * 1e3
                _ms_pf += _ms
                STEP_PROFILE.record("v4_prefill_chunk", hi - lo, _ms)

        if timed:
            # the one row replayed its planned pieces, or a gate sent it eager
            taken = (next(iter(rplans.values())).route if ctx_cuts and rplans else EAGER)
            plan.end_prefill(route=taken)

        # Multi-token rows are done. The 1-token rows come next. Under MTP the
        # rows of two positions come after them, in `_pairs_into`. The 1-token
        # decode rows go in ONE call that routes as a pure decode step does
        # (`_decode_rows`). With the runner's `max_seq_len` (it bounds every
        # row of the batch) they replay a `_SelectGraphs` graph when the batch
        # fits its buckets: the non-selecting lane under `graph_ctx_limit`, a
        # selecting lane past it when the context fits a selecting bucket. With
        # `max_seq_len` 0 they run `_decode_paged` eagerly, which first reads the
        # entry count back from the device.
        rows = [i for i in range(n_seqs) if lens[i] == 1 and i not in skip]
        _t_dec = STEP_PROFILE.now() if _prof else 0.0
        # GRAPH_HITS "mixed": did every decode forward of THIS step replay a graph?
        # Each part is read right after it runs; a part that did not run counts as
        # a replay, so no value is carried over from an earlier step.
        dec_graph = True
        if rows:
            flat = _host_ints([int(qsl[i]) for i in rows], dev)
            rows_t = _host_ints(rows, dev)
            # beside MTP pairs no bound, as the MTP step always passed here
            # (tests/test_v4_mixed_step_decode_replay.py pins it)
            out[rows_t if compact else flat] = self._decode_rows(
                token_ids[flat], positions[flat], slot_mapping[flat],
                block_table[rows_t], 0 if pairs else max_seq_len,
                spec_slots=None if spec_slots is None else spec_slots[rows_t],
            ).to(out.dtype)
            dec_graph = bool(getattr(self, "_last_decode_graph", False))
        if _prof and n_seqs > len(pairs):
            _ms_dec = (STEP_PROFILE.now() - _t_dec) * 1e3
            if rows:
                STEP_PROFILE.record("v4_decode_stack", len(rows), _ms_dec)
            _ms_all = (STEP_PROFILE.now() - _t_in) * 1e3
            STEP_PROFILE.record("v4_forward", n_seqs - len(pairs), _ms_all)
            STEP_PROFILE.record(
                "v4_host_other", n_seqs - len(pairs),
                max(_ms_all - _ms_dec - _ms_pf, 0.0))
        if pairs:
            self._pairs_into(out, (token_ids, positions, slot_mapping, block_table), qsl,
                             pairs, nv, max_seq_len, spec_slots, compact,
                             _t_in if _prof else None)
            # `_decode_pairs` sets it in this step, replay or not
            dec_graph = dec_graph and bool(getattr(self, "_last_verify_graph", False))
        if mixed:
            GRAPH_HITS.record("mixed", all_graph and dec_graph,
                              sum(lens), "row_eager" if not all_graph else "decode_eager")
        for i in skip:
            if compact:
                out[i].zero_()
            else:
                out[int(qsl[i]):int(qsl[i + 1])].zero_()
        return out

    def _forward_ragged(self, token_ids, positions, slot_mapping, block_table, qsl,
                        n_seqs: int, firsts, out, dev, spec=None, compact: bool = False,
                        dead=()):
        """Every row of the step through ONE `V4LayerStack.prefill_ragged` call
        (``TND_V4_RAGGED=1``): each sequence of the batch is one segment, rows
        ``qsl[i] .. qsl[i+1] - 1`` from position ``firsts[i]``, block-table row i.

        Only each sequence's last row gets logits, the row the model runner samples
        -- as on the captured prefill and chunk roads; the other rows of ``out``
        stay unwritten. ``compact``: ``out`` is ``[n_seqs, vocab]`` and row i is
        sequence i's last row (`sampled_rows_only`), a verify row's draft row
        included. Nothing here is captured: the prefill, chunk and selecting
        decode graphs are not used for this step.

        The FIRST ragged step this process runs measures its transient peak against
        the reserve measured at startup (`_prefill_reserve`), as the first chunk
        2+ does: one log line, two syncs, once per process.

        A speculating model (MTP) takes `_ragged_spec_rows`: ``spec = (spec_slots,
        spec_k)``, the rows' draft-store slots and each row's draft count (``spec_k``
        None: no verify row).

        ``dead``: host list of flat rows the forward leaves out, each a PADDED row's
        dead second position (token 0, position 0, slot -1; `set_pad_decode_rows`).
        They are dropped before the segment table is built (`_without_rows`), so the
        padded row is one 1-token segment ``(lo, lo + 1, p)``, a plain decode row, and
        segments stay one per sequence. In the full layout each row's logits go to its
        flat row of the step as given (`_SpecSegments.out_rows`); a dead row's stays
        unwritten. Only a speculating model has padded rows."""
        _prof = STEP_PROFILE.enabled
        _t0 = STEP_PROFILE.now() if _prof else 0.0
        orig = None
        if dead:
            if not self.spec_active:
                raise ValueError(f"dead rows {list(dead)} in a forward without MTP: only a "
                                 f"speculating model has padded rows")
            (token_ids, positions, slot_mapping), qsl, orig = _without_rows(
                (token_ids, positions, slot_mapping), qsl, dead)
        segs = [(int(qsl[i]), int(qsl[i + 1]), int(firsts[i])) for i in range(n_seqs)]
        _peak = dev.type == "cuda" and not getattr(self, "_ragged_peak_logged", False)
        if _peak:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            _base = torch.cuda.memory_allocated(dev)
        if self.spec_active:
            self._ragged_spec_rows(_Rows(token_ids, positions, slot_mapping, block_table),
                                   segs, out, spec or (None, None), compact, orig=orig)
        else:
            logits, rows = self.stack.prefill_ragged(
                token_ids, positions, self._win, block_table, slot_mapping, segs,
                comps=self._comps, trash_block=getattr(self, "_trash_block", None))
            if compact:
                out[:n_seqs] = logits.to(out.dtype)          # one row per segment, in order
            else:
                out[rows] = logits.to(out.dtype)
        if _peak:
            torch.cuda.synchronize(dev)
            self._ragged_peak_logged = True
            # the reserve check the first eager context row would make is made:
            # later steps may replay their context rows (`_forward_paged`)
            self._chunk_peak_logged = True
            peak = torch.cuda.max_memory_allocated(dev) - _base
            reserve = getattr(self, "_prefill_reserve", 0)
            (logger.warning if 0 < reserve < peak else logger.info)(
                "V4 first ragged step: %d rows in %d segments, transient peak %.2f GiB, "
                "prefill reserve %.2f GiB (%s)", int(token_ids.shape[0]), n_seqs,
                peak / 2**30, reserve / 2**30, _reserve_verdict(peak, reserve))
        if _prof:
            _ms = (STEP_PROFILE.now() - _t0) * 1e3
            STEP_PROFILE.record("v4_ragged", int(token_ids.shape[0]), _ms)
            STEP_PROFILE.record("v4_forward", n_seqs, _ms)
        return out

    # ---- the ragged MTP step: verify rows inside the one ragged forward

    def _ragged_spec_rows(self, rows: _Rows, segs, out, spec, short: bool = False,
                          orig=None) -> None:
        """One ragged forward of a speculating model, every result written to
        ``out``; ``spec = (spec_slots, spec_k)``. ``short``: ``out`` is
        ``[n_segments, vocab]`` and segment i's sampled row (its last) goes to row i
        (`_SpecSegments.last_rows`); else ``out`` is ``[T, vocab]`` by flat row, through
        ``orig`` when the forward left a padded row's dead position out
        (`_forward_ragged`, `_SpecSegments.out_rows`). The
        step's result, `take_spec_accept` and `take_spec_drafts` are what
        `_forward_paged` with `_pairs_into` gives for the same rows (to rounding;
        tests/test_v4_ragged_spec.py). The plan's items:

        1. the async shift carry (`_ragged_carry_in`): a verify row the host built at
           the lower bound may move up by one on the device, as `_decode_pairs` moves
           it; after the tail the step writes its own carry (`_carry_out`);
        2. drafts: each verify segment's draft row reads `_spec_draft`, on the
           device (`_fill_drafts`);
        3. compressor: the decode-region segments (1-token rows, verify rows) are
           fed the decode path's way, with the shadow (`RaggedDecodeRegion`);
        4-6. after the stack the decode-region rows take the head and M1a's accept
           decision (`_decode_region_tail`); prompts and later chunks head their
           last row (`_seed_segments`). Then ONE call of the MTP block runs over
           every row that needs a draft, decode rows and prompt and chunk rows
           together, and stores each sequence's next draft (`_mtp_one_pass`);
        7. the step's rows fit the mega MoE prefill buffer (`_check_mega_rows`)."""
        spec_slots, spec_k = spec
        kinds = _SpecSegments(segs, spec_k or [0] * len(segs), spec_slots, orig)
        self._check_mega_rows(int(rows.ids.shape[0]))
        bt = self._live_rows(rows.bt, rows.slots, segs)
        keys = self._spec_key(bt, spec_slots)
        carry = self._verify_carry(kinds.verify, rows.ids.device) if kinds.verify else None
        segs, rows = self._ragged_carry_in(carry, kinds, rows, bt)
        kinds.segs = segs
        rows = rows._replace(ids=self._fill_drafts(rows.ids, kinds, keys), bt=bt, keys=keys)
        stream, rg = self.stack.prefill_ragged(
            rows.ids, rows.positions, self._win, bt, rows.slots, segs, comps=self._comps,
            trash_block=getattr(self, "_trash_block", None), spec=self._region_spec(kinds, keys))
        parts = list(self._decode_region_tail(stream, rows, kinds, out, short) or ())
        if carry is not None:
            vi = _host_ints(kinds.verify, bt.device)
            self._carry_out(carry, bt.index_select(0, vi),
                            None if spec_slots is None else spec_slots[vi],
                            self._spec_last_accept[0])
        parts += list(self._seed_segments(stream, rows, kinds, out, short) or ())
        self._mtp_one_pass(stream, rows, parts, rg)

    def _ragged_carry_in(self, carry, kinds: _SpecSegments, rows: _Rows, bt):
        """``(segs, rows)`` of a ragged step after the async fix-up
        (`_shift_from_carry`, the function `_decode_pairs` uses). Unchanged without
        a carry, or with a write-only one (no row flagged: the host positions are
        exact).

        A flagged verify row was built on the host at the lower bound ``p``; on the
        device it starts at ``p`` or ``p + 1``, which the host does not know. The
        segment table takes the LATER start ``p + 1``, so every host size of the step
        (the window span, the entry count, the block check) is an upper bound.
        The device rows carry the true positions and slots: copies of
        ``rows.positions`` / ``rows.slots`` with the flagged rows moved.
        `RaggedStep` reads each segment's true first position from them
        (``first``), and no list it builds names the one spare element the upper
        bound adds.
        Prompt and later-chunk segments never move."""
        if carry is None or carry.rows is None:
            return kinds.segs, rows
        flags = _carry_flags(self._spec_carry, kinds.verify)
        flagged = {i for i, f in zip(kinds.verify, flags) if f}
        segs = [(lo, hi, p + 1) if i in flagged else (lo, hi, p)
                for i, (lo, hi, p) in enumerate(kinds.segs)]
        dev = rows.positions.device
        flat = _host_ints(kinds.group_rows(kinds.verify, 2), dev)
        vi = _host_ints(kinds.verify, bt.device)
        sv = None if kinds.spec_slots is None else kinds.spec_slots[vi]
        pos_g, sl_g = self._shift_from_carry(rows.positions[flat], rows.slots[flat],
                                             bt.index_select(0, vi), sv, carry.rows)
        positions = rows.positions.clone()
        positions[flat] = pos_g.to(positions.dtype)
        slots = rows.slots.clone()
        slots[flat] = sl_g.to(slots.dtype)
        return segs, rows._replace(positions=positions, slots=slots)

    def _region_spec(self, kinds: _SpecSegments, keys):
        """`prefill_ragged`'s ``spec``: the decode-region segments, their keys and
        their reject flags, read before the stack writes any (as `_decode_paged`
        reads them)."""
        kd = keys.index_select(0, _host_ints(kinds.decode, keys.device))
        return kinds.decode, kd, self._spec_reject[kd]

    def _check_mega_rows(self, n_rows: int) -> None:
        """A merged step runs its MoE on the mega prefill buffer (P). P holds the
        prefill budget plus the decode rows, doubled under MTP (`_setup_mega_ffn`);
        a step past it would be cut into several Mega MoE calls. Refuse instead."""
        ctx = self._mega_ctx
        if ctx is None:
            return
        cap = int(ctx.buffer_for("prefill").max_tokens)
        if n_rows > cap:
            raise ValueError(f"a ragged MTP step of {n_rows} token rows does not fit the mega "
                             f"MoE prefill buffer ({cap} rows)")

    def _live_rows(self, block_table, slot_mapping, segs):
        """The segments' block-table rows with a dummy segment's (first slot -1)
        steered to the trash block, as `_decode_paged` and `RaggedStep` do."""
        trash = getattr(self, "_trash_block", None)
        if trash is None:
            return block_table
        lo = _host_ints([lo for lo, _, _ in segs], slot_mapping.device)
        live = slot_mapping.index_select(0, lo) >= 0
        return torch.where(live.view(-1, 1), block_table, torch.full_like(block_table, trash))

    def _fill_drafts(self, token_ids, kinds: _SpecSegments, keys):
        """``token_ids`` with each verify segment's draft row set to its stored
        draft (`_spec_draft`), one device scatter on a copy; unchanged without
        verify segments. K = 1: the draft row is the segment's last."""
        if not kinds.verify:
            return token_ids
        dev = token_ids.device
        rows = _host_ints([kinds.segs[i][1] - 1 for i in kinds.verify], dev)
        seg = _host_ints(kinds.verify, keys.device)
        ids = token_ids.clone()
        ids[rows] = self._spec_draft[keys.index_select(0, seg)].to(ids.dtype)
        return ids

    def _decode_region_tail(self, stream, rows: _Rows, kinds: _SpecSegments, out,
                            short: bool = False) -> list:
        """The decode step's tail on the stream of the decode-region rows, up to the
        MTP block: the head and the accept decision, for the 1-token rows as
        `_decode_paged(groups=1)` runs them, then for the verify rows as the verify
        step does (``1 + K`` groups, group-major; `_head_accept`). Logits go to every
        one of their rows; with ``short``, to each segment's row of the short result,
        its last token's logits (the last group).

        Returns one `_MtpPart` per non-empty kind: the rows the MTP block runs on and
        the rows whose draft is kept. The step's one MTP pass (`_mtp_one_pass`) runs
        them with the prompt and chunk rows."""
        dev = stream.device
        parts = []
        for kind, idx, groups in (("plain", kinds.plain, 1), ("verify", kinds.verify, 1 + kinds.k)):
            if not idx:
                continue
            flat_rows = kinds.group_rows(idx, groups)
            flat = _host_ints(flat_rows, dev)
            sub = rows.pick(flat, _host_ints(idx, dev), groups)
            logits, a, keep = self._head_accept(stream.index_select(0, flat).unsqueeze(1),
                                                sub, groups)
            if short:
                at = _host_ints(kinds.last_rows(idx, True), dev)
                out[at] = logits[(groups - 1) * len(idx):].to(out.dtype)
            else:
                out[_host_ints(kinds.out_rows(flat_rows), dev)] = logits.to(out.dtype)
            if keep is None:                       # a 1-token row: every row drafts
                keep = torch.arange(len(flat_rows), device=dev)
            parts.append(_MtpPart(kind, flat_rows, [i for _ in range(groups) for i in idx],
                                  a, keep, sub.keys, groups))
        return parts

    def _seed_segments(self, stream, rows: _Rows, kinds: _SpecSegments, out,
                       short: bool = False) -> list:
        """Prompts and later chunks: the head on each one's last row; ``short``: the
        logits go to the segments' rows of the short result. Returns their share of
        the step's one MTP pass (`_mtp_one_pass`), one `_MtpPart` for all of them,
        which seeds each one's first draft as `_spec_seed` does.

        The MTP rows of a segment are the rows the split route runs the block on: a
        prompt (first position 0) every row, as `_mtp_prefill_from`; a later chunk the
        needed rows (`V4LayerStack._mtp_rows_to_run`) when the window may narrow,
        every row otherwise, as `_mtp_chunk`. Row t is fed the segment's token t + 1;
        the last row takes the head's argmax there, and it is the kept row."""
        if not kinds.seeded:
            return []
        dev = stream.device
        last_rows = kinds.last_rows(kinds.seeded, False)
        last = _host_ints(last_rows, dev)
        logits = self.stack._head(stream.index_select(0, last))                 # [n, V]
        at = (kinds.last_rows(kinds.seeded, True) if short else kinds.out_rows(last_rows))
        out[_host_ints(at, dev)] = logits.to(out.dtype)
        n = logits.float().argmax(-1)
        flat, segs, kept = [], [], []
        for i in kinds.seeded:
            lo, hi, p = kinds.segs[i]
            run = range(hi - lo)
            cut = None if p == 0 else self.stack._mtp_rows_to_run(self._win, p, hi - lo)
            if cut is not None:
                run = [*range(cut[0]), *range(cut[1], hi - lo)]
            flat += [lo + r for r in run]
            segs += [i] * len(run)
            kept.append(len(flat) - 1)
        # the token after each row: the next row's token; each segment's last row
        # takes the head's argmax (its index is clamped into the step, then replaced)
        nxt = rows.ids.index_select(0, _host_ints(
            [min(f + 1, int(rows.ids.shape[0]) - 1) for f in flat], dev)).to(torch.long)
        keep = _host_ints(kept, dev)
        nxt = nxt.index_copy(0, keep, n.to(torch.long))
        keys = rows.keys.index_select(0, _host_ints(kinds.seeded, rows.keys.device))
        return [_MtpPart("seeded", flat, segs, nxt, keep, keys, 1)]

    def _mtp_one_pass(self, stream, rows: _Rows, parts: list, rg) -> None:
        """THE STEP'S ONE MTP PASS: one `V4MTPBlock.decode_rows` call over every row
        of ``parts`` (`_decode_region_tail`, `_seed_segments`), so the MTP block's FFN
        runs once per ragged forward, whatever kinds of rows the step holds. No call
        when ``parts`` holds no row (a ragged forward always has a row that needs a
        draft; the parts are empty only when a test removes them).

        The rows are laid end to end, part after part. Each row carries its own
        block-table row, position, slot and window plan, so one call over rows of
        different sequences computes what one call per kind did: the window write
        precedes the attention, and no two rows of one call belong to two segments of
        one sequence. ``keep`` is every part's kept rows, offset into the
        concatenation. ``chunk_start`` is not passed: on this window-only layer it
        only switches off the side streams (`_check_keep`). The call runs under the
        decode step's MoE route (`decode_step_route`), as the decode rows' calls did;
        the prompt and chunk rows ran outside it before.

        The window plan runs graph-safe (a clamp, no device read). The bound it would
        read back is checked on host ints first, by the ragged step's own block check
        (``rg``, the `RaggedStep` of this forward: `RaggedStep.check_blocks`). That
        check already ran in the stack's first window layer, on the same segment table
        and block table, so this call answers from its cache. It covers every segment's
        last position ``p + (hi - lo) - 1``, so every position the plan reads has a
        block column and the clamp changes no value. In a sync step ``p`` is the row's
        true first position. In an async step a flagged verify row's ``p`` is the
        later start (`_ragged_carry_in`), and the device fix-up (`_shift_from_carry`)
        moves the row up by the accepted count less one, 0 or 1, so it ends at or
        below that start. That holds for K = 1 only: the carry-in adds 1, not K, and a
        verify row with K > 1 is refused (`_verify_spec_k`). It also relies on a
        request having at most one unfolded verify frame when its next row is planned.

        Afterwards each part's drafts go to the store (`_store_drafts`)."""
        parts = [p for p in parts if p.flat]
        if not parts:
            return
        from tnd.models.deepseek_v4_stacked_experts import decode_step_route
        rg.check_blocks(int(self._win.block_size))
        dev = stream.device
        flat = _host_ints([f for p in parts for f in p.flat], dev)
        bt = rows.bt.index_select(0, _host_ints([s for p in parts for s in p.segs],
                                                rows.bt.device))
        positions = rows.positions.index_select(0, flat)
        offs = np.cumsum([0] + [len(p.flat) for p in parts])
        keep = torch.cat([p.keep + int(o) for p, o in zip(parts, offs)])
        win = self._win
        ws, wv = win.plan_window(bt, positions, self.stack.mtp.attn.window_size,
                                 graph_safe=True)
        win_plan = (ws, wv, torch.where(wv, ws, torch.full_like(ws, -1)).to(torch.int32))
        # Mega MoE's prompt buffer P: on one GPU a ragged forward always holds a prompt or
        # a later chunk (`ragged_step_wanted`), its main layers run the prefill loop on P,
        # and in the overlap split it is the prefill half. Under the EP convoy a ragged
        # forward may hold only one-token admissions (`_lockstep_mtp_step`); there the
        # buffer is chosen by the group-agreed rows (`MegaFFNContext.buffer_for` reads
        # ``_ep_pad_rows``), never by this mark
        with decode_step_route(), prompt_side(self.stack.mtp.ffn):
            dl = self.stack.mtp.decode_rows(
                stream.index_select(0, flat).unsqueeze(1),
                torch.cat([p.next_ids.to(torch.long) for p in parts]),
                embed=self.stack.embed, lm_head=self.stack.lm_head,
                freqs_cis=self.stack.mtp_freqs(), window=win, block_table=bt,
                positions=positions, slots=rows.slots.index_select(0, flat),
                win_plan=win_plan, keep=keep)              # [kept rows, V]
        drafts = dl.float().argmax(-1)
        at = 0
        for p in parts:
            k = int(p.keep.shape[0])
            self._store_drafts(p.keys, drafts[at:at + k], p.groups)
            at += k

    def _lockstep_context_row(self, i, p, token_ids, slot_mapping, block_table, qsl,
                              out, T_pad, out_row: int | None = None) -> None:
        """One context row (chunk 2+, ``p > 0``) of a convoy step, as ONE forward
        at the step's pad: its CUDA graph when ``(bucket, T_pad)`` was captured
        (`_ChunkGraphs`, the replay exchanges what the eager forward would, so
        ranks may mix the two), else the prefill road (`prefill_paged` with
        ``start_pos``). Either way only the last row is headed (`last_only`): the
        sampler reads that row alone, and the full head of a 2,048-row chunk
        writes 0.53 GB of logits; the head follows every MoE layer, so the
        dispatches do not change. ``out_row``: where the row's logits go (the
        compact layout's ``i``); None = the row's last flat token."""
        lo, hi = int(qsl[i]), int(qsl[i + 1])
        dst = hi - 1 if out_row is None else int(out_row)
        _prof = STEP_PROFILE.enabled
        cg = self._chunk_graphs
        why = "no_bank"
        if cg is not None:
            C = cg.bucket_for(p, hi - lo)
            if C is None:
                why = lockstep_chunk_refusal(cg, hi - lo)
            elif not cg.has(C, T_pad):
                why = "pad_not_captured"
            elif not cg.covered(self, block_table[i], p):
                why = "not_covered"
            else:
                _t = STEP_PROFILE.now() if _prof else 0.0
                out[dst] = cg.run(self, C, token_ids[lo:hi], slot_mapping[lo:hi],
                                  block_table[i], p, pad=T_pad).to(out.dtype)
                if _prof:
                    STEP_PROFILE.record("v4_prefill_chunk_graph", hi - lo,
                                        (STEP_PROFILE.now() - _t) * 1e3)
                GRAPH_HITS.record("later_chunk", True, hi - lo)
                return
        # the convoy's chunk road kept no count until 2026-11-11: one run
        # ran 425 chunks eagerly for 1 replay and no log said why
        GRAPH_HITS.record("later_chunk", False, hi - lo, why)
        _t = STEP_PROFILE.now() if _prof else 0.0
        logits = self.stack.prefill_paged(
            token_ids[lo:hi].view(1, -1), self._win, block_table[i], slot_mapping[lo:hi],
            comps=self._comps, start_pos=p, last_only=True)
        out[dst] = logits[0].to(out.dtype)
        if _prof:
            STEP_PROFILE.record("v4_prefill_chunk", hi - lo, (STEP_PROFILE.now() - _t) * 1e3)

    def _context_rows_once(self, context_rows, token_ids, slot_mapping,
                           block_table, qsl, out, out_rows=None) -> None:
        """Run ``context_rows`` -- ``[(batch row, first position)]`` -- as ONE
        `V4LayerStack.prefill_context_paged` call and write each row's sampled
        logits into ``out``. The rows are contiguous in the flat token layout
        only per row, so they are gathered into one ``[T]`` run. Only each row's
        last position is headed (``last_only``), as on the per-row road: it is
        the row the runner samples. It lands at its last flat row, or at row i
        of a ``compact`` result."""
        dev = token_ids.device
        spans = [(int(qsl[i]), int(qsl[i + 1])) for i, _ in context_rows]
        flat = torch.cat([torch.arange(lo, hi, device=dev) for lo, hi in spans])
        rows_t = _host_ints([i for i, _ in context_rows], dev)
        logits = self.stack.prefill_context_paged(
            token_ids[flat], self._win, block_table[rows_t], slot_mapping[flat],
            [p for _, p in context_rows], [hi - lo for lo, hi in spans],
            comps=self._comps)
        if out_rows is None:
            out[flat] = logits.to(out.dtype)
            return
        # compact `out`: each row's last token only, at `out_rows`
        ends, n = [], 0
        for lo, hi in spans:
            n += hi - lo
            ends.append(n - 1)
        out[_host_ints(out_rows, dev)] = logits[_host_ints(ends, dev)].to(out.dtype)

    def _replay_context_row(self, cg, row, flat, step_tables):
        """Replay one later-chunk row's pieces in order (``row = (i, start,
        pieces)``, ``flat = (token_ids, slot_mapping, qsl)``, ``step_tables =
        (block_table, spec_slots or None)``); returns the last piece's logits
        ``[vocab]``.

        Under MTP every piece writes the MTP block's window K/V of its rows. A
        piece that is not the last is told the token after it (``nxt``, a 0-d
        device slice: no host read), so its last row is fed the real next token,
        as the eager row's is; the last piece feeds the head's argmax. Only the
        last piece's draft is stored (`_spec_seed`); an earlier piece's draft is
        one kept row of MTP work inside the replay and is dropped."""
        i, p, pieces = row
        token_ids, slot_mapping, qsl = flat
        block_table, spec_slots = step_tables
        lo, q, res = int(qsl[i]), p, None
        for j, (key, n) in enumerate(pieces):
            off = lo + (q - p)
            nxt = token_ids[off + n] if j + 1 < len(pieces) else None
            res = cg.run(self, key, token_ids[off:off + n], slot_mapping[off:off + n],
                         block_table[i], q, nxt=nxt)
            q += n
        if not isinstance(res, tuple):
            return res
        logits, draft = res
        self._spec_seed(block_table[i:i + 1], draft,
                        None if spec_slots is None else spec_slots[i:i + 1])
        return logits

    def _replay_prefill(self, pfg, shape, packed, step_tables):
        """One prefill-graph replay of a packed prompt group. ``shape = (Bb, Sb)``
        is the bucket; ``packed = (ids, slots, lengths, rows_t)`` holds the
        group's real rows (`_pack_prompts`) and their step-row indices;
        ``step_tables = (block_table, spec_slots or None)`` are the step's. Returns
        the logits ``[B, vocab]``. Under MTP the replay also returns each
        prompt's first draft; it is stored here, after the replay, under the
        group's own slots, as the eager prefill stores it."""
        Bb, Sb = shape
        ids, slots, lens_t, rows_t = packed
        block_table, spec_slots = step_tables
        bt = block_table[rows_t]
        res = pfg.run(self, Bb, Sb, ids, slots, bt, lens_t)
        if not isinstance(res, tuple):
            return res
        logits, draft = res
        self._spec_seed(bt, draft, None if spec_slots is None else spec_slots[rows_t])
        return logits

    def _clear_admitted_reject(self, block_table, spec_slots, region, mask) -> None:
        """Clear the reject flag of every row in the prefill region of the step
        (``region = (num_decodes, n_seqs)``), verify rows excepted (``mask``, host
        list or None), BEFORE any forward reads it.

        WHY. The flag is keyed by the request's slot, which the C++ scheduler
        reuses as soon as a request stops (`take_spec_slot_`, last in, first out).
        A request that ended on a rejected draft, or on an accepted draft the
        host cut (`mark_spec_rollback`), leaves the flag set. The scheduler
        labels every admitted row prefill, whatever its length
        (scheduler_core.cpp, Phase 2). An admitted row of ONE token (a prompt
        the prefix cache covers to its last token, or a resumed request) runs
        as a decode row, and its group 0 would load the previous owner's shadow
        into the new request's block (H1, tests/test_v4_mtp_reject_flag.py).

        WHAT ELSE IS IN THE REGION, and why clearing it is safe. A running
        request's row is labelled prefill when it has more than one token and
        no drafts: a later prompt chunk or a resume replay row. Neither can
        have a rollback pending. A flag is set only by a verify step, and the
        request then owes exactly one token, so its next row is one token or a
        verify row: both in the decode region, which this does not touch.
        THIS HOLDS FOR K = 1. Recheck it before K > 1.

        COST. In a served step verify rows sit before ``num_decodes``
        (batch_assembler.cpp, `reorder_rows`), so nothing in the region is
        masked and the rows are a slice: no host-to-device copy, no gather."""
        if not self.spec_active or self._spec_reject is None:
            return
        if region[1] <= region[0]:
            return
        bt, slots = _unmasked_rows(block_table, spec_slots, region, mask)
        with torch.inference_mode():
            self._spec_reject.index_fill_(0, self._spec_key(bt, slots).long(), 0)

    def mark_spec_rollback(self, spec_slots, drafts=None) -> None:
        """Set the reject flag of the request slots ``spec_slots`` (host ints or a
        tensor): their next row restores the compressors from the shadow, the
        state after the last committed token. The serve path calls it for a
        verify row whose accepted draft it did NOT commit (an EOS cut on a
        request that keeps running, H2): the device absorbed the draft row,
        the host re-feeds that position next step.

        ``drafts`` (one token per slot, or None): the draft for that next step.
        The step stored the MTP block's draft for the position after the pair
        it accepted, which is one position too far once the host keeps only the
        first token. The right draft is the token the main model emitted after
        the last committed one, which the step already computed. Without it
        the tokens stay correct and the next draft is usually rejected.

        Both host values reach the device through pinned memory with
        ``non_blocking=True`` (`_rollback_operand`). On the async serve loop this
        runs after the fold of step k-1's collect (`ServeLoop::mark_surviving_cuts_`),
        after step k was launched: a pageable copy would wait there for step k
        (plan-2026-11-15 §7 A6)."""
        if self._spec_reject is None:
            return
        keys = _rollback_operand(spec_slots, torch.long, self._spec_reject.device)
        if self._spec_slot_space:
            # the runner maps -1 to the trash slot on the host already
            # (`spec_slots_host`); kept for a direct caller, a negative index
            # would otherwise write another request's row
            keys = torch.where(keys < 0, torch.full_like(keys, self._spec_trash_slot), keys)
        # the store is made inside the runner's inference mode; this call comes
        # after the forward, from the serve path, outside it
        with torch.inference_mode():
            self._spec_reject.index_fill_(0, keys, 1)
            if drafts is not None:
                self._spec_draft.index_copy_(0, keys, _rollback_operand(
                    drafts, self._spec_draft.dtype, self._spec_draft.device))

    def _spec_seed(self, block_rows: torch.Tensor, draft: torch.Tensor,
                   spec_slots=None) -> None:
        """A prefill just produced each row's first draft: store it and clear the
        row's reject flag (nothing speculative has touched its arenas)."""
        b0 = self._spec_key(block_rows, spec_slots)
        self._spec_draft[b0] = draft.to(self._spec_draft.dtype)
        self._spec_reject.index_fill_(0, b0, 0)

    def _pairs_into(self, out, step, qsl, pairs, nv: int, max_seq_len: int, spec_slots,
                    compact: bool, t0, eager: bool = False, ep_tokens: int = 0):
        """`_forward_paged`'s last part under MTP: the step rows ``pairs`` (two
        positions each; the last ``nv`` verify, the ones before are padded rows)
        as one batch on the decode road, `_decode_step` with ``groups=2``, into
        ``out``. ``compact`` is the short layout (`sampled_rows_only`, one row
        per request), never the caller's compact: row i holds request i's
        sampled row (`_pick_decode_rows`). Else both positions sit at their flat
        rows.
        ``step``: the whole step's (token_ids, positions, slot_mapping,
        block_table). ``t0``: the step's first `_spec_mark`, None without
        TND_STEP_PROFILE (`_record_verify_step`). ``eager``: run the verify forward
        eagerly, no verify graph replayed or captured (`_decode_pairs`).
        ``ep_tokens``: the convoy's ``T_group``, passed by the MTP convoy step
        (`_lockstep_mtp_step`) for `_decode_pairs`' EP replay rule (E4)."""
        token_ids, positions, slot_mapping, block_table = step
        dev, B = token_ids.device, len(pairs)
        flat = _host_ints([int(qsl[i]) + j for i in pairs for j in (0, 1)], dev)
        rows = _host_ints(pairs, dev)
        t_v = _spec_mark() if t0 is not None else 0.0
        got = self._decode_step(
            token_ids[flat], positions[flat], slot_mapping[flat], block_table[rows],
            max_seq_len, spec_slots=None if spec_slots is None else spec_slots[rows],
            groups=2, carry=self._verify_carry(pairs, dev), eager=eager,
            ep_tokens=ep_tokens).to(out.dtype)
        self._keep_verify_tail(B, nv)
        if compact:
            out[rows] = _pick_decode_rows(got, B, nv, True)
        else:
            out[flat] = got
        self._note_verify_graph(B < len(qsl) - 1)
        if t0 is not None:
            _record_verify_step(t0, t_v, B, int(token_ids.shape[0]) - 2 * B,
                                bool(getattr(self, "_concurrent_prefill", False)))

    def _decode_only_width(self, T: int, num_decodes: int, num_prefills: int,
                           spec_verify_mask) -> int:
        """Tokens per row of a decode-only step, from host ints (no device read):
        1 when every row has one token; 2 under MTP when every row has two; 0 for
        any other step.

        WHY ``T == 2 * num_decodes`` MEANS EVERY ROW HAS TWO. The scheduler labels
        a row decode only when it has one token or carries drafts
        (`label_row`, `draft_slots`, csrc/core/scheduler_core.cpp); V4's MTP runs
        at K = 1 (`serve.py` and `llm.py` set it, `ModelDraftProposer` refuses any
        other K), so a decode row has 1 or 2 tokens. With pad mode on
        (`BatchAssembler::set_pad_decode_rows`) every decode row has 2: a verify
        row, or a padded row without a draft, the padded rows first."""
        if num_prefills != 0 or T <= 0:
            return 0
        if num_decodes == T:
            return 1
        return 2 if self.spec_active and T == 2 * num_decodes else 0

    def _verify_count(self, num_verify: int, spec_verify_mask) -> int:
        """The step's verify rows: ``num_verify`` when given, else the runner's host
        mask's sum. Never a device read."""
        if num_verify or spec_verify_mask is None:
            return int(num_verify)
        if self._host_verify_mask is None:
            raise ValueError("a verify mask came without num_verify and without the "
                             "runner's host mask; the caller must pass num_verify")
        return int(sum(_host_mask(spec_verify_mask, self._host_verify_mask)))

    def _verify_only_step(self, token_ids, positions, slot_mapping, block_table, B: int,
                          max_seq_len: int, spec_slots, compact: bool, nv: int):
        """A decode-only MTP step: B two-position rows, the last ``nv`` verify rows,
        the ones before padded rows, ``token_ids`` ``[2B]``
        interleaved per row, through the decode road as given (`_decode_step`
        with ``groups=2``). What `_pairs_into` does for such a step inside
        `_forward_paged`, without its gathers and its result copy:

        * the result: `_decode_pairs` returns the interleaved ``[2B, vocab]``,
          which IS the full layout; compact and `sampled_rows_only` are views of it
          when every row verifies (`_pick_decode_rows`). Its dtype is the head's,
          the dtype `forward` asks for, so no cast.
        * every row has two tokens by construction (`_decode_only_width`), so the
          per-row length check has nothing to check;
        * `_clear_admitted_reject` clears the rows from ``num_decodes`` on: none.
        * the carry, `_note_verify_graph` and the STEP_PROFILE records are the
          same as `_pairs_into`'s."""
        if int(block_table.shape[0]) != B:
            block_table = block_table[:B]                 # a view: rows past B are pads
            spec_slots = None if spec_slots is None else spec_slots[:B]
        _prof = STEP_PROFILE.enabled
        _t = _spec_mark() if _prof else 0.0
        logits = self._decode_step(token_ids, positions, slot_mapping, block_table, max_seq_len,
                                   spec_slots=spec_slots, groups=2,
                                   carry=self._verify_carry(slice(0, B), token_ids.device))
        self._keep_verify_tail(B, nv)
        self._note_verify_graph(False)
        if _prof:
            _record_verify_step(_t, _t, B, 0, bool(getattr(self, "_concurrent_prefill", False)))
        if compact or self.sampled_rows_only:
            return _pick_decode_rows(logits, B, nv, not compact)
        return logits

    def _note_verify_graph(self, other_rows: bool) -> None:
        """`_last_decode_graph` for a verify step, which the model runner's split
        reads as "the decode half replayed a graph" (`_forward_overlap`): the
        verify forward replayed one, and so did the other rows' forward when
        there were any. `_forward_paged` sets `_last_decode_graph` only when the
        step has 1-token rows (`_decode_rows`). In a step with prompt rows and
        rows of two positions but no 1-token row, nothing sets it in that step,
        so the value read here is the previous step's (as it was before
        2026-11-30)."""
        others_ok = (not other_rows) or bool(getattr(self, "_last_decode_graph", False))
        self._last_decode_graph = bool(getattr(self, "_last_verify_graph", False)) and others_ok

    # ---- the contract -------------------------------------------------------

    def forward(self, token_ids: torch.Tensor, positions: torch.Tensor,
                kv_cache=None, slot_mapping=None, block_table=None,
                seq_lens=None, query_start_loc=None, num_decodes: int = 0,
                num_prefills: int = 0, max_seq_len: int = 0, *,
                return_hidden_states: bool = False, skip_lm_head: bool = False,
                spec_verify_mask=None, num_verify: int = 0, spec_slots=None,
                window_plane_table=None, sample_indices=None):
        """One step over a flat batch, rows in the assembler's order: decode
        rows ``[0, num_decodes)``, then prefill rows.

        ``num_decodes`` MUST be the assembler's count when the model drafts
        (MTP). Rows from ``num_decodes`` on are taken for the prefill region,
        and their slots' reject flags are cleared before any forward reads them
        (`_clear_admitted_reject`). A caller that leaves the default 0 on a
        step with a running one-token row takes away that row's rollback.

        ``sample_indices`` (`takes_sample_indices`): the flat rows the runner
        samples, ``LogitRows.gather``. Given, the result is COMPACT: request i's
        rows only, in request order -- one row (its last, ``qsl[i+1] - 1``, where
        `csrc/core/batch_assembler.cpp` puts ``sample_indices``) or, for an MTP
        verify request, its two rows in their flat order. Without MTP rows of two
        positions in the step, the head runs on those rows only. With them,
        `_forward_paged` runs in the full ``[T, vocab]`` layout and this method
        then picks the caller's rows from it: an eager prompt runs the head over
        every one of its rows, so a 16,384-row prompt writes 16,384 x 129,280 x
        2 bytes = 3.95 GiB of bf16 head output on V4-Flash. The values of
        ``sample_indices`` are then read, not only counted: they must be the
        rows `LogitRows.gather` gives (a padded row's first position). No served
        V4 path passes ``sample_indices``: V4 has no `takes_sample_indices`.
        ``None``: ``[T, vocab]`` as before, where only the sampled
        rows of a multi-token request are guaranteed written.
        """
        if token_ids.dim() != 1:
            raise ValueError(
                f"ModelRunner passes a FLAT batch, token_ids [T]; got "
                f"{tuple(token_ids.shape)}")
        dev = token_ids.device
        dtype = self.stack.lm_head.weight.dtype
        T = token_ids.shape[0]
        compact = sample_indices is not None

        # PURE DECODE, NO HOST READ. Every sequence has one token, so the
        # runner's num_decodes IS the row count and query_start_loc is
        # arange(T + 1) by construction -- reading it back (`.tolist()`) is a
        # device->host sync that a CUDA graph capture forbids and that costs a
        # pipeline drain on every eager step besides.
        if slot_mapping is not None and block_table is not None:
            # What the prefill graphs' static block-table buffers are shaped
            # like. Recorded BEFORE the pure-decode return: the runner's decode
            # warmup is the first forward the server runs, and it is the one
            # `capture_prefill_graphs` follows (2026-09-24: recorded only on the
            # mixed path, the capture declined with "no forward has run yet").
            self._bt_like = (int(block_table.shape[1]), block_table.dtype)
        # The pure-decode shortcut is one forward. Under the EP convoy it is
        # only safe when no rank prefills: otherwise a decode-only rank at
        # T_group (no pad rows, so num_prefills == 0) must still run the
        # lockstep forwards in `_forward_paged` (tnd._ep_runner.group_prefills).
        # Under MTP a decode-only step whose rows all have two positions (verify
        # rows, padded rows) takes the same shortcut (`_decode_only_width`).
        from tnd._ep_runner import group_prefills
        width = self._decode_only_width(T, num_decodes, num_prefills, spec_verify_mask)
        if (slot_mapping is not None and block_table is not None and width
                and not (group_prefills(self._ep_plan) and self._ep_moes())):
            # Under MTP with pad mode every convoy round with a real row is prefill-class
            # (a pair counts as a prefill row), so a convoy step where no rank prefills and
            # this rank holds rows is a state the convoy cannot reach. Stop loudly, before
            # any exchange: every rank holds the same agreement, so every rank stops here.
            self._refuse_mtp_decode_round(T)
            # one row per request, two per verify request
            nv = self._verify_count(num_verify, spec_verify_mask) if width == 2 else 0
            B = int(num_decodes)
            if 0 < nv < B:           # padded rows first: the verify rows must be the last nv
                host = self._host_verify_mask
                if host is None and not getattr(spec_verify_mask, "is_cuda", False):
                    host = _host_mask(spec_verify_mask)
                if host is not None and not all(host[B - nv:B]):
                    raise ValueError(f"the {nv} verify rows are not the last of {B} decode rows")
            _check_sample_rows(sample_indices, B + nv)
            self._window(kv_cache, dev, dtype)
            self._take_plane_table(window_plane_table, block_table, slot_mapping)
            if width == 2:
                return self._verify_only_step(token_ids, positions, slot_mapping, block_table,
                                              int(num_decodes), max_seq_len, spec_slots,
                                              compact, nv)
            # TND_V4_DECODE_PROFILE (deepseek_v4_chunk_profile.py): GPU time of a
            # decode step by region. Off: one attribute check. Never a step that
            # would capture a selecting graph (captured lazily, on first use).
            if DECODE_PROFILE.armed and not self._decode_would_capture(
                    token_ids, max_seq_len, block_table):
                step = DECODE_PROFILE.decode_info(T, max_seq_len)
                if step is not None:
                    return DECODE_PROFILE.run(
                        lambda: self._decode_step(token_ids, positions, slot_mapping,
                                                  block_table, max_seq_len,
                                                  spec_slots=spec_slots),
                        step)
            return self._decode_step(token_ids, positions, slot_mapping,
                                     block_table, max_seq_len,
                                     spec_slots=spec_slots)

        host = self._host_rows
        if query_start_loc is None:
            qsl = [0, T]
        elif host is not None:
            qsl = host[0].tolist()
        else:
            qsl = query_start_loc.tolist()
        n_seqs = len(qsl) - 1

        # STATELESS PATH. When the runner gives a slot_mapping and a block
        # table, V4's window KV lives in a paged arena addressed exactly as the
        # runner addresses its own: slot = block_id * block_size + offset. That
        # removes the per-sequence Python state entirely, which is what the
        # server's calling pattern requires -- it interleaves warmup calls at
        # position 0 using live block ids, and any state keyed on those was
        # being wiped mid-generation.
        if slot_mapping is not None and block_table is not None:
            self._window(kv_cache, dev, dtype)
            self._take_plane_table(window_plane_table, block_table, slot_mapping)
            mask = (_host_mask(spec_verify_mask, getattr(self, "_host_verify_mask", None))
                    if self.spec_active else None)
            self._clear_admitted_reject(block_table, spec_slots,
                                        (int(num_decodes), n_seqs), mask)
            # The decode road's rows: the verify rows, after the decode region's
            # padded rows (two positions, no draft; `set_pad_decode_rows`).
            nd = int(num_decodes) if self.spec_active else 0
            dec = [i for i in range(n_seqs) if (mask is not None and mask[i])
                   or (i < nd and int(qsl[i + 1]) - int(qsl[i]) == 2)]
            nv = sum(1 for i in dec if mask[i]) if mask is not None else 0
            if not all(mask[i] for i in dec[len(dec) - nv:]):
                raise ValueError(f"the decode rows {dec} do not end in their {nv} verify rows")
            if (nd > len(dec) and self._ep_plan is not None and self._ep_moes()
                    and self._mtp_convoy_on()):
                # THE MTP CONVOY STEP TAKES PAIRS ONLY in its decode region. A decode row of
                # one token means the C++ assembler's pad mode is off while the model's
                # predicate says on: a server that skipped `tnd.serve`'s pad-mode wiring,
                # which `tnd.serve.mtp_pad_mode_refusal` stops at start on every rank. This
                # is the LAST GUARD and it stops THIS RANK ONLY: it keys on this rank's own
                # rows, so in a prompt-class round its peers enter `_lockstep_mtp_step`'s
                # exchanges and wait for it; the convoy then fails through its stall bound.
                raise RuntimeError(
                    f"EP lockstep: {nd - len(dec)} decode row(s) of one token reached the "
                    "MTP convoy step; it needs the assembler's pad mode "
                    "(set_pad_decode_rows), which tnd.serve turns on by "
                    "mtp_skips_load_decode_graphs")
            _check_verify_row_lengths(qsl, dec)
            _check_sample_rows(sample_indices, n_seqs + nv)
            # Every such step is one `_forward_paged`. Its rows of two positions run
            # last on the per-kind road (`_pairs_into`), or as segments of the one
            # ragged forward when the step goes ragged (`_ragged_spec_rows`). A
            # compact caller with such rows gets its rows picked from the full
            # layout (`LogitRows.gather`).
            full = compact and bool(dec)

            def run():
                return self._forward_paged(token_ids, positions, slot_mapping,
                                           block_table, qsl, n_seqs, dev, dtype,
                                           spec_slots=spec_slots, max_seq_len=max_seq_len,
                                           compact=compact, pairs=dec, nv=nv, full=full)
            out = None
            # TND_V4_CHUNK_PROFILE (deepseek_v4_chunk_profile.py): GPU time of
            # a context-chunk step by region. Off: one attribute check. Armed:
            # one host read of the rows' first positions per mixed step.
            if CHUNK_PROFILE.armed:
                lens = [int(qsl[i + 1]) - int(qsl[i]) for i in range(n_seqs)]
                firsts = positions[[int(qsl[i]) for i in range(n_seqs)]].tolist()
                step = CHUNK_PROFILE.step_info(lens, firsts)
                if step is not None:
                    out = CHUNK_PROFILE.run(run, step)
            if out is None:
                out = run()
            if self.state_planes:
                self._queue_state_faults()
            return out.index_select(0, sample_indices.to(out.device).long()) if full else out

        # The per-sequence token loop (no paged arenas from the runner): a test and
        # reference path, never served. It keeps [T, vocab] and narrows at the end.
        out = torch.empty(T, self.vocab_size, device=dev, dtype=dtype)
        for i in range(n_seqs):
            lo, hi = int(qsl[i]), int(qsl[i + 1])
            if hi <= lo:
                continue
            handle = int(block_table[i, 0]) if block_table is not None else i
            first_pos = int(positions[lo])
            # A sequence that begins at position 0 is NEW, whatever handle the
            # block manager reused. This is what makes handle reuse safe.
            # A V4PagedKVCache means the COMPRESSED entries are stored in
            # BlockManager's blocks, addressed through this sequence's row of the
            # block table. Anything else (or None) falls back to per-sequence
            # tensors, which is what the pre-integration path did.
            paged = kv_cache if _is_v4_paged(kv_cache) else None
            blocks = None
            if paged is not None and block_table is not None:
                row = block_table[i]
                blocks = row[row >= 0] if (row < 0).any() else row
            state = self._state_for(handle, fresh=(first_pos == 0), device=dev,
                                    dtype=dtype, paged_cache=paged,
                                    block_ids=blocks)
            ids = token_ids[lo:hi].view(1, -1)
            for t in range(hi - lo):
                pos = int(positions[lo + t])
                logits = self.stack.decode_step(ids[:, t:t + 1], state, pos)
                out[lo + t] = logits[0, -1]
        if compact:
            out = out.index_select(0, sample_indices.to(out.device).long())
        if return_hidden_states:
            return out, None
        return out



def _pack_prompts(token_ids, slot_mapping, qsl, rows):
    """The prompts ``rows`` (step rows, flat ranges in ``qsl``) padded to the
    longest, ``[len(rows), S]``: token 0 and slot -1 (the window's trash slot)
    past each prompt's end, so a pad token never lands in a live slot."""
    S = max(int(qsl[i + 1]) - int(qsl[i]) for i in rows)
    ids = token_ids.new_zeros((len(rows), S))
    slots = slot_mapping.new_full((len(rows), S), -1)
    for b, i in enumerate(rows):
        lo, hi = int(qsl[i]), int(qsl[i + 1])
        ids[b, :hi - lo] = token_ids[lo:hi]
        slots[b, :hi - lo] = slot_mapping[lo:hi]
    return ids, slots


def _fi_family(family, device):
    """`v4_fi_sparse_decode.capture_family` (a no-op context for None)."""
    if family is None:
        return contextlib.nullcontext()
    from tnd.kernels.v4_fi_sparse_decode import capture_family
    return capture_family(family, device)


def _prompt_side_family(model):
    """The FlashInfer sparse-decode workspace set a prompt-side graph family
    records with: the prefill graphs and the chunk graphs. Under MTP their MTP
    block runs its decode step, which takes that kernel, and they replay on the
    side stream of a mixed step beside the decode side's graphs: their own set
    (`v4_fi_sparse_decode.PREFILL_SIDE`). The two families replay one after the
    other on the same side, so they share it. Without MTP they make no
    decode-attention call and need no set."""
    from tnd.kernels.v4_fi_sparse_decode import PREFILL_SIDE
    return PREFILL_SIDE if model.spec_active else None


def _p_select_graphs(buckets) -> "_SelectGraphs":
    """The P-bound selecting family: the prefill side of a mixed step replays it
    on the side stream while the decode side's graphs replay on the main stream,
    so its FlashInfer decode calls take their own workspace set."""
    from tnd.kernels.v4_fi_sparse_decode import PREFILL_SIDE
    # family "select_p": its own graph pool (`tnd.graph_pool`), as on pre-develop
    g = _SelectGraphs(buckets, family="select_p")
    g.fi_family = PREFILL_SIDE
    return g


class _PrefillGraphs:
    """CUDA graphs of `V4LayerStack.prefill_paged(last_only=True)`, one per
    ``(B, S)`` of `graph_shapes`.

    Static inputs per bucket: ``ids [B, S]``, ``slots [B, S]`` (-1 = the
    window's trash slot), ``bt [B, cols]`` (the trash block for a dummy row),
    ``lens [B]`` (0 for a dummy row); static output ``logits [B, vocab]`` --
    each prompt's last real position only. Under MTP the graph also runs the
    MTP block over the prompts and keeps a second static output, ``draft
    [B]``, each prompt's first draft (the MTP prefill graphs,
    phase B); the draft store is written after the replay, outside the graph.
    A dummy row is a pad-only row of the ragged-batch contract: its window
    writes land in the trash slot, its compressed entries and open-window
    seeds in the trash block, its queries are masked out of every index list,
    and the head's row (and draft) for it is never read. Captured into the
    process's shared graph pool (`tnd.graph_pool`):
    under `TND_OVERLAP_MODE=1` the prefill half (side stream) waits for the
    decode half before it replays (`V4ForCausalLM._replay_alone`), so this
    family never replays beside a decode graph, and its output is copied into
    the step's logits before the next replay. Two graphs that share a pool and
    DO replay at the same time alias their intermediates: with
    ``TND_OVERLAP_DECODE_FIRST=0`` nothing orders the halves, and the prefill
    side gets a pool of its own (`graph_pool.group_of`).

    The warmups and the capture run under `captured_route()` so the MoE takes
    the route the capture will take (FlashInfer's fused kernel where present),
    and its JIT/autotune happen in the warmups, never inside the capture.
    """

    def __init__(self, shapes, cols: int, bt_dtype, lockstep_shapes=()):
        self.shapes = list(shapes)                          # (B, S): the non-convoy arm
        self.lockstep_shapes = list(lockstep_shapes)        # (1, S, T_pad): the convoy arm
        self.lockstep_s = sorted({int(s_) for _, s_, _ in self.lockstep_shapes})
        self.cols = int(cols)
        self.bt_dtype = bt_dtype
        # keys are (B, S, pad): pad None for the non-convoy arm, T_pad for the
        # convoy arm (`V4MoE._ep_pad_rows` baked into the capture)
        self._graphs: dict[tuple, torch.cuda.CUDAGraph] = {}
        self._buf: dict[tuple, dict] = {}
        self._pool = None
        # ONE capture stream for every bucket. The caching allocator hands a
        # freed block only to allocations on the stream that freed it, so a
        # fresh stream per capture let no graph reuse the previous graph's
        # intermediates: measured 2026-09-24, +2.98 GiB per 4,096-token bucket,
        # 45 GiB for the 34 -- against a ~3 GiB working set.
        self._stream = None
        self.replays = 0

    def _alloc(self, model, Bb: int, Sb: int, dev):
        return {
            "ids": torch.zeros((Bb, Sb), dtype=torch.long, device=dev),
            "slots": torch.full((Bb, Sb), -1, dtype=torch.long, device=dev),
            "bt": torch.full((Bb, self.cols), int(model._trash_block), dtype=self.bt_dtype,
                             device=dev),
            "lens": torch.zeros(Bb, dtype=torch.long, device=dev),
        }

    @staticmethod
    def _run(model, buf):
        """The captured call. Under MTP (`spec_active`) it carries the MTP block
        and returns ``(logits, draft)``; otherwise the logits alone, as before."""
        mtp = {"with_mtp": True} if model.spec_active else {}
        return model.stack.prefill_paged(buf["ids"], model._win, buf["bt"], buf["slots"],
                                         comps=model._comps, lengths=buf["lens"], last_only=True,
                                         **mtp)

    @staticmethod
    def _keep_outputs(buf, out) -> None:
        """Store `_run`'s result as the bucket's static outputs: ``logits``, and
        ``draft`` ``[B]`` under MTP (the first draft of each prompt)."""
        if isinstance(out, tuple):
            buf["logits"], buf["draft"] = out
        else:
            buf["logits"] = out

    def has(self, key) -> bool:
        return key in self._graphs

    @staticmethod
    def fi_family(model):
        """The FlashInfer sparse-decode workspace set this family records with
        (`_prompt_side_family`)."""
        return _prompt_side_family(model)

    def _capture(self, model, Bb: int, Sb: int, dev, pad=None) -> None:
        from tnd.models.deepseek_v4_stacked_experts import captured_route
        buf = self._alloc(model, Bb, Sb, dev)
        if pad is None:
            _price_ids(buf["ids"], model)       # realistic routing for `measure`
        if self._pool is None:
            # the process's shared pool and capture stream (`tnd.graph_pool`), or
            # a pool of this family's own
            shared = shared_pool("prefill")
            if shared is not None:
                self._pool, self._stream = shared
            else:
                self._pool = torch.cuda.graph_pool_handle()
        if self._stream is None:
            # the family's own stream, the same one every capture round (`stable_stream`)
            self._stream = stable_stream("capture:prefill_graphs", dev)
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream(dev))
        # `_pad_rows`: the convoy arm's warmups and recording dispatch with
        # M = pad * top_k, the value the replay will carry on every rank
        with _pad_rows(model, pad), captured_route(), torch.cuda.stream(stream):
            for _ in range(2):                      # dummies only: every write lands in the trash
                self._run(model, buf)
        torch.cuda.current_stream(dev).wait_stream(stream)
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with _pad_rows(model, pad), captured_route(), _fi_family(self.fi_family(model), dev),                 graph_capture(g, pool=self._pool, stream=stream):
            self._keep_outputs(buf, self._run(model, buf))
        self._graphs[(Bb, Sb, pad)] = g
        self._buf[(Bb, Sb, pad)] = buf

    def capture_all(self, model) -> None:
        dev = model.stack.lm_head.weight.device
        t0 = time.perf_counter()
        dropped = []
        for Bb, Sb in list(self.shapes):            # largest padded batch first
            # A shape that does not fit is DROPPED, not fatal: the family sizes
            # itself from the prefill budget (`prefill_graph_s_buckets`), so the
            # largest shape can be one the device cannot hold while every smaller
            # one is fine. `capture_chunk_graph_set` has made the same choice for
            # the chunk family since 2026-10-13; before this, one OOM here aborted
            # the load and the server never started.
            #
            # Since 2026-11-17 ANY failure drops that shape only (a capture-unsafe
            # op as well as an out-of-memory): before, every other exception left
            # this loop, `capture_prefill_graphs` returned before the chunk family
            # was built, and both families ran eager. `graph_capture` ends the
            # allocator's recording on a failure, so the shared pool takes the next
            # shape without a new handle (the planner's load-time captures).
            try:
                self._capture(model, Bb, Sb, dev)
            except Exception as e:                  # noqa: BLE001 -- one shape
                from tnd import graph_family
                dropped.append((Bb, Sb, graph_family._short(e), _is_out_of_memory(e)))
                self.shapes = [t for t in self.shapes if t != (Bb, Sb)]
                if graph_family._POOL_STILL_RECORDING in str(e):
                    if not graph_family.POISON:
                        graph_family.POISON.append(f"V4 prefill ({Bb}, {Sb}): {graph_family._short(e)}")
                    break
                del e
                torch.cuda.empty_cache()
        if dropped:
            logger.warning(
                "V4 prefill graphs: %d of %d shapes dropped at capture: %s. Prompts that needed "
                "them run eager or take a larger shape.%s",
                len(dropped), len(dropped) + len(self.shapes),
                ", ".join(f"({b}, {s_}): {why}" for b, s_, why, _ in dropped),
                (" Out of memory: raise TND_V4_PREFILL_GRAPH_RESERVE_GB (now %.1f GiB) or lower "
                 "TND_MAX_PREFILL_TOKENS (now %d)." % (prefill_graph_reserve_gb(),
                                                        prefill_graph_budget()))
                if any(oom for *_, oom in dropped) else "")
        for Bb, Sb, pad in self.lockstep_shapes:    # largest T_pad first
            self._capture(model, Bb, Sb, dev, pad=pad)
        # The warmups ran eagerly on the capture stream; the caching allocator
        # keeps their segments for that stream. Only the graph pool needs to stay.
        _zero_select_faults(model)
        torch.cuda.empty_cache()
        if self.shapes:
            # The coupling, said out loud (P4 of
            # the V4 prefill graph follows the budget). v111 raised the
            # prefill budget on 2026-10-14 and this family did not follow for
            # eleven days; nothing in any log said so. A prompt longer than
            # `s_max` is recorded eager with reason `long_prompt`.
            budget = prefill_graph_budget()
            s_max = max(s_ for _, s_ in self.shapes)
            logger.info("V4 prefill graphs: %d buckets captured in %.1f s -- (B, S) up to %s "
                        "tokens, longest S %d vs prefill budget %d, step-token gate %d, "
                        "reserve %.1f GiB, block table [%d] %s",
                        len(self.shapes), time.perf_counter() - t0,
                        max(b * s_ for b, s_ in self.shapes), s_max, budget,
                        prefill_graph_max_step_tokens(), prefill_graph_reserve_gb(),
                        self.cols, self.bt_dtype)
            if s_max < budget:
                logger.warning(
                    "V4 prefill graphs cover S up to %d but the per-step prefill budget is "
                    "%d: every first chunk longer than %d runs EAGER (GRAPH_HITS "
                    "first_chunk eager_why=long_prompt), and one eager row sends the whole "
                    "step down the ragged road. Unset TND_V4_PREFILL_GRAPH_S_BUCKETS to let "
                    "the family follow the budget.", s_max, budget, s_max)
        if self.lockstep_shapes:
            logger.info("V4 prefill graphs under the EP convoy: %d (1, S, T_pad) graphs captured "
                        "in %.1f s -- T_pad up to %d, block table [%d] %s",
                        len(self.lockstep_shapes), time.perf_counter() - t0,
                        max(t for _, _, t in self.lockstep_shapes), self.cols, self.bt_dtype)

    def run(self, model, Bb: int, Sb: int, ids, slots, bt, lens, pad=None):
        """Replay the ``(Bb, Sb, pad)`` graph for ``B <= Bb`` real rows padded to
        ``S <= Sb``; returns their last-position logits ``[B, vocab]``, and
        under MTP ``(logits, draft [B])``. The caller stores the draft
        (`V4ForCausalLM._spec_seed`); the graph takes no draft-store slot."""
        buf = self._buf[(Bb, Sb, pad)]
        B, S = ids.shape
        buf["ids"].zero_()
        buf["ids"][:B, :S].copy_(ids)
        buf["slots"].fill_(-1)
        buf["slots"][:B, :S].copy_(slots)
        buf["bt"].fill_(int(model._trash_block))
        buf["bt"][:B].copy_(bt)
        buf["lens"].zero_()
        buf["lens"][:B].copy_(lens)
        self._replay(model, (Bb, Sb, pad))
        self.replays += 1
        if "draft" in buf:
            return buf["logits"][:B], buf["draft"][:B]
        return buf["logits"][:B]

    def _replay(self, model, key) -> None:
        """One graph launch. The CPU tests override this with an eager run of
        the same static buffers, which is what proves the packing."""
        self._graphs[key].replay()
        _LEDGER.replayed()      # one forward's exchanges, all at once


class _ChunkGraphs:
    """CUDA graphs of chunk 2+ of a chunked prefill on the prefill road
    (`V4LayerStack.prefill_paged(p_dev=..., ctx_bucket=...)`), one per context
    bucket (the V4 chunk graphs).

    WHY. A 2,048-token chunk 2+ ran eagerly: ~13,700 kernel launches from
    Python, ~390 ms of CPU against ~210 ms of GPU work (B300, 2026-10-12), so
    the CPU set the pace. One replay is one launch.

    WHAT IS REPLAYED. A chunk of exactly ``rows`` tokens (the per-step prefill
    budget) whose start is block-aligned and at least the sliding window,
    ending inside a bucket. That is every chunk 2+ of a prompt the scheduler
    reads alone, and the first ``rows``-token chunk after a prefix-cache hit
    (the hit ends on a block, so at 128 or 256 tokens and up). Until
    2026-10-14 the start had to be at least ``rows`` (2,048), so that first
    chunk ran eagerly (V4 step-level fixes, P1c). A shorter
    tail stays eager. The window bound is the capture form's own precondition:
    its window table holds the ``window - 1`` positions before the chunk
    (`V4Attention._chunk_attend`), and a start under the window would put
    positions below 0 in it. The start is a 0-d device buffer, every
    table is ``bucket // ratio`` wide, and the capture runs at the
    representative start ``bucket - rows`` -- any start replays it
    (`tests/test_v4_chunk_graph_mode.py`).

    MID-BLOCK STARTS (``any_start``). A chunk that starts mid-block (an earlier
    step gave the prompt only part of its budget) replays too when
    every compressor arena the chunk feeds took the fused feed at capture
    (`any_start_ok`: ``TND_V4_FEED_FUSED=1`` and `feed_fused_ok` per arena). That
    kernel reads the start from the device. The torch feed of the capture form
    (`V4PagedCompressor.feed_chunk` with ``p_dev``) assumes a block-aligned start
    and checks only the representative one, so a mid-block replay through it
    would write wrong arenas without an error. Without the fused feed the start
    stays block-aligned.

    Static inputs: ``ids [1, rows]``, ``slots [rows]``, ``bt [cols]`` (trash
    block past the sequence), ``p`` (0-d). Output: the last row's logits, copied
    into the step's logits before any other replay. Pool and capture stream as
    `_PrefillGraphs`: the process's shared ones (`tnd.graph_pool`), or one pool
    for every size when sharing is off. Warmups and capture write only the trash
    block.
    """

    def __init__(self, rows: int, buckets, cols: int, bt_dtype, block_size: int,
                 window: int | None = None, pads=(None,)):
        """``window``: the model's sliding window in tokens, the lowest start a
        replay accepts. None keeps the bound at ``rows``, which is at least the
        window on every V4 shape (2,048 against 128 on V4-Flash).

        ``pads``: the lockstep pad targets each bucket is also captured at. Off
        expert parallelism it is ``(None,)``: one graph per bucket, the MoE
        dispatching the chunk's own rows. Under the EP convoy every forward of
        a prefilling step exchanges at the step's T_pad (`ep_pad_target`), so a
        replay must carry that same bound on every rank: a 2,048-row chunk
        lands in T_pad 2,048 (no decode rows anywhere) or the next grid value
        (2,176 on V4-Flash). A graph is keyed ``(C, pad)`` then."""
        self.pads = tuple(pads)
        self.rows = int(rows)
        self.cols = int(cols)
        self.bt_dtype = bt_dtype
        self.bs = int(block_size)
        self.min_start = self.rows if window is None else int(window)
        self.buckets = [int(c) for c in buckets
                        if c % self.bs == 0 and c >= 2 * self.rows and c <= self.cols * self.bs]
        self._graphs: dict = {}
        self._buf: dict = {}
        self._pool = None
        self._stream = None
        self.replays = 0
        self.any_start = False                  # set by `capture_all` (`any_start_ok`)
        # PADDED REPLAYS (graphs-match-work step 4): a chunk of n <= rows tokens
        # replays this size's graph with rows n.. as pads (slot -1, never fed to a
        # compressor: the fused feed reads the real count `n` from the device).
        # Needs the fused feed on every arena (`any_start`) and no EP pad.
        self.padded = False
        # Prices per context bucket, measured at capture (`_price_key`): one replay
        # of the graph, and one eager forward of the same rows on the chunk road at
        # the same start -- the graph planner's load-time seeds (`_ChunkGraphSet.register`).
        self.price_at: dict = {}
        self.eager_at: dict = {}
        self.obs_g: dict = {}                   # bucket -> [(rows, real rows, ms)] graph replays
        self.obs_e: dict = {}                   # bucket -> [(rows, ms)] eager forwards
        self.capture_ms: dict = {}              # bucket -> ms of its capture (warm-ups + recording)
        self.warm_ms: dict = {}                 # bucket -> the warm-up share of capture_ms
        # the RoPE tables' length: a padded replay's pad positions must stay
        # inside them (`capture_all`; unbounded until then)
        self.rope_len = 1 << 62

    @staticmethod
    def key(C: int, pad=None):
        """The bank key: the bucket alone off EP, ``(bucket, T_pad)`` under it."""
        return int(C) if pad is None else (int(C), int(pad))

    def has(self, C: int, pad=None) -> bool:
        return self.key(C, pad) in self._graphs

    def bucket_for(self, p: int, s: int):
        """The bucket a chunk ``[p, p + s)`` replays in, or None (stay eager). A
        chunk shorter than ``rows`` replays padded when `padded`; its bucket must
        hold the padded end ``p + rows``."""
        if p <= 0 or p < self.min_start or s <= 0 or s > self.rows:
            return None
        if s < self.rows and not self.padded:
            return None
        if p % self.bs and not self.any_start:
            return None
        if p + self.rows > self.rope_len:
            return None
        return _bucket_up(p + self.rows, self.buckets)

    @staticmethod
    def any_start_ok(model) -> bool:
        """True when the captured chunk feeds every compressor arena through the
        fused feed (`kernels/v4_compress_prefill.compressor_feed`), which reads
        the start from the device, so a replay may start mid-block. The same test
        `V4Attention._feed_context` makes per arena: ``TND_V4_FEED_FUSED=1`` and
        `feed_fused_ok` for the attention's arena and, on a CSA layer, the
        indexer lane. An arena that is not bound yet answers False."""
        from tnd.kernels import v4_compress_prefill as _cp
        if not _cp.feed_fused_on():
            return False
        stack = model.stack
        w = stack.lm_head.weight
        probe = torch.empty(0, device=w.device, dtype=w.dtype)   # kv's device and dtype
        for li, blk in enumerate(stack.blocks):
            r = stack.ratios[li]
            attn = blk.attn
            if not r or attn.compressor is None:
                continue
            comp = model._comps.get(r) if model._comps else None
            if comp is None or not _cp.feed_fused_ok(comp, attn.compressor, probe, w.dtype):
                return False
            if attn.indexer is not None:
                lane = stack._icomp(model._comps, r)
                if (lane is None
                        or not _cp.feed_fused_ok(lane, attn.indexer.compressor,
                                                 probe, w.dtype)):
                    return False
        return True

    def covered(self, model, bt_row, p: int) -> bool:
        """The indexer keys of every block before ``p`` are persisted -- what the
        eager road's refusal checks per chunk, checked here once on the host
        because the replay cannot. A sequence whose prefix was written without
        the indexer path runs eager and gets the eager road's error."""
        n_blk = p // self.bs
        for r in sorted({int(r) for r in model.stack.ratios if r}):
            lane = model.stack._icomp(model._comps, r)
            if lane is not None and not bool(lane.keyed(bt_row.view(-1)[:n_blk]).all()):
                return False
        return True

    def _alloc(self, model, dev):
        buf = {
            "ids": torch.zeros((1, self.rows), dtype=torch.long, device=dev),
            "slots": torch.full((self.rows,), -1, dtype=torch.long, device=dev),
            "bt": torch.full((self.cols,), int(model._trash_block), dtype=self.bt_dtype,
                             device=dev),
            "p": torch.zeros((), dtype=torch.long, device=dev),
            "n": torch.full((), self.rows, dtype=torch.long, device=dev),
        }
        if model.spec_active:
            # the token after the chunk's last real row when the caller knows it
            # (a piece of a longer row), -1 for the head's argmax
            buf["next"] = torch.full((), -1, dtype=torch.long, device=dev)
        return buf

    def _run(self, model, buf, C: int):
        """The recorded call. Under MTP (`spec_active`) it carries the MTP block
        and returns ``(logits, draft)``; otherwise the logits alone, as before."""
        mtp = {"with_mtp": True, "mtp_next": buf["next"]} if "next" in buf else {}
        return model.stack.prefill_paged(buf["ids"], model._win, buf["bt"], buf["slots"],
                                         comps=model._comps, start_pos=C - self.rows,
                                         p_dev=buf["p"], ctx_bucket=C,
                                         n_dev=buf["n"] if self.padded else None, **mtp)

    def _capture(self, model, C: int, dev, pad=None, warm: int = 0,
                 eager_prices: bool = True) -> None:
        """Capture the ``C`` graph (``(C, pad)`` under the convoy). ``warm`` 1: the
        kernels are warm from this set's other recordings (a capture the graph
        planner asks for while serving), so one warm-up instead of two;
        ``eager_prices`` False skips the eager price points (only the load seeds the
        planner's eager line)."""
        from tnd.models.deepseek_v4_stacked_experts import captured_route
        t_cap = time.perf_counter()
        buf = self._alloc(model, dev)
        # The warmups run at a real chunk start. The bucket's last start (C - rows) is the
        # widest, but a bucket may reach past the RoPE tables (a model served with a
        # max_seq_len below its block table's reach): positions there would index them
        # out of bounds -- a device-side assert that poisons the context. Warm up at the
        # last start whose rows the tables still cover; replay reads `p` at run time.
        # (247699c7 on perf/v4-mix1-on-develop, ported to this capture.)
        rope = min(model.stack._rope_plain.shape[0], model.stack._rope_compressed.shape[0])
        buf["p"].fill_(max(0, min(C, rope) - self.rows))
        if pad is None:
            _price_ids(buf["ids"], model)       # realistic routing for the prices
        if self._pool is None:
            # normally set by `capture_chunk_graph_set`; a bare instance off the
            # convoy takes the process's shared pool too
            shared = shared_pool("chunk") if self.pads == (None,) else None
            if shared is not None:
                self._pool, self._stream = shared
            else:
                self._pool = torch.cuda.graph_pool_handle()
        if self._stream is None:
            self._stream = stable_stream("capture:chunk", dev)   # `stable_stream`
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream(dev))
        # `_pad_rows`: under the convoy the warmups and the recording exchange at
        # `pad`, the bound every rank's forward of that step carries
        with _pad_rows(model, pad), captured_route(), torch.cuda.stream(stream):
            for _ in range(1 if warm else 2):       # trash block only
                self._run(model, buf, C)
        torch.cuda.current_stream(dev).wait_stream(stream)
        torch.cuda.synchronize(dev)
        t_rec = time.perf_counter()
        g = torch.cuda.CUDAGraph()
        with _pad_rows(model, pad), captured_route(), _fi_family(_prompt_side_family(model), dev),                 graph_capture(g, pool=self._pool, stream=stream):
            _PrefillGraphs._keep_outputs(buf, self._run(model, buf, C))
        self._graphs[self.key(C, pad)] = g
        self._buf[self.key(C, pad)] = buf
        if pad is None:
            self.capture_ms[C] = (time.perf_counter() - t_cap) * 1e3
            self.warm_ms[C] = (t_rec - t_cap) * 1e3
        if pad is None and torch.cuda.is_available() and buf["ids"].is_cuda:
            self._price_key(model, C, buf, g, eager=eager_prices)

    def _price_key(self, model, C: int, buf, g, eager: bool = True) -> None:
        """The cost-model points of the key ``C``, measured once at load with the
        capture's own buffers (every slot -1, the trash block: nothing live is
        written, as in the warm-ups):

        * graph replays with ``n`` REAL rows of ``rows`` -- token ids spread over the
          vocabulary for the real rows (a real prefill row routes to its own
          experts), 0 for the pad rows, the compressor fed ``n`` rows -- at
          ``n = rows`` and ``n = rows // 2``: ``obs_g[C]`` gets ``(rows, n, ms)``;
        * eager forwards of ``n`` rows at the same start on the chunk road the step
          would otherwise take (`prefill_paged`, ``start_pos``, launches from
          Python) at the same two ``n``: ``obs_e[C]`` gets ``(n, ms)``.

        The graph planner's chunk family of bucket ``C`` is seeded with them
        (`_ChunkGraphSet.register`). ``price_at[C]`` stays the all-real replay."""
        from tnd.graph_fit import time_replays
        p0 = int(buf["p"])
        ns = sorted({self.rows, max(1, self.rows // 2)}, reverse=True)
        ids_all = buf["ids"].clone()
        self.obs_g.setdefault(C, [])
        self.obs_e.setdefault(C, [])
        try:
            for n in ns:
                buf["ids"].copy_(ids_all)
                buf["ids"][0, n:].zero_()
                buf["n"].fill_(n)
                ms = time_replays(g.replay, reps=2, gpu=True)
                self.obs_g[C].append((self.rows, n, ms))
                if n == self.rows:
                    self.price_at[C] = ms
            def eager_points():
                pts = []
                for n in ns:
                    try:
                        ms = time_replays(
                            lambda: model.stack.prefill_paged(
                                ids_all[:, :n], model._win, buf["bt"], buf["slots"][:n],
                                comps=model._comps, start_pos=p0, last_only=True,
                                with_mtp=model.spec_active), reps=2)
                    except Exception as e:  # noqa: BLE001 -- no eager point at this n
                        logger.info("V4 chunk graphs: no eager price for %d rows at bucket %d "
                                    "(%s)", n, C, e)
                        break
                    pts.append((n, ms))
                return pts
            # kept in the startup cache (`tnd.startup_cache`): a later start of this
            # server prices the eager road from the entry instead of running its forwards
            pts = _cached_prices(model, "v4_chunk_eager_prices",
                                 {"rows": int(self.rows), "C": int(C), "ns": ns, "start": p0,
                                  "bt": [list(buf["bt"].shape), str(buf["bt"].dtype)]},
                                 eager_points) if eager else []
            for n, ms in pts:
                self.obs_e[C].append((n, ms))
                if n == self.rows:
                    self.eager_at[C] = ms
        finally:
            buf["ids"].copy_(ids_all)
            buf["n"].fill_(self.rows)

    def capture_all(self, model) -> list[int]:
        """Capture every bucket, largest first; returns the buckets an
        out-of-memory dropped (off the convoy only, see below)."""
        dev = model.stack.lm_head.weight.device
        t0 = time.perf_counter()
        self.prepare(model)
        # largest first; under EP every rank captures the same keys in the same
        # order, so the warmups' exchanges meet
        dropped: list[int] = []
        for C in sorted(self.buckets, reverse=True):
            for pad in self.pads:
                try:
                    self._capture(model, C, dev, pad=pad)
                except Exception as e:  # noqa: BLE001 -- only an out-of-memory off the convoy
                    if self.pads != (None,) or not _is_out_of_memory(e):
                        raise
                    # Off the convoy one bucket that does not fit is dropped and the
                    # smaller ones still capture (plan-2026-11-09, step 2). Before,
                    # the exception reached `capture_chunk_graph_set`, which dropped
                    # the whole size at every bucket. A failed capture can leave the
                    # stream in capture state, so the buckets that follow take a fresh
                    # pool and stream; `capture_chunk_graph_set` hands that pair on.
                    self._graphs.pop(self.key(C, pad), None)
                    self._buf.pop(self.key(C, pad), None)
                    self.buckets = [b for b in self.buckets if b != C]
                    dropped.append(C)
                    del e
                    if torch.cuda.is_available():
                        self._pool = torch.cuda.graph_pool_handle()
                        self._stream = torch.cuda.Stream(device=dev)
                        torch.cuda.empty_cache()
        _zero_select_faults(model)
        torch.cuda.empty_cache()
        if dropped:
            logger.warning("V4 chunk graphs, %d rows: context buckets %s ran out of memory at "
                           "capture and are dropped; chunks ending past %s run eager "
                           "(past_context_bucket). Lower TND_V4_CHUNK_GRAPH_CTX or the context "
                           "limit, or raise --gpu-memory-utilization.", self.rows,
                           sorted(dropped), max(self.buckets) if self.buckets else 0)
        logger.info("V4 chunk graphs: %d buckets %s x pads %s captured in %.1f s -- %d-row "
                    "chunks starting %s at position >= %d", len(self.buckets),
                    self.buckets, list(self.pads), time.perf_counter() - t0, self.rows,
                    "anywhere (fused compressor feed)" if self.any_start
                    else f"on a {self.bs}-token block", self.min_start)
        return dropped

    def prepare(self, model) -> None:
        """What every capture of this size records, decided once before the first:
        mid-block starts (`any_start_ok`), padded replays, the RoPE length; and the
        buckets past the RoPE tables dropped (`capture_all`, `capture_chunk_graph_set`)."""
        # decided once, with the flags and arenas the captures below record
        self.any_start = self.any_start_ok(model)
        self.padded = self.any_start and self.pads == (None,)
        self.rope_len = min(model.stack._rope_plain.shape[0], model.stack._rope_compressed.shape[0])
        # The RoPE tables bound a chunk's END (`bucket_for`), not the bucket: the
        # first bucket at or above them still serves ends inside them (the warm-up
        # below starts at the last position they cover). Buckets past that one
        # would be captured and never replayed: dropped here, said once.
        first = min((C for C in self.buckets if C >= self.rope_len), default=None)
        past_rope = [C for C in self.buckets if first is not None and C > first]
        if past_rope:
            self.buckets = [C for C in self.buckets if C not in past_rope]
            logger.info("V4 chunk graphs, %d rows: buckets %s past the RoPE tables (%d "
                        "positions, served by bucket %d) not captured", self.rows, past_rope,
                        self.rope_len, first)

    def run(self, model, C: int, ids, slots, bt_row, p: int, pad=None, nxt=None):
        """Replay the ``C`` graph (``(C, pad)`` under the convoy) for the chunk
        ``[p, p + rows)``; returns the last row's logits ``[vocab]``, and under
        MTP ``(logits, draft [1])``. ``nxt`` (MTP only; a 0-d device token or
        None): the token after the chunk, fed to its last real row instead of the
        head's argmax (`V4LayerStack._captured_chunk`)."""
        key = self.key(C, pad)
        buf = self._buf[key]
        n = int(ids.numel())
        if n == self.rows:
            buf["ids"][0].copy_(ids.view(-1))
            buf["slots"].copy_(slots.view(-1))
        else:                                   # padded (`bucket_for` checked `padded`)
            buf["ids"][0, :n].copy_(ids.view(-1))
            buf["ids"][0, n:].zero_()
            buf["slots"][:n].copy_(slots.view(-1))
            buf["slots"][n:].fill_(-1)
        buf["n"].fill_(n)
        row = bt_row.view(-1)
        buf["bt"].fill_(int(model._trash_block))
        buf["bt"][:row.numel()].copy_(row)
        buf["p"].fill_(int(p))
        if "next" in buf:
            _set_next(buf["next"], nxt)
        self._replay(model, key)
        self.replays += 1
        if getattr(model, "state_planes", False):
            model._queue_state_faults()
        if "draft" in buf:
            return buf["logits"][0, -1], buf["draft"]
        return buf["logits"][0, -1]

    def _replay(self, model, C: int) -> None:
        """One graph launch. A CPU test overrides this with an eager run of the
        same static buffers."""
        self._graphs[C].replay()
        _LEDGER.replayed()      # one forward's exchanges, all at once


def _set_next(dst: torch.Tensor, nxt) -> None:
    """A chunk graph's ``next`` input: the token ``nxt`` (0-d device, copied on
    the device), or -1 for the head's argmax."""
    if nxt is None:
        dst.fill_(-1)
    else:
        dst.copy_(nxt.reshape(()))


class _ChunkGraphSet:
    """Chunk graphs at several row sizes: one `_ChunkGraphs` per captured size
    (V4 automatic prefill budget, L1).

    A replay is keyed ``(rows, bucket)``: ``rows`` names the member, ``bucket``
    the context bucket its graph was captured at. Under the graph planner
    (`tnd.graph_family`) every context bucket is one planner family
    (`register`): its recordings are the sizes captured at that bucket, seeded
    with their load-time prices (`_ChunkGraphs._price_key`). The planner cuts a
    chunk into those sizes, the last piece padded; `plan_pieces` maps the plan's
    slots back to keys. It may also ask for a new size at a bucket
    (`_ChunkFamily.capture`) or drop one to make room (`_ChunkFamily.drop`).

    ``rows`` lists the captured sizes ascending; ``tnd.serve`` publishes them as
    the scheduler's chunk buckets (`TND_PREFILL_CHUNK_BUCKETS`) and the largest
    as its per-step prefill budget.
    """

    def __init__(self, members, shared=None):
        self._by_rows = {int(m.rows): m for m in members}
        if not self._by_rows:
            raise ValueError("_ChunkGraphSet needs at least one captured _ChunkGraphs")
        # the members' shared (pool, stream), for sizes recorded while serving
        self._shared = shared
        self.families: dict = {}                # graph-planner family -> `_ChunkFamily`

    @property
    def rows(self) -> tuple[int, ...]:
        """The captured chunk sizes, ascending: a member with no graph (every
        bucket of its size failed or was refused at load) is kept as the template
        a later capture fills (`_ChunkFamily.capture`), but is not a size here."""
        return tuple(sorted(r for r, m in self._by_rows.items()
                            if getattr(m, "_graphs", None) is None or m._graphs))

    @property
    def replays(self) -> int:
        """Replays summed over every size."""
        return sum(m.replays for m in self._by_rows.values())

    def bucket_for(self, p: int, s: int):
        """The key ``(s, bucket)`` a chunk ``[p, p + s)`` replays under, or None
        (stay eager): no size equals ``s``, or that size's `bucket_for` refuses
        the start or the end."""
        m = self._by_rows.get(int(s))
        if m is None:
            return None
        C = m.bucket_for(p, s)
        return None if C is None else (m.rows, C)

    def covered(self, model, bt_row, p: int) -> bool:
        """`_ChunkGraphs.covered` reads the block size and the model's indexer
        lanes, never ``rows``, and every member shares the block size, so any
        member answers for all."""
        return next(iter(self._by_rows.values())).covered(model, bt_row, p)

    def has(self, key, pad=None) -> bool:
        """Whether the size ``key`` names captured its bucket at ``pad`` (the
        convoy's T_pad; None off expert parallelism), as `_ChunkGraphs.has`."""
        rows, C = key
        m = self._by_rows.get(int(rows))
        return m is not None and m.has(C, pad)

    def run(self, model, key, ids, slots, bt_row, p: int, pad=None, nxt=None):
        """Replay the graph ``key`` names, at ``pad`` under the convoy; returns
        the last row's logits ``[vocab]`` (under MTP ``(logits, draft)``)."""
        rows, C = key
        # ``nxt`` (MTP, perf/mtp) only when given: a member without MTP need not take it
        kw = {} if nxt is None else {"nxt": nxt}
        return self._by_rows[rows].run(model, C, ids, slots, bt_row, p, pad=pad, **kw)

    def plan_pieces(self, fam: int, slots, p: int, L: int):
        """The pieces ``[(key, n), ...]`` that replay ``[p, p + L)`` as the plan
        says: the recordings ``slots`` of family ``fam`` in order, the last one
        padded. None when a slot is unknown here or a piece's member refuses its
        start (`_ChunkGraphs.bucket_for`: the window, the RoPE tables)."""
        f = self.families.get(fam)
        if f is None:
            return None
        out, q, left = [], int(p), int(L)
        for s in slots:
            R = f.slots.get(s)
            m = self._by_rows.get(R) if R is not None else None
            n = min(R or 0, left)
            if m is None or n <= 0 or not m.has(f.C) or m.bucket_for(q, n) is None:
                return None
            out.append(((R, f.C), n))
            q += n
            left -= n
        return out if left == 0 else None

    def register(self, model, host) -> None:
        """One graph-planner family per context bucket (`tnd.graph_family`):
        rows in units of the block size, up to the largest captured size (the
        per-step prefill budget); a recording per size captured at the bucket;
        the load-time replay and eager prices as seeds."""
        members = list(self._by_rows.values())
        m0 = members[0]
        buckets = sorted({C for m in members for C in m._graphs if not isinstance(C, tuple)})
        for C in buckets:
            f = _ChunkFamily(self, model, C)
            f.fam = host.add_family(
                f, f"chunk context {C}", "chunk", C, m0.bs, max(self._by_rows),
                split_ok=True, pad_ok=all(m.padded for m in members),
                min_start=m0.min_start, start_align=1 if m0.any_start else m0.bs)
            for R, m in sorted(self._by_rows.items()):
                if C not in m._graphs:
                    continue
                slot = host.planner.add_recording(f.fam, R, m.capture_ms.get(C, 0.0),
                                                  m.warm_ms.get(C, 0.0), 0)
                f.slots[slot] = R
                for _, n, ms in m.obs_g.get(C, ()):
                    host.planner.seed(f.fam, [slot], int(n), float(ms))
            for m in members:
                for n, ms in m.obs_e.get(C, ()):
                    host.planner.seed(f.fam, [], int(n), float(ms))
            self.families[f.fam] = f

    def measure(self, model) -> None:
        """Log the measured prices per size and bucket: replay / eager."""
        for r, m in sorted(self._by_rows.items()):
            logger.info("V4 chunk graphs, %d rows, ms per replay / eager forward by context "
                        "bucket: %s", r, ", ".join(
                            f"{C}:{m.price_at[C]:.1f}/"
                            + (f"{m.eager_at[C]:.1f}" if C in m.eager_at else "-")
                            for C in sorted(m.price_at)))


class _ChunkFamily:
    """One context bucket of a `_ChunkGraphSet` as a graph-planner family: the
    capture and the drop the planner asks for (`tnd.graph_family.PlannerHost`).
    Every write lands in the trash block, as at load."""

    def __init__(self, cs, model, C: int):
        self.cs, self.model, self.C = cs, model, int(C)
        self.fam = -1
        self.slots: dict = {}                   # planner slot -> rows

    def capture(self, slot: int, rows: int, warm: int, eager_prices: bool = False):
        cs, C, model = self.cs, self.C, self.model
        m0 = next(iter(cs._by_rows.values()))
        dev = model.stack.lm_head.weight.device
        cuda = dev.type == "cuda"
        r0 = torch.cuda.memory_reserved(dev) if cuda else 0
        m = cs._by_rows.get(int(rows))
        if m is None:
            m = _ChunkGraphs(int(rows), [C], m0.cols, m0.bt_dtype, m0.bs, window=m0.min_start)
            if not m.buckets:
                raise ValueError(f"context bucket {C} cannot hold a {rows}-row capture")
            if cs._shared is not None:
                m._pool, m._stream = cs._shared
            m.any_start, m.rope_len, m.padded = m0.any_start, m0.rope_len, m0.padded
            cs._by_rows[int(rows)] = m
        elif C not in m.buckets:
            m.buckets = sorted(m.buckets + [C])
        try:
            m._capture(model, C, dev, warm=warm, eager_prices=eager_prices)
        except Exception:
            m._graphs.pop(C, None)
            m._buf.pop(C, None)
            m.buckets = [b for b in m.buckets if b != C]
            raise
        self.slots[slot] = int(rows)
        # `_price_key` timed the replay with every row real and with half of them:
        # the line through the two gives the all-pad price (n = 0)
        pts = {n: ms for _, n, ms in m.obs_g.get(C, ())}
        real = pts.get(int(rows), 0.0)
        half = min((n for n in pts if n != rows), default=None)
        rho = (real - pts[half]) / (rows - half) if half is not None else 0.0
        nbytes = max(0, torch.cuda.memory_reserved(dev) - r0) if cuda else 0
        return (m.capture_ms.get(C, 0.0), m.warm_ms.get(C, 0.0), nbytes,
                max(0.0, real - rows * rho), real)

    def capture_at_load(self, slot: int, rows: int, warm: int, priced: bool):
        """`capture` at load (`graph_family.capture_at_load`). With ``priced`` (a
        planner) the eager forwards at this bucket are timed too and seed the
        family's eager line (`GraphPlanner.seed`), as `_ChunkGraphSet.register`
        seeded them before."""
        m = self.cs._by_rows.get(int(rows))
        n0 = len(m.obs_e.get(self.C, ())) if m is not None else 0
        # The recording's bytes are what its graph keeps in the pool. `capture` reads
        # the reserved-memory delta, which with ``priced`` also counts the allocator
        # cache the eager price runs leave behind (1x B200, 2026-11-17: the nine chunk
        # families reported 29.4 GiB while the pool held 4.54 GiB). At load the cache
        # is emptied on both sides of the capture, so the delta is the pool's growth.
        dev = self.model.stack.lm_head.weight.device
        cuda = dev.type == "cuda"
        if cuda:
            torch.cuda.empty_cache()
            r0 = torch.cuda.memory_reserved(dev)
        out = self.capture(slot, rows, warm, eager_prices=priced)
        if cuda:
            torch.cuda.empty_cache()
            out = (out[0], out[1], max(0, torch.cuda.memory_reserved(dev) - r0), out[3], out[4])
        planner = getattr(self, "planner", None)
        if priced and planner is not None and self.fam >= 0:
            m = self.cs._by_rows[int(rows)]
            for n, ms in m.obs_e.get(self.C, ())[n0:]:
                planner.seed(self.fam, [], int(n), float(ms))
        return out

    def eager_price(self, rows: int):
        """``(ms, peak_bytes)`` of one eager forward of ``rows`` rows at this bucket,
        on the chunk road a step takes without a graph, with NO capture: the graph
        planner's eager price before any capture of the family, and the transient
        peak that predicts what the size's capture adds to the graph pool
        (`graph_family.capture_at_load`, the worth rule). Writes only the trash
        block, as the capture's warm-ups do."""
        from tnd.graph_fit import time_replays
        cs, C, model = self.cs, self.C, self.model
        m = cs._by_rows[int(rows)]
        dev = model.stack.lm_head.weight.device
        buf = m._alloc(model, dev)
        _price_ids(buf["ids"], model)
        rope = min(model.stack._rope_plain.shape[0], model.stack._rope_compressed.shape[0])
        p0 = max(0, min(C, rope) - int(rows))

        def fwd():
            model.stack.prefill_paged(buf["ids"], model._win, buf["bt"], buf["slots"],
                                      comps=model._comps, start_pos=p0, last_only=True)

        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        base = torch.cuda.memory_allocated(dev)
        try:
            ms = time_replays(fwd, reps=2)
            peak = torch.cuda.max_memory_allocated(dev) - base
        finally:
            del buf
            torch.cuda.empty_cache()
        return float(ms), int(peak)

    def drop(self, slot: int) -> None:
        rows = self.slots.pop(slot, None)
        m = self.cs._by_rows.get(rows)
        if m is not None:
            m._graphs.pop(self.C, None)
            m._buf.pop(self.C, None)
            m.buckets = [b for b in m.buckets if b != self.C]


def _price_ids(buf_ids, model) -> None:
    """Fill a graph's static token ids with token ids spread over the vocabulary,
    seeded, before its warm-ups and price runs. A real prefill row routes to its
    own experts, so a replay of real rows reads most of the MoE's weights; rows of
    one token id route to the same few experts and price a replay far too low (the
    first prices, 2026-10-15, did: every row cut, the contract lost 13-19 %). The
    rows stay dummies otherwise (slot -1, the trash block), so nothing is written."""
    g = torch.Generator(device=buf_ids.device)
    g.manual_seed(0)
    buf_ids.random_(0, int(model.vocab_size), generator=g)


def _no_cut_reason(cg, p: int, L: int) -> str:
    """Why no chunk-graph plan covers ``[p, p + L)``: the start is under the window
    (``under_window``), the padded end of the largest size past every context bucket
    or the RoPE tables (``past_context_bucket``), or no captured size and bucket fits
    (``no_recording``)."""
    ms = list(getattr(cg, "_by_rows", {None: cg}).values())
    if all(p < m.min_start for m in ms):
        return "under_window"
    top = max((max(m.buckets, default=0) for m in ms), default=0)
    rope = min(getattr(m, "rope_len", 1 << 62) for m in ms)
    if p + L > min(top, rope):
        return "past_context_bucket"
    return "no_recording"


def _chunk_cut(cg, p: int, L: int):
    """Without a graph plan: the one piece ``[(key, L)]`` when a captured size
    equals ``L`` and its bucket holds the chunk, else None (eager)."""
    key = cg.bucket_for(p, L)
    return None if key is None or not cg.has(key) else [(key, L)]


def _is_out_of_memory(e: BaseException) -> bool:
    """True for a CUDA allocation failure: `torch.cuda.OutOfMemoryError`, or a
    RuntimeError whose message says "out of memory" (what a failed cudaMalloc
    inside a library call raises)."""
    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom is not None and isinstance(e, oom):
        return True
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def _drop_chunk_graphs(cg) -> None:
    """Release what a failed `_ChunkGraphs.capture_all` holds -- the graphs
    already captured, their static buffers, the pool handle and the capture
    stream -- and hand the freed blocks back to the device."""
    cg._graphs.clear()
    cg._buf.clear()
    cg._pool = None
    cg._stream = None
    torch.cuda.empty_cache()


def _capture_chunk_set_by_bucket(model, rows_list, buckets, cols: int, bt_dtype,
                                 block_size: int, window, host):
    """The chunk family off the convoy: one `_ChunkGraphs` per size (a template,
    nothing captured yet), then per context bucket, widest first, the sizes that
    bucket holds through `graph_family.capture_at_load` -- one graph-planner family
    per bucket with ``host``, the given order (largest first) without. The set is
    attached to the model BEFORE the captures, so every recording the planner is
    told about has its graph where the replay looks. Returns the set, or None when
    no size has a bucket at all."""
    from tnd.graph_family import capture_at_load
    cuda = torch.cuda.is_available()
    # ONE pool and capture stream for every size (graphs-match-work step 4): the
    # process's shared pool, or one of the family's own
    shared = None
    if cuda:
        shared = shared_pool("chunk") or (
            torch.cuda.graph_pool_handle(),
            stable_stream("capture:chunk", model.stack.lm_head.weight.device))
    r0 = torch.cuda.memory_reserved() if shared is not None else 0
    t0 = time.perf_counter()
    members = []
    for rows in sorted({int(r) for r in rows_list}, reverse=True):
        cg = _ChunkGraphs(rows, buckets, cols, bt_dtype, block_size, window=window)
        if shared is not None:
            cg._pool, cg._stream = shared
        if not cg.buckets:
            logger.warning("V4 chunk graphs NOT captured for %d-row chunks: no context bucket "
                           "in %s is at least %d tokens and fits a %d-column block table of "
                           "%d-token blocks", rows, tuple(buckets), 2 * rows, cols, block_size)
            continue
        cg.prepare(model)
        members.append(cg)
    if not members:
        logger.warning("V4 chunk graphs NOT captured at any of the sizes %s; every chunk 2+ "
                       "runs eagerly", tuple(sorted(rows_list, reverse=True)))
        return None
    cs = _ChunkGraphSet(members, shared=shared)
    model._chunk_graphs = cs
    m0 = members[0]
    room = host.room if host is not None else None
    # THE WORTH RULE (chunk-graph worth) chooses the sizes per
    # bucket. An operator's TND_V4_CHUNK_GRAPH_ROWS (the A/B arms) or serve's auto
    # list (there the captured sizes set the prefill budget) records every listed
    # size that fits instead.
    rule = not os.environ.get("TND_V4_CHUNK_GRAPH_ROWS")
    ladder = sorted({C for m in members for C in m.buckets})
    for C in sorted(ladder, reverse=True):
        f = _ChunkFamily(cs, model, C)
        name = f"chunk context {C}"
        fam = None
        if host is not None:
            fam = host.add_family(
                f, name, "chunk", C, m0.bs, max(m.rows for m in members),
                split_ok=True, pad_ok=all(m.padded for m in members),
                min_start=m0.min_start, start_align=1 if m0.any_start else m0.bs)
            f.fam = fam
            f.planner = host.planner
            cs.families[fam] = f
        # a chunk of this family ends past the next smaller bucket
        below = max((c for c in ladder if c < C), default=0)
        capture_at_load(host, fam, name, f, [(m.rows, 0) for m in members if C in m.buckets],
                        room, log=logger, rule=rule, reach_from=below)
    for m in members:                           # a bucket that did not record is not offered
        m.buckets = [C for C in m.buckets if m.has(C)]
    if cuda:
        torch.cuda.empty_cache()
    got = cs.rows
    if not got:
        logger.warning("V4 chunk graphs NOT captured at any of the sizes %s; every chunk 2+ "
                       "runs eagerly until the graph planner records one",
                       tuple(sorted(rows_list, reverse=True)))
    else:
        logger.info("V4 chunk graphs: captured for %s-row chunks in %.1f s%s; %s",
                    ",".join(map(str, got)), time.perf_counter() - t0,
                    f", {(torch.cuda.memory_reserved() - r0) / 2**30:.2f} GiB reserved by the "
                    f"shared pool" if shared is not None else "",
                    "a chunk 2+ is cut into these sizes, the last piece padded"
                    if all(m.padded for m in members)
                    else "a chunk 2+ replays when its length is one of these")
    return cs


def capture_chunk_graph_set(model, rows_list, buckets, cols: int, bt_dtype, block_size: int,
                            window: int | None = None, pads_for=None, host=None):
    """Capture one `_ChunkGraphs` per size in ``rows_list``, largest first, and
    return the `_ChunkGraphSet` of the sizes that captured, or None when none did.

    Largest first because the largest size is the one most likely not to fit:
    whether 8,192-row chunk graphs fit next to the decode and prefill graphs on
    a B300 at 0.90 memory utilisation is unmeasured. A size whose capture runs
    out of memory (`_is_out_of_memory`) is dropped with one warning, its graphs
    and pool are freed, and the smaller sizes still capture. Any other error
    propagates, as a failed capture did before this set existed. A size with no
    context bucket that holds two of its chunks inside the block table is
    skipped with a warning.

    ``pads_for``: None off expert parallelism (each size captures one graph per
    bucket). Under the EP convoy, a function from a size to the T_pad values its
    graphs are also keyed by (`_ChunkGraphs` ``pads``). A size with no pad is
    skipped with a warning. Under the convoy an out-of-memory propagates: every
    rank must capture the same keys in the same order so the warm-ups' exchanges
    meet, and a rank that dropped a size alone would hang its peers.

    Off the convoy (``pads_for`` None) the captures go one context bucket at a
    time instead (`_capture_chunk_set_by_bucket`, the planner's load-time
    captures): each (size, bucket) is one recording, any failure costs that one,
    and with ``host`` the graph planner chooses the sizes within the room."""
    if pads_for is None:
        return _capture_chunk_set_by_bucket(model, rows_list, buckets, cols, bt_dtype,
                                            block_size, window, host)
    members = []
    dropped = []
    # ONE pool and capture stream for every size off the convoy, largest first: the
    # pieces of a cut chunk replay one after another on one stream, so a smaller
    # size may reuse the largest size's intermediates (graphs-match-work step 4).
    # With the process's shared graph pool (`tnd.graph_pool`) the sizes capture into
    # it, beside the decode, prefill and selecting graphs.
    shared = None
    if pads_for is None and torch.cuda.is_available():
        shared = shared_pool("chunk") or (
            torch.cuda.graph_pool_handle(),
            stable_stream("capture:chunk", model.stack.lm_head.weight.device))
    r0 = torch.cuda.memory_reserved() if shared is not None else 0
    for rows in sorted({int(r) for r in rows_list}, reverse=True):
        pads = (None,) if pads_for is None else tuple(pads_for(rows))
        cg = _ChunkGraphs(rows, buckets, cols, bt_dtype, block_size, window=window, pads=pads)
        if shared is not None:
            cg._pool, cg._stream = shared
        if not cg.buckets:
            logger.warning("V4 chunk graphs NOT captured for %d-row chunks: no context bucket "
                           "in %s is at least %d tokens and fits a %d-column block table of "
                           "%d-token blocks", rows, tuple(buckets), 2 * rows, cols, block_size)
            continue
        if not cg.pads:
            logger.warning("V4 chunk graphs NOT captured for %d-row chunks: no EP pad target "
                           "holds %d rows (prefill graphs off, or the dispatcher's bound is "
                           "smaller)", rows, rows)
            continue
        try:
            dropped_buckets = cg.capture_all(model) or ()
        except Exception as e:  # noqa: BLE001 -- only an out-of-memory is handled
            if not _is_out_of_memory(e) or pads_for is not None:
                raise
            why = str(e).splitlines()[0] if str(e) else type(e).__name__
        else:
            if cg._graphs or not dropped_buckets:
                members.append(cg)
                if dropped_buckets and shared is not None:
                    # `capture_all` took a fresh pool and stream after the drop;
                    # the smaller sizes share those, not the pair the failed
                    # capture may have left recording
                    shared = (cg._pool, cg._stream)
                continue
            # every bucket of this size ran out of memory: the size is dropped,
            # as when the exception reached here (a member with no graph would
            # be published as a prefill budget by `tnd.serve`)
            why = f"every context bucket {tuple(dropped_buckets)} dropped"
        # Freed AFTER the except block: until it ends, the exception's traceback
        # keeps the failed `_capture` frame alive, and with it that frame's
        # graph and static buffers, so `empty_cache` could not return them.
        _drop_chunk_graphs(cg)
        dropped.append(rows)
        if shared is not None:
            # the failed capture may have left the shared pool recording: the
            # smaller sizes take a fresh pool (and, off the process's shared pool,
            # a fresh stream); the families captured after this one follow
            shared = renew_shared_pool("chunk") or (
                torch.cuda.graph_pool_handle(),
                torch.cuda.Stream(device=model.stack.lm_head.weight.device))
        logger.warning("V4 chunk graphs for %d-row chunks ran out of memory during capture "
                       "(%s); that size is dropped and its pool freed, smaller sizes still "
                       "capture", rows, why)
    if not members:
        logger.warning("V4 chunk graphs NOT captured at any of the sizes %s; every chunk 2+ "
                       "runs eagerly", tuple(sorted(rows_list, reverse=True)))
        return None
    cs = _ChunkGraphSet(members, shared=shared)
    logger.info("V4 chunk graphs: captured for %s-row chunks%s%s; %s", ",".join(map(str, cs.rows)),
                f" (out of memory, dropped: {','.join(map(str, dropped))})" if dropped else "",
                f", {(torch.cuda.memory_reserved() - r0) / 2**30:.2f} GiB reserved by the shared "
                f"pool" if shared is not None else "",
                "a chunk 2+ is cut into these sizes, the last piece padded"
                if all(m.padded for m in members)
                else "a chunk 2+ replays when its length is one of these")
    return cs



def _timing_events(stream, evs=None):
    """Record a timing event on ``stream``: the first of a pair (``evs`` None) or
    the second. None when the device cannot (diagnostics only)."""
    try:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record(stream)
        return (ev,) if evs is None else (evs[0], ev)
    except Exception:  # noqa: BLE001 -- the capture goes on untimed
        return None


def _elapsed_ms(evs):
    """Device ms between a recorded pair (`_timing_events`), or None."""
    try:
        return float(evs[0].elapsed_time(evs[1]))
    except Exception:  # noqa: BLE001
        return None


def _free_gib(like):
    """Free device GiB on ``like``'s device, or None (diagnostics only)."""
    try:
        return torch.cuda.mem_get_info(like.device)[0] / 2**30 if like.is_cuda else None
    except Exception:  # noqa: BLE001
        return None


#: `_SelectGraphs.bucket_for`'s default lane: any lane, no failed-key check. Its own
#: object, because ``None`` is a real lane width (the non-selecting decode step).
_ANY_LANE = object()


def _lane_rank(kmax) -> int:
    """A sort key for a lane width: the non-selecting lane (``None``) first, then the
    selecting widths ascending. Every EP rank computes the same order from it."""
    return -1 if kmax is None else int(kmax)


def _lane_name(kmax) -> str:
    """A lane width as the log lines and the planner name it."""
    return "none (no selection)" if kmax is None else str(int(kmax))


class _SelectGraphs:
    """CUDA graphs of the decode step this model records itself,
    `V4ForCausalLM._decode_paged`, one per ``(batch bucket, lane width,
    block-table shape)`` (docs/plans/2026-09-28-deepseek-v4-flash-70m-tpm-b200-b300.md
    Step 1).

    Lane width ``None`` is the NON-SELECTING decode step: every row's context is
    at most `graph_ctx_limit`, so no CSA layer selects. These graphs replace the
    model runner's own decode graphs (`CUDAGraphRunner`), which this model never
    records (`plain_decode_graphs_skip`). They hold the forward only; the model
    runner samples outside them. An int lane width is the SELECTING step below.

    Past `graph_ctx_limit` a CSA layer's lightning indexer picks `index_topk`
    of its compressed entries. The eager step sizes the indexer lane's gather
    from a host read of the entry count; this family gathers a static width
    instead -- the context bucket divided by the ratio -- and masks the
    padding, so the step, top-k included, replays.

    Static inputs per key: ``ids / pos / sl [Bb]`` and ``bt [Bb, cols]``;
    rows past the real B are dummies (slot -1, block table = trash) exactly
    as the other V4 families'. Each key is captured after two eager warmups,
    in the process's shared graph pool (`tnd.graph_pool`; a private pool for the
    P-bound family) on one capture stream (see `_PrefillGraphs.__init__` for
    why one stream): lazily on first use off expert parallelism, and all at
    load under it (`V4ForCausalLM.capture_select_graphs`, `capture_all`).

    Faults a replay cannot refuse from the host (unkeyed blocks, rows past
    the bucket) are counted on the device by the indexer lane and copied to
    the model's pinned host buffer behind each replay (`_queue_select_faults`);
    `_check_select_faults` raises from it.

    `can_replay`, `_warm`, `_record` and `_replay` are the CUDA steps; the CPU
    tests replace them with eager runs of the same static buffers
    (`tests/test_v4_select_graphs_ep.py`).
    """

    #: The FlashInfer sparse-decode workspace set the captures record with: None,
    #: the shared one (this family replays on the decode stream); the P-bound
    #: family (`_p_select_graphs`) replays on the side stream beside the decode
    #: graphs and takes its own.
    fi_family = None

    def __init__(self, buckets, family: str = "select"):
        self.buckets = sorted({int(b) for b in buckets})
        # `tnd.graph_pool` family: "select" captures into the process's shared pool;
        # "select_p" (the Mega MoE P-bound family, captured lazily on the prefill side
        # while serving) keeps a pool of its own
        self.family = family
        self._graphs: dict[tuple, torch.cuda.CUDAGraph] = {}
        self._buf: dict[tuple, dict] = {}
        self._pool = None
        self._stream = None
        self.replays = 0
        # What each capture measured, per key: ms (warm-ups + recording), the
        # warm-up share, and the device bytes the pool grew by.
        self.capture_ms_at: dict = {}
        self.warm_ms_at: dict = {}
        self.bytes_at: dict = {}
        # key -> the phase times of its last serving-time capture (`_capture` with
        # ``phases``); load-time captures leave no entry
        self.phases_at: dict = {}
        # (lane width, block-table width, dtype) -> the load-time prices
        # (`measure`): {"pad": {bucket: ms}, "real": {bucket: ms}, "eager": [(rows, ms)]},
        # the graph planner's seeds (`register`)
        self.points: dict = {}
        self.lanes: dict = {}                   # graph-planner family -> `_LaneFamily`
        # keys whose load-time capture raised (`_LaneFamily.capture_at_load`): never
        # captured again lazily; a batch takes the next bucket up instead
        self.failed: set = set()

    def bucket_for(self, B: int, kmax=_ANY_LANE, bt=None):
        """The smallest bucket that holds ``B`` rows; with ``kmax`` (``None`` too:
        the non-selecting lane) and ``bt``, the smallest whose key did not fail at
        load (`failed`)."""
        for b in self.buckets:
            if b >= B and (kmax is _ANY_LANE or self.key(b, kmax, bt) not in self.failed):
                return b
        return None

    @staticmethod
    def ctx_limit(model, kmax) -> int:
        """The longest context a graph of lane width ``kmax`` serves:
        `graph_ctx_limit` for the non-selecting lane (``None``), the width's
        context bucket (width x the indexer's ratio) for a selecting one."""
        return int(model.graph_ctx_limit) if kmax is None else int(kmax) * model._indexed_ratio()

    @staticmethod
    def warm_seq_len(model, kmax) -> int:
        """The ``max_seq_len`` the warm-ups and the eager price runs pass to
        `_decode_paged`. For the non-selecting lane it is `graph_ctx_limit`: a
        positive bound under the limit takes the same branch the recording takes
        (no selection, graph safe), so the warm-ups compile and allocate what the
        capture records. With 0 the eager step would read the entry count from the
        device and take its eager branch. A selecting lane passes 0: ``select_kmax``
        decides its branch."""
        return int(model.graph_ctx_limit) if kmax is None else 0

    def eager_prices(self, model, w: tuple, bbs) -> list:
        """``[(rows, ms)]``: eager forwards of real-looking rows at lane width ``w``
        (``None``: the non-selecting step) for each batch size in ``bbs`` (dummy slots, the trash block:
        nothing is written) -- the graph planner's eager seeds, as `measure` takes
        them. A size whose eager run raises has no point."""
        from tnd.graph_fit import time_replays
        kmax, cols, dtype = w
        dev = model.stack.lm_head.weight.device
        at = self.price_position(model, kmax, cols)
        n = self.warm_seq_len(model, kmax)
        out = []
        for Bb in sorted(set(int(b) for b in bbs)):
            ids = torch.zeros(Bb, dtype=torch.long, device=dev)
            _price_ids(ids, model)
            pos = torch.full((Bb,), at, dtype=torch.long, device=dev)
            sl = torch.full((Bb,), -1, dtype=torch.long, device=dev)
            bt = torch.full((Bb, cols), int(model._trash_block), dtype=dtype, device=dev)
            try:
                # dummy rows: the trash slot. Under MTP a forward without slots
                # raises (`_need_spec_slots`), and the except below would hide it.
                trash = model._trash_slots(Bb, dev)
                out.append((Bb, time_replays(
                    lambda: model._decode_paged(ids, pos, sl, bt, n, select_kmax=kmax,
                                                spec_slots=trash),
                    reps=2)))
            except Exception as e:  # noqa: BLE001 -- no eager point
                logger.info("V4 decode lane %s: no eager price at %d rows (%s)",
                            _lane_name(kmax), Bb, e)
        return out

    @staticmethod
    def key(Bb: int, kmax, bt: torch.Tensor) -> tuple:
        """The bank key: batch bucket, lane width (``None``: no selection),
        block-table width and dtype."""
        return (int(Bb), None if kmax is None else int(kmax), int(bt.shape[1]), bt.dtype)

    @staticmethod
    def key_order(key) -> tuple:
        """A sort key for bank keys: batch bucket, then lane width (`_lane_rank`).
        The dtype never decides: two keys of one table never share the first three."""
        return (key[0], _lane_rank(key[1]), key[2])

    @staticmethod
    def price_position(model, kmax, cols: int) -> int:
        """The position a real-looking price row is run at: the last one the lane
        width ``kmax`` serves, inside the RoPE tables AND inside the block table
        (``cols`` blocks). The widest lane is the first context bucket that HOLDS
        the table (`select_graph_keys`), so its own last position is past the
        table whenever the table is not a bucket: 2,126 blocks of 128 = 272,128
        tokens get the 524,288 bucket, position 524,287 is block 4,095 of 2,126,
        and the price run asserted `index out of bounds` on the device, which
        ended every one-GPU start (4x B200 as 4 copies, 2026-11-11). No request
        can sit past the table, so the price is taken at the table's last
        position. The non-selecting lane (``None``) serves contexts up to
        `graph_ctx_limit` (`ctx_limit`)."""
        rope = min(model.stack._rope_plain.shape[0], model.stack._rope_compressed.shape[0])
        table = int(cols) * int(model._win.block_size)
        return max(0, min(_SelectGraphs.ctx_limit(model, kmax), rope, table) - 1)

    def prices(self, model, key) -> tuple:
        """``(pad_ms, real_ms)`` of one replay of ``key``: every row a dummy (token
        0, position 0), and every row real-looking (token ids spread over the
        vocabulary, `_price_ids`, at the lane width's longest context) -- still slot
        -1 and the trash block, so nothing is written. A REAL ROW differs from a pad
        in two ways: its token routes to its own experts, and its position reads a
        long context. (The first build took the real-row term from live replays.
        Under the overlap path a decode replay shares the GPU with an eager prefill,
        so those samples read 6-14 ms/row against ~0.15 for a pad and sent decode
        eager: out tok/s -25 to -57 %, 2026-10-16, `fin_contract`.)"""
        from tnd.graph_fit import time_replays
        Bb, kmax, cols, dtype = key
        dev = model.stack.lm_head.weight.device
        at = self.price_position(model, kmax, cols)
        ids = torch.zeros(Bb, dtype=torch.long, device=dev)
        pos = torch.zeros(Bb, dtype=torch.long, device=dev)
        sl = torch.full((Bb,), -1, dtype=torch.long, device=dev)
        bt = torch.full((Bb, cols), int(model._trash_block), dtype=dtype, device=dev)
        slots = model._trash_slots(Bb, dev)              # dummy rows: the trash slot
        pad = time_replays(lambda: self.run(model, Bb, kmax, ids, pos, sl, bt, slots, Bb=Bb),
                           gpu=True)
        _price_ids(ids, model)
        pos.fill_(at)
        real = time_replays(lambda: self.run(model, Bb, kmax, ids, pos, sl, bt, slots, Bb=Bb),
                            gpu=True)
        return pad, real

    def measure(self, model, like_bt: torch.Tensor) -> None:
        """The graph planner's load-time seeds, per lane width: one dummy-row and
        one real-looking replay of every captured key (`prices`), and eager
        forwards of real-looking rows at the smallest and the largest bucket. Only
        when the forward holds no collective (no EP exchange, no TP group): a
        replay there enters the all-to-all or the all-reduce."""
        from tnd.graph_fit import time_replays
        dev = like_bt.device
        t0 = time.perf_counter()
        for key in sorted(self._graphs, key=self.key_order):
            w = key[1:]
            pts = self.points.setdefault(w, {"pad": {}, "real": {}, "eager": []})
            pts["pad"][key[0]], pts["real"][key[0]] = self.prices(model, key)
        for w, pts in sorted(self.points.items(), key=lambda t: (_lane_rank(t[0][0]), t[0][1])):
            kmax, cols, dtype = w
            at = self.price_position(model, kmax, cols)
            n = self.warm_seq_len(model, kmax)
            for Bb in sorted({min(pts["pad"]), max(pts["pad"])}):
                ids = torch.zeros(Bb, dtype=torch.long, device=dev)
                _price_ids(ids, model)
                pos = torch.full((Bb,), at, dtype=torch.long, device=dev)
                sl = torch.full((Bb,), -1, dtype=torch.long, device=dev)
                bt = torch.full((Bb, cols), int(model._trash_block), dtype=dtype, device=dev)
                try:
                    trash = model._trash_slots(Bb, dev)      # dummy rows: the trash slot
                    pts["eager"].append((Bb, time_replays(
                        lambda: model._decode_paged(ids, pos, sl, bt, n, select_kmax=kmax,
                                                    spec_slots=trash),
                        reps=2)))
                except Exception as e:  # noqa: BLE001 -- no eager point
                    logger.info("V4 decode lane %s: no eager price at %d rows (%s)",
                                _lane_name(kmax), Bb, e)
            logger.info("V4 decode prices at load, lane width %s: per bucket pads/real "
                        "ms %s; eager %s", _lane_name(kmax),
                        ", ".join(f"{b}:{pts['pad'][b]:.2f}/{pts['real'][b]:.2f}"
                                  for b in sorted(pts["pad"])),
                        ", ".join(f"{b}:{ms:.1f}" for b, ms in pts["eager"]) or "-")
        self.replays = 0
        # Dummy rows count no fault today; clear both counters anyway so nothing a
        # measurement left can fail the first real step (`_check_select_faults`).
        _zero_select_faults(model)
        logger.info("V4 decode graphs: prices measured in %.1f s",
                    time.perf_counter() - t0)

    def register(self, model, host) -> None:
        """One graph-planner family per lane width (`tnd.graph_family`): it serves
        contexts up to `ctx_limit` (`graph_ctx_limit` for the non-selecting lane,
        lane width x the indexer's ratio for a selecting one), one recording per
        captured batch bucket, seeded with `measure`'s prices."""
        widths = sorted({k[1:] for k in self._graphs}, key=lambda w: (_lane_rank(w[0]), w[1]))
        for w in widths:
            lane = _LaneFamily(self, model, w)
            lane.fam = host.add_family(lane, f"decode lane width {_lane_name(w[0])}", "decode",
                                       self.ctx_limit(model, w[0]), 1,
                                       max(host.max_rows, max(self.buckets)))
            pts = self.points.get(w, {"pad": {}, "real": {}, "eager": []})
            for key in sorted((k for k in self._graphs if k[1:] == w), key=self.key_order):
                Bb = key[0]
                slot = host.planner.add_recording(
                    lane.fam, Bb, self.capture_ms_at.get(key, 0.0), self.warm_ms_at.get(key, 0.0),
                    int(self.bytes_at.get(key, 0)))
                lane.slots[slot] = Bb
                if Bb in pts["pad"]:
                    host.planner.seed(lane.fam, [slot], 0, pts["pad"][Bb])
                if Bb in pts["real"]:
                    host.planner.seed(lane.fam, [slot], Bb, pts["real"][Bb])
            for b, ms in pts["eager"]:
                host.planner.seed(lane.fam, [], int(b), float(ms))
            self.lanes[lane.fam] = lane

    def has(self, key) -> bool:
        return key in self._graphs

    @staticmethod
    def can_replay(ids: torch.Tensor) -> bool:
        """A graph replays on a CUDA batch outside another capture. The device
        check comes first: the capture query raises on a CPU-only build."""
        return ids.is_cuda and not torch.cuda.is_current_stream_capturing()

    def _alloc(self, model, Bb: int, like_bt: torch.Tensor):
        dev = like_bt.device
        return {
            "ids": torch.zeros(Bb, dtype=torch.long, device=dev),
            "pos": torch.zeros(Bb, dtype=torch.long, device=dev),
            "sl": torch.full((Bb,), -1, dtype=torch.long, device=dev),
            "bt": torch.full((Bb, like_bt.shape[1]), model._trash_block,
                             dtype=like_bt.dtype, device=dev),
            # The per-request slot that keys the MTP draft and reject state.
            # Static like every other input; dummy rows hold the TRASH SLOT so
            # a replay's draft write for them lands where nothing reads, exactly
            # as their block table points at the trash block. Without it a
            # selecting step would fall back to the first-block id, which
            # ALIASES under prefix caching -- the bug this branch fixes.
            "slots": torch.full((Bb,), model._spec_trash_slot,
                                dtype=torch.int32, device=dev),
        }

    @staticmethod
    def _slots(model, buf):
        return buf["slots"] if model.spec_slots_available else None

    def _warm(self, model, buf, kmax, warm: int = 0, phases=None) -> None:
        """Two eager runs on the capture stream, so JIT and allocation happen
        before the capture (one when ``warm``: the kernels are warm from this
        lane's other recordings). Under EP each enters the all-to-all. They pass
        `warm_seq_len`, so they take the branch the recording takes.

        With a ``phases`` dict: ``warm_launch_ms`` (host, up to the closing
        ``synchronize``), ``warm_sync_ms`` (that ``synchronize``: the warm-ups plus
        any device work queued before them) and ``gpu_warm_ms`` (two events around
        the warm-ups on the capture stream; context, not host time)."""
        t0 = time.perf_counter()
        if self._pool is None:
            shared = shared_pool(self.family)
            if shared is not None:
                self._pool, self._stream = shared
            else:
                self._pool = torch.cuda.graph_pool_handle()
        if self._stream is None:
            # one stream per family name, kept when `unbind_kv_cache` makes a new
            # family object for the served pool (`stable_stream`)
            self._stream = stable_stream(f"capture:{self.family}")
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream())
        evs = _timing_events(stream) if phases is not None else None
        n = self.warm_seq_len(model, kmax)
        with torch.cuda.stream(stream):
            for _ in range(1 if warm else 2):       # dummies only: every write lands in the trash
                model._decode_paged(buf["ids"], buf["pos"], buf["sl"], buf["bt"], n,
                                    select_kmax=kmax, spec_slots=self._slots(model, buf))
        if evs is not None:
            evs = _timing_events(stream, evs)
        torch.cuda.current_stream().wait_stream(stream)
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        if phases is not None:
            phases["warm_launch_ms"] = (t1 - t0) * 1e3
            phases["warm_sync_ms"] = (time.perf_counter() - t1) * 1e3
            phases["gpu_warm_ms"] = _elapsed_ms(evs)

    def _record(self, model, key, buf, kmax, phases=None) -> None:
        """The capture itself: records kernels, runs none. With ``fi_family`` set
        (the P-bound family) its FlashInfer decode calls take that family's own
        workspace set (`v4_fi_sparse_decode.capture_family`)."""
        g = torch.cuda.CUDAGraph()
        timed = {} if phases is None else {"phases": phases}
        with _fi_family(self.fi_family, buf["ids"].device), \
                graph_capture(g, pool=self._pool, stream=self._stream, **timed):
            buf["out"] = model._decode_paged(
                buf["ids"], buf["pos"], buf["sl"], buf["bt"], self.warm_seq_len(model, kmax),
                select_kmax=kmax, spec_slots=self._slots(model, buf))
        self._graphs[key] = g

    def _replay(self, model, key) -> None:
        self._graphs[key].replay()
        _LEDGER.replayed()      # one forward's exchanges, all at once

    def _capture(self, model, key, Bb: int, kmax, like_bt: torch.Tensor, warm: int = 0,
                 phases=None):
        """Warm up and record ``key``. With a ``phases`` dict (a capture while
        serving, `_LaneFamily.capture`) its host time is split into disjoint spans
        (``alloc_ms``, `_warm`'s, `graph_pool.capture`'s) plus the device's free
        GiB before and after; the dict is kept in `phases_at`."""
        if phases is not None:
            phases["free_gib_before"] = _free_gib(like_bt)
        t0 = time.perf_counter()
        r0 = torch.cuda.memory_reserved(like_bt.device) if like_bt.is_cuda else 0
        ta = time.perf_counter() if phases is not None else None
        buf = self._alloc(model, Bb, like_bt)
        if phases is not None:
            phases["alloc_ms"] = (time.perf_counter() - ta) * 1e3
        # ``phases`` only when timing: an untimed capture calls exactly as before
        if phases is None:
            self._warm(model, buf, kmax, warm=warm)
        else:
            self._warm(model, buf, kmax, warm=warm, phases=phases)
        t1 = time.perf_counter()
        if phases is None:
            self._record(model, key, buf, kmax)
        else:
            self._record(model, key, buf, kmax, phases=phases)
        self._buf[key] = buf
        self.capture_ms_at[key] = (time.perf_counter() - t0) * 1e3
        self.warm_ms_at[key] = (t1 - t0) * 1e3
        if like_bt.is_cuda:
            self.bytes_at[key] = max(0, torch.cuda.memory_reserved(like_bt.device) - r0)
        if phases is not None:
            phases["free_gib_after"] = _free_gib(like_bt)
            self.phases_at[key] = phases
        logger.info("V4 decode graph captured: batch %d, lane width %s "
                    "(context <= %d), block table %s", Bb, _lane_name(kmax),
                    self.ctx_limit(model, kmax), tuple(buf["bt"].shape))

    def capture_all(self, model, keys, like_bt: torch.Tensor, host=None) -> None:
        """Capture the ``(Bb, kmax)`` of ``keys``. With ``host``: one lane width at
        a time, the non-selecting lane first, then the selecting lanes widest
        first, each lane's batch buckets as `graph_family.capture_at_load` orders
        them. Without: in the order given.

        One key that fails costs that key only (`failed`; the planner's
        load-time captures): until then the first failure left this loop and the family
        ran eager. With ``host`` each lane width is a graph-planner family: its eager
        seeds are measured before its captures, and the planner chooses which
        buckets fit the room (`host.room`); under EP rank 0 makes that choice for
        every rank (`graph_family.capture_at_load`). Without it (the startup probe) every
        key is tried in this order, which is the same on every rank, so the warm-ups
        of one key meet in the collective."""
        from tnd import graph_family as gf
        t0 = time.perf_counter()
        n0 = len(self._graphs)
        if host is None:
            # the order given (every EP rank the same), one key at a time
            reps: dict = {}
            for Bb, kmax in keys:
                key = self.key(Bb, kmax, like_bt)
                if key in self._graphs:
                    continue
                kmax = key[1]
                rep = reps.setdefault(kmax, gf.LoadReport(f"decode lane width {_lane_name(kmax)}"))
                try:
                    self._capture(model, key, int(Bb), kmax, like_bt)
                except Exception as e:  # noqa: BLE001 -- that key only
                    self.failed.add(key)
                    if gf.note_failure(rep, int(Bb), e):
                        break
                    continue
                gf.note_recorded(rep, int(Bb), int(self.bytes_at.get(key, 0)))
            for rep in reps.values():
                (logger.warning if rep.failed else logger.info)("%s", rep.line())
        room = host.room if host is not None else None
        widths = {None if k is None else int(k) for _, k in keys} if host is not None else ()
        # the non-selecting lane first (it replaces the runner's decode graphs, which
        # recorded first), then the selecting lanes widest first: every EP rank the same
        for kmax in sorted(widths, key=lambda k: (k is not None, -_lane_rank(k))):
            w = (kmax, int(like_bt.shape[1]), like_bt.dtype)
            bbs = [int(b) for b, k in keys if (None if k is None else int(k)) == kmax
                   and self.key(b, kmax, like_bt) not in self._graphs]
            if not bbs:
                continue
            lane = _LaneFamily(self, model, w)
            name = f"decode lane width {_lane_name(kmax)}"
            fam = None
            if host is not None:
                fam = host.add_family(lane, name, "decode", self.ctx_limit(model, kmax), 1,
                                      max(host.max_rows, max(self.buckets)))
                lane.fam = fam
                self.lanes[fam] = lane
                if like_bt.is_cuda:
                    sizes = (min(bbs), max(bbs))
                    # kept in the startup cache (`tnd.startup_cache`)
                    pts = _cached_prices(
                        model, "v4_select_eager_prices",
                        {"kmax": None if w[0] is None else int(w[0]), "cols": int(w[1]),
                         "dtype": str(w[2]),
                         "sizes": [int(b) for b in sizes],
                         "at": int(self.price_position(model, w[0], w[1]))},
                        lambda w=w, sizes=sizes: self.eager_prices(model, w, sizes))
                    for b, ms in pts:
                        host.planner.seed(fam, [], int(b), float(ms))
            gf.capture_at_load(host, fam, name, lane, [(b, 0) for b in bbs], room, log=logger)
        n = len(self._graphs) - n0
        if like_bt.is_cuda:
            # the warm-ups' and price runs' dummy rows count no fault; clear anyway
            self.replays = 0
            _zero_select_faults(model)
            # The warm-ups ran eagerly on the capture stream and the caching
            # allocator keeps their segments for it; only the pool must stay.
            torch.cuda.empty_cache()
        logger.info("V4 decode graphs captured at load: %d in %.1f s -- batch "
                    "buckets %s, lane widths %s, block table [%d] %s", n,
                    time.perf_counter() - t0, sorted({int(b) for b, _ in keys}),
                    [_lane_name(k) for k in sorted({None if k is None else int(k)
                                                    for _, k in keys}, key=_lane_rank)],
                    int(like_bt.shape[1]), like_bt.dtype)

    def run(self, model, B: int, kmax, ids, pos, sl, bt, spec_slots=None,
            Bb: int | None = None):
        """Replay the ``(Bb, kmax)`` graph for ``B`` real rows. ``Bb``: the batch
        bucket to replay, default the smallest that holds ``B``. The EP convoy's
        lockstep path passes it explicitly: the replay must dispatch exactly the
        rows every other rank's forward dispatches (`_lockstep_single_graph`).
        ``kmax`` None replays the non-selecting lane: it selects nothing, so it
        queues no fault copy."""
        if Bb is None:
            Bb = self.bucket_for(B)
        elif int(Bb) not in self.buckets or int(Bb) < int(B):
            raise ValueError(f"replay bucket {Bb} for {B} rows: not one of {self.buckets} "
                             f"that holds the rows")
        key = self.key(Bb, kmax, bt)
        if key not in self._graphs:
            if model._ep_moes():
                # The warm-ups would enter the EP all-to-all on this rank alone.
                raise RuntimeError(
                    f"refusing lazy selecting-graph capture of {key} under expert "
                    f"parallelism: the other ranks will not join its warm-up "
                    f"dispatches. Capture at load (capture_select_graphs) or run "
                    f"the step eager.")
            logger.warning("V4 decode graph %s captured LAZILY, mid-serving "
                           "(not captured at load)", key)
            self._capture(model, key, Bb, key[1], bt)
        buf = self._buf[key]
        buf["ids"][:B].copy_(ids.view(-1))
        buf["ids"][B:].zero_()
        buf["pos"][:B].copy_(pos.view(-1))
        buf["pos"][B:].zero_()
        buf["sl"][:B].copy_(sl.view(-1))
        buf["sl"][B:].fill_(-1)
        buf["bt"][:B].copy_(bt)
        buf["bt"][B:].fill_(model._trash_block)
        _put_slots(model, buf["slots"], B, spec_slots)
        self._replay(model, key)
        self.replays += 1
        if key[1] is not None:
            model._queue_select_faults()
        if getattr(model, "state_planes", False):
            model._queue_state_faults()
        # A copy: the next replay of this key overwrites `out` in place.
        return buf["out"][:B].clone()



class _LaneFamily:
    """One lane width of `_SelectGraphs` as a graph-planner family: the capture
    and the drop the planner asks for (`tnd.graph_family.PlannerHost`)."""

    def __init__(self, graphs, model, w: tuple):
        self.graphs, self.model, self.w = graphs, model, w
        self.kmax = None if w[0] is None else int(w[0])     # None: the non-selecting lane
        self.fam = -1
        self.slots: dict = {}                   # planner slot -> batch bucket
        # A dict while `graph_family.PlannerHost` records while serving: `capture`
        # fills it with the phase times (`_SelectGraphs._capture`); None otherwise.
        self.last_phases = None

    def capture(self, slot: int, rows: int, warm: int):
        g, model = self.graphs, self.model
        kmax, cols, dtype = self.w
        like =torch.empty((1, cols), dtype=dtype, device=model.stack.lm_head.weight.device)
        if int(rows) not in g.buckets:
            g.buckets = sorted(g.buckets + [int(rows)])
        key = g.key(rows, kmax, like)
        phases = self.last_phases if isinstance(self.last_phases, dict) else None
        if phases is None:
            g._capture(model, key, int(rows), kmax, like, warm=warm)
        else:
            g._capture(model, key, int(rows), kmax, like, warm=warm, phases=phases)
        # No pricing replays here: they held the step 30-80 ms of a 300-370 ms
        # capture stall (1xB300, 2026-10-17). The planner prices the new size from
        # its neighbours (D_b = F + b p) until its own replays are timed.
        # The warm-up's dummy rows count no fault; clear anyway, as `measure` does.
        _zero_select_faults(model)
        self.slots[slot] = int(rows)
        return (g.capture_ms_at[key], g.warm_ms_at[key], g.bytes_at.get(key, 0), 0.0, 0.0)

    def capture_at_load(self, slot: int, rows: int, warm: int, priced: bool):
        """`capture` at load (`graph_family.capture_at_load`): a raise marks the key
        failed (`_SelectGraphs.failed`) and goes on; with ``priced`` (a planner) one
        all-pad and one real-looking replay are timed (`_SelectGraphs.prices`), the
        seeds `measure` gave before. A price run that raises leaves the recording
        unpriced, not lost."""
        g, model = self.graphs, self.model
        kmax, cols, dtype = self.w
        key = (int(rows), None if kmax is None else int(kmax), cols, dtype)
        try:
            cap_ms, warm_ms, nbytes, _, _ = self.capture(slot, rows, warm)
        except Exception:
            g.failed.add(key)
            raise
        pad = real = 0.0
        # Not priced under EP or TP: a price replay enters the MoE all-to-all, and
        # `time_replays(gpu=True)` retries a try whose pre-roll the host outran
        # (`gpu_timing.gpu_ms`, `reached = e0.query()`), so each rank replays a
        # different number of times and the rank that replays more waits in the
        # DeepGEMM NVLink barrier until it times out. Seen 2026-11-28 on 2x B200
        # (rank 0 at (128, 65536): "NVLink barrier timeout"
        # then CUDA "unspecified launch failure"). The planner prices an unpriced
        # size from its neighbours (`capture`), as `_SelectGraphs.measure` does off
        # the convoy only.
        from tnd.config import ep_world_size, tp_world_size
        collective = ep_world_size() > 1 or tp_world_size() > 1
        if priced and not collective and model.stack.lm_head.weight.is_cuda:
            priced_ok = False
            try:
                pad, real = g.prices(model, key)
                priced_ok = True
            except Exception as e:  # noqa: BLE001 -- unpriced, see the docstring
                logger.info("V4 decode: no replay price for %s (%s)", key[:2], e)
            if priced_ok and isinstance(getattr(g, "points", None), dict):
                # kept for `plain_decode_pad_prices` (what one more row costs)
                pts = g.points.setdefault(self.w, {"pad": {}, "real": {}, "eager": []})
                pts["pad"][int(rows)], pts["real"][int(rows)] = pad, real
            _zero_select_faults(model)
        return cap_ms, warm_ms, nbytes, pad, real

    def drop(self, slot: int) -> None:
        g = self.graphs
        Bb = self.slots.pop(slot)
        key = (Bb,) + tuple(self.w)
        g._graphs.pop(key, None)
        g._buf.pop(key, None)
        if not any(k[0] == Bb for k in g._graphs):
            g.buckets = [b for b in g.buckets if b != Bb]


def _put_slots(model, buf: torch.Tensor, B: int, slots) -> None:
    """A graph replay's static slot input: rows ``[0, B)`` take ``slots``, the
    padded rows the trash slot. Without slots a slot-keyed MTP model raises
    (`V4ForCausalLM._need_spec_slots`); before 2026-11-12 the real rows kept
    the previous replay's slots. Any other model reads no slot: all trash."""
    trash = model._spec_trash_slot
    if slots is None:
        model._need_spec_slots(None)
        buf.fill_(trash)
        return
    buf[:B].copy_(slots.to(torch.int32))
    buf[B:].fill_(trash)


class _VerifyGraphs:
    """CUDA graphs of `V4ForCausalLM._verify_rows`, one per ``(row bucket,
    lane width)``.

    Static inputs per key: ``ids0 [Bb]``, ``pos_g / sl_g [2Bb]``
    (group-major), ``bt1 [Bb, cols]``; static outputs: ``logits [2Bb, vocab]``,
    ``drafts [Bb]``, and the accept decision (M1a) ``accepted [Bb]`` int32 and
    ``emitted [Bb, 2]`` int32. Rows past the real B are dummies (slot -1, block table =
    trash) exactly as the decode graph's are; `_verify_rows` steers them to
    the trash block, so a replay never touches live state. Captured in a
    private pool after two eager warmups (the first eager call also builds
    the MTP attention's joint projection): every key at load
    (`V4ForCausalLM.capture_verify_graphs`, M1c), a key missed there on
    first use.

    Width ``None`` is the non-selecting verify step (every CSA layer under
    `graph_ctx_limit`). An int width is the SELECTING verify step past the
    limit, the indexer lane gathered at that static width
    (`select_kmax_for`, `TND_V4_SELECT_GRAPHS=1`); its replay queues the
    lane's fault counters to the host (`_queue_select_faults`) as
    `_SelectGraphs` does.
    """

    def __init__(self, buckets):
        self.buckets = list(buckets)
        self._graphs: dict[tuple, torch.cuda.CUDAGraph] = {}
        self._buf: dict[tuple, dict] = {}
        self._pool = None
        self._stream = None          # one capture stream: see _PrefillGraphs.__init__
        self.replays = 0
        # per key, for the graph planner (`register`): the capture's wall ms, its
        # warm-up share and the reserved bytes it added
        self.capture_ms_at: dict = {}
        self.warm_ms_at: dict = {}
        self.bytes_at: dict = {}
        # per key, ``(pad_ms, real_ms)`` measured at capture (`measure`), handed to
        # the planner by `register`; a key missing here is unpriced
        self.price_at: dict = {}
        self.families: dict = {}     # planner family id -> `_VerifyFamily`
        # under expert parallelism, per key: ``(main pad, MTP pad)`` baked at capture
        # (`_pad_rows`), which `V4ForCausalLM._ep_verify_key` checks before a replay
        self.ep_pads_at: dict = {}
        # keys whose agreed capture failed on some rank (`capture_agreed`)
        self.failed: set = set()

    @staticmethod
    def can_replay(ids: torch.Tensor) -> bool:
        """A graph replays on a CUDA batch outside another capture (the device
        check first: the capture query raises on a CPU-only build)."""
        return ids.is_cuda and not torch.cuda.is_current_stream_capturing()

    def bucket_for(self, B: int):
        for b in self.buckets:
            if b >= B:
                return b
        return None

    def _alloc(self, model, Bb: int, like_bt: torch.Tensor):
        dev = like_bt.device
        return {
            "ids0": torch.zeros(Bb, dtype=torch.long, device=dev),
            "pos_g": torch.zeros(2 * Bb, dtype=torch.long, device=dev),
            "sl_g": torch.full((2 * Bb,), -1, dtype=torch.long, device=dev),
            "bt1": torch.full((Bb, like_bt.shape[1]), model._trash_block,
                              dtype=like_bt.dtype, device=dev),
            # Static like every other input. Dummy rows hold the TRASH SLOT, so
            # a replay's draft/reject writes for them land where nothing reads,
            # exactly as their block table points at the trash block.
            "slots": torch.full((Bb,), model._spec_trash_slot,
                                dtype=torch.int32, device=dev),
        }

    @staticmethod
    def ep_pads(model, Bb: int):
        """``(main pad, MTP pad)`` a capture of ``Bb`` rows bakes under expert
        parallelism: ``2 Bb`` on the 43 main layers and ``W_mtp = _decode_pad(2 Bb)``
        on the MTP FFN (None when it does not exchange); None off EP (no pad)."""
        if not model._ep_moes():
            return None
        mtp = model._ep_mtp_moe()
        return (2 * int(Bb), model._decode_pad(2 * int(Bb)) if mtp is not None else None)

    def _prepare(self, model, Bb: int, like_bt: torch.Tensor) -> tuple:
        """The part of a capture that runs no forward and so no exchange: the static
        buffers, the pool, the capture stream and the pads. Returns ``(t0, r0, buf,
        pads)`` for `_warm_and_record`. Split out so that, under expert parallelism, the
        ranks agree on it before any rank enters the warm-ups (`capture_agreed`)."""
        t0 = time.perf_counter()
        r0 = torch.cuda.memory_reserved(like_bt.device) if like_bt.is_cuda else 0
        buf = self._alloc(model, Bb, like_bt)
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        # dummies only: slot -1 everywhere, so the warmups write the trash block
        if self._stream is None:
            self._stream = stable_stream("capture:verify")    # `stable_stream`
        return t0, r0, buf, self.ep_pads(model, Bb)

    def _capture(self, model, key, Bb: int, like_bt: torch.Tensor, kmax=None):
        self._warm_and_record(model, key, Bb, like_bt, self._prepare(model, Bb, like_bt),
                              kmax=kmax)

    def _warm_and_record(self, model, key, Bb: int, like_bt: torch.Tensor, prep, kmax=None,
                         warm_escapes: bool = False):
        """The two eager warm-ups, then the recording, of the key `_prepare` set up.
        ``warm_escapes``: a failure in the warm-ups is raised as
        `tnd._ep_load_agree.LoadSequenceBroken` (`capture_agreed`, under expert
        parallelism: the warm-ups exchange, so the ranks cannot agree past one that
        failed); otherwise it is raised as it came, as before."""
        t0, r0, buf, pads = prep
        stream = self._stream
        # Under EP the warm-ups exchange and the recording bakes the pads: the main
        # layers at 2 Bb (the convoy's T_group the key serves), the MTP FFN at W_mtp
        # (`_pad_rows`). Off EP no pad is set, as before.
        with _pad_rows(model, None if pads is None else pads[0]):
            try:
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        model._verify_rows(buf["ids0"], buf["pos_g"], buf["sl_g"], buf["bt1"],
                                           0, buf["slots"] if model.spec_slots_available
                                           else None, select_kmax=kmax)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
            except Exception as e:
                if not warm_escapes:
                    raise
                from tnd._ep_load_agree import LoadSequenceBroken
                cause = f"{type(e).__name__}: {e}"[:240]
                raise LoadSequenceBroken(
                    f"V4 verify graph {key}: a warm-up failed on this rank ({cause}). The "
                    "warm-ups exchange with the peer ranks, so the ranks cannot agree past "
                    "it; the start stops") from e
            self.warm_ms_at[key] = (time.perf_counter() - t0) * 1e3
            g = torch.cuda.CUDAGraph()
            with graph_capture(g, pool=self._pool):
                out = model._verify_rows(
                    buf["ids0"], buf["pos_g"], buf["sl_g"], buf["bt1"], 0,
                    buf["slots"] if model.spec_slots_available else None,
                    select_kmax=kmax)
        buf["logits"], buf["drafts"], buf["accepted"], buf["emitted"] = out
        self._graphs[key] = g
        self._buf[key] = buf
        if pads is not None:
            self.ep_pads_at[key] = pads
        self.capture_ms_at[key] = (time.perf_counter() - t0) * 1e3
        if like_bt.is_cuda:
            self.bytes_at[key] = max(0, torch.cuda.memory_reserved(like_bt.device) - r0)
        logger.info("[TND-MTP-GRAPH] V4 verify graph captured for bucket %d (2x%d rows), "
                    "lane width %s",
                    Bb, Bb, "none (no selection)" if kmax is None else kmax)

    def capture_all(self, model, keys, like_bt: torch.Tensor) -> None:
        """Capture every ``(Bb, kmax)`` of ``keys`` not yet captured, in the order
        given (`V4ForCausalLM.capture_verify_graphs`)."""
        t0 = time.perf_counter()
        r0 = torch.cuda.memory_reserved(like_bt.device) if like_bt.is_cuda else 0
        n = 0
        for Bb, kmax in keys:
            key = (int(Bb), None if kmax is None else int(kmax))
            if key not in self._graphs:
                self._capture(model, key, key[0], like_bt, kmax=key[1])
                n += 1
        if like_bt.is_cuda:
            # The warm-ups' segments stay cached for the capture stream; only
            # the pool and the static buffers must stay.
            _zero_select_faults(model)
            torch.cuda.empty_cache()
        grown = (torch.cuda.memory_reserved(like_bt.device) - r0) if like_bt.is_cuda else 0
        logger.info("[TND-MTP-GRAPH] V4 verify graphs captured at load: %d in %.1f s, "
                    "%.2f GiB reserved -- "
                    "buckets %s (2 rows each per sequence), lane widths %s", n,
                    time.perf_counter() - t0, grown / 2**30,
                    sorted({k[0] for k in keys}),
                    ["none" if k is None else k for k in dict.fromkeys(k[1] for k in keys)])

    def capture_agreed(self, model, keys, like_bt: torch.Tensor, exchange) -> None:
        """`capture_all` under expert parallelism: every rank captures ``keys`` in the
        given order (`V4ForCausalLM._agreed_verify_keys` made them the same list on every
        rank), and the ranks agree each key twice (``exchange``, the dispatcher's byte
        all-to-all at load, `tnd._ep_load_agree.agree_all_ok`):

        1. after `_prepare` (the buffers, the pool, the stream: no forward, no exchange)
           and before the warm-ups. A rank that cannot allocate drops the key on every
           rank before any rank enters the warm-ups' expert exchanges.
        2. after the recording. No exchange runs while recording, so a recording that
           failed on one rank (an out-of-memory included) is agreed here and the key is
           dropped on every rank.

        A dropped key is kept in `failed`, so every rank ends with the same key set, and
        the next key is tried on every rank. Each agreement gives every rank the same
        answer, so every rank makes the same collectives per key: two, or one when
        agreement 1 drops the key (then no rank warms up). A key already captured still
        takes both, with this rank's answer "ok".

        A warm-up runs a full forward and exchanges in every exchanging layer, so a rank
        whose warm-up raises cannot meet its peers at agreement 2: it would pair that
        collective with a peer's expert exchange. It raises
        `tnd._ep_load_agree.LoadSequenceBroken` instead, and the model runner stops the
        start on it (`capture_model_owned_graphs`); so does any other failure that leaves
        this sequence (an agreement's own exchange raising), from
        `V4ForCausalLM.capture_verify_graphs`. NOT COVERED: the peer of that rank. If it
        is inside the same warm-up, it waits in its next exchange; if it finished the
        warm-ups, it waits in agreement 2. Nothing in this code ends that wait: it ends
        only when the peer's process is stopped from outside, or when an exchange traps
        on the device (Mega MoE's grid sync times out after a few seconds,
        `tnd._ep_load_agree` module notes). What bounds how often it happens: a warm-up
        starts only after
        both ranks passed agreement 1, so it needs a failure inside the forward itself
        (an out-of-memory mid-forward), and the startup memory probe has run the same
        captures before the KV pool was sized."""
        from tnd import _ep_load_agree as la
        t0 = time.perf_counter()
        r0 = torch.cuda.memory_reserved(like_bt.device) if like_bt.is_cuda else 0
        n, lost = 0, []
        for Bb, kmax in keys:
            key = (int(Bb), None if kmax is None else int(kmax))
            err, prep, todo = None, None, key not in self._graphs
            if todo:
                try:
                    prep = self._prepare(model, key[0], like_bt)
                except Exception as e:  # noqa: BLE001 -- agreed below, on every rank
                    err = e
            # agreement 1: every rank holds its buffers, before any warm-up exchange
            if la.agree_all_ok(exchange, err is None, like_bt.device):
                if todo:
                    try:
                        self._warm_and_record(model, key, key[0], like_bt, prep, kmax=key[1],
                                              warm_escapes=True)
                    except la.LoadSequenceBroken:
                        raise
                    except Exception as e:  # noqa: BLE001 -- agreed below, on every rank
                        err = e
                prep = None
                # agreement 2: the recording's outcome
                if la.agree_all_ok(exchange, err is None, like_bt.device):
                    n += 1
                    continue
            # agreement 1 failed (the same answer on every rank, so every rank skips
            # agreement 2 alike), or agreement 2 failed
            prep = None
            self.drop(key)
            self.failed.add(key)
            lost.append((key, "here" if err is not None else "on a peer",
                         "" if err is None else f"{type(err).__name__}: {err}"[:160]))
            del err
        if like_bt.is_cuda:
            _zero_select_faults(model)
            torch.cuda.empty_cache()
        grown = (torch.cuda.memory_reserved(like_bt.device) - r0) if like_bt.is_cuda else 0
        (logger.warning if lost else logger.info)(
            "[TND-MTP-GRAPH] V4 verify graphs captured at load under expert parallelism: %d of "
            "%d keys on every rank in %.1f s, %.2f GiB reserved -- buckets %s (2 rows each per "
            "sequence; the convoy width 2 x bucket), MTP exchange at W_mtp%s", n, len(keys),
            time.perf_counter() - t0, grown / 2**30, sorted({int(k[0]) for k in keys}),
            "; dropped on every rank: " + "; ".join(f"{k} failed {w} {e}".rstrip()
                                                   for k, w, e in lost) if lost else "")

    def drop(self, key) -> None:
        """Forget ``key``'s recording and buffers (a capture a peer failed)."""
        self._graphs.pop(key, None)
        self._buf.pop(key, None)
        self.ep_pads_at.pop(key, None)
        for d in (self.capture_ms_at, self.warm_ms_at, self.bytes_at, self.price_at):
            d.pop(key, None)

    def token_widths(self) -> list:
        """The convoy widths the captured keys serve under expert parallelism, one
        sorted list per lane width (non-selecting first): ``2 Bb`` for every captured
        bucket ``Bb`` of that lane (`tnd.serve.export_convoy_buckets`)."""
        per_lane: dict = {}
        for Bb, kmax in self._graphs:
            per_lane.setdefault(kmax, set()).add(2 * int(Bb))
        return [sorted(per_lane[k]) for k in sorted(per_lane, key=_lane_rank)]

    def run(self, model, B: int, ids0, pos_g, sl_g, bt1, slots=None, kmax=None,
            Bb: int | None = None):
        """Replay the ``(Bb, kmax)`` graph for ``B`` real rows. ``Bb``: the bucket
        the graph planner names, or under expert parallelism ``T_group / 2``
        (`V4ForCausalLM._ep_verify_key`); default the smallest that holds ``B``.
        After the replay the exchange ledger counts the forward's exchanges as issued
        (`_LEDGER.replayed`), as the prefill, chunk and decode replays do; off EP the
        ledger holds no plan and the call does nothing."""
        if Bb is None:
            Bb = self.bucket_for(B)
        elif int(Bb) not in self.buckets or int(Bb) < int(B):
            raise ValueError(f"verify replay bucket {Bb} for {B} rows: not one of "
                             f"{self.buckets} that holds the rows")
        key = (int(Bb), None if kmax is None else int(kmax))
        if key not in self._graphs:
            if model._ep_moes():
                # The warm-ups would enter the EP exchanges on this rank alone.
                raise RuntimeError(
                    f"refusing lazy verify-graph capture of {key} under expert parallelism: "
                    "the other ranks will not join its warm-up exchanges. Capture at load "
                    "(capture_verify_graphs) or run the step eagerly.")
            logger.warning("[TND-MTP-GRAPH] V4 verify graph %s captured LAZILY, mid-serving (not "
                           "captured at load)", key)
            self._capture(model, key, Bb, bt1, kmax=key[1])
        buf = self._buf[key]
        # real rows first in each group; the rest stay dummies
        buf["ids0"][:B].copy_(ids0)
        buf["ids0"][B:].zero_()
        buf["pos_g"][:B].copy_(pos_g[:B]); buf["pos_g"][Bb:Bb + B].copy_(pos_g[B:])
        buf["pos_g"][B:Bb].zero_(); buf["pos_g"][Bb + B:].zero_()
        buf["sl_g"][:B].copy_(sl_g[:B]); buf["sl_g"][Bb:Bb + B].copy_(sl_g[B:])
        buf["sl_g"][B:Bb].fill_(-1); buf["sl_g"][Bb + B:].fill_(-1)
        buf["bt1"][:B].copy_(bt1)
        buf["bt1"][B:].fill_(model._trash_block)
        _put_slots(model, buf["slots"], B, slots)
        self._graphs[key].replay()
        _LEDGER.replayed()      # one forward's exchanges, all at once (44 under MTP on EP)
        self.replays += 1
        if kmax is not None:
            model._queue_select_faults()
        if getattr(model, "state_planes", False):
            model._queue_state_faults()
        lg = buf["logits"].view(2, Bb, -1)
        logits = torch.cat([lg[0, :B], lg[1, :B]])                    # group-major [2B, V]
        return logits, buf["drafts"][:B], buf["accepted"][:B], buf["emitted"][:B]

    # ---- the graph planner (C++) ----

    @staticmethod
    def ctx_limit(model, kmax) -> int:
        """The longest context a verify graph of lane width ``kmax`` serves: under
        `graph_ctx_limit` for the non-selecting graph, the width's context bucket
        for a selecting one (`select_kmax_for`)."""
        return int(model.graph_ctx_limit) if kmax is None else int(kmax) * model._indexed_ratio()

    def price_position(self, model, kmax, cols: int) -> int:
        """Group 0's position for a real-looking price row: the last whose draft
        row (p + 1) the family serves, inside the RoPE tables and the block table
        (the rule of `_SelectGraphs.price_position`)."""
        rope = min(model.stack._rope_plain.shape[0], model.stack._rope_compressed.shape[0])
        table = int(cols) * int(model._win.block_size)
        return max(0, min(self.ctx_limit(model, kmax), rope, table) - 2)

    def prices(self, model, key) -> tuple:
        """``(pad_ms, real_ms)`` of one replay of ``key``: every row a dummy, then
        every row real-looking (token ids over the vocabulary, the family's last
        position). Still slot -1, the trash block and the trash slot, so nothing
        live is written. Every draft row reads the trash slot's one draft, so the
        draft half routes like one token and the real price reads low until served
        samples correct it (§11.6)."""
        from tnd.graph_fit import time_replays
        Bb, kmax = key
        cols = int(self._buf[key]["bt1"].shape[1])
        dev = self._buf[key]["bt1"].device
        ids = torch.zeros(Bb, dtype=torch.long, device=dev)
        pos = torch.zeros(2 * Bb, dtype=torch.long, device=dev)
        sl = torch.full((2 * Bb,), -1, dtype=torch.long, device=dev)
        bt = torch.full((Bb, cols), int(model._trash_block), dtype=self._buf[key]["bt1"].dtype,
                        device=dev)
        slots = model._trash_slots(Bb, dev)
        go = lambda: self.run(model, Bb, ids, pos, sl, bt, slots, kmax=kmax, Bb=Bb)  # noqa: E731
        pad = time_replays(go)
        _price_ids(ids, model)
        at = self.price_position(model, kmax, cols)
        pos[:Bb].fill_(at)
        pos[Bb:].fill_(at + 1)
        real = time_replays(go)
        return pad, real

    def measure(self, model) -> None:
        """The graph planner's load-time seeds, per captured key: one all-dummy and one
        real-looking replay (`prices`), stored in `price_at` for `register`. Called
        by `V4ForCausalLM.capture_verify_graphs` right after the captures, in the
        same `torch.inference_mode()` block, as `_SelectGraphs.measure` is for the
        decode lanes: each replay copies into static buffers made under that mode.
        A key whose price run raises stays unpriced (a WARNING names it); its
        capture stays. 8 replays per key (two `time_replays`, each 1 untimed + 3
        timed)."""
        t0 = time.perf_counter()
        todo = sorted((k for k in self._graphs if k not in self.price_at),
                      key=lambda k: (k[1] is not None, k[1] or 0, k[0]))
        bad = 0
        for key in todo:
            try:
                self.price_at[key] = self.prices(model, key)
            except Exception as e:  # noqa: BLE001 -- unpriced, see the docstring
                bad += 1
                logger.warning("V4 verify graph %s: no replay price (%s: %s)", key,
                               type(e).__name__, e)
        self.replays = 0
        # Dummy rows count no fault; cleared anyway, as `_SelectGraphs.measure` does.
        _zero_select_faults(model)
        (logger.warning if bad else logger.info)(
            "[TND-MTP-GRAPH] V4 verify graphs: prices measured at load for %d of %d keys "
            "in %.1f s%s",
            len(todo) - bad, len(todo), time.perf_counter() - t0,
            f" ({bad} NOT priced, reasons above)" if bad else "")

    def register(self, model, host) -> None:
        """One graph-planner family per lane width that has a captured key (one
        unit per verify row, one recording per key, no eager price, no new sizes
        while serving), seeded with the prices `measure` stored at capture. It
        runs no graph and writes no tensor: it only hands stored numbers to the
        planner, as `_SelectGraphs.register` does.

        A family the planner refuses (its family limit) is logged and its width
        keeps the present rule; so is a width whose registration raises, and the
        next width still registers. The closing line counts the recordings with
        no stored price ("NOT priced": the planner prices them from their
        neighbours) and is a warning when there are any."""
        widths = sorted({k[1] for k in self._graphs},
                        key=lambda w: self.ctx_limit(model, w))
        keys, priced = 0, 0
        try:
            for w in widths:
                fam = _VerifyFamily(w)
                name = f"verify lane width {'none' if w is None else w}"
                try:
                    fam.fam = host.add_family(fam, name, "verify", self.ctx_limit(model, w), 1,
                                              max(host.max_rows, max(self.buckets)),
                                              split_ok=False, adapt=False)
                except Exception as e:  # noqa: BLE001 -- std::length_error (the limit) and the rest
                    logger.warning("graph planner: %s not registered (%s); its verify steps keep "
                                   "the smallest-bucket rule", name, e)
                    break
                try:
                    for key in sorted(k for k in self._graphs if k[1] == w):
                        slot = host.planner.add_recording(
                            fam.fam, key[0], self.capture_ms_at.get(key, 0.0),
                            self.warm_ms_at.get(key, 0.0), int(self.bytes_at.get(key, 0)))
                        fam.slots[slot] = key[0]
                        keys += 1
                        priced += self._seed(host, fam.fam, slot, key)
                except Exception as e:  # noqa: BLE001 -- this width fails closed, see the docstring
                    # The planner keeps the family, but `_verify_as_planned` finds no
                    # executor for it here, so its steps take the smallest-bucket rule.
                    logger.warning("graph planner: %s failed to register (%s: %s); its verify "
                                   "steps keep the smallest-bucket rule", name,
                                   type(e).__name__, e)
                    continue
                self.families[fam.fam] = fam
        finally:
            unpriced = keys - priced
            (logger.warning if unpriced else logger.info)(
                "[TND-MTP-GRAPH] V4 verify graphs: %d recordings in %d planner families, "
                "%d seeded with load prices, %d NOT priced%s", keys, len(self.families), priced, unpriced,
                " (the planner prices them from their neighbours)" if unpriced else "")

    def _seed(self, host, fam: int, slot: int, key) -> bool:
        """Seed one recording with the prices `measure` stored; False (unpriced)
        when there are none."""
        got = self.price_at.get(key)
        if got is None:
            return False
        pad, real = got
        host.planner.seed(fam, [slot], 0, float(pad))
        host.planner.seed(fam, [slot], int(key[0]), float(real))
        return True


class _VerifyFamily:
    """One lane width of `_VerifyGraphs` as a graph-planner family executor: the
    planner slot -> bucket map. It never records while serving (adapt off), and
    the planner never retires one of its recordings to make room for another
    family (`GraphPlanner::room` skips families that do not adapt), so neither
    `capture` nor `drop` is called; `PlannerHost._drop` logs a drop that raises."""

    def __init__(self, kmax):
        self.kmax = kmax
        self.fam = -1
        self.slots: dict = {}                   # planner slot -> row bucket

    def capture(self, slot, rows, warm):
        raise RuntimeError("the V4 verify graphs do not record while serving")

    def drop(self, slot) -> None:
        raise RuntimeError("the V4 verify graphs do not record while serving")


def _zero_select_faults(model) -> None:
    """Clear the selecting lane's fault counters and plane state-fault counters
    after load-time runs of dummy rows (they count no fault; cleared anyway, as
    `_SelectGraphs.measure` does)."""
    if model._comps and "index" in model._comps:
        model._comps["index"].select_faults.zero_()
    if getattr(model, "_select_faults_host", None) is not None:
        model._select_faults_host.zero_()
    if callable(getattr(model, "_zero_state_faults", None)):
        model._zero_state_faults()
