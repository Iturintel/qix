"""CUDA graph capture and replay for decode forward passes.

Captures the model forward pass as a CUDA graph for fixed batch sizes.
Replays the graph without kernel launch overhead (~1-2ms savings per step).

Only used for decode (1 token per request, fixed shape). Prefill uses eager mode.

The static GPU input buffers are owned by the C++ `CUDAGraphBuffers` class
(see csrc/core/cuda_graph_buffers.h). This Python runner orchestrates the
torch.cuda.CUDAGraph capture/replay — the actual buffer memory and H2D copies
live in C++.
"""

from __future__ import annotations

from tnd.graph_pool import capture as graph_capture, warmup_stream
import contextlib
import logging
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from tnd._ep_ledger import LEDGER as _EP_LEDGER
from tnd.step_profile import STEP_PROFILE, ReplaySpans

from tnd.kv_cache import PagedKVCache
from tnd import _cuda_ops as _cops
from tnd.sampler import sample_rows_tokens

if TYPE_CHECKING:
    from tnd.flashinfer_attention import FlashInferDecodeRunner

logger = logging.getLogger(__name__)


# Default capture buckets — common decode batch sizes. Captured in reverse
# order (largest first) so smaller graphs reuse memory from larger ones
# (matches vLLM/SGLang pattern).
_DEFAULT_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128)

# The decode buckets under the EP convoy: 1, 2, 4, 8, 12, then every 8 rows from 16 to 128.
# It is SGLang's capture list at `--cuda-graph-max-bs 128` (`get_batch_sizes_to_capture`: 20
# sizes). `csrc/distributed/convoy_coordinator.cpp` `convoy_config_from_env` holds the same list
# as its default; `tests/test_convoy_buckets.cpp` and `tests/test_decode_graph_buckets_ep.py`
# pin both to it.
_CONVOY_BUCKETS = (1, 2, 4, 8, 12) + tuple(range(16, 129, 8))

#: Load-time capture cost per graph, measured on 4x B300 EP4, DeepSeek-V4-Flash, arm H of
#: 2026-11-24 (rank 0's server log of that arm):
#: the model runner's 8 decode graphs in 1.9 s, V4's 56 selecting graphs (7 lane widths x 8
#: batch buckets) in 19.7 s, with eager warm-ups.
_CAPTURE_S_PER_DECODE_GRAPH = 0.24
_CAPTURE_S_PER_LANE_GRAPH = 0.35
#: Device memory per added graph, same run: the 56 selecting graphs grew the device by 1.55 GiB
#: and the torch reserve by 1.32 GiB. The 0.23 GiB outside the reserve is the instantiated
#: graphs, 4.1 MiB each. The pool itself grows with the largest bucket only (largest first;
#: a smaller capture reuses its blocks), so an added bucket below the top is priced at the 4.1
#: MiB (UNMEASURED for the added sizes until a run logs `[TND-MEM] after select graph capture`).
_GRAPH_EXEC_MIB = 4.1

CONVOY_BUCKETS_ENV = "TND_EP_CONVOY_BUCKETS"


def convoy_attached(env=None) -> bool:
    """True when the C++ serve loop attaches the EP convoy to this process: the Python twin of
    `tnd::convoy_env_present` (``csrc/distributed/convoy_coordinator.cpp``).
    ``TND_EP_WORLD_SIZE`` set and not "1"; "1" only with ``TND_EP_WORLD1=1`` (test rigs)."""
    import os
    env = os.environ if env is None else env
    world = str(env.get("TND_EP_WORLD_SIZE", "") or "").strip()
    if not world:
        return False
    if world == "1":
        return str(env.get("TND_EP_WORLD1", "") or "").strip() == "1"
    return True


def parse_bucket_list(raw: str) -> tuple[int, ...]:
    """``"1,2,4"`` -> ``(1, 2, 4)``, sorted and unique. Raises ``ValueError`` on a value that
    is not a positive integer, as `convoy_config_from_env` throws on it."""
    out = set()
    for tok in str(raw).split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        if v <= 0:
            raise ValueError(f"bad bucket {tok!r} in {CONVOY_BUCKETS_ENV}={raw!r}")
        out.add(v)
    return tuple(sorted(out))


def decode_graph_buckets(top: int, convoy: bool, env=None,
                         lane_families: int = 0) -> tuple[tuple[int, ...], str]:
    """``(buckets, reason)``: the decode graph buckets to capture, ``top`` (``max_num_seqs``)
    included, and the line that says why.

    - One GPU, replicas, TP: `_CONVOY_BUCKETS`, the same ladder (1, 2, 4, 8, 12, then every 8
      rows from 16). A batch pads only itself, but a step one row over a power of two still ran
      the next power of two (33 rows as 64). vLLM captures ``[1, 2, 4] + range(8, 256, 8)`` and
      SGLang every 8 rows from 16 to 256. The ladder is UNMEASURED on one GPU: the only
      measurement is the convoy's, below.
    - Under the EP convoy: `_CONVOY_BUCKETS`. The convoy rounds every rank's decode rows up to
      the bucket that holds the WIDEST rank (``T_group``), so one rank one row over a power of
      two doubles every rank's step: on 4x B300 EP4, DeepSeek-V4-Flash, lg4 c128 (arm H,
      2026-11-24) one rank held 33 rows for a whole wave, every rank ran 64 rows, and the
      client step was 12.43 ms against 11.10 ms in the other waves (the waves at
      ``T_group`` 32; `` §2.4).
    - ``TND_EP_CONVOY_BUCKETS`` set by the operator (convoy only): that list, for an A/B
      (``1,2,4,8,16,32,64,128`` is the ladder before 2026-11-25).

    Above 128 nothing changes: the top is its own rung (`CUDAGraphRunner`), and the ladder
    above 128 stays `decode_graph_ladder`'s. ``lane_families``: how many more graph families
    capture every bucket (DeepSeek-V4's selecting lane widths); it only prices the reason line.
    Pure: no torch, no device."""
    import os
    env = os.environ if env is None else env
    top = int(top)
    raw = str(env.get(CONVOY_BUCKETS_ENV, "") or "").strip() if convoy else ""
    if raw:
        base = parse_bucket_list(raw)
        why = f"{CONVOY_BUCKETS_ENV}={raw} (operator-set; auto-config: the convoy ladder)"
    elif convoy:
        base = _CONVOY_BUCKETS
        why = ("EP convoy: T_group rounds every rank up to the bucket of the widest rank, so one "
               "row past a power of two doubled every rank's step (4x B300 EP4: "
               "33 rows on one rank -> 64 on all, 12.43 vs 11.10 ms/step); steps "
               "of 8 from 16, SGLang's capture list at --cuda-graph-max-bs 128")
    else:
        base = _CONVOY_BUCKETS
        why = ("every 8 rows from 16 (one GPU, replicas, TP): vLLM captures [1, 2, 4] + "
               "range(8, 256, 8) and SGLang every 8 rows from 16 to 256, so 33 rows no longer "
               "replay the 64-row graph; measured on the EP convoy only (4x B300 EP4, 2026-11-24: "
               "33 rows on one rank -> 64 on all, 12.43 vs 11.10 ms/step); on one GPU "
               "UNMEASURED")
    buckets = tuple(sorted({b for b in base if b <= top} | ({top} if top > 0 else set())))
    if not raw:
        old = {b for b in _DEFAULT_BUCKETS if b <= top} | ({top} if top > 0 else set())
        extra = len(set(buckets) - old)
        fams = 1 + max(0, int(lane_families))
        secs = extra * (_CAPTURE_S_PER_DECODE_GRAPH
                        + max(0, int(lane_families)) * _CAPTURE_S_PER_LANE_GRAPH)
        why += (f"; +{extra} buckets x {fams} graph famil{'y' if fams == 1 else 'ies'}: est "
                f"+{secs:.0f} s capture ({_CAPTURE_S_PER_DECODE_GRAPH} s per decode graph, "
                f"{_CAPTURE_S_PER_LANE_GRAPH} s per lane graph, 4x B300) and "
                f"+{extra * fams * _GRAPH_EXEC_MIB:.0f} MiB ({_GRAPH_EXEC_MIB} MiB per "
                f"instantiated graph; the pool is the top bucket's)")
    return buckets, why


def convoy_bucket_cap(max_num_seqs: int, max_num_tokens: int = 0, row_tokens: int = 1) -> int:
    """The largest bucket the convoy keeps: ``row_tokens x max_num_seqs``, at most
    ``max_num_tokens`` when it is given. ``row_tokens`` is the tokens of one decode row: 1
    without speculation; with K drafted tokens a verify row holds K + 1, so a rank of verify
    rows reports ``T_r`` up to ``(K + 1) x max_num_seqs`` (DeepSeek-V4 MTP under the EP
    convoy: K = 1, every decode row a pair, E4 of). The same
    rule as `convoy_bucket_cap` in csrc/distributed/convoy_coordinator.cpp: without
    speculation (``row_tokens`` 1) it is ``max_num_seqs``, and it is never below it."""
    if int(row_tokens) <= 1:
        return int(max_num_seqs)
    cap = int(row_tokens) * int(max_num_seqs)
    if int(max_num_tokens) > 0:
        cap = min(cap, int(max_num_tokens))
    return max(cap, int(max_num_seqs))


def convoy_bucket_export(captured: list, max_num_seqs: int, cap: int | None = None) -> str:
    """The ``TND_EP_CONVOY_BUCKETS`` value the C++ convoy reads (`convoy_config_from_env`):
    the buckets EVERY graph family on EVERY rank captured (``captured``: one iterable of
    bucket sizes per family and rank), at most ``cap`` (default ``max_num_seqs``;
    `convoy_bucket_cap` under speculation).

    The convoy rounds ``T_group`` up to one of these. A bucket missing from one family would
    send that family's step eager at ``T_group`` rows (V4's selecting graphs replay only at
    exactly ``T_group``, `_ep_replay_ok`) or pad it to the family's next bucket (the model
    runner's graphs): the first costs ~35 ms against ~9 ms, the second breaks LOCKSTEP-M.
    Dropping the bucket makes ``T_group`` round past it to one every family holds."""
    sets = [set(int(b) for b in c) for c in captured]
    if not sets:
        return ""
    common = set.intersection(*sets)
    cap = int(max_num_seqs) if cap is None else int(cap)
    return ",".join(str(b) for b in sorted(b for b in common if 0 < b <= cap))


def decode_graph_top_bucket(resident_rows: int, kv_bytes_per_row: int,
                            graph_bytes_at_base: int, *, ceiling: int) -> tuple[int, int, str]:
    """``(top, extra_graph_bytes, reason)``: the top bucket of the decode graph ladder.

    ``resident_rows`` is how many rows the KV pool holds at the expected sequence length.
    While that is at most the default top (``_DEFAULT_BUCKETS[-1]``, 128), the top stays 128:
    every measured run sits there. Above it, the candidate top is the smallest power of two
    that holds the rows, never above ``ceiling`` (the CSR builder's 1,024-row limit).

    The candidate is kept only while its graphs cost less KV than the rows it adds would use.
    ``graph_bytes_at_base`` is the graph memory measured at 128 rows; above 128 it is scaled
    by rows (UNMEASURED: no run captured a decode graph above 128 rows). The extra graph bytes
    are KV the pool no longer has, worth ``extra / kv_bytes_per_row`` rows. The bucket adds
    ``min(resident, top) - 128`` rows. Keep the bucket when it adds more rows than it
    displaces; else the top stays 128.

    ``extra_graph_bytes`` is the graph memory above the 128-row family (0 at 128). Pure
    arithmetic, so a host without a GPU can test it."""
    base = int(_DEFAULT_BUCKETS[-1])
    resident = int(resident_rows)
    if resident <= base:
        return base, 0, (f"the KV pool holds {resident} rows at the expected length, at most "
                         f"the {base}-row top every measured run used")
    top = base
    while top < resident and top < int(ceiling):
        top *= 2
    top = min(top, int(ceiling))
    if top <= base:
        return base, 0, f"the {int(ceiling)}-row CSR limit leaves no bucket above {base}"
    if kv_bytes_per_row <= 0 or graph_bytes_at_base <= 0:
        return base, 0, (f"the KV pool holds {resident} rows, but the KV bytes per row or the "
                         f"graph bytes are unknown, so a bucket above {base} cannot be priced")
    mib = 1024 ** 2
    first, first_priced = top, None
    # The smallest power of two that holds the rows adds the fewest rows per graph byte, so a
    # smaller bucket can pay where it does not: walk down until one pays or 128 is reached.
    while top > base:
        extra = int(graph_bytes_at_base) * (top - base) // base
        gained = min(resident, top) - base
        displaced = extra / float(kv_bytes_per_row)
        priced = (f"graphs at {top} rows est {int(graph_bytes_at_base) * top // base // mib} "
                  f"MiB ({int(graph_bytes_at_base) // mib} MiB measured at {base} rows, scaled "
                  f"by rows: UNMEASURED above {base}); the {extra // mib} MiB above the "
                  f"{base}-row family displaces {displaced:.1f} rows of KV at "
                  f"{int(kv_bytes_per_row) // mib} MiB/row")
        if displaced < gained:
            return top, extra, (f"the KV pool holds {resident} rows at the expected length; "
                                f"{priced}, fewer than the {gained} rows the bucket adds")
        if first_priced is None:
            first_priced = f"{priced}, not fewer than the {gained} rows it adds"
        top //= 2
    lower = f"; no smaller bucket above {base} pays either" if first > 2 * base else ""
    return base, 0, (f"the KV pool holds {resident} rows at the expected length, but "
                     f"{first_priced}{lower}; capped at {base}")


def decode_graph_ladder(top: int, kv_bytes_per_row: int, graph_bytes: int,
                        graph_rows: int) -> tuple[tuple[int, ...], int, str]:
    """``(buckets, extra_graph_bytes, reason)``: decode graph buckets strictly between the
    default top (``_DEFAULT_BUCKETS[-1]``, 128) and ``top`` (the runner's own top rung,
    ``max_batch_size``), so a batch above 128 no longer pads up to ``top``.

    THE RULE. Split the gap between two neighbouring buckets ``p < n`` at its midpoint ``m``
    and keep ``m`` when the padding it removes is larger than the KV rows its graph displaces;
    then split each half the same way. The spacing is not chosen: it is where the two sides
    meet.

    - Padding removed: batches of ``p+1..m`` rows replay ``m`` instead of ``n``, so each saves
      ``n - m`` padded rows. Over batch sizes spread evenly on ``129..top`` (UNMEASURED: the
      load has no traffic yet) that is ``(m - p) * (n - m) / (top - 128)`` rows per step.
    - KV rows displaced: the graph at ``m`` rows is priced at the measured family's bytes per
      captured row, ``graph_bytes / graph_rows`` (the 1..128 family's recorded bytes over the
      rows it recorded), times ``m`` (UNMEASURED above 128: scaled by rows). Those bytes are KV
      the pool no longer has: ``bytes / kv_bytes_per_row`` rows.

    A wide gap saves rows quadratically in its width while a graph costs rows linearly in its
    size, so the split stops by itself. No bucket is added when ``top`` is at most 129, or when
    the KV bytes per row or the measured graph bytes are unknown (0): the ladder is then the
    one ``CUDAGraphRunner`` builds today, ``{rungs <= 128} + {top}``. ``extra_graph_bytes`` is
    the priced graph memory of the added buckets. Pure arithmetic, so a host without a GPU can
    test it (TensorRT-LLM measured the same padding: blog 20, "Tuning CUDA Graph Batch Sizes")."""
    base = int(_DEFAULT_BUCKETS[-1])
    top = int(top)
    if top <= base + 1:
        return (), 0, f"the top rung {top} leaves no row count between {base} and it"
    if kv_bytes_per_row <= 0 or graph_bytes <= 0 or graph_rows <= 0:
        return (), 0, (f"the KV bytes per row ({int(kv_bytes_per_row)}) or the measured graph "
                       f"bytes ({int(graph_bytes)} over {int(graph_rows)} rows) are unknown, so "
                       f"no bucket between {base} and {top} can be priced")
    rate = float(graph_bytes) / float(graph_rows)          # graph bytes per captured row
    span = float(top - base)
    mib = 1024 ** 2
    kept: list[int] = []
    lines: list[str] = []
    gaps = [(base, top)]
    while gaps:
        p, n = gaps.pop()
        if n - p < 2:
            continue
        m = p + (n - p) // 2
        saved = (m - p) * (n - m) / span
        displaced = rate * m / float(kv_bytes_per_row)
        if displaced < saved:
            kept.append(m)
            lines.append(f"{m} (saves {saved:.2f} padded rows/step in {p + 1}..{m}, its graph est "
                         f"{rate * m / mib:.0f} MiB displaces {displaced:.2f} KV rows)")
            gaps.append((m, n))
            gaps.append((p, m))
    if not kept:
        m = base + (top - base) // 2
        return (), 0, (f"no bucket between {base} and {top} pays: the first midpoint {m} saves "
                       f"{(m - base) * (top - m) / span:.2f} padded rows/step and its graph est "
                       f"{rate * m / mib:.0f} MiB displaces {rate * m / kv_bytes_per_row:.2f} "
                       f"KV rows at {kv_bytes_per_row / mib:.1f} MiB/row; the ladder stays "
                       f"[..{base}, {top}]")
    kept.sort()
    extra = int(rate * sum(kept))
    order = {b: i for i, b in enumerate(kept)}
    lines.sort(key=lambda s: order[int(s.split(" ", 1)[0])])
    return tuple(kept), extra, (
        f"buckets {list(kept)} between {base} and {top}: " + "; ".join(lines)
        + f". Graph bytes {rate / mib:.3f} MiB per row = {int(graph_bytes) / mib:.1f} MiB "
        f"measured over the {int(graph_rows)} rows of the family at or below {base}, scaled by "
        f"rows (UNMEASURED above {base}); KV {kv_bytes_per_row / mib:.1f} MiB/row; batch sizes "
        f"taken as even over {base + 1}..{top} (UNMEASURED); est {extra / mib:.0f} MiB of graphs, "
        f"{extra / kv_bytes_per_row:.1f} KV rows")

def decode_graph_fill_below(rungs: tuple[int, ...], kv_bytes_per_row: int, graph_bytes: int,
                            graph_rows: int) -> tuple[tuple[int, ...], int, str]:
    """``(buckets, extra_graph_bytes, reason)``: decode graph buckets inside the gaps of the
    default rungs at or below 128 (``rungs``, e.g. 1, 2, 4, ..., 64, 128), by the same rule as
    `decode_graph_ladder` above 128: split a gap ``p < n`` at its midpoint ``m`` and keep ``m``
    when the padded rows it removes outnumber the KV rows its graph displaces, then split each
    half the same way.

    Why. A batch of 65 rows replays the 128-row graph today: 63 padded rows of attention, MLP
    and sampling per step. vLLM captures every 8 rows up to 256 for the same reason.

    - Padding removed per step by ``m``: ``(m - p) * (n - m) / top``, batch sizes taken as even
      over ``1..top`` (UNMEASURED: the load has no traffic yet), ``top`` the largest rung.
    - KV rows displaced: ``m`` rows at the family's measured graph bytes per captured row
      (``graph_bytes / graph_rows``), over ``kv_bytes_per_row``.

    No bucket is added when the KV bytes per row or the measured graph bytes are unknown (0).
    Pure arithmetic, so a host without a GPU can test it."""
    rungs = tuple(sorted({int(r) for r in rungs if int(r) >= 1}))
    if len(rungs) < 2:
        return (), 0, "fewer than two rungs: no gap to fill"
    if kv_bytes_per_row <= 0 or graph_bytes <= 0 or graph_rows <= 0:
        return (), 0, ("the KV bytes per row or the measured graph bytes are unknown, so no "
                       "bucket between the default rungs can be priced")
    rate = float(graph_bytes) / float(graph_rows)
    span = float(rungs[-1])
    kept: list[int] = []
    gaps = list(zip(rungs[:-1], rungs[1:]))
    while gaps:
        p, n = gaps.pop()
        if n - p < 2:
            continue
        m = p + (n - p) // 2
        saved = (m - p) * (n - m) / span
        displaced = rate * m / float(kv_bytes_per_row)
        if displaced < saved:
            kept.append(m)
            gaps.append((m, n))
            gaps.append((p, m))
    if not kept:
        return (), 0, (f"no bucket between the default rungs {list(rungs)} pays at "
                       f"{rate / 1024 ** 2:.3f} MiB of graph per row and "
                       f"{kv_bytes_per_row / 1024 ** 2:.1f} MiB of KV per row")
    kept.sort()
    extra = int(rate * sum(kept))
    return tuple(kept), extra, (
        f"buckets {kept} between the default rungs {list(rungs)}: each removes more padded "
        f"rows per step than the KV rows its graph displaces (graph {rate / 1024 ** 2:.3f} "
        f"MiB/row measured on the default family, scaled by rows; KV "
        f"{kv_bytes_per_row / 1024 ** 2:.1f} MiB/row; batch sizes taken as even, UNMEASURED); "
        f"est {extra / 1024 ** 2:.0f} MiB of graphs")


def _padding_order(cands, anchors) -> list[int]:
    """``cands`` in the order the ladder rule values them: each next rung is the one that
    removes the most padded rows given the rungs before it and ``anchors`` (``(m - p) *
    (n - m)`` for neighbours ``p < m < n``, batch sizes taken as even, UNMEASURED), ties to
    the smaller rung. A rung with no recorded neighbour above it holds rows nothing else
    does: first."""
    import bisect
    chosen = sorted({int(a) for a in anchors})
    left = sorted({int(c) for c in cands} - set(chosen))
    out: list[int] = []
    while left:
        best, best_gain = None, -1.0
        for m in left:
            i = bisect.bisect_left(chosen, m)
            p = chosen[i - 1] if i > 0 else 0
            n = chosen[i] if i < len(chosen) else None
            gain = float("inf") if n is None else float((m - p) * (n - m))
            if gain > best_gain:
                best, best_gain = m, gain
        out.append(best)
        left.remove(best)
        bisect.insort(chosen, best)
    return out


def decode_graph_ladder_within_slots(below: tuple[int, ...], above: tuple[int, ...],
                                     anchors: tuple[int, ...], free_slots: int
                                     ) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """``(kept, dropped)``: the ladder rungs (`decode_graph_fill_below` ``below``,
    `decode_graph_ladder` ``above``) that fit the ``free_slots`` recording slots left in the
    graph planner's decode family, and the rest.

    Every rung at or below 128 is kept before any rung above it: small batches carry most
    decode steps (gpt-oss-120b, 1x H100, 2026-12-08: 3-10 rows were 85 % of 25,109 steps).
    Inside each group the rungs are taken in the rule's own order (`_padding_order`: the one
    that removes the most padding first), so a trimmed ladder still spreads over the gaps.
    ``anchors``: the buckets the family recorded already. Both tuples sorted. Pure: no
    torch, no device."""
    order = _padding_order(below, anchors)
    order += _padding_order(above, tuple(anchors) + tuple(order))
    n = max(0, int(free_slots))
    return tuple(sorted(order[:n])), tuple(sorted(order[n:]))


# The sampling "cohort" of a MIXED step: its rows carry different sampling
# settings (model_runner.row_sampling_inputs). Its graph reads every row's
# settings from static buffers (`_row_temperature` and friends), so it is
# captured once per bucket and never recaptured when the settings change. It
# is a 4-tuple so it travels through the same cache-key and capture code as
# a scalar `(T, top_p, top_k, min_p)` cohort; None in the temperature slot
# selects the per-row body in `_forward_and_sample_with_temp`.
ROW_SAMPLING_COHORT = (None, None, None, None)


def _note_bucket_miss(runner, bucket: int, why: str) -> None:
    """Keep why ``bucket`` holds no graph on ``runner``, for
    `CUDAGraphRunner.missing_bucket_reasons`."""
    miss = getattr(runner, "_bucket_miss", None)
    if miss is None:
        miss = {}
        try:
            runner._bucket_miss = miss
        except AttributeError:
            return
    miss[int(bucket)] = str(why)


def _cuda_graph_buffers_available() -> bool:
    """True if CUDAGraphBuffers is available (torch-free pybind class under
    TND_TORCHFREE_OPS=1, else the torch custom class)."""
    return _cops.graph_buffers_available()


def _v1_bank_unfit_reason(runner) -> str | None:
    """Why the built-in (v1) decode-graph bank cannot capture on this GPU, or None.

    The v1 kernel's dynamic shared memory grows with the decode graph's block-table width
    (``runner.max_blocks_per_seq``), which is the same for every bucket. When it is over the
    device's opt-in cap, every v1 capture fails with the same TORCH_CHECK (sm_120
    131,584 B needed, 101,376 B allowed). `capture_all` / `capture_bucket` read this once and
    skip the bank instead of failing and logging each bucket. None when the bank does not run
    `paged_attention_v1` (the model plans its own attention; a head/block size v1 does not
    serve) or the cap is unknown -- the capture then runs as before.
    """
    if getattr(runner, "_own_attention", False):
        return None
    kv = getattr(runner, "kv_cache", None)
    hs = getattr(kv, "head_dim", None)
    bs = getattr(kv, "block_size", None)
    nb = getattr(runner, "max_blocks_per_seq", None)
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in (hs, bs, nb)):
        return None
    if hs not in (64, 128, 256) or bs not in (8, 16, 32):
        return None  # decode_attention_cuda takes the torch fallback, not v1
    from tnd.attention import (device_smem_optin_bytes, paged_attention_v1_fits,
                               paged_attention_v1_smem_bytes)
    try:
        idx = torch.device(getattr(runner, "device", "cuda")).index
        if idx is None:
            idx = torch.cuda.current_device()
    except Exception:
        idx = 0
    if paged_attention_v1_fits(hs, bs, nb, idx):
        return None
    return (f"paged_attention_v1 needs {paged_attention_v1_smem_bytes(hs, bs, nb)} B of shared "
            f"memory per block at max_blocks_per_seq={nb} (block_size={bs}, head_size={hs}); "
            f"this GPU allows {device_smem_optin_bytes(idx)} B")


def _logits_dtype(model: nn.Module) -> torch.dtype:
    """Infer logits dtype from model parameters."""
    for p in model.parameters():
        return p.dtype
    return torch.float16


def _rope_cache_len(model: nn.Module) -> int | None:
    """Length of the model's RoPE cos/sin cache (the valid position range).

    The FlashInfer/MLA decode-graph capture seeds the dummy `positions` to
    `capture_seq_len - 1` (where capture_seq_len = max_blocks_per_seq *
    block_size) so FlashInfer's plan() sizes its workspace for the maximum KV
    capacity. But the model's RoPE cos/sin cache is only as long as the model's
    position range — `RotaryEmbedding.cos_cached` has shape [cache_len, ...],
    indexed by `cos_cached[positions]` (rotary_embedding.py). KV capacity
    (blocks * block_size) is DECOUPLED from the RoPE table length, so when
    max_blocks_per_seq * block_size > cache_len the seeded position is an
    out-of-bounds advanced-index gather → CUDA device-side assert
    (IndexKernel.cu "index out of bounds") at the first FI/MLA capture.

    Reading the actual `cos_cached` buffer length (not config.max_position_
    embeddings) is the correct bound: scaling variants (llama3/yarn/dynamic NTK)
    extend the cache beyond max_position_embeddings, and the buffer length is
    the single source of truth for the largest in-bounds position.

    Returns the cache length (so the largest safe position is len-1), or None
    if no RoPE cache buffer is found (e.g. encoder/BERT models with absolute
    positions, where the FI capture path is not used).
    """
    best: int | None = None
    for module in model.modules():
        cos = getattr(module, "cos_cached", None)
        if isinstance(cos, torch.Tensor) and cos.dim() >= 1:
            n = int(cos.shape[0])
            if best is None or n < best:
                best = n
    return best


#: The bitmask argument of a `populate` that copies no bitmask (see `CUDAGraphRunner.run`).
_NO_BITMASK = torch.empty(0, dtype=torch.int32)

#: The graph inputs, in the order the capture seeds them.
GRAPH_INPUT_NAMES = ("token_ids", "positions", "slot_mapping", "block_table", "seq_lens",
                     "query_start_loc")


def graph_inputs_int32(model: nn.Module) -> bool:
    """True when the model reads its decode-graph inputs as int32: the Llama family (dense
    Llama/Qwen2/Qwen3/Mistral, Qwen3-MoE and gpt-oss subclass `TndLlamaForCausalLM`). Their
    embedding, KV write, attention plan and decode kernels take int32. The DeepSeek MLA / V4 /
    V4.1 / Kimi forwards are not audited for int32 inputs (V4 sizes its prefill-graph block table
    from the decode warmup's dtype), so they keep int64."""
    from tnd.models.llama import TndLlamaForCausalLM  # avoid an import cycle
    return isinstance(model, TndLlamaForCausalLM)


def graph_input_buffers(i32: dict, int32_inputs: bool) -> tuple[dict, tuple[str, ...]]:
    """The graph's input tensors, by name, and the names that need an int64 mirror.

    With ``int32_inputs`` every input except ``positions`` IS the C++ int32 buffer (no copy before
    a replay). ``positions`` always gets an int64 mirror: RoPE indexes ``cos_cached[positions]``
    and torch casts an int32 index to int64 inside every such call. Without ``int32_inputs`` all
    six get an int64 mirror, as before."""
    inputs, mirrors = {}, []
    for name in GRAPH_INPUT_NAMES:
        src = i32[name]
        if int32_inputs and name != "positions":
            inputs[name] = src
        else:
            inputs[name] = torch.zeros(src.shape, dtype=torch.long, device=src.device)
            mirrors.append(name)
    return inputs, tuple(mirrors)


class CUDAGraphRunner:
    """Captures and replays a model forward pass as a CUDA graph.

    Design:
      - Static GPU buffers owned by C++ (fixed addresses across replays)
      - One graph captured per batch-size bucket
      - Shared graph memory pool (reverse-order capture for memory efficiency)
      - Captured path assumes decode-only (num_prefills=0)
    """

    def __init__(
        self,
        model: nn.Module,
        kv_cache: PagedKVCache,
        max_batch_size: int,
        max_blocks_per_seq: int,
        vocab_size: int,
        device: str = "cuda",
        buckets: tuple[int, ...] = _DEFAULT_BUCKETS,
        flashinfer_template: "FlashInferDecodeRunner | None" = None,
        mla_template: "FlashInferMLADecodeRunner | None" = None,
        eos_token_ids: int | list[int] | None = None,
        max_num_batched_tokens: int = 0,
        collective_forward: bool = False,
    ):
        if not _cuda_graph_buffers_available():
            raise RuntimeError(
                "torch.classes.tnd_paged.CUDAGraphBuffers not found. "
                "Ensure tnd_paged_cuda was built with Torch support."
            )

        self.model = model
        self.kv_cache = kv_cache
        self.max_batch_size = max_batch_size
        # The model's forward calls a collective (EP dispatch/combine, a TP
        # all-reduce) that every rank must enter together. See the sampling
        # branch of `run()`.
        self._collective_forward = bool(collective_forward)
        self.max_blocks_per_seq = max_blocks_per_seq
        self.vocab_size = vocab_size
        self.device = device

        # Phase 0 fix: the FI/MLA capture path seeds dummy `positions` to
        # capture_seq_len - 1 (= max_blocks_per_seq * block_size - 1) so
        # FlashInfer's plan() sizes its workspace for max KV capacity. That KV
        # capacity is decoupled from the model's RoPE cos/sin table length: when
        # max_blocks_per_seq * block_size > RoPE cache length, the seeded
        # position is OOB for `cos_cached[positions]` (rotary_embedding.py) and
        # the capture aborts with a CUDA device-side assert. Cache the RoPE
        # table length here so the seed positions can be clamped to a valid
        # index while seq_lens still carry capture_seq_len for plan() sizing.
        self._rope_cache_len = _rope_cache_len(model)

        # A model that plans its own attention runners (`plans_own_attention`: gpt-oss's two
        # FlashInfer sink runners) captures and replays through its own hooks, not through a
        # FlashInfer or MLA bucket runner: before each capture and replay `_own_attention_planned`
        # mounts the model's graph-mode runners (`graph_attention`) and plans them on the static
        # buffers (`prepare_step`), and the forward skips its own plan. Its graphs live in the
        # built-in bank (`_graphs`, `flashinfer_active=False`), so a FlashInfer or MLA template
        # beside it would capture a second bank nothing replays.
        self._own_attention = bool(getattr(model, "plans_own_attention", False))
        if self._own_attention and (flashinfer_template is not None or mla_template is not None):
            raise ValueError(
                f"{type(model).__name__} plans its own attention; pass no flashinfer_template "
                f"and no mla_template (its graphs are the built-in bank)")

        # Filter buckets to <= max_batch_size; ensure max_batch_size itself is included.
        # This is also what makes the configured max_num_seqs a bucket when it is not one of
        # _DEFAULT_BUCKETS (model_runner passes max_num_seqs as max_batch_size).
        bset = {b for b in buckets if b <= max_batch_size}
        bset.add(max_batch_size)
        self.buckets = tuple(sorted(bset))

        # K4.3c: per-bucket FlashInfer runners for capture. Each captured FI
        # graph is locked to its bucket size; per-bucket runners give us
        # bucket-sized CSR buffers (no padding-up to max_batch_size). All
        # share one workspace to keep memory flat — size scales with
        # max_batch_size × max_blocks_per_seq (see _fi_workspace_bytes;
        # 64 MB hardcoded previously overflowed at max_num_seqs=512,
        # max_blocks_per_seq=2048).
        from tnd.config import _fi_graph_plan_bytes, _fi_workspace_bytes  # avoid cycle at import

        # Pass max_num_batched_tokens: the workspace has TWO demands and the
        # per-bucket capture runners were sized for only one. FlashInfer's
        # `batch_prefill_tmp_v` scratch scales with the TOTAL query tokens in a
        # call (~49 KB/token), not with max_blocks_per_seq, and
        # `_fi_workspace_bytes` floors that term at 256 MB — but only when the
        # argument is supplied. Omitting it here left the decode term alone:
        # 256 x 2048 x 128 B = exactly 67108864 B, the "only 67108864 bytes
        # available" in the overflow below. The sibling call sites
        # (model_runner_base.py, config.py's memory budget) already pass it, so
        # the budget reserved for a workspace this runner never allocated.
        #
        # Measured 2026-08-11, H100/Qwen2.5-14B, max_num_seqs=256:
        #   "FlashInfer CUDA graph capture failed for bucket=256 (Buffer
        #    overflow ... batch_prefill_tmp_v with size 109772800 ... only
        #    67108864 bytes available)"
        # -> bucket 256 uncaptured -> every decode batch above 128 ran EAGER
        # -> dec_enqueue 1.79 ms -> 28.86 ms per mixed step.
        self._fi_template = flashinfer_template
        self._fi_runners: dict[int, "FlashInferDecodeRunner"] = {}
        self._fi_shared_workspace: torch.Tensor | None = None
        if flashinfer_template is not None:
            # The graph plan's own scratch (tmp_v + tmp_s for the largest bucket) is a third
            # demand beside the decode and prefill terms; the largest wins.
            # 405,534,720 B needed at 1024 rows against a 402,653,184 B workspace.
            t = flashinfer_template
            try:
                _sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
            except Exception:  # no CUDA device (host-only tests): the SM term is dropped
                _sms = 0
            self._fi_shared_workspace = torch.zeros(
                max(
                    _fi_workspace_bytes(
                        max_batch_size, max_blocks_per_seq, max_num_batched_tokens,
                    ),
                    _fi_graph_plan_bytes(
                        max_batch_size, t.num_qo_heads, t.num_kv_heads, t.head_dim, _sms,
                    ),
                ),
                dtype=torch.uint8, device=device,
            )

        # The fp8-KV FlashInfer design: under fp8 KV,
        # FI-bucket captures bake k_scale/v_scale Python floats into the
        # graph (unlike the v1 arm's pointer-stable GPU-tensor-slice scale).
        # `run()` compares kv_cache.scales_version against the version live at
        # the last FI-bucket capture and drops the WHOLE FI bank (greedy +
        # sampling) on mismatch, forcing a lazy recapture on next use —
        # simpler than tracking a version per bucket and correct because
        # scales_version is a single counter shared by every layer/bucket.
        # Gated on kv_cache.dtype so fp16/auto pays a literal 0 extra work
        # (the `and` short-circuits before touching scales_version at all).
        self._fi_is_fp8_kv = kv_cache.dtype is torch.float8_e4m3fn
        self._fi_captured_scales_version: int = getattr(kv_cache, "scales_version", 0)

        # Parallel per-bucket MLA decode runners + workspace (DeepSeek latent
        # path). Same per-bucket / shared-workspace discipline as the FI runners.
        self._mla_template = mla_template
        self._mla_runners: dict[int, "FlashInferMLADecodeRunner"] = {}
        self._mla_shared_workspace: torch.Tensor | None = None
        if mla_template is not None:
            self._mla_shared_workspace = torch.zeros(
                _fi_workspace_bytes(
                    max_batch_size, max_blocks_per_seq, max_num_batched_tokens,
                ),
                dtype=torch.uint8, device=device,
            )

        # C++-owned GPU buffers (fixed addresses, suitable for CUDA graph capture)
        self._buffers = _cops.make_graph_buffers(
            max_batch_size, max_blocks_per_seq, kv_cache.block_size, vocab_size,
        )

        # Cache the int32 views from the C++ buffers so we don't recreate
        # the Tensor objects on every step in _stage_inputs.
        self._i32_token_ids = self._buffers.token_ids()
        self._i32_positions = self._buffers.positions()
        self._i32_slot_mapping = self._buffers.slot_mapping()
        self._i32_block_table = self._buffers.block_table()
        self._i32_seq_lens = self._buffers.seq_lens()
        self._i32_query_start_loc = self._buffers.query_start_loc()
        self._u32_logit_bitmasks = self._buffers.logit_bitmasks()
        self._dev_num_cascade_blocks = self._buffers.num_cascade_blocks()
        self._dev_common_block_table = self._buffers.common_block_table()

        # The graph's input tensors (`self._in_<name>`). The C++ buffers are int32. A Llama-family
        # model (dense Llama/Qwen/Mistral, Qwen3-MoE, gpt-oss) reads them as int32 directly, so no
        # cast kernel runs before its replay; only `positions` keeps an int64 mirror, because RoPE
        # indexes its cos/sin tables with it and torch casts an int32 index to int64 on every call
        # (ATen TensorAdvancedIndexingUtils.h). Every other model (DeepSeek MLA, V4, V4.1, Kimi)
        # keeps an int64 mirror of all six, copied before each replay as before (`_stage_inputs`).
        self._int32_inputs = graph_inputs_int32(model)
        inputs, self._mirrors = graph_input_buffers({
            "token_ids": self._i32_token_ids, "positions": self._i32_positions,
            "slot_mapping": self._i32_slot_mapping, "block_table": self._i32_block_table,
            "seq_lens": self._i32_seq_lens, "query_start_loc": self._i32_query_start_loc,
        }, self._int32_inputs)
        self._in_token_ids = inputs["token_ids"]
        self._in_positions = inputs["positions"]
        self._in_slot_mapping = inputs["slot_mapping"]
        self._in_block_table = inputs["block_table"]
        self._in_seq_lens = inputs["seq_lens"]
        self._in_query_start_loc = inputs["query_start_loc"]
        # The device grammar bitmask holds all ones (`_bitmask_to_copy`).
        self._bitmask_clean = True

        # The decode rows' query offsets, 0..max_batch_size: a padded row of a replay gets the
        # same one-token offset the capture seeded, so the model's plan covers `bucket` rows.
        self._qsl_ramp = (torch.arange(max_batch_size + 1, dtype=self._in_query_start_loc.dtype,
                                       device=device)
                          if self._own_attention else None)

        # v24: capture forward+greedy-sample as one graph. Outputs are
        # next_tokens (int32) and a finished mask (int32, used as bool;
        # int32 keeps alignment for the C++-side D2H mirror).
        # The old logits buffer is gone — argmax happens inside the graph.
        self._static_next_tokens = torch.zeros(
            max_batch_size, dtype=torch.int32, device=device,
        )
        self._static_finished_i32 = torch.zeros(
            max_batch_size, dtype=torch.int32, device=device,
        )
        # Per-row sampling settings read by the ROW_SAMPLING_COHORT graph.
        # Neutral values (greedy, no filters) so a pad row past num_reqs
        # samples nothing it should not.
        self._row_temperature = torch.zeros(max_batch_size, dtype=torch.float32, device=device)
        self._row_top_p = torch.ones(max_batch_size, dtype=torch.float32, device=device)
        self._row_top_k = torch.full((max_batch_size,), -1, dtype=torch.long, device=device)
        self._row_top_k_i32 = torch.full((max_batch_size,), -1, dtype=torch.int32, device=device)
        self._row_min_p = torch.zeros(max_batch_size, dtype=torch.float32, device=device)
        # Uniform-cohort static parameter buffers for fused_sample inside CUDA
        # graphs (populated before capture/replay so the graph body is a single
        # kernel launch with zero intermediate HBM probability tensors).
        self._cohort_temperature = torch.zeros(max_batch_size, dtype=torch.float32, device=device)
        self._cohort_top_p = torch.ones(max_batch_size, dtype=torch.float32, device=device)
        self._cohort_top_k_i32 = torch.full((max_batch_size,), -1, dtype=torch.int32, device=device)
        self._cohort_min_p = torch.zeros(max_batch_size, dtype=torch.float32, device=device)
        self._cohort_filled: tuple | None = None
        # Capture-safe stateless Philox-4x32-10 RNG state for fused_sample:
        # distinct per-row initial offsets advance by +1 before every sampling
        # replay so captured graphs never bake a fixed draw.
        base_seed = int(torch.initial_seed()) & 0x7FFFFFFFFFFFFFFF
        self._sample_seeds = torch.full(
            (max_batch_size,), base_seed, dtype=torch.int64, device=device,
        )
        self._sample_offsets = torch.arange(
            max_batch_size, dtype=torch.int64, device=device,
        )
        self._sample_step = 0

        # EOS handling: pre-build a constant tensor of EOS IDs for the
        # in-graph `next_tokens == eos_id` check. Empty tensor → no EOS
        # check is captured (the engine's max_output_tokens still works).
        if eos_token_ids is None:
            eos_list: list[int] = []
        elif isinstance(eos_token_ids, int):
            eos_list = [int(eos_token_ids)]
        else:
            eos_list = [int(x) for x in eos_token_ids]
        self._eos_ids_const = torch.tensor(
            eos_list if eos_list else [-1], dtype=torch.int32, device=device,
        )
        self._has_eos = len(eos_list) > 0

        # Captured graphs and shared memory pool. `_graphs` holds the v1-path
        # captures (paged_attention_v1, short ctx); `_graphs_fi` holds the
        # FlashInfer-path captures (long ctx). Both store the greedy (T=0)
        # variant; sampling-cohort captures live in `_sampling_graphs` /
        # `_sampling_graphs_fi`, keyed by bucket only — there is at most one
        # active sampling cohort per bucket. On cohort transition the
        # InferenceWorker drains the previous cohort before admitting the
        # next, so a one-slot-per-bucket cache plus recapture-on-mismatch
        # is correct and bounds GPU memory.
        # The pool is the process's shared one when the model owns graph families that
        # never replay beside these (`tnd.graph_pool`, DeepSeek-V4's prefill, chunk and
        # selecting graphs): their peaks then overlap instead of adding. Every capture
        # below is a bare `torch.cuda.graph(...)`, so it runs on PyTorch's default
        # capture stream, the stream the shared pool's other families capture on.
        from tnd.graph_pool import shared_pool
        _shared = shared_pool("decode")
        self._pool = _shared[0] if _shared is not None else torch.cuda.graph_pool_handle()
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._graphs_fi: dict[int, torch.cuda.CUDAGraph] = {}
        self._graphs_mla: dict[int, torch.cuda.CUDAGraph] = {}
        self._sampling_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._sampling_graphs_fi: dict[int, torch.cuda.CUDAGraph] = {}
        self._sampling_graphs_mla: dict[int, torch.cuda.CUDAGraph] = {}
        # ROW_SAMPLING_COHORT captures. Kept apart from the scalar-cohort
        # dicts: they bake nothing in, so a cohort change must not drop them,
        # and a server alternating uniform and mixed steps must not recapture
        # on every switch.
        self._row_sampling_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._row_sampling_graphs_fi: dict[int, torch.cuda.CUDAGraph] = {}
        self._graphs_cascade: dict[int, torch.cuda.CUDAGraph] = {}
        # Scalars baked into the captured sampling graphs (temperature, top_p,
        # top_k). When the next request's cohort differs, drop and recapture.
        # None means "no sampling cohort captured yet".
        self._sampling_cohort: tuple[float, float, int, float] | None = None

        # THE SHARED POOL CAN OUTLIVE A FAILED CAPTURE IN A BROKEN STATE.
        #
        # Every family captures into `self._pool`. When a capture fails on the
        # DEVICE rather than in Python, `capture_end()` cannot complete: the
        # allocator is never released from the pool and the CUDA generator is
        # never taken out of capture state. The per-bucket `try/except` in
        # `capture_all` catches the Python exception; nothing repairs either.
        #
        # Measured on DeepSeek-V4-Flash EP8, H200x8, deb 4.8.1.run1019.38a1a2b
        # (the server log of one benchmark run):
        # bucket=512 failed with "operation failed due to a previous error
        # during capture", the next eight buckets each failed with
        # "beginAllocateToPool: already recording to mempool_id", and the first
        # live request died in an EAGER torch.multinomial with "Offset
        # increment outside graph capture encountered unexpectedly".
        #
        # These two fields separate the benign case from the fatal one. A
        # capture that fails and unwinds cleanly (the v1 kernel's shared-memory
        # ceiling at a large max_num_blocks_per_seq, say) leaves eager decode working and must keep serving. A
        # pool still recording means the PROCESS is broken, not this model.
        self._capture_poisoned = False
        self._capture_root_error: str | None = None
        # Bucket -> ms of one replay with every row a dummy (`measure_replay_costs`):
        # the load-time prices the graph planner is seeded with.
        self._replay_cost: dict[int, float] | None = None
        self._replay_cost_family: tuple[bool, bool] | None = None   # (flashinfer, mla)
        # THE PLAN (tnd.graph_family): this runner's planner family, its slots'
        # buckets, the bank they were priced on, and the route `run` last took
        # (graph_family.COVER for the handed cover, RECUP for the smallest bucket
        # of the priced bank, None for a replay the family does not price).
        self._plan_fam: int | None = None
        self._slot_bucket: dict[int, int] = {}
        self._plan_bank: tuple[bool, bool] | None = None
        self.last_route = None

    # Substring of the allocator's complaint when a previous capture never
    # released the pool. Matching a message is not ideal, but the state it
    # reports is not otherwise observable from Python, and a false negative
    # only restores today's behaviour.
    _POOL_STILL_RECORDING = "already recording to mempool_id"

    @property
    def capture_poisoned(self) -> bool:
        """Did a failed capture leave the shared pool unusable?

        True means every later capture is guaranteed to fail AND eager decode
        will raise in the sampler, because the generator is still flagged as
        capturing. The caller must refuse to serve rather than fall back.
        """
        return self._capture_poisoned

    @property
    def capture_root_error(self) -> str | None:
        """The FIRST capture failure — the one that explains all the rest."""
        return self._capture_root_error

    def _note_capture_failure(
        self, bucket: int, family: str, exc: BaseException,
    ) -> bool:
        """Record a capture failure; report whether the pool is now unusable.

        The first failure is kept as the root cause: once the pool is stuck,
        every later message is the unwind error and names nothing useful.
        """
        if self._capture_root_error is None:
            self._capture_root_error = f"{family} bucket={bucket}: {exc}"
        first = str(exc).splitlines()[0] if str(exc) else ""
        _note_bucket_miss(self, bucket, f"{family} capture failed: {type(exc).__name__}"
                                        + (f": {first[:160]}" if first else ""))
        if self._POOL_STILL_RECORDING in str(exc):
            self._capture_poisoned = True
        return self._capture_poisoned

    # -----------------------------------------------------------------
    # Internals
    # -----------------------------------------------------------------

    def _capture_seed_position(self, capture_seq_len: int) -> int:
        """Largest in-bounds dummy position for the FI/MLA capture seed.

        The capture wants a high position so FlashInfer plan() sizes for max KV
        capacity, but the position also indexes the RoPE cos/sin cache. Clamp to
        the RoPE table length - 1 so `cos_cached[positions]` stays in bounds.
        seq_lens (used by plan()) keep the full capture_seq_len — only the RoPE
        index is clamped, which does not change the captured graph's shape or
        the workspace plan() reserves.
        """
        pos = capture_seq_len - 1
        if self._rope_cache_len is not None:
            pos = min(pos, self._rope_cache_len - 1)
        return max(pos, 0)

    def _spec_slots_buffer(self) -> torch.Tensor | None:
        """The static ``int32 [max_batch_size]`` slot input of every graph, for a
        model that keys per-request speculative state by slot (DeepSeek-V4 MTP:
        `spec_slots_available` and `spec_active`); None for every other model,
        whose forward does not take ``spec_slots``."""
        model = self.model
        if not (getattr(model, "spec_slots_available", False)
                and getattr(model, "spec_active", False)):
            return None
        if getattr(self, "_spec_slots_buf", None) is None:     # built on first use
            self._spec_slots_buf = torch.full(
                (self.max_batch_size,), int(model._spec_trash_slot),
                dtype=torch.int32, device=self.device)
        return self._spec_slots_buf

    def _capture_spec_kwargs(self, bucket: int) -> dict:
        """``spec_slots`` for a warm-up or capture forward: every row is a dummy,
        so every row takes the model's trash slot. Without it the model fell
        back to each row's first block id and indexed its slot-sized state out
        of range (a device-side assert during capture). The fill runs on the
        eager warm-ups only: inside the capture it would be recorded and would
        overwrite the real slots at every replay."""
        buf = self._spec_slots_buffer()
        if buf is None:
            return {}
        if not torch.cuda.is_current_stream_capturing():
            buf.fill_(int(self.model._spec_trash_slot))
        return {"spec_slots": buf[:bucket]}

    def _populate_spec_slots(self, spec_slots_cpu, num_reqs: int, bucket: int) -> None:
        """Before a replay: the real rows take their slots, the padded rows the
        trash slot. No slots given (the dummy-row replays of
        `measure_replay_costs`): every row takes the trash slot."""
        buf = self._spec_slots_buffer()
        if buf is None:
            return
        trash = int(self.model._spec_trash_slot)
        if spec_slots_cpu is None:
            buf[:bucket].fill_(trash)
            return
        host = torch.from_numpy(
            np.ascontiguousarray(spec_slots_cpu[:num_reqs], dtype=np.int32))
        if buf.is_cuda:
            # `non_blocking=True` is what stops the host waiting. The pin is
            # for CUDA's rule that an async copy from pageable memory "may
            # synchronize with the stream"; from pinned memory it does not.
            # `pin_memory` copies the values into a cached pinned block, which
            # PyTorch keeps until the copy has run.
            host = host.pin_memory()
        buf[:num_reqs].copy_(host, non_blocking=True)
        buf[num_reqs:bucket].fill_(trash)

    def _forward_and_sample(self, bucket: int, **forward_kwargs) -> None:
        """One step of model forward + fused greedy sample (NVIDIA optimized)."""
        logits = self.model(**forward_kwargs, **self._capture_spec_kwargs(bucket))
        # For decode bucket, num_tokens == bucket
        per_req = logits[:bucket]

        # v25.5: both fused_greedy_sample and apply_grammar_penalty bindings
        # now dispatch on logits.scalar_type() and accept fp32 / fp16 / bf16.
        # No cast needed at the boundary.

        # NVIDIA Optimized Fused Path: Masking + Argmax + EOS Check in one kernel
        if _cops.available("fused_greedy_sample"):
            _cops.fused_greedy_sample(
                per_req,
                self._u32_logit_bitmasks[:bucket],
                self._eos_ids_const,
                self._static_next_tokens[:bucket],
                self._static_finished_i32[:bucket],
            )
        else:
            # Fallback (non-NVIDIA or older build)
            if _cops.available("apply_grammar_penalty"):
                _cops.apply_grammar_penalty(
                    per_req, self._u32_logit_bitmasks[:bucket]
                )

            # argmax → int32 next_tokens
            next_tokens = per_req.argmax(dim=-1).to(torch.int32)
            
            # EOS finished-mask
            if self._has_eos:
                finished = (next_tokens.unsqueeze(1) ==
                            self._eos_ids_const.unsqueeze(0)).any(dim=1)
            else:
                finished = torch.zeros(bucket, dtype=torch.bool, device=self.device)
            
            self._static_next_tokens[:bucket].copy_(next_tokens)
            self._static_finished_i32[:bucket].copy_(finished.to(torch.int32))

    def _advance_sample_rng(self, bucket: int) -> None:
        """Advance capture-safe Philox-4x32-10 offsets before a sampling replay."""
        self._sample_step += 1
        self._sample_offsets[:bucket].add_(1)

    def _populate_cohort_sampling(
        self,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        bucket: int,
    ) -> None:
        """Fill static uniform-cohort parameter buffers for ``fused_sample``."""
        key = (float(temperature), float(top_p), int(top_k), float(min_p), int(bucket))
        if self._cohort_filled == key:
            return
        self._cohort_temperature[:bucket].fill_(float(temperature))
        self._cohort_top_p[:bucket].fill_(float(top_p))
        self._cohort_top_k_i32[:bucket].fill_(int(top_k))
        self._cohort_min_p[:bucket].fill_(float(min_p))
        self._cohort_filled = key

    def _forward_and_sample_with_temp(
        self,
        bucket: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        **forward_kwargs,
    ) -> None:
        """Forward + non-greedy sampling chain, captured as one CUDA graph.

        When the ``fused_sample`` CUDA op is available (csrc/sampling/fused_sample.cu),
        runs grammar mask, inline nan_to_num, 2-pass radix top-k/top-p/min-p
        filtering, stateless Philox-4x32-10 draw, and EOS check in ONE kernel
        launch (both uniform cohorts and ``ROW_SAMPLING_COHORT``). Falls back
        identically to the eager PyTorch sampling ops when ``fused_sample`` is
        unavailable.

        Scalar args (`temperature`, `top_p`, `top_k`, `min_p`) are baked into
        the captured ops on the fallback path and loaded into static buffers
        for `fused_sample`. Changing any of them requires recapture; see the
        cohort-cache logic in `run`.

        `temperature is None` (ROW_SAMPLING_COHORT) samples each row with its
        own settings from the `_row_*` static buffers instead, so nothing is
        baked in.
        """
        logits = self.model(**forward_kwargs, **self._capture_spec_kwargs(bucket))
        per_req = logits[:bucket]

        if _cops.available("fused_sample"):
            if temperature is None:
                temps = self._row_temperature[:bucket]
                top_ks = self._row_top_k_i32[:bucket]
                top_ps = self._row_top_p[:bucket]
                min_ps = self._row_min_p[:bucket]
            else:
                capturing = bool(
                    per_req.is_cuda and torch.cuda.is_current_stream_capturing()
                )
                if not capturing:
                    self._populate_cohort_sampling(
                        temperature, top_p, top_k, min_p, bucket,
                    )
                temps = self._cohort_temperature[:bucket]
                top_ks = self._cohort_top_k_i32[:bucket]
                top_ps = self._cohort_top_p[:bucket]
                min_ps = self._cohort_min_p[:bucket]
            _cops.fused_sample(
                per_req,
                self._u32_logit_bitmasks[:bucket],
                temps,
                top_ks,
                top_ps,
                min_ps,
                self._sample_seeds[:bucket],
                self._sample_offsets[:bucket],
                self._eos_ids_const,
                self._static_next_tokens[:bucket],
                self._static_finished_i32[:bucket],
            )
            return

        if temperature is None:
            if _cops.available("apply_grammar_penalty"):
                _cops.apply_grammar_penalty(
                    per_req, self._u32_logit_bitmasks[:bucket]
                )
            logits_fp32 = torch.nan_to_num(
                per_req.float(), nan=0.0, posinf=1e4, neginf=-1e4,
            )
            next_tokens = sample_rows_tokens(
                logits_fp32,
                self._row_temperature[:bucket],
                self._row_top_p[:bucket],
                self._row_top_k[:bucket],
                self._row_min_p[:bucket],
            ).to(torch.int32)
            if self._has_eos:
                finished = (
                    next_tokens.unsqueeze(1) == self._eos_ids_const.unsqueeze(0)
                ).any(dim=1)
            else:
                finished = torch.zeros(bucket, dtype=torch.bool, device=self.device)
            self._static_next_tokens[:bucket].copy_(next_tokens)
            self._static_finished_i32[:bucket].copy_(finished.to(torch.int32))
            return

        if _cops.available("apply_grammar_penalty"):
            _cops.apply_grammar_penalty(
                per_req, self._u32_logit_bitmasks[:bucket]
            )

        logits_fp32 = per_req.float()
        logits_fp32 = torch.nan_to_num(
            logits_fp32, nan=0.0, posinf=1e4, neginf=-1e4,
        )
        if temperature != 1.0:
            logits_fp32 = logits_fp32 / temperature

        probs = torch.softmax(logits_fp32, dim=-1)

        if top_k > 0:
            effective_k = min(top_k, probs.shape[-1])
            topk_vals, _ = torch.topk(probs, effective_k)
            threshold = topk_vals[:, -1:].clone()
            probs = torch.where(
                probs < threshold, torch.zeros_like(probs), probs,
            )

        if top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=-1)
            keep_mask = (cumsum - sorted_probs) <= top_p
            sorted_probs = torch.where(
                keep_mask, sorted_probs, torch.zeros_like(sorted_probs),
            )
            probs = torch.zeros_like(probs).scatter_(1, sorted_idx, sorted_probs)

        # Min-p (relative) filter (A2), baked into the captured graph. Uses
        # torch.where (capture-friendly, matches the top-k/top-p style above).
        if min_p > 0.0:
            threshold = probs.amax(dim=-1, keepdim=True) * min_p
            probs = torch.where(probs < threshold, torch.zeros_like(probs), probs)

        probs = probs / probs.sum(dim=-1, keepdim=True)
        next_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1).to(
            torch.int32,
        )

        if self._has_eos:
            finished = (
                next_tokens.unsqueeze(1) == self._eos_ids_const.unsqueeze(0)
            ).any(dim=1)
        else:
            finished = torch.zeros(bucket, dtype=torch.bool, device=self.device)

        self._static_next_tokens[:bucket].copy_(next_tokens)
        self._static_finished_i32[:bucket].copy_(finished.to(torch.int32))

    def _populate_row_sampling(self, rows: dict | None, num_reqs: int,
                               bucket: int) -> None:
        """Copy a mixed step's per-row settings into the static buffers.

        Rows past num_reqs (bucket padding) get neutral values, so a pad row
        is a greedy draw whose output is never read.
        """
        if rows is None:
            raise ValueError(
                "ROW_SAMPLING_COHORT replay needs row_sampling_cpu: the per-row "
                "settings are the graph's input")
        for name, buf, dtype, neutral in (
            ("temperature", self._row_temperature, np.float32, 0.0),
            ("top_p", self._row_top_p, np.float32, 1.0),
            ("top_k", self._row_top_k, np.int64, -1),
            ("top_k", self._row_top_k_i32, np.int32, -1),
            ("min_p", self._row_min_p, np.float32, 0.0),
        ):
            host = np.ascontiguousarray(np.asarray(rows[name], dtype=dtype)[:num_reqs])
            if host.shape[0] != num_reqs:
                raise ValueError(
                    f"row_sampling_cpu[{name!r}] has {host.shape[0]} rows, "
                    f"expected {num_reqs}")
            buf[:num_reqs].copy_(torch.from_numpy(host), non_blocking=True)
            if num_reqs < bucket:
                buf[num_reqs:bucket].fill_(neutral)

    def _bitmask_to_copy(self, logit_bitmasks_cpu, grammar_active: bool | None):
        """The grammar bitmask this step must copy to the device, or None to skip the copy.

        The graph applies the device bitmask to every row. Without a grammar every row's mask is
        all ones (the C++ assembler writes 0xFF), so once the device buffer holds all ones, a step
        with no grammar can leave it as it is: no copy (about 19 KB per row) and, in `populate`,
        no tail fill. ``self._bitmask_clean`` is True while the device buffer is all ones: true at
        allocation (`cuda_graph_buffers.cu` fills it with 0xFF), false after a grammar step, and
        true again after the first no-grammar step copies the all-ones rows back. ``None``
        (caller does not say): copy as before."""
        if logit_bitmasks_cpu is None:
            return None
        if grammar_active is None:
            # A copy whose content the caller did not describe: the buffer may no longer be all
            # ones, so the next no-grammar step must copy again.
            self._bitmask_clean = False
            return logit_bitmasks_cpu
        if grammar_active:
            self._bitmask_clean = False
            return logit_bitmasks_cpu
        if self._bitmask_clean:
            return None
        self._bitmask_clean = True
        return logit_bitmasks_cpu

    def _pad_rows(self, num_reqs: int, bucket: int) -> None:
        """Rows [num_reqs, bucket) become no-op rows (block 0, length 1) in the int32 buffers and,
        where the model reads separate int64 mirrors, in those too."""
        self._i32_block_table[num_reqs:bucket].fill_(0)
        self._i32_seq_lens[num_reqs:bucket].fill_(1)
        if self._in_block_table is not self._i32_block_table:
            self._in_block_table[num_reqs:bucket].fill_(0)
        if self._in_seq_lens is not self._i32_seq_lens:
            self._in_seq_lens[num_reqs:bucket].fill_(1)

    def _select_bucket(self, batch_size: int, bank=None) -> int:
        """The bucket a step of ``batch_size`` rows replays: the smallest bucket >= batch_size
        that ``bank`` holds (the buckets that hold a graph in the bank the step replays from,
        `_replay_bank`), padded up to it by `run`. Without a bank, or when the bank holds no
        bucket that large, the smallest REQUESTED bucket (``self.buckets``) >= batch_size, as
        before: `run` then raises "not pre-captured" for it and the model runner runs the step
        eager.

        Why the bank. A requested bucket the load did not record (its capture failed, or the
        graph planner's family ran out of recording slots, `graph_family.planner_slot_cap`)
        used to be selected anyway, so every step of that size ran eager although a captured
        bucket one row up held it: gpt-oss-120b on 1x H100, 2026-12-08, asked for 87 buckets,
        64 recorded, and 18,315 of 25,109 decode steps (3, 5, 6, 7, 9 rows...) ran eager
        instead of padding to the captured 4, 8 or 12."""
        if bank:
            for b in sorted(bank):
                if b >= batch_size:
                    return int(b)
        for b in self.buckets:
            if b >= batch_size:
                return b
        return self.buckets[-1]

    def _replay_bank(self, flashinfer_active: bool, mla_active: bool, cascade_active: bool,
                     sampling_cohort) -> tuple | None:
        """The captured buckets a step may replay from, for `_select_bucket`; None keeps the
        requested-bucket selection.

        - greedy: the bank `run` replays (MLA, cascade, FlashInfer, else built-in);
        - a sampling cohort: the buckets its greedy bank (FlashInfer or built-in) recorded at
          load, plus the sampling graphs captured already. A sampling graph is captured on
          first use, but only for a bucket the load recorded: a bucket the load left out is
          never captured mid-serving because of this selection.

        None (the old selection) when that greedy bank is empty (no warmup: everything is
        lazy, as before) or when the forward holds an EP/TP collective: every rank must run
        the same rows, and a rank whose bank differs would pad to a different bucket than its
        peers (they keep the old rule: the same bucket or eager on every rank; the EP convoy
        already rounds to the buckets every rank captured, `convoy_bucket_export`)."""
        if getattr(self, "_collective_forward", False):
            return None
        def bank_of(name):
            return getattr(self, name, None) or {}
        if sampling_cohort is None:
            if mla_active:
                bank = bank_of("_graphs_mla")
            elif cascade_active:
                bank = bank_of("_graphs_cascade")
            else:
                bank = bank_of("_graphs_fi" if flashinfer_active else "_graphs")
            return tuple(bank) if bank else None
        base = bank_of("_graphs_fi" if flashinfer_active else "_graphs")
        if not base:
            return None
        store = self._sampling_store(flashinfer_active, sampling_cohort == ROW_SAMPLING_COHORT)
        return tuple(set(base) | set(store or ()))

    def _stage_inputs(self, bucket: int) -> None:
        """Copy the int32 C++ buffers into the int64 mirrors the model still needs (eager, before
        the replay). One copy (`positions`) for a Llama-family model, six for the others."""
        for name in self._mirrors:
            n = bucket + 1 if name == "query_start_loc" else bucket
            getattr(self, f"_in_{name}")[:n].copy_(getattr(self, f"_i32_{name}")[:n])

    @contextlib.contextmanager
    def _own_attention_planned(self, bucket: int, live: tuple[int, int] | None = None):
        """For a model that plans its own attention: mount its graph-mode runners and plan them
        on the first `bucket` rows of the static int64 buffers, for the capture or replay inside
        the block. The plan runs on the current stream, before the graph. The runners are sized
        by this runner's largest bucket (`max_batch_size`) and block-table width, and one pair
        serves every bucket (`TndGptOssForCausalLM._graph_sink_runners` says why that is safe).

        ``live = (first, n)``: a replay of rows ``[first, first + n)`` of the step the model
        runner bound (gpt-oss's window ring copies those rows into its persistent ring buffers,
        `TndGptOssForCausalLM.graph_ring_step`). ``None``: a capture or a dummy-row replay, whose
        ring rows are seeds that write nothing."""
        with self.model.graph_attention(self.kv_cache, self.max_batch_size,
                                        self.max_blocks_per_seq, rows=bucket, live=live):
            self.model.prepare_step(
                self.kv_cache, self._in_block_table[:bucket], self._in_seq_lens[:bucket],
                self._in_query_start_loc[:bucket + 1])
            yield

    def _capture(self, bucket: int) -> None:
        """Warmup + capture a CUDA graph for this batch-size bucket."""
        logger.info(f"Capturing CUDA graph for bucket={bucket}")

        token_ids = self._in_token_ids[:bucket]
        positions = self._in_positions[:bucket]
        slot_mapping = self._in_slot_mapping[:bucket]
        block_table = self._in_block_table[:bucket]
        seq_lens = self._in_seq_lens[:bucket]
        query_start_loc = self._in_query_start_loc[:bucket + 1]

        # Seed with valid dummy data (seq_lens=1 so kernel reads 1 token from block 0).
        # slot_mapping=-1 makes reshape_and_cache a no-op during warmup+capture
        # (the kernel has a `if (slot < 0) return;` guard). Without this, the
        # warmup/capture forwards write dummy KV into block 0 slot 0 — and since
        # graph capture is LAZY (fired on the first real decode, after prefill has
        # already written the prompt into block 0), that corrupts the live
        # request's first-token KV and the decode degenerates into garbage. At
        # replay, populate() overwrites slot_mapping with the real per-step slots,
        # so the captured reshape_and_cache writes correctly.
        with torch.no_grad():
            token_ids.fill_(1)
            positions.fill_(0)
            slot_mapping.fill_(-1)
            block_table.fill_(0)
            seq_lens.fill_(1)
            # query_start_loc = [0, 1, 2, ..., bucket]
            query_start_loc.copy_(torch.arange(bucket + 1, device=self.device, dtype=query_start_loc.dtype))

        forward_kwargs = dict(
            token_ids=token_ids,
            positions=positions,
            kv_cache=self.kv_cache,
            slot_mapping=slot_mapping,
            block_table=block_table,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            num_decodes=bucket,
            num_prefills=0,
            max_seq_len=0,
        )

        # A model that plans its own attention is planned on the seed rows above
        # (block 0, length 1, one token each) before the warmup; nullcontext otherwise.
        with (self._own_attention_planned(bucket) if self._own_attention
              else contextlib.nullcontext()):
            # Warmup on a side stream (required by torch.cuda.graph semantics).
            stream = warmup_stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._forward_and_sample(bucket, **forward_kwargs)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            # Capture into the shared pool. v24 captures forward + greedy sample
            # as one graph; the static outputs are next_tokens / finished_i32.
            graph = torch.cuda.CUDAGraph()
            with graph_capture(graph, pool=self._pool):
                self._forward_and_sample(bucket, **forward_kwargs)

        self._graphs[bucket] = graph

    def _capture_cascade(self, bucket: int) -> None:
        """Warmup + capture a CUDA graph for cascade-active decode at this bucket."""
        logger.info(f"Capturing cascade CUDA graph for bucket={bucket}")

        token_ids = self._in_token_ids[:bucket]
        positions = self._in_positions[:bucket]
        slot_mapping = self._in_slot_mapping[:bucket]
        block_table = self._in_block_table[:bucket]
        seq_lens = self._in_seq_lens[:bucket]
        query_start_loc = self._in_query_start_loc[:bucket + 1]

        with torch.no_grad():
            token_ids.fill_(1)
            positions.fill_(0)
            slot_mapping.fill_(-1)
            block_table.fill_(0)
            seq_lens.fill_(1)
            query_start_loc.copy_(torch.arange(bucket + 1, device=self.device, dtype=query_start_loc.dtype))

        forward_kwargs = dict(
            token_ids=token_ids,
            positions=positions,
            kv_cache=self.kv_cache,
            slot_mapping=slot_mapping,
            block_table=block_table,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            num_decodes=bucket,
            num_prefills=0,
            max_seq_len=0,
        )

        # Temporarily route attention.py to use cascade graph buffers during capture.
        self.kv_cache._cascade_graph_active = True
        self.kv_cache._cascade_graph_max_blocks = self.max_blocks_per_seq
        self.kv_cache._dev_num_cascade_blocks = self._dev_num_cascade_blocks
        self.kv_cache._dev_common_block_table = self._dev_common_block_table

        try:
            # Warmup on a side stream
            stream = warmup_stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._forward_and_sample(bucket, **forward_kwargs)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            # Capture into the shared pool
            graph = torch.cuda.CUDAGraph()
            with graph_capture(graph, pool=self._pool):
                self._forward_and_sample(bucket, **forward_kwargs)
            self._graphs_cascade[bucket] = graph
        finally:
            self.kv_cache._cascade_graph_active = False

    def _build_fi_runner(self, bucket: int) -> "FlashInferDecodeRunner":
        """Construct (or reuse) a graph-mode FlashInfer runner for this bucket."""
        if bucket in self._fi_runners:
            return self._fi_runners[bucket]
        from tnd.flashinfer_attention import FlashInferDecodeRunner
        t = self._fi_template
        assert t is not None, "FI runner requested but no template configured"
        runner = FlashInferDecodeRunner(
            max_num_seqs=bucket,
            max_blocks_per_seq=self.max_blocks_per_seq,
            page_size=t.page_size,
            num_qo_heads=t.num_qo_heads,
            num_kv_heads=t.num_kv_heads,
            head_dim=t.head_dim,
            dtype=t.dtype,
            device=self.device,
            enable_cuda_graph=True,
            shared_workspace=self._fi_shared_workspace,
            # Design §2.6: thread the template's KV storage dtype so fp8
            # buckets plan() with kv_data_type=float8_e4m3fn and run_only()
            # bakes k_scale/v_scale floats at capture time. For fp16/auto the
            # template's _kv_dtype equals its compute dtype, which resolves to
            # the same plan() args as before this attr existed.
            kv_dtype=getattr(t, "_kv_dtype", None),
        )
        self._fi_runners[bucket] = runner
        return runner

    def _capture_fi(self, bucket: int) -> None:
        """Warmup + capture a CUDA graph for FlashInfer-active decode at this bucket.

        The captured graph routes the model's attention layers through
        `flashinfer_runner.run_only()`. The wrapper's CSR buffers (indptr,
        indices, last_page_len) live at fixed addresses inside the bucket
        runner — replay just rewrites those buffers via prepare()."""
        if self._fi_template is None:
            raise RuntimeError("Cannot capture FI graph: no flashinfer_template")

        logger.info(f"Capturing FlashInfer CUDA graph for bucket={bucket}")

        runner = self._build_fi_runner(bucket)

        token_ids = self._in_token_ids[:bucket]
        positions = self._in_positions[:bucket]
        slot_mapping = self._in_slot_mapping[:bucket]
        block_table = self._in_block_table[:bucket]
        seq_lens = self._in_seq_lens[:bucket]
        query_start_loc = self._in_query_start_loc[:bucket + 1]

        # Max possible seq_len ensures FlashInfer's wrapper.plan() configures
        # the workspace for the maximum capacity, enabling safe reuse during replay.
        capture_seq_len = self.max_blocks_per_seq * self.kv_cache.block_size

        # Seed dummy data. seq_lens must exceed _FLASHINFER_MIN_SEQ_LEN so
        # attention.py dispatches to FlashInfer during capture; block_table
        # entries point at block 0 (valid placeholder; KV contents irrelevant
        # since the wrapper only reads what plan() told it to).
        with torch.no_grad():
            token_ids.fill_(1)
            # Clamp the seed position to the RoPE cache length (seq_lens keep
            # capture_seq_len for plan() sizing). See _capture_seed_position.
            positions.fill_(self._capture_seed_position(capture_seq_len))
            slot_mapping.fill_(-1)  # no-op KV write during capture (slot<0 guard); see _capture
            block_table.fill_(0)
            seq_lens.fill_(capture_seq_len)
            query_start_loc.copy_(
                torch.arange(bucket + 1, device=self.device, dtype=query_start_loc.dtype))

        # Set up FlashInfer plan with int32 versions on the bucket runner.
        bt_i32 = block_table.to(torch.int32)
        sl_i32 = seq_lens.to(torch.int32)
        runner.prepare(bt_i32, sl_i32)

        forward_kwargs = dict(
            token_ids=token_ids,
            positions=positions,
            kv_cache=self.kv_cache,
            slot_mapping=slot_mapping,
            block_table=block_table,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            num_decodes=bucket,
            num_prefills=0,
            max_seq_len=capture_seq_len,
        )

        # Temporarily route attention.py through the bucket runner.
        original_runner = getattr(self.kv_cache, "_flashinfer_runner", None)
        self.kv_cache._flashinfer_runner = runner
        try:
            # Warmup on a side stream (required by torch.cuda.graph semantics).
            stream = warmup_stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._forward_and_sample(bucket, **forward_kwargs)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with graph_capture(graph, pool=self._pool):
                self._forward_and_sample(bucket, **forward_kwargs)

            self._graphs_fi[bucket] = graph
        finally:
            self.kv_cache._flashinfer_runner = original_runner
            # Invalidate the bucket runner's plan so any next replay re-prepares.
            runner._plan_valid = False

    def _build_mla_runner(self, bucket: int) -> "FlashInferMLADecodeRunner":
        """Construct (or reuse) a graph-mode MLA decode runner for this bucket.

        Parallels _build_fi_runner but for the MLA latent path: the runner wraps
        flashinfer.mla.BatchMLAPagedAttentionWrapper(use_cuda_graph=True) over
        persistent qo/kv CSR + kv_len buffers, and uses the MLA attribute schema
        (num_heads / kv_lora_rank / qk_rope_head_dim) instead of the standard
        num_qo_heads / num_kv_heads / head_dim.
        """
        if bucket in self._mla_runners:
            return self._mla_runners[bucket]
        from tnd.flashinfer_attention import FlashInferMLADecodeRunner
        t = self._mla_template
        assert t is not None, "MLA runner requested but no template configured"
        runner = FlashInferMLADecodeRunner(
            max_num_seqs=bucket,
            max_blocks_per_seq=self.max_blocks_per_seq,
            page_size=t.page_size,
            num_heads=t.num_heads,
            kv_lora_rank=t.kv_lora_rank,
            qk_rope_head_dim=t.qk_rope_head_dim,
            dtype=t.dtype,
            device=self.device,
            enable_cuda_graph=True,
            shared_workspace=self._mla_shared_workspace,
        )
        self._mla_runners[bucket] = runner
        return runner

    def _capture_mla(self, bucket: int) -> None:
        """Warmup + capture a CUDA graph for MLA-active decode at this bucket.

        Mirrors _capture_fi: routes the DeepSeek MLA layers through the bucket
        runner's run_only() (mounted on kv_cache._mla_runner) whose persistent
        CSR/out buffers live at fixed addresses; replay rewrites them via
        prepare(). MLA prepare() needs the model's sm_scale (1/sqrt(P+R) ×
        mscale²) — the FlashInfer MLA plan bakes sm_scale at plan time."""
        if self._mla_template is None:
            raise RuntimeError("Cannot capture MLA graph: no mla_template")

        logger.info(f"Capturing MLA CUDA graph for bucket={bucket}")

        runner = self._build_mla_runner(bucket)
        mla_scale = getattr(self.model, "sm_scale", None)

        token_ids = self._in_token_ids[:bucket]
        positions = self._in_positions[:bucket]
        slot_mapping = self._in_slot_mapping[:bucket]
        block_table = self._in_block_table[:bucket]
        seq_lens = self._in_seq_lens[:bucket]
        query_start_loc = self._in_query_start_loc[:bucket + 1]

        capture_seq_len = self.max_blocks_per_seq * self.kv_cache.block_size

        with torch.no_grad():
            token_ids.fill_(1)
            # Clamp the seed position to the RoPE cache length (seq_lens keep
            # capture_seq_len for plan() sizing). See _capture_seed_position.
            positions.fill_(self._capture_seed_position(capture_seq_len))
            slot_mapping.fill_(-1)  # no-op MLA KV write during capture (slot<0 guard)
            block_table.fill_(0)
            seq_lens.fill_(capture_seq_len)
            query_start_loc.copy_(
                torch.arange(bucket + 1, device=self.device, dtype=query_start_loc.dtype))

        bt_i32 = block_table.to(torch.int32)
        sl_i32 = seq_lens.to(torch.int32)
        runner.prepare(bt_i32, sl_i32, scale=mla_scale)

        forward_kwargs = dict(
            token_ids=token_ids,
            positions=positions,
            kv_cache=self.kv_cache,
            slot_mapping=slot_mapping,
            block_table=block_table,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            num_decodes=bucket,
            num_prefills=0,
            max_seq_len=capture_seq_len,
        )

        # Temporarily route the DeepSeek layers' run_only() through the bucket runner.
        original_runner = getattr(self.kv_cache, "_mla_runner", None)
        self.kv_cache._mla_runner = runner
        try:
            stream = warmup_stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._forward_and_sample(bucket, **forward_kwargs)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with graph_capture(graph, pool=self._pool):
                self._forward_and_sample(bucket, **forward_kwargs)

            self._graphs_mla[bucket] = graph
        finally:
            self.kv_cache._mla_runner = original_runner
            runner._plan_valid = False

    def _sampling_store(self, flashinfer: bool, rows: bool) -> dict:
        """The dict holding sampling captures of one kind, by bucket."""
        if rows:
            return self._row_sampling_graphs_fi if flashinfer else self._row_sampling_graphs
        return self._sampling_graphs_fi if flashinfer else self._sampling_graphs

    def _drop_sampling_graphs(self) -> None:
        """Drop captured sampling-cohort graphs so the next replay recaptures
        for the new cohort. Called on cohort transition.

        CUDAGraph instances release their captured CUDA memory when GC'd.
        Forcing immediate finalisation here keeps GPU memory bounded — at
        any time we hold at most one sampling cohort's worth of captures.
        """
        self._sampling_graphs.clear()
        self._sampling_graphs_fi.clear()
        self._sampling_graphs_mla.clear()
        self._sampling_cohort = None
        self._cohort_filled = None

    def _capture_sampling(
        self,
        bucket: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
    ) -> None:
        """Warmup + capture a v1-path graph for a non-greedy sampling cohort."""
        logger.info(
            f"Capturing sampling CUDA graph for bucket={bucket} "
            f"T={temperature} top_p={top_p} top_k={top_k} min_p={min_p}"
        )

        token_ids = self._in_token_ids[:bucket]
        positions = self._in_positions[:bucket]
        slot_mapping = self._in_slot_mapping[:bucket]
        block_table = self._in_block_table[:bucket]
        seq_lens = self._in_seq_lens[:bucket]
        query_start_loc = self._in_query_start_loc[:bucket + 1]

        with torch.no_grad():
            token_ids.fill_(1)
            positions.fill_(0)
            slot_mapping.fill_(-1)  # no-op KV write during capture (slot<0 guard); see _capture
            block_table.fill_(0)
            seq_lens.fill_(1)
            query_start_loc.copy_(
                torch.arange(bucket + 1, device=self.device, dtype=query_start_loc.dtype))

        forward_kwargs = dict(
            token_ids=token_ids,
            positions=positions,
            kv_cache=self.kv_cache,
            slot_mapping=slot_mapping,
            block_table=block_table,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            num_decodes=bucket,
            num_prefills=0,
            max_seq_len=0,
        )

        if temperature is not None and _cops.available("fused_sample"):
            self._populate_cohort_sampling(temperature, top_p, top_k, min_p, bucket)

        # Same planning as `_capture` for a model that plans its own attention.
        with (self._own_attention_planned(bucket) if self._own_attention
              else contextlib.nullcontext()):
            stream = warmup_stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._forward_and_sample_with_temp(
                        bucket, temperature, top_p, top_k, min_p, **forward_kwargs,
                    )
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with graph_capture(graph, pool=self._pool):
                self._forward_and_sample_with_temp(
                    bucket, temperature, top_p, top_k, min_p, **forward_kwargs,
                )

        self._sampling_store(False, temperature is None)[bucket] = graph

    def _capture_sampling_fi(
        self,
        bucket: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
    ) -> None:
        """Warmup + capture a FlashInfer-path graph for a non-greedy cohort."""
        if self._fi_template is None:
            raise RuntimeError(
                "Cannot capture sampling FI graph: no flashinfer_template")

        logger.info(
            f"Capturing sampling FlashInfer CUDA graph for bucket={bucket} "
            f"T={temperature} top_p={top_p} top_k={top_k} min_p={min_p}"
        )
        runner = self._build_fi_runner(bucket)

        token_ids = self._in_token_ids[:bucket]
        positions = self._in_positions[:bucket]
        slot_mapping = self._in_slot_mapping[:bucket]
        block_table = self._in_block_table[:bucket]
        seq_lens = self._in_seq_lens[:bucket]
        query_start_loc = self._in_query_start_loc[:bucket + 1]

        capture_seq_len = self.max_blocks_per_seq * self.kv_cache.block_size

        with torch.no_grad():
            token_ids.fill_(1)
            # Clamp the seed position to the RoPE cache length (seq_lens keep
            # capture_seq_len for plan() sizing). See _capture_seed_position.
            positions.fill_(self._capture_seed_position(capture_seq_len))
            slot_mapping.fill_(-1)  # no-op KV write during capture (slot<0 guard); see _capture
            block_table.fill_(0)
            seq_lens.fill_(capture_seq_len)
            query_start_loc.copy_(
                torch.arange(bucket + 1, device=self.device, dtype=query_start_loc.dtype))

        bt_i32 = block_table.to(torch.int32)
        sl_i32 = seq_lens.to(torch.int32)
        runner.prepare(bt_i32, sl_i32)

        forward_kwargs = dict(
            token_ids=token_ids,
            positions=positions,
            kv_cache=self.kv_cache,
            slot_mapping=slot_mapping,
            block_table=block_table,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            num_decodes=bucket,
            num_prefills=0,
            max_seq_len=capture_seq_len,
        )

        if temperature is not None and _cops.available("fused_sample"):
            self._populate_cohort_sampling(temperature, top_p, top_k, min_p, bucket)

        original_runner = getattr(self.kv_cache, "_flashinfer_runner", None)
        self.kv_cache._flashinfer_runner = runner
        try:
            stream = warmup_stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._forward_and_sample_with_temp(
                        bucket, temperature, top_p, top_k, min_p, **forward_kwargs,
                    )
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with graph_capture(graph, pool=self._pool):
                self._forward_and_sample_with_temp(
                    bucket, temperature, top_p, top_k, min_p, **forward_kwargs,
                )
            self._sampling_store(True, temperature is None)[bucket] = graph
        finally:
            self.kv_cache._flashinfer_runner = original_runner
            runner._plan_valid = False

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    @property
    def captured_buckets(self) -> tuple[int, ...]:
        """Buckets that actually hold a graph, for the family in use.

        Not `self.buckets` — that is what was REQUESTED. Capture can fail per
        bucket and each family swallows its own failure with a warning (see
        `capture_all`), so requested and captured differ exactly when something
        went wrong. On 2026-08-11 a FlashInfer workspace overflow dropped bucket
        256 that way and every decode above 128 ran eager; the caller that
        needed to know read the DEFAULT bucket tuple instead and could not see
        it. Read this, never `buckets`, when the question is "will a batch of N
        be graph-executed".
        """
        if self._mla_template is not None:
            got = self._graphs_mla
        elif self._fi_template is not None:
            got = self._graphs_fi
        else:
            got = self._graphs
        return tuple(sorted(got))

    def capture_all(self, barrier=None) -> None:
        """Pre-capture graphs for all buckets (reverse order for memory efficiency).

        ``barrier(bucket)`` — when given — is called after each bucket is
        captured. Under TP this is the host all-ranks barrier (plan task T6):
        NCCL graph capture needs an identical op sequence on every rank, so a
        rank that races ahead into the next bucket's warmup collectives while a
        peer is still capturing would HANG rather than fail. ``None`` (the
        single-process default) keeps this path byte-identical.
        """
        # The v1/built-in path captures the model forward through the paged
        # attention kernel. For an MLA model the DeepSeek layer ALWAYS routes
        # through _mla_runner.run_only (there is no built-in fallback), so a v1
        # capture would call run_only() without a plan -> assert. MLA models use
        # only _graphs_mla; skip the v1 capture for them.
        #
        # Each family's per-bucket capture is isolated in its own try/except
        # the v1 path's shared-memory ceiling is driven by
        # max_num_blocks_per_seq (a static per-engine constant), not bucket
        # size, so on a long-max-context model it fails identically for every
        # v1 bucket. Before this fix, that failure was raised straight out of
        # capture_all(), aborting the whole function -- including the
        # FlashInfer/MLA loops below, which don't share the v1 failure mode
        # and would otherwise have captured cleanly. That left _graphs_fi
        # empty even with FlashInfer active, forcing every bucket into the
        # lazy-capture-during-serving fallback on the first live request --
        # a path this module's own warmup comment already documents as unsafe
        # (corrupts in-flight KV) and which segfaulted under Python 3.12.
        # Isolating each family's failures lets FlashInfer/MLA warm up
        # normally regardless of whether the v1 family can warm up at all.
        # The v1 bank's smem need is the same for every bucket: decide it once
        # log one line, and skip the bank rather than fail and warn per bucket.
        v1_unfit = (_v1_bank_unfit_reason(self) if self._mla_template is None else None)
        if v1_unfit is not None and not getattr(self, "_v1_unfit_logged", False):
            self._v1_unfit_logged = True
            logger.warning(
                "Skipping the v1 CUDA-graph bank (%d buckets): %s. %s", len(self.buckets),
                v1_unfit,
                "Decode graphs come from the FlashInfer bank; a step outside it runs eager."
                if self._fi_template is not None else
                "No decode graph is captured (no FlashInfer bank).")
        if self._mla_template is None and v1_unfit is None:
            for bucket in reversed(self.buckets):
                if self._capture_poisoned:
                    break
                if bucket not in self._graphs:
                    try:
                        self._capture(bucket)
                    except Exception as e:
                        if self._note_capture_failure(bucket, "v1", e):
                            logger.error(
                                "v1 CUDA graph capture failed for bucket=%d "
                                "and the shared graph pool is still recording "
                                "(%s). The pool was never released by the "
                                "failed capture, so every remaining bucket "
                                "would fail the same way and eager decode "
                                "will raise in the sampler. Abandoning "
                                "capture. Root cause: %s",
                                bucket, e, self._capture_root_error,
                            )
                            break
                        logger.warning(
                            "v1 CUDA graph capture failed for bucket=%d (%s); "
                            "this bucket has no pre-captured v1 graph and "
                            "will fall back to the lazy-capture-during-serving "
                            "path if a non-FlashInfer request needs it (the "
                            "v1 shared-memory ceiling). FlashInfer/MLA graph families are "
                            "captured independently and are unaffected.",
                            bucket, e,
                        )
                        continue
                    if barrier is not None:
                        barrier(bucket)
        if self._fi_template is not None:
            for bucket in reversed(self.buckets):
                if self._capture_poisoned:
                    break
                if bucket not in self._graphs_fi:
                    try:
                        self._capture_fi(bucket)
                    except Exception as e:
                        if self._note_capture_failure(bucket, "FlashInfer", e):
                            logger.error(
                                "FlashInfer CUDA graph capture failed for "
                                "bucket=%d and the shared graph pool is still "
                                "recording (%s). Abandoning capture; the pool "
                                "is unusable for every family. Root cause: %s",
                                bucket, e, self._capture_root_error,
                            )
                            break
                        logger.warning(
                            "FlashInfer CUDA graph capture failed for "
                            "bucket=%d (%s); this bucket falls back to lazy "
                            "capture during serving.", bucket, e,
                        )
                        continue
                    if barrier is not None:
                        barrier(bucket)
        if self._mla_template is not None:
            for bucket in reversed(self.buckets):
                if self._capture_poisoned:
                    break
                if bucket not in self._graphs_mla:
                    try:
                        self._capture_mla(bucket)
                    except Exception as e:
                        if self._note_capture_failure(bucket, "MLA", e):
                            logger.error(
                                "MLA CUDA graph capture failed for bucket=%d "
                                "and the shared graph pool is still recording "
                                "(%s). Abandoning capture; the pool is "
                                "unusable for every family. Root cause: %s",
                                bucket, e, self._capture_root_error,
                            )
                            break
                        logger.warning(
                            "MLA CUDA graph capture failed for bucket=%d "
                            "(%s); this bucket falls back to lazy capture "
                            "during serving.", bucket, e,
                        )
                        continue
                    if barrier is not None:
                        barrier(bucket)

    def rewarm_fi_after_scale_update(self, barrier=None) -> None:
        """Recapture the FI graph banks after an fp8 scale change, OFF the hot path.

        fp8 FI-bucket graphs bake k_scale/v_scale floats at capture time
        (design §2.6). Startup order is capture_all() (bakes scale=1.0) then
        calibration (bumps scales_version), so without this call the first
        live decode pays the version-check invalidation and lazily recaptures
        DURING serving — a TTFT spike per bucket and a re-entry into the
        lazy-capture-during-serving regime the init-time warmup exists to
        avoid. Call after any update_scales(); no-op unless the cache is fp8.
        """
        if not self._fi_is_fp8_kv or self._fi_template is None:
            return
        self._graphs_fi.clear()
        self._sampling_graphs_fi.clear()
        self._row_sampling_graphs_fi.clear()
        self._fi_captured_scales_version = getattr(
            self.kv_cache, "scales_version", 0
        )
        # capture_all() skips buckets already present, so only the cleared FI
        # banks recapture; v1/MLA banks are untouched.
        #
        # inference_mode is REQUIRED here, not inherited from the caller: the
        # init-time warmup runs capture_all() under torch.inference_mode()
        # (model_runner.py), so the cached per-bucket FI runners' static
        # buffers are inference tensors — a recapture from a merely-no_grad
        # caller (calibrate_kv_scales) would crash in prepare()'s in-place
        # copy_ ("Inplace update to inference tensor outside InferenceMode").
        with torch.inference_mode():
            # Same barrier discipline as the initial warmup: this is a real
            # recapture, so under TP the ranks must not race here either. The
            # caller passes its barrier through.
            self.capture_all(barrier=barrier)

    def run(
        self,
        token_ids_cpu: np.ndarray,
        positions_cpu: np.ndarray,
        slot_mapping_cpu: np.ndarray,
        block_table_cpu: np.ndarray,
        seq_lens_cpu: np.ndarray,
        query_start_loc_cpu: np.ndarray,
        sample_indices_cpu: np.ndarray,
        logit_bitmasks_cpu: np.ndarray | None = None,
        flashinfer_active: bool = False,
        mla_active: bool = False,
        sampling_cohort: tuple[float, float, int, float] | None = None,
        row_sampling_cpu: dict | None = None,
        in_flight: tuple | None = None,
        cascade_active: bool = False,
        common_block_table_cpu: np.ndarray | None = None,
        num_cascade_blocks: int = 0,
        _bucket: int | None = None,
        plan=None,
        spec_slots_cpu: np.ndarray | None = None,   # each row's MTP slot (_populate_spec_slots)
        _first_row: int = 0,
        _dummy_rows: bool = False,
        grammar_active: bool | None = None,
        block_table_cols: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Populate static buffers, replay graph, return next_tokens + finished.

        Args:
            *_cpu: numpy int32 arrays (typically views into C++ pinned buffers
                   from EngineCore.step()). First dim = num_reqs (= num_decodes).
            flashinfer_active: when True, dispatches to the FlashInfer-path
                graph (`_graphs_fi[bucket]`) and runs `prepare()` on the
                bucket's FI runner before replay. When False, dispatches to
                the v1-path graph (`_graphs[bucket]`).
            sampling_cohort: when None, runs the captured greedy graph (legacy
                v24 behaviour: argmax + EOS check inside the graph). When
                supplied as `(temperature, top_p, top_k, min_p)`, runs the
                captured non-greedy sampling chain (softmax -> optional
                top-k/top-p/min-p -> multinomial -> EOS check). On cohort
                transition the previous sampling captures are dropped before
                the new one is captured. ROW_SAMPLING_COHORT runs the per-row
                chain and requires `row_sampling_cpu`.
            in_flight: async serve loop only. `(flat_idx, slots, store)`:
                the token at each `flat_idx` is still on the device, in
                `store[slots]` (the last-token store), and is written into the
                input before replay.
            row_sampling_cpu: the step's per-row host arrays (`temperature`,
                `top_p`, `top_k`, `min_p`), copied into the `_row_*` static
                buffers before replay. Only with ROW_SAMPLING_COHORT.
            plan: the step's `tnd.graph_family.StepPlan` when its decode part
                belongs to this runner's family: the buckets to replay (the
                C++ planner's cover). Greedy steps on the priced bank execute it;
                any other step replays the smallest bucket that holds it.
            _first_row: the first row of the step these rows are (`_run_split`'s pieces).
                A model that plans its own attention reads per-step state bound for the
                whole step (gpt-oss's window ring) and needs the offset.
            _dummy_rows: every row is a dummy (`measure_replay_costs`); such a model seeds
                its own per-step state instead of reading the bound step's.

        Returns:
            (next_tokens, finished_i32): each shape [num_reqs] int32 view of
            the static output buffers. `finished_i32` is 0/1; treat as bool.
        """
        num_reqs = int(token_ids_cpu.shape[0])
        # Compatibility check: cascade_active is incompatible with flashinfer_active, mla_active, and non-greedy sampling
        # A model that plans its own attention never reads the cascade buffers (gpt-oss's layers
        # run its sink runners), and the cascade bank is never captured for it.
        if cascade_active:
            if (flashinfer_active or mla_active or (sampling_cohort is not None)
                    or self._own_attention):
                cascade_active = False

        if num_reqs <= 0:
            raise ValueError("CUDAGraphRunner.run: empty batch")
        if num_reqs > self.max_batch_size:
            raise ValueError(
                f"CUDAGraphRunner.run: num_reqs={num_reqs} > max={self.max_batch_size}")

        # The smallest bucket the bank this step replays from HOLDS (`_replay_bank`), not the
        # smallest one requested: a requested bucket the load did not record would send the
        # step eager although a captured bucket above it holds the rows (padding below).
        bucket = (self._select_bucket(num_reqs, self._replay_bank(
                      flashinfer_active, mla_active, cascade_active, sampling_cohort))
                  if _bucket is None else int(_bucket))
        # None: a replay the planner's family does not price (a sampling graph, the
        # cascade bank, another attention bank). Its timing would land on the
        # priced bank's recording, so the caller drops the sample.
        self.last_route = None
        # THE PLAN: the buckets the C++ planner chose (several replays when padding
        # one bucket costs more). Greedy decode steps on the priced bank only (one
        # token per row, no in-flight tokens, no cascade; the sampling graphs do not
        # split): each piece is this same call on a slice of the rows.
        if (_bucket is None and plan is not None and sampling_cohort is None
                and in_flight is None and not cascade_active
                and (bool(flashinfer_active), bool(mla_active)) == self._plan_bank):
            self.last_route = 2             # graph_family.RECUP: the smallest bucket that holds it
            cover = tuple(self._slot_bucket[s] for s in plan.decode_pieces())
            bank = (self._graphs_mla if mla_active
                    else self._graphs_fi if flashinfer_active else self._graphs)
            if cover and all(b in bank for b in cover):
                self.last_route = plan.decode_route
                if len(cover) > 1:
                    return self._run_split(
                        cover, token_ids_cpu, positions_cpu, slot_mapping_cpu, block_table_cpu,
                        seq_lens_cpu, query_start_loc_cpu, sample_indices_cpu,
                        logit_bitmasks_cpu, flashinfer_active, mla_active, spec_slots_cpu)
                bucket = cover[0]

        if mla_active and sampling_cohort is not None:
            # v1: MLA graph is greedy-only. model_runner keeps non-greedy MLA on
            # the eager path, so this combination should never reach here.
            raise ValueError(
                "MLA CUDA-graph is greedy-only in v1; non-greedy MLA must use "
                "the eager path (model_runner should not set mla_active here)."
            )

        # Design §2.6: fp8 FI-bucket graphs bake k_scale/v_scale at capture
        # time. If calibrate_kv / update_scales() moved scales_version past
        # what was live at the last FI capture, every existing FI graph
        # (greedy + sampling) has stale scales baked in — drop the whole bank
        # so the miss-check below lazily recaptures whichever bucket is used
        # next. O(1) int compare; short-circuits before touching
        # scales_version at all for fp16/auto (self._fi_is_fp8_kv is False).
        if flashinfer_active and self._fi_is_fp8_kv:
            _cur_scales_version = self.kv_cache.scales_version
            if _cur_scales_version != self._fi_captured_scales_version:
                logger.info(
                    "kv scales_version changed (%s -> %s); dropping FI CUDA "
                    "graphs for recapture",
                    self._fi_captured_scales_version, _cur_scales_version,
                )
                self._graphs_fi.clear()
                self._sampling_graphs_fi.clear()
                self._row_sampling_graphs_fi.clear()
                self._fi_captured_scales_version = _cur_scales_version

        if sampling_cohort is None:
            if mla_active:
                graphs = self._graphs_mla
                if bucket not in graphs:
                    # NO LAZY CAPTURE. Pre-capture happens at init (model_runner
                    # runs capture_all() before serving); a bucket missing here
                    # means its warmup capture FAILED. Capturing now -- on a
                    # live step, with dummy rows landing in block 0 -- is the
                    # documented KV-corruption hazard (the module's own warmup
                    # comment calls it "unsafe (corrupts in-flight KV)",
                    # segfaulted under Python 3.12). Raise instead: model_runner
                    # wraps run() in try/except and falls that whole step back
                    # to eager, which is always correct.
                    raise RuntimeError(
                        f"CUDA-graph bucket {bucket} (MLA) was not "
                        f"pre-captured; refusing in-serving lazy capture "
                        f"(KV-corruption hazard). Run the step eager.")
            elif cascade_active:
                graphs = self._graphs_cascade
                if bucket not in graphs:
                    raise RuntimeError(
                        f"CUDA-graph bucket {bucket} (cascade) was not "
                        f"pre-captured; refusing in-serving lazy capture "
                        f"(KV-corruption hazard). Run the step eager.")
            else:
                graphs = self._graphs_fi if flashinfer_active else self._graphs
                if bucket not in graphs:
                    if flashinfer_active:
                        raise RuntimeError(
                            f"CUDA-graph bucket {bucket} (FlashInfer) was not "
                            f"pre-captured; refusing in-serving lazy capture "
                            f"(KV-corruption hazard). Run the step eager.")
                    else:
                        raise RuntimeError(
                            f"CUDA-graph bucket {bucket} (v1) was not "
                            f"pre-captured; refusing in-serving lazy capture "
                            f"(KV-corruption hazard). Run the step eager.")
        else:
            # NO LAZY SAMPLING CAPTURE WHEN THE FORWARD HOLDS A COLLECTIVE.
            # Sampling graphs are captured on first use: two warmup forwards
            # and one captured forward, on THIS rank only. Each forward enters
            # the EP dispatch (or TP all-reduce), and the other ranks are not
            # running the same forwards, so this rank blocks in the collective
            # and never returns. V4-Flash EP8 on Nebius, 2026-09-24: rank 5
            # logged "Capturing sampling CUDA graph for bucket=16 T=1.0" and
            # the convoy aborted every rank 30 s later. Raise instead;
            # model_runner runs the step eager, which enters the collective in
            # step with the other ranks.
            if self._collective_forward:
                raise RuntimeError(
                    "refusing lazy sampling-graph capture: the forward holds an "
                    "EP/TP collective the other ranks will not join. Run the "
                    "step eager.")
            # Cohort transition: drop the previous sampling captures so we
            # never hold more than one cohort's worth of graphs in GPU memory.
            # The per-row graphs are not a cohort and are never dropped here.
            rows_mode = sampling_cohort == ROW_SAMPLING_COHORT
            if (
                not rows_mode
                and self._sampling_cohort is not None
                and self._sampling_cohort != sampling_cohort
            ):
                logger.info(
                    "Sampling cohort changed %s -> %s; dropping captured graphs",
                    self._sampling_cohort, sampling_cohort,
                )
                self._drop_sampling_graphs()

            temperature, top_p, top_k, min_p = sampling_cohort
            graphs = self._sampling_store(flashinfer_active, rows_mode)
            if bucket not in graphs:
                if flashinfer_active:
                    self._capture_sampling_fi(
                        bucket, temperature, top_p, top_k, min_p,
                    )
                else:
                    self._capture_sampling(
                        bucket, temperature, top_p, top_k, min_p,
                    )
                if not rows_mode:
                    self._sampling_cohort = sampling_cohort

        # Convert numpy → int32 CPU torch.Tensor (zero-copy when dtype matches).
        def _to_i32(arr: np.ndarray) -> torch.Tensor:
            a = np.asarray(arr)
            if a.dtype != np.int32:
                a = a.astype(np.int32)
            t = torch.from_numpy(a)
            return t if t.is_contiguous() else t.contiguous()

        logit_bitmasks_cpu = self._bitmask_to_copy(logit_bitmasks_cpu, grammar_active)
        # C++ populate fuses all H2D copies onto the current stream.
        self._buffers.populate(
            _to_i32(token_ids_cpu),
            _to_i32(positions_cpu),
            _to_i32(slot_mapping_cpu),
            _to_i32(block_table_cpu),
            _to_i32(seq_lens_cpu),
            _to_i32(query_start_loc_cpu),
            _to_i32(sample_indices_cpu),
            # No bitmask to copy: an empty int32 tensor, not None. The torch binding takes a
            # Tensor and checks it (`torch_bindings.cpp` `CUDAGraphBuffersTorch::populate`), so
            # None would throw there; an empty tensor's data pointer is null, which
            # `CUDAGraphBuffers::populate` reads as "skip the copy and the tail fill".
            _to_i32(logit_bitmasks_cpu) if logit_bitmasks_cpu is not None else _NO_BITMASK,
            num_reqs,
            # -1: every column. A caller whose model reads no column past a row's last block
            # (`model_runner.narrow_bt_on`) passes the columns the step reads.
            int(block_table_cols) if block_table_cols else -1,
        )
        if cascade_active:
            # Populate cascade buffers on current stream via the C++ api (async)
            # common_block_table_cpu: numpy array, num_cascade_blocks: int
            if common_block_table_cpu is not None:
                cbt_i32 = _to_i32(common_block_table_cpu)
                self._buffers.populate_cascade(cbt_i32, num_cascade_blocks)

        # Copy the int32 buffers into the int64 mirrors this model needs. Eager, not captured.
        self._stage_inputs(bucket)
        self._populate_spec_slots(spec_slots_cpu, num_reqs, bucket)
        if in_flight is not None:
            # Async serve loop: rows whose input token the host does not have
            # yet read it from the last-token store. One gather, on the same
            # stream as the previous step's scatter, so it sees that token.
            flat_idx, slots, store = in_flight
            self._in_token_ids.index_copy_(
                0, flat_idx, store.index_select(0, slots).to(self._in_token_ids.dtype))

        if sampling_cohort == ROW_SAMPLING_COHORT:
            self._populate_row_sampling(row_sampling_cpu, num_reqs, bucket)
        elif sampling_cohort is not None and _cops.available("fused_sample"):
            t_c, tp_c, tk_c, mp_c = sampling_cohort
            self._populate_cohort_sampling(t_c, tp_c, tk_c, mp_c, bucket)
        if sampling_cohort is not None and _cops.available("fused_sample"):
            self._advance_sample_rng(bucket)

        original_runner = None
        original_mla_runner = None
        if flashinfer_active:
            # Pad block_table/seq_lens up to bucket size with no-op rows so the
            # bucket runner's CSR matches its captured shape. Padded rows hold
            # block_id=0 + seq_len=1; the wrapper's last_page_len becomes 1
            # which is harmless (kernel reads 1 dummy slot from block 0).
            if num_reqs < bucket:
                self._pad_rows(num_reqs, bucket)

            bt_i32 = self._i32_block_table[:bucket]
            sl_i32 = self._i32_seq_lens[:bucket]

            runner = self._fi_runners[bucket]
            # The host lengths, padded like the device ones, let plan() run from
            # host indptr / last_page_len: no device-to-host read, so the host
            # does not wait for the previous replay (`_plan_from_host`).
            sl_host = np.ones(bucket, dtype=np.int32)
            sl_host[:num_reqs] = np.asarray(seq_lens_cpu)[:num_reqs]
            runner.prepare(bt_i32, sl_i32, seq_lens_cpu=sl_host)

            # Route attention.py to this bucket's runner during replay.
            original_runner = getattr(self.kv_cache, "_flashinfer_runner", None)
            self.kv_cache._flashinfer_runner = runner
        elif mla_active:
            # Same padding + prepare-outside discipline as the FI path, but the
            # MLA plan needs the model's sm_scale, and the bucket runner mounts
            # on kv_cache._mla_runner (where the DeepSeek layer reads it).
            if num_reqs < bucket:
                self._pad_rows(num_reqs, bucket)
                # Pad the slot_mapping tail to -1 so the captured MLA KV write
                # (write_mla_kv_cache runs for ALL bucket rows) is a no-op on the
                # idle rows — otherwise the stale slots from the previous step
                # (carried by populate, which only copies num_reqs entries) would
                # clobber a live request's latent cache. The slot<0 guard in
                # reshape_and_cache_mla makes the padded write a no-op.
                self._i32_slot_mapping[num_reqs:bucket].fill_(-1)
                if self._in_slot_mapping is not self._i32_slot_mapping:
                    self._in_slot_mapping[num_reqs:bucket].fill_(-1)

            bt_i32 = self._i32_block_table[:bucket]
            sl_i32 = self._i32_seq_lens[:bucket]

            runner = self._mla_runners[bucket]
            mla_scale = getattr(self.model, "sm_scale", None)
            runner.prepare(bt_i32, sl_i32, scale=mla_scale)

            original_mla_runner = getattr(self.kv_cache, "_mla_runner", None)
            self.kv_cache._mla_runner = runner
        elif self._own_attention and num_reqs < bucket:
            # Make the padded rows the capture's seed rows: block 0, length 1, one query token
            # each. The model's plan then covers `bucket` rows and `bucket` query tokens, as the
            # captured plan did. populate() already set their slot_mapping to -1 (no KV write).
            self._in_block_table[num_reqs:bucket].fill_(0)
            self._in_seq_lens[num_reqs:bucket].fill_(1)
            self._in_query_start_loc[num_reqs + 1:bucket + 1].copy_(
                self._qsl_ramp[num_reqs + 1:bucket + 1])

        # A model that plans its own attention plans this step's rows before the replay, and
        # its graph-mode runners stay mounted until the replay is enqueued.
        _live = None if _dummy_rows else (int(_first_row), num_reqs)
        with (self._own_attention_planned(bucket, live=_live) if self._own_attention
              else contextlib.nullcontext()):
            # Under TND_STEP_PROFILE, time the replay itself on the device: the
            # gap between this and the step's wall is host work, everything else is
            # the graph. The event pair is recorded only once the device has passed
            # its end event (`ReplaySpans` asks `query()`); the host never waits on
            # it. The previous code called `end.synchronize()` here, a host-device sync per replay.
            prof = STEP_PROFILE if STEP_PROFILE.enabled else None
            if prof is not None:
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
            try:
                graphs[bucket].replay()
                _EP_LEDGER.replayed()   # one forward's exchanges (EP), all at once
            finally:
                if prof is not None:
                    e1.record()
                    spans = getattr(self, "_replay_spans", None)
                    if spans is None:
                        spans = self._replay_spans = ReplaySpans(prof, "graph_replay_gpu")
                    spans.push(e0, e1, num_reqs)
                if flashinfer_active:
                    self.kv_cache._flashinfer_runner = original_runner
                    self._fi_runners[bucket]._plan_valid = False
                elif mla_active:
                    self.kv_cache._mla_runner = original_mla_runner
                    self._mla_runners[bucket]._plan_valid = False

        return (
            self._static_next_tokens[:num_reqs],
            self._static_finished_i32[:num_reqs],
        )

    def _run_split(self, cover, tok, pos, slot, bt, sl, qsl, si, bitmasks, fi, mla,
                   spec=None):
        """One `run` per bucket of ``cover`` (largest first) over consecutive rows;
        the last pads. Each piece's outputs are copied out before the next replay
        overwrites the static buffers. Decode rows are independent, so the tokens
        equal one padded replay's."""
        toks, fins, lo, n = [], [], 0, int(tok.shape[0])
        qsl = np.asarray(qsl)
        si = np.asarray(si)
        for b in cover:
            hi = min(n, lo + int(b))
            if hi <= lo:
                break
            t, f = self.run(
                tok[lo:hi], pos[lo:hi], slot[lo:hi], bt[lo:hi], sl[lo:hi],
                qsl[lo:hi + 1] - qsl[lo], si[lo:hi] - qsl[lo],
                None if bitmasks is None else bitmasks[lo:hi],
                flashinfer_active=fi, mla_active=mla, _bucket=int(b),
                spec_slots_cpu=None if spec is None else spec[lo:hi], _first_row=lo)
            toks.append(t.clone())
            fins.append(f.clone())
            lo = hi
        return torch.cat(toks), torch.cat(fins)

    def register_graph_family(self, host, ctx_limit: int) -> None:
        """Register this runner's decode graphs with the graph planner
        (`tnd.graph_family.PlannerHost`): one decode family serving contexts up to
        ``ctx_limit``, one recording per captured bucket, seeded with the
        measured dummy-row replay prices (`measure_replay_costs`). No eager prices
        and no recording while serving: this runner never captures mid-serving
        (its dummy rows write block 0, "NO LAZY CAPTURE" above), so the planner
        only chooses covers among the load-time buckets."""
        got = self.captured_buckets
        group = getattr(host, "group", None)
        if group is not None:
            # Expert parallelism: register only the buckets EVERY rank captured.
            # Rank 0's plan names row counts each rank must replay; a bucket one
            # rank lacks would stop that rank (`GraphPlanner::convoy_plan`). A
            # bucket missing on every rank is a step that runs eagerly everywhere,
            # as a missing bucket does without the planner.
            have = [1 if b in got else 0 for b in self.buckets]
            rows = group.gather(have)
            got = [b for i, b in enumerate(self.buckets) if all(r[i] for r in rows)]
        if not got:
            return
        # the bank `measure_replay_costs` priced (MLA, else FlashInfer, else built-in)
        mla = self._mla_template is not None
        self._plan_bank = self._replay_cost_family or (not mla and self._fi_template is not None,
                                                       mla)
        fam = getattr(self, "_load_fam", None)
        if fam is not None and fam in host.executors:
            # recorded through the planner at load (`load_through_planner`): the
            # recordings are registered already; seed their prices
            for slot, b in self._slot_bucket.items():
                if self._replay_cost and b in self._replay_cost:
                    host.planner.seed(fam, [slot], 0, float(self._replay_cost[b]))
            self._plan_fam = fam
            return
        fam = host.add_family(self, "decode graphs", "decode", ctx_limit, 1,
                              max(host.max_rows, max(got)), adapt=False)
        self._slot_bucket = {}
        for b in sorted(got):
            slot = host.planner.add_recording(fam, int(b))
            self._slot_bucket[slot] = int(b)
            if self._replay_cost and b in self._replay_cost:
                host.planner.seed(fam, [slot], 0, float(self._replay_cost[b]))
        self._plan_fam = fam

    def capture(self, slot, rows, warm):   # planner executor protocol: never asked (adapt=False)
        raise RuntimeError("the generic decode graphs do not record while serving")

    def drop(self, slot) -> None:
        raise RuntimeError("the generic decode graphs are never retired")

    def replay_cost_key(self, got, fi: bool, mla: bool, extra=None) -> dict:
        """The start-up cache inputs of `measure_replay_costs`: the bucket list, the bank, the
        runner's sizes, the model class and its config digest, and ``extra`` (the model
        runner's dtype, KV layout and checkpoint facts). GPU, driver, software versions and
        the package's files are added by `tnd.startup_cache.make_key`."""
        from tnd import startup_cache as sc
        inputs = {
            "buckets": [int(b) for b in got],
            "bank": "MLA" if mla else ("FlashInfer" if fi else "built-in"),
            "model": type(self.model).__name__,
            "config": sc.config_digest(getattr(self.model, "config", None)),
            "max_batch_size": int(self.max_batch_size),
            "max_blocks_per_seq": int(self.max_blocks_per_seq),
            "vocab": int(self.vocab_size),
        }
        if extra:
            inputs["extra"] = dict(extra)
        return inputs

    def _time_bucket_replays(self, got, fi: bool, mla: bool) -> dict:
        """``{bucket: median device ms of one replay}`` with every row a dummy.

        One `run` per bucket populates the static buffers and plans attention once. The timed
        calls then replay the captured graph alone, under the same plan: dummy rows give the
        same plan on every replay, and the decode-step price is the replay's device time,
        not the host's planning. Before this, each timed call re-ran `run`; gpt-oss's sink
        runners plan a graph step from device lengths, so each plan waited for the stream,
        no timing could be proven GPU-bound, and `gpu_ms` ran all its tries with a growing
        pre-roll (1x H100: 78 s for 64 buckets, 13 runs per bucket)."""
        from tnd.graph_fit import time_replays
        bank = self._graphs_mla if mla else (self._graphs_fi if fi else self._graphs)
        costs = {}
        with torch.inference_mode():
            for b in got:
                a = dict(
                    token_ids_cpu=np.ones(b, dtype=np.int32),
                    positions_cpu=np.zeros(b, dtype=np.int32),
                    slot_mapping_cpu=np.full(b, -1, dtype=np.int32),
                    block_table_cpu=np.zeros((b, self.max_blocks_per_seq), dtype=np.int32),
                    seq_lens_cpu=np.ones(b, dtype=np.int32),
                    query_start_loc_cpu=np.arange(b + 1, dtype=np.int32),
                    sample_indices_cpu=np.arange(b, dtype=np.int32),
                    # every token allowed, as the C++ assembler publishes
                    # it with no grammar (populate requires the array)
                    logit_bitmasks_cpu=np.full(
                        (b, (self.vocab_size + 31) // 32), -1, dtype=np.int32),
                    flashinfer_active=fi, mla_active=mla, _bucket=b, _dummy_rows=True)
                self.run(**a)          # populate + plan once for this bucket
                graph = bank[b]
                # A model that plans its own attention keeps its graph runners and ring
                # rows mounted for the replays, as `run` does (one plan per bucket).
                ctx = (self._own_attention_planned(b, live=None) if self._own_attention
                       else contextlib.nullcontext())
                with ctx:
                    costs[b] = time_replays(graph.replay, gpu=True)
        return costs

    def measure_replay_costs(self, key_inputs=None) -> None:
        """Price each captured bucket for the graph planner's seed: the median device ms
        of one greedy replay with every row a dummy (token 1, position 0, slot -1,
        block 0, length 1 -- the capture's own seeds, so a replay writes no KV).
        A padded row in a real replay is exactly such a dummy and a real row costs
        the same in every cover, so these prices are what a split saves or spends.
        Measures the family `captured_buckets` reports (MLA, else FlashInfer, else
        the built-in kernel). Any failure leaves `_replay_cost` None: the planner
        then has no prices and replays the smallest bucket that holds a batch.

        The prices are kept in the start-up cache (`tnd.startup_cache.measured`, entry
        ``decode_graph_replay_costs``), keyed on the GPU, driver, software, the package's
        files, the set ``TND_*`` flags, the bucket list and `replay_cost_key`'s sizes plus
        ``key_inputs`` (the model runner's checkpoint and KV facts). A later start with the
        same key reads them and replays nothing. ``key_inputs`` None: measured, not cached."""
        from tnd import startup_cache as sc
        got = self.captured_buckets
        if not got:
            return
        mla = self._mla_template is not None
        fi = not mla and self._fi_template is not None

        def decode(stored):
            out = {int(b): float(ms) for b, ms in stored.items()}
            if sorted(out) != sorted(int(b) for b in got):
                raise ValueError(f"entry prices buckets {sorted(out)}, captured {list(got)}")
            return out

        try:
            if key_inputs is None:
                # no checkpoint facts: a key without them could hand one checkpoint's
                # prices to another, so measure and keep nothing
                costs = self._time_bucket_replays(got, fi, mla)
            else:
                costs = sc.measured(
                    "decode_graph_replay_costs", self.replay_cost_key(got, fi, mla, key_inputs),
                    lambda: self._time_bucket_replays(got, fi, mla),
                    code=sc.tnd_package_files(), env_names=sc.server_env_names(),
                    encode=lambda c: {str(b): float(ms) for b, ms in c.items()},
                    decode=decode, device=self.device, describe=f"{len(got)} buckets")
        except Exception as e:  # noqa: BLE001 -- the padded single replay stays
            logger.warning("decode graph replay costs not measured (%s); no best-fit split", e)
            return
        self._replay_cost = costs
        self._replay_cost_family = (fi, mla)
        logger.info("decode graphs (%s), ms per replay with dummy rows: %s",
                    "MLA" if mla else ("FlashInfer" if fi else "built-in"),
                    ", ".join(f"{b}:{costs[b]:.2f}" for b in sorted(costs)))

    # -----------------------------------------------------------------
    # Load-time captures through the graph planner (and its worth rule)
    # -----------------------------------------------------------------

    def load_through_planner(self, host, ctx_limit: int) -> None:
        """Capture the buckets through the graph planner's load protocol
        (`graph_family.capture_at_load`) instead of `capture_all`: one decode
        family serving contexts up to ``ctx_limit``, registered now; the planner
        hands the buckets out within the room and every capture is reported to it,
        ok or not, so a failed or refused bucket is a hole the planner covers with
        the others. Still no recording while serving (``adapt=False``: the dummy
        rows write block 0). Single process only: under TP `graph_family.new_host`
        makes no host, and under EP `capture_all` records every bucket in the same
        order on every rank (`GenerationModelRunner._decode_graphs_through_planner`)."""
        from tnd import graph_family
        fam = host.add_family(self, "decode graphs", "decode", ctx_limit, 1,
                              max(host.max_rows, max(self.buckets)), adapt=False)
        self._load_fam = fam
        self._slot_bucket = {}
        rep = graph_family.capture_at_load(host, fam, "decode graphs", self,
                                           [(int(b), 0) for b in reversed(self.buckets)],
                                           room=host.room, log=logger)
        self._note_load_report(rep)
        self._capture_ladder_above_base(host, fam, rep)

    def _note_load_report(self, rep) -> None:
        """The reasons a planner load (`graph_family.LoadReport`) gives for its sizes that
        did not record."""
        for r, e in rep.failed:
            _note_bucket_miss(self, r, f"capture failed: {e}")
        for w in rep.refused:
            _note_bucket_miss(self, w[0], "refused for room")
        for w in rep.left_open:
            _note_bucket_miss(self, w[0], "left open by the worth rule")
        for r in rep.capped:
            _note_bucket_miss(self, r, f"planner slot cap {rep.cap}")

    def missing_bucket_reasons(self) -> dict[int, str]:
        """``{bucket: why}`` for every requested bucket (``buckets``) that holds no graph in
        the bank `captured_buckets` reads. What a step of such a size does is
        `missing_buckets_fate`: it pads to the next captured bucket up (`_select_bucket`) on
        one GPU, and runs eager under an EP/TP collective or above the largest captured
        bucket."""
        got = set(self.captured_buckets)
        miss = getattr(self, "_bucket_miss", None) or {}
        return {int(b): miss.get(int(b)) or "no capture failure was reported for it"
                for b in self.buckets if b not in got}

    def missing_buckets_text(self) -> str:
        """One clause naming the requested buckets that hold no graph, grouped by reason
        (`missing_bucket_reasons`); "" when every requested bucket captured."""
        by: dict[str, list[int]] = {}
        for b, why in sorted(self.missing_bucket_reasons().items()):
            by.setdefault(why, []).append(b)
        return "; ".join(f"{bs} ({why})" for why, bs in by.items())

    def missing_buckets_fate(self) -> str:
        """What a decode step whose size holds no graph does, as one clause; "" when every
        requested bucket captured. It follows `_select_bucket` and `_replay_bank`: under an
        EP/TP collective the step keeps the requested bucket, so it runs eager; otherwise it
        pads to the next captured bucket up, and a size above the largest captured bucket
        has none to pad to, so it runs eager."""
        missing = sorted(self.missing_bucket_reasons())
        if not missing:
            return ""
        if getattr(self, "_collective_forward", False):
            return ("a batch of a missing size runs eager (EP/TP: every rank keeps the "
                    "requested bucket)")
        top = max(self.captured_buckets, default=0)
        over = [b for b in missing if b > top]
        if len(over) == len(missing):
            return f"a batch of {over} rows runs eager (no captured bucket holds it)"
        out = "a batch of a missing size replays the next captured bucket up"
        if over:
            out += f"; {over} run eager (above the largest captured bucket, {top})"
        return out

    def _capture_ladder_above_base(self, host, fam, rep) -> None:
        """Add the buckets `decode_graph_ladder` prices between 128 and the top rung, once
        the default buckets and the top have recorded, and capture them through the same
        planner family. Inputs: the bytes the family recorded at rows <= 128 (``rep``), and
        the KV bytes one row holds when the pool the planner weighs (``host.kv_bytes``:
        mapped + the room it would grow into) is shared by ``max_batch_size`` rows. A model
        that keys its own graph bank on the bucket list given before capture
        (``prepare_for_graph_capture``: DeepSeek-V4, V4.1) is left out; serve.py prices its
        top (`decode_graph_top_bucket`)."""
        from tnd import graph_family
        base = int(_DEFAULT_BUCKETS[-1])
        top = int(self.max_batch_size)
        if callable(getattr(self.model, "prepare_for_graph_capture", None)):
            logger.info("decode graph ladder: none -- %s keys its graph bank on the "
                        "bucket list given before capture", type(self.model).__name__)
            return
        under = [(int(r), int(b)) for r, b in rep.recorded if int(r) <= base]
        kv_fn = getattr(host, "kv_bytes", None)
        kv_row = (max(0, int(kv_fn())) // top) if callable(kv_fn) else 0
        g_bytes, g_rows = sum(b for _, b in under), sum(r for r, _ in under)
        # Between the default rungs (65 rows no longer pads to 128), then above 128.
        rungs = tuple(b for b in self.captured_buckets if b <= min(base, top))
        below, _below_extra, below_why = decode_graph_fill_below(rungs, kv_row, g_bytes, g_rows)
        logger.info("decode graph ladder at or below %d: %s", base, below_why)
        ladder: tuple[int, ...] = ()
        if top > base + 1 and top in self.captured_buckets:
            ladder, _extra, why = decode_graph_ladder(top, kv_row, g_bytes, g_rows)
            logger.info("decode graph ladder above %d: %s", base, why)
        # A size the base load failed (the planner blocks it for good: `F.failed`) or refused
        # for room (the room only shrinks as the ladder records) would take one of the free
        # slots below and never record; `fill_below` can propose it again (4 from the gap
        # 3..5 once a failed 4 is no rung).
        gone = set(self.captured_buckets) | {int(r) for r, _ in rep.failed} \
            | {int(w[0]) for w in rep.refused}
        below = tuple(b for b in below if b not in gone)
        above = tuple(b for b in ladder if b not in gone and b not in below)
        if not below and not above:
            return
        # THE SLOT CAP. One planner family holds `planner_slot_cap` recordings (64); past
        # that `load_next` hands out nothing and says nothing, largest saving first, so the
        # small rungs that carry the traffic were the ones left out (gpt-oss-120b, 1x H100,
        # 2026-12-08: 9 + 47 + 31 = 87 asked, 3, 5, 6, 7, 9... never recorded). Ask for no
        # more than the free slots, the rungs at or below 128 first, and name the rest.
        cap = graph_family.planner_slot_cap(host.planner)
        try:
            used = len(graph_family.planner_recorded_rows(host.planner, fam))
        except Exception:  # noqa: BLE001 -- a planner without slot_rows: this runner's map
            used = len(self._slot_bucket)
        ladder, dropped = decode_graph_ladder_within_slots(
            below, above, self.captured_buckets, cap - used)
        if dropped:
            msg = (f"decode graph ladder: {len(dropped)} rung(s) not recorded {list(dropped)} "
                   f"(planner slot cap {cap}: the family holds {used} recording(s), "
                   f"{len(ladder)} rung(s) fit); a batch of those sizes pads to the next "
                   f"captured bucket")
            logger.warning("%s", msg)
            for b in dropped:
                _note_bucket_miss(self, b, f"planner slot cap {cap}")
        if not ladder:
            return
        self.buckets = tuple(sorted(set(self.buckets) | set(ladder)))
        rate = sum(b for _, b in under) / max(1, sum(r for r, _ in under))
        # largest first: a smaller capture reuses the larger one's pool blocks; each want
        # carries the price the rule used, so the planner's room check weighs the same bytes
        rep2 = graph_family.capture_at_load(
            host, fam, "decode graphs", self,
            [(int(b), max(1, int(rate * b))) for b in reversed(ladder)],
            room=host.room, log=logger)
        self._note_load_report(rep2)

    def capture_bucket(self, bucket: int) -> None:
        """`capture_all` for one bucket: every bank in use, built-in first. Raises
        the failure of the bank `captured_buckets` reports (MLA, else FlashInfer,
        else built-in). A built-in failure beside a FlashInfer bank is logged and
        the FlashInfer capture still runs (there the built-in bank is the lazy
        fallback only). A pool left recording raises with that message, which stops
        `capture_at_load`'s loop."""
        mla = self._mla_template is not None
        fi = not mla and self._fi_template is not None
        if self._capture_poisoned:
            raise RuntimeError(f"{self._POOL_STILL_RECORDING} (an earlier capture): "
                               f"{self._capture_root_error}")
        v1_unfit = None if mla else _v1_bank_unfit_reason(self)
        if v1_unfit is not None:
            if not fi:
                raise RuntimeError(f"v1 CUDA graph cannot capture bucket={bucket}: {v1_unfit}")
            if not getattr(self, "_v1_unfit_logged", False):
                self._v1_unfit_logged = True
                logger.warning("Skipping the v1 CUDA-graph bank: %s; the FlashInfer bank "
                               "still captures", v1_unfit)
        if not mla and v1_unfit is None and bucket not in self._graphs:
            try:
                self._capture(bucket)
            except Exception as e:
                if self._note_capture_failure(bucket, "v1", e) or not fi:
                    raise
                logger.warning("v1 CUDA graph capture failed for bucket=%d (%s); the "
                               "FlashInfer bank still captures", bucket, e)
        if fi and bucket not in self._graphs_fi:
            try:
                self._capture_fi(bucket)
            except Exception as e:
                self._note_capture_failure(bucket, "FlashInfer", e)
                raise
        if mla and bucket not in self._graphs_mla:
            try:
                self._capture_mla(bucket)
            except Exception as e:
                self._note_capture_failure(bucket, "MLA", e)
                raise

    def capture_at_load(self, slot: int, rows: int, warm: int, priced: bool):
        """The planner executor's load-time capture (`graph_family.capture_at_load`):
        ``rows`` is a bucket. Returns ``(capture_ms, 0, bytes the pool grew, 0, 0)``;
        the replay prices come later (`measure_replay_costs`, seeded by
        `register_graph_family`)."""
        import time
        dev = torch.device(self.device)
        t0 = time.perf_counter()
        r0 = torch.cuda.memory_reserved(dev) if dev.type == "cuda" else 0
        self.capture_bucket(int(rows))
        nbytes = (max(0, torch.cuda.memory_reserved(dev) - r0) if dev.type == "cuda" else 0)
        self._slot_bucket[int(slot)] = int(rows)
        return (time.perf_counter() - t0) * 1e3, 0.0, nbytes, 0.0, 0.0
