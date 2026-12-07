"""What the server needs on the GPU besides its KV blocks, measured at startup.

`GenerationModelRunner._measure_memory` runs the model on a small probe pool
before it sizes the real one (measured memory, not a guessed share):

* **prefill**: dummy prompt steps of R/4, R/2 and R rows (R = the per-step
  prefill budget), one step of two prompts, and one prompt walked chunk by chunk
  as deep as a sequence may grow. Each step's transient is the allocator's peak
  above what was allocated before it. The reserve is the largest peak, or the
  line through the three single-prompt points at R if that is higher, plus the
  line's largest miss.
* **setup**: everything the graph captures and the cache's attention runners
  hold, read as device memory before and after they are released.
* **serving steps** (`serve_steps`, `serve_step_cost`, `serve_margin`): once the
  served pool exists and before it grows, the steps the serve loop will run (a
  prompt chunk, a decode step at the row cap, the two together) go through the
  serving entry on a fresh thread. Their reserved peak and what they leave
  behind set what the grown pool keeps free.

This module holds the arithmetic and the dummy step; the runner owns the GPU
work. No torch import here, so the tests run without CUDA.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GIB = float(1 << 30)


def fit_line(points) -> tuple[float, float, float]:
    """Least-squares ``bytes = b0 + b1 * rows`` through ``[(rows, bytes)]``, and
    the largest distance from the line to a point. One point: a flat line."""
    x = np.array([float(p[0]) for p in points])
    y = np.array([float(p[1]) for p in points])
    if len(points) == 0:
        return 0.0, 0.0, 0.0
    if len(set(x.tolist())) < 2:
        return float(y.max()), 0.0, float(y.max() - y.min())
    b1, b0 = np.polyfit(x, y, 1)
    return float(b0), float(b1), float(np.max(np.abs(y - (b0 + b1 * x))))


def prefill_reserve(rows: int, fit_points, other_peaks=()) -> int:
    """Bytes to hold back for one step's prefill transient: the largest measured
    peak, or the line at ``rows`` if that is higher, plus the line's largest miss.

    ``fit_points``: ``[(rows, peak)]`` of single prompts at position 0.
    ``other_peaks``: peaks of the other dummy steps (two prompts, the walk).

    The allocator's cache growth is not added: cached blocks a step cannot reuse
    are released and the allocation retried before PyTorch raises out-of-memory,
    so what one step must find free is its live peak. The growth is logged.
    """
    b0, b1, miss = fit_line(fit_points)
    peaks = [p for _, p in fit_points] + list(other_peaks)
    return int(max([b0 + b1 * rows] + peaks) + miss)


#: A walked chunk whose live peak exceeds this share of the kept margin gets a prompt-row
#: cap at load (`tnd.serve.depth_cap_seeds`, the prefill depth cap): a real step (prompt rows plus decode rows) needs more than the prompt-only probe step.
DEPTH_CAP_HEADROOM = 0.9


def prefill_reserve_with_footprint(live_reserve: int, footprints, walk_peaks=(),
                                   headroom: float = DEPTH_CAP_HEADROOM,
                                   mixed_measured: bool = False, allowance: int = 0) -> int:
    """The prefill reserve the KV growth keeps free: the larger of the live-peak reserve
    (`prefill_reserve`) and the largest allocator footprint of a measured step.

    A step's footprint is the memory its segments take when it starts from an empty
    cache (``max_memory_reserved`` above the start). It exceeds the live peak by the
    allocator's rounding and by blocks a later request cannot reuse. Keeping only the live
    peak free left one B200 short at every deep prompt step: the allocator flushed its
    cache and retried 42 times a step (each flush synchronises the device), and `j4` lost
    8 % (1x B200, 2026-11-22).

    ``walk_peaks``: the context walk's live peaks. The reserve also covers the deepest of
    them divided by ``headroom``, the share `tnd.serve.depth_cap_seeds` allows a walked
    chunk of the kept margin. Without it a reserve that is only the footprint seeds a
    row cap at every depth when the footprint sits close to the live peak: one allocator
    pool per step (the V4 lists on the calling stream) measured 6.00 GiB against a
    5.93 GiB peak, and the caps cut every 16,384-row step to 14,976 rows (`q_mt` -1.4 %,
    1x B200, 2026-11-23).

    ``mixed_measured``: the probe ran the mixed step itself (`mixed_step_shape`: the
    budget's prompt rows beside the most decode rows a step can carry, at the walk's
    depth), so ``footprints`` hold what a real step needs and the headroom, which stood
    in for those decode rows, is not added. 4x B300, V4-Flash, 2026-11-23: with the
    headroom only, 16,384 prompt rows + 13-29 decode rows at 51k-213k context ran out of
    memory 11 times in four one-GPU servers.

    ``allowance`` (with ``mixed_measured``): one more largest allocation of the measured
    steps on top of the footprint. The probe measures each step from an empty cache; a served
    step that met a flush mid-step keeps the segments it already split, with free tails too
    short for its next request. 1x B200, V4-Flash: with `keep` 5.99 GiB against a 5.94 GiB
    footprint a 16,384-row step stopped holding 5.70 GiB at a 256 MiB request, 0.33 GiB in
    such tails and 0.22 GiB free (1x B200, 2026-11-23)."""
    floor = ([int(max(int(p) for p in walk_peaks) / float(headroom))]
             if walk_peaks and headroom > 0 and not mixed_measured else [])
    extra = int(allowance) if mixed_measured else 0
    return int(max([int(live_reserve)] + [int(f) for f in footprints] + floor) + extra)


def mixed_step_shape(walked: int, rows: int, max_rows: int, token_cap: int, pool_blocks: int,
                     block_size: int, pool_tokens: int, decode_tokens: int = 1) -> tuple | None:
    """``(prompt end, decode rows, decode context)`` of the startup probe's mixed step, or
    None when the walk pool cannot hold one (`mixed_batch` builds it).

    * The prompt part: ``rows`` prompt rows (the budget) as a later chunk ending at the
      deepest walked position, or lower when the pool must also hold the decode rows'
      blocks and the chunk's own (``prompt end`` >= ``rows``).
    * The decode rows: the most one step can carry beside the chunk (``max_rows - 1``,
      within ``token_cap`` tokens), each reading the same ``decode context`` tokens of the
      walked prefix. What a decode row adds to a merged step grows with its context: V4's
      ragged road gathers every compressed entry of every row into FlashMLA's workspace
      (1 KB a ratio-4 entry, `kernels.v4_flashmla_prefill.gather_workspace`). The rows'
      contexts together cannot exceed the KV pool, so the context is ``pool_tokens``
      (the most the pool can hold) shared out over the rows, at most the walked depth.
    * ``decode_tokens``: the tokens of one decode row, 2 when the server runs MTP pairs
      (`mixed_batch` ``pairs``); the token cap then holds half as many decode rows.

    1x B200, V4-Flash: 28 decode rows at 883,584 tokens each beside 16,384 prompt rows held
    11.58 GiB live against 5.74 GiB with one (measured 2026-11-23)."""
    bs = int(block_size)
    d = min(int(max_rows) - 1, (int(token_cap) - int(rows)) // max(1, int(decode_tokens)))
    if d < 1 or rows <= 0 or rows % bs:
        return None
    room = (int(pool_blocks) - d - int(rows) // bs) * bs
    c = min(int(walked) // bs * bs, room)
    if c < int(rows):
        return None
    c_dec = max(bs, min(c, int(pool_tokens) // d) // bs * bs)
    return c, d, c_dec


def mixed_batch(rows: int, prompt_end: int, decodes: int, decode_ctx: int, block_size: int,
                max_blocks_per_seq: int, vocab_size: int, dec_base: int, pp_base: int,
                pairs: bool = False) -> dict:
    """One dummy mixed step on a walked prefix, as the C++ BatchAssembler publishes it
    (decode rows first, `_row_batch`). Blocks ``0 .. prompt_end / block_size - 1`` hold the
    walk's sequence (live KV).

    * ``decodes`` decode rows: each reads the first ``decode_ctx`` tokens of the prefix and
      writes its token at position ``decode_ctx``, the first slot of its own block
      ``dec_base + r``. With ``pairs`` (MTP) each also writes its draft at
      ``decode_ctx + 1``, in the same block. Request slots ``0 .. decodes - 1``.
    * The prompt part: ``rows`` tokens from position ``prompt_end - rows``, reading prefix
      blocks ``0 .. (prompt_end - rows) / block_size - 1`` and writing blocks ``pp_base ..``.
      Request slot ``decodes``.

    The prefix is never written. ``rows``, ``prompt_end`` and ``decode_ctx`` must be
    multiples of the block size."""
    bs = int(block_size)
    rows, prompt_end, decodes, decode_ctx = int(rows), int(prompt_end), int(decodes), int(decode_ctx)
    if rows % bs or prompt_end % bs or decode_ctx % bs or prompt_end < rows:
        raise ValueError(f"mixed_batch: rows={rows}, prompt_end={prompt_end} and "
                         f"decode_ctx={decode_ctx} must be multiples of {bs}, prompt_end >= rows")
    if decode_ctx // bs + 1 > int(max_blocks_per_seq):
        raise ValueError(f"mixed_batch: a decode row at {decode_ctx} tokens needs "
                         f"{decode_ctx // bs + 1} blocks, the table holds {max_blocks_per_seq}")
    prefix = list(range(decode_ctx // bs))
    spec = [(decode_ctx, 1, prefix + [int(dec_base) + r]) for r in range(decodes)]
    start = prompt_end - rows
    spec.append((start, rows,
                 list(range(start // bs)) + list(range(int(pp_base), int(pp_base) + rows // bs))))
    return _row_batch(spec, decodes, bs, int(max_blocks_per_seq), vocab_size, pairs=pairs,
                      first_req_id=0)


def probe_rungs(rows: int, block_size: int) -> list:
    """The prompt-row counts the probe measures at the walk's depth: the budget's ``rows`` and
    its half (the dynamic budget's floor rung, `kv_growth.budget_floor_rows`), block multiples.
    Two points give `rung_margin` its line."""
    bs = max(1, int(block_size))
    half = int(rows) // 2 // bs * bs
    return sorted({r for r in (half, int(rows)) if r >= bs})


def rung_line(rungs) -> tuple | None:
    """From the probe's steps at depth (`MemoryProbe.mixed`: ``(prompt end, prompt rows,
    decode rows, decode context, live, footprint, largest)``): the footprint over a step's rows
    (prompt + decode) and the largest allocation over its prompt rows, each ``(b0, b1, miss)``
    (`fit_line`); None with fewer than two prompt-row counts."""
    pts = [(int(m[1]) + int(m[2]), int(m[5])) for m in rungs or ()]
    big = [(int(m[1]), int(m[6])) for m in rungs or () if len(m) > 6]
    if len({int(m[1]) for m in rungs or ()}) < 2:
        return None
    return fit_line(pts), fit_line(big) if big else (0.0, 0.0, 0.0)


def rung_margin(probe, rows: int, step_rows: int = 0) -> int | None:
    """Bytes a step of ``rows`` prompt rows carrying ``step_rows`` rows in all needs free, from
    the line through the footprints measured at the walk's depth plus one largest allocation
    at those rows (`rung_line`, `prefill_reserve_with_footprint`'s allowance), each with its
    line's largest miss. None when the probe measured fewer than two rungs (then
    `step_margin` scales the top rung, as before).

    1x B200, V4-Flash: the 8,192-row floor rung was priced at the 16,384-row footprint scaled by
    half (3.02 GiB with the dead query freed: 2.14 GiB + 0.5 x 1 GiB); an 8,192-row chunk at
    155,648 tokens of context ran out of memory asking 512 MiB with 0.35 GiB free
    (measured 2026-11-23)."""
    line = rung_line(getattr(probe, "mixed", None))
    if line is None:
        return None
    (b0, b1, miss), (c0, c1, cmiss) = line
    sr = int(step_rows) if step_rows and int(step_rows) > int(rows) else int(rows)
    return int(b0 + b1 * sr + miss + max(0.0, c0 + c1 * int(rows) + cmiss))


def prefill_reserve_at(rows: int, probe) -> int:
    """The prefill reserve for steps of ``rows`` prompt rows. At the probe's own
    rows (or more) it is the measured `MemoryProbe.prefill_bytes`. Below them it
    is the larger of the line plus its miss and the measured reserve scaled down
    with the rows: a model, since no deep-context step was measured there."""
    if rows >= probe.rows:
        return int(probe.prefill_bytes)
    measured = rung_margin(probe, rows)
    if measured is not None:
        return measured
    b0, b1, miss = fit_line(probe.fit_points)
    return int(max(b0 + b1 * rows + miss, probe.prefill_bytes * rows / probe.rows))


def step_margin(rows: int, probe, step_rows: int = 0) -> int:
    """Bytes the GPU must keep free for one prompt step once everything else is
    allocated:
    the measured live peak of a ``rows``-row eager prompt step at the deepest
    context (`prefill_reserve_at`), scaled linearly to ``step_rows`` when one
    step can carry more rows than that (the chunk plus one row per decode
    request: 4,096 + 128 = 4,224 on one B200), as the probe's own line is linear
    in rows. 1x B200, V4-Flash: 5.26 GiB x 4,224 / 4,096 = 5.42 GiB.

    The allocator's cache growth over the probe (``reserved_growth``) is not
    added: cached blocks a step cannot reuse are released and the allocation
    retried before PyTorch raises out-of-memory (`prefill_reserve`). Measured, it
    is not a property of one step either: 6.61 GiB on one B200 node and 10.22 GiB
    on another for the same 5.26 GiB peak (2026-11-10 / 2026-11-12)."""
    measured = rung_margin(probe, rows, step_rows)
    if measured is not None:
        # the line through the rungs measured at depth: at the top it is at least the
        # measured reserve (the walk's deeper chunks are in it, not in the line)
        top = int(probe.prefill_bytes * max(int(step_rows or rows), int(rows)) / int(rows)) \
            if int(rows) >= int(probe.rows) else 0
        return max(measured, top)
    peak = int(prefill_reserve_at(rows, probe))
    if step_rows and int(step_rows) > int(rows):
        return int(peak * int(step_rows) / int(rows))
    return peak


def serve_step_cost(free0: int, free1: int, reserved_peak: int, reserved1: int) -> tuple[int, int]:
    """``(transient, persistent)`` device bytes of one serving step
    (`GenerationModelRunner._measure_serve_step`), from four readings. ``free0`` and
    ``free1`` are free device memory before and after the step, both read after
    ``empty_cache``. ``reserved_peak`` is the allocator's reserved high-water mark during
    the step. ``reserved1`` is what the allocator still reserves after the step and
    ``empty_cache``.

    * transient: the reserved peak above what the step left behind. Reserved, not
      allocated, so the allocator's rounding and the segments a fragmented cache could not
      reuse count: that is what the step takes from free memory.
    * persistent: free memory the step did not give back. This counts torch tensors and
      memory outside torch: lazily loaded kernels, library handles and workspaces.

    Negative readings (something else freed memory meanwhile) count as 0."""
    return max(0, int(reserved_peak) - int(reserved1)), max(0, int(free0) - int(free1))


def serve_margin(probe_margin: int, costs) -> tuple[int, int, int]:
    """``(keep, transient, persistent)``: the bytes a grown KV pool leaves free for the
    serving steps. ``costs`` holds the `serve_step_cost` pairs of the serving steps one
    fresh thread ran.

    keep = max(largest transient, ``probe_margin``) + the persistent bytes summed. The
    probe margin (`step_margin`) is the live peak of a prompt step at the deepest walked
    context. The serving steps run at shallow context but through the serving entry, with
    sampling and the decode rows. So the larger transient wins. What the thread left behind
    stays allocated while every later step runs, so it adds on top. 1x H100, gpt-oss-120b,
    the probe margin was 0.26 GiB, and the first served step used
    0.10 GiB more than that before its 198 MiB logits allocation failed."""
    costs = list(costs)
    transient = max([int(t) for t, _ in costs], default=0)
    persistent = sum(int(p) for _, p in costs)
    return max(transient, int(probe_margin)) + persistent, transient, persistent


def _row_batch(rows: list, decodes: int, block_size: int, max_blocks_per_seq: int,
               vocab_size: int, *, pairs: bool = False, first_req_id: int = 1) -> dict:
    """One step's dict, as the C++ BatchAssembler publishes it, from
    ``rows = [(start, tokens, [block ids])]``. The first ``decodes`` rows are decode rows
    (one token each); the rest are prompt rows. Decode rows come first, as in the
    BatchAssembler. ``first_req_id``: the first row's request id (the rows count up).

    ``pairs``: every decode row is an MTP pair, laid out as the assembler lays out a decode
    row with one draft (csrc/core/batch_assembler.cpp `assemble`, `place_decode_rows`):
    positions ``start`` and ``start + 1`` (the emitted token and the draft), both written to
    the KV, ``seq_len`` ``start + 2``, the draft's token 0 (`zero_draft_slots`; the model
    reads the draft from its own store), sampled at its last position. The step carries
    ``spec_k`` (1 on a pair, 0 on a prompt row), ``num_spec_rows`` and ``num_decode_tokens``,
    as the bridge hands them. It carries no ``spec_slots``: the model runner then gives
    every row the trash slot of the speculative state (`model_runner.spec_slots_host`), so
    the step's draft, reject, shift and shadow writes land where no request reads."""
    if pairs:
        assert all(t == 1 for _, t, _ in rows[:decodes]), "a pair is built from a 1-token decode row"
        rows = [(s, 2, b) for s, _, b in rows[:decodes]] + list(rows[decodes:])
    n = len(rows)
    bt = np.zeros((n, max_blocks_per_seq), dtype=np.int32)
    pos, slots, lens, qsl = [], [], [], [0]
    for i, (start, tokens, blocks) in enumerate(rows):
        if len(blocks) > max_blocks_per_seq:
            raise ValueError(f"a row needs {len(blocks)} blocks, the table holds "
                             f"{max_blocks_per_seq}")
        bt[i, :len(blocks)] = blocks
        p = np.arange(start, start + tokens, dtype=np.int32)
        pos.append(p)
        slots.append(bt[i, p // block_size] * block_size + p % block_size)
        lens.append(start + tokens)
        qsl.append(qsl[-1] + tokens)
    qsl = np.asarray(qsl, dtype=np.int32)
    T = int(qsl[-1])
    out = {
        # spread over the vocabulary, so the MoE routes like text, not one id
        "token_ids": ((np.arange(T, dtype=np.int64) * 7919 + 13) % max(1, int(vocab_size))
                      ).astype(np.int32),
        "positions": np.concatenate(pos).astype(np.int32),
        "slot_mapping": np.concatenate(slots).astype(np.int32),
        "block_table": bt,
        "seq_lens": np.asarray(lens, dtype=np.int32),
        "query_start_loc": qsl,
        "sample_indices": (qsl[1:] - 1).astype(np.int32),
        "req_ids": np.arange(first_req_id, first_req_id + n, dtype=np.uint64),
        "req_indices": np.arange(n, dtype=np.int32),
        "num_reqs": n, "num_tokens": T,
        "num_decodes": int(decodes), "num_prefills": n - int(decodes),
        "max_seq_len": int(max(lens)),
    }
    if pairs:
        out["token_ids"][qsl[1:decodes + 1] - 1] = 0         # the draft positions
        out["spec_k"] = (np.arange(n) < decodes).astype(np.int32)
        out["num_spec_rows"] = int(decodes)
        out["num_decode_tokens"] = int(qsl[decodes])
    return out


def serve_steps(rows: int, decodes: int, block_size: int, max_blocks_per_seq: int,
                vocab_size: int, max_tokens: int, blocks: int, depth: int = 0,
                pairs: bool = False) -> list:
    """``[(label, batch)]``: the serving steps whose memory `GenerationModelRunner.
    _measure_serve_step` measures before the KV pool grows, in the order they must run.

    1. one prompt of ``rows`` tokens from position 0 (a new request's first chunk);
    2. ``D`` one-token prompts (``D`` = ``decodes``, the row cap, or fewer when ``blocks``
       cannot hold them);
    3. those ``D`` rows decoding at position 1 (a decode step at the row cap);
    4. ``D - 1`` of them decoding at position 2 beside a prompt of ``rows`` tokens (the
       largest step: the chunk plus one row per running request, within ``max_tokens``);
    5. with ``depth`` > 0 (the deepest chunk start the probe's context walk reached): one
       sequence walked ``rows`` tokens at a time from position 0 to a chunk that starts at
       ``depth``, then one decode row at the end of it. Some kernels launch only past a
       context width (DeepSeek-V4's `_topk_entries_wide_kernel`), so a shallow step never
       loads them. The walk is cut to whole chunks the pool's spare blocks can hold.

    Every row reads only positions an earlier step wrote. Row ``j`` owns blocks
    ``j * k .. j * k + k - 1`` (``k`` blocks hold 3 tokens); the prompt owns the blocks
    after all ``D`` rows; the deep sequence owns the blocks after the prompt.

    ``pairs``: the server runs MTP pairs, so every decode row above is a pair
    (`_row_batch`), as the assembler builds it in pad mode. A pair writes one token more
    than a one-token row: row ``j`` owns blocks for 4 tokens, the deep walk keeps room for
    2, and step 4 counts 2 tokens per decode row against ``max_tokens``."""
    bs = int(block_size)
    w = 2 if pairs else 1                   # tokens of one decode row
    k = -(-(2 + w) // bs)
    kp = -(-int(rows) // bs)
    if kp > blocks:
        raise ValueError(f"a {rows}-token prompt needs {kp} blocks, the pool maps {blocks}")
    d = max(0, min(int(decodes), (int(blocks) - kp) // k))
    prompt_blocks = list(range(d * k, d * k + kp))
    own = [list(range(j * k, (j + 1) * k)) for j in range(d)]
    kind = " (MTP pairs)" if pairs else ""
    steps = [(f"prompt of {rows} tokens",
              _row_batch([(0, rows, prompt_blocks)], 0, bs, max_blocks_per_seq, vocab_size))]
    steps += _deep_steps(rows, depth, bs, max_blocks_per_seq, vocab_size,
                         blocks - d * k - kp, d * k + kp, pairs=pairs)
    if d < 1:
        return steps
    steps.append((f"{d} one-token prompts",
                  _row_batch([(0, 1, b) for b in own], 0, bs, max_blocks_per_seq, vocab_size)))
    steps.append((f"decode at {d} rows{kind}",
                  _row_batch([(1, 1, b) for b in own], d, bs, max_blocks_per_seq, vocab_size,
                             pairs=pairs)))
    dm = min(d - 1, (int(max_tokens) - int(rows)) // w)
    if dm >= 1:
        steps.append((f"{dm} decode rows{kind} beside a prompt of {rows} tokens",
                      _row_batch([(2, 1, b) for b in own[:dm]] + [(0, rows, prompt_blocks)],
                                 dm, bs, max_blocks_per_seq, vocab_size, pairs=pairs)))
    return steps


def _deep_steps(rows: int, depth: int, bs: int, max_blocks_per_seq: int, vocab_size: int,
                spare: int, block0: int, pairs: bool = False) -> list:
    """The context walk of `serve_steps` step 5: chunks of ``rows`` from position 0 up to
    one that starts at ``depth`` (cut to what ``spare`` blocks from ``block0`` hold), then
    one decode row at the end (a pair with ``pairs``). Empty when not even two chunks fit."""
    if depth <= 0 or rows <= 0:
        return []
    w = 2 if pairs else 1                   # tokens of the decode row
    # chunks c = 0..last, plus the decode row: (last + 1) * rows + w tokens
    fit = min(int(spare) * bs, int(max_blocks_per_seq) * bs) - w
    last = min(int(depth) // int(rows), fit // int(rows) - 1)
    if last < 1:
        return []
    end = (last + 1) * rows
    own = list(range(block0, block0 + -(-(end + w) // bs)))
    out = [(f"prompt chunk of {rows} tokens from position {c * rows}",
            _row_batch([(c * rows, rows, own)], 0, bs, max_blocks_per_seq, vocab_size))
           for c in range(last + 1)]
    out.append((f"decode at position {end}" + (" (an MTP pair)" if pairs else ""),
                _row_batch([(end, 1, own)], 1, bs, max_blocks_per_seq, vocab_size, pairs=pairs)))
    return out


def prefill_rows_within(avail: int, rows: int, probe) -> int:
    """The most prompt rows per step, at most ``rows`` and at least 1, whose
    `prefill_reserve_at` fits in ``avail`` bytes (the prompt-rows cap of the
    growable KV pool)."""
    if prefill_reserve_at(rows, probe) <= avail:
        return int(rows)
    lo, hi = 1, int(rows)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if prefill_reserve_at(mid, probe) <= avail:
            lo = mid
        else:
            hi = mid - 1
    return lo


def walk_flat(peaks) -> bool:
    """Stop the context walk: the last two chunks did not peak above the one
    before them, so the context term has stopped growing."""
    return len(peaks) >= 3 and peaks[-1] <= peaks[-2] <= peaks[-3]


def prompt_batch(rows: int, start: int, block_size: int, max_blocks_per_seq: int,
                 vocab_size: int, prompts: int = 1) -> dict:
    """One step's dict, as the C++ BatchAssembler publishes it, holding
    ``prompts`` prefill rows of ``rows`` tokens each from position ``start``.
    Prompt i owns blocks ``i * k .. i * k + k - 1`` (``k`` blocks hold
    ``start + rows`` tokens), so the probe pool needs ``prompts * k`` blocks."""
    span = start + rows
    k = -(-span // block_size)
    if k > max_blocks_per_seq:
        raise ValueError(f"a {span}-token prompt needs {k} blocks, the table holds "
                         f"{max_blocks_per_seq}")
    pos = np.arange(start, span, dtype=np.int32)
    bt = np.zeros((prompts, max_blocks_per_seq), dtype=np.int32)
    slots = []
    for i in range(prompts):
        bt[i, :k] = np.arange(i * k, (i + 1) * k, dtype=np.int32)
        slots.append(bt[i, pos // block_size] * block_size + pos % block_size)
    T = rows * prompts
    qsl = np.arange(0, T + 1, rows, dtype=np.int32)
    return {
        # spread over the vocabulary, so the MoE routes like text, not one id
        "token_ids": ((np.arange(T, dtype=np.int64) * 7919 + 13) % max(1, vocab_size)
                      ).astype(np.int32),
        "positions": np.tile(pos, prompts),
        "slot_mapping": np.concatenate(slots).astype(np.int32),
        "block_table": bt,
        "seq_lens": np.full(prompts, span, dtype=np.int32),
        "query_start_loc": qsl,
        "sample_indices": (qsl[1:] - 1).astype(np.int32),
        "req_ids": np.arange(prompts, dtype=np.uint64),
        "req_indices": np.arange(prompts, dtype=np.int32),
        "num_reqs": prompts, "num_tokens": T,
        "num_decodes": 0, "num_prefills": prompts,
        "max_seq_len": span,
    }


@dataclass
class MemoryProbe:
    """The startup measurement, kept on the runner as ``memory_probe``."""
    rows: int                           # per-step prefill rows it was measured at
    fit_points: list                    # [(rows, peak bytes)], single prompts at 0
    other_peaks: list                   # [(label, peak bytes)]
    walk: list                          # [(start position, peak bytes)]
    reserved_growth: int
    prefill_bytes: int                  # the prefill reserve
    setup_bytes: int                    # graphs, their buffers, attention runners
    blocks: int = 0
    seconds: float = 0.0
    budget: dict = field(default_factory=dict)
    live_bytes: int = 0                 # the live-peak reserve (`prefill_reserve`)
    footprint: int = 0                  # the largest allocator footprint of a step
    # the steps at the walk's depth (`probe_rungs` x prompt-only / mixed, `mixed_step_shape`):
    # [(prompt end, prompt rows, decode rows, decode context, live peak, footprint, largest
    # allocation)]; empty when they were not run
    mixed: list = field(default_factory=list)
    allowance: int = 0                  # the largest allocation of the mixed step, reserved on top

    def line(self) -> str:
        b0, b1, miss = fit_line(self.fit_points)
        deep = (f"; deepest chunk {self.walk[-1][1] / GIB:.2f} GiB from position "
                f"{self.walk[-1][0]}" if self.walk else "; context walk not run")
        deep += "".join(f"; at depth {p} prompt + {d} decode rows: live {m[4] / GIB:.2f} GiB, "
                        f"footprint {m[5] / GIB:.2f} GiB"
                        for m in self.mixed for p, d in [(m[1], m[2])])
        if self.allowance:
            deep += f"; one largest allocation {self.allowance / GIB:.2f} GiB on top"
        b = self.budget
        return (f"memory measured at startup in {self.seconds:.1f} s: prefill reserve "
                f"{self.prefill_bytes / GIB:.2f} GiB for {self.rows} rows (live peak "
                f"{self.live_bytes / GIB:.2f} GiB, allocator footprint "
                f"{self.footprint / GIB:.2f} GiB; line "
                f"{b0 / GIB:.2f} GiB + {b1 / 2**20:.3f} MiB/row, off by <= {miss / GIB:.3f} "
                f"GiB{deep}; allocator cache grew {self.reserved_growth / GIB:.2f} GiB), "
                f"graphs and buffers {self.setup_bytes / GIB:.2f} GiB -> "
                f"{self.blocks} KV blocks (budget {b.get('budget', 0) / GIB:.1f} GiB = "
                f"{b.get('total', 0) / GIB:.1f} x {b.get('util', 0):.2f}, used "
                f"{b.get('used', 0) / GIB:.1f} GiB)")
